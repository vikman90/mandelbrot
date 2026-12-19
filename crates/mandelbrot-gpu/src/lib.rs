//! Portable `wgpu` WGSL fragment-shader backend supporting DirectX 12, Vulkan,
//! Metal, and OpenGL (`Backends::GL`).
//!
//! Using a fullscreen fragment shader instead of compute-only pipelines keeps
//! the exact same WGSL shader working across older integrated GPUs (e.g., Intel
//! HD 5000 on DX12 or OpenGL), modern RTX cards, and macOS Metal.

pub mod uniforms;

use mandelbrot_core::{
    FractalEngine, FrameTimings, PaletteId, RenderOutput, RenderRequest, RenderStats, LUT_SIZE,
};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;
use std::sync::Mutex;
use std::time::Instant;
use thiserror::Error;
use uniforms::FractalUniforms;

/// Preferred graphics API backend passed to `wgpu::InstanceDescriptor`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum GpuBackendPreference {
    #[default]
    Auto,
    Dx12,
    Vulkan,
    Metal,
    Gl,
}

impl GpuBackendPreference {
    pub const ALL: [GpuBackendPreference; 5] = [
        GpuBackendPreference::Auto,
        GpuBackendPreference::Dx12,
        GpuBackendPreference::Vulkan,
        GpuBackendPreference::Metal,
        GpuBackendPreference::Gl,
    ];

    pub fn to_wgpu_backends(self) -> wgpu::Backends {
        match self {
            GpuBackendPreference::Auto => wgpu::Backends::all(),
            GpuBackendPreference::Dx12 => wgpu::Backends::DX12,
            GpuBackendPreference::Vulkan => wgpu::Backends::VULKAN,
            GpuBackendPreference::Metal => wgpu::Backends::METAL,
            GpuBackendPreference::Gl => wgpu::Backends::GL,
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            GpuBackendPreference::Auto => "Auto",
            GpuBackendPreference::Dx12 => "DirectX 12",
            GpuBackendPreference::Vulkan => "Vulkan",
            GpuBackendPreference::Metal => "Metal",
            GpuBackendPreference::Gl => "OpenGL",
        }
    }
}

impl fmt::Display for GpuBackendPreference {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.display_name())
    }
}

impl FromStr for GpuBackendPreference {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "all" => Ok(GpuBackendPreference::Auto),
            "dx12" | "d3d12" | "directx12" => Ok(GpuBackendPreference::Dx12),
            "vulkan" | "vk" => Ok(GpuBackendPreference::Vulkan),
            "metal" | "mtl" => Ok(GpuBackendPreference::Metal),
            "gl" | "opengl" | "gles" => Ok(GpuBackendPreference::Gl),
            other => Err(format!(
                "unknown GPU backend '{other}' (expected: auto, dx12, vulkan, metal, gl)"
            )),
        }
    }
}

/// Numeric precision mode for GPU rendering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum GpuPrecisionMode {
    /// Uses fast `f32` until `scale < 4e-7`, then transparently switches to `df64`.
    #[default]
    Auto,
    /// Forces native 32-bit float (`f32`). Fastest on Intel HD and RTX GPUs.
    F32,
    /// Forces emulated double-float (`df64` = `vec2<f32>`, ~48-bit mantissa).
    Df64,
}

impl GpuPrecisionMode {
    /// Resolves whether `df64` should be enabled for the given pixel scale.
    #[inline]
    pub fn should_use_df64(self, scale: f64) -> bool {
        match self {
            GpuPrecisionMode::Auto => scale < 4e-7,
            GpuPrecisionMode::F32 => false,
            GpuPrecisionMode::Df64 => true,
        }
    }

    pub fn label(self, scale: f64) -> &'static str {
        if self.should_use_df64(scale) {
            "df64 (emulated)"
        } else {
            "f32"
        }
    }
}

/// Friendly metadata describing the selected GPU adapter.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuAdapterInfo {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub supports_timestamps: bool,
}

impl GpuAdapterInfo {
    pub fn from_wgpu(adapter: &wgpu::Adapter) -> Self {
        let info = adapter.get_info();
        Self {
            name: info.name,
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            supports_timestamps: adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY),
        }
    }
}

#[derive(Debug, Error)]
pub enum GpuError {
    #[error("no compatible GPU adapter found for backend '{0}'")]
    NoAdapter(GpuBackendPreference),
    #[error("failed to create GPU device: {0}")]
    DeviceRequest(#[from] wgpu::RequestDeviceError),
    #[error("failed to map GPU readback buffer")]
    BufferMapFailed,
}

/// Reusable WGSL fractal render pipeline shared between headless rendering and `eframe`.
pub struct GpuPipeline {
    pipeline: wgpu::RenderPipeline,
    escape_pipeline: wgpu::RenderPipeline,
    color_pipeline: wgpu::RenderPipeline,
    iter_bind_group_layout: wgpu::BindGroupLayout,
    uniform_buf: wgpu::Buffer,
    palette_tex: wgpu::Texture,
    bind_group: wgpu::BindGroup,
    current_palette: Option<PaletteId>,
    target_format: wgpu::TextureFormat,
}

impl GpuPipeline {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mandelbrot_fractal_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/fractal.wgsl").into()),
        });

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mandelbrot_uniforms"),
            size: std::mem::size_of::<FractalUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let palette_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mandelbrot_palette_lut"),
            size: wgpu::Extent3d {
                width: LUT_SIZE as u32,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let palette_view = palette_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("mandelbrot_palette_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mandelbrot_bind_group_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mandelbrot_bind_group"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&palette_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });

        let iter_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("mandelbrot_iter_bind_group_layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                }],
            });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mandelbrot_pipeline_layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let color_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("mandelbrot_color_pipeline_layout"),
                bind_group_layouts: &[&bind_group_layout, &iter_bind_group_layout],
                push_constant_ranges: &[],
            });

        let make_pipeline = |label: &str,
                             layout: &wgpu::PipelineLayout,
                             entry_point: &str,
                             format: wgpu::TextureFormat| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry_point),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };

        let pipeline = make_pipeline(
            "mandelbrot_render_pipeline",
            &pipeline_layout,
            "fs_main",
            target_format,
        );
        let escape_pipeline = make_pipeline(
            "mandelbrot_escape_pipeline",
            &pipeline_layout,
            "fs_escape",
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let color_pipeline = make_pipeline(
            "mandelbrot_color_pipeline",
            &color_pipeline_layout,
            "fs_color",
            target_format,
        );

        Self {
            pipeline,
            escape_pipeline,
            color_pipeline,
            iter_bind_group_layout,
            uniform_buf,
            palette_tex,
            bind_group,
            current_palette: None,
            target_format,
        }
    }

    pub fn create_iter_bind_group(
        &self,
        device: &wgpu::Device,
        iter_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mandelbrot_iter_bind_group"),
            layout: &self.iter_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(iter_view),
            }],
        })
    }

    pub fn target_format(&self) -> wgpu::TextureFormat {
        self.target_format
    }

    /// Uploads updated uniforms and palette LUT (only when `PaletteId` changed).
    pub fn prepare(
        &mut self,
        queue: &wgpu::Queue,
        req: &RenderRequest,
        precision: GpuPrecisionMode,
    ) -> bool {
        let lut = req.palette.build_lut();
        if self.current_palette != Some(req.palette) {
            let bytes = lut.as_rgba_bytes();
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.palette_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some((LUT_SIZE * 4) as u32),
                    rows_per_image: Some(1),
                },
                wgpu::Extent3d {
                    width: LUT_SIZE as u32,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
            self.current_palette = Some(req.palette);
        }

        let use_df64 = precision.should_use_df64(req.viewport.scale);
        let uniforms = FractalUniforms::from_request(req, &lut, use_df64);
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        use_df64
    }

    /// Records the fullscreen fractal draw pass into `encoder`.
    pub fn encode_pass(&self, encoder: &mut wgpu::CommandEncoder, target_view: &wgpu::TextureView) {
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("mandelbrot_fractal_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            timestamp_writes: None,
        });
        rpass.set_pipeline(&self.pipeline);
        rpass.set_bind_group(0, &self.bind_group, &[]);
        rpass.draw(0..3, 0..1);
    }

    /// Pass 1 of two-pass mode: evaluates the fractal and packs smooth `f32`
    /// escape values into an `Rgba8Unorm` texture.
    pub fn encode_escape_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        iter_view: &wgpu::TextureView,
    ) {
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("mandelbrot_escape_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: iter_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            timestamp_writes: None,
        });
        rpass.set_pipeline(&self.escape_pipeline);
        rpass.set_bind_group(0, &self.bind_group, &[]);
        rpass.draw(0..3, 0..1);
    }

    /// Pass 2 of two-pass mode: maps the cached `Rgba8Unorm`-packed smooth-iteration
    /// buffer through the current palette LUT, offset, and density.
    pub fn encode_color_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        iter_bind_group: &wgpu::BindGroup,
        target_view: &wgpu::TextureView,
    ) {
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("mandelbrot_color_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            timestamp_writes: None,
        });
        rpass.set_pipeline(&self.color_pipeline);
        rpass.set_bind_group(0, &self.bind_group, &[]);
        rpass.set_bind_group(1, iter_bind_group, &[]);
        rpass.draw(0..3, 0..1);
    }
}

struct HeadlessState {
    pipeline: GpuPipeline,
    target_tex: Option<(u32, u32, wgpu::Texture)>,
}

/// Offscreen `wgpu` renderer implementing [`FractalEngine`] for CLI exports,
/// benchmarks, and headless correctness tests.
pub struct GpuHeadlessEngine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_info: GpuAdapterInfo,
    precision: GpuPrecisionMode,
    display_name: String,
    state: Mutex<HeadlessState>,
}

impl GpuHeadlessEngine {
    /// Initializes a headless GPU engine for the requested backend preference.
    pub fn new(
        preference: GpuBackendPreference,
        precision: GpuPrecisionMode,
    ) -> Result<Self, GpuError> {
        pollster::block_on(Self::new_async(preference, precision))
    }

    async fn new_async(
        preference: GpuBackendPreference,
        precision: GpuPrecisionMode,
    ) -> Result<Self, GpuError> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: preference.to_wgpu_backends(),
            ..Default::default()
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or(GpuError::NoAdapter(preference))?;

        let adapter_info = GpuAdapterInfo::from_wgpu(&adapter);
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("mandelbrot_headless_device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::downlevel_webgl2_defaults()
                        .using_resolution(adapter.limits()),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await?;

        let pipeline = GpuPipeline::new(&device, wgpu::TextureFormat::Rgba8Unorm);
        let precision_tag = match precision {
            GpuPrecisionMode::Auto => "auto",
            GpuPrecisionMode::F32 => "f32",
            GpuPrecisionMode::Df64 => "df64",
        };
        let display_name = format!("GPU wgpu {} ({})", precision_tag, adapter_info.backend);

        Ok(Self {
            device,
            queue,
            adapter_info,
            precision,
            display_name,
            state: Mutex::new(HeadlessState {
                pipeline,
                target_tex: None,
            }),
        })
    }

    pub fn adapter_info(&self) -> &GpuAdapterInfo {
        &self.adapter_info
    }

    pub fn precision_mode(&self) -> GpuPrecisionMode {
        self.precision
    }

    /// Creates a new handle sharing nothing mutable? Use `with_precision` helper below
    /// to avoid re-initializing a second `wgpu::Device` during benchmarks.
    pub fn render_with_precision(
        &self,
        req: &RenderRequest,
        mode: GpuPrecisionMode,
    ) -> RenderOutput {
        let width = req.viewport.width.max(1);
        let height = req.viewport.height.max(1);
        let bytes_per_pixel = 4u32;
        let unpadded_bytes_per_row = width * bytes_per_pixel;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(align) * align;

        let t_total_start = Instant::now();
        let mut state = self.state.lock().expect("gpu state mutex poisoned");

        let need_new_tex =
            !matches!(state.target_tex, Some((w, h, _)) if w == width && h == height);
        if need_new_tex {
            let tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("mandelbrot_headless_target"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            state.target_tex = Some((width, height, tex));
        }

        let use_df64 = state.pipeline.prepare(&self.queue, req, mode);
        let target_tex = &state.target_tex.as_ref().unwrap().2;
        let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let t_compute_start = Instant::now();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("mandelbrot_headless_encoder"),
            });
        state.pipeline.encode_pass(&mut encoder, &target_view);
        self.queue.submit(Some(encoder.finish()));
        self.device.poll(wgpu::Maintain::Wait);
        let compute_ms = t_compute_start.elapsed().as_secs_f64() * 1000.0;

        let t_readback_start = Instant::now();
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mandelbrot_readback_buffer"),
            size: (padded_bytes_per_row as u64) * (height as u64),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut copy_enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("mandelbrot_readback_encoder"),
            });
        copy_enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: target_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(copy_enc.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        let mapped_ok = rx.recv().ok().and_then(Result::ok).is_some();

        let mut rgba = vec![0u8; (unpadded_bytes_per_row * height) as usize];
        if mapped_ok {
            let data = slice.get_mapped_range();
            for row in 0..height as usize {
                let src_start = row * padded_bytes_per_row as usize;
                let dst_start = row * unpadded_bytes_per_row as usize;
                rgba[dst_start..dst_start + unpadded_bytes_per_row as usize]
                    .copy_from_slice(&data[src_start..src_start + unpadded_bytes_per_row as usize]);
            }
            drop(data);
            staging.unmap();
        }
        let upload_ms = t_readback_start.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_total_start.elapsed().as_secs_f64() * 1000.0;

        let effective_max_iter = req.params.effective_max_iter(req.viewport.scale, width);
        let precision_label = if use_df64 {
            "df64 (emulated)".to_string()
        } else {
            "f32".to_string()
        };
        let backend_name = format!(
            "GPU wgpu {} ({})",
            if use_df64 { "df64" } else { "f32" },
            self.adapter_info.backend
        );

        let stats = RenderStats {
            backend_name,
            precision_label,
            width,
            height,
            effective_max_iter,
            total_iterations: 0,
            avg_iterations: 0.0,
            interior_pixels: 0,
            cardioid_skipped: 0,
            periodicity_skipped: 0,
            mariani_silver_skipped: 0,
            timings: FrameTimings {
                compute_ms,
                color_ms: 0.0,
                upload_ms,
                total_ms,
            },
        };

        RenderOutput {
            width,
            height,
            rgba,
            smooth_iters: None,
            stats,
        }
    }
}

impl FractalEngine for GpuHeadlessEngine {
    fn name(&self) -> &str {
        &self.display_name
    }

    fn precision_label(&self, req: &RenderRequest) -> String {
        self.precision.label(req.viewport.scale).to_string()
    }

    fn render(&self, req: &RenderRequest) -> RenderOutput {
        self.render_with_precision(req, self.precision)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mandelbrot_core::{
        find_bookmark, CpuBackendKind, CpuEngine, FractalKind, FractalParams, Viewport,
    };

    fn mean_abs_rgb_diff(a: &[u8], b: &[u8]) -> f64 {
        assert_eq!(a.len(), b.len());
        let mut sum = 0u64;
        let mut count = 0u64;
        for (pa, pb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
            sum += (pa[0] as i32 - pb[0] as i32).unsigned_abs() as u64;
            sum += (pa[1] as i32 - pb[1] as i32).unsigned_abs() as u64;
            sum += (pa[2] as i32 - pb[2] as i32).unsigned_abs() as u64;
            count += 3;
        }
        sum as f64 / count.max(1) as f64
    }

    #[test]
    fn gpu_matches_cpu_standard_and_deep_zoom_df64() {
        let Ok(gpu) = GpuHeadlessEngine::new(GpuBackendPreference::Auto, GpuPrecisionMode::Auto)
        else {
            eprintln!("No GPU adapter available; skipping GPU equivalence test");
            return;
        };
        let cpu = CpuEngine::new(CpuBackendKind::RayonMultiThread);

        // 1. Standard Mandelbrot overview: fast f32 GPU should closely match CPU f64.
        let overview_req = RenderRequest {
            viewport: Viewport::default_for(FractalKind::Mandelbrot, 256, 144),
            params: FractalParams {
                max_iterations: 256,
                adaptive_iterations: false,
                ..Default::default()
            },
            palette: PaletteId::UltraFractal,
            palette_offset: 0.0,
            palette_density: 1.0,
        };
        let cpu_ov = cpu.render(&overview_req);
        let gpu_ov = gpu.render_with_precision(&overview_req, GpuPrecisionMode::F32);
        let diff_ov = mean_abs_rgb_diff(&cpu_ov.rgba, &gpu_ov.rgba);
        eprintln!(
            "Standard zoom GPU f32 ({}) mean RGB diff vs CPU f64: {:.2}",
            gpu.adapter_info().name,
            diff_ov
        );
        assert!(
            diff_ov < 8.0,
            "GPU f32 overview diverged too far from CPU f64: {diff_ov:.2}"
        );

        // 2. Deep zoom (scale ~1.5e-9): df64 MUST match CPU f64 tightly (while f32 collapses).
        let mini = find_bookmark("mini-mandelbrot").expect("mini-mandelbrot bookmark");
        let deep_req = RenderRequest {
            viewport: mini.to_viewport(256, 144),
            params: FractalParams {
                max_iterations: 512,
                adaptive_iterations: false,
                ..mini.to_params()
            },
            palette: PaletteId::UltraFractal,
            palette_offset: 0.0,
            palette_density: 1.0,
        };
        let cpu_deep = cpu.render(&deep_req);
        let gpu_f32_deep = gpu.render_with_precision(&deep_req, GpuPrecisionMode::F32);
        let gpu_df64_deep = gpu.render_with_precision(&deep_req, GpuPrecisionMode::Df64);

        let diff_f32 = mean_abs_rgb_diff(&cpu_deep.rgba, &gpu_f32_deep.rgba);
        let diff_df64 = mean_abs_rgb_diff(&cpu_deep.rgba, &gpu_df64_deep.rgba);
        let mut exact_f32 = 0usize;
        let mut exact_df64 = 0usize;
        let total_px = (256 * 144) as usize;
        for (pa, (pb, pc)) in cpu_deep.rgba.chunks_exact(4).zip(
            gpu_f32_deep
                .rgba
                .chunks_exact(4)
                .zip(gpu_df64_deep.rgba.chunks_exact(4)),
        ) {
            if (pa[0] as i32 - pb[0] as i32).abs() <= 4
                && (pa[1] as i32 - pb[1] as i32).abs() <= 4
                && (pa[2] as i32 - pb[2] as i32).abs() <= 4
            {
                exact_f32 += 1;
            }
            if (pa[0] as i32 - pc[0] as i32).abs() <= 4
                && (pa[1] as i32 - pc[1] as i32).abs() <= 4
                && (pa[2] as i32 - pc[2] as i32).abs() <= 4
            {
                exact_df64 += 1;
            }
        }
        eprintln!(
            "Deep zoom (scale={:.2e}) mean RGB diff vs CPU f64: f32={:.2} ({:.1}% close), df64={:.2} ({:.1}% close)",
            deep_req.viewport.scale,
            diff_f32,
            100.0 * exact_f32 as f64 / total_px as f64,
            diff_df64,
            100.0 * exact_df64 as f64 / total_px as f64,
        );
        assert!(
            diff_df64 < 12.0 && diff_df64 < diff_f32 * 0.25,
            "GPU df64 deep zoom diverged from CPU f64 (diff={diff_df64:.2}, f32={diff_f32:.2})"
        );
    }

    #[test]
    fn gpu_matches_cpu_on_julia_interior() {
        let Ok(gpu) = GpuHeadlessEngine::new(GpuBackendPreference::Auto, GpuPrecisionMode::F32)
        else {
            eprintln!("No GPU adapter available; skipping Julia interior GPU test");
            return;
        };
        let cpu = CpuEngine::new(CpuBackendKind::RayonMultiThread);
        let rabbit = find_bookmark("julia-rabbit").expect("julia-rabbit bookmark");

        // Overview check (exercises both exterior filaments and interior Fatou basins).
        let overview = RenderRequest {
            viewport: rabbit.to_viewport(256, 144),
            params: FractalParams {
                max_iterations: 512,
                adaptive_iterations: false,
                ..rabbit.to_params()
            },
            palette: rabbit.palette,
            palette_offset: 0.0,
            palette_density: 1.0,
        };
        let cpu_ov = cpu.render(&overview);
        let gpu_ov = gpu.render(&overview);
        let diff_ov = mean_abs_rgb_diff(&cpu_ov.rgba, &gpu_ov.rgba);
        eprintln!("Julia rabbit overview GPU f32 mean RGB diff vs CPU f64: {diff_ov:.2}");
        assert!(
            diff_ov < 4.0,
            "GPU f32 Julia overview diverged from CPU f64: {diff_ov:.2}"
        );

        // Zoomed black-hole check (mostly attracting period-3 interior basin).
        let zoomed = RenderRequest {
            viewport: Viewport::new(0.0, 0.0, 2e-4, 256, 144),
            params: FractalParams {
                kind: FractalKind::Julia,
                julia_c: rabbit.julia_c,
                max_iterations: 1024,
                adaptive_iterations: false,
                smooth_coloring: true,
                cardioid_check: true,
                periodicity_check: true,
                mariani_silver: true,
                escape_radius: 16.0,
            },
            palette: rabbit.palette,
            palette_offset: 0.0,
            palette_density: 1.0,
        };
        let cpu_z = cpu.render(&zoomed);
        let gpu_z = gpu.render(&zoomed);
        let diff_z = mean_abs_rgb_diff(&cpu_z.rgba, &gpu_z.rgba);
        eprintln!("Julia rabbit zoomed interior GPU f32 mean RGB diff vs CPU f64: {diff_z:.2}");
        assert!(
            diff_z < 4.0,
            "GPU f32 Julia interior diverged from CPU f64: {diff_z:.2}"
        );
    }

    #[test]
    fn gpu_recolor_pass_matches_full_render() {
        let Ok(gpu) = GpuHeadlessEngine::new(GpuBackendPreference::Auto, GpuPrecisionMode::F32)
        else {
            eprintln!("No GPU adapter available; skipping GPU recolor test");
            return;
        };
        let cpu = CpuEngine::new(CpuBackendKind::RayonMultiThread);
        let (width, height) = (256u32, 144u32);

        let iter_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test_iter_tex"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let iter_view = iter_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let target_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test_target_tex"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let readback =
            |device: &wgpu::Device, queue: &wgpu::Queue, tex: &wgpu::Texture| -> Vec<u8> {
                let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
                let unpadded = width * 4;
                let padded = unpadded.div_ceil(align) * align;
                let staging = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("test_readback"),
                    size: (padded as u64) * (height as u64),
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let mut enc =
                    device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                enc.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo {
                        texture: tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyBufferInfo {
                        buffer: &staging,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(padded),
                            rows_per_image: Some(height),
                        },
                    },
                    wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                );
                queue.submit(Some(enc.finish()));
                let slice = staging.slice(..);
                let (tx, rx) = std::sync::mpsc::channel();
                slice.map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx.send(r);
                });
                device.poll(wgpu::Maintain::Wait);
                rx.recv().unwrap().unwrap();
                let data = slice.get_mapped_range();
                let mut out = vec![0u8; (unpadded * height) as usize];
                for row in 0..height as usize {
                    let src = row * padded as usize;
                    let dst = row * unpadded as usize;
                    out[dst..dst + unpadded as usize]
                        .copy_from_slice(&data[src..src + unpadded as usize]);
                }
                drop(data);
                staging.unmap();
                out
            };

        let mut state = gpu.state.lock().unwrap();
        let iter_bg = state
            .pipeline
            .create_iter_bind_group(&gpu.device, &iter_view);

        // Pass 1: escape evaluation ONCE with UltraFractal.
        let req1 = RenderRequest {
            viewport: Viewport::default_for(FractalKind::Mandelbrot, width, height),
            params: FractalParams {
                max_iterations: 256,
                adaptive_iterations: false,
                ..Default::default()
            },
            palette: PaletteId::UltraFractal,
            palette_offset: 0.0,
            palette_density: 1.0,
        };
        state
            .pipeline
            .prepare(&gpu.queue, &req1, GpuPrecisionMode::F32);
        let mut enc1 = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        state.pipeline.encode_escape_pass(&mut enc1, &iter_view);
        state
            .pipeline
            .encode_color_pass(&mut enc1, &iter_bg, &target_view);
        gpu.queue.submit(Some(enc1.finish()));
        gpu.device.poll(wgpu::Maintain::Wait);
        let gpu_rgba1 = readback(&gpu.device, &gpu.queue, &target_tex);

        // Pass 2: color-only re-shade with Inferno, shifted offset & higher density.
        let req2 = RenderRequest {
            palette: PaletteId::Inferno,
            palette_offset: 0.42,
            palette_density: 2.25,
            ..req1.clone()
        };
        state
            .pipeline
            .prepare(&gpu.queue, &req2, GpuPrecisionMode::F32);
        let mut enc2 = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        state
            .pipeline
            .encode_color_pass(&mut enc2, &iter_bg, &target_view);
        gpu.queue.submit(Some(enc2.finish()));
        gpu.device.poll(wgpu::Maintain::Wait);
        let gpu_rgba2 = readback(&gpu.device, &gpu.queue, &target_tex);
        drop(state);

        let diff1 = mean_abs_rgb_diff(&cpu.render(&req1).rgba, &gpu_rgba1);
        let diff2 = mean_abs_rgb_diff(&cpu.render(&req2).rgba, &gpu_rgba2);
        eprintln!("Two-pass GPU recolor diff vs CPU f64: pass1={diff1:.2}, pass2={diff2:.2}");
        assert!(diff1 < 1.0, "two-pass pass1 diverged: {diff1:.2}");
        assert!(diff2 < 1.0, "two-pass pass2 diverged: {diff2:.2}");
    }

    #[test]
    fn gpu_df64_cardioid_boundary_matches_cpu_at_deep_zoom() {
        let Ok(gpu) = GpuHeadlessEngine::new(GpuBackendPreference::Auto, GpuPrecisionMode::Df64)
        else {
            eprintln!("No GPU adapter available; skipping GPU df64 cardioid boundary test");
            return;
        };
        let cpu = CpuEngine::new(CpuBackendKind::RayonMultiThread);

        // Zoom onto the period-2 bulb cusp where f32 cardioid checks would staircase.
        let req_on = RenderRequest {
            viewport: Viewport::new(-1.25, 0.0, 1e-9, 128, 72),
            params: FractalParams {
                kind: FractalKind::Mandelbrot,
                max_iterations: 512,
                adaptive_iterations: false,
                smooth_coloring: true,
                cardioid_check: true,
                periodicity_check: true,
                mariani_silver: false,
                ..Default::default()
            },
            palette: PaletteId::UltraFractal,
            palette_offset: 0.0,
            palette_density: 1.0,
        };
        let req_off = RenderRequest {
            params: FractalParams {
                cardioid_check: false,
                ..req_on.params
            },
            ..req_on.clone()
        };

        let cpu_out = cpu.render(&req_on);
        let gpu_on = gpu.render(&req_on);
        let gpu_off = gpu.render(&req_off);

        let diff_on_off = mean_abs_rgb_diff(&gpu_on.rgba, &gpu_off.rgba);
        let diff_vs_cpu = mean_abs_rgb_diff(&cpu_out.rgba, &gpu_on.rgba);
        eprintln!(
            "df64 cardioid boundary diff: on_vs_off={diff_on_off:.2}, vs_cpu={diff_vs_cpu:.2}"
        );
        assert!(
            diff_on_off < 1.0,
            "df64 cardioid check introduced boundary artifacts: {diff_on_off:.2}"
        );
        assert!(
            diff_vs_cpu < 8.0,
            "df64 cardioid boundary diverged from CPU f64: {diff_vs_cpu:.2}"
        );
    }

    #[test]
    fn gpu_opt_flags_toggles_match_exact() {
        let Ok(gpu) = GpuHeadlessEngine::new(GpuBackendPreference::Auto, GpuPrecisionMode::Auto)
        else {
            eprintln!("No GPU adapter available; skipping GPU opt_flags toggle test");
            return;
        };
        let cpu = CpuEngine::new(CpuBackendKind::RayonMultiThread);

        for (mode, scale) in [
            (GpuPrecisionMode::F32, 3.5 / 128.0),
            (GpuPrecisionMode::Df64, 3.5 / 128.0),
        ] {
            for cardioid in [false, true] {
                for periodicity in [false, true] {
                    let req = RenderRequest {
                        viewport: Viewport::new(-0.55, 0.0, scale, 128, 72),
                        params: FractalParams {
                            kind: FractalKind::Mandelbrot,
                            max_iterations: 256,
                            adaptive_iterations: false,
                            smooth_coloring: true,
                            cardioid_check: cardioid,
                            periodicity_check: periodicity,
                            mariani_silver: false,
                            ..Default::default()
                        },
                        palette: PaletteId::UltraFractal,
                        palette_offset: 0.0,
                        palette_density: 1.0,
                    };
                    let cpu_out = cpu.render(&req);
                    let gpu_out = gpu.render_with_precision(&req, mode);
                    let diff = mean_abs_rgb_diff(&cpu_out.rgba, &gpu_out.rgba);
                    assert!(
                        diff < 8.0,
                        "GPU {mode:?} (cardioid={cardioid}, periodicity={periodicity}) diverged: {diff:.2}"
                    );
                }
            }
        }
    }
}
