use egui::{
    Color32, ColorImage, CornerRadius, Key, Pos2, Rect, RichText, Sense, Stroke, TextureHandle,
    TextureId, TextureOptions, Vec2,
};
use mandelbrot_core::{
    recolor_smooth_iters, save_rgba_image, BenchmarkRow, Complex64, CpuBackendKind, CpuEngine,
    FractalEngine, FractalKind, FractalParams, FrameHistory, FrameTimings, PaletteId,
    PerturbationEngine, RenderOutput, RenderRequest, RenderStats, Viewport, BOOKMARKS,
};
use mandelbrot_gpu::{
    GpuAdapterInfo, GpuBackendPreference, GpuHeadlessEngine, GpuPipeline, GpuPrecisionMode,
};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use crate::i18n::Language;
use crate::ui::perf_panel;

/// Selectable compute backend inside the GUI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum ActiveBackend {
    /// Automatically chooses GPU `df64` on macOS Metal across the full non-deep
    /// range, GPU `f32` for normal zoom on other platforms (GPU `df64` on discrete
    /// GPUs or CPU AVX2+FMA `f64` on integrated GPUs for medium deep zoom), and
    /// CPU Perturbation (`FBig` + `f64 δ`) automatically below `scale = 1e-13`.
    #[default]
    SmartAuto,
    CpuScalar,
    CpuRayon,
    CpuAvx2,
    CpuPerturbation,
    GpuAuto,
    GpuF32,
    GpuDf64,
}

impl ActiveBackend {
    pub const ALL: [ActiveBackend; 8] = [
        ActiveBackend::SmartAuto,
        ActiveBackend::GpuAuto,
        ActiveBackend::GpuF32,
        ActiveBackend::GpuDf64,
        ActiveBackend::CpuAvx2,
        ActiveBackend::CpuPerturbation,
        ActiveBackend::CpuRayon,
        ActiveBackend::CpuScalar,
    ];

    pub fn display_name(self) -> &'static str {
        match self {
            ActiveBackend::SmartAuto => "Smart Auto (GPU / CPU / Deep)",
            ActiveBackend::CpuScalar => "CPU Scalar 1T (f64)",
            ActiveBackend::CpuRayon => "CPU Rayon (f64)",
            ActiveBackend::CpuAvx2 => "CPU AVX2+FMA (f64)",
            ActiveBackend::CpuPerturbation => "CPU Perturbation (Deep FBig)",
            ActiveBackend::GpuAuto => "GPU wgpu Auto (f32/df64)",
            ActiveBackend::GpuF32 => "GPU wgpu Fast (f32)",
            ActiveBackend::GpuDf64 => "GPU wgpu Deep (df64)",
        }
    }

    pub fn is_gpu_only(self) -> bool {
        matches!(
            self,
            ActiveBackend::GpuAuto | ActiveBackend::GpuF32 | ActiveBackend::GpuDf64
        )
    }

    pub fn is_gpu_preferred(self) -> bool {
        matches!(
            self,
            ActiveBackend::SmartAuto
                | ActiveBackend::GpuAuto
                | ActiveBackend::GpuF32
                | ActiveBackend::GpuDf64
        )
    }

    pub fn gpu_precision(self) -> GpuPrecisionMode {
        match self {
            ActiveBackend::GpuF32 => GpuPrecisionMode::F32,
            ActiveBackend::GpuDf64 => GpuPrecisionMode::Df64,
            _ => GpuPrecisionMode::Auto,
        }
    }

    pub fn cpu_kind(self) -> CpuBackendKind {
        match self {
            ActiveBackend::CpuScalar => CpuBackendKind::ScalarSingleThread,
            ActiveBackend::CpuRayon => CpuBackendKind::RayonMultiThread,
            _ => CpuBackendKind::SimdAvx2Rayon,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
enum ExportPreset {
    #[default]
    CurrentWindow,
    Hd1080,
    Qhd1440,
    Uhd4k,
}

impl ExportPreset {
    const ALL: [ExportPreset; 4] = [
        ExportPreset::CurrentWindow,
        ExportPreset::Hd1080,
        ExportPreset::Qhd1440,
        ExportPreset::Uhd4k,
    ];

    fn dimensions(self, current: (u32, u32)) -> (u32, u32) {
        match self {
            ExportPreset::CurrentWindow => current,
            ExportPreset::Hd1080 => (1920, 1080),
            ExportPreset::Qhd1440 => (2560, 1440),
            ExportPreset::Uhd4k => (3840, 2160),
        }
    }

    fn label(self, current_label: &str) -> &str {
        match self {
            ExportPreset::CurrentWindow => current_label,
            ExportPreset::Hd1080 => "1920×1080 (Full HD)",
            ExportPreset::Qhd1440 => "2560×1440 (2K QHD)",
            ExportPreset::Uhd4k => "3840×2160 (4K UHD)",
        }
    }
}

fn default_true() -> bool {
    true
}

/// Persisted user preferences saved across sessions via `eframe` storage.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersistedSettings {
    language: Language,
    backend: ActiveBackend,
    palette: PaletteId,
    adaptive_iterations: bool,
    smooth_coloring: bool,
    #[serde(default = "default_true")]
    cardioid_check: bool,
    #[serde(default = "default_true")]
    periodicity_check: bool,
    #[serde(default = "default_true")]
    mariani_silver: bool,
    fast_preview: bool,
    show_hud: bool,
    show_perf_panel: bool,
    show_controls: bool,
}

impl Default for PersistedSettings {
    fn default() -> Self {
        Self {
            language: Language::detect_system(),
            backend: ActiveBackend::SmartAuto,
            palette: PaletteId::UltraFractal,
            adaptive_iterations: true,
            smooth_coloring: true,
            cardioid_check: true,
            periodicity_check: true,
            mariani_silver: true,
            fast_preview: true,
            show_hud: true,
            show_perf_panel: false,
            show_controls: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CpuEngineChoice {
    Standard(CpuBackendKind),
    Perturbation,
}

fn resolve_backend_choice(
    backend: ActiveBackend,
    needs_deep: bool,
    scale: f64,
    gpu_info: Option<&GpuAdapterInfo>,
) -> (bool, GpuPrecisionMode, CpuEngineChoice) {
    match backend {
        ActiveBackend::SmartAuto => {
            if needs_deep {
                return (false, GpuPrecisionMode::Auto, CpuEngineChoice::Perturbation);
            }
            if let Some(info) = gpu_info {
                if info.backend == "Metal" {
                    (
                        true,
                        GpuPrecisionMode::Df64,
                        CpuEngineChoice::Standard(CpuBackendKind::SimdAvx2Rayon),
                    )
                } else if scale >= 4e-7 {
                    (
                        true,
                        GpuPrecisionMode::F32,
                        CpuEngineChoice::Standard(CpuBackendKind::SimdAvx2Rayon),
                    )
                } else if info.device_type == "DiscreteGpu" {
                    (
                        true,
                        GpuPrecisionMode::Df64,
                        CpuEngineChoice::Standard(CpuBackendKind::SimdAvx2Rayon),
                    )
                } else {
                    (
                        false,
                        GpuPrecisionMode::Auto,
                        CpuEngineChoice::Standard(CpuBackendKind::SimdAvx2Rayon),
                    )
                }
            } else {
                (
                    false,
                    GpuPrecisionMode::Auto,
                    CpuEngineChoice::Standard(CpuBackendKind::SimdAvx2Rayon),
                )
            }
        }
        ActiveBackend::CpuPerturbation => {
            (false, GpuPrecisionMode::Auto, CpuEngineChoice::Perturbation)
        }
        ActiveBackend::GpuAuto | ActiveBackend::GpuF32 | ActiveBackend::GpuDf64 => {
            if gpu_info.is_some() {
                (
                    true,
                    backend.gpu_precision(),
                    CpuEngineChoice::Standard(backend.cpu_kind()),
                )
            } else {
                (
                    false,
                    GpuPrecisionMode::Auto,
                    CpuEngineChoice::Standard(CpuBackendKind::SimdAvx2Rayon),
                )
            }
        }
        ActiveBackend::CpuScalar | ActiveBackend::CpuRayon | ActiveBackend::CpuAvx2 => (
            false,
            GpuPrecisionMode::Auto,
            CpuEngineChoice::Standard(backend.cpu_kind()),
        ),
    }
}

struct CpuJob {
    generation: u64,
    backend: CpuEngineChoice,
    request: RenderRequest,
}

struct CpuResult {
    generation: u64,
    output: RenderOutput,
}

struct GpuTimingEvent {
    submit_ms: f64,
    gpu_ms: f64,
    width: u32,
    height: u32,
    backend_name: String,
    precision_label: String,
    effective_max_iter: u32,
    color_only: bool,
}

struct GpuState {
    render_state: eframe::egui_wgpu::RenderState,
    pipeline: GpuPipeline,
    target_tex: wgpu::Texture,
    target_view: wgpu::TextureView,
    iter_tex: wgpu::Texture,
    iter_view: wgpu::TextureView,
    iter_bind_group: wgpu::BindGroup,
    has_valid_iter: bool,
    egui_tex_id: TextureId,
    width: u32,
    height: u32,
    info: GpuAdapterInfo,
}

impl GpuState {
    fn new(render_state: eframe::egui_wgpu::RenderState) -> Self {
        let info = GpuAdapterInfo::from_wgpu(&render_state.adapter);
        let pipeline = GpuPipeline::new(&render_state.device, wgpu::TextureFormat::Rgba8Unorm);
        let (width, height) = (1, 1);
        let (target_tex, target_view) = create_target_texture(&render_state.device, width, height);
        let (iter_tex, iter_view) = create_iter_texture(&render_state.device, width, height);
        let iter_bind_group = pipeline.create_iter_bind_group(&render_state.device, &iter_view);
        let egui_tex_id = render_state.renderer.write().register_native_texture(
            &render_state.device,
            &target_view,
            wgpu::FilterMode::Linear,
        );
        Self {
            render_state,
            pipeline,
            target_tex,
            target_view,
            iter_tex,
            iter_view,
            iter_bind_group,
            has_valid_iter: false,
            egui_tex_id,
            width,
            height,
            info,
        }
    }

    fn ensure_size(&mut self, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if self.width == w && self.height == h {
            return;
        }
        let (tex, view) = create_target_texture(&self.render_state.device, w, h);
        let (iter_tex, iter_view) = create_iter_texture(&self.render_state.device, w, h);
        let iter_bind_group = self
            .pipeline
            .create_iter_bind_group(&self.render_state.device, &iter_view);
        self.render_state
            .renderer
            .write()
            .update_egui_texture_from_wgpu_texture(
                &self.render_state.device,
                &view,
                wgpu::FilterMode::Linear,
                self.egui_tex_id,
            );
        self.target_tex = tex;
        self.target_view = view;
        self.iter_tex = iter_tex;
        self.iter_view = iter_view;
        self.iter_bind_group = iter_bind_group;
        self.has_valid_iter = false;
        self.width = w;
        self.height = h;
    }

    #[allow(clippy::too_many_arguments)]
    fn render(
        &mut self,
        req: &RenderRequest,
        precision: GpuPrecisionMode,
        color_only: bool,
        in_flight: &Arc<AtomicBool>,
        timing_tx: &Sender<GpuTimingEvent>,
        egui_ctx: &egui::Context,
    ) {
        let w = req.viewport.width.max(1);
        let h = req.viewport.height.max(1);
        self.ensure_size(w, h);
        let do_color_only = color_only && self.has_valid_iter;

        let t0 = Instant::now();
        let use_df64 = self
            .pipeline
            .prepare(&self.render_state.queue, req, precision);
        let mut encoder =
            self.render_state
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("mandelbrot_gui_encoder"),
                });
        if !do_color_only {
            self.pipeline
                .encode_escape_pass(&mut encoder, &self.iter_view);
            self.has_valid_iter = true;
        }
        self.pipeline
            .encode_color_pass(&mut encoder, &self.iter_bind_group, &self.target_view);
        self.render_state.queue.submit(Some(encoder.finish()));
        let submit_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let submitted_at = Instant::now();

        let backend_name = format!(
            "GPU wgpu {} ({})",
            if use_df64 { "df64" } else { "f32" },
            self.info.backend
        );
        let precision_label = if use_df64 {
            "df64 (emulated)".to_string()
        } else {
            "f32".to_string()
        };
        let effective_max_iter = req.params.effective_max_iter(req.viewport.scale, w);

        in_flight.store(true, Ordering::SeqCst);
        let flag = Arc::clone(in_flight);
        let tx = timing_tx.clone();
        let ctx = egui_ctx.clone();
        self.render_state.queue.on_submitted_work_done(move || {
            let gpu_ms = submitted_at.elapsed().as_secs_f64() * 1000.0;
            flag.store(false, Ordering::SeqCst);
            let _ = tx.send(GpuTimingEvent {
                submit_ms,
                gpu_ms,
                width: w,
                height: h,
                backend_name,
                precision_label,
                effective_max_iter,
                color_only: do_color_only,
            });
            ctx.request_repaint();
        });
    }
}

fn create_iter_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("mandelbrot_gui_iter"),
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
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn create_target_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("mandelbrot_gui_target"),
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
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

pub struct MandelbrotApp {
    language: Language,
    backend: ActiveBackend,
    gpu_pref: GpuBackendPreference,
    viewport: Viewport,
    params: FractalParams,
    palette: PaletteId,
    palette_offset: f32,
    palette_density: f32,
    animate_palette: bool,

    // UI state
    show_controls: bool,
    show_perf_panel: bool,
    show_hud: bool,
    show_help: bool,
    fast_preview: bool,
    export_preset: ExportPreset,
    status_toast: Option<(String, Instant)>,

    // Progressive interaction state
    last_input_at: Option<Instant>,
    preview_resolution_scale: f32,
    last_full_res_ms: f64,
    last_rendered_is_gpu: bool,

    // Interactive Julia inset preview
    julia_preview_enabled: bool,
    julia_locked: bool,
    julia_preview_c: Complex64,
    julia_preview_tex: Option<TextureHandle>,
    julia_preview_smooth: Option<Vec<f32>>,
    julia_preview_dirty: bool,
    julia_preview_color_dirty: bool,
    saved_mandelbrot_viewport: Option<Viewport>,

    // Cursor info
    cursor_complex: Option<Complex64>,
    last_canvas_size: Vec2,

    // Backends
    gpu: Option<GpuState>,
    gpu_in_flight: Arc<AtomicBool>,
    gpu_timing_tx: Sender<GpuTimingEvent>,
    gpu_timing_rx: Receiver<GpuTimingEvent>,
    cpu_tx: Sender<CpuJob>,
    cpu_rx: Receiver<CpuResult>,
    cpu_gen: Arc<AtomicU64>,
    cpu_tex: Option<TextureHandle>,
    cached_cpu_smooth: Option<(u32, u32, u32, Vec<f32>)>,
    cpu_pending: bool,
    fractal_dirty: bool,
    color_dirty: bool,

    // Performance telemetry
    last_stats: RenderStats,
    history: FrameHistory,
    bench_rx: Option<Receiver<Vec<BenchmarkRow>>>,
    bench_rows: Vec<BenchmarkRow>,
    last_frame_instant: Instant,
}

impl MandelbrotApp {
    pub fn new(cc: &eframe::CreationContext<'_>, gpu_pref: GpuBackendPreference) -> Self {
        let mut settings: PersistedSettings = cc
            .storage
            .and_then(|s| eframe::get_value(s, eframe::APP_KEY))
            .unwrap_or_default();

        let gpu = cc.wgpu_render_state.clone().map(GpuState::new);
        if gpu.is_none() && settings.backend.is_gpu_only() {
            settings.backend = ActiveBackend::CpuAvx2;
        }

        let (gpu_timing_tx, gpu_timing_rx) = mpsc::channel::<GpuTimingEvent>();
        let gpu_in_flight = Arc::new(AtomicBool::new(false));
        let (job_tx, job_rx) = mpsc::channel::<CpuJob>();
        let (res_tx, res_rx) = mpsc::channel::<CpuResult>();
        let gen = Arc::new(AtomicU64::new(0));
        let worker_gen = Arc::clone(&gen);
        let egui_ctx = cc.egui_ctx.clone();

        thread::Builder::new()
            .name("mandelbrot-cpu-worker".to_string())
            .spawn(move || {
                while let Ok(mut job) = job_rx.recv() {
                    // Drain stale queued requests so only the newest viewport is rendered.
                    while let Ok(newer) = job_rx.try_recv() {
                        job = newer;
                    }
                    if job.generation < worker_gen.load(Ordering::Relaxed) {
                        continue;
                    }
                    let output = match job.backend {
                        CpuEngineChoice::Standard(kind) => {
                            CpuEngine::new(kind).render(&job.request)
                        }
                        CpuEngineChoice::Perturbation => {
                            PerturbationEngine::new().render(&job.request)
                        }
                    };
                    if job.generation >= worker_gen.load(Ordering::Relaxed) {
                        let _ = res_tx.send(CpuResult {
                            generation: job.generation,
                            output,
                        });
                        egui_ctx.request_repaint();
                    }
                }
            })
            .expect("failed to spawn CPU render worker");

        let params = FractalParams {
            kind: FractalKind::Mandelbrot,
            julia_c: Complex64::new(-0.8, 0.156),
            max_iterations: 512,
            adaptive_iterations: settings.adaptive_iterations,
            smooth_coloring: settings.smooth_coloring,
            cardioid_check: settings.cardioid_check,
            periodicity_check: settings.periodicity_check,
            mariani_silver: settings.mariani_silver,
            escape_radius: 16.0,
        };
        let viewport = Viewport::default_for(params.kind, 1280, 720);

        Self {
            language: settings.language,
            backend: settings.backend,
            gpu_pref,
            viewport,
            params,
            palette: settings.palette,
            palette_offset: 0.0,
            palette_density: 1.0,
            animate_palette: false,
            show_controls: settings.show_controls,
            show_perf_panel: settings.show_perf_panel,
            show_hud: settings.show_hud,
            show_help: false,
            fast_preview: settings.fast_preview,
            export_preset: ExportPreset::CurrentWindow,
            status_toast: None,
            last_input_at: None,
            preview_resolution_scale: 1.0,
            last_full_res_ms: 0.0,
            last_rendered_is_gpu: gpu.is_some() && settings.backend.is_gpu_preferred(),
            julia_preview_enabled: true,
            julia_locked: false,
            julia_preview_c: Complex64::new(-0.8, 0.156),
            julia_preview_tex: None,
            julia_preview_smooth: None,
            julia_preview_dirty: true,
            julia_preview_color_dirty: false,
            saved_mandelbrot_viewport: None,
            cursor_complex: None,
            last_canvas_size: Vec2::new(1280.0, 720.0),
            gpu,
            gpu_in_flight,
            gpu_timing_tx,
            gpu_timing_rx,
            cpu_tx: job_tx,
            cpu_rx: res_rx,
            cpu_gen: gen,
            cpu_tex: None,
            cached_cpu_smooth: None,
            cpu_pending: false,
            fractal_dirty: true,
            color_dirty: false,
            last_stats: RenderStats::default(),
            history: FrameHistory::new(120),
            bench_rx: None,
            bench_rows: Vec::new(),
            last_frame_instant: Instant::now(),
        }
    }

    fn current_request(&self) -> RenderRequest {
        RenderRequest {
            viewport: self.viewport.clone(),
            params: self.params,
            palette: self.palette,
            palette_offset: self.palette_offset,
            palette_density: self.palette_density,
        }
    }

    /// Returns a request with raster size scaled by `res_scale` while preserving
    /// the exact complex-plane framing.
    fn scaled_request(&self, res_scale: f32) -> RenderRequest {
        let mut req = self.current_request();
        if (res_scale - 1.0).abs() > 0.01 {
            let new_w = ((self.viewport.width as f32) * res_scale).round().max(64.0) as u32;
            let new_h = ((self.viewport.height as f32) * res_scale)
                .round()
                .max(64.0) as u32;
            req.viewport = self.viewport.scaled_to_resolution(new_w, new_h);
        }
        req
    }

    /// Resolves `(use_gpu, gpu_precision, cpu_choice)` for the current viewport and backend setting.
    fn resolve_backend(&self) -> (bool, GpuPrecisionMode, CpuEngineChoice) {
        resolve_backend_choice(
            self.backend,
            self.viewport.needs_deep_precision(),
            self.viewport.scale,
            self.gpu.as_ref().map(|g| &g.info),
        )
    }

    /// Chooses interactive render resolution scale (`1.0`, `0.5`, or `0.35`).
    fn interactive_res_scale(&self) -> f32 {
        if !self.fast_preview {
            return 1.0;
        }
        let actively_interacting = self
            .last_input_at
            .map(|t| t.elapsed() < Duration::from_millis(120))
            .unwrap_or(false);
        if !actively_interacting {
            return 1.0;
        }
        if self.last_full_res_ms > 80.0 {
            0.35
        } else if self.last_full_res_ms > 20.0 {
            0.5
        } else {
            1.0
        }
    }

    fn note_interaction(&mut self) {
        self.last_input_at = Some(Instant::now());
        self.fractal_dirty = true;
    }

    fn set_toast(&mut self, msg: String) {
        self.status_toast = Some((msg, Instant::now()));
    }

    fn mark_dirty(&mut self) {
        self.fractal_dirty = true;
    }

    fn mark_color_dirty(&mut self) {
        self.color_dirty = true;
        self.julia_preview_color_dirty = true;
    }

    fn switch_fractal(&mut self, kind: FractalKind) {
        if self.params.kind == kind {
            return;
        }
        if self.params.kind == FractalKind::Mandelbrot && kind == FractalKind::Julia {
            self.saved_mandelbrot_viewport = Some(self.viewport.clone());
        }
        self.params.kind = kind;
        self.viewport = if kind == FractalKind::Mandelbrot {
            self.saved_mandelbrot_viewport
                .take()
                .map(|mut vp| {
                    vp.resize(self.viewport.width, self.viewport.height);
                    vp
                })
                .unwrap_or_else(|| {
                    Viewport::default_for(kind, self.viewport.width, self.viewport.height)
                })
        } else {
            Viewport::default_for(kind, self.viewport.width, self.viewport.height)
        };
        self.mark_dirty();
    }

    fn submit_cpu_job(&mut self, cpu_choice: CpuEngineChoice, res_scale: f32) {
        let gen = self.cpu_gen.fetch_add(1, Ordering::Relaxed) + 1;
        let _ = self.cpu_tx.send(CpuJob {
            generation: gen,
            backend: cpu_choice,
            request: self.scaled_request(res_scale),
        });
        self.preview_resolution_scale = res_scale;
        self.cpu_pending = true;
        self.fractal_dirty = false;
        self.color_dirty = false;
    }

    fn poll_gpu_timings(&mut self, ctx: &egui::Context) {
        if let Some(gpu) = &self.gpu {
            gpu.render_state.device.poll(wgpu::Maintain::Poll);
        }
        while let Ok(ev) = self.gpu_timing_rx.try_recv() {
            let (compute_ms, color_ms) = if ev.color_only {
                (0.0, ev.gpu_ms)
            } else {
                (ev.gpu_ms, 0.0)
            };
            let timings = FrameTimings {
                compute_ms,
                color_ms,
                upload_ms: ev.submit_ms,
                total_ms: ev.submit_ms + ev.gpu_ms,
            };
            if !ev.color_only && (self.preview_resolution_scale - 1.0).abs() < 0.01 {
                self.last_full_res_ms = timings.total_ms;
            }
            let stats = RenderStats {
                backend_name: ev.backend_name,
                precision_label: ev.precision_label,
                width: ev.width,
                height: ev.height,
                effective_max_iter: ev.effective_max_iter,
                total_iterations: 0,
                avg_iterations: 0.0,
                interior_pixels: 0,
                cardioid_skipped: 0,
                periodicity_skipped: 0,
                mariani_silver_skipped: 0,
                timings,
            };
            self.last_rendered_is_gpu = true;
            self.history.push(timings);
            self.last_stats = stats;
        }
        if self.gpu_in_flight.load(Ordering::SeqCst) {
            ctx.request_repaint();
        }
    }

    fn poll_cpu_results(&mut self, ctx: &egui::Context) {
        let latest_gen = self.cpu_gen.load(Ordering::Relaxed);
        while let Ok(res) = self.cpu_rx.try_recv() {
            if res.generation < latest_gen {
                continue;
            }
            let t_upload = Instant::now();
            let image = ColorImage::from_rgba_unmultiplied(
                [res.output.width as usize, res.output.height as usize],
                &res.output.rgba,
            );
            match &mut self.cpu_tex {
                Some(handle) => handle.set(image, TextureOptions::LINEAR),
                None => {
                    self.cpu_tex =
                        Some(ctx.load_texture("mandelbrot_cpu", image, TextureOptions::LINEAR));
                }
            }
            let upload_ms = t_upload.elapsed().as_secs_f64() * 1000.0;
            let mut stats = res.output.stats;
            stats.timings.upload_ms = upload_ms;
            stats.timings.total_ms += upload_ms;
            if let Some(smooth) = res.output.smooth_iters {
                self.cached_cpu_smooth = Some((
                    res.output.width,
                    res.output.height,
                    stats.effective_max_iter,
                    smooth,
                ));
            }
            if (self.preview_resolution_scale - 1.0).abs() < 0.01 {
                self.last_full_res_ms = stats.timings.total_ms;
            }
            self.last_rendered_is_gpu = false;
            self.history.push(stats.timings);
            self.last_stats = stats;
            self.cpu_pending = false;
        }
    }

    fn recolor_cpu_cached(&mut self, ctx: &egui::Context) -> bool {
        let Some((w, h, max_iter, ref smooth)) = self.cached_cpu_smooth else {
            return false;
        };
        let (rgba, color_ms) = recolor_smooth_iters(
            smooth,
            self.palette,
            max_iter,
            self.palette_offset,
            self.palette_density,
            true,
        );
        let t_upload = Instant::now();
        let image = ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &rgba);
        match &mut self.cpu_tex {
            Some(handle) => handle.set(image, TextureOptions::LINEAR),
            None => {
                self.cpu_tex =
                    Some(ctx.load_texture("mandelbrot_cpu", image, TextureOptions::LINEAR));
            }
        }
        let upload_ms = t_upload.elapsed().as_secs_f64() * 1000.0;
        let timings = FrameTimings {
            compute_ms: 0.0,
            color_ms,
            upload_ms,
            total_ms: color_ms + upload_ms,
        };
        self.last_stats.timings = timings;
        self.history.push(timings);
        true
    }

    fn update_julia_preview(&mut self, ctx: &egui::Context) {
        if !self.julia_preview_enabled || self.params.kind != FractalKind::Mandelbrot {
            return;
        }
        if !self.julia_preview_dirty
            && !self.julia_preview_color_dirty
            && self.julia_preview_tex.is_some()
        {
            return;
        }
        let rgba = if !self.julia_preview_dirty {
            if let Some(ref smooth) = self.julia_preview_smooth {
                recolor_smooth_iters(
                    smooth,
                    self.palette,
                    160,
                    self.palette_offset,
                    self.palette_density,
                    false,
                )
                .0
            } else {
                self.julia_preview_dirty = true;
                return self.update_julia_preview(ctx);
            }
        } else {
            let req = RenderRequest {
                viewport: Viewport::default_for(FractalKind::Julia, 180, 180),
                params: FractalParams {
                    kind: FractalKind::Julia,
                    julia_c: self.julia_preview_c,
                    max_iterations: 160,
                    adaptive_iterations: false,
                    smooth_coloring: self.params.smooth_coloring,
                    cardioid_check: self.params.cardioid_check,
                    periodicity_check: self.params.periodicity_check,
                    mariani_silver: self.params.mariani_silver,
                    escape_radius: 16.0,
                },
                palette: self.palette,
                palette_offset: self.palette_offset,
                palette_density: self.palette_density,
            };
            let out = CpuEngine::new(CpuBackendKind::SimdAvx2Rayon).render(&req);
            self.julia_preview_smooth = out.smooth_iters;
            out.rgba
        };
        let img = ColorImage::from_rgba_unmultiplied([180, 180], &rgba);
        match &mut self.julia_preview_tex {
            Some(handle) => handle.set(img, TextureOptions::LINEAR),
            None => {
                self.julia_preview_tex =
                    Some(ctx.load_texture("julia_preview", img, TextureOptions::LINEAR));
            }
        }
        self.julia_preview_dirty = false;
        self.julia_preview_color_dirty = false;
    }

    fn handle_keyboard(&mut self, ctx: &egui::Context, dt: f64) {
        let mut changed = false;

        ctx.input(|i| {
            let speed_mult = if i.modifiers.shift {
                3.0
            } else if i.modifiers.ctrl || i.modifiers.command {
                0.25
            } else {
                1.0
            };
            let pan_speed = 420.0 * dt * speed_mult;

            if i.key_down(Key::ArrowLeft) || i.key_down(Key::A) {
                self.viewport.pan_pixels(pan_speed, 0.0);
                changed = true;
            }
            if i.key_down(Key::ArrowRight) || i.key_down(Key::D) {
                self.viewport.pan_pixels(-pan_speed, 0.0);
                changed = true;
            }
            if i.key_down(Key::ArrowUp) || i.key_down(Key::W) {
                self.viewport.pan_pixels(0.0, pan_speed);
                changed = true;
            }
            if i.key_down(Key::ArrowDown) || i.key_down(Key::S) {
                self.viewport.pan_pixels(0.0, -pan_speed);
                changed = true;
            }
            if i.key_pressed(Key::R) {
                self.viewport = Viewport::default_for(
                    self.params.kind,
                    self.viewport.width,
                    self.viewport.height,
                );
                changed = true;
            }
            if i.key_pressed(Key::H) {
                self.show_hud = !self.show_hud;
            }
            if i.key_pressed(Key::P) {
                self.show_perf_panel = !self.show_perf_panel;
            }
            if i.key_pressed(Key::F1) {
                self.show_help = !self.show_help;
            }
            if i.key_pressed(Key::Space) && self.params.kind == FractalKind::Mandelbrot {
                self.julia_locked = !self.julia_locked;
            }
            if i.key_pressed(Key::F11) {
                let is_fs = i.viewport().fullscreen.unwrap_or(false);
                ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(!is_fs));
            }
            if i.key_pressed(Key::Escape) {
                if self.show_help {
                    self.show_help = false;
                } else if i.viewport().fullscreen.unwrap_or(false) {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(false));
                }
            }
            // Digit keys 1..=6 switch palettes quickly.
            for (idx, &key) in [
                Key::Num1,
                Key::Num2,
                Key::Num3,
                Key::Num4,
                Key::Num5,
                Key::Num6,
            ]
            .iter()
            .enumerate()
            {
                if i.key_pressed(key) {
                    self.palette = PaletteId::ALL[idx];
                    self.mark_color_dirty();
                }
            }
        });

        if changed {
            self.note_interaction();
        }
    }

    fn export_current_image(&mut self) {
        let s = self.language.strings();
        let Some(path) = rfd::FileDialog::new()
            .add_filter("PNG", &["png"])
            .add_filter("JPEG", &["jpg", "jpeg"])
            .set_file_name(format!("{}.png", self.params.kind.slug()))
            .save_file()
        else {
            return;
        };

        let (tw, th) = self
            .export_preset
            .dimensions((self.viewport.width, self.viewport.height));
        let req = RenderRequest {
            viewport: self.viewport.scaled_to_resolution(tw, th),
            ..self.current_request()
        };

        let (use_gpu, gpu_precision, cpu_choice) = self.resolve_backend();
        let out = if use_gpu {
            match GpuHeadlessEngine::new(self.gpu_pref, gpu_precision) {
                Ok(engine) => engine.render(&req),
                Err(_) => CpuEngine::new(CpuBackendKind::SimdAvx2Rayon).render(&req),
            }
        } else {
            match cpu_choice {
                CpuEngineChoice::Standard(kind) => CpuEngine::new(kind).render(&req),
                CpuEngineChoice::Perturbation => PerturbationEngine::new().render(&req),
            }
        };

        match save_rgba_image(&path, out.width, out.height, &out.rgba) {
            Ok(()) => self.set_toast(format!(
                "{} {} ({}×{} in {:.1} ms)",
                s.status_saved,
                path.display(),
                out.width,
                out.height,
                out.stats.timings.total_ms
            )),
            Err(e) => self.set_toast(format!("{}: {e}", s.status_export_error)),
        }
    }

    fn start_benchmark_current_view(&mut self, ctx: &egui::Context) {
        let req = self.current_request();
        let gpu_pref = self.gpu_pref;
        let (tx, rx) = mpsc::channel();
        let egui_ctx = ctx.clone();

        thread::spawn(move || {
            let mut rows = Vec::new();
            let mut baseline_ms = 0.0;

            for &kind in &CpuBackendKind::ALL {
                let engine = CpuEngine::new(kind);
                let out = engine.render(&req);
                if matches!(kind, CpuBackendKind::ScalarSingleThread) {
                    baseline_ms = out.stats.timings.total_ms.max(0.001);
                }
                rows.push(BenchmarkRow {
                    backend: out.stats.backend_name.clone(),
                    precision: out.stats.precision_label.clone(),
                    total_ms: out.stats.timings.total_ms,
                    compute_ms: out.stats.timings.compute_ms,
                    color_ms: out.stats.timings.color_ms,
                    megapixels_per_sec: out.stats.megapixels_per_sec(),
                    giga_iters_per_sec: out.stats.giga_iters_per_sec(),
                    speedup: baseline_ms / out.stats.timings.total_ms.max(0.001),
                });
            }

            if req.viewport.needs_deep_precision() {
                let out = PerturbationEngine::new().render(&req);
                rows.push(BenchmarkRow {
                    backend: out.stats.backend_name.clone(),
                    precision: out.stats.precision_label.clone(),
                    total_ms: out.stats.timings.total_ms,
                    compute_ms: out.stats.timings.compute_ms,
                    color_ms: out.stats.timings.color_ms,
                    megapixels_per_sec: out.stats.megapixels_per_sec(),
                    giga_iters_per_sec: out.stats.giga_iters_per_sec(),
                    speedup: baseline_ms / out.stats.timings.total_ms.max(0.001),
                });
            }

            if let Ok(gpu) = GpuHeadlessEngine::new(gpu_pref, GpuPrecisionMode::Auto) {
                for mode in [GpuPrecisionMode::F32, GpuPrecisionMode::Df64] {
                    let _ = gpu.render_with_precision(&req, mode); // warmup
                    let out = gpu.render_with_precision(&req, mode);
                    rows.push(BenchmarkRow {
                        backend: out.stats.backend_name.clone(),
                        precision: out.stats.precision_label.clone(),
                        total_ms: out.stats.timings.total_ms,
                        compute_ms: out.stats.timings.compute_ms,
                        color_ms: 0.0,
                        megapixels_per_sec: out.stats.megapixels_per_sec(),
                        giga_iters_per_sec: 0.0,
                        speedup: baseline_ms / out.stats.timings.total_ms.max(0.001),
                    });
                }
            }

            let _ = tx.send(rows);
            egui_ctx.request_repaint();
        });

        self.bench_rx = Some(rx);
    }
}

impl eframe::App for MandelbrotApp {
    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        let settings = PersistedSettings {
            language: self.language,
            backend: self.backend,
            palette: self.palette,
            adaptive_iterations: self.params.adaptive_iterations,
            smooth_coloring: self.params.smooth_coloring,
            cardioid_check: self.params.cardioid_check,
            periodicity_check: self.params.periodicity_check,
            mariani_silver: self.params.mariani_silver,
            fast_preview: self.fast_preview,
            show_hud: self.show_hud,
            show_perf_panel: self.show_perf_panel,
            show_controls: self.show_controls,
        };
        eframe::set_value(storage, eframe::APP_KEY, &settings);
    }

    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let now = Instant::now();
        let dt = now
            .duration_since(self.last_frame_instant)
            .as_secs_f64()
            .clamp(0.001, 0.1);
        self.last_frame_instant = now;

        if self.animate_palette {
            self.palette_offset = (self.palette_offset + dt as f32 * 0.12).rem_euclid(1.0);
            self.mark_color_dirty();
            ctx.request_repaint();
        }

        if let Some(rx) = &self.bench_rx {
            if let Ok(rows) = rx.try_recv() {
                self.bench_rows = rows;
                self.bench_rx = None;
            }
        }

        self.poll_gpu_timings(ctx);
        self.poll_cpu_results(ctx);
        self.handle_keyboard(ctx, dt);

        let s = *self.language.strings();

        // Top toolbar
        egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.toggle_value(&mut self.show_controls, format!("☰ {}", s.controls));
                ui.separator();

                for kind in FractalKind::ALL {
                    if ui
                        .selectable_label(self.params.kind == kind, kind.display_name())
                        .on_hover_text(s.fractal)
                        .clicked()
                    {
                        self.switch_fractal(kind);
                    }
                }
                ui.separator();

                egui::ComboBox::from_id_salt("backend_combo")
                    .selected_text(self.backend.display_name())
                    .show_ui(ui, |ui| {
                        for backend in ActiveBackend::ALL {
                            let enabled = !backend.is_gpu_only() || self.gpu.is_some();
                            if ui
                                .add_enabled(
                                    enabled,
                                    egui::SelectableLabel::new(
                                        self.backend == backend,
                                        backend.display_name(),
                                    ),
                                )
                                .clicked()
                            {
                                self.backend = backend;
                                self.history.clear();
                                self.last_full_res_ms = 0.0;
                                self.mark_dirty();
                            }
                        }
                    });

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.toggle_value(&mut self.show_help, "?")
                        .on_hover_text(s.help_title);
                    ui.toggle_value(&mut self.show_perf_panel, format!("📊 {}", s.perf_analyzer));
                    ui.toggle_value(&mut self.show_hud, s.show_hud);
                    egui::ComboBox::from_id_salt("lang_combo")
                        .width(84.0)
                        .selected_text(self.language.label())
                        .show_ui(ui, |ui| {
                            for lang in Language::ALL {
                                if ui
                                    .selectable_value(&mut self.language, lang, lang.label())
                                    .changed()
                                {
                                    ctx.send_viewport_cmd(egui::ViewportCommand::Title(
                                        lang.strings().app_title.to_string(),
                                    ));
                                }
                            }
                        })
                        .response
                        .on_hover_text(s.language);
                });
            });
        });

        // Bottom status bar
        egui::TopBottomPanel::bottom("status_bar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                if let Some((msg, when)) = &self.status_toast {
                    if when.elapsed().as_secs_f32() < 5.0 {
                        ui.colored_label(Color32::from_rgb(120, 230, 165), msg);
                        ui.separator();
                    }
                }
                ui.label(RichText::new(s.shortcuts_hint).small().weak());
                if self.cpu_pending
                    || self.gpu_in_flight.load(Ordering::SeqCst)
                    || self.preview_resolution_scale < 1.0
                {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spinner();
                        ui.label(RichText::new(s.rendering_preview).small());
                    });
                }
            });
        });

        // Left controls drawer
        if self.show_controls {
            egui::SidePanel::left("controls_panel")
                .resizable(true)
                .default_width(260.0)
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        ui.heading(s.controls);
                        ui.separator();

                        ui.label(RichText::new(s.palette).strong());
                        egui::ComboBox::from_id_salt("palette_combo")
                            .width(ui.available_width())
                            .selected_text(self.palette.display_name())
                            .show_ui(ui, |ui| {
                                for p in PaletteId::ALL {
                                    if ui
                                        .selectable_value(&mut self.palette, p, p.display_name())
                                        .changed()
                                    {
                                        self.mark_color_dirty();
                                    }
                                }
                            });

                        if ui
                            .add(
                                egui::Slider::new(&mut self.palette_offset, 0.0_f32..=1.0_f32)
                                    .text(s.palette_offset),
                            )
                            .changed()
                        {
                            self.mark_color_dirty();
                        }
                        if ui
                            .add(
                                egui::Slider::new(&mut self.palette_density, 0.25_f32..=4.0_f32)
                                    .text(s.palette_density),
                            )
                            .changed()
                        {
                            self.mark_color_dirty();
                        }
                        ui.checkbox(&mut self.animate_palette, s.animate_palette);

                        ui.add_space(8.0);
                        ui.separator();
                        let mut max_i = self.params.max_iterations;
                        if ui
                            .add(
                                egui::Slider::new(&mut max_i, 64..=32_768)
                                    .logarithmic(true)
                                    .text(s.max_iterations),
                            )
                            .changed()
                        {
                            self.params.max_iterations = max_i;
                            self.mark_dirty();
                        }
                        if ui
                            .checkbox(&mut self.params.adaptive_iterations, s.adaptive_iterations)
                            .changed()
                        {
                            self.mark_dirty();
                        }
                        if ui
                            .checkbox(&mut self.params.smooth_coloring, s.smooth_coloring)
                            .changed()
                        {
                            self.julia_preview_dirty = true;
                            self.mark_dirty();
                        }
                        if ui
                            .checkbox(&mut self.params.cardioid_check, s.cardioid_check)
                            .on_hover_text(s.cardioid_check_hint)
                            .changed()
                        {
                            self.mark_dirty();
                        }
                        if ui
                            .checkbox(&mut self.params.periodicity_check, s.periodicity_check)
                            .on_hover_text(s.periodicity_check_hint)
                            .changed()
                        {
                            self.mark_dirty();
                        }
                        if ui
                            .checkbox(&mut self.params.mariani_silver, s.mariani_silver)
                            .on_hover_text(s.mariani_silver_hint)
                            .changed()
                        {
                            self.mark_dirty();
                        }
                        ui.checkbox(&mut self.fast_preview, s.fast_preview);

                        if self.params.kind == FractalKind::Mandelbrot {
                            ui.add_space(8.0);
                            ui.separator();
                            ui.checkbox(&mut self.julia_preview_enabled, s.julia_preview);
                            if self.julia_preview_enabled {
                                ui.checkbox(&mut self.julia_locked, s.julia_lock);
                                self.update_julia_preview(ctx);
                                if let Some(tex) = &self.julia_preview_tex {
                                    ui.add_space(4.0);
                                    ui.image((tex.id(), Vec2::new(180.0, 180.0)));
                                    ui.monospace(format!(
                                        "c = {:.5} {:+.5}i",
                                        self.julia_preview_c.re, self.julia_preview_c.im
                                    ));
                                    if ui.button(s.open_this_julia).clicked() {
                                        self.params.julia_c = self.julia_preview_c;
                                        self.switch_fractal(FractalKind::Julia);
                                    }
                                }
                            }
                        } else if self.params.kind == FractalKind::Julia {
                            ui.add_space(8.0);
                            ui.separator();
                            ui.monospace(format!(
                                "c = {:.6} {:+.6}i",
                                self.params.julia_c.re, self.params.julia_c.im
                            ));
                            if ui.button(s.back_to_mandelbrot).clicked() {
                                self.switch_fractal(FractalKind::Mandelbrot);
                            }
                        }

                        ui.add_space(8.0);
                        ui.separator();
                        ui.label(RichText::new(s.bookmarks).strong());
                        for bm in BOOKMARKS {
                            let label = bm.name_for_lang(self.language.code());
                            if ui.selectable_label(false, label).clicked() {
                                let keep_cardioid = self.params.cardioid_check;
                                let keep_periodicity = self.params.periodicity_check;
                                let keep_mariani = self.params.mariani_silver;
                                self.params = bm.to_params();
                                self.params.cardioid_check = keep_cardioid;
                                self.params.periodicity_check = keep_periodicity;
                                self.params.mariani_silver = keep_mariani;
                                self.viewport =
                                    bm.to_viewport(self.viewport.width, self.viewport.height);
                                self.palette = bm.palette;
                                self.julia_preview_dirty = true;
                                self.mark_dirty();
                            }
                        }

                        ui.add_space(8.0);
                        ui.separator();
                        ui.label(RichText::new(s.export_image).strong());
                        egui::ComboBox::from_id_salt("export_preset")
                            .width(ui.available_width())
                            .selected_text(self.export_preset.label(s.current_window))
                            .show_ui(ui, |ui| {
                                for preset in ExportPreset::ALL {
                                    ui.selectable_value(
                                        &mut self.export_preset,
                                        preset,
                                        preset.label(s.current_window),
                                    );
                                }
                            });
                        if ui.button(s.export_now).clicked() {
                            self.export_current_image();
                        }

                        ui.add_space(4.0);
                        if ui.button(s.reset_view).clicked() {
                            self.viewport = Viewport::default_for(
                                self.params.kind,
                                self.viewport.width,
                                self.viewport.height,
                            );
                            self.mark_dirty();
                        }
                    });
                });
        }

        // Right performance analyzer panel
        if self.show_perf_panel {
            let mut run_bench = false;
            let mut export_msg = None;
            egui::SidePanel::right("perf_panel")
                .resizable(true)
                .default_width(340.0)
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        let gpu_info = self.gpu.as_ref().map(|g| &g.info);
                        perf_panel::show_perf_panel(
                            ui,
                            &s,
                            &self.last_stats,
                            &self.history,
                            gpu_info,
                            self.bench_rx.is_some(),
                            &self.bench_rows,
                            &mut run_bench,
                            &mut export_msg,
                        );
                    });
                });
            if run_bench {
                self.start_benchmark_current_view(ctx);
            }
            if let Some(msg) = export_msg {
                self.set_toast(msg);
            }
        }

        // Central fractal canvas
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(Color32::BLACK))
            .show(ctx, |ui| {
                let avail = ui.available_size();
                let ppp = ctx.pixels_per_point();
                let target_w = (avail.x * ppp).round().max(64.0) as u32;
                let target_h = (avail.y * ppp).round().max(64.0) as u32;

                if target_w != self.viewport.width || target_h != self.viewport.height {
                    self.viewport.resize(target_w, target_h);
                    self.last_canvas_size = avail;
                    self.mark_dirty();
                }

                let (rect, response) = ui.allocate_exact_size(avail, Sense::click_and_drag());

                // Mouse interactions
                let mut actively_moving = response.dragged();
                if response.dragged() {
                    let delta = response.drag_delta();
                    self.viewport
                        .pan_pixels((delta.x * ppp) as f64, (delta.y * ppp) as f64);
                    self.note_interaction();
                }
                if response.double_clicked() {
                    if let Some(pos) = response.interact_pointer_pos() {
                        let px = ((pos.x - rect.left()) * ppp) as f64;
                        let py = ((pos.y - rect.top()) * ppp) as f64;
                        self.viewport.zoom_at_pixel(2.5, px, py);
                        self.note_interaction();
                        actively_moving = true;
                    }
                }
                if response.hovered() {
                    let (scroll, speed_mult, zoom_in, zoom_out, hover_pos) = ctx.input(|i| {
                        let mult = if i.modifiers.shift {
                            3.0
                        } else if i.modifiers.ctrl || i.modifiers.command {
                            0.25
                        } else {
                            1.0
                        };
                        let z_in = i.key_down(Key::E)
                            || i.key_down(Key::Plus)
                            || i.key_down(Key::Equals)
                            || i.key_down(Key::PageUp);
                        let z_out = i.key_down(Key::Q)
                            || i.key_down(Key::Minus)
                            || i.key_down(Key::PageDown);
                        (
                            i.smooth_scroll_delta.y,
                            mult,
                            z_in,
                            z_out,
                            i.pointer.hover_pos(),
                        )
                    });
                    if let Some(pos) = hover_pos {
                        let px = ((pos.x - rect.left()) * ppp) as f64;
                        let py = ((pos.y - rect.top()) * ppp) as f64;
                        if scroll.abs() > 0.1 {
                            let factor = (1.0025_f64)
                                .powf(scroll as f64 * speed_mult)
                                .clamp(0.25, 4.0);
                            self.viewport.zoom_at_pixel(factor, px, py);
                            self.note_interaction();
                            actively_moving = true;
                        }
                        if zoom_in != zoom_out {
                            let zoom_rate = 2.4_f64.powf(dt * speed_mult);
                            let factor = if zoom_in { zoom_rate } else { 1.0 / zoom_rate };
                            self.viewport.zoom_at_pixel(factor, px, py);
                            self.note_interaction();
                            actively_moving = true;
                            ctx.request_repaint();
                        }
                        let c = self.viewport.pixel_to_complex(px, py);
                        self.cursor_complex = Some(c);
                        if !actively_moving
                            && self.params.kind == FractalKind::Mandelbrot
                            && self.julia_preview_enabled
                            && !self.julia_locked
                            && ((c.re - self.julia_preview_c.re).abs() > 1e-5
                                || (c.im - self.julia_preview_c.im).abs() > 1e-5)
                        {
                            self.julia_preview_c = c;
                            self.julia_preview_dirty = true;
                        }
                    }
                }

                // Trigger progressive full-resolution refinement once interaction settles.
                if self.preview_resolution_scale < 1.0 {
                    if let Some(last_in) = self.last_input_at {
                        let elapsed = last_in.elapsed();
                        if elapsed >= Duration::from_millis(120) {
                            self.mark_dirty();
                        } else {
                            ctx.request_repaint_after(
                                Duration::from_millis(125).saturating_sub(elapsed),
                            );
                        }
                    } else {
                        self.mark_dirty();
                    }
                }

                // Trigger render if needed (full fractal recompute vs instant color-only re-shade).
                if self.fractal_dirty {
                    let (use_gpu, gpu_precision, cpu_kind) = self.resolve_backend();
                    let res_scale = self.interactive_res_scale();
                    if use_gpu {
                        if !self.gpu_in_flight.load(Ordering::SeqCst) {
                            if let Some(mut gpu) = self.gpu.take() {
                                let req = self.scaled_request(res_scale);
                                gpu.render(
                                    &req,
                                    gpu_precision,
                                    false,
                                    &self.gpu_in_flight,
                                    &self.gpu_timing_tx,
                                    ctx,
                                );
                                self.preview_resolution_scale = res_scale;
                                self.gpu = Some(gpu);
                                self.fractal_dirty = false;
                                self.color_dirty = false;
                            }
                        }
                    } else {
                        self.submit_cpu_job(cpu_kind, res_scale);
                    }
                } else if self.color_dirty {
                    if self.last_rendered_is_gpu {
                        let has_iter = self.gpu.as_ref().is_some_and(|g| g.has_valid_iter);
                        if has_iter && !self.gpu_in_flight.load(Ordering::SeqCst) {
                            let (_, gpu_precision, _) = self.resolve_backend();
                            if let Some(mut gpu) = self.gpu.take() {
                                let req = self.scaled_request(self.preview_resolution_scale);
                                gpu.render(
                                    &req,
                                    gpu_precision,
                                    true,
                                    &self.gpu_in_flight,
                                    &self.gpu_timing_tx,
                                    ctx,
                                );
                                self.gpu = Some(gpu);
                                self.color_dirty = false;
                            }
                        } else if !has_iter {
                            self.fractal_dirty = true;
                        }
                    } else if self.recolor_cpu_cached(ctx) {
                        self.color_dirty = false;
                    } else {
                        self.fractal_dirty = true;
                    }
                }

                // Display whichever texture was most recently rendered (supports seamless SmartAuto switch).
                let tex_id = if self.last_rendered_is_gpu {
                    self.gpu.as_ref().map(|g| g.egui_tex_id)
                } else {
                    self.cpu_tex.as_ref().map(|t| t.id())
                };
                if let Some(id) = tex_id {
                    ui.painter().image(
                        id,
                        rect,
                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                        Color32::WHITE,
                    );
                }

                // Overlay telemetry HUD
                if self.show_hud {
                    let hud_pos = rect.left_top() + Vec2::new(12.0, 12.0);
                    let cursor_str = self
                        .cursor_complex
                        .map(|c| format!("c = {:.8} {:+.8}i", c.re, c.im))
                        .unwrap_or_default();
                    let lines = [
                        format!(
                            "{} · {} [{}]",
                            self.params.kind.display_name(),
                            self.last_stats.backend_name,
                            self.last_stats.precision_label
                        ),
                        format!(
                            "{:.2} ms ({:.1} FPS) · {:.1} MP/s · iter {}",
                            self.last_stats.timings.total_ms,
                            self.last_stats.fps(),
                            self.last_stats.megapixels_per_sec(),
                            self.last_stats.effective_max_iter
                        ),
                        format!(
                            "zoom {:.2e}x · scale {:.2e}",
                            self.viewport.zoom_factor(),
                            self.viewport.scale
                        ),
                        cursor_str,
                    ];
                    let text = lines
                        .iter()
                        .filter(|l| !l.is_empty())
                        .cloned()
                        .collect::<Vec<_>>()
                        .join("\n");
                    let galley = ui.painter().layout_no_wrap(
                        text,
                        egui::FontId::monospace(11.5),
                        Color32::from_gray(240),
                    );
                    let pad = Vec2::new(10.0, 7.0);
                    let bg = Rect::from_min_size(hud_pos, galley.size() + pad * 2.0);
                    ui.painter().rect_filled(
                        bg,
                        CornerRadius::same(6),
                        Color32::from_rgba_unmultiplied(10, 14, 22, 190),
                    );
                    ui.painter().rect_stroke(
                        bg,
                        CornerRadius::same(6),
                        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(120, 150, 200, 70)),
                        egui::StrokeKind::Inside,
                    );
                    ui.painter().galley(hud_pos + pad, galley, Color32::WHITE);
                }
            });

        if self.show_help {
            let mut open = self.show_help;
            egui::Window::new(s.help_title)
                .collapsible(false)
                .resizable(false)
                .open(&mut open)
                .show(ctx, |ui| {
                    ui.monospace(s.help_body);
                });
            self.show_help = open;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn adapter(backend: &str, device_type: &str) -> GpuAdapterInfo {
        GpuAdapterInfo {
            name: "Test GPU".to_string(),
            backend: backend.to_string(),
            device_type: device_type.to_string(),
            supports_timestamps: false,
        }
    }

    #[test]
    fn smart_auto_prefers_df64_on_macos_metal() {
        let metal_igpu = adapter("Metal", "IntegratedGpu");
        let shallow =
            resolve_backend_choice(ActiveBackend::SmartAuto, false, 1e-3, Some(&metal_igpu));
        assert!(shallow.0);
        assert_eq!(shallow.1, GpuPrecisionMode::Df64);

        let mid_deep =
            resolve_backend_choice(ActiveBackend::SmartAuto, false, 1e-9, Some(&metal_igpu));
        assert!(mid_deep.0);
        assert_eq!(mid_deep.1, GpuPrecisionMode::Df64);

        let deep = resolve_backend_choice(ActiveBackend::SmartAuto, true, 1e-15, Some(&metal_igpu));
        assert!(!deep.0);
        assert_eq!(deep.2, CpuEngineChoice::Perturbation);
    }

    #[test]
    fn smart_auto_non_metal_keeps_tiered_selection() {
        let vk_dgpu = adapter("Vulkan", "DiscreteGpu");
        let vk_igpu = adapter("Vulkan", "IntegratedGpu");

        let dgpu_shallow =
            resolve_backend_choice(ActiveBackend::SmartAuto, false, 1e-3, Some(&vk_dgpu));
        assert_eq!(
            (dgpu_shallow.0, dgpu_shallow.1),
            (true, GpuPrecisionMode::F32)
        );

        let dgpu_mid =
            resolve_backend_choice(ActiveBackend::SmartAuto, false, 1e-9, Some(&vk_dgpu));
        assert_eq!((dgpu_mid.0, dgpu_mid.1), (true, GpuPrecisionMode::Df64));

        let igpu_shallow =
            resolve_backend_choice(ActiveBackend::SmartAuto, false, 1e-3, Some(&vk_igpu));
        assert_eq!(
            (igpu_shallow.0, igpu_shallow.1),
            (true, GpuPrecisionMode::F32)
        );

        let igpu_mid =
            resolve_backend_choice(ActiveBackend::SmartAuto, false, 1e-9, Some(&vk_igpu));
        assert!(!igpu_mid.0);
        assert_eq!(
            igpu_mid.2,
            CpuEngineChoice::Standard(CpuBackendKind::SimdAvx2Rayon)
        );

        let no_gpu = resolve_backend_choice(ActiveBackend::SmartAuto, false, 1e-3, None);
        assert!(!no_gpu.0);
        assert_eq!(
            no_gpu.2,
            CpuEngineChoice::Standard(CpuBackendKind::SimdAvx2Rayon)
        );
    }
}
