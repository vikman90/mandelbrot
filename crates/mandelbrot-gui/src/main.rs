#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod i18n;
mod ui;

use app::MandelbrotApp;
use clap::Parser;
use mandelbrot_gpu::GpuBackendPreference;

#[derive(Parser)]
#[command(
    name = "mandelbrot-gui",
    version,
    about = "Interactive fractal explorer"
)]
struct Args {
    /// Preferred GPU graphics API backend (auto, dx12, vulkan, metal, gl).
    #[arg(long, default_value = "auto")]
    gpu_backend: GpuBackendPreference,
}

fn load_app_icon() -> Option<egui::IconData> {
    let bytes = include_bytes!("../../../assets/icon.png");
    let img = image::load_from_memory(bytes).ok()?.into_rgba8();
    let (width, height) = img.dimensions();
    Some(egui::IconData {
        rgba: img.into_raw(),
        width,
        height,
    })
}

fn main() -> eframe::Result<()> {
    let args = Args::parse();

    let mut viewport = egui::ViewportBuilder::default()
        .with_title("Mandelbrot Explorer v2")
        .with_inner_size(egui::vec2(1360.0, 820.0))
        .with_min_inner_size(egui::vec2(640.0, 400.0));
    if let Some(icon) = load_app_icon() {
        viewport = viewport.with_icon(icon);
    }

    let mut wgpu_options = eframe::egui_wgpu::WgpuConfiguration::default();
    if let eframe::egui_wgpu::WgpuSetup::CreateNew(ref mut setup) = wgpu_options.wgpu_setup {
        setup.instance_descriptor.backends = args.gpu_backend.to_wgpu_backends();
    }

    let native_options = eframe::NativeOptions {
        viewport,
        renderer: eframe::Renderer::Wgpu,
        wgpu_options,
        ..Default::default()
    };

    eframe::run_native(
        "Mandelbrot Explorer v2",
        native_options,
        Box::new(move |cc| Ok(Box::new(MandelbrotApp::new(cc, args.gpu_backend)))),
    )
}
