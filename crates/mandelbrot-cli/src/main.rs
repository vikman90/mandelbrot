use clap::{Parser, Subcommand, ValueEnum};
use mandelbrot_core::{
    export_csv, export_json, find_bookmark, format_markdown_table, save_rgba_image, BenchmarkRow,
    Complex64, CpuBackendKind, CpuEngine, FractalEngine, FractalKind, FractalParams, PaletteId,
    PerturbationEngine, RenderRequest, Viewport, BOOKMARKS, MIN_DEEP_SCALE,
};
use mandelbrot_gpu::{GpuBackendPreference, GpuHeadlessEngine, GpuPrecisionMode};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "mandelbrot-cli",
    version,
    about = "Headless fractal renderer and multi-backend benchmark suite"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum BackendArg {
    CpuScalar,
    CpuRayon,
    CpuAvx2,
    CpuPerturbation,
    GpuF32,
    GpuDf64,
    GpuAuto,
}

#[derive(Subcommand)]
enum Commands {
    /// Render a single fractal image (PNG/JPEG) and print per-stage timing metrics.
    Render {
        #[arg(short, long, default_value = "mandelbrot.png")]
        output: PathBuf,
        #[arg(long, default_value_t = 1920)]
        width: u32,
        #[arg(long, default_value_t = 1080)]
        height: u32,
        #[arg(long)]
        fractal: Option<FractalKind>,
        #[arg(long)]
        bookmark: Option<String>,
        #[arg(long, allow_hyphen_values = true)]
        center_x: Option<String>,
        #[arg(long, allow_hyphen_values = true)]
        center_y: Option<String>,
        #[arg(long)]
        scale: Option<f64>,
        #[arg(long)]
        julia_re: Option<f64>,
        #[arg(long)]
        julia_im: Option<f64>,
        #[arg(long)]
        max_iter: Option<u32>,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        adaptive: bool,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        cardioid_check: bool,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        periodicity_check: bool,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        mariani_silver: bool,
        #[arg(long)]
        palette: Option<PaletteId>,
        #[arg(long, default_value_t = 0.0)]
        palette_offset: f32,
        #[arg(long, default_value_t = 1.0)]
        palette_density: f32,
        #[arg(long, value_enum, default_value_t = BackendArg::CpuAvx2)]
        backend: BackendArg,
        #[arg(long, default_value = "auto")]
        gpu_backend: GpuBackendPreference,
    },
    /// Benchmark all available CPU and GPU backends on the same view.
    Benchmark {
        #[arg(long, default_value_t = 1280)]
        width: u32,
        #[arg(long, default_value_t = 720)]
        height: u32,
        #[arg(long, default_value = "mandelbrot-overview")]
        bookmark: String,
        #[arg(long, default_value_t = 512)]
        max_iter: u32,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        cardioid_check: bool,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        periodicity_check: bool,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        mariani_silver: bool,
        #[arg(long, default_value_t = 1)]
        warmup: usize,
        #[arg(long, default_value_t = 5)]
        runs: usize,
        #[arg(long, default_value = "auto")]
        gpu_backend: GpuBackendPreference,
        #[arg(long)]
        csv: Option<PathBuf>,
        #[arg(long)]
        json: Option<PathBuf>,
    },
    /// List built-in curated bookmarks.
    ListBookmarks,
    /// List built-in color palettes.
    ListPalettes,
}

fn median(mut values: Vec<f64>) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let mid = values.len() / 2;
    if values.len() % 2 == 0 {
        (values[mid - 1] + values[mid]) * 0.5
    } else {
        values[mid]
    }
}

#[allow(clippy::too_many_arguments)]
fn build_request_from_args(
    width: u32,
    height: u32,
    fractal: Option<FractalKind>,
    bookmark: Option<&str>,
    center_x: Option<String>,
    center_y: Option<String>,
    scale: Option<f64>,
    julia_re: Option<f64>,
    julia_im: Option<f64>,
    max_iter: Option<u32>,
    adaptive: bool,
    cardioid_check: bool,
    periodicity_check: bool,
    mariani_silver: bool,
    palette: Option<PaletteId>,
    palette_offset: f32,
    palette_density: f32,
) -> Result<RenderRequest, String> {
    let mut req = if let Some(bm_id) = bookmark {
        let bm = find_bookmark(bm_id)
            .ok_or_else(|| format!("unknown bookmark '{bm_id}' (run `list-bookmarks`)"))?;
        RenderRequest {
            viewport: bm.to_viewport(width, height),
            params: bm.to_params(),
            palette: bm.palette,
            palette_offset,
            palette_density,
        }
    } else {
        let kind = fractal.unwrap_or(FractalKind::Mandelbrot);
        RenderRequest {
            viewport: Viewport::default_for(kind, width, height),
            params: FractalParams {
                kind,
                ..Default::default()
            },
            palette: PaletteId::UltraFractal,
            palette_offset,
            palette_density,
        }
    };

    if let Some(k) = fractal {
        req.params.kind = k;
    }
    if let Some(s) = scale {
        req.viewport.scale = s.clamp(MIN_DEEP_SCALE, 1.0);
    }
    if center_x.is_some() || center_y.is_some() {
        let rx = center_x
            .as_deref()
            .map(str::trim)
            .map(str::to_string)
            .unwrap_or_else(|| req.viewport.center_x.to_string());
        let ry = center_y
            .as_deref()
            .map(str::trim)
            .map(str::to_string)
            .unwrap_or_else(|| req.viewport.center_y.to_string());
        let needs_deep = req.viewport.scale < 1e-11 || rx.len() > 15 || ry.len() > 15;
        if needs_deep {
            req.viewport = Viewport::new_deep(&rx, &ry, req.viewport.scale, width, height)?;
        } else {
            if let Ok(cx) = rx.parse::<f64>() {
                req.viewport.center_x = cx;
            }
            if let Ok(cy) = ry.parse::<f64>() {
                req.viewport.center_y = cy;
            }
        }
    }
    if let Some(re) = julia_re {
        req.params.julia_c.re = re;
    }
    if let Some(im) = julia_im {
        req.params.julia_c.im = im;
    }
    if let Some(mi) = max_iter {
        req.params.max_iterations = mi;
    }
    req.params.adaptive_iterations = adaptive;
    req.params.cardioid_check = cardioid_check;
    req.params.periodicity_check = periodicity_check;
    req.params.mariani_silver = mariani_silver;
    if let Some(p) = palette {
        req.palette = p;
    }
    req.viewport.resize(width, height);
    if req.params.kind == FractalKind::Julia && julia_re.is_none() && bookmark.is_none() {
        req.params.julia_c = Complex64::new(-0.8, 0.156);
    }
    Ok(req)
}

fn main() {
    let cli = Cli::parse();
    if let Err(err) = run(cli) {
        eprintln!("Error: {err}");
        std::process::exit(1);
    }
}

fn run(cli: Cli) -> Result<(), String> {
    match cli.command {
        Commands::ListBookmarks => {
            println!("{:<24} {:<14} Name", "ID", "Fractal");
            println!("{}", "-".repeat(70));
            for bm in BOOKMARKS {
                println!("{:<24} {:<14} {}", bm.id, bm.kind.slug(), bm.name_en);
            }
            Ok(())
        }
        Commands::ListPalettes => {
            for p in PaletteId::ALL {
                println!("{:<20} {}", p.slug(), p.display_name());
            }
            Ok(())
        }
        Commands::Render {
            output,
            width,
            height,
            fractal,
            bookmark,
            center_x,
            center_y,
            scale,
            julia_re,
            julia_im,
            max_iter,
            adaptive,
            cardioid_check,
            periodicity_check,
            mariani_silver,
            palette,
            palette_offset,
            palette_density,
            backend,
            gpu_backend,
        } => {
            let req = build_request_from_args(
                width,
                height,
                fractal,
                bookmark.as_deref(),
                center_x,
                center_y,
                scale,
                julia_re,
                julia_im,
                max_iter,
                adaptive,
                cardioid_check,
                periodicity_check,
                mariani_silver,
                palette,
                palette_offset,
                palette_density,
            )?;

            let out = match backend {
                BackendArg::CpuScalar => {
                    CpuEngine::new(CpuBackendKind::ScalarSingleThread).render(&req)
                }
                BackendArg::CpuRayon => {
                    CpuEngine::new(CpuBackendKind::RayonMultiThread).render(&req)
                }
                BackendArg::CpuAvx2 => CpuEngine::new(CpuBackendKind::SimdAvx2Rayon).render(&req),
                BackendArg::CpuPerturbation => PerturbationEngine::new().render(&req),
                BackendArg::GpuF32 => GpuHeadlessEngine::new(gpu_backend, GpuPrecisionMode::F32)
                    .map_err(|e| e.to_string())?
                    .render(&req),
                BackendArg::GpuDf64 => GpuHeadlessEngine::new(gpu_backend, GpuPrecisionMode::Df64)
                    .map_err(|e| e.to_string())?
                    .render(&req),
                BackendArg::GpuAuto => GpuHeadlessEngine::new(gpu_backend, GpuPrecisionMode::Auto)
                    .map_err(|e| e.to_string())?
                    .render(&req),
            };

            save_rgba_image(&output, out.width, out.height, &out.rgba)
                .map_err(|e| e.to_string())?;

            let s = &out.stats;
            println!("Saved {} ({}x{})", output.display(), out.width, out.height);
            println!(
                "  Backend:            {} [{}]",
                s.backend_name, s.precision_label
            );
            println!("  Effective max iter: {}", s.effective_max_iter);
            println!(
                "  Timings:            total={:.2} ms (compute={:.2} ms, color={:.2} ms, transfer={:.2} ms)",
                s.timings.total_ms, s.timings.compute_ms, s.timings.color_ms, s.timings.upload_ms
            );
            println!(
                "  Throughput:         {:.1} MP/s | {:.2} Giter/s | {:.1} FPS",
                s.megapixels_per_sec(),
                s.giga_iters_per_sec(),
                s.fps()
            );
            if s.has_cpu_counters() {
                println!(
                    "  Early exits:        cardioid={:.1}%, periodicity={:.1}%, mariani={:.1}% (avg {:.1} iter/px)",
                    s.cardioid_skip_pct(),
                    s.periodicity_skip_pct(),
                    s.mariani_silver_skip_pct(),
                    s.avg_iterations
                );
            }
            Ok(())
        }
        Commands::Benchmark {
            width,
            height,
            bookmark,
            max_iter,
            cardioid_check,
            periodicity_check,
            mariani_silver,
            warmup,
            runs,
            gpu_backend,
            csv,
            json,
        } => {
            let runs = runs.max(1);
            let bm = find_bookmark(&bookmark)
                .ok_or_else(|| format!("unknown bookmark '{bookmark}' (run `list-bookmarks`)"))?;
            let req = RenderRequest {
                viewport: bm.to_viewport(width, height),
                params: FractalParams {
                    max_iterations: max_iter,
                    adaptive_iterations: false,
                    cardioid_check,
                    periodicity_check,
                    mariani_silver,
                    ..bm.to_params()
                },
                palette: bm.palette,
                palette_offset: 0.0,
                palette_density: 1.0,
            };

            println!(
                "Benchmarking '{}' ({}x{}, max_iter={}, warmup={}, runs={})",
                bm.name_en, width, height, max_iter, warmup, runs
            );
            println!(
                "CPU AVX2+FMA available: {}\n",
                CpuBackendKind::is_avx2_available()
            );

            let mut rows = Vec::new();
            let mut baseline_ms = 0.0f64;

            for &kind in &CpuBackendKind::ALL {
                let engine = CpuEngine::new(kind);
                for _ in 0..warmup {
                    let _ = engine.render(&req);
                }
                let mut totals = Vec::with_capacity(runs);
                let mut computes = Vec::with_capacity(runs);
                let mut colors = Vec::with_capacity(runs);
                let mut last_stats = None;
                for _ in 0..runs {
                    let out = engine.render(&req);
                    totals.push(out.stats.timings.total_ms);
                    computes.push(out.stats.timings.compute_ms);
                    colors.push(out.stats.timings.color_ms);
                    last_stats = Some(out.stats);
                }
                let med_total = median(totals);
                let med_compute = median(computes);
                let med_color = median(colors);
                if matches!(kind, CpuBackendKind::ScalarSingleThread) {
                    baseline_ms = med_total;
                }
                let stats = last_stats.unwrap();
                let mp_s = (stats.pixels() as f64 / 1_000_000.0) / (med_total / 1000.0);
                let giter_s =
                    (stats.total_iterations as f64 / 1_000_000_000.0) / (med_compute / 1000.0);
                rows.push(BenchmarkRow {
                    backend: stats.backend_name,
                    precision: stats.precision_label,
                    total_ms: med_total,
                    compute_ms: med_compute,
                    color_ms: med_color,
                    megapixels_per_sec: mp_s,
                    giga_iters_per_sec: giter_s,
                    speedup: if baseline_ms > 0.0 {
                        baseline_ms / med_total
                    } else {
                        1.0
                    },
                });
            }

            if req.viewport.needs_deep_precision() {
                let engine = PerturbationEngine::new();
                for _ in 0..warmup {
                    let _ = engine.render(&req);
                }
                let mut totals = Vec::with_capacity(runs);
                let mut computes = Vec::with_capacity(runs);
                let mut colors = Vec::with_capacity(runs);
                let mut last_stats = None;
                for _ in 0..runs {
                    let out = engine.render(&req);
                    totals.push(out.stats.timings.total_ms);
                    computes.push(out.stats.timings.compute_ms);
                    colors.push(out.stats.timings.color_ms);
                    last_stats = Some(out.stats);
                }
                let med_total = median(totals);
                let med_compute = median(computes);
                let med_color = median(colors);
                let stats = last_stats.unwrap();
                let mp_s = (stats.pixels() as f64 / 1_000_000.0) / (med_total / 1000.0);
                let giter_s =
                    (stats.total_iterations as f64 / 1_000_000_000.0) / (med_compute / 1000.0);
                rows.push(BenchmarkRow {
                    backend: stats.backend_name,
                    precision: stats.precision_label,
                    total_ms: med_total,
                    compute_ms: med_compute,
                    color_ms: med_color,
                    megapixels_per_sec: mp_s,
                    giga_iters_per_sec: giter_s,
                    speedup: if baseline_ms > 0.0 {
                        baseline_ms / med_total
                    } else {
                        1.0
                    },
                });
            }

            match GpuHeadlessEngine::new(gpu_backend, GpuPrecisionMode::Auto) {
                Ok(gpu) => {
                    let info = gpu.adapter_info();
                    println!(
                        "GPU Adapter: {} ({}, {})\n",
                        info.name, info.backend, info.device_type
                    );
                    for mode in [GpuPrecisionMode::F32, GpuPrecisionMode::Df64] {
                        for _ in 0..warmup {
                            let _ = gpu.render_with_precision(&req, mode);
                        }
                        let mut totals = Vec::with_capacity(runs);
                        let mut computes = Vec::with_capacity(runs);
                        let mut last_stats = None;
                        for _ in 0..runs {
                            let out = gpu.render_with_precision(&req, mode);
                            // For GPU benchmark rows, report pure GPU shader compute time as compute_ms
                            // and total end-to-end (including CPU staging readback) as total_ms.
                            totals.push(out.stats.timings.total_ms);
                            computes.push(out.stats.timings.compute_ms);
                            last_stats = Some(out.stats);
                        }
                        let med_total = median(totals);
                        let med_compute = median(computes);
                        let stats = last_stats.unwrap();
                        let mp_s = (stats.pixels() as f64 / 1_000_000.0) / (med_total / 1000.0);
                        rows.push(BenchmarkRow {
                            backend: stats.backend_name,
                            precision: stats.precision_label,
                            total_ms: med_total,
                            compute_ms: med_compute,
                            color_ms: 0.0,
                            megapixels_per_sec: mp_s,
                            giga_iters_per_sec: 0.0,
                            speedup: if baseline_ms > 0.0 {
                                baseline_ms / med_total
                            } else {
                                1.0
                            },
                        });
                    }
                }
                Err(err) => {
                    eprintln!("Note: GPU benchmark skipped ({err})\n");
                }
            }

            print!("{}", format_markdown_table(&rows));

            if let Some(csv_path) = csv {
                if let Some(parent) = csv_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                    }
                }
                std::fs::write(&csv_path, export_csv(&rows)).map_err(|e| e.to_string())?;
                println!("\nExported CSV to {}", csv_path.display());
            }
            if let Some(json_path) = json {
                if let Some(parent) = json_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                    }
                }
                std::fs::write(&json_path, export_json(&rows)).map_err(|e| e.to_string())?;
                println!("Exported JSON to {}", json_path.display());
            }
            Ok(())
        }
    }
}
