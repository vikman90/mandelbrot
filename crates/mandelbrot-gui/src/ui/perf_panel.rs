use egui::{Color32, CornerRadius, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, Vec2};
use mandelbrot_core::{export_csv, export_json, BenchmarkRow, FrameHistory, RenderStats};
use mandelbrot_gpu::GpuAdapterInfo;

use crate::i18n::Strings;

/// Renders the per-image performance analyzer panel (timings, throughput,
/// 120-frame latency chart, and live multi-backend comparison table).
#[allow(clippy::too_many_arguments)]
pub fn show_perf_panel(
    ui: &mut egui::Ui,
    s: &Strings,
    stats: &RenderStats,
    history: &FrameHistory,
    gpu_info: Option<&GpuAdapterInfo>,
    benchmark_running: bool,
    benchmark_rows: &[BenchmarkRow],
    on_run_benchmark: &mut bool,
    on_export_message: &mut Option<String>,
) {
    ui.heading(s.perf_analyzer);
    ui.separator();

    // Active backend & GPU adapter info.
    egui::Grid::new("perf_backend_grid")
        .num_columns(2)
        .spacing(Vec2::new(8.0, 4.0))
        .show(ui, |ui| {
            ui.label(RichText::new(s.backend).weak());
            ui.label(RichText::new(&stats.backend_name).strong());
            ui.end_row();

            ui.label(RichText::new(s.col_precision).weak());
            ui.label(&stats.precision_label);
            ui.end_row();

            ui.label(RichText::new(s.resolution).weak());
            ui.label(format!("{}×{}", stats.width, stats.height));
            ui.end_row();

            if let Some(info) = gpu_info {
                ui.label(RichText::new(s.gpu_adapter).weak());
                ui.label(format!("{} ({})", info.name, info.backend));
                ui.end_row();
            }
        });

    ui.add_space(8.0);
    ui.label(RichText::new(s.frame_breakdown).strong());
    let t = &stats.timings;
    let total = t.total_ms.max(0.001);

    // Stacked horizontal proportion bar.
    let (bar_rect, _) =
        ui.allocate_exact_size(Vec2::new(ui.available_width(), 16.0), Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(bar_rect, CornerRadius::same(3), Color32::from_gray(35));

    let comp_w = (t.compute_ms / total) as f32 * bar_rect.width();
    let col_w = (t.color_ms / total) as f32 * bar_rect.width();
    let up_w = (t.upload_ms / total) as f32 * bar_rect.width();

    let mut x = bar_rect.left();
    if comp_w > 0.5 {
        let r = Rect::from_min_size(
            Pos2::new(x, bar_rect.top()),
            Vec2::new(comp_w, bar_rect.height()),
        );
        painter.rect_filled(r, CornerRadius::same(2), Color32::from_rgb(56, 152, 255));
        x += comp_w;
    }
    if col_w > 0.5 {
        let r = Rect::from_min_size(
            Pos2::new(x, bar_rect.top()),
            Vec2::new(col_w, bar_rect.height()),
        );
        painter.rect_filled(r, CornerRadius::same(2), Color32::from_rgb(255, 176, 46));
        x += col_w;
    }
    if up_w > 0.5 {
        let w = up_w.min((bar_rect.right() - x).max(0.0));
        let r = Rect::from_min_size(
            Pos2::new(x, bar_rect.top()),
            Vec2::new(w, bar_rect.height()),
        );
        painter.rect_filled(r, CornerRadius::same(2), Color32::from_rgb(80, 214, 138));
    }

    egui::Grid::new("perf_timing_grid")
        .num_columns(2)
        .spacing(Vec2::new(8.0, 2.0))
        .show(ui, |ui| {
            ui.colored_label(Color32::from_rgb(56, 152, 255), format!("■ {}", s.compute));
            ui.monospace(format!("{:.2} ms", t.compute_ms));
            ui.end_row();
            ui.colored_label(
                Color32::from_rgb(255, 176, 46),
                format!("■ {}", s.color_map),
            );
            ui.monospace(format!("{:.2} ms", t.color_ms));
            ui.end_row();
            ui.colored_label(Color32::from_rgb(80, 214, 138), format!("■ {}", s.transfer));
            ui.monospace(format!("{:.2} ms", t.upload_ms));
            ui.end_row();
            ui.label(RichText::new(s.total).strong());
            ui.monospace(format!("{:.2} ms ({:.1} FPS)", t.total_ms, stats.fps()));
            ui.end_row();
        });

    ui.add_space(8.0);
    ui.label(RichText::new(s.throughput).strong());
    egui::Grid::new("perf_throughput_grid")
        .num_columns(2)
        .spacing(Vec2::new(8.0, 2.0))
        .show(ui, |ui| {
            ui.label("MP/s");
            ui.monospace(format!("{:.1}", stats.megapixels_per_sec()));
            ui.end_row();
            ui.label("Giter/s");
            ui.monospace(if stats.total_iterations > 0 {
                format!("{:.2}", stats.giga_iters_per_sec())
            } else {
                "— (GPU)".to_string()
            });
            ui.end_row();
            ui.label(s.max_iterations);
            ui.monospace(format!("{}", stats.effective_max_iter));
            ui.end_row();
            if stats.has_cpu_counters() {
                ui.label(s.early_exits);
                ui.monospace(format!(
                    "cardioid {:.1}% · cycle {:.1}% · border {:.1}%",
                    stats.cardioid_skip_pct(),
                    stats.periodicity_skip_pct(),
                    stats.mariani_silver_skip_pct()
                ));
                ui.end_row();
            }
        });

    ui.add_space(8.0);
    ui.label(RichText::new(s.latency_history).strong());
    draw_latency_chart(ui, history);

    let sum = history.summary();
    if sum.count > 0 {
        ui.monospace(format!(
            "min {:.1} · avg {:.1} · p95 {:.1} · max {:.1} ms",
            sum.min_ms, sum.avg_ms, sum.p95_ms, sum.max_ms
        ));
    }

    ui.add_space(10.0);
    ui.separator();
    let btn_label = if benchmark_running {
        s.benchmarking
    } else {
        s.benchmark_current_view
    };
    if ui
        .add_enabled(!benchmark_running, egui::Button::new(btn_label))
        .clicked()
    {
        *on_run_benchmark = true;
    }

    if !benchmark_rows.is_empty() {
        ui.add_space(6.0);
        egui::Grid::new("benchmark_results_grid")
            .striped(true)
            .num_columns(5)
            .spacing(Vec2::new(8.0, 4.0))
            .show(ui, |ui| {
                ui.label(RichText::new(s.col_backend).strong());
                ui.label(RichText::new(s.col_precision).strong());
                ui.label(RichText::new(s.col_total).strong());
                ui.label(RichText::new(s.col_compute).strong());
                ui.label(RichText::new(s.col_speedup).strong());
                ui.end_row();

                for r in benchmark_rows {
                    ui.label(&r.backend);
                    ui.label(&r.precision);
                    ui.monospace(format!("{:.1}ms", r.total_ms));
                    ui.monospace(format!("{:.1}ms", r.compute_ms));
                    ui.monospace(format!("{:.1}x", r.speedup));
                    ui.end_row();
                }
            });

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            if ui.button(s.export_csv).clicked() {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("CSV", &["csv"])
                    .set_file_name("mandelbrot_benchmark.csv")
                    .save_file()
                {
                    match std::fs::write(&path, export_csv(benchmark_rows)) {
                        Ok(()) => {
                            *on_export_message =
                                Some(format!("{} {}", s.status_saved, path.display()))
                        }
                        Err(e) => {
                            *on_export_message = Some(format!("{}: {e}", s.status_export_error))
                        }
                    }
                }
            }
            if ui.button(s.export_json).clicked() {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("JSON", &["json"])
                    .set_file_name("mandelbrot_benchmark.json")
                    .save_file()
                {
                    match std::fs::write(&path, export_json(benchmark_rows)) {
                        Ok(()) => {
                            *on_export_message =
                                Some(format!("{} {}", s.status_saved, path.display()))
                        }
                        Err(e) => {
                            *on_export_message = Some(format!("{}: {e}", s.status_export_error))
                        }
                    }
                }
            }
        });
    }
}

fn draw_latency_chart(ui: &mut egui::Ui, history: &FrameHistory) {
    let height = 74.0;
    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), height), Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(4), Color32::from_gray(24));
    painter.rect_stroke(
        rect,
        CornerRadius::same(4),
        Stroke::new(1.0_f32, Color32::from_gray(60)),
        StrokeKind::Inside,
    );

    let samples = history.samples();
    if samples.is_empty() {
        return;
    }

    let max_val = samples.iter().map(|f| f.total_ms).fold(20.0_f64, f64::max) * 1.15;

    // 60 FPS reference line (16.67 ms).
    if 16.67 < max_val {
        let y = rect.bottom() - (16.67 / max_val) as f32 * rect.height();
        painter.line_segment(
            [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
            Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(80, 214, 138, 120)),
        );
        painter.text(
            Pos2::new(rect.left() + 4.0, y - 2.0),
            egui::Align2::LEFT_BOTTOM,
            "60 FPS (16.7ms)",
            egui::FontId::monospace(9.0),
            Color32::from_rgba_unmultiplied(120, 230, 165, 200),
        );
    }

    let count = samples.len();
    let step_x = rect.width() / count.max(1) as f32;
    for (i, sample) in samples.iter().enumerate() {
        let h = ((sample.total_ms / max_val) as f32 * rect.height()).clamp(1.0, rect.height());
        let color = if sample.total_ms <= 16.67 {
            Color32::from_rgb(76, 194, 255)
        } else if sample.total_ms <= 33.3 {
            Color32::from_rgb(255, 192, 66)
        } else {
            Color32::from_rgb(255, 96, 96)
        };
        let x0 = rect.left() + i as f32 * step_x;
        let bar = Rect::from_min_max(
            Pos2::new(x0, rect.bottom() - h),
            Pos2::new(
                (x0 + (step_x - 1.0).max(1.0)).min(rect.right()),
                rect.bottom(),
            ),
        );
        painter.rect_filled(bar, CornerRadius::ZERO, color);
    }
}
