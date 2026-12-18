//! Core, backend-agnostic fractal computation engine.
//!
//! This crate has zero UI or GPU dependencies so it can be embedded in CLIs,
//! desktop GUIs, servers, or WebAssembly builds.

pub mod bookmarks;
mod cpu;
pub mod engine;
pub mod export;
pub mod fractal;
pub mod metrics;
pub mod palette;
pub mod viewport;

pub use bookmarks::{find_bookmark, Bookmark, BOOKMARKS};
pub use cpu::scalar::recolor_smooth_iters;
pub use engine::{CpuBackendKind, CpuEngine, FractalEngine, RenderOutput, RenderRequest};
pub use export::{save_rgba_image, ExportError};
pub use fractal::{
    adaptive_max_iter, in_cardioid_or_period2_bulb, smooth_escape_value, Complex64, FractalKind,
    FractalParams,
};
pub use metrics::{
    export_csv, export_json, format_markdown_table, BenchmarkRow, FrameHistory, FrameTimings,
    HistorySummary, RenderStats,
};
pub use palette::{rgb_from_wavelength, PaletteId, PaletteLut, LUT_SIZE};
pub use viewport::Viewport;

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_mandelbrot_interior(cr: f64, ci: f64, max_iter: u32) -> bool {
        let mut zr = 0.0;
        let mut zi = 0.0;
        for _ in 0..max_iter {
            let nr = zr * zr - zi * zi + cr;
            let ni = 2.0 * zr * zi + ci;
            zr = nr;
            zi = ni;
            if zr * zr + zi * zi > 4.0 {
                return false;
            }
        }
        true
    }

    #[test]
    fn known_mathematical_points() {
        let mut counters = cpu::RowCounters::default();
        let esc_sq = 256.0;
        // Origin and period-2 bulb center are interior.
        assert!(
            cpu::scalar::eval_pixel_scalar(
                0.0,
                0.0,
                FractalKind::Mandelbrot,
                0.0,
                0.0,
                256,
                esc_sq,
                true,
                &mut counters
            ) < 0.0
        );
        assert!(
            cpu::scalar::eval_pixel_scalar(
                -1.0,
                0.0,
                FractalKind::Mandelbrot,
                0.0,
                0.0,
                256,
                esc_sq,
                true,
                &mut counters
            ) < 0.0
        );
        // Far exterior starts at z=(0,0), updates to z=(20,20), and escapes at iter=1.
        let far = cpu::scalar::eval_pixel_scalar(
            20.0,
            20.0,
            FractalKind::Mandelbrot,
            0.0,
            0.0,
            256,
            esc_sq,
            false,
            &mut counters,
        );
        assert_eq!(far, 1.0);
        // Seahorse valley point escapes with positive smooth value.
        let sh = cpu::scalar::eval_pixel_scalar(
            -0.75,
            0.1,
            FractalKind::Mandelbrot,
            0.0,
            0.0,
            512,
            esc_sq,
            true,
            &mut counters,
        );
        assert!(sh > 0.0 && sh.is_finite());
        // Julia with c = 0 is the unit disk.
        assert!(
            cpu::scalar::eval_pixel_scalar(
                0.5,
                0.5,
                FractalKind::Julia,
                0.0,
                0.0,
                128,
                esc_sq,
                true,
                &mut counters
            ) < 0.0
        );
        assert!(
            cpu::scalar::eval_pixel_scalar(
                1.2,
                0.0,
                FractalKind::Julia,
                0.0,
                0.0,
                128,
                esc_sq,
                true,
                &mut counters
            ) >= 0.0
        );
    }

    #[test]
    fn cardioid_and_bulb_match_naive_loop() {
        for iy in -40..=40 {
            let ci = iy as f64 * 0.02;
            for ix in -80..=20 {
                let cr = ix as f64 * 0.02;
                if in_cardioid_or_period2_bulb(cr, ci) {
                    assert!(
                        naive_mandelbrot_interior(cr, ci, 1000),
                        "false positive cardioid/bulb hit at ({cr}, {ci})"
                    );
                }
            }
        }
    }

    #[test]
    fn viewport_zoom_keeps_cursor_anchor_fixed() {
        let mut vp = Viewport::default_for(FractalKind::Mandelbrot, 1280, 720);
        let px = 412.5;
        let py = 289.25;
        let before = vp.pixel_to_complex(px, py);
        vp.zoom_at_pixel(4.0, px, py);
        let after = vp.pixel_to_complex(px, py);
        assert!((before.re - after.re).abs() < 1e-12);
        assert!((before.im - after.im).abs() < 1e-12);
    }

    #[test]
    fn all_palettes_build_valid_luts_and_classic_matches_2014() {
        for &id in &PaletteId::ALL {
            let lut = id.build_lut();
            assert_eq!(lut.entries.len(), LUT_SIZE);
            assert_eq!(lut.as_rgba_bytes().len(), LUT_SIZE * 4);
            let interior = lut.sample(-1.0, 256, 0.0, 1.0);
            assert_eq!(interior, lut.interior_color);
        }
        let spec = PaletteId::ClassicSpectrum.build_lut();
        assert_eq!(spec.interior_color, [48, 0, 0, 255]);
        assert_eq!(spec.entries[0], rgb_from_wavelength(380.0));
        let copper = PaletteId::ClassicCopper.build_lut();
        assert_eq!(copper.interior_color, [30, 8, 0, 255]);
        let ocean = PaletteId::ClassicOcean.build_lut();
        assert_eq!(ocean.interior_color, [0, 32, 0, 255]);
    }

    #[test]
    fn cpu_backends_agree_on_all_fractals() {
        let scalar = CpuEngine::new(CpuBackendKind::ScalarSingleThread);
        let rayon = CpuEngine::new(CpuBackendKind::RayonMultiThread);
        let simd = CpuEngine::new(CpuBackendKind::SimdAvx2Rayon);

        for &kind in &FractalKind::ALL {
            // 1. Low-horizon exact check (below the 53-bit chaotic divergence horizon):
            // scalar and AVX2 must agree on every single pixel, including the odd-width tail.
            let low_req = RenderRequest {
                viewport: Viewport::default_for(kind, 127, 73),
                params: FractalParams {
                    kind,
                    julia_c: Complex64::new(-0.8, 0.156),
                    max_iterations: 40,
                    adaptive_iterations: false,
                    smooth_coloring: true,
                    escape_radius: 16.0,
                },
                palette: PaletteId::UltraFractal,
                palette_offset: 0.0,
                palette_density: 1.0,
            };
            let low_s = scalar.render(&low_req);
            let low_v = simd.render(&low_req);
            let si_ls = low_s.smooth_iters.as_ref().unwrap();
            let si_lv = low_v.smooth_iters.as_ref().unwrap();
            let low_mismatches = si_ls
                .iter()
                .zip(si_lv.iter())
                .filter(|(&a, &b)| (a < 0.0) != (b < 0.0) || (a >= 0.0 && (a - b).abs() > 1e-3))
                .count();
            assert_eq!(
                low_mismatches, 0,
                "low-horizon SIMD mismatch ({low_mismatches}) on {kind}"
            );

            // 2. High-iteration check: Rayon must be bit-identical to Scalar; AVX2+FMA allows
            // tiny divergence caused solely by single-rounding FMA vs scalar mul+add in chaotic
            // orbits (strongest in non-holomorphic Burning Ship).
            let high_req = RenderRequest {
                params: FractalParams {
                    max_iterations: 200,
                    ..low_req.params
                },
                ..low_req
            };
            let out_s = scalar.render(&high_req);
            let out_r = rayon.render(&high_req);
            let out_v = simd.render(&high_req);

            assert_eq!(out_s.rgba, out_r.rgba, "rayon mismatch on {kind}");

            let si_s = out_s.smooth_iters.as_ref().unwrap();
            let si_v = out_v.smooth_iters.as_ref().unwrap();
            let mismatches = si_s
                .iter()
                .zip(si_v.iter())
                .filter(|(&a, &b)| (a < 0.0) != (b < 0.0) || (a >= 0.0 && (a - b).abs() > 1e-2))
                .count();
            let max_pct = match kind {
                FractalKind::BurningShip => 0.02,
                FractalKind::Mandelbrot | FractalKind::Julia => 0.001,
            };
            let max_allowed = (si_s.len() as f64 * max_pct).ceil() as usize;
            assert!(
                mismatches <= max_allowed,
                "too many high-iter SIMD mismatches ({mismatches}/{}, limit {max_allowed}) on {kind}",
                si_s.len()
            );
        }
    }

    #[test]
    fn avx2_periodicity_skips_julia_interior_holes() {
        let rabbit = find_bookmark("julia-rabbit").expect("julia-rabbit bookmark");
        let req = RenderRequest {
            viewport: Viewport::new(0.0, 0.0, 2e-4, 128, 72),
            params: FractalParams {
                kind: FractalKind::Julia,
                julia_c: rabbit.julia_c,
                max_iterations: 2000,
                adaptive_iterations: false,
                smooth_coloring: true,
                escape_radius: 16.0,
            },
            palette: rabbit.palette,
            palette_offset: 0.0,
            palette_density: 1.0,
        };
        let scalar = CpuEngine::new(CpuBackendKind::ScalarSingleThread).render(&req);
        let simd = CpuEngine::new(CpuBackendKind::SimdAvx2Rayon).render(&req);

        assert!(
            simd.stats.periodicity_skipped > simd.stats.pixels() / 2,
            "expected >50% periodicity skip in Julia interior, got {}/{}",
            simd.stats.periodicity_skipped,
            simd.stats.pixels()
        );
        assert!(
            simd.stats.avg_iterations < 250.0,
            "expected low avg iterations via periodicity exit, got {:.1}",
            simd.stats.avg_iterations
        );

        let si_s = scalar.smooth_iters.as_ref().unwrap();
        let si_v = simd.smooth_iters.as_ref().unwrap();
        let class_mismatches = si_s
            .iter()
            .zip(si_v.iter())
            .filter(|(&a, &b)| (a < 0.0) != (b < 0.0))
            .count();
        assert_eq!(
            class_mismatches, 0,
            "interior/exterior classification mismatch between scalar and AVX2"
        );
    }

    #[test]
    fn recolor_smooth_iters_matches_full_render() {
        let engine = CpuEngine::new(CpuBackendKind::RayonMultiThread);
        let base_req = RenderRequest {
            viewport: Viewport::default_for(FractalKind::Mandelbrot, 160, 90),
            params: FractalParams {
                max_iterations: 256,
                adaptive_iterations: false,
                ..Default::default()
            },
            palette: PaletteId::UltraFractal,
            palette_offset: 0.0,
            palette_density: 1.0,
        };
        let base_out = engine.render(&base_req);
        let smooth = base_out.smooth_iters.as_ref().expect("CPU smooth_iters");

        let (recolored, color_ms) =
            recolor_smooth_iters(smooth, PaletteId::Inferno, 256, 0.37, 2.5, true);
        assert!(color_ms >= 0.0);

        let full_out = engine.render(&RenderRequest {
            palette: PaletteId::Inferno,
            palette_offset: 0.37,
            palette_density: 2.5,
            ..base_req
        });
        assert_eq!(recolored, full_out.rgba);
    }

    #[test]
    fn frame_history_and_benchmark_exporters() {
        let mut hist = FrameHistory::new(4);
        for ms in [10.0, 20.0, 30.0, 40.0, 50.0] {
            hist.push(FrameTimings {
                compute_ms: ms,
                color_ms: 1.0,
                upload_ms: 0.5,
                total_ms: ms,
            });
        }
        let s = hist.summary();
        assert_eq!(s.count, 4);
        assert_eq!(s.min_ms, 20.0);
        assert_eq!(s.max_ms, 50.0);
        assert!((s.avg_ms - 35.0).abs() < 1e-9);

        let rows = vec![BenchmarkRow {
            backend: "CPU Scalar 1T".to_string(),
            precision: "f64".to_string(),
            total_ms: 100.0,
            compute_ms: 95.0,
            color_ms: 5.0,
            megapixels_per_sec: 9.2,
            giga_iters_per_sec: 1.5,
            speedup: 1.0,
        }];
        assert!(export_csv(&rows).contains("CPU Scalar 1T"));
        assert!(export_json(&rows).contains("megapixels_per_sec"));
        assert!(format_markdown_table(&rows).contains("| CPU Scalar 1T |"));
    }
}
