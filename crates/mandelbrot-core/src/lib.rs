//! Core, backend-agnostic fractal computation engine.
//!
//! This crate has zero UI or GPU dependencies so it can be embedded in CLIs,
//! desktop GUIs, servers, or WebAssembly builds.

pub mod bookmarks;
mod cpu;
pub mod deep;
pub mod engine;
pub mod export;
pub mod fractal;
pub mod metrics;
pub mod palette;
pub mod viewport;

pub use bookmarks::{find_bookmark, Bookmark, BOOKMARKS};
pub use cpu::scalar::recolor_smooth_iters;
pub use deep::{
    required_precision_bits, DeepCenter, PerturbationEngine, DEEP_PRECISION_THRESHOLD,
    MIN_DEEP_SCALE,
};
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
pub use palette::{PaletteId, PaletteLut, LUT_SIZE};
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
                true,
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
                true,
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
            true,
            true,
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
            true,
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
                true,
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
                true,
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
    fn all_palettes_build_valid_luts() {
        for &id in &PaletteId::ALL {
            let lut = id.build_lut();
            assert_eq!(lut.entries.len(), LUT_SIZE);
            assert_eq!(lut.as_rgba_bytes().len(), LUT_SIZE * 4);
            assert_eq!(lut.interior_color, [0, 0, 0, 255]);
            let interior = lut.sample(-1.0, 256, 0.0, 1.0);
            assert_eq!(interior, lut.interior_color);
        }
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
                    cardioid_check: true,
                    periodicity_check: true,
                    mariani_silver: true,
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
                ..low_req.clone()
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
                cardioid_check: true,
                periodicity_check: true,
                mariani_silver: false,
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
    fn deep_viewport_zoom_anchor_invariant_at_e40() {
        use dashu_base::Abs;
        let mut vp = Viewport::new_deep(
            "-0.743643887037158704752191506114774",
            "0.131825904205311970493132056385139",
            1e-40,
            1280,
            720,
        )
        .expect("deep viewport");
        let dc_before = vp.deep_center.clone().expect("deep_center active");
        let px = 400.0;
        let py = 300.0;
        let bits = required_precision_bits(1e-40);
        let anchor_re = (&dc_before.re + deep::f64_to_fbig((px - 640.0) * vp.scale, bits))
            .with_precision(bits)
            .value();
        let anchor_im = (&dc_before.im + deep::f64_to_fbig((py - 360.0) * vp.scale, bits))
            .with_precision(bits)
            .value();

        vp.zoom_at_pixel(10.0, px, py);
        assert!((vp.scale - 1e-41).abs() < 1e-53);

        let dc_after = vp.deep_center.as_ref().expect("deep_center retained");
        let after_re = (&dc_after.re + deep::f64_to_fbig((px - 640.0) * vp.scale, bits))
            .with_precision(bits)
            .value();
        let after_im = (&dc_after.im + deep::f64_to_fbig((py - 360.0) * vp.scale, bits))
            .with_precision(bits)
            .value();
        let err_re = (&anchor_re - &after_re).abs().to_f64().value();
        let err_im = (&anchor_im - &after_im).abs().to_f64().value();
        assert!(err_re < 1e-52, "deep anchor re drifted: {err_re:e}");
        assert!(err_im < 1e-52, "deep anchor im drifted: {err_im:e}");
    }

    #[test]
    fn perturbation_matches_f64_at_mini_mandelbrot() {
        let mini = find_bookmark("mini-mandelbrot").expect("mini-mandelbrot");
        let req = RenderRequest {
            viewport: mini.to_viewport(128, 72),
            params: FractalParams {
                max_iterations: 512,
                adaptive_iterations: false,
                ..mini.to_params()
            },
            palette: PaletteId::Turbo,
            palette_offset: 0.0,
            palette_density: 1.0,
        };
        let cpu = CpuEngine::new(CpuBackendKind::RayonMultiThread).render(&req);
        let pert = PerturbationEngine::new().render(&req);

        let mean_diff = cpu
            .rgba
            .chunks_exact(4)
            .zip(pert.rgba.chunks_exact(4))
            .map(|(a, b)| {
                (a[0] as i32 - b[0] as i32).abs()
                    + (a[1] as i32 - b[1] as i32).abs()
                    + (a[2] as i32 - b[2] as i32).abs()
            })
            .sum::<i32>() as f64
            / ((128 * 72 * 3) as f64);
        assert!(
            mean_diff < 0.5,
            "perturbation diverged from f64 at mini-mandelbrot: {mean_diff:.3}"
        );
    }

    #[test]
    fn perturbation_matches_direct_bigfloat_at_e30() {
        let re_s = "-0.743643887037158704752191506114774";
        let im_s = "0.131825904205311970493132056385139";
        let scale = 1e-30;
        let (w, h) = (24u32, 16u32);
        let max_iter = 1024u32;
        let vp = Viewport::new_deep(re_s, im_s, scale, w, h).expect("deep vp");
        let req = RenderRequest {
            viewport: vp.clone(),
            params: FractalParams {
                kind: FractalKind::Mandelbrot,
                julia_c: Complex64::new(0.0, 0.0),
                max_iterations: max_iter,
                adaptive_iterations: false,
                smooth_coloring: true,
                cardioid_check: true,
                periodicity_check: true,
                mariani_silver: true,
                escape_radius: 16.0,
            },
            palette: PaletteId::Inferno,
            palette_offset: 0.0,
            palette_density: 1.0,
        };

        let pert = PerturbationEngine::new().render(&req);
        let smooth_p = pert.smooth_iters.as_ref().unwrap();

        let bits = required_precision_bits(scale);
        let dc = vp.deep_center.as_ref().unwrap();
        let two = deep::f64_to_fbig(2.0, bits);
        let esc_sq = 256.0;
        let half_w = w as f64 * 0.5;
        let half_h = h as f64 * 0.5;

        let mut mismatches = 0usize;
        for y in 0..h {
            let ci = (&dc.im + deep::f64_to_fbig((y as f64 - half_h) * scale, bits))
                .with_precision(bits)
                .value();
            for x in 0..w {
                let cr = (&dc.re + deep::f64_to_fbig((x as f64 - half_w) * scale, bits))
                    .with_precision(bits)
                    .value();
                let mut zr = deep::f64_to_fbig(0.0, bits);
                let mut zi = deep::f64_to_fbig(0.0, bits);
                let mut truth = -1.0f32;
                for iter in 0..max_iter {
                    let zrf = zr.to_f64().value();
                    let zif = zi.to_f64().value();
                    let mag2 = zrf * zrf + zif * zif;
                    if mag2 > esc_sq {
                        truth = smooth_escape_value(iter, mag2);
                        break;
                    }
                    let zr2 = (&zr * &zr).with_precision(bits).value();
                    let zi2 = (&zi * &zi).with_precision(bits).value();
                    let nr = (&zr2 - &zi2 + &cr).with_precision(bits).value();
                    let ni = ((&two * &zr).with_precision(bits).value() * &zi + &ci)
                        .with_precision(bits)
                        .value();
                    zr = nr;
                    zi = ni;
                }
                let got = smooth_p[(y * w + x) as usize];
                if (truth < 0.0) != (got < 0.0) || (truth >= 0.0 && (truth - got).abs() > 1e-2) {
                    mismatches += 1;
                }
            }
        }
        assert_eq!(
            mismatches, 0,
            "perturbation mismatched direct FBig ground truth at 1e-30 ({mismatches} pixels)"
        );
    }

    #[test]
    fn perturbation_no_false_periodicity_at_e25() {
        let bm = find_bookmark("deep-seahorse-e25").expect("deep-seahorse-e25");
        let req = RenderRequest {
            viewport: bm.to_viewport(32, 18),
            params: FractalParams {
                max_iterations: 16_000,
                adaptive_iterations: false,
                ..bm.to_params()
            },
            palette: bm.palette,
            palette_offset: 0.0,
            palette_density: 1.0,
        };
        let out = PerturbationEngine::new().render(&req);
        assert_eq!(
            out.stats.periodicity_skipped, 0,
            "fixed-tolerance periodicity check falsely triggered at 1e-25"
        );
        let escaped = out
            .smooth_iters
            .as_ref()
            .unwrap()
            .iter()
            .filter(|&&v| v >= 0.0)
            .count();
        assert!(
            escaped as u64 > out.stats.pixels() / 2,
            "expected most pixels at deep-seahorse-e25 to escape, got {escaped}/{}",
            out.stats.pixels()
        );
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

    #[test]
    fn mariani_silver_matches_exact_cpu_on_all_fractals() {
        let scalar = CpuEngine::new(CpuBackendKind::ScalarSingleThread);
        let rayon = CpuEngine::new(CpuBackendKind::RayonMultiThread);
        let rabbit = find_bookmark("julia-rabbit").expect("julia-rabbit");

        for kind in FractalKind::ALL {
            let (vp, julia_c) = if kind == FractalKind::Julia {
                (Viewport::new(0.0, 0.0, 2e-4, 131, 77), rabbit.julia_c)
            } else {
                (
                    Viewport::default_for(kind, 131, 77),
                    Complex64::new(0.0, 0.0),
                )
            };
            let base = RenderRequest {
                viewport: vp,
                params: FractalParams {
                    kind,
                    julia_c,
                    max_iterations: 256,
                    adaptive_iterations: false,
                    smooth_coloring: true,
                    cardioid_check: false,
                    periodicity_check: true,
                    mariani_silver: false,
                    escape_radius: 16.0,
                },
                palette: PaletteId::UltraFractal,
                palette_offset: 0.0,
                palette_density: 1.0,
            };
            let ms_req = RenderRequest {
                params: FractalParams {
                    mariani_silver: true,
                    ..base.params
                },
                ..base.clone()
            };

            let exact = scalar.render(&base);
            let ms_s = scalar.render(&ms_req);
            let ms_r = rayon.render(&ms_req);

            assert_eq!(
                ms_s.rgba, ms_r.rgba,
                "Scalar and Rayon Mariani-Silver differed on {kind}"
            );
            assert_eq!(
                ms_s.rgba, exact.rgba,
                "Mariani-Silver output differed from exact render on {kind}"
            );
            assert_eq!(exact.stats.mariani_silver_skipped, 0);
            if kind != FractalKind::BurningShip {
                assert!(
                    ms_s.stats.mariani_silver_skipped > 0,
                    "expected Mariani-Silver to skip interior pixels on {kind}"
                );
            }
        }
    }

    #[test]
    fn mariani_silver_skips_interior_in_perturbation_engine() {
        let req_off = RenderRequest {
            viewport: Viewport::new(-0.2, 0.0, 1e-3, 128, 96),
            params: FractalParams {
                kind: FractalKind::Mandelbrot,
                max_iterations: 256,
                adaptive_iterations: false,
                smooth_coloring: true,
                cardioid_check: false,
                periodicity_check: true,
                mariani_silver: false,
                ..Default::default()
            },
            palette: PaletteId::Inferno,
            palette_offset: 0.0,
            palette_density: 1.0,
        };
        let req_on = RenderRequest {
            params: FractalParams {
                mariani_silver: true,
                ..req_off.params
            },
            ..req_off.clone()
        };

        let pert = PerturbationEngine::new();
        let out_off = pert.render(&req_off);
        let out_on = pert.render(&req_on);

        assert_eq!(out_off.rgba, out_on.rgba);
        assert_eq!(out_off.stats.mariani_silver_skipped, 0);
        assert!(
            out_on.stats.mariani_silver_skipped > out_on.stats.pixels() / 2,
            "expected >50% Mariani-Silver skip in interior, got {}/{}",
            out_on.stats.mariani_silver_skipped,
            out_on.stats.pixels()
        );
    }

    #[test]
    fn cardioid_check_toggle_controls_skipping_and_matches_exact() {
        let base_on = RenderRequest {
            viewport: Viewport::default_for(FractalKind::Mandelbrot, 160, 90),
            params: FractalParams {
                kind: FractalKind::Mandelbrot,
                max_iterations: 256,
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
        let base_off = RenderRequest {
            params: FractalParams {
                cardioid_check: false,
                ..base_on.params
            },
            ..base_on.clone()
        };

        let engines: Vec<Box<dyn FractalEngine>> = vec![
            Box::new(CpuEngine::new(CpuBackendKind::ScalarSingleThread)),
            Box::new(CpuEngine::new(CpuBackendKind::RayonMultiThread)),
            Box::new(CpuEngine::new(CpuBackendKind::SimdAvx2Rayon)),
            Box::new(PerturbationEngine::new()),
        ];
        for engine in engines {
            let on = engine.render(&base_on);
            let off = engine.render(&base_off);
            assert_eq!(
                on.rgba,
                off.rgba,
                "cardioid toggle changed output on {}",
                engine.name()
            );
            assert_eq!(
                off.stats.cardioid_skipped,
                0,
                "expected 0 cardioid skips when disabled on {}",
                engine.name()
            );
            assert!(
                on.stats.cardioid_skipped > on.stats.pixels() / 10,
                "expected >10% cardioid skip on {}, got {}/{}",
                engine.name(),
                on.stats.cardioid_skipped,
                on.stats.pixels()
            );
        }
    }

    #[test]
    fn cardioid_safe_margin_has_zero_false_positives() {
        let probes = [
            (-0.75, 0.0),
            (0.25, 0.0),
            (-1.25, 0.0),
            (-0.5, 0.0),
            (-1.0, 0.0),
        ];
        for (cr, ci) in probes {
            for dy in -5..=5 {
                for dx in -5..=5 {
                    let x = cr + dx as f64 * 1e-6;
                    let y = ci + dy as f64 * 1e-6;
                    if fractal::in_cardioid_or_period2_bulb_safe(x, y, 1e-11) {
                        assert!(
                            naive_mandelbrot_interior(x, y, 1000),
                            "false positive safe cardioid/bulb hit at ({x}, {y})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn periodicity_check_toggle_controls_brent_skipping() {
        let rabbit = find_bookmark("julia-rabbit").expect("julia-rabbit");
        let req_on = RenderRequest {
            viewport: Viewport::new(0.0, 0.0, 2e-4, 128, 72),
            params: FractalParams {
                kind: FractalKind::Julia,
                julia_c: rabbit.julia_c,
                max_iterations: 1500,
                adaptive_iterations: false,
                smooth_coloring: true,
                cardioid_check: true,
                periodicity_check: true,
                mariani_silver: false,
                escape_radius: 16.0,
            },
            palette: rabbit.palette,
            palette_offset: 0.0,
            palette_density: 1.0,
        };
        let req_off = RenderRequest {
            params: FractalParams {
                periodicity_check: false,
                ..req_on.params
            },
            ..req_on.clone()
        };

        let engine = CpuEngine::new(CpuBackendKind::RayonMultiThread);
        let on = engine.render(&req_on);
        let off = engine.render(&req_off);

        assert_eq!(off.stats.periodicity_skipped, 0);
        assert!(on.stats.periodicity_skipped > on.stats.pixels() / 2);
        assert!(on.stats.avg_iterations < off.stats.avg_iterations * 0.25);

        let si_on = on.smooth_iters.as_ref().unwrap();
        let si_off = off.smooth_iters.as_ref().unwrap();
        let mismatches = si_on
            .iter()
            .zip(si_off.iter())
            .filter(|(&a, &b)| (a < 0.0) != (b < 0.0))
            .count();
        assert_eq!(mismatches, 0);
    }
}
