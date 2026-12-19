use rayon::prelude::*;
use std::time::Instant;

use crate::cpu::{mariani_silver, RowCounters};
use crate::engine::{RenderOutput, RenderRequest};
use crate::fractal::{in_cardioid_or_period2_bulb, smooth_escape_value, FractalKind};
use crate::metrics::{FrameTimings, RenderStats};

/// Evaluates a single pixel using double-precision scalar math with optional
/// cardioid/period-2 bulb skipping and Brent's periodicity detection.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_pixel_scalar(
    cr: f64,
    ci: f64,
    kind: FractalKind,
    julia_cr: f64,
    julia_ci: f64,
    max_iter: u32,
    escape_sq: f64,
    smooth: bool,
    cardioid_check: bool,
    periodicity_check: bool,
    counters: &mut RowCounters,
) -> f32 {
    let (mut zr, mut zi, c_re, c_im) = match kind {
        FractalKind::Mandelbrot => {
            if cardioid_check && in_cardioid_or_period2_bulb(cr, ci) {
                counters.interior_pixels += 1;
                counters.cardioid_skipped += 1;
                return -1.0;
            }
            (0.0, 0.0, cr, ci)
        }
        FractalKind::Julia => (cr, ci, julia_cr, julia_ci),
        FractalKind::BurningShip => (0.0, 0.0, cr, ci),
    };

    let mut zr2 = zr * zr;
    let mut zi2 = zi * zi;

    // Brent's power-of-2 cycle detection state (enabled for deep interior regions).
    let mut old_zr = zr;
    let mut old_zi = zi;
    let mut period = 0u32;
    let mut next_period = 16u32;
    let check_period = periodicity_check && max_iter >= 64;
    let tol = 1e-14;

    let mut iter = 0u32;
    while iter < max_iter {
        if zr2 + zi2 > escape_sq {
            counters.total_iterations += iter as u64;
            return if smooth {
                smooth_escape_value(iter, zr2 + zi2)
            } else {
                iter as f32
            };
        }

        let (nr, ni) = match kind {
            FractalKind::BurningShip => {
                let azr = zr.abs();
                let azi = zi.abs();
                (zr2 - zi2 + c_re, 2.0 * azr * azi + c_im)
            }
            FractalKind::Mandelbrot | FractalKind::Julia => {
                (zr2 - zi2 + c_re, 2.0 * zr * zi + c_im)
            }
        };

        zr = nr;
        zi = ni;
        zr2 = zr * zr;
        zi2 = zi * zi;
        iter += 1;

        if check_period {
            if (zr - old_zr).abs() < tol && (zi - old_zi).abs() < tol {
                counters.total_iterations += iter as u64;
                counters.interior_pixels += 1;
                counters.periodicity_skipped += 1;
                return -1.0;
            }
            period += 1;
            if period >= next_period {
                old_zr = zr;
                old_zi = zi;
                period = 0;
                next_period = next_period.saturating_mul(2);
            }
        }
    }

    counters.total_iterations += max_iter as u64;
    counters.interior_pixels += 1;
    -1.0
}

pub(crate) fn render_scalar(req: &RenderRequest, parallel: bool) -> RenderOutput {
    let vp = &req.viewport;
    let width = vp.width as usize;
    let height = vp.height as usize;
    let total_px = width * height;

    let effective_max_iter = req.params.effective_max_iter(vp.scale, vp.width);
    let escape_sq = req.params.escape_radius_sq();
    let kind = req.params.kind;
    let julia_cr = req.params.julia_c.re;
    let julia_ci = req.params.julia_c.im;
    let smooth = req.params.smooth_coloring;
    let cardioid_check = req.params.cardioid_check;
    let periodicity_check = req.params.periodicity_check;
    let half_w = vp.width as f64 * 0.5;
    let half_h = vp.height as f64 * 0.5;
    let scale = vp.scale;
    let cx = vp.center_x;
    let cy = vp.center_y;

    let t_total_start = Instant::now();
    let t_compute_start = Instant::now();

    let (smooth_iters, counters) = if req.params.mariani_silver {
        mariani_silver::render_mariani_silver(width, height, parallel, |x, y, rc| {
            let cr = cx + (x as f64 - half_w) * scale;
            let ci = cy + (y as f64 - half_h) * scale;
            eval_pixel_scalar(
                cr,
                ci,
                kind,
                julia_cr,
                julia_ci,
                effective_max_iter,
                escape_sq,
                smooth,
                cardioid_check,
                periodicity_check,
                rc,
            )
        })
    } else {
        let mut buf = vec![0.0f32; total_px];
        let rc = if parallel {
            buf.par_chunks_mut(width)
                .enumerate()
                .map(|(y, row)| {
                    let ci = cy + (y as f64 - half_h) * scale;
                    let mut rc = RowCounters::default();
                    for (x, out) in row.iter_mut().enumerate() {
                        let cr = cx + (x as f64 - half_w) * scale;
                        *out = eval_pixel_scalar(
                            cr,
                            ci,
                            kind,
                            julia_cr,
                            julia_ci,
                            effective_max_iter,
                            escape_sq,
                            smooth,
                            cardioid_check,
                            periodicity_check,
                            &mut rc,
                        );
                    }
                    rc
                })
                .reduce(RowCounters::default, RowCounters::merge)
        } else {
            let mut rc = RowCounters::default();
            for (y, row) in buf.chunks_mut(width).enumerate() {
                let ci = cy + (y as f64 - half_h) * scale;
                for (x, out) in row.iter_mut().enumerate() {
                    let cr = cx + (x as f64 - half_w) * scale;
                    *out = eval_pixel_scalar(
                        cr,
                        ci,
                        kind,
                        julia_cr,
                        julia_ci,
                        effective_max_iter,
                        escape_sq,
                        smooth,
                        cardioid_check,
                        periodicity_check,
                        &mut rc,
                    );
                }
            }
            rc
        };
        (buf, rc)
    };
    let compute_ms = t_compute_start.elapsed().as_secs_f64() * 1000.0;

    let t_color_start = Instant::now();
    let rgba = colorize_buffer(
        &smooth_iters,
        req.palette,
        effective_max_iter,
        req.palette_offset,
        req.palette_density,
        parallel,
    );
    let color_ms = t_color_start.elapsed().as_secs_f64() * 1000.0;
    let total_ms = t_total_start.elapsed().as_secs_f64() * 1000.0;

    let backend_name = if parallel {
        "CPU Rayon (f64)"
    } else {
        "CPU Scalar 1T (f64)"
    };

    let stats = RenderStats {
        backend_name: backend_name.to_string(),
        precision_label: "f64".to_string(),
        width: vp.width,
        height: vp.height,
        effective_max_iter,
        total_iterations: counters.total_iterations,
        avg_iterations: counters.total_iterations as f64 / total_px.max(1) as f64,
        interior_pixels: counters.interior_pixels,
        cardioid_skipped: counters.cardioid_skipped,
        periodicity_skipped: counters.periodicity_skipped,
        mariani_silver_skipped: counters.mariani_silver_skipped,
        timings: FrameTimings {
            compute_ms,
            color_ms,
            upload_ms: 0.0,
            total_ms,
        },
    };

    RenderOutput {
        width: vp.width,
        height: vp.height,
        rgba,
        smooth_iters: Some(smooth_iters),
        stats,
    }
}

/// Recolors a cached smooth-iteration buffer without recomputing the fractal.
///
/// Returns `(rgba8_pixels, color_ms)`.
pub fn recolor_smooth_iters(
    smooth_iters: &[f32],
    palette: crate::palette::PaletteId,
    max_iter: u32,
    offset: f32,
    density: f32,
    parallel: bool,
) -> (Vec<u8>, f64) {
    let t0 = Instant::now();
    let rgba = colorize_buffer(smooth_iters, palette, max_iter, offset, density, parallel);
    let color_ms = t0.elapsed().as_secs_f64() * 1000.0;
    (rgba, color_ms)
}

/// Maps a smooth-iteration buffer into packed RGBA8 pixels using the shared `PaletteLut`.
pub(crate) fn colorize_buffer(
    smooth_iters: &[f32],
    palette: crate::palette::PaletteId,
    max_iter: u32,
    offset: f32,
    density: f32,
    parallel: bool,
) -> Vec<u8> {
    let lut = palette.build_lut();
    let mut rgba = vec![0u8; smooth_iters.len() * 4];
    if parallel {
        rgba.par_chunks_mut(4)
            .zip(smooth_iters.par_iter())
            .for_each(|(dst, &val)| {
                let c = lut.sample(val, max_iter, offset, density);
                dst.copy_from_slice(&c);
            });
    } else {
        for (dst, &val) in rgba.chunks_mut(4).zip(smooth_iters.iter()) {
            let c = lut.sample(val, max_iter, offset, density);
            dst.copy_from_slice(&c);
        }
    }
    rgba
}
