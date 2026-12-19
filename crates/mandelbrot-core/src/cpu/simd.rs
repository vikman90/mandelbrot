use crate::engine::{RenderOutput, RenderRequest};
#[cfg(target_arch = "x86_64")]
use crate::{
    cpu::mariani_silver,
    cpu::scalar::{colorize_buffer, eval_pixel_scalar},
    cpu::RowCounters,
    fractal::{smooth_escape_value, FractalKind},
    metrics::{FrameTimings, RenderStats},
};
#[cfg(target_arch = "x86_64")]
use rayon::prelude::*;
#[cfg(target_arch = "x86_64")]
use std::time::Instant;

/// Returns `true` when the host CPU supports both AVX2 and FMA instructions at runtime.
#[inline]
pub fn is_avx2_fma_available() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

/// Renders using 4-wide `f64` AVX2+FMA vectors across Rayon rows when available,
/// cleanly falling back to Rayon scalar on CPUs without AVX2+FMA.
pub(crate) fn render_simd(req: &RenderRequest) -> RenderOutput {
    #[cfg(target_arch = "x86_64")]
    {
        if is_avx2_fma_available() {
            return render_avx2_rayon(req);
        }
    }
    let mut out = crate::cpu::scalar::render_scalar(req, true);
    out.stats.backend_name = "CPU Rayon Fallback (f64)".to_string();
    out
}

#[cfg(target_arch = "x86_64")]
fn render_avx2_rayon(req: &RenderRequest) -> RenderOutput {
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
        mariani_silver::render_mariani_silver_with_span(
            width,
            height,
            true,
            |x, y, rc| {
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
            },
            |x_start, y, dst, rc| {
                let ci = cy + (y as f64 - half_h) * scale;
                // Safety: guarded by runtime `is_avx2_fma_available()` check above.
                let span_counters = unsafe {
                    eval_row_avx2(
                        dst,
                        x_start,
                        cx,
                        half_w,
                        scale,
                        ci,
                        kind,
                        julia_cr,
                        julia_ci,
                        effective_max_iter,
                        escape_sq,
                        smooth,
                        cardioid_check,
                        periodicity_check,
                    )
                };
                *rc = rc.merge(span_counters);
            },
        )
    } else {
        let mut buf = vec![0.0f32; total_px];
        let rc = buf
            .par_chunks_mut(width)
            .enumerate()
            .map(|(y, row)| {
                let ci = cy + (y as f64 - half_h) * scale;
                // Safety: guarded by runtime `is_avx2_fma_available()` check above.
                unsafe {
                    eval_row_avx2(
                        row,
                        0,
                        cx,
                        half_w,
                        scale,
                        ci,
                        kind,
                        julia_cr,
                        julia_ci,
                        effective_max_iter,
                        escape_sq,
                        smooth,
                        cardioid_check,
                        periodicity_check,
                    )
                }
            })
            .reduce(RowCounters::default, RowCounters::merge);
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
        true,
    );
    let color_ms = t_color_start.elapsed().as_secs_f64() * 1000.0;
    let total_ms = t_total_start.elapsed().as_secs_f64() * 1000.0;

    let stats = RenderStats {
        backend_name: "CPU AVX2+FMA + Rayon (f64)".to_string(),
        precision_label: "f64 x4 AVX2".to_string(),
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_row_avx2(
    row: &mut [f32],
    x_offset: usize,
    cx: f64,
    half_w: f64,
    scale: f64,
    ci: f64,
    kind: FractalKind,
    julia_cr: f64,
    julia_ci: f64,
    max_iter: u32,
    escape_sq: f64,
    smooth: bool,
    cardioid_check: bool,
    periodicity_check: bool,
) -> RowCounters {
    use std::arch::x86_64::*;

    let mut counters = RowCounters::default();
    let width = row.len();
    let simd_end = width & !3;

    let v_scale = _mm256_set1_pd(scale);
    let v_cx = _mm256_set1_pd(cx);
    let v_half_w = _mm256_set1_pd(half_w);
    let v_ci = _mm256_set1_pd(ci);
    let v_lane_offsets = _mm256_setr_pd(0.0, 1.0, 2.0, 3.0);
    let v_escape = _mm256_set1_pd(escape_sq);
    let v_one = _mm256_set1_pd(1.0);
    let v_zero = _mm256_setzero_pd();
    let v_two = _mm256_set1_pd(2.0);
    let v_sign_mask = _mm256_set1_pd(-0.0);
    let v_quarter = _mm256_set1_pd(0.25);
    let v_bulb_r2 = _mm256_set1_pd(0.0625);
    let v_julia_cr = _mm256_set1_pd(julia_cr);
    let v_julia_ci = _mm256_set1_pd(julia_ci);

    let mut x = 0usize;
    while x < simd_end {
        let vx = _mm256_add_pd(_mm256_set1_pd((x_offset + x) as f64), v_lane_offsets);
        let v_cr = _mm256_fmadd_pd(_mm256_sub_pd(vx, v_half_w), v_scale, v_cx);

        let (mut zr, mut zi, c_re, c_im, mut active) = match kind {
            FractalKind::Mandelbrot => {
                if cardioid_check {
                    let ci2 = _mm256_mul_pd(v_ci, v_ci);
                    let xp1 = _mm256_add_pd(v_cr, v_one);
                    let in_bulb =
                        _mm256_cmp_pd(_mm256_fmadd_pd(xp1, xp1, ci2), v_bulb_r2, _CMP_LT_OQ);
                    let xm = _mm256_sub_pd(v_cr, v_quarter);
                    let q = _mm256_fmadd_pd(xm, xm, ci2);
                    let in_cardioid = _mm256_cmp_pd(
                        _mm256_mul_pd(q, _mm256_add_pd(q, xm)),
                        _mm256_mul_pd(v_quarter, ci2),
                        _CMP_LT_OQ,
                    );
                    let inside = _mm256_or_pd(in_bulb, in_cardioid);
                    let inside_mask = _mm256_movemask_pd(inside);
                    let skipped = inside_mask.count_ones() as u64;
                    if skipped > 0 {
                        counters.cardioid_skipped += skipped;
                        counters.interior_pixels += skipped;
                    }
                    if inside_mask == 0xF {
                        row[x..x + 4].fill(-1.0);
                        x += 4;
                        continue;
                    }
                    let active =
                        _mm256_andnot_pd(inside, _mm256_cmp_pd(v_zero, v_zero, _CMP_EQ_OQ));
                    (v_zero, v_zero, v_cr, v_ci, active)
                } else {
                    (
                        v_zero,
                        v_zero,
                        v_cr,
                        v_ci,
                        _mm256_cmp_pd(v_zero, v_zero, _CMP_EQ_OQ),
                    )
                }
            }
            FractalKind::Julia => (
                v_cr,
                v_ci,
                v_julia_cr,
                v_julia_ci,
                _mm256_cmp_pd(v_zero, v_zero, _CMP_EQ_OQ),
            ),
            FractalKind::BurningShip => (
                v_zero,
                v_zero,
                v_cr,
                v_ci,
                _mm256_cmp_pd(v_zero, v_zero, _CMP_EQ_OQ),
            ),
        };

        let mut zr2 = _mm256_mul_pd(zr, zr);
        let mut zi2 = _mm256_mul_pd(zi, zi);
        let mut iters = v_zero;
        let mut final_mag_sq = _mm256_add_pd(zr2, zi2);

        // Brent's power-of-2 cycle detection for deep interior regions (Fatou basins / bulbs).
        let mut old_zr = zr;
        let mut old_zi = zi;
        let mut period = 0u32;
        let mut next_period = 16u32;
        let check_period = periodicity_check && max_iter >= 64;
        let v_tol = _mm256_set1_pd(1e-13);
        let mut periodic = v_zero;

        for _ in 0..max_iter {
            let mag_sq = _mm256_add_pd(zr2, zi2);
            let still_in = _mm256_cmp_pd(mag_sq, v_escape, _CMP_LE_OQ);
            let newly_active = _mm256_and_pd(active, still_in);

            let active_bits = _mm256_movemask_pd(newly_active);
            // Capture magnitude for any lane exiting right now (was active, now escaped).
            let just_escaped = _mm256_andnot_pd(still_in, active);
            final_mag_sq = _mm256_blendv_pd(final_mag_sq, mag_sq, just_escaped);
            active = newly_active;

            if active_bits == 0 {
                break;
            }
            counters.total_iterations += active_bits.count_ones() as u64;

            let (nr, ni) = match kind {
                FractalKind::BurningShip => {
                    let azr = _mm256_andnot_pd(v_sign_mask, zr);
                    let azi = _mm256_andnot_pd(v_sign_mask, zi);
                    let r = _mm256_add_pd(_mm256_sub_pd(zr2, zi2), c_re);
                    let i = _mm256_fmadd_pd(_mm256_mul_pd(v_two, azr), azi, c_im);
                    (r, i)
                }
                FractalKind::Mandelbrot | FractalKind::Julia => {
                    let r = _mm256_add_pd(_mm256_sub_pd(zr2, zi2), c_re);
                    let i = _mm256_fmadd_pd(_mm256_mul_pd(v_two, zr), zi, c_im);
                    (r, i)
                }
            };

            zr = _mm256_blendv_pd(zr, nr, active);
            zi = _mm256_blendv_pd(zi, ni, active);
            zr2 = _mm256_mul_pd(zr, zr);
            zi2 = _mm256_mul_pd(zi, zi);
            iters = _mm256_add_pd(iters, _mm256_and_pd(active, v_one));

            if check_period {
                let dr = _mm256_andnot_pd(v_sign_mask, _mm256_sub_pd(zr, old_zr));
                let di = _mm256_andnot_pd(v_sign_mask, _mm256_sub_pd(zi, old_zi));
                let close_r = _mm256_cmp_pd(dr, v_tol, _CMP_LT_OQ);
                let close_i = _mm256_cmp_pd(di, v_tol, _CMP_LT_OQ);
                let hit = _mm256_and_pd(active, _mm256_and_pd(close_r, close_i));
                let hit_bits = _mm256_movemask_pd(hit);
                if hit_bits != 0 {
                    counters.periodicity_skipped += hit_bits.count_ones() as u64;
                    periodic = _mm256_or_pd(periodic, hit);
                    active = _mm256_andnot_pd(hit, active);
                    if _mm256_movemask_pd(active) == 0 {
                        break;
                    }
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

        // Any lane still active after `max_iter` iterations or caught in a periodic cycle is interior.
        let mut it_arr = [0.0f64; 4];
        let mut mag_arr = [0.0f64; 4];
        _mm256_storeu_pd(it_arr.as_mut_ptr(), iters);
        _mm256_storeu_pd(mag_arr.as_mut_ptr(), final_mag_sq);
        let all_interior = _mm256_or_pd(active, periodic);
        let interior_mask = _mm256_movemask_pd(all_interior);

        // Cardioid/bulb pixels were already counted as interior earlier; avoid double counting
        // by only counting `active` / `periodic` lanes that started outside cardioid/bulb.
        counters.interior_pixels += interior_mask.count_ones() as u64;

        for lane in 0..4 {
            let escaped = (interior_mask & (1 << lane)) == 0;
            // Distinguish cardioid-skipped lanes (their `mag_arr[lane]` was 0.0 and `it_arr[lane]` == 0.0).
            if cardioid_check
                && kind == FractalKind::Mandelbrot
                && it_arr[lane] == 0.0
                && mag_arr[lane] <= escape_sq
            {
                row[x + lane] = -1.0;
            } else if escaped {
                let it = it_arr[lane] as u32;
                row[x + lane] = if smooth {
                    smooth_escape_value(it, mag_arr[lane])
                } else {
                    it as f32
                };
            } else {
                row[x + lane] = -1.0;
            }
        }

        x += 4;
    }

    // Scalar tail for widths not divisible by 4.
    for (offset, out) in row[simd_end..].iter_mut().enumerate() {
        let cr = cx + ((x_offset + simd_end + offset) as f64 - half_w) * scale;
        *out = eval_pixel_scalar(
            cr,
            ci,
            kind,
            julia_cr,
            julia_ci,
            max_iter,
            escape_sq,
            smooth,
            cardioid_check,
            periodicity_check,
            &mut counters,
        );
    }

    counters
}
