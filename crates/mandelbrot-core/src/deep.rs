use dashu_base::Abs;
use dashu_float::round::mode::HalfEven;
use dashu_float::{DBig, FBig};

/// Binary arbitrary-precision floating-point type with IEEE round-to-nearest-even rounding.
pub type BigFloat = FBig<HalfEven>;
use rayon::prelude::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::str::FromStr;
use std::time::Instant;

use crate::cpu::scalar::colorize_buffer;
use crate::cpu::{mariani_silver, RowCounters};
use crate::engine::{FractalEngine, RenderOutput, RenderRequest};
use crate::fractal::{
    in_cardioid_or_period2_bulb, in_cardioid_or_period2_bulb_safe, smooth_escape_value, FractalKind,
};
use crate::metrics::{FrameTimings, RenderStats};

/// Minimum allowed viewport pixel scale in deep-zoom mode (`f64` delta underflow guard:
/// `(1e-140)^2 = 1e-280 > f64::MIN_POSITIVE`).
pub const MIN_DEEP_SCALE: f64 = 1e-140;

/// Scale threshold below which `PerturbationEngine` is preferred over standard `f64`.
pub const DEEP_PRECISION_THRESHOLD: f64 = 1e-13;

/// Computes the binary precision (in bits) required to resolve neighboring pixels at `scale`.
#[inline]
pub fn required_precision_bits(scale: f64) -> usize {
    let clamped = scale.max(1e-150);
    let needed = (-clamped.log2()).ceil().max(0.0) as usize + 96;
    let rounded = needed.div_ceil(64) * 64;
    rounded.clamp(128, 1024)
}

/// Arbitrary-precision complex center coordinate backed by pure-Rust `dashu_float::FBig`.
#[derive(Debug, Clone)]
pub struct DeepCenter {
    pub re: BigFloat,
    pub im: BigFloat,
}

impl PartialEq for DeepCenter {
    fn eq(&self, other: &Self) -> bool {
        self.re == other.re && self.im == other.im
    }
}

impl DeepCenter {
    /// Constructs a `DeepCenter` from `f64` values with at least `bits` binary precision.
    pub fn from_f64(re: f64, im: f64, bits: usize) -> Self {
        let p = bits.max(128);
        Self {
            re: f64_to_fbig(re, p),
            im: f64_to_fbig(im, p),
        }
    }

    /// Parses exact decimal strings (with optional scientific notation) into `FBig`.
    pub fn from_decimal_str(re: &str, im: &str, bits: usize) -> Result<Self, String> {
        let p = bits.max(128);
        let re_d =
            DBig::from_str(re.trim()).map_err(|e| format!("invalid real coord '{re}': {e}"))?;
        let im_d =
            DBig::from_str(im.trim()).map_err(|e| format!("invalid imag coord '{im}': {e}"))?;
        let re_b = dbig_to_fbig(&re_d, p);
        let im_b = dbig_to_fbig(&im_d, p);
        Ok(Self { re: re_b, im: im_b })
    }

    /// Ensures both components have at least `bits` of binary precision.
    pub fn ensure_precision(&mut self, bits: usize) {
        let target = bits.max(128);
        if self.re.precision() < target {
            self.re = self.re.clone().with_precision(target).value();
        }
        if self.im.precision() < target {
            self.im = self.im.clone().with_precision(target).value();
        }
    }

    /// Lossy conversion back to `f64` for HUD display and shallow fallback.
    pub fn to_f64(&self) -> (f64, f64) {
        (self.re.to_f64().value(), self.im.to_f64().value())
    }

    /// Formats both components as base-10 strings rounded to `digits` significant digits.
    pub fn to_decimal_strings(&self, digits: usize) -> (String, String) {
        let re_d = fbig_to_dbig(&self.re, digits);
        let im_d = fbig_to_dbig(&self.im, digits);
        (re_d.to_string(), im_d.to_string())
    }
}

#[derive(Serialize, Deserialize)]
struct DeepCenterRepr {
    re: String,
    im: String,
}

impl Serialize for DeepCenter {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let digits = (self.re.precision().max(self.im.precision()) as f64
            * std::f64::consts::LOG10_2)
            .ceil() as usize
            + 8;
        let (re, im) = self.to_decimal_strings(digits.max(30));
        DeepCenterRepr { re, im }.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for DeepCenter {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let repr = DeepCenterRepr::deserialize(deserializer)?;
        let est_digits = repr.re.len().max(repr.im.len()).max(30);
        let bits = ((est_digits as f64 * 3.322).ceil() as usize + 64).div_ceil(64) * 64;
        Self::from_decimal_str(&repr.re, &repr.im, bits.clamp(128, 1024))
            .map_err(serde::de::Error::custom)
    }
}

#[inline]
pub(crate) fn f64_to_fbig(x: f64, bits: usize) -> BigFloat {
    let f = BigFloat::try_from(x).unwrap_or(BigFloat::ZERO);
    f.with_precision(bits.max(128)).value()
}

fn dbig_to_fbig(d: &DBig, bits: usize) -> BigFloat {
    let p = bits.max(128);
    let f_base: BigFloat = d.clone().with_base::<2>().value().with_rounding();
    f_base.with_precision(p).value()
}

fn fbig_to_dbig(f: &BigFloat, digits: usize) -> DBig {
    let d: DBig = f.clone().with_base::<10>().value().with_rounding();
    d.with_precision(digits.max(10)).value()
}

/// Computes an arbitrary-precision reference orbit starting at `Z_0 = 0` for Mandelbrot / Burning Ship,
/// or `Z_0 = z0` with constant `c` for Julia.
fn compute_reference_orbit(
    kind: FractalKind,
    cr: &BigFloat,
    ci: &BigFloat,
    julia_cr: &BigFloat,
    julia_ci: &BigFloat,
    max_iter: u32,
    bits: usize,
) -> Vec<(f64, f64)> {
    let two = f64_to_fbig(2.0, bits);
    let mut orbit = Vec::with_capacity((max_iter as usize).min(4096));

    let (mut zr, mut zi, c_re, c_im) = match kind {
        FractalKind::Mandelbrot | FractalKind::BurningShip => {
            (f64_to_fbig(0.0, bits), f64_to_fbig(0.0, bits), cr, ci)
        }
        FractalKind::Julia => (cr.clone(), ci.clone(), julia_cr, julia_ci),
    };

    let escape_limit = 65_536.0; // Large enough so perturbation stays accurate through smooth exit.

    for _ in 0..max_iter {
        let zrf = zr.to_f64().value();
        let zif = zi.to_f64().value();
        orbit.push((zrf, zif));

        if !zrf.is_finite() || !zif.is_finite() || zrf * zrf + zif * zif > escape_limit {
            break;
        }

        let zr2 = (&zr * &zr).with_precision(bits).value();
        let zi2 = (&zi * &zi).with_precision(bits).value();
        let nr = (&zr2 - &zi2 + c_re).with_precision(bits).value();
        let ni = match kind {
            FractalKind::BurningShip => {
                let azr = zr.clone().abs();
                let azi = zi.clone().abs();
                ((&two * &azr).with_precision(bits).value() * &azi + c_im)
                    .with_precision(bits)
                    .value()
            }
            FractalKind::Mandelbrot | FractalKind::Julia => {
                ((&two * &zr).with_precision(bits).value() * &zi + c_im)
                    .with_precision(bits)
                    .value()
            }
        };
        zr = nr;
        zi = ni;
    }

    orbit
}

/// Cancellation-free evaluation of `|x + dx| - |x|` for Burning Ship perturbation.
#[inline(always)]
fn diff_abs(x: f64, dx: f64) -> f64 {
    let sum = x + dx;
    if x >= 0.0 {
        if sum >= 0.0 {
            dx
        } else {
            -(2.0 * x + dx)
        }
    } else if sum >= 0.0 {
        2.0 * x + dx
    } else {
        -dx
    }
}

/// Deep-zoom fractal engine using **Perturbation Theory** with **Zhuoran rebasing**.
///
/// Computes a single (or coarse-probed) arbitrary-precision reference orbit on CPU
/// using pure-Rust `dashu_float::FBig`, then evaluates every pixel's delta orbit in
/// fast row-parallel `f64`, seamlessly supporting zooms down to `scale = 1e-140`.
#[derive(Debug, Clone, Copy, Default)]
pub struct PerturbationEngine;

impl PerturbationEngine {
    pub fn new() -> Self {
        Self
    }
}

impl FractalEngine for PerturbationEngine {
    fn name(&self) -> &str {
        "CPU Perturbation + Rayon"
    }

    fn precision_label(&self, req: &RenderRequest) -> String {
        let bits = required_precision_bits(req.viewport.scale);
        format!("FBig {bits}b + f64 δ")
    }

    fn render(&self, req: &RenderRequest) -> RenderOutput {
        let vp = &req.viewport;
        let width = vp.width as usize;
        let height = vp.height as usize;
        let total_px = width * height;
        let effective_max_iter = req.params.effective_max_iter(vp.scale, vp.width);
        let escape_sq = req.params.escape_radius_sq();
        let kind = req.params.kind;
        let smooth = req.params.smooth_coloring;
        let bits = required_precision_bits(vp.scale);
        let half_w = vp.width as f64 * 0.5;
        let half_h = vp.height as f64 * 0.5;
        let scale = vp.scale;

        let t_total_start = Instant::now();
        let t_compute_start = Instant::now();

        let (center_re, center_im) = match &vp.deep_center {
            Some(dc) => {
                let mut c = dc.clone();
                c.ensure_precision(bits);
                (c.re, c.im)
            }
            None => (
                f64_to_fbig(vp.center_x, bits),
                f64_to_fbig(vp.center_y, bits),
            ),
        };
        let julia_cr = f64_to_fbig(req.params.julia_c.re, bits);
        let julia_ci = f64_to_fbig(req.params.julia_c.im, bits);

        // Select best reference orbit: try center first; if it escapes early, probe a 5x5 grid.
        let mut best_offset_px = (half_w, half_h);
        let mut ref_orbit = compute_reference_orbit(
            kind,
            &center_re,
            &center_im,
            &julia_cr,
            &julia_ci,
            effective_max_iter,
            bits,
        );

        if ref_orbit.len() < effective_max_iter as usize && kind != FractalKind::Julia {
            let mut found_full = false;
            for gy in 0..5 {
                if found_full {
                    break;
                }
                for gx in 0..5 {
                    if gx == 2 && gy == 2 {
                        continue; // Already tested center.
                    }
                    let px = (gx as f64 + 0.5) * (vp.width as f64 / 5.0);
                    let py = (gy as f64 + 0.5) * (vp.height as f64 / 5.0);
                    let cand_re = (&center_re + f64_to_fbig((px - half_w) * scale, bits))
                        .with_precision(bits)
                        .value();
                    let cand_im = (&center_im + f64_to_fbig((py - half_h) * scale, bits))
                        .with_precision(bits)
                        .value();
                    let cand_orbit = compute_reference_orbit(
                        kind,
                        &cand_re,
                        &cand_im,
                        &julia_cr,
                        &julia_ci,
                        effective_max_iter,
                        bits,
                    );
                    if cand_orbit.len() > ref_orbit.len() {
                        ref_orbit = cand_orbit;
                        best_offset_px = (px, py);
                        if ref_orbit.len() >= effective_max_iter as usize {
                            found_full = true;
                            break;
                        }
                    }
                }
            }
        }

        let (ref_px_x, ref_px_y) = best_offset_px;
        let orbit_slice = ref_orbit.as_slice();
        let julia_c_re_f64 = req.params.julia_c.re;
        let julia_c_im_f64 = req.params.julia_c.im;
        let cardioid_check = req.params.cardioid_check;
        let allow_period_check = req.params.periodicity_check && scale >= 1e-12;
        let vp_cx = vp.center_x;
        let vp_cy = vp.center_y;

        let try_cardioid = |x: usize, y: usize, rc: &mut RowCounters| -> bool {
            if !cardioid_check || kind != FractalKind::Mandelbrot {
                return false;
            }
            let cr_f64 = vp_cx + (x as f64 - half_w) * scale;
            let ci_f64 = vp_cy + (y as f64 - half_h) * scale;
            let hit = if scale >= 1e-12 {
                in_cardioid_or_period2_bulb(cr_f64, ci_f64)
            } else {
                in_cardioid_or_period2_bulb_safe(cr_f64, ci_f64, 1e-11)
            };
            if hit {
                rc.interior_pixels += 1;
                rc.cardioid_skipped += 1;
                true
            } else {
                false
            }
        };

        let (smooth_iters, counters) = if req.params.mariani_silver {
            mariani_silver::render_mariani_silver(width, height, true, |x, y, rc| {
                if try_cardioid(x, y, rc) {
                    return -1.0;
                }
                let dcr = (x as f64 - ref_px_x) * scale;
                let dci = (y as f64 - ref_px_y) * scale;
                eval_pixel_perturbation(
                    orbit_slice,
                    kind,
                    dcr,
                    dci,
                    julia_c_re_f64,
                    julia_c_im_f64,
                    effective_max_iter,
                    escape_sq,
                    smooth,
                    allow_period_check,
                    rc,
                )
            })
        } else {
            let mut buf = vec![0.0f32; total_px];
            let rc = buf
                .par_chunks_mut(width)
                .enumerate()
                .map(|(y, row)| {
                    let dci = (y as f64 - ref_px_y) * scale;
                    let mut rc = RowCounters::default();
                    for (x, out) in row.iter_mut().enumerate() {
                        if try_cardioid(x, y, &mut rc) {
                            *out = -1.0;
                            continue;
                        }
                        let dcr = (x as f64 - ref_px_x) * scale;
                        *out = eval_pixel_perturbation(
                            orbit_slice,
                            kind,
                            dcr,
                            dci,
                            julia_c_re_f64,
                            julia_c_im_f64,
                            effective_max_iter,
                            escape_sq,
                            smooth,
                            allow_period_check,
                            &mut rc,
                        );
                    }
                    rc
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
            backend_name: self.name().to_string(),
            precision_label: format!("FBig {bits}b + f64 δ"),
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
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn eval_pixel_perturbation(
    ref_orbit: &[(f64, f64)],
    kind: FractalKind,
    dcr: f64,
    dci: f64,
    julia_cr: f64,
    julia_ci: f64,
    max_iter: u32,
    escape_sq: f64,
    smooth: bool,
    allow_period_check: bool,
    counters: &mut RowCounters,
) -> f32 {
    let last_ref = ref_orbit.len().saturating_sub(1);
    let (mut dzr, mut dzi) = if kind == FractalKind::Julia {
        (dcr, dci)
    } else {
        (0.0, 0.0)
    };
    let dc_re = if kind == FractalKind::Julia { 0.0 } else { dcr };
    let dc_im = if kind == FractalKind::Julia { 0.0 } else { dci };

    let mut ref_idx = 0usize;
    let mut old_zr = 0.0f64;
    let mut old_zi = 0.0f64;
    let mut period = 0u32;
    let mut next_period = 16u32;
    // Fixed f64 tolerance (1e-13) falsely marks deep-zoom orbits (scale < 1e-12) as
    // periodic when they transiently pass near a previous point before escaping.
    let check_period = allow_period_check && max_iter >= 64 && kind != FractalKind::BurningShip;
    let tol = 1e-13;

    for iter in 0..max_iter {
        let (mut zr_ref, mut zi_ref) = ref_orbit[ref_idx];
        let mut zr = zr_ref + dzr;
        let mut zi = zi_ref + dzi;
        let z_mag2 = zr * zr + zi * zi;

        if z_mag2 > escape_sq {
            counters.total_iterations += iter as u64;
            return if smooth {
                smooth_escape_value(iter, z_mag2)
            } else {
                iter as f32
            };
        }

        // For Julia, if the reference orbit escaped early, finish directly in f64.
        if kind == FractalKind::Julia && ref_idx >= last_ref {
            let mut zrf = zr;
            let mut zif = zi;
            for j in iter..max_iter {
                let zr2 = zrf * zrf;
                let zi2 = zif * zif;
                if zr2 + zi2 > escape_sq {
                    counters.total_iterations += j as u64;
                    return if smooth {
                        smooth_escape_value(j, zr2 + zi2)
                    } else {
                        j as f32
                    };
                }
                let nr = zr2 - zi2 + julia_cr;
                let ni = 2.0 * zrf * zif + julia_ci;
                zrf = nr;
                zif = ni;
            }
            counters.total_iterations += max_iter as u64;
            counters.interior_pixels += 1;
            return -1.0;
        }

        // Zhuoran rebasing for Mandelbrot / Burning Ship: resets delta to Z_0 = 0
        // whenever |z| < |dz| or the reference orbit ends, eliminating glitches.
        if kind != FractalKind::Julia {
            let dz_mag2 = dzr * dzr + dzi * dzi;
            if z_mag2 < dz_mag2 || ref_idx >= last_ref {
                dzr = zr;
                dzi = zi;
                ref_idx = 0;
                zr_ref = 0.0;
                zi_ref = 0.0;
            }
        }

        let (ndzr, ndzi) = match kind {
            FractalKind::BurningShip => {
                let nr = 2.0 * (zr_ref * dzr - zi_ref * dzi) + (dzr * dzr - dzi * dzi) + dc_re;
                let dax = diff_abs(zr_ref, dzr);
                let day = diff_abs(zi_ref, dzi);
                let ni = 2.0 * (zr_ref.abs() * day + zi_ref.abs() * dax + dax * day) + dc_im;
                (nr, ni)
            }
            FractalKind::Mandelbrot | FractalKind::Julia => {
                let nr = 2.0 * (zr_ref * dzr - zi_ref * dzi) + (dzr * dzr - dzi * dzi) + dc_re;
                let ni = 2.0 * (zr_ref * dzi + zi_ref * dzr) + 2.0 * dzr * dzi + dc_im;
                (nr, ni)
            }
        };

        dzr = ndzr;
        dzi = ndzi;
        ref_idx += 1;

        if check_period {
            let (nr_ref, ni_ref) = ref_orbit[ref_idx.min(last_ref)];
            zr = nr_ref + dzr;
            zi = ni_ref + dzi;
            if (zr - old_zr).abs() < tol && (zi - old_zi).abs() < tol {
                counters.total_iterations += (iter + 1) as u64;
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
