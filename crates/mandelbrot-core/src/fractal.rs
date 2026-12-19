use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

/// Supported escape-time fractal families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum FractalKind {
    #[default]
    Mandelbrot,
    Julia,
    BurningShip,
}

impl FractalKind {
    pub const ALL: [FractalKind; 3] = [
        FractalKind::Mandelbrot,
        FractalKind::Julia,
        FractalKind::BurningShip,
    ];

    pub fn slug(self) -> &'static str {
        match self {
            FractalKind::Mandelbrot => "mandelbrot",
            FractalKind::Julia => "julia",
            FractalKind::BurningShip => "burning-ship",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            FractalKind::Mandelbrot => "Mandelbrot",
            FractalKind::Julia => "Julia",
            FractalKind::BurningShip => "Burning Ship",
        }
    }
}

impl fmt::Display for FractalKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.display_name())
    }
}

impl FromStr for FractalKind {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "mandelbrot" | "m" => Ok(FractalKind::Mandelbrot),
            "julia" | "j" => Ok(FractalKind::Julia),
            "burning-ship" | "burning_ship" | "burningship" | "bs" => Ok(FractalKind::BurningShip),
            other => Err(format!(
                "unknown fractal '{other}' (expected: mandelbrot, julia, burning-ship)"
            )),
        }
    }
}

/// Double-precision complex number.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct Complex64 {
    pub re: f64,
    pub im: f64,
}

impl Complex64 {
    #[inline]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
}

fn default_true() -> bool {
    true
}

/// Mathematical parameters controlling fractal evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FractalParams {
    pub kind: FractalKind,
    /// Constant `c` used when evaluating the Julia set.
    pub julia_c: Complex64,
    /// Base iteration cap (or exact cap when `adaptive_iterations` is `false`).
    pub max_iterations: u32,
    /// Automatically scale the iteration limit upward as zoom deepens.
    pub adaptive_iterations: bool,
    /// Emit continuous normalized escape counts instead of integer bands.
    pub smooth_coloring: bool,
    /// Analytically skip Mandelbrot main cardioid and period-2 bulb interiors.
    #[serde(default = "default_true")]
    pub cardioid_check: bool,
    /// Detect attracting periodic orbits via Brent's cycle detection.
    #[serde(default = "default_true")]
    pub periodicity_check: bool,
    /// Use Mariani-Silver recursive boundary tracing on CPU engines to fill
    /// uniform interior (black) regions without evaluating every pixel.
    #[serde(default = "default_true")]
    pub mariani_silver: bool,
    /// Escape radius (not squared). Larger values improve smooth-coloring continuity.
    pub escape_radius: f64,
}

impl Default for FractalParams {
    fn default() -> Self {
        Self {
            kind: FractalKind::Mandelbrot,
            julia_c: Complex64::new(-0.8, 0.156),
            max_iterations: 512,
            adaptive_iterations: true,
            smooth_coloring: true,
            cardioid_check: true,
            periodicity_check: true,
            mariani_silver: true,
            escape_radius: 16.0,
        }
    }
}

impl FractalParams {
    /// Returns the effective iteration cap for a given pixel scale and viewport width.
    #[inline]
    pub fn effective_max_iter(&self, scale: f64, width: u32) -> u32 {
        if self.adaptive_iterations {
            adaptive_max_iter(scale, width, self.max_iterations)
        } else {
            self.max_iterations.clamp(16, 65_536)
        }
    }

    /// Returns the squared escape radius used inside the iteration loop.
    #[inline]
    pub fn escape_radius_sq(&self) -> f64 {
        let r = if self.smooth_coloring {
            self.escape_radius.max(4.0)
        } else {
            self.escape_radius.max(2.0)
        };
        r * r
    }
}

/// Computes an adaptive iteration limit that increases with `log10(zoom)`.
#[inline]
pub fn adaptive_max_iter(scale: f64, width: u32, base_max: u32) -> u32 {
    let base_scale = 3.5 / width.max(1) as f64;
    let zoom = (base_scale / scale.max(f64::MIN_POSITIVE)).max(1.0);
    let bonus = (zoom.log10().max(0.0) * 140.0) as u32;
    base_max.saturating_add(bonus).clamp(64, 65_536)
}

/// Analytical interior test for the Mandelbrot main cardioid and period-2 bulb.
///
/// Skipping these regions avoids running `max_iterations` for ~30-40% of pixels
/// in overview renders.
#[inline(always)]
pub fn in_cardioid_or_period2_bulb(cr: f64, ci: f64) -> bool {
    let ci2 = ci * ci;
    // Period-2 bulb: centered at (-1, 0) with radius 1/4.
    let xp1 = cr + 1.0;
    if xp1 * xp1 + ci2 < 0.0625 {
        return true;
    }
    // Main cardioid.
    let xm = cr - 0.25;
    let q = xm * xm + ci2;
    q * (q + xm) < 0.25 * ci2
}

/// Conservative variant of [`in_cardioid_or_period2_bulb`] that shrinks the
/// accepted region by `margin` to prevent false positives when using `f64`
/// coordinates at deep-zoom scales.
#[inline(always)]
pub fn in_cardioid_or_period2_bulb_safe(cr: f64, ci: f64, margin: f64) -> bool {
    let ci2 = ci * ci;
    let xp1 = cr + 1.0;
    if xp1 * xp1 + ci2 + margin < 0.0625 {
        return true;
    }
    let xm = cr - 0.25;
    let q = xm * xm + ci2;
    q * (q + xm) + margin < 0.25 * ci2
}

/// Computes the normalized smooth escape count from `(iter, zr2 + zi2)`.
#[inline(always)]
pub fn smooth_escape_value(iter: u32, mag_sq: f64) -> f32 {
    let log_zn = 0.5 * mag_sq.ln();
    let nu = (log_zn / std::f64::consts::LN_2).ln() / std::f64::consts::LN_2;
    let value = (iter as f64) + 1.0 - nu;
    if value.is_finite() && value >= 0.0 {
        value as f32
    } else {
        iter as f32
    }
}
