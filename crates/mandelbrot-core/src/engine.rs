use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

use crate::cpu::{scalar, simd};
use crate::fractal::FractalParams;
use crate::metrics::RenderStats;
use crate::palette::PaletteId;
use crate::viewport::Viewport;

/// Complete, backend-agnostic specification of a single frame to render.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct RenderRequest {
    pub viewport: Viewport,
    pub params: FractalParams,
    pub palette: PaletteId,
    /// Normalized cyclic phase shift in `[0.0, 1.0)`.
    pub palette_offset: f32,
    /// Frequency multiplier controlling color-band density.
    pub palette_density: f32,
}

impl Default for RenderRequest {
    fn default() -> Self {
        let params = FractalParams::default();
        Self {
            viewport: Viewport::default_for(params.kind, 1280, 720),
            params,
            palette: PaletteId::UltraFractal,
            palette_offset: 0.0,
            palette_density: 1.0,
        }
    }
}

/// Output image buffer plus telemetry produced by any [`FractalEngine`].
#[derive(Debug, Clone)]
pub struct RenderOutput {
    pub width: u32,
    pub height: u32,
    /// Tightly packed RGBA8 pixel buffer (`width * height * 4` bytes, row-major).
    pub rgba: Vec<u8>,
    /// Optional raw smooth-iteration buffer (`-1.0` for interior), populated by CPU backends.
    pub smooth_iters: Option<Vec<f32>>,
    pub stats: RenderStats,
}

/// Primary abstraction decoupling fractal computation from CLI and GUI layers.
///
/// Implementing this trait is all that is required to plug in new backends—
/// including a future **Perturbation Theory** deep-zoom engine using an
/// arbitrary-precision reference orbit with glitch-free rebasing—without
/// changing any UI or CLI code.
pub trait FractalEngine: Send + Sync {
    /// Human-readable backend identifier shown in HUD and benchmark tables.
    fn name(&self) -> &str;

    /// Effective numeric precision label for a given request (e.g., `"f64"`, `"df64"`).
    fn precision_label(&self, req: &RenderRequest) -> String;

    /// Renders `req` to an RGBA8 buffer accompanied by per-stage timing metrics.
    fn render(&self, req: &RenderRequest) -> RenderOutput;
}

/// Available pure-CPU execution strategies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum CpuBackendKind {
    ScalarSingleThread,
    RayonMultiThread,
    #[default]
    SimdAvx2Rayon,
}

impl CpuBackendKind {
    pub const ALL: [CpuBackendKind; 3] = [
        CpuBackendKind::ScalarSingleThread,
        CpuBackendKind::RayonMultiThread,
        CpuBackendKind::SimdAvx2Rayon,
    ];

    /// Runtime check for x86_64 AVX2 + FMA instruction support.
    #[inline]
    pub fn is_avx2_available() -> bool {
        simd::is_avx2_fma_available()
    }

    pub fn display_name(self) -> &'static str {
        match self {
            CpuBackendKind::ScalarSingleThread => "CPU Scalar 1T",
            CpuBackendKind::RayonMultiThread => "CPU Rayon",
            CpuBackendKind::SimdAvx2Rayon => "CPU AVX2+FMA",
        }
    }
}

impl fmt::Display for CpuBackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.display_name())
    }
}

impl FromStr for CpuBackendKind {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "scalar" | "cpu-scalar" | "1t" => Ok(CpuBackendKind::ScalarSingleThread),
            "rayon" | "cpu-rayon" | "mt" => Ok(CpuBackendKind::RayonMultiThread),
            "avx2" | "cpu-avx2" | "simd" => Ok(CpuBackendKind::SimdAvx2Rayon),
            other => Err(format!(
                "unknown CPU backend '{other}' (expected: cpu-scalar, cpu-rayon, cpu-avx2)"
            )),
        }
    }
}

/// Pure-Rust CPU fractal engine supporting scalar, Rayon, and AVX2+FMA backends.
#[derive(Debug, Clone, Copy)]
pub struct CpuEngine {
    kind: CpuBackendKind,
}

impl CpuEngine {
    pub fn new(kind: CpuBackendKind) -> Self {
        Self { kind }
    }

    pub fn kind(&self) -> CpuBackendKind {
        self.kind
    }
}

impl FractalEngine for CpuEngine {
    fn name(&self) -> &str {
        self.kind.display_name()
    }

    fn precision_label(&self, _req: &RenderRequest) -> String {
        match self.kind {
            CpuBackendKind::ScalarSingleThread | CpuBackendKind::RayonMultiThread => {
                "f64".to_string()
            }
            CpuBackendKind::SimdAvx2Rayon => {
                if simd::is_avx2_fma_available() {
                    "f64 x4 AVX2".to_string()
                } else {
                    "f64 (fallback)".to_string()
                }
            }
        }
    }

    fn render(&self, req: &RenderRequest) -> RenderOutput {
        match self.kind {
            CpuBackendKind::ScalarSingleThread => scalar::render_scalar(req, false),
            CpuBackendKind::RayonMultiThread => scalar::render_scalar(req, true),
            CpuBackendKind::SimdAvx2Rayon => simd::render_simd(req),
        }
    }
}
