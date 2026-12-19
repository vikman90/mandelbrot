use bytemuck::{Pod, Zeroable};
use mandelbrot_core::{FractalKind, PaletteLut, RenderRequest};

/// Bitmask flag enabling analytical cardioid/period-2 bulb interior skipping.
pub const OPT_CARDIOID_CHECK: u32 = 1 << 0;
/// Bitmask flag enabling Brent's power-of-2 cycle detection for interior orbits.
pub const OPT_PERIODICITY_CHECK: u32 = 1 << 1;

/// Splits an `f64` value into a double-float pair `(hi, lo)` such that `hi + lo ≈ x`
/// with ~48 bits of mantissa precision.
#[inline]
pub fn split_f64_to_df64(x: f64) -> (f32, f32) {
    let hi = x as f32;
    let lo = (x - hi as f64) as f32;
    (hi, lo)
}

/// GPU uniform block matching `struct Uniforms` in `shaders/fractal.wgsl`.
///
/// Every field group is 16-byte aligned to satisfy WGSL uniform buffer layout
/// rules across DirectX 12, Vulkan, Metal, and OpenGL ES 3.0 / OpenGL.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct FractalUniforms {
    pub center_x_hi: f32,
    pub center_x_lo: f32,
    pub center_y_hi: f32,
    pub center_y_lo: f32,

    pub scale_hi: f32,
    pub scale_lo: f32,
    pub julia_re_hi: f32,
    pub julia_re_lo: f32,

    pub julia_im_hi: f32,
    pub julia_im_lo: f32,
    pub escape_sq: f32,
    pub palette_offset: f32,

    pub width: u32,
    pub height: u32,
    pub max_iter: u32,
    pub fractal_kind: u32,

    pub smooth_coloring: u32,
    pub use_df64: u32,
    /// Runtime `0u` bitmask XORed via `bitcast` in `df_barrier` to prevent fast-math folding.
    pub zero_bits: u32,
    /// Bitmask of optional optimizations (`OPT_CARDIOID_CHECK`, `OPT_PERIODICITY_CHECK`).
    pub opt_flags: u32,

    pub palette_density: f32,
    pub _pad_f0: f32,
    pub _pad2: f32,
    pub _pad3: f32,

    pub interior_color: [f32; 4],
}

impl FractalUniforms {
    pub fn from_request(req: &RenderRequest, lut: &PaletteLut, use_df64: bool) -> Self {
        let vp = &req.viewport;
        let (cx_hi, cx_lo) = split_f64_to_df64(vp.center_x);
        let (cy_hi, cy_lo) = split_f64_to_df64(vp.center_y);
        let (sc_hi, sc_lo) = split_f64_to_df64(vp.scale);
        let (jr_hi, jr_lo) = split_f64_to_df64(req.params.julia_c.re);
        let (ji_hi, ji_lo) = split_f64_to_df64(req.params.julia_c.im);

        let kind = match req.params.kind {
            FractalKind::Mandelbrot => 0u32,
            FractalKind::Julia => 1u32,
            FractalKind::BurningShip => 2u32,
        };

        let mut opt_flags = 0u32;
        if req.params.cardioid_check {
            opt_flags |= OPT_CARDIOID_CHECK;
        }
        if req.params.periodicity_check {
            opt_flags |= OPT_PERIODICITY_CHECK;
        }

        Self {
            center_x_hi: cx_hi,
            center_x_lo: cx_lo,
            center_y_hi: cy_hi,
            center_y_lo: cy_lo,
            scale_hi: sc_hi,
            scale_lo: sc_lo,
            julia_re_hi: jr_hi,
            julia_re_lo: jr_lo,
            julia_im_hi: ji_hi,
            julia_im_lo: ji_lo,
            escape_sq: req.params.escape_radius_sq() as f32,
            palette_offset: req.palette_offset,
            width: vp.width,
            height: vp.height,
            max_iter: req.params.effective_max_iter(vp.scale, vp.width),
            fractal_kind: kind,
            smooth_coloring: u32::from(req.params.smooth_coloring),
            use_df64: u32::from(use_df64),
            zero_bits: 0,
            opt_flags,
            palette_density: req.palette_density,
            _pad_f0: 0.0,
            _pad2: 0.0,
            _pad3: 0.0,
            interior_color: lut.interior_color_f32(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, size_of};

    #[test]
    fn uniform_layout_is_wgsl_aligned() {
        assert_eq!(size_of::<FractalUniforms>(), 112);
        assert_eq!(size_of::<FractalUniforms>() % 16, 0);
        assert!(align_of::<FractalUniforms>() <= 16);
    }

    #[test]
    fn df64_split_preserves_precision() {
        let val = -0.743_643_887_037_151_f64;
        let (hi, lo) = split_f64_to_df64(val);
        let reconstructed = hi as f64 + lo as f64;
        assert!((val - reconstructed).abs() < 1e-13);
    }

    #[test]
    fn opt_flags_encode_cardioid_and_periodicity() {
        let lut = mandelbrot_core::PaletteId::UltraFractal.build_lut();
        for cardioid in [false, true] {
            for periodicity in [false, true] {
                let mut req = RenderRequest::default();
                req.params.cardioid_check = cardioid;
                req.params.periodicity_check = periodicity;
                let u = FractalUniforms::from_request(&req, &lut, false);
                assert_eq!((u.opt_flags & OPT_CARDIOID_CHECK) != 0, cardioid);
                assert_eq!((u.opt_flags & OPT_PERIODICITY_CHECK) != 0, periodicity);
            }
        }
    }
}
