use serde::{Deserialize, Serialize};

use crate::deep::{
    f64_to_fbig, required_precision_bits, DeepCenter, DEEP_PRECISION_THRESHOLD, MIN_DEEP_SCALE,
};
use crate::fractal::{Complex64, FractalKind};

/// Scale below which `Viewport` automatically maintains an arbitrary-precision `DeepCenter`.
const DEEP_CENTER_ACTIVATE_SCALE: f64 = 1e-11;
/// Scale above which `deep_center` is dropped to keep shallow navigation lightweight.
const DEEP_CENTER_RELEASE_SCALE: f64 = 1e-9;

/// Describes the visible region of the complex plane and output raster dimensions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Viewport {
    /// Real coordinate at the center of the image (approximate when `scale < 1e-14`).
    pub center_x: f64,
    /// Imaginary coordinate at the center of the image (approximate when `scale < 1e-14`).
    pub center_y: f64,
    /// Arbitrary-precision center used automatically during deep zooms.
    #[serde(default)]
    pub deep_center: Option<DeepCenter>,
    /// Complex-plane units per pixel (isotropic in X and Y).
    pub scale: f64,
    /// Output width in pixels.
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
}

impl Viewport {
    pub fn new(center_x: f64, center_y: f64, scale: f64, width: u32, height: u32) -> Self {
        let s = scale.clamp(MIN_DEEP_SCALE, 1.0);
        let deep_center = if s < DEEP_CENTER_ACTIVATE_SCALE {
            Some(DeepCenter::from_f64(
                center_x,
                center_y,
                required_precision_bits(s),
            ))
        } else {
            None
        };
        Self {
            center_x,
            center_y,
            deep_center,
            scale: s,
            width: width.max(1),
            height: height.max(1),
        }
    }

    /// Constructs a deep-zoom `Viewport` directly from exact decimal coordinate strings.
    pub fn new_deep(
        re_str: &str,
        im_str: &str,
        scale: f64,
        width: u32,
        height: u32,
    ) -> Result<Self, String> {
        let s = scale.clamp(MIN_DEEP_SCALE, 1.0);
        let bits = required_precision_bits(s);
        let dc = DeepCenter::from_decimal_str(re_str, im_str, bits)?;
        let (cx, cy) = dc.to_f64();
        Ok(Self {
            center_x: cx,
            center_y: cy,
            deep_center: Some(dc),
            scale: s,
            width: width.max(1),
            height: height.max(1),
        })
    }

    /// Returns `true` when pixel spacing is finer than standard `f64` resolution.
    #[inline]
    pub fn needs_deep_precision(&self) -> bool {
        self.scale < DEEP_PRECISION_THRESHOLD
    }

    /// Returns a well-framed default viewport for the requested fractal family.
    pub fn default_for(kind: FractalKind, width: u32, height: u32) -> Self {
        let w = width.max(1) as f64;
        let h = height.max(1) as f64;
        match kind {
            FractalKind::Mandelbrot => {
                let scale = (3.5 / w).max(2.6 / h);
                Self::new(-0.55, 0.0, scale, width, height)
            }
            FractalKind::Julia => {
                let scale = (3.6 / w).max(2.8 / h);
                Self::new(0.0, 0.0, scale, width, height)
            }
            FractalKind::BurningShip => {
                let scale = (3.6 / w).max(2.6 / h);
                Self::new(-0.45, -0.5, scale, width, height)
            }
        }
    }

    /// Maps pixel coordinates `(px, py)` (where `(0, 0)` is top-left) to the complex plane (`f64`).
    #[inline]
    pub fn pixel_to_complex(&self, px: f64, py: f64) -> Complex64 {
        let half_w = self.width as f64 * 0.5;
        let half_h = self.height as f64 * 0.5;
        Complex64 {
            re: self.center_x + (px - half_w) * self.scale,
            im: self.center_y + (py - half_h) * self.scale,
        }
    }

    /// Maps a complex coordinate back to pixel space `(px, py)`.
    #[inline]
    pub fn complex_to_pixel(&self, c: Complex64) -> (f64, f64) {
        let half_w = self.width as f64 * 0.5;
        let half_h = self.height as f64 * 0.5;
        (
            half_w + (c.re - self.center_x) / self.scale,
            half_h + (c.im - self.center_y) / self.scale,
        )
    }

    /// Returns `(x_min, x_max, y_min, y_max)` in the complex plane.
    #[inline]
    pub fn bounds(&self) -> (f64, f64, f64, f64) {
        let half_re = self.width as f64 * 0.5 * self.scale;
        let half_im = self.height as f64 * 0.5 * self.scale;
        (
            self.center_x - half_re,
            self.center_x + half_re,
            self.center_y - half_im,
            self.center_y + half_im,
        )
    }

    /// Relative zoom factor compared to a standard width of `3.5` complex units.
    #[inline]
    pub fn zoom_factor(&self) -> f64 {
        let base_scale = 3.5 / self.width.max(1) as f64;
        (base_scale / self.scale.max(f64::MIN_POSITIVE)).max(1e-6)
    }

    /// Pans the viewport by a pixel delta `(dx, dy)` matching drag gestures
    /// (dragging right by `+dx` shifts the view left, decreasing `center_x`).
    pub fn pan_pixels(&mut self, dx: f64, dy: f64) {
        if self.deep_center.is_some() || self.scale < DEEP_CENTER_ACTIVATE_SCALE {
            let bits = required_precision_bits(self.scale);
            let dc = self
                .deep_center
                .get_or_insert_with(|| DeepCenter::from_f64(self.center_x, self.center_y, bits));
            dc.ensure_precision(bits);
            dc.re = (&dc.re - f64_to_fbig(dx * self.scale, bits))
                .with_precision(bits)
                .value();
            dc.im = (&dc.im - f64_to_fbig(dy * self.scale, bits))
                .with_precision(bits)
                .value();
            let (cx, cy) = dc.to_f64();
            self.center_x = cx;
            self.center_y = cy;
        } else {
            self.center_x -= dx * self.scale;
            self.center_y -= dy * self.scale;
        }
    }

    /// Zooms by `factor` (`> 1.0` zooms in, `< 1.0` zooms out) while keeping the
    /// complex point under `(px, py)` fixed—in full arbitrary precision at deep zooms.
    pub fn zoom_at_pixel(&mut self, factor: f64, px: f64, py: f64) {
        if factor <= 0.0 || !factor.is_finite() {
            return;
        }
        let old_scale = self.scale;
        let new_scale = (old_scale / factor).clamp(MIN_DEEP_SCALE, 1.0);
        let half_w = self.width as f64 * 0.5;
        let half_h = self.height as f64 * 0.5;

        if self.deep_center.is_some() || new_scale < DEEP_CENTER_ACTIVATE_SCALE {
            let bits = required_precision_bits(new_scale.min(old_scale));
            let dc = self
                .deep_center
                .get_or_insert_with(|| DeepCenter::from_f64(self.center_x, self.center_y, bits));
            dc.ensure_precision(bits);
            // Exact shift: anchor = center + (px - half_w) * old_scale
            //              new_center = anchor - (px - half_w) * new_scale
            //                         = center + (px - half_w) * (old_scale - new_scale)
            let delta_scale = old_scale - new_scale;
            dc.re = (&dc.re + f64_to_fbig((px - half_w) * delta_scale, bits))
                .with_precision(bits)
                .value();
            dc.im = (&dc.im + f64_to_fbig((py - half_h) * delta_scale, bits))
                .with_precision(bits)
                .value();
            let (cx, cy) = dc.to_f64();
            self.center_x = cx;
            self.center_y = cy;
            self.scale = new_scale;
            if new_scale > DEEP_CENTER_RELEASE_SCALE {
                self.deep_center = None;
            }
        } else {
            let anchor = self.pixel_to_complex(px, py);
            self.scale = new_scale;
            self.center_x = anchor.re - (px - half_w) * self.scale;
            self.center_y = anchor.im - (py - half_h) * self.scale;
        }
    }

    /// Updates raster dimensions while preserving the center and pixel scale.
    pub fn resize(&mut self, new_width: u32, new_height: u32) {
        self.width = new_width.max(1);
        self.height = new_height.max(1);
    }

    /// Returns a copy of this viewport fitted to a new export resolution while
    /// preserving the exact complex-plane region shown horizontally/vertically.
    pub fn scaled_to_resolution(&self, new_width: u32, new_height: u32) -> Self {
        let new_w = new_width.max(1);
        let new_h = new_height.max(1);
        let span_x = self.width as f64 * self.scale;
        let span_y = self.height as f64 * self.scale;
        let new_scale = (span_x / new_w as f64).max(span_y / new_h as f64);
        Self {
            center_x: self.center_x,
            center_y: self.center_y,
            deep_center: self.deep_center.clone(),
            scale: new_scale,
            width: new_w,
            height: new_h,
        }
    }
}
