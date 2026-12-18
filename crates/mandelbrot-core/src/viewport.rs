use serde::{Deserialize, Serialize};

use crate::fractal::{Complex64, FractalKind};

/// Describes the visible region of the complex plane and output raster dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Viewport {
    /// Real coordinate at the center of the image.
    pub center_x: f64,
    /// Imaginary coordinate at the center of the image.
    pub center_y: f64,
    /// Complex-plane units per pixel (isotropic in X and Y).
    pub scale: f64,
    /// Output width in pixels.
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
}

impl Viewport {
    pub fn new(center_x: f64, center_y: f64, scale: f64, width: u32, height: u32) -> Self {
        Self {
            center_x,
            center_y,
            scale: scale.max(1e-15),
            width: width.max(1),
            height: height.max(1),
        }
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

    /// Maps pixel coordinates `(px, py)` (where `(0, 0)` is top-left) to the complex plane.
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
        self.center_x -= dx * self.scale;
        self.center_y -= dy * self.scale;
    }

    /// Zooms by `factor` (`> 1.0` zooms in, `< 1.0` zooms out) while keeping the
    /// complex point under `(px, py)` fixed.
    pub fn zoom_at_pixel(&mut self, factor: f64, px: f64, py: f64) {
        if factor <= 0.0 || !factor.is_finite() {
            return;
        }
        let anchor = self.pixel_to_complex(px, py);
        let new_scale = (self.scale / factor).clamp(1e-14, 1.0);
        self.scale = new_scale;
        let half_w = self.width as f64 * 0.5;
        let half_h = self.height as f64 * 0.5;
        self.center_x = anchor.re - (px - half_w) * self.scale;
        self.center_y = anchor.im - (py - half_h) * self.scale;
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
            scale: new_scale,
            width: new_w,
            height: new_h,
        }
    }
}
