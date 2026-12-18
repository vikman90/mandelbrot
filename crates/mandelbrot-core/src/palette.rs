use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

/// Number of entries in every precomputed RGBA palette lookup table.
pub const LUT_SIZE: usize = 1024;

/// Built-in color palettes, including the 3 classic 2014 presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum PaletteId {
    /// Original 2014 Palette 1: visible wavelength spectrum (380-780 nm).
    ClassicSpectrum,
    /// Original 2014 Palette 2: warm copper ramp.
    ClassicCopper,
    /// Original 2014 Palette 3: cool ocean blue ramp.
    ClassicOcean,
    /// High-contrast blue/gold/white gradient inspired by Ultra Fractal.
    #[default]
    UltraFractal,
    /// Perceptually uniform dark-purple -> orange -> yellow ramp.
    Inferno,
    /// Perceptually uniform purple -> teal -> green -> yellow ramp.
    Viridis,
    /// High-contrast rainbow palette.
    Turbo,
    /// Deep navy -> cyan -> white -> gold gradient.
    Electric,
    /// Clean grayscale luminance ramp.
    Monochrome,
}

impl PaletteId {
    pub const ALL: [PaletteId; 9] = [
        PaletteId::ClassicSpectrum,
        PaletteId::ClassicCopper,
        PaletteId::ClassicOcean,
        PaletteId::UltraFractal,
        PaletteId::Inferno,
        PaletteId::Viridis,
        PaletteId::Turbo,
        PaletteId::Electric,
        PaletteId::Monochrome,
    ];

    pub fn slug(self) -> &'static str {
        match self {
            PaletteId::ClassicSpectrum => "classic-spectrum",
            PaletteId::ClassicCopper => "classic-copper",
            PaletteId::ClassicOcean => "classic-ocean",
            PaletteId::UltraFractal => "ultra-fractal",
            PaletteId::Inferno => "inferno",
            PaletteId::Viridis => "viridis",
            PaletteId::Turbo => "turbo",
            PaletteId::Electric => "electric",
            PaletteId::Monochrome => "monochrome",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            PaletteId::ClassicSpectrum => "Classic Spectrum (2014)",
            PaletteId::ClassicCopper => "Classic Copper (2014)",
            PaletteId::ClassicOcean => "Classic Ocean (2014)",
            PaletteId::UltraFractal => "Ultra Fractal",
            PaletteId::Inferno => "Inferno",
            PaletteId::Viridis => "Viridis",
            PaletteId::Turbo => "Turbo",
            PaletteId::Electric => "Electric",
            PaletteId::Monochrome => "Monochrome",
        }
    }

    /// Builds the precomputed 1024-entry RGBA lookup table for this palette.
    pub fn build_lut(self) -> PaletteLut {
        let mut entries = [[0u8; 4]; LUT_SIZE];
        let interior_color = match self {
            PaletteId::ClassicSpectrum => [48, 0, 0, 255],
            PaletteId::ClassicCopper => [30, 8, 0, 255],
            PaletteId::ClassicOcean => [0, 32, 0, 255],
            _ => [0, 0, 0, 255],
        };

        for (i, slot) in entries.iter_mut().enumerate() {
            let t = i as f64 / (LUT_SIZE - 1) as f64;
            *slot = match self {
                PaletteId::ClassicSpectrum => rgb_from_wavelength(380.0 + t * 400.0),
                PaletteId::ClassicCopper => {
                    let v = 1.0 - t;
                    [
                        ((v * 195.0) + 60.0).clamp(0.0, 255.0) as u8,
                        ((v * 195.0) + 17.0).clamp(0.0, 255.0) as u8,
                        (v * 195.0).clamp(0.0, 255.0) as u8,
                        255,
                    ]
                }
                PaletteId::ClassicOcean => [
                    (127.0 - t * 127.5).clamp(0.0, 255.0) as u8,
                    (127.0 - t * 63.75).clamp(0.0, 255.0) as u8,
                    (255.0 - t * 255.0).clamp(0.0, 255.0) as u8,
                    255,
                ],
                PaletteId::UltraFractal => sample_stops(
                    t,
                    &[
                        (0.00, [0, 7, 100]),
                        (0.16, [32, 107, 203]),
                        (0.42, [237, 255, 255]),
                        (0.6425, [255, 170, 0]),
                        (0.8575, [0, 2, 0]),
                        (1.00, [0, 7, 100]),
                    ],
                ),
                PaletteId::Inferno => sample_stops(
                    t,
                    &[
                        (0.00, [0, 0, 4]),
                        (0.20, [59, 15, 112]),
                        (0.42, [140, 41, 129]),
                        (0.62, [221, 81, 58]),
                        (0.82, [254, 159, 109]),
                        (0.95, [252, 253, 191]),
                        (1.00, [0, 0, 4]),
                    ],
                ),
                PaletteId::Viridis => sample_stops(
                    t,
                    &[
                        (0.00, [68, 1, 84]),
                        (0.22, [59, 82, 139]),
                        (0.45, [33, 145, 140]),
                        (0.68, [94, 201, 98]),
                        (0.88, [253, 231, 37]),
                        (1.00, [68, 1, 84]),
                    ],
                ),
                PaletteId::Turbo => sample_stops(
                    t,
                    &[
                        (0.00, [48, 18, 59]),
                        (0.16, [65, 69, 171]),
                        (0.32, [46, 180, 242]),
                        (0.48, [44, 231, 143]),
                        (0.64, [199, 239, 52]),
                        (0.80, [246, 130, 34]),
                        (0.92, [186, 31, 19]),
                        (1.00, [48, 18, 59]),
                    ],
                ),
                PaletteId::Electric => sample_stops(
                    t,
                    &[
                        (0.00, [4, 8, 28]),
                        (0.25, [10, 88, 184]),
                        (0.50, [0, 224, 255]),
                        (0.72, [245, 252, 255]),
                        (0.86, [255, 196, 56]),
                        (1.00, [4, 8, 28]),
                    ],
                ),
                PaletteId::Monochrome => {
                    let wave = (0.5 - 0.5 * (t * std::f64::consts::TAU).cos()).clamp(0.0, 1.0);
                    let v = (wave * 255.0) as u8;
                    [v, v, v, 255]
                }
            };
        }

        PaletteLut {
            id: self,
            entries,
            interior_color,
        }
    }
}

impl fmt::Display for PaletteId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.display_name())
    }
}

impl FromStr for PaletteId {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "classic-spectrum" | "classic1" | "spectrum" | "1" => Ok(PaletteId::ClassicSpectrum),
            "classic-copper" | "classic2" | "copper" | "2" => Ok(PaletteId::ClassicCopper),
            "classic-ocean" | "classic3" | "ocean" | "3" => Ok(PaletteId::ClassicOcean),
            "ultra-fractal" | "ultra" | "4" => Ok(PaletteId::UltraFractal),
            "inferno" | "5" => Ok(PaletteId::Inferno),
            "viridis" | "6" => Ok(PaletteId::Viridis),
            "turbo" | "7" => Ok(PaletteId::Turbo),
            "electric" | "8" => Ok(PaletteId::Electric),
            "monochrome" | "mono" | "gray" | "grey" | "9" => Ok(PaletteId::Monochrome),
            other => Err(format!("unknown palette '{other}'")),
        }
    }
}

/// Precomputed 1024-entry RGBA lookup table shared between CPU and GPU backends.
#[derive(Debug, Clone)]
pub struct PaletteLut {
    pub id: PaletteId,
    pub entries: [[u8; 4]; LUT_SIZE],
    pub interior_color: [u8; 4],
}

impl PaletteLut {
    /// Samples the palette for a smooth iteration count (`< 0.0` denotes interior).
    #[inline(always)]
    pub fn sample(&self, smooth_iter: f32, _max_iter: u32, offset: f32, density: f32) -> [u8; 4] {
        if smooth_iter < 0.0 {
            return self.interior_color;
        }
        let u = (smooth_iter * density * 0.015625 + offset).rem_euclid(1.0);
        let pos = u * (LUT_SIZE - 1) as f32;
        let idx0 = pos as usize;
        let idx1 = (idx0 + 1).min(LUT_SIZE - 1);
        let frac = pos - idx0 as f32;
        let c0 = self.entries[idx0];
        let c1 = self.entries[idx1];
        [
            lerp_u8(c0[0], c1[0], frac),
            lerp_u8(c0[1], c1[1], frac),
            lerp_u8(c0[2], c1[2], frac),
            255,
        ]
    }

    /// Returns the raw 1024x1 RGBA8 bytes for uploading directly to a GPU texture.
    pub fn as_rgba_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(LUT_SIZE * 4);
        for c in &self.entries {
            bytes.extend_from_slice(c);
        }
        bytes
    }

    /// Returns the interior color normalized to `[0.0, 1.0]` floats.
    pub fn interior_color_f32(&self) -> [f32; 4] {
        [
            self.interior_color[0] as f32 / 255.0,
            self.interior_color[1] as f32 / 255.0,
            self.interior_color[2] as f32 / 255.0,
            1.0,
        ]
    }
}

#[inline(always)]
fn lerp_u8(a: u8, b: u8, t: f32) -> u8 {
    (a as f32 + (b as f32 - a as f32) * t).clamp(0.0, 255.0) as u8
}

/// Faithful port of the original 2014 `rgbFromWaveLength()` in `thread.cpp`.
pub fn rgb_from_wavelength(wave: f64) -> [u8; 4] {
    let mut r = 0.0;
    let mut g = 0.0;
    let mut b = 0.0;

    if (380.0..=440.0).contains(&wave) {
        r = -(wave - 440.0) / (440.0 - 380.0);
        b = 1.0;
    } else if (440.0..=490.0).contains(&wave) {
        g = (wave - 440.0) / (490.0 - 440.0);
        b = 1.0;
    } else if (490.0..=510.0).contains(&wave) {
        g = 1.0;
        b = -(wave - 510.0) / (510.0 - 490.0);
    } else if (510.0..=580.0).contains(&wave) {
        r = (wave - 510.0) / (580.0 - 510.0);
        g = 1.0;
    } else if (580.0..=645.0).contains(&wave) {
        r = 1.0;
        g = -(wave - 645.0) / (645.0 - 580.0);
    } else if (645.0..=780.0).contains(&wave) {
        r = 1.0;
    }

    let s = if wave > 700.0 {
        0.3 + 0.7 * (780.0 - wave) / (780.0 - 700.0)
    } else if wave < 420.0 {
        0.3 + 0.7 * (wave - 380.0) / (420.0 - 380.0)
    } else {
        1.0
    };

    r = (r * s).powf(0.8);
    g = (g * s).powf(0.8);
    b = (b * s).powf(0.8);

    [
        (r * 255.0).clamp(0.0, 255.0) as u8,
        (g * 255.0).clamp(0.0, 255.0) as u8,
        (b * 255.0).clamp(0.0, 255.0) as u8,
        255,
    ]
}

fn sample_stops(t: f64, stops: &[(f64, [u8; 3])]) -> [u8; 4] {
    let t = t.clamp(0.0, 1.0);
    for pair in stops.windows(2) {
        let (t0, c0) = pair[0];
        let (t1, c1) = pair[1];
        if t >= t0 && t <= t1 {
            let local = if (t1 - t0).abs() < 1e-12 {
                0.0
            } else {
                (t - t0) / (t1 - t0)
            };
            // Smoothstep interpolation avoids harsh slope changes at control points.
            let s = local * local * (3.0 - 2.0 * local);
            return [
                (c0[0] as f64 + (c1[0] as f64 - c0[0] as f64) * s)
                    .round()
                    .clamp(0.0, 255.0) as u8,
                (c0[1] as f64 + (c1[1] as f64 - c0[1] as f64) * s)
                    .round()
                    .clamp(0.0, 255.0) as u8,
                (c0[2] as f64 + (c1[2] as f64 - c0[2] as f64) * s)
                    .round()
                    .clamp(0.0, 255.0) as u8,
                255,
            ];
        }
    }
    let last = stops.last().map(|s| s.1).unwrap_or([0, 0, 0]);
    [last[0], last[1], last[2], 255]
}
