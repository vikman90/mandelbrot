use serde::{Deserialize, Serialize};

use crate::fractal::{Complex64, FractalKind, FractalParams};
use crate::palette::PaletteId;
use crate::viewport::Viewport;

/// Curated location in the complex plane.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Bookmark {
    pub id: &'static str,
    pub name_en: &'static str,
    pub name_es: &'static str,
    pub name_it: &'static str,
    pub kind: FractalKind,
    pub center_x: f64,
    pub center_y: f64,
    /// Optional high-precision decimal coordinate strings for deep-zoom bookmarks.
    pub center_x_str: Option<&'static str>,
    pub center_y_str: Option<&'static str>,
    /// Pixel scale normalized to a 1280-pixel-wide reference viewport.
    pub scale_at_1280: f64,
    pub julia_c: Complex64,
    pub max_iterations: u32,
    pub palette: PaletteId,
}

impl Bookmark {
    /// Converts this bookmark into a `Viewport` scaled for `(width, height)`.
    pub fn to_viewport(&self, width: u32, height: u32) -> Viewport {
        let w = width.max(1) as f64;
        let h = height.max(1) as f64;
        let scale_w = self.scale_at_1280 * (1280.0 / w);
        let scale_h = self.scale_at_1280 * (720.0 / h);
        let scale = scale_w.max(scale_h);
        if let (Some(rx), Some(ry)) = (self.center_x_str, self.center_y_str) {
            if let Ok(vp) = Viewport::new_deep(rx, ry, scale, width, height) {
                return vp;
            }
        }
        Viewport::new(self.center_x, self.center_y, scale, width, height)
    }

    pub fn to_params(&self) -> FractalParams {
        FractalParams {
            kind: self.kind,
            julia_c: self.julia_c,
            max_iterations: self.max_iterations,
            adaptive_iterations: true,
            smooth_coloring: true,
            cardioid_check: true,
            periodicity_check: true,
            mariani_silver: true,
            escape_radius: 16.0,
        }
    }

    pub fn name_for_lang(&self, lang_code: &str) -> &'static str {
        match lang_code {
            "es" => self.name_es,
            "it" => self.name_it,
            _ => self.name_en,
        }
    }
}

/// Curated gallery of iconic Mandelbrot, Julia, and Burning Ship locations.
pub const BOOKMARKS: &[Bookmark] = &[
    Bookmark {
        id: "mandelbrot-overview",
        name_en: "Mandelbrot Overview",
        name_es: "Vista general de Mandelbrot",
        name_it: "Panoramica di Mandelbrot",
        kind: FractalKind::Mandelbrot,
        center_x: -0.55,
        center_y: 0.0,
        center_x_str: None,
        center_y_str: None,
        scale_at_1280: 3.5 / 1280.0,
        julia_c: Complex64::new(0.0, 0.0),
        max_iterations: 512,
        palette: PaletteId::UltraFractal,
    },
    Bookmark {
        id: "seahorse-valley",
        name_en: "Seahorse Valley",
        name_es: "Valle del Caballito de Mar",
        name_it: "Valle dei Cavallucci Marini",
        kind: FractalKind::Mandelbrot,
        center_x: -0.743_643_887_037_151,
        center_y: 0.131_825_904_205_33,
        center_x_str: None,
        center_y_str: None,
        scale_at_1280: 2.2e-5,
        julia_c: Complex64::new(0.0, 0.0),
        max_iterations: 1024,
        palette: PaletteId::Inferno,
    },
    Bookmark {
        id: "elephant-valley",
        name_en: "Elephant Valley",
        name_es: "Valle de los Elefantes",
        name_it: "Valle degli Elefanti",
        kind: FractalKind::Mandelbrot,
        center_x: 0.281_717_921_930_775,
        center_y: 0.577_105_284_148_850_5,
        center_x_str: None,
        center_y_str: None,
        scale_at_1280: 1.8e-4,
        julia_c: Complex64::new(0.0, 0.0),
        max_iterations: 768,
        palette: PaletteId::Electric,
    },
    Bookmark {
        id: "triple-spiral",
        name_en: "Triple Spiral Valley",
        name_es: "Valle de la Triple Espiral",
        name_it: "Valle della Tripla Spirale",
        kind: FractalKind::Mandelbrot,
        center_x: -0.088,
        center_y: 0.654,
        center_x_str: None,
        center_y_str: None,
        scale_at_1280: 4.5e-5,
        julia_c: Complex64::new(0.0, 0.0),
        max_iterations: 768,
        palette: PaletteId::Turbo,
    },
    Bookmark {
        id: "mini-mandelbrot",
        name_en: "Mini-Mandelbrot (Deep)",
        name_es: "Mini-Mandelbrot (Profundo)",
        name_it: "Mini-Mandelbrot (Profondo)",
        kind: FractalKind::Mandelbrot,
        center_x: -1.749_759_145_130_366_5,
        center_y: 0.000_000_003_685_138,
        center_x_str: None,
        center_y_str: None,
        scale_at_1280: 1.5e-9,
        julia_c: Complex64::new(0.0, 0.0),
        max_iterations: 1024,
        palette: PaletteId::Turbo,
    },
    Bookmark {
        id: "scepter-valley",
        name_en: "Scepter Valley",
        name_es: "Valle del Cetro",
        name_it: "Valle dello Scettro",
        kind: FractalKind::Mandelbrot,
        center_x: -1.250_66,
        center_y: 0.020_12,
        center_x_str: None,
        center_y_str: None,
        scale_at_1280: 3.5e-6,
        julia_c: Complex64::new(0.0, 0.0),
        max_iterations: 1024,
        palette: PaletteId::Viridis,
    },
    Bookmark {
        id: "julia-dendrite",
        name_en: "Julia: Spiral Island",
        name_es: "Julia: Isla Espiral",
        name_it: "Julia: Isola a Spirale",
        kind: FractalKind::Julia,
        center_x: 0.0,
        center_y: 0.0,
        center_x_str: None,
        center_y_str: None,
        scale_at_1280: 3.2 / 1280.0,
        julia_c: Complex64::new(-0.8, 0.156),
        max_iterations: 512,
        palette: PaletteId::Electric,
    },
    Bookmark {
        id: "julia-rabbit",
        name_en: "Julia: Douady Rabbit",
        name_es: "Julia: Conejo de Douady",
        name_it: "Julia: Coniglio di Douady",
        kind: FractalKind::Julia,
        center_x: 0.0,
        center_y: 0.0,
        center_x_str: None,
        center_y_str: None,
        scale_at_1280: 3.1 / 1280.0,
        julia_c: Complex64::new(-0.123, 0.745),
        max_iterations: 512,
        palette: PaletteId::Inferno,
    },
    Bookmark {
        id: "julia-san-marco",
        name_en: "Julia: San Marco",
        name_es: "Julia: San Marcos",
        name_it: "Julia: San Marco",
        kind: FractalKind::Julia,
        center_x: 0.0,
        center_y: 0.0,
        center_x_str: None,
        center_y_str: None,
        scale_at_1280: 3.2 / 1280.0,
        julia_c: Complex64::new(-0.75, 0.0),
        max_iterations: 512,
        palette: PaletteId::Viridis,
    },
    Bookmark {
        id: "julia-seahorse",
        name_en: "Julia: Dendrite Filaments",
        name_es: "Julia: Filamentos Dendrita",
        name_it: "Julia: Filamenti Dendrite",
        kind: FractalKind::Julia,
        center_x: 0.0,
        center_y: 0.0,
        center_x_str: None,
        center_y_str: None,
        scale_at_1280: 3.0 / 1280.0,
        julia_c: Complex64::new(0.285, 0.01),
        max_iterations: 512,
        palette: PaletteId::UltraFractal,
    },
    Bookmark {
        id: "burning-ship-overview",
        name_en: "Burning Ship Overview",
        name_es: "Barco en Llamas (Vista general)",
        name_it: "Nave in Fiamme (Panoramica)",
        kind: FractalKind::BurningShip,
        center_x: -0.45,
        center_y: -0.5,
        center_x_str: None,
        center_y_str: None,
        scale_at_1280: 3.6 / 1280.0,
        julia_c: Complex64::new(0.0, 0.0),
        max_iterations: 512,
        palette: PaletteId::Inferno,
    },
    Bookmark {
        id: "burning-ship-armada",
        name_en: "Burning Ship Armada",
        name_es: "Armada del Barco en Llamas",
        name_it: "Armata della Nave in Fiamme",
        kind: FractalKind::BurningShip,
        center_x: -1.755,
        center_y: -0.028,
        center_x_str: None,
        center_y_str: None,
        scale_at_1280: 1.4e-4,
        julia_c: Complex64::new(0.0, 0.0),
        max_iterations: 512,
        palette: PaletteId::Inferno,
    },
    Bookmark {
        id: "deep-seahorse-e25",
        name_en: "Deep Seahorse (10^-25)",
        name_es: "Caballito profundo (10^-25)",
        name_it: "Cavalluccio profondo (10^-25)",
        kind: FractalKind::Mandelbrot,
        center_x: -0.743_643_887_037_158_7,
        center_y: 0.131_825_904_205_311_98,
        center_x_str: Some("-0.743643887037158704752191506114774"),
        center_y_str: Some("0.131825904205311970493132056385139"),
        scale_at_1280: 1.0e-25,
        julia_c: Complex64::new(0.0, 0.0),
        max_iterations: 12_000,
        palette: PaletteId::Inferno,
    },
    Bookmark {
        id: "deep-seahorse-e32",
        name_en: "Deep Seahorse (10^-32)",
        name_es: "Caballito profundo (10^-32)",
        name_it: "Cavalluccio profondo (10^-32)",
        kind: FractalKind::Mandelbrot,
        center_x: -0.743_643_887_037_158_7,
        center_y: 0.131_825_904_205_311_98,
        center_x_str: Some("-0.743643887037158704752191506114774"),
        center_y_str: Some("0.131825904205311970493132056385139"),
        scale_at_1280: 1.0e-32,
        julia_c: Complex64::new(0.0, 0.0),
        max_iterations: 42_000,
        palette: PaletteId::Electric,
    },
];

/// Looks up a bookmark by its slug identifier.
pub fn find_bookmark(id: &str) -> Option<&'static Bookmark> {
    let target = id.trim().to_ascii_lowercase();
    BOOKMARKS.iter().find(|b| b.id == target)
}
