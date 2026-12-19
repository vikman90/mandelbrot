use serde::{Deserialize, Serialize};

/// Supported UI languages (matching the original 2014 EN/ES/IT translations).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Language {
    #[default]
    En,
    Es,
    It,
}

impl Language {
    pub const ALL: [Language; 3] = [Language::En, Language::Es, Language::It];

    pub fn code(self) -> &'static str {
        match self {
            Language::En => "en",
            Language::Es => "es",
            Language::It => "it",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Language::En => "English",
            Language::Es => "Español",
            Language::It => "Italiano",
        }
    }

    /// Best-effort locale detection from standard environment variables.
    pub fn detect_system() -> Self {
        for var in ["LC_ALL", "LC_MESSAGES", "LANG"] {
            if let Ok(val) = std::env::var(var) {
                let lower = val.to_ascii_lowercase();
                if lower.starts_with("es") {
                    return Language::Es;
                }
                if lower.starts_with("it") {
                    return Language::It;
                }
            }
        }
        Language::En
    }

    pub fn strings(self) -> &'static Strings {
        match self {
            Language::En => &EN,
            Language::Es => &ES,
            Language::It => &IT,
        }
    }
}

/// Complete typed translation table for the GUI.
#[derive(Debug, Clone, Copy)]
pub struct Strings {
    pub app_title: &'static str,
    pub fractal: &'static str,
    pub backend: &'static str,
    pub palette: &'static str,
    pub bookmarks: &'static str,
    pub language: &'static str,
    pub max_iterations: &'static str,
    pub adaptive_iterations: &'static str,
    pub smooth_coloring: &'static str,
    pub cardioid_check: &'static str,
    pub cardioid_check_hint: &'static str,
    pub periodicity_check: &'static str,
    pub periodicity_check_hint: &'static str,
    pub mariani_silver: &'static str,
    pub mariani_silver_hint: &'static str,
    pub fast_preview: &'static str,
    pub palette_offset: &'static str,
    pub palette_density: &'static str,
    pub animate_palette: &'static str,
    pub julia_preview: &'static str,
    pub julia_lock: &'static str,
    pub open_this_julia: &'static str,
    pub back_to_mandelbrot: &'static str,
    pub reset_view: &'static str,
    pub export_image: &'static str,
    pub resolution: &'static str,
    pub current_window: &'static str,
    pub export_now: &'static str,
    pub controls: &'static str,
    pub perf_analyzer: &'static str,
    pub show_hud: &'static str,
    pub frame_breakdown: &'static str,
    pub compute: &'static str,
    pub color_map: &'static str,
    pub transfer: &'static str,
    pub total: &'static str,
    pub throughput: &'static str,
    pub early_exits: &'static str,
    pub latency_history: &'static str,
    pub benchmark_current_view: &'static str,
    pub benchmarking: &'static str,
    pub export_csv: &'static str,
    pub export_json: &'static str,
    pub col_backend: &'static str,
    pub col_precision: &'static str,
    pub col_total: &'static str,
    pub col_compute: &'static str,
    pub col_speedup: &'static str,
    pub shortcuts_hint: &'static str,
    pub gpu_adapter: &'static str,
    pub rendering_preview: &'static str,
    pub status_saved: &'static str,
    pub status_export_error: &'static str,
    pub help_title: &'static str,
    pub help_body: &'static str,
}

static EN: Strings = Strings {
    app_title: "Mandelbrot Explorer",
    fractal: "Fractal",
    backend: "Backend",
    palette: "Palette",
    bookmarks: "Bookmarks",
    language: "Language",
    max_iterations: "Max iterations",
    adaptive_iterations: "Adaptive iterations",
    smooth_coloring: "Smooth coloring",
    cardioid_check: "Cardioid / bulb skip",
    cardioid_check_hint: "Analytically skip Mandelbrot main cardioid and period-2 bulb interiors in O(1)",
    periodicity_check: "Cycle detection (Brent)",
    periodicity_check_hint: "Stop iterating interior orbits early once a repeating cycle is detected",
    mariani_silver: "Mariani-Silver (CPU)",
    mariani_silver_hint: "Subdivide & fill solid black interior regions by tracing rectangle borders (CPU backends)",
    fast_preview: "Interactive fast preview",
    palette_offset: "Palette shift",
    palette_density: "Color density",
    animate_palette: "Cycle palette",
    julia_preview: "Julia preview (cursor)",
    julia_lock: "Lock Julia c",
    open_this_julia: "Open this Julia",
    back_to_mandelbrot: "Back to Mandelbrot",
    reset_view: "Reset view (R)",
    export_image: "Export Image",
    resolution: "Resolution",
    current_window: "Current window",
    export_now: "Save PNG/JPEG...",
    controls: "Controls",
    perf_analyzer: "Performance",
    show_hud: "HUD (H)",
    frame_breakdown: "Last Frame Breakdown",
    compute: "Compute",
    color_map: "Palette",
    transfer: "Transfer",
    total: "Total",
    throughput: "Throughput",
    early_exits: "Early Exits",
    latency_history: "Latency History (last 120 frames)",
    benchmark_current_view: "Benchmark Current View",
    benchmarking: "Running benchmark...",
    export_csv: "Export CSV",
    export_json: "Export JSON",
    col_backend: "Backend",
    col_precision: "Precision",
    col_total: "Total",
    col_compute: "Compute",
    col_speedup: "Speedup",
    shortcuts_hint: "Drag: Pan · Wheel: Zoom · WASD/Arrows: Move · E/Q (±): Zoom · Shift: 3x · Ctrl: 0.25x · F1: Help",
    gpu_adapter: "GPU Adapter",
    rendering_preview: "Refining...",
    status_saved: "Saved",
    status_export_error: "Export failed",
    help_title: "Controls & Shortcuts",
    help_body: "Mouse:\n  Left drag — Pan\n  Wheel — Smooth zoom toward cursor\n  Double-click — Center & zoom in 2.5x\n\nKeyboard:\n  WASD / Arrow keys — Pan\n  E / + / = / PageUp — Zoom in toward cursor (canvas hover)\n  Q / - / PageDown — Zoom out toward cursor (canvas hover)\n  Shift (hold) — 3x turbo speed (pan & zoom)\n  Ctrl (hold) — 0.25x precision (pan & zoom)\n  Space — Lock / unlock Julia parameter c\n  1 - 6 — Switch palette\n  R — Reset view\n  P — Toggle Performance panel\n  H — Toggle HUD\n  F1 — Toggle this help dialog\n  F11 / Esc — Toggle / exit fullscreen",
};

static ES: Strings = Strings {
    app_title: "Explorador de Mandelbrot",
    fractal: "Fractal",
    backend: "Motor",
    palette: "Paleta",
    bookmarks: "Marcadores",
    language: "Idioma",
    max_iterations: "Iteraciones máx.",
    adaptive_iterations: "Iteraciones adaptativas",
    smooth_coloring: "Coloreado suave",
    cardioid_check: "Salto cardioide / bulbo",
    cardioid_check_hint: "Omite analíticamente el cardioide principal y el bulbo de periodo 2 en O(1)",
    periodicity_check: "Detección de ciclos (Brent)",
    periodicity_check_hint: "Detiene órbitas interiores al detectar un ciclo periódico antes de max_iter",
    mariani_silver: "Mariani-Silver (CPU)",
    mariani_silver_hint: "Subdivide y rellena zonas negras interiores trazando los bordes (motores CPU)",
    fast_preview: "Vista rápida interactiva",
    palette_offset: "Desplazamiento paleta",
    palette_density: "Densidad de color",
    animate_palette: "Animar paleta",
    julia_preview: "Vista previa Julia (cursor)",
    julia_lock: "Fijar c de Julia",
    open_this_julia: "Abrir este Julia",
    back_to_mandelbrot: "Volver a Mandelbrot",
    reset_view: "Restablecer vista (R)",
    export_image: "Exportar imagen",
    resolution: "Resolución",
    current_window: "Ventana actual",
    export_now: "Guardar PNG/JPEG...",
    controls: "Controles",
    perf_analyzer: "Rendimiento",
    show_hud: "HUD (H)",
    frame_breakdown: "Desglose del último frame",
    compute: "Cálculo",
    color_map: "Paleta",
    transfer: "Transferencia",
    total: "Total",
    throughput: "Rendimiento",
    early_exits: "Salidas tempranas",
    latency_history: "Histórico de latencia (últimos 120 frames)",
    benchmark_current_view: "Comparar motores aquí",
    benchmarking: "Ejecutando benchmark...",
    export_csv: "Exportar CSV",
    export_json: "Exportar JSON",
    col_backend: "Motor",
    col_precision: "Precisión",
    col_total: "Total",
    col_compute: "Cálculo",
    col_speedup: "Aceleración",
    shortcuts_hint: "Arrastrar: Mover · Rueda: Zoom · WASD/Flechas: Mover · E/Q (±): Zoom · Shift: 3x · Ctrl: 0.25x · F1: Ayuda",
    gpu_adapter: "Adaptador GPU",
    rendering_preview: "Refinando...",
    status_saved: "Guardado",
    status_export_error: "Error al exportar",
    help_title: "Controles y atajos",
    help_body: "Ratón:\n  Arrastrar (izq.) — Mover vista\n  Rueda — Zoom suave hacia el cursor\n  Doble clic — Centrar y acercar 2.5x\n\nTeclado:\n  WASD / Flechas — Mover vista\n  E / + / = / RePág — Acercar zoom al cursor (sobre el lienzo)\n  Q / - / AvPág — Alejar zoom al cursor (sobre el lienzo)\n  Shift (mantener) — Velocidad turbo 3x (mover y zoom)\n  Ctrl (mantener) — Precisión 0.25x (mover y zoom)\n  Espacio — Fijar / soltar c de Julia\n  1 - 6 — Cambiar paleta\n  R — Restablecer vista\n  P — Mostrar / ocultar panel de rendimiento\n  H — Mostrar / ocultar HUD\n  F1 — Mostrar / ocultar esta ayuda\n  F11 / Esc — Pantalla completa / salir",
};

static IT: Strings = Strings {
    app_title: "Esploratore di Mandelbrot",
    fractal: "Frattale",
    backend: "Motore",
    palette: "Tavolozza",
    bookmarks: "Segnalibri",
    language: "Lingua",
    max_iterations: "Iterazioni max",
    adaptive_iterations: "Iterazioni adattive",
    smooth_coloring: "Colorazione morbida",
    cardioid_check: "Salta cardioide / bulbo",
    cardioid_check_hint: "Salta analiticamente il cardioide principale e il bulbo di periodo 2 in O(1)",
    periodicity_check: "Rilevamento cicli (Brent)",
    periodicity_check_hint: "Interrompe le orbite interne al rilevare un ciclo periodico prima di max_iter",
    mariani_silver: "Mariani-Silver (CPU)",
    mariani_silver_hint: "Suddivide e riempie le regioni interne nere tracciando i bordi (motori CPU)",
    fast_preview: "Anteprima rapida interattiva",
    palette_offset: "Spostamento tavolozza",
    palette_density: "Densità colore",
    animate_palette: "Anima tavolozza",
    julia_preview: "Anteprima Julia (cursore)",
    julia_lock: "Blocca c di Julia",
    open_this_julia: "Apri questo Julia",
    back_to_mandelbrot: "Torna a Mandelbrot",
    reset_view: "Reimposta vista (R)",
    export_image: "Esporta immagine",
    resolution: "Risoluzione",
    current_window: "Finestra attuale",
    export_now: "Salva PNG/JPEG...",
    controls: "Controlli",
    perf_analyzer: "Prestazioni",
    show_hud: "HUD (H)",
    frame_breakdown: "Dettaglio ultimo frame",
    compute: "Calcolo",
    color_map: "Tavolozza",
    transfer: "Trasferimento",
    total: "Totale",
    throughput: "Throughput",
    early_exits: "Uscite anticipate",
    latency_history: "Storico latenza (ultimi 120 frame)",
    benchmark_current_view: "Confronta motori qui",
    benchmarking: "Benchmark in corso...",
    export_csv: "Esporta CSV",
    export_json: "Esporta JSON",
    col_backend: "Motore",
    col_precision: "Precisione",
    col_total: "Totale",
    col_compute: "Calcolo",
    col_speedup: "Speedup",
    shortcuts_hint: "Trascina: Sposta · Rotella: Zoom · WASD/Frecce: Muovi · E/Q (±): Zoom · Shift: 3x · Ctrl: 0.25x · F1: Aiuto",
    gpu_adapter: "Adattatore GPU",
    rendering_preview: "Rifinitura...",
    status_saved: "Salvato",
    status_export_error: "Errore di esportazione",
    help_title: "Controlli e scorciatoie",
    help_body: "Mouse:\n  Trascina (sx) — Sposta vista\n  Rotella — Zoom fluido verso il cursore\n  Doppio clic — Centra e ingrandisci 2.5x\n\nTastiera:\n  WASD / Frecce — Sposta vista\n  E / + / = / PagSu — Ingrandisci verso il cursore (sull'area)\n  Q / - / PagGiù — Riduci verso il cursore (sull'area)\n  Shift (tieni) — Velocità turbo 3x (sposta e zoom)\n  Ctrl (tieni) — Precisione 0.25x (sposta e zoom)\n  Spazio — Blocca / sblocca c di Julia\n  1 - 6 — Cambia tavolozza\n  R — Reimposta vista\n  P — Mostra / nascondi pannello prestazioni\n  H — Mostra / nascondi HUD\n  F1 — Mostra / nascondi questa guida\n  F11 / Esc — Schermo intero / esci",
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_languages_have_non_empty_strings() {
        for &lang in &Language::ALL {
            let s = lang.strings();
            assert!(!s.app_title.is_empty());
            assert!(!s.benchmark_current_view.is_empty());
            assert!(!s.shortcuts_hint.is_empty());
            assert!(!s.latency_history.is_empty());
        }
    }
}
