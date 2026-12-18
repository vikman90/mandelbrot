# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Perturbation Theory + Zhuoran rebasing deep-zoom engine (`scale = 1e-140`, `~2.7 × 10¹³⁷×`)**:
  - Added pure-Rust `dashu-float` (`FBig<HalfEven>`) arbitrary-precision `DeepCenter` inside `Viewport` (activating below `1e-11`, releasing above `1e-9`) and `PerturbationEngine` with 5×5 coarse probe fallback, Zhuoran rebasing, cancellation-free Burning Ship `diff_abs`, and `f64` tail for Julia.
  - Added `--backend cpu-perturbation` and arbitrary-precision string coordinates (`--center-x` / `--center-y`) in `mandelbrot-cli`, plus inclusion in `benchmark` when viewing deep scales.
  - Added `ActiveBackend::CpuPerturbation` and automatic `SmartAuto` switching below `scale = 1e-13` in `mandelbrot-gui`, with a logarithmic `max_iterations` slider (`64..=32,768`; core clamp raised to `65,536`).
  - Added deep bookmarks `deep-seahorse-e25` (`1.0e-25`, `12,000` iter) and `deep-seahorse-e32` (`1.0e-32`, `42,000` iter), plus showcase render `docs/images/deep-zoom-perturbation.png`.
  - Added regression tests for `1e-40` deep anchor invariance, direct `FBig` equivalence at `1e-30` (0/384 mismatches), and zero false-positive periodicity skips at `deep-seahorse-e25`.

### Fixed
- Disabled fixed-`1e-13` Brent periodicity detection in `PerturbationEngine` when `scale < 1e-12`, fixing false-positive interior black regions during deep zooms.

### Removed
- Removed the 3 legacy 2014 palettes (`Classic Spectrum`, `Classic Copper`, `Classic Ocean`) and `rgb_from_wavelength`, keeping the 6 default palettes (`Ultra Fractal`, `Inferno`, `Viridis`, `Turbo`, `Electric`, `Monochrome`) on keys `1`–`6`.

### Changed
- **Instant zero-recompute palette coloring (CPU + GPU)**:
  - Exposed `mandelbrot_core::recolor_smooth_iters` and cached `smooth_iters` on CPU (main canvas and Julia inset preview).
  - Added two-pass WGSL pipeline (`fs_escape` packing IEEE-754 `f32` losslessly into `Rgba8Unorm`, `fs_color` re-shading via `textureLoad`).
  - Split `fractal_dirty` and `color_dirty` in `mandelbrot-gui` so palette changes, shift/density sliders, keys `1`–`9`, and palette cycling animation never recompute the fractal.
- **Interior periodicity early exits (Julia & Mandelbrot)**:
  - Added vectorized Brent's power-of-2 periodicity detection (`tol = 1e-13`) in AVX2+FMA SIMD and in GPU `f32` (`tol = 1e-6`, disabled for Burning Ship), avoiding full `max_iter` cost inside black Fatou basins and bulbs (100% early exit on zoomed `julia-rabbit` interior, ~44 avg iter/px vs 2134).
- **Ergonomic controls & speed modifiers**:
  - Unified `WASD` + Arrow keys for panning (removing the `A` zoom conflict) and assigned `E`/`Q` (alongside `+`/`-` and `PageUp`/`PageDown`) to zoom in/out.
  - Added `Shift` (3× turbo) and `Ctrl` (0.25× precision) modifiers for both keyboard pan/zoom and mouse-wheel zoom.
  - Added localized `F1` / `?` controls & shortcuts help dialog (EN/ES/IT).
- **Deep-zoom & GPU latency optimizations**:
  - Optimized `df64` WGSL shader with presplit multiply/square helpers (6 → 2 `df_split` calls/iter), `df_add_fast`/`df_sub_fast`, and Brent periodicity detection (~26–28% faster on Intel UHD 750 with identical `0.16` mean RGB diff vs CPU `f64`).
  - Tightened `GpuPrecisionMode::Auto` switch threshold from `2e-6` to `4e-7`.
  - Fixed GUI GPU timing to report real asynchronous completion via `wgpu::Queue::on_submitted_work_done` and added an in-flight guard to prevent queue backlog while scrolling.
  - Added **Smart Auto** default hybrid backend (`GPU f32` for normal zoom, `GPU df64` on discrete GPUs / `CPU AVX2+FMA f64` on integrated GPUs for deep zoom).
  - Added progressive interactive preview (`0.5×` / `0.35×` while dragging or zooming heavy frames, refining to `1.0×` after 120 ms idle) and throttled Julia cursor preview updates.

## [2.0.0] - 2026-12-18

### Added
- Complete modular Rust workspace replacing the 2014 Qt/C++ monolith:
  - `mandelbrot-core`: backend-agnostic math engine with `FractalEngine` trait (ready for future Perturbation Theory deep zoom), `CpuScalar 1T`, `CpuRayon`, and runtime-dispatched `CPU AVX2+FMA` SIMD backends.
  - `mandelbrot-gpu`: portable `wgpu` WGSL fragment-shader backend supporting **DirectX 12**, **Vulkan**, **Metal**, and **OpenGL**, with automatic switching between fast `f32` and emulated double-float (`df64`, ~10⁻¹³).
  - `mandelbrot-cli`: headless high-resolution PNG/JPEG renderer and multi-backend benchmark suite with Markdown, CSV, and JSON exports.
  - `mandelbrot-gui`: cross-platform native explorer built with `eframe`/`egui` + `wgpu` (zero Qt dependency, zero-copy GPU texture presentation).
- Interactive **Julia set** preview inset (tracks cursor on Mandelbrot, press `Space` to lock, one-click open full-screen) and **Burning Ship** fractal family.
- Algorithmic optimizations: row-major memory layout, cardioid & period-2 bulb skip, Brent's power-of-2 periodicity detection, smooth normalized coloring, and adaptive iteration scaling.
- 6 modern palettes (`Ultra Fractal`, `Inferno`, `Viridis`, `Turbo`, `Electric`, `Monochrome`) alongside the 3 faithful classic 2014 palettes (`Classic Spectrum`, `Classic Copper`, `Classic Ocean`).
- Built-in curated bookmarks across all three fractal families.
- Real-time **per-image Performance Analyzer**: stacked frame breakdown (`Compute`, `Palette`, `Transfer`, `Total`), MP/s, Giter/s, early-exit percentages, 120-frame latency chart with 60 FPS reference line (`min / avg / p95 / max`), and **Benchmark Current View** with CSV/JSON export.
- High-resolution export presets up to **4K UHD (3840×2160)**.
- Dual `MIT OR Apache-2.0` licensing, full CI/CD workflows, and Criterion microbenchmarks.

### Preserved
- Original 2014 Qt/C++ implementation remains preserved in full under git tag [`v1.0`](https://github.com/vikman90/mandelbrot/releases/tag/v1.0).
- English, Spanish, and Italian translations, keyboard zoom shortcuts (`A`/`Z`), and all 3 classic palettes.

## [1.0.0] - 2014-08-25

- Initial Qt/C++ Mandelbrot explorer with OpenMP parallelism, asynchronous worker thread, incremental panning, scaled zoom preview, 3 palettes, EN/ES/IT translations, and PNG/JPG export (preserved at git tag `v1.0`).
