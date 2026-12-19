# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Optional **Mariani-Silver** recursive boundary tracing (`cpu/mariani_silver.rs`) for all CPU engines (`Scalar`, `Rayon`, `AVX2+FMA` with vectorized horizontal spans, and `PerturbationEngine`), with `mariani_silver_skipped` telemetry (`border` percentage in Performance Analyzer and `mariani=` in CLI output).
- Toggleable controls (GUI checkboxes persisted in settings + EN/ES/IT translations, and CLI flags `--cardioid-check`, `--periodicity-check`, `--mariani-silver` on `render` and `benchmark`) backed by `FractalParams` and GPU `FractalUniforms::opt_flags`.
- Conservative `in_cardioid_or_period2_bulb_safe` check inside `PerturbationEngine` (with `1e-11` margin below `scale = 1e-12`).
- Unit and Metal GPU equivalence tests covering `Smart Auto` routing, Mariani-Silver across all fractals and `PerturbationEngine`, cardioid cusp precision in `df64`, and `opt_flags` toggles.

### Changed
- `Smart Auto` in `mandelbrot-gui` now prefers **`GPU wgpu df64 (Metal)`** on macOS across the full non-deep range (`scale >= 1e-13`) before falling back to `CPU Perturbation`, instead of switching to CPU fallback on Apple Silicon (`IntegratedGpu`).

### Fixed
- Upgraded the `df64` WGSL cardioid and period-2 bulb test from `f32` (`cr.x, ci.x`) to full `df64` arithmetic (`in_cardioid_or_bulb_df64` with fast bounding-box reject).
- Guarded Brent cycle detection in `eval_df64` WGSL to disable it for non-holomorphic `Burning Ship` and deep scales finer than `1e-11`.

## [2.0.0] - 2026-12-18

### Added
- Complete modular Rust workspace replacing the 2014 Qt/C++ monolith:
  - `mandelbrot-core`: backend-agnostic math engine with `FractalEngine` trait, `CpuScalar 1T`, `CpuRayon`, runtime-dispatched `CPU AVX2+FMA` SIMD, and `PerturbationEngine` deep-zoom backends.
  - `mandelbrot-gpu`: portable `wgpu` WGSL fragment-shader backend supporting **DirectX 12**, **Vulkan**, **Metal**, and **OpenGL**, with automatic switching between fast `f32` and emulated double-float (`df64`, ~10⁻¹³).
  - `mandelbrot-cli`: headless high-resolution PNG/JPEG renderer (including `--backend cpu-perturbation` and arbitrary-precision `--center-x`/`--center-y` strings) and multi-backend benchmark suite with Markdown, CSV, and JSON exports.
  - `mandelbrot-gui`: cross-platform native explorer built with `eframe`/`egui` + `wgpu` (zero Qt dependency, zero-copy GPU texture presentation).
- **Perturbation Theory + Zhuoran rebasing deep-zoom engine (`scale = 1e-140`, `~2.7 × 10¹³⁷×`)**:
  - Pure-Rust `dashu-float` (`FBig<HalfEven>`) arbitrary-precision `DeepCenter` inside `Viewport` (activating below `1e-11`, releasing above `1e-9`) and `PerturbationEngine` with 5×5 coarse probe fallback, Zhuoran rebasing, cancellation-free Burning Ship `diff_abs`, and `f64` tail for Julia.
  - `ActiveBackend::CpuPerturbation` and automatic **Smart Auto** switching below `scale = 1e-13` in `mandelbrot-gui`, paired with a logarithmic `max_iterations` slider (`64..=32,768`; core clamp `65,536`).
  - Curated deep bookmarks `deep-seahorse-e25` (`1.0e-25`, `12,000` iter) and `deep-seahorse-e32` (`1.0e-32`, `42,000` iter), plus showcase render `docs/images/deep-zoom-perturbation.png`.
  - Regression tests for `1e-40` deep anchor invariance, direct `FBig` equivalence at `1e-30` (0/384 mismatches), and zero false-positive periodicity skips at `deep-seahorse-e25`.
- Interactive **Julia set** preview inset (tracks cursor on Mandelbrot, press `Space` to lock, one-click open full-screen) and **Burning Ship** fractal family.
- **Instant zero-recompute palette coloring (CPU + GPU)**:
  - Exposed `mandelbrot_core::recolor_smooth_iters` and cached `smooth_iters` on CPU (main canvas and Julia inset preview).
  - Two-pass WGSL pipeline (`fs_escape` packing IEEE-754 `f32` losslessly into `Rgba8Unorm`, `fs_color` re-shading via `textureLoad`).
  - Split `fractal_dirty` and `color_dirty` in `mandelbrot-gui` so palette changes, shift/density sliders, keys `1`–`6`, and palette cycling animation never recompute the fractal.
- **Algorithmic & GPU optimizations**:
  - Row-major contiguous memory layout, analytical cardioid & period-2 bulb skipping, smooth normalized coloring, and adaptive iteration scaling.
  - Vectorized Brent's power-of-2 periodicity detection (`tol = 1e-13`) in AVX2+FMA SIMD and in GPU `f32` (`tol = 1e-6`, disabled for Burning Ship), delivering ~100% early exit on zoomed `julia-rabbit` interior (~44 avg iter/px vs 2134).
  - Optimized `df64` WGSL shader with presplit multiply/square helpers (6 → 2 `df_split` calls/iter), `df_add_fast`/`df_sub_fast`, and Brent periodicity detection (~26–28% faster on Intel UHD 750 with `0.16` mean RGB diff vs CPU `f64`), with `GpuPrecisionMode::Auto` threshold at `4e-7`.
  - **Smart Auto** default hybrid backend (`GPU f32` for normal zoom, `GPU df64` on discrete GPUs / `CPU AVX2+FMA f64` on integrated GPUs for medium deep zoom, `CPU Perturbation` below `1e-13`).
  - Real asynchronous GPU timing via `wgpu::Queue::on_submitted_work_done`, in-flight queue guard, progressive interactive preview (`0.5×` / `0.35×` while moving, refining after 120 ms idle), and throttled Julia cursor preview updates.
- **Ergonomic controls & speed modifiers**:
  - Unified `WASD` + Arrow keys for panning, `E`/`Q` (alongside `+`/`-` and `PageUp`/`PageDown`) for cursor-anchored zooming, `Shift` (3× turbo) and `Ctrl` (0.25× precision) modifiers, and localized `F1` / `?` help dialog (EN/ES/IT).
- 6 palettes (`Ultra Fractal`, `Inferno`, `Viridis`, `Turbo`, `Electric`, `Monochrome`) on keys `1`–`6`, replacing the 3 legacy 2014 palettes.
- Real-time **per-image Performance Analyzer**: stacked frame breakdown (`Compute`, `Palette`, `Transfer`, `Total`), MP/s, Giter/s, early-exit percentages, 120-frame latency chart with 60 FPS reference line (`min / avg / p95 / max`), and **Benchmark Current View** with CSV/JSON export.
- High-resolution export presets up to **4K UHD (3840×2160)**.
- Dual `MIT OR Apache-2.0` licensing, full CI/CD workflows, and Criterion microbenchmarks.

### Fixed
- Disabled fixed-`1e-13` Brent periodicity detection in `PerturbationEngine` when `scale < 1e-12`, preventing false-positive interior black regions during deep zooms.
- Gated `x86_64`-only imports in `crates/mandelbrot-core/src/cpu/simd.rs` for clean `aarch64` (`macos-latest`) builds.

### Preserved
- Original 2014 Qt/C++ implementation remains preserved in full under git tag [`v1.0`](https://github.com/vikman90/mandelbrot/releases/tag/v1.0).
- English, Spanish, and Italian translations.

## [1.0.0] - 2014-08-25

- Initial Qt/C++ Mandelbrot explorer with OpenMP parallelism, asynchronous worker thread, incremental panning, scaled zoom preview, 3 palettes, EN/ES/IT translations, and PNG/JPG export (preserved at git tag `v1.0`).
