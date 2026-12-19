# Mandelbrot Explorer

[![CI](https://github.com/vikman90/mandelbrot/actions/workflows/ci.yml/badge.svg)](https://github.com/vikman90/mandelbrot/actions/workflows/ci.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![Rust](https://img.shields.io/badge/rust-1.82%2B-orange.svg)](https://www.rust-lang.org/)

A fast, cross-platform fractal explorer and multi-backend compute benchmark written in pure Rust. Originally started in **2014** as a C++/Qt/OpenMP Mandelbrot viewer (preserved in full under git tag [`v1.0`](https://github.com/vikman90/mandelbrot/releases/tag/v1.0)), **v2.0** re-imagines the project as a decoupled workspace comparing **CPU Scalar**, **Rayon multithreading**, **AVX2+FMA SIMD**, and portable **GPU `wgpu` shaders** (DirectX 12, Vulkan, Metal, and OpenGL) with real-time per-frame profiling.

## Showcase

| Mandelbrot Overview (`ultra-fractal`) | Seahorse Valley (`inferno`) |
| :---: | :---: |
| ![Mandelbrot Overview](docs/images/mandelbrot-overview.png) | ![Seahorse Valley](docs/images/seahorse-valley.png) |
| **Julia: Spiral Island (`electric`)** | **Burning Ship (`inferno`)** |
| ![Julia Spiral Island](docs/images/julia-dendrite.png) | ![Burning Ship](docs/images/burning-ship.png) |

*All four images above were rendered directly by `mandelbrot-cli` in 5–21 ms each at 1280×720 on CPU AVX2+FMA.*

### Deep Zoom Showcase (`10⁻²⁵`, Perturbation Theory)

| Deep Seahorse Valley — `scale = 1.0e-25` (`~2.7 × 10²²×`, `inferno`) |
| :---: |
| ![Deep Seahorse Perturbation Zoom](docs/images/deep-zoom-perturbation.png) |

*Rendered at 1280×720 with `--bookmark deep-seahorse-e25 --backend cpu-perturbation` (`FBig 192b + f64 δ`, `15,141` max iter, avg `10,275.8` iter/px) in **4.28 s** (`2.21 Giter/s`).*

---

## Features

- **Multiple Fractal Families**: **Mandelbrot**, interactive **Julia** (live cursor preview inset + one-click full-screen jump), and **Burning Ship**.
- **6 Interchangeable Compute Backends** (behind the `FractalEngine` trait):
  - **CPU Scalar 1T (`f64`)** — clean single-thread reference baseline.
  - **CPU Rayon (`f64`)** — row-major contiguous buffers parallelized across all CPU cores with zero false sharing.
  - **CPU AVX2+FMA + Rayon (`f64 × 4`)** — explicit SIMD kernel with runtime CPU detection and automatic fallback.
  - **CPU Perturbation + Rayon (`FBig + f64 δ`)** — pure-Rust arbitrary-precision reference orbit (`dashu-float`) with **Zhuoran rebasing** (glitch-free), unlocking deep zooms down to **`scale = 1e-140`** (`~2.7 × 10¹³⁷×`).
  - **GPU `wgpu` Fast (`f32`)** — fullscreen WGSL fragment shader running on **DirectX 12**, **Vulkan**, **Metal**, and **OpenGL**.
  - **GPU `wgpu` Deep (`df64`)** — emulated double-float arithmetic (~48-bit mantissa via Dekker/Knuth `two_sum` and Veltkamp `4097.0` exact `f32` splitting) reaching `scale ≈ 10⁻¹³` even on integrated GPUs with zero native `f64` support.
- **Built-in Per-Image Performance Analyzer**:
  - Stacked frame breakdown (`Compute`, `Palette`, `Transfer`, `Total` in ms).
  - Live throughput metrics (`MP/s`, `Giter/s`, effective max iterations, cardioid & periodicity early-exit rates).
  - 120-frame latency chart with `min / avg / p95 / max` readouts and a 60 FPS (16.7 ms) reference line.
  - **"Benchmark Current View"** button comparing all available CPU/GPU backends on the exact viewport you are exploring, with CSV and JSON export.
- **Visual Quality & UX**:
  - Smooth normalized coloring, adaptive iteration scaling, analytical cardioid/period-2 bulb skip, Brent's power-of-2 periodicity detection, and **Mariani-Silver** recursive boundary tracing (CPU backends, including `PerturbationEngine`).
  - Optional toggles in both the GUI Controls panel and CLI (`--cardioid-check`, `--periodicity-check`, `--mariani-silver`) to benchmark or inspect each interior optimization, plus live early-exit percentages (`cardioid`, `cycle`, `border`).
  - 6 built-in palettes (`Ultra Fractal`, `Inferno`, `Viridis`, `Turbo`, `Electric`, `Monochrome`) and live zero-recompute palette cycling.
  - Curated bookmarks across all 3 fractals, persistent preferences, high-resolution export presets up to **4K UHD (3840×2160)**, and **English / Español / Italiano** localization.
- **Zero Qt Dependency**: Native single-binary desktop GUI built with `egui`/`eframe` + zero-copy `wgpu` textures, plus a headless CLI renderer/benchmarker.

---

## Architecture

```mermaid
flowchart LR
    Core["mandelbrot-core<br/>(Math, Palettes, Bookmarks, Telemetry,<br/>Scalar / Rayon / AVX2+FMA / Perturbation)"]
    Gpu["mandelbrot-gpu<br/>(wgpu WGSL: DX12 / Vulkan / Metal / OpenGL,<br/>f32 & df64)"]
    Cli["mandelbrot-cli<br/>(Headless 4K Render & Benchmarks)"]
    Gui["mandelbrot-gui<br/>(eframe/egui + Zero-Copy wgpu)"]

    Gpu --> Core
    Cli --> Core
    Cli --> Gpu
    Gui --> Core
    Gui --> Gpu
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for details on the `FractalEngine` trait, SIMD lane masking, Veltkamp `df64` precision guards, and zero-copy GPU texture presentation.

---

## Benchmarks

Measured with `mandelbrot-cli benchmark --width 1920 --height 1080 --max-iter 512 --warmup 1 --runs 5` (median of 5 runs):

- **CPU**: 11th Gen Intel(R) Core(TM) i7-11700 @ 2.50 GHz (AVX2 + FMA)
- **GPU**: Intel(R) UHD Graphics 750 (`Vulkan`, Integrated GPU)

### Mandelbrot Overview (1920×1080, `max_iter = 512`)

| Backend | Precision | Total (ms) | Compute (ms) | Color (ms) | MP/s | Giter/s | Speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU Scalar 1T (f64) | f64 | 152.37 | 126.88 | 25.49 | 13.6 | 0.24 | 1.0x |
| CPU Rayon (f64) | f64 | 13.72 | 10.61 | 3.11 | 151.2 | 2.93 | 11.1x |
| CPU AVX2+FMA + Rayon (f64) | f64 x4 AVX2 | 9.57 | 6.58 | 2.98 | 216.7 | 5.40 | 15.9x |
| GPU wgpu f32 (Vulkan) | f32 | 6.36 | 3.74 | 0.00 | 326.1 | — | 24.0x |
| GPU wgpu df64 (Vulkan) | df64 (emulated) | 27.18 | 24.65 | 0.00 | 76.3 | — | 5.6x |

### Seahorse Valley (1920×1080, `max_iter = 512`)

| Backend | Precision | Total (ms) | Compute (ms) | Color (ms) | MP/s | Giter/s | Speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU Scalar 1T (f64) | f64 | 739.64 | 714.49 | 25.20 | 2.8 | 0.29 | 1.0x |
| CPU Rayon (f64) | f64 | 54.01 | 51.20 | 2.86 | 38.4 | 4.09 | 13.7x |
| CPU AVX2+FMA + Rayon (f64) | f64 x4 AVX2 | 26.37 | 23.43 | 2.87 | 78.6 | 8.96 | 28.1x |
| GPU wgpu f32 (Vulkan) | f32 | 17.35 | 14.88 | 0.00 | 119.5 | — | 42.6x |
| GPU wgpu df64 (Vulkan) | df64 (emulated) | 133.08 | 130.10 | 0.00 | 15.6 | — | 5.6x |

> **Note**: Headless CLI timings for GPU include full 1080p staging-buffer readback to CPU RAM (`Total`). Inside `mandelbrot-gui`, rendering is **zero-copy** into a registered GPU texture, GPU completion time is measured asynchronously via `on_submitted_work_done`, and the default **Smart Auto** backend prefers **`GPU wgpu df64 (Metal)`** on macOS across the entire non-deep range (`scale >= 1e-13`), uses `GPU wgpu f32` for normal zoom on other platforms (switching to `CPU AVX2+FMA (f64)` on integrated GPUs or `GPU wgpu df64` on discrete GPUs below `scale = 4e-7`), and seamlessly switches into `CPU Perturbation (FBig + f64 δ)` below `scale = 1e-13` all the way down to `1e-140`, paired with progressive interactive resolution and a logarithmic iteration slider (`64..=32,768`).

---

## Quick Start

### Prerequisites
- Rust **1.82+** (<https://rustup.rs>)
- On Linux, install windowing development libraries:
  ```bash
  sudo apt-get install libxkbcommon-dev libwayland-dev libgtk-3-dev libxcb-render0-dev libxcb-shape0-dev libxcb-xfixes0-dev
  ```

### Build & Run the Interactive GUI

```bash
cargo build --release --workspace
./target/release/mandelbrot-gui
```

Force a specific graphics API (useful for benchmarking or older GPUs like Intel HD 5000):

```bash
./target/release/mandelbrot-gui --gpu-backend auto    # default
./target/release/mandelbrot-gui --gpu-backend dx12    # DirectX 12 (Windows)
./target/release/mandelbrot-gui --gpu-backend vulkan  # Vulkan (Windows/Linux)
./target/release/mandelbrot-gui --gpu-backend metal   # Metal (macOS)
./target/release/mandelbrot-gui --gpu-backend gl      # OpenGL (legacy GPUs / VMs)
```

### Headless CLI Usage

```bash
# List curated bookmarks and palettes
./target/release/mandelbrot-cli list-bookmarks
./target/release/mandelbrot-cli list-palettes

# Render a 4K PNG on the GPU
./target/release/mandelbrot-cli render \
  --bookmark seahorse-valley \
  --width 3840 --height 2160 \
  --palette inferno \
  --backend gpu-auto \
  --output seahorse-4k.png

# Render a deep-zoom PNG at 10^-25 with Perturbation Theory
./target/release/mandelbrot-cli render \
  --bookmark deep-seahorse-e25 \
  --width 1280 --height 720 \
  --backend cpu-perturbation \
  --output deep-zoom-perturbation.png

# Render with interior optimizations toggled explicitly
./target/release/mandelbrot-cli render \
  --bookmark mandelbrot-overview \
  --cardioid-check true \
  --periodicity-check true \
  --mariani-silver true \
  --backend cpu-rayon \
  --output mandelbrot-opt.png

# Benchmark all CPU & GPU backends and export CSV/JSON
./target/release/mandelbrot-cli benchmark \
  --width 1920 --height 1080 \
  --bookmark seahorse-valley \
  --max-iter 512 --runs 5 \
  --csv benchmark.csv --json benchmark.json
```

---

## Controls & Shortcuts

| Input | Action |
| --- | --- |
| Left-drag | Pan viewport |
| Mouse wheel | Smooth zoom toward cursor |
| Double-click | Center & zoom in 2.5× |
| `WASD` / Arrow keys | Pan continuously |
| `E` / `+` / `=` / `PageUp` | Zoom in toward cursor (when hovering canvas) |
| `Q` / `-` / `PageDown` | Zoom out toward cursor (when hovering canvas) |
| `Shift` (hold) | **3× turbo speed** (pan, keyboard zoom & mouse wheel) |
| `Ctrl` (hold) | **0.25× precision** (pan, keyboard zoom & mouse wheel) |
| `Space` | Lock / unlock Julia preview parameter `c` |
| `1` – `6` | Switch palette |
| `R` | Reset view |
| `P` | Toggle Performance Analyzer panel |
| `H` | Toggle telemetry HUD |
| `F1` | Toggle controls & shortcuts help dialog |
| `F11` / `Esc` | Toggle / exit fullscreen |

---

## Testing & Benchmarks

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo bench -p mandelbrot-core
```

The test suite verifies:
- Analytical Mandelbrot/Julia points, cardioid & period-2 bulb bounds (including conservative deep-zoom margin checks), and zoom anchor invariance.
- Exact low-horizon (`max_iter = 40`) agreement between CPU Scalar and AVX2+FMA across all 3 fractals, plus bit-identical Rayon output.
- Deterministic **Mariani-Silver** boundary tracing equivalence across Scalar, Rayon, and `PerturbationEngine`, plus toggle tests for cardioid skipping and Brent cycle detection.
- `Smart Auto` backend routing tests verifying `GPU wgpu df64 (Metal)` preference on macOS prior to `CPU Perturbation` and tiered routing on non-Metal adapters.
- WGSL uniform struct alignment (`opt_flags` bitmask) and **real GPU equivalence** against CPU `f64`—including deep zoom (`scale = 7.5e-9`) where `df64` achieves **0.16 mean RGB diff (100.0% close pixels)** vs `f32` (**32.75 mean RGB diff, 12.9% close pixels**), and `df64` cardioid cusp boundary precision (**0.00 mean RGB diff** on Apple M3 Pro Metal).
- Arbitrary-precision `Viewport` zoom anchor invariance at `1e-40`, exact agreement of `PerturbationEngine` against direct `FBig` ground truth at `1e-30` (0/384 mismatches), and zero false-positive periodicity skips at `deep-seahorse-e25`.

---

## History

The original 2014 C++/Qt/OpenMP implementation (which featured async worker rendering, incremental panning, OpenMP dynamic scheduling, wavelength spectrum coloring, and EN/ES/IT translations) is preserved intact under git tag [`v1.0`](https://github.com/vikman90/mandelbrot/releases/tag/v1.0).

## License

Dual-licensed under either of:

- **MIT License** ([LICENSE-MIT](LICENSE-MIT))
- **Apache License, Version 2.0** ([LICENSE-APACHE](LICENSE-APACHE))

at your option.
