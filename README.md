# Mandelbrot Explorer

[![CI](https://github.com/vikman90/mandelbrot/actions/workflows/ci.yml/badge.svg)](https://github.com/vikman90/mandelbrot/actions/workflows/ci.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![Rust](https://img.shields.io/badge/rust-1.82%2B-orange.svg)](https://www.rust-lang.org/)

A fast, cross-platform fractal explorer and multi-backend compute benchmark written in pure Rust. Originally started in **2014** as a C++/Qt/OpenMP Mandelbrot viewer (preserved in full under git tag [`v1.0`](https://github.com/vikman90/mandelbrot/releases/tag/v1.0)), **v2.0** re-imagines the project as a decoupled workspace comparing **CPU Scalar**, **Rayon multithreading**, **AVX2+FMA SIMD**, and portable **GPU `wgpu` shaders** (DirectX 12, Vulkan, Metal, and OpenGL) with real-time per-frame profiling.

## Showcase

| Mandelbrot Overview (`ultra-fractal`) | Seahorse Valley (`inferno`) |
| :---: | :---: |
| ![Mandelbrot Overview](docs/images/mandelbrot-overview.png) | ![Seahorse Valley](docs/images/seahorse-valley.png) |
| **Julia: Spiral Island (`electric`)** | **Burning Ship (`classic-copper`, 2014)** |
| ![Julia Spiral Island](docs/images/julia-dendrite.png) | ![Burning Ship](docs/images/burning-ship.png) |

*All four images above were rendered directly by `mandelbrot-cli` in 5–21 ms each at 1280×720 on CPU AVX2+FMA.*

---

## Features

- **Multiple Fractal Families**: **Mandelbrot**, interactive **Julia** (live cursor preview inset + one-click full-screen jump), and **Burning Ship**.
- **5 Interchangeable Compute Backends** (behind the `FractalEngine` trait, ready for future Perturbation Theory deep zoom):
  - **CPU Scalar 1T (`f64`)** — clean single-thread reference baseline.
  - **CPU Rayon (`f64`)** — row-major contiguous buffers parallelized across all CPU cores with zero false sharing.
  - **CPU AVX2+FMA + Rayon (`f64 × 4`)** — explicit SIMD kernel with runtime CPU detection and automatic fallback.
  - **GPU `wgpu` Fast (`f32`)** — fullscreen WGSL fragment shader running on **DirectX 12**, **Vulkan**, **Metal**, and **OpenGL**.
  - **GPU `wgpu` Deep (`df64`)** — emulated double-float arithmetic (~48-bit mantissa via Dekker/Knuth `two_sum` and Veltkamp `4097.0` exact `f32` splitting) reaching `scale ≈ 10⁻¹³` even on integrated GPUs with zero native `f64` support.
- **Built-in Per-Image Performance Analyzer**:
  - Stacked frame breakdown (`Compute`, `Palette`, `Transfer`, `Total` in ms).
  - Live throughput metrics (`MP/s`, `Giter/s`, effective max iterations, cardioid & periodicity early-exit rates).
  - 120-frame latency chart with `min / avg / p95 / max` readouts and a 60 FPS (16.7 ms) reference line.
  - **"Benchmark Current View"** button comparing all available CPU/GPU backends on the exact viewport you are exploring, with CSV and JSON export.
- **Visual Quality & UX**:
  - Smooth normalized coloring, adaptive iteration scaling, analytical cardioid/period-2 bulb skip, and Brent's power-of-2 periodicity detection.
  - All **3 classic 2014 palettes** (`Classic Spectrum`, `Classic Copper`, `Classic Ocean`) plus 6 modern palettes (`Ultra Fractal`, `Inferno`, `Viridis`, `Turbo`, `Electric`, `Monochrome`) and live palette cycling.
  - Curated bookmarks across all 3 fractals, persistent preferences, high-resolution export presets up to **4K UHD (3840×2160)**, and **English / Español / Italiano** localization.
- **Zero Qt Dependency**: Native single-binary desktop GUI built with `egui`/`eframe` + zero-copy `wgpu` textures, plus a headless CLI renderer/benchmarker.

---

## Architecture

```mermaid
flowchart LR
    Core["mandelbrot-core<br/>(Math, Palettes, Bookmarks, Telemetry,<br/>Scalar / Rayon / AVX2+FMA)"]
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
| CPU Scalar 1T (f64) | f64 | 167.60 | 138.98 | 28.16 | 12.4 | 0.22 | 1.0x |
| CPU Rayon (f64) | f64 | 14.69 | 11.39 | 3.30 | 141.1 | 2.73 | 11.4x |
| CPU AVX2+FMA + Rayon (f64) | f64 x4 AVX2 | 10.03 | 6.92 | 3.04 | 206.8 | 5.14 | 16.7x |
| GPU wgpu f32 (Vulkan) | f32 | 6.07 | 3.60 | 0.00 | 341.6 | — | 27.6x |
| GPU wgpu df64 (Vulkan) | df64 (emulated) | 36.90 | 34.34 | 0.00 | 56.2 | — | 4.5x |

### Seahorse Valley (1920×1080, `max_iter = 512`)

| Backend | Precision | Total (ms) | Compute (ms) | Color (ms) | MP/s | Giter/s | Speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU Scalar 1T (f64) | f64 | 763.28 | 738.03 | 25.25 | 2.7 | 0.28 | 1.0x |
| CPU Rayon (f64) | f64 | 53.77 | 50.85 | 2.87 | 38.6 | 4.12 | 14.2x |
| CPU AVX2+FMA + Rayon (f64) | f64 x4 AVX2 | 26.18 | 23.32 | 2.85 | 79.2 | 9.00 | 29.2x |
| GPU wgpu f32 (Vulkan) | f32 | 17.38 | 14.62 | 0.00 | 119.3 | — | 43.9x |
| GPU wgpu df64 (Vulkan) | df64 (emulated) | 178.08 | 175.72 | 0.00 | 11.6 | — | 4.3x |

> **Note**: Headless CLI timings for GPU include full 1080p staging-buffer readback to CPU RAM (`Total`). Inside `mandelbrot-gui`, rendering is **zero-copy** into a registered GPU texture, so frame times track the `Compute (ms)` column directly. On dedicated GPUs (e.g., NVIDIA RTX / AMD Radeon), `f32` and `df64` throughput scale dramatically further—and on legacy hardware like Intel HD 5000, use `--gpu-backend dx12` or `--gpu-backend gl` (OpenGL).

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
| `A` / `+` and `Z` / `-` | Zoom in / out (preserving 2014 shortcuts) |
| Arrow keys / `WASD` | Pan continuously |
| `Space` | Lock / unlock Julia preview parameter `c` |
| `1` – `9` | Switch palette |
| `R` | Reset view |
| `P` | Toggle Performance Analyzer panel |
| `H` | Toggle telemetry HUD |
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
- Analytical Mandelbrot/Julia points, cardioid & period-2 bulb bounds, and zoom anchor invariance.
- Exact low-horizon (`max_iter = 40`) agreement between CPU Scalar and AVX2+FMA across all 3 fractals, plus bit-identical Rayon output.
- WGSL uniform struct alignment and **real GPU equivalence** against CPU `f64`—including deep zoom (`scale = 7.5e-9`) where `df64` achieves **0.16 mean RGB diff (100.0% close pixels)** vs `f32` (**32.75 mean RGB diff, 12.9% close pixels**).

---

## History

The original 2014 C++/Qt/OpenMP implementation (which featured async worker rendering, incremental panning, OpenMP dynamic scheduling, wavelength spectrum coloring, and EN/ES/IT translations) is preserved intact under git tag [`v1.0`](https://github.com/vikman90/mandelbrot/releases/tag/v1.0).

## License

Dual-licensed under either of:

- **MIT License** ([LICENSE-MIT](LICENSE-MIT))
- **Apache License, Version 2.0** ([LICENSE-APACHE](LICENSE-APACHE))

at your option.
