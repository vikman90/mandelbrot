# Architecture Overview

Mandelbrot Explorer v2 separates fractal mathematics, GPU execution, headless automation, and desktop UI into four focused Rust crates.

## Crate Dependency Graph

```mermaid
flowchart LR
    Core["mandelbrot-core<br/>(Pure Rust: Math, Palettes, Scalar/Rayon/AVX2/Perturbation)"]
    Gpu["mandelbrot-gpu<br/>(wgpu WGSL: DX12 / Vulkan / Metal / OpenGL)"]
    Cli["mandelbrot-cli<br/>(Headless Render & Benchmarks)"]
    Gui["mandelbrot-gui<br/>(eframe/egui + Zero-Copy wgpu)"]

    Gpu --> Core
    Cli --> Core
    Cli --> Gpu
    Gui --> Core
    Gui --> Gpu
```

## Key Design Decisions

### 1. Backend-Agnostic `FractalEngine` Trait
Every compute implementation satisfies `mandelbrot_core::FractalEngine`, taking a `RenderRequest` and returning a `RenderOutput` (packed RGBA8 buffer + optional `smooth_iters` + `RenderStats`). This cleanly isolates rendering logic so Scalar, Rayon, AVX2+FMA, `PerturbationEngine`, and GPU `wgpu` engines plug into both CLI and GUI uniformly.

### 1.1 Deep-Zoom Perturbation Theory & Zhuoran Rebasing (`deep.rs`)
Standard IEEE-754 `f64` loses pixel-to-pixel resolution around `scale ≈ 1e-13`. To zoom down to **`MIN_DEEP_SCALE = 1e-140`** (`~2.7 × 10¹³⁷×`, stopping before `(1e-140)² = 1e-280` approaches `f64::MIN_POSITIVE ≈ 2.2e-308`):
- **Arbitrary-precision `Viewport`**: Tracks an optional `DeepCenter` backed by pure-Rust `dashu_float::FBig<HalfEven>` (with dynamic binary precision `required_precision_bits(scale)` in 64-bit steps, 128–1024 bits), serialized as decimal strings. Activates below `1e-11` and releases above `1e-9` for hysteresis.
- **Reference orbit**: Computes a single high-precision reference orbit starting at the center (or probes a 5×5 coarse grid if the center escapes early).
- **Zhuoran rebasing**: Evaluates each pixel's delta orbit in fast row-parallel `f64`, rebasing back to `Z₀ = 0` whenever `|z| < |dz|` or the reference orbit ends, preventing perturbation glitches.
- **Burning Ship support**: Uses cancellation-free `diff_abs(x, dx)` for `|x + dx| - |x|`.
- **Cardioid & bulb skipping**: Applies `in_cardioid_or_period2_bulb` at shallow scales (`scale >= 1e-12`) and `in_cardioid_or_period2_bulb_safe` with a conservative `1e-11` margin at deeper scales to avoid false positives.
- **Periodicity guard**: Disables fixed `f64` tolerance (`1e-13`) Brent periodicity checks when `scale < 1e-12`, preventing transient close approaches near deep minibrots from being falsely flagged as interior.
- **Iteration headroom**: `FractalParams` clamps `max_iterations` up to `65,536` (`64..=32,768` logarithmic slider in the GUI).

### 2. CPU Optimization Evolution (v1.0 → v2.0)
The original 2014 renderer iterated column-by-column and called `QImage::setPixel(x, y, color)` per pixel, causing cache thrashing and false sharing. In v2:
- **Row-major contiguous buffers**: `smooth_iters: Vec<f32>` is partitioned into disjoint rows across Rayon worker threads with zero atomic contention.
- **Two-pass telemetry**: Escape-time evaluation and palette lookup run as separate timed passes, reporting exact `compute_ms` and `color_ms`.
- **Early exits**: Analytical Mandelbrot cardioid & period-2 bulb skipping (`cardioid_check`), Brent's power-of-2 periodicity detection (`periodicity_check`, `tol = 1e-13`), and optional **Mariani-Silver** recursive boundary tracing (`cpu/mariani_silver.rs`, `mariani_silver`).
- **Deterministic tile-parallel Mariani-Silver (`cpu/mariani_silver.rs`)**: Partitions the image into independent 32×32 tiles (`MIN_SUBDIV = 8`). If every pixel on a sub-rectangle's perimeter is interior (`-1.0`), the strict interior is filled without iterating and counted in `mariani_silver_skipped`. On AVX2+FMA, contiguous uncomputed horizontal border rows and small leaf tiles run through vectorized `eval_row_avx2` spans. Scalar 1T and Rayon MultiThread produce bit-identical results.
- **Explicit AVX2 + FMA SIMD**: `mandelbrot-core/src/cpu/simd.rs` evaluates 4 horizontal `f64` pixels per `__m256d` register, using `_mm256_blendv_pd` to freeze escaped lanes and terminating as soon as all 4 lanes escape. Runtime feature detection safely falls back to Rayon scalar on CPUs without AVX2+FMA.

### 3. Portable GPU Backend (`wgpu` + WGSL)
`mandelbrot-gpu` uses a **fullscreen triangle fragment shader** (`shaders/fractal.wgsl`) rather than requiring compute shaders. This guarantees broad compatibility with:
- **DirectX 12** (Windows, including older Intel HD 5000 FL 11_1 and NVIDIA RTX)
- **Vulkan** (Linux / Windows)
- **Metal** (macOS)
- **OpenGL** (`--gpu-backend gl`, useful for legacy integrated GPUs and VMs)

#### Emulated Double-Float (`df64`) Precision
Consumer GPUs (both integrated Intel HD and GeForce RTX) either lack or heavily throttle native `f64` throughput. The shader splits each `f64` coordinate into a `(hi, lo)` pair of `f32` values (~48 bits of mantissa, reaching `scale ≈ 1e-13`) using Dekker/Knuth `two_sum` and **Veltkamp's exact `4097.0` (`2^12 + 1`) `f32` split** for `two_prod` (avoiding drivers that lower WGSL `fma` to non-fused `mad`). A runtime `u.zero_bits` (`0u`) XOR `bitcast` barrier (`df_barrier`) guards `two_sum` and `df_split` against algebraic folding and fast-math reassociation across Metal, DXC/FXC, SPIR-V, and Mesa LLVM compilers.

To maximize deep-zoom accuracy and performance, the shader performs a true **`df64` cardioid and period-2 bulb check** (`in_cardioid_or_bulb_df64` with a fast `f32` bounding-box reject), reuses presplit `(hi, lo)` values (`df_mul_presplit` / `df_sqr_presplit`, cutting `df_split` calls from 6 down to 2 per iteration), uses `df_add_fast` / `df_sub_fast`, and performs Brent's power-of-2 periodicity detection (`tol = 1e-12`, disabled for non-holomorphic Burning Ship and scales finer than `1e-11`). Both cardioid and periodicity checks are toggled via `FractalUniforms::opt_flags` bits `0` and `1`. `GpuPrecisionMode::Auto` stays on fast `f32` until `scale < 4e-7`.

### 4. Zero-Copy GUI Presentation, Smart Auto & Profiling
In `mandelbrot-gui`:
- **GPU mode**: Renders directly into an offscreen `wgpu::Texture` registered with `egui_wgpu::Renderer` via `register_native_texture`, completely avoiding CPU readback. Real asynchronous GPU completion time is measured via `wgpu::Queue::on_submitted_work_done`, and an in-flight atomic guard prevents piling up frames in the GPU queue while zooming.
- **Smart Auto hybrid backend** (default): On **macOS Metal**, uses **`GPU wgpu df64`** across the full non-deep range (`scale >= 1e-13`) before handing off to `CPU Perturbation`. On other platforms, uses `GPU wgpu f32` for normal zoom (`scale >= 4e-7`), switches to `GPU wgpu df64` on discrete GPUs or `CPU AVX2+FMA (f64)` on integrated GPUs for medium deep zoom (`1e-13 <= scale < 4e-7`), and switches seamlessly to `CPU Perturbation (FBig + f64 δ)` below `scale = 1e-13` down to `1e-140`.
- **Two-pass zero-recompute palette coloring**: Changing palette, dragging shift/density sliders, pressing `1`–`9`, or running palette animation sets `color_dirty` without setting `fractal_dirty`.
  - On **GPU**, `fs_escape` packs lossless IEEE-754 `f32` smooth iteration counts into a cached `Rgba8Unorm` texture (portable across DX12, Vulkan, Metal, and OpenGL without float render-target extensions), and `fs_color` re-shades via `textureLoad`.
  - On **CPU** (and the Julia cursor preview inset), cached `smooth_iters` buffers are re-mapped instantly with `mandelbrot_core::recolor_smooth_iters`.
- **Progressive interactive resolution**: When recent full-resolution frames exceed 20 ms (80 ms), dragging/zooming renders at `0.5×` (`0.35×`) resolution and automatically refines to `1.0×` after 120 ms of idle time. Julia cursor preview updates are throttled while actively moving.
- **CPU mode**: Runs asynchronously on a dedicated worker thread using an `AtomicU64` generation counter to coalesce stale pan/zoom requests.
- **Per-frame profiler**: Every rendered image pushes `FrameTimings` into a 120-frame ring buffer (`FrameHistory`) and feeds the live latency chart (`min / avg / p95 / max` + 60 FPS reference line). The **Benchmark Current View** action runs all available CPU and GPU engines against the exact active viewport and exports CSV/JSON reports.
