# Contributing

Contributions are welcome! Whether you are adding a new fractal formula, optimizing a SIMD/GPU kernel, adding a palette, or improving translations, please follow these guidelines.

## Development Setup

1. Install a stable Rust toolchain (1.82+): <https://rustup.rs>
2. On Linux, install windowing development packages:
   ```bash
   sudo apt-get install libxkbcommon-dev libwayland-dev libgtk-3-dev libxcb-render0-dev libxcb-shape0-dev libxcb-xfixes0-dev
   ```
3. Run the workspace checks:
   ```bash
   cargo fmt --all -- --check
   cargo clippy --workspace --all-targets -- -D warnings
   cargo test --workspace
   ```

## Adding a New Compute Backend

All compute engines implement `mandelbrot_core::FractalEngine`. Keeping new backends behind this trait ensures zero coupling with `mandelbrot-cli` or `mandelbrot-gui`.

## Pull Requests

- Keep changes focused and well-tested.
- For SIMD or shader changes, include cross-backend equivalence verification against `CpuBackendKind::ScalarSingleThread`.
- Unless explicitly stated otherwise, contributions are dual-licensed under `MIT OR Apache-2.0`.
