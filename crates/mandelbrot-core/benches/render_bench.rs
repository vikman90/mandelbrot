use criterion::{black_box, criterion_group, criterion_main, Criterion};
use mandelbrot_core::{
    find_bookmark, CpuBackendKind, CpuEngine, FractalEngine, FractalParams, PaletteId,
    RenderRequest, Viewport,
};

fn bench_cpu_backends(c: &mut Criterion) {
    let mut group = c.benchmark_group("mandelbrot_1280x720");
    group.sample_size(10);

    let overview = RenderRequest {
        viewport: Viewport::default_for(mandelbrot_core::FractalKind::Mandelbrot, 1280, 720),
        params: FractalParams {
            max_iterations: 512,
            adaptive_iterations: false,
            ..Default::default()
        },
        palette: PaletteId::UltraFractal,
        palette_offset: 0.0,
        palette_density: 1.0,
    };

    let seahorse_bm = find_bookmark("seahorse-valley").expect("seahorse bookmark");
    let seahorse = RenderRequest {
        viewport: seahorse_bm.to_viewport(1280, 720),
        params: seahorse_bm.to_params(),
        palette: seahorse_bm.palette,
        palette_offset: 0.0,
        palette_density: 1.0,
    };

    for &kind in &CpuBackendKind::ALL {
        let engine = CpuEngine::new(kind);
        group.bench_function(format!("overview/{}", kind.display_name()), |b| {
            b.iter(|| black_box(engine.render(black_box(&overview))));
        });
        group.bench_function(format!("seahorse/{}", kind.display_name()), |b| {
            b.iter(|| black_box(engine.render(black_box(&seahorse))));
        });
    }

    group.finish();
}

criterion_group!(benches, bench_cpu_backends);
criterion_main!(benches);
