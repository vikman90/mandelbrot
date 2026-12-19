use rayon::prelude::*;

use crate::cpu::RowCounters;

/// Tile edge length for parallel Mariani-Silver subdivision.
const TILE_SIZE: usize = 32;
const TILE_AREA: usize = TILE_SIZE * TILE_SIZE;
/// Sub-rectangles smaller than this edge length are evaluated densely.
const MIN_SUBDIV: usize = 8;
/// Sentinel marking a tile pixel that has not been evaluated yet (valid smooth
/// values are `>= 0.0`, and interior pixels are `-1.0`).
const UNCOMPUTED: f32 = -2.0;

/// Renders a `width x height` buffer using deterministic tile-parallel
/// Mariani-Silver recursive boundary tracing.
///
/// Each 32x32 tile runs independently and deterministically, so single-threaded
/// and Rayon-parallel execution produce bit-identical results.
pub(crate) fn render_mariani_silver<F>(
    width: usize,
    height: usize,
    parallel: bool,
    eval_pixel: F,
) -> (Vec<f32>, RowCounters)
where
    F: Fn(usize, usize, &mut RowCounters) -> f32 + Sync,
{
    render_mariani_silver_with_span(
        width,
        height,
        parallel,
        &eval_pixel,
        |x_start, y, dst, counters| {
            for (i, out) in dst.iter_mut().enumerate() {
                *out = eval_pixel(x_start + i, y, counters);
            }
        },
    )
}

/// Variant of [`render_mariani_silver`] that accepts a horizontal span
/// evaluator so SIMD backends (AVX2+FMA) can evaluate contiguous uncomputed
/// border rows and small leaf tiles in vectorized lanes.
pub(crate) fn render_mariani_silver_with_span<F, S>(
    width: usize,
    height: usize,
    parallel: bool,
    eval_pixel: F,
    eval_span: S,
) -> (Vec<f32>, RowCounters)
where
    F: Fn(usize, usize, &mut RowCounters) -> f32 + Sync,
    S: Fn(usize, usize, &mut [f32], &mut RowCounters) + Sync,
{
    if width == 0 || height == 0 {
        return (Vec::new(), RowCounters::default());
    }

    let tile_cols = width.div_ceil(TILE_SIZE);
    let tile_rows = height.div_ceil(TILE_SIZE);
    let num_tiles = tile_cols * tile_rows;

    if parallel {
        let mut tile_bufs = vec![UNCOMPUTED; num_tiles * TILE_AREA];
        let counters = tile_bufs
            .par_chunks_mut(TILE_AREA)
            .enumerate()
            .map(|(tile_idx, raw)| {
                let tx = tile_idx % tile_cols;
                let ty = tile_idx / tile_cols;
                let x0 = tx * TILE_SIZE;
                let y0 = ty * TILE_SIZE;
                let tw = (width - x0).min(TILE_SIZE);
                let th = (height - y0).min(TILE_SIZE);
                let mut rc = RowCounters::default();
                let tile = &mut raw[..tw * th];
                subdivide_tile(
                    tile,
                    tw,
                    x0,
                    y0,
                    0,
                    0,
                    tw,
                    th,
                    &eval_pixel,
                    &eval_span,
                    &mut rc,
                );
                rc
            })
            .reduce(RowCounters::default, RowCounters::merge);

        let mut smooth_iters = vec![0.0f32; width * height];
        smooth_iters
            .par_chunks_mut(width)
            .enumerate()
            .for_each(|(y, row)| {
                let ty = y / TILE_SIZE;
                let ly = y % TILE_SIZE;
                let th = (height - ty * TILE_SIZE).min(TILE_SIZE);
                for tx in 0..tile_cols {
                    let x0 = tx * TILE_SIZE;
                    let tw = (width - x0).min(TILE_SIZE);
                    let tile_idx = ty * tile_cols + tx;
                    let src_start = tile_idx * TILE_AREA + ly * tw;
                    debug_assert!(ly < th);
                    row[x0..x0 + tw].copy_from_slice(&tile_bufs[src_start..src_start + tw]);
                }
            });

        (smooth_iters, counters)
    } else {
        let mut smooth_iters = vec![0.0f32; width * height];
        let mut tile_buf = [UNCOMPUTED; TILE_AREA];
        let mut rc = RowCounters::default();

        for ty in 0..tile_rows {
            let y0 = ty * TILE_SIZE;
            let th = (height - y0).min(TILE_SIZE);
            for tx in 0..tile_cols {
                let x0 = tx * TILE_SIZE;
                let tw = (width - x0).min(TILE_SIZE);
                let tile = &mut tile_buf[..tw * th];
                tile.fill(UNCOMPUTED);
                subdivide_tile(
                    tile,
                    tw,
                    x0,
                    y0,
                    0,
                    0,
                    tw,
                    th,
                    &eval_pixel,
                    &eval_span,
                    &mut rc,
                );
                for ly in 0..th {
                    let dst_start = (y0 + ly) * width + x0;
                    let src_start = ly * tw;
                    smooth_iters[dst_start..dst_start + tw]
                        .copy_from_slice(&tile[src_start..src_start + tw]);
                }
            }
        }

        (smooth_iters, rc)
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_row_uncomputed<S>(
    tile: &mut [f32],
    tw: usize,
    x0: usize,
    y0: usize,
    ly: usize,
    lx_start: usize,
    lx_end: usize,
    eval_span: &S,
    counters: &mut RowCounters,
) where
    S: Fn(usize, usize, &mut [f32], &mut RowCounters),
{
    let row_off = ly * tw;
    let mut lx = lx_start;
    while lx < lx_end {
        if tile[row_off + lx] != UNCOMPUTED {
            lx += 1;
            continue;
        }
        let run_start = lx;
        while lx < lx_end && tile[row_off + lx] == UNCOMPUTED {
            lx += 1;
        }
        eval_span(
            x0 + run_start,
            y0 + ly,
            &mut tile[row_off + run_start..row_off + lx],
            counters,
        );
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_one<F>(
    tile: &mut [f32],
    tw: usize,
    x0: usize,
    y0: usize,
    lx: usize,
    ly: usize,
    eval_pixel: &F,
    counters: &mut RowCounters,
) where
    F: Fn(usize, usize, &mut RowCounters) -> f32,
{
    let idx = ly * tw + lx;
    if tile[idx] == UNCOMPUTED {
        tile[idx] = eval_pixel(x0 + lx, y0 + ly, counters);
    }
}

#[allow(clippy::too_many_arguments)]
fn subdivide_tile<F, S>(
    tile: &mut [f32],
    tw: usize,
    x0: usize,
    y0: usize,
    rx: usize,
    ry: usize,
    rw: usize,
    rh: usize,
    eval_pixel: &F,
    eval_span: &S,
    counters: &mut RowCounters,
) where
    F: Fn(usize, usize, &mut RowCounters) -> f32,
    S: Fn(usize, usize, &mut [f32], &mut RowCounters),
{
    if rw < MIN_SUBDIV || rh < MIN_SUBDIV {
        for ly in ry..ry + rh {
            eval_row_uncomputed(tile, tw, x0, y0, ly, rx, rx + rw, eval_span, counters);
        }
        return;
    }

    let bottom = ry + rh - 1;
    let right = rx + rw - 1;

    // Evaluate top and bottom borders in contiguous horizontal spans.
    eval_row_uncomputed(tile, tw, x0, y0, ry, rx, rx + rw, eval_span, counters);
    eval_row_uncomputed(tile, tw, x0, y0, bottom, rx, rx + rw, eval_span, counters);

    // Evaluate left and right interior border pixels.
    for ly in (ry + 1)..bottom {
        eval_one(tile, tw, x0, y0, rx, ly, eval_pixel, counters);
        eval_one(tile, tw, x0, y0, right, ly, eval_pixel, counters);
    }

    // Check whether every perimeter pixel is interior (< 0.0, i.e. -1.0).
    let mut all_interior = true;
    for lx in rx..rx + rw {
        if tile[ry * tw + lx] >= 0.0 || tile[bottom * tw + lx] >= 0.0 {
            all_interior = false;
            break;
        }
    }
    if all_interior {
        for ly in (ry + 1)..bottom {
            let row_off = ly * tw;
            if tile[row_off + rx] >= 0.0 || tile[row_off + right] >= 0.0 {
                all_interior = false;
                break;
            }
        }
    }

    if all_interior {
        let mut filled = 0u64;
        for ly in (ry + 1)..bottom {
            let row_off = ly * tw;
            for cell in &mut tile[row_off + rx + 1..row_off + right] {
                if *cell == UNCOMPUTED {
                    *cell = -1.0;
                    filled += 1;
                }
            }
        }
        counters.interior_pixels += filled;
        counters.mariani_silver_skipped += filled;
        return;
    }

    // Split along the longer axis with a shared seam so seam pixels are only evaluated once.
    if rw >= rh {
        let half = rw / 2;
        subdivide_tile(
            tile,
            tw,
            x0,
            y0,
            rx,
            ry,
            half + 1,
            rh,
            eval_pixel,
            eval_span,
            counters,
        );
        subdivide_tile(
            tile,
            tw,
            x0,
            y0,
            rx + half,
            ry,
            rw - half,
            rh,
            eval_pixel,
            eval_span,
            counters,
        );
    } else {
        let half = rh / 2;
        subdivide_tile(
            tile,
            tw,
            x0,
            y0,
            rx,
            ry,
            rw,
            half + 1,
            eval_pixel,
            eval_span,
            counters,
        );
        subdivide_tile(
            tile,
            tw,
            x0,
            y0,
            rx,
            ry + half,
            rw,
            rh - half,
            eval_pixel,
            eval_span,
            counters,
        );
    }
}
