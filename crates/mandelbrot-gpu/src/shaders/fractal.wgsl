struct Uniforms {
    center_x_hi: f32,
    center_x_lo: f32,
    center_y_hi: f32,
    center_y_lo: f32,

    scale_hi: f32,
    scale_lo: f32,
    julia_re_hi: f32,
    julia_re_lo: f32,

    julia_im_hi: f32,
    julia_im_lo: f32,
    escape_sq: f32,
    palette_offset: f32,

    width: u32,
    height: u32,
    max_iter: u32,
    fractal_kind: u32,

    smooth_coloring: u32,
    use_df64: u32,
    _pad0: u32,
    _pad1: u32,

    palette_density: f32,
    one: f32,
    _pad2: f32,
    _pad3: f32,

    interior_color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var palette_tex: texture_2d<f32>;
@group(0) @binding(2) var palette_sampler: sampler;

struct VertexOut {
    @builtin(position) pos: vec4<f32>,
};

// Fullscreen triangle covering NDC [-1, 1]^2 with zero vertex buffer overhead.
@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VertexOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    var out: VertexOut;
    out.pos = vec4<f32>(positions[idx], 0.0, 1.0);
    return out;
}

// --- Emulated double-float (df64 = hi + lo) arithmetic ---
// `u.one` (= 1.0) acts as an opaque barrier against aggressive algebraic folding
// in FXC/DXC/SPIR-V/GLSL optimizers that would otherwise collapse `(a + b) - a` to `b`.

fn df_from_f32(a: f32) -> vec2<f32> {
    return vec2<f32>(a, 0.0);
}

fn df_quick_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = (a + b) * u.one;
    let e = b - ((s - a) * u.one);
    return vec2<f32>(s, e);
}

fn df_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = (a + b) * u.one;
    let v = (s - a) * u.one;
    let e = ((a - ((s - v) * u.one)) + (b - v)) * u.one;
    return vec2<f32>(s, e);
}

fn df_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = df_two_sum(a.x, b.x);
    let t = df_two_sum(a.y, b.y);
    let c = df_two_sum(s.x, s.y + t.x);
    return df_quick_two_sum(c.x, c.y + t.y);
}

fn df_sub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return df_add(a, vec2<f32>(-b.x, -b.y));
}

fn df_add_fast(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = df_two_sum(a.x, b.x);
    return df_quick_two_sum(s.x, s.y + a.y + b.y);
}

fn df_sub_fast(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return df_add_fast(a, vec2<f32>(-b.x, -b.y));
}

fn df_split(a: f32) -> vec2<f32> {
    let c = (4097.0 * a) * u.one;
    let a_big = (c - a) * u.one;
    let a_hi = (c - a_big) * u.one;
    let a_lo = (a - a_hi) * u.one;
    return vec2<f32>(a_hi, a_lo);
}

fn df_two_prod(a: f32, b: f32) -> vec2<f32> {
    let p = (a * b) * u.one;
    let sa = df_split(a);
    let sb = df_split(b);
    let err = (((((sa.x * sb.x - p) * u.one) + sa.x * sb.y) * u.one + sa.y * sb.x) * u.one + sa.y * sb.y) * u.one;
    return vec2<f32>(p, err);
}

fn df_mul_presplit(a: vec2<f32>, sa: vec2<f32>, b: vec2<f32>, sb: vec2<f32>) -> vec2<f32> {
    let p = (a.x * b.x) * u.one;
    let err = (((((sa.x * sb.x - p) * u.one) + sa.x * sb.y) * u.one + sa.y * sb.x) * u.one + sa.y * sb.y) * u.one;
    let e = err + (a.x * b.y + a.y * b.x);
    return df_quick_two_sum(p, e);
}

fn df_sqr_presplit(a: vec2<f32>, sa: vec2<f32>) -> vec2<f32> {
    let p = (a.x * a.x) * u.one;
    let xy = sa.x * sa.y;
    let err = ((((sa.x * sa.x - p) * u.one) + (xy + xy)) * u.one + sa.y * sa.y) * u.one;
    let axay = a.x * a.y;
    let e = err + (axay + axay);
    return df_quick_two_sum(p, e);
}

fn df_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let p = df_two_prod(a.x, b.x);
    let e = p.y + (a.x * b.y + a.y * b.x);
    return df_quick_two_sum(p.x, e);
}

fn df_abs(a: vec2<f32>) -> vec2<f32> {
    return select(a, vec2<f32>(-a.x, -a.y), a.x < 0.0 || (a.x == 0.0 && a.y < 0.0));
}

fn in_cardioid_or_bulb(cr: f32, ci: f32) -> bool {
    let ci2 = ci * ci;
    let xp1 = cr + 1.0;
    if (xp1 * xp1 + ci2 < 0.0625) {
        return true;
    }
    let xm = cr - 0.25;
    let q = xm * xm + ci2;
    return q * (q + xm) < 0.25 * ci2;
}

fn smooth_value(iter: u32, mag_sq: f32) -> f32 {
    if (u.smooth_coloring == 0u) {
        return f32(iter);
    }
    let log_zn = 0.5 * log(max(mag_sq, 1.0001));
    let nu = log(max(log_zn / 0.69314718, 1e-6)) / 0.69314718;
    let val = f32(iter) + 1.0 - nu;
    return max(val, 0.0);
}

fn eval_f32(px: f32, py: f32) -> f32 {
    let half_w = f32(u.width) * 0.5;
    let half_h = f32(u.height) * 0.5;
    let cr = u.center_x_hi + (px - half_w) * u.scale_hi;
    let ci = u.center_y_hi + (py - half_h) * u.scale_hi;

    var zr = 0.0;
    var zi = 0.0;
    var c_re = cr;
    var c_im = ci;

    if (u.fractal_kind == 0u) {
        if (in_cardioid_or_bulb(cr, ci)) {
            return -1.0;
        }
    } else if (u.fractal_kind == 1u) {
        zr = cr;
        zi = ci;
        c_re = u.julia_re_hi;
        c_im = u.julia_im_hi;
    }

    var zr2 = zr * zr;
    var zi2 = zi * zi;

    // Brent's power-of-2 cycle detection for Mandelbrot and Julia interiors (Fatou basins / bulbs).
    // Disabled for Burning Ship to avoid false hits in chaotic non-holomorphic f32 orbits.
    var old_zr = zr;
    var old_zi = zi;
    var period = 0u;
    var next_period = 16u;
    let check_period = u.max_iter >= 64u && u.fractal_kind != 2u;
    let tol = 1e-6;

    for (var iter = 0u; iter < u.max_iter; iter = iter + 1u) {
        let mag_sq = zr2 + zi2;
        if (mag_sq > u.escape_sq) {
            return smooth_value(iter, mag_sq);
        }
        let nr = zr2 - zi2 + c_re;
        var ni = 0.0;
        if (u.fractal_kind == 2u) {
            ni = 2.0 * abs(zr) * abs(zi) + c_im;
        } else {
            ni = 2.0 * zr * zi + c_im;
        }
        zr = nr;
        zi = ni;
        if (check_period) {
            if (abs(zr - old_zr) < tol && abs(zi - old_zi) < tol) {
                return -1.0;
            }
            period = period + 1u;
            if (period >= next_period) {
                old_zr = zr;
                old_zi = zi;
                period = 0u;
                next_period = next_period * 2u;
            }
        }
        zr2 = zr * zr;
        zi2 = zi * zi;
    }
    return -1.0;
}

fn eval_df64(px: f32, py: f32) -> f32 {
    let dx = px - f32(u.width) * 0.5;
    let dy = py - f32(u.height) * 0.5;

    let center_x = vec2<f32>(u.center_x_hi, u.center_x_lo);
    let center_y = vec2<f32>(u.center_y_hi, u.center_y_lo);
    let scale = vec2<f32>(u.scale_hi, u.scale_lo);

    let cr = df_add(center_x, df_mul(df_from_f32(dx), scale));
    let ci = df_add(center_y, df_mul(df_from_f32(dy), scale));

    var zr = vec2<f32>(0.0, 0.0);
    var zi = vec2<f32>(0.0, 0.0);
    var c_re = cr;
    var c_im = ci;

    if (u.fractal_kind == 0u) {
        if (in_cardioid_or_bulb(cr.x, ci.x)) {
            return -1.0;
        }
    } else if (u.fractal_kind == 1u) {
        zr = cr;
        zi = ci;
        c_re = vec2<f32>(u.julia_re_hi, u.julia_re_lo);
        c_im = vec2<f32>(u.julia_im_hi, u.julia_im_lo);
    }

    var szr = df_split(zr.x);
    var szi = df_split(zi.x);
    var zr2 = df_sqr_presplit(zr, szr);
    var zi2 = df_sqr_presplit(zi, szi);

    // Brent's power-of-2 cycle detection for deep interior points.
    var old_zr = zr;
    var old_zi = zi;
    var period = 0u;
    var next_period = 16u;
    let check_period = u.max_iter >= 64u;
    let tol = 1e-12;

    for (var iter = 0u; iter < u.max_iter; iter = iter + 1u) {
        let mag_sq = zr2.x + zi2.x;
        if (mag_sq > u.escape_sq) {
            return smooth_value(iter, mag_sq);
        }

        let nr = df_add_fast(df_sub_fast(zr2, zi2), c_re);
        var prod = vec2<f32>(0.0, 0.0);
        if (u.fractal_kind == 2u) {
            let azr = df_abs(zr);
            let azi = df_abs(zi);
            let sazr = select(szr, vec2<f32>(-szr.x, -szr.y), zr.x < 0.0 || (zr.x == 0.0 && zr.y < 0.0));
            let sazi = select(szi, vec2<f32>(-szi.x, -szi.y), zi.x < 0.0 || (zi.x == 0.0 && zi.y < 0.0));
            prod = df_mul_presplit(azr, sazr, azi, sazi);
        } else {
            prod = df_mul_presplit(zr, szr, zi, szi);
        }
        let ni = df_add_fast(vec2<f32>(prod.x * 2.0, prod.y * 2.0), c_im);

        zr = nr;
        zi = ni;
        if (check_period) {
            let dr = abs(zr.x - old_zr.x) + abs(zr.y - old_zr.y);
            let di = abs(zi.x - old_zi.x) + abs(zi.y - old_zi.y);
            if (dr < tol && di < tol) {
                return -1.0;
            }
            period = period + 1u;
            if (period >= next_period) {
                old_zr = zr;
                old_zi = zi;
                period = 0u;
                next_period = next_period * 2u;
            }
        }
        szr = df_split(zr.x);
        szi = df_split(zi.x);
        zr2 = df_sqr_presplit(zr, szr);
        zi2 = df_sqr_presplit(zi, szi);
    }
    return -1.0;
}

@group(1) @binding(0) var iter_tex: texture_2d<f32>;

fn pack_f32_rgba8(v: f32) -> vec4<f32> {
    let bits = bitcast<u32>(v);
    return vec4<f32>(
        f32(bits & 255u) / 255.0,
        f32((bits >> 8u) & 255u) / 255.0,
        f32((bits >> 16u) & 255u) / 255.0,
        f32((bits >> 24u) & 255u) / 255.0,
    );
}

fn unpack_f32_rgba8(c: vec4<f32>) -> f32 {
    let r = u32(round(c.r * 255.0)) & 255u;
    let g = u32(round(c.g * 255.0)) & 255u;
    let b = u32(round(c.b * 255.0)) & 255u;
    let a = u32(round(c.a * 255.0)) & 255u;
    return bitcast<f32>(r | (g << 8u) | (b << 16u) | (a << 24u));
}

fn eval_pixel(px: f32, py: f32) -> f32 {
    if (u.use_df64 != 0u) {
        return eval_df64(px, py);
    }
    return eval_f32(px, py);
}

fn shade_palette(val: f32) -> vec4<f32> {
    if (val < 0.0) {
        return u.interior_color;
    }
    let t = fract(val * u.palette_density * 0.015625 + u.palette_offset);
    return textureSampleLevel(palette_tex, palette_sampler, vec2<f32>(t, 0.5), 0.0);
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let val = eval_pixel(floor(in.pos.x), floor(in.pos.y));
    return shade_palette(val);
}

@fragment
fn fs_escape(in: VertexOut) -> @location(0) vec4<f32> {
    let val = eval_pixel(floor(in.pos.x), floor(in.pos.y));
    return pack_f32_rgba8(val);
}

@fragment
fn fs_color(in: VertexOut) -> @location(0) vec4<f32> {
    let coord = vec2<i32>(i32(in.pos.x), i32(in.pos.y));
    let val = unpack_f32_rgba8(textureLoad(iter_tex, coord, 0));
    return shade_palette(val);
}
