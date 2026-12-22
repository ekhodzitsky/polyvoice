//! Exact INT8 convolution for x86_64 (3x3 or 1x1, stride 1 or 2).
//!
//! Each input row is packed once, with four channels per 32-bit lane, and each
//! kernel tap reads that row at its own column offset. There is no im2col
//! panel. Activations are stored as `x + 128`, so the accumulators start at
//! `-128 * sum(w)`. AVX-512 VNNI and AVX2 give the same integers, and both
//! store them with the same float operations.

use crate::conv::Conv2d;
use std::arch::x86_64::*;
use std::cell::RefCell;

/// Output channels in one weight block, and output pixels in one tile.
const LANES: usize = 16;
/// Below this many multiplies, a pool wakeup costs more than it saves.
const MIN_POOL_MACS: usize = if cfg!(test) { 1 } else { 20_000_000 };

#[derive(Clone, Copy, Debug, PartialEq)]
enum Simd {
    Vnni,
    Avx2,
}

fn has_avx2() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

fn simd() -> Option<Simd> {
    if crate::conv_i8::has_avx512_vnni() {
        Some(Simd::Vnni)
    } else if has_avx2() {
        Some(Simd::Avx2)
    } else {
        None
    }
}

/// Weights as `[oc / 16][tap][ic / 4]`. VNNI has one entry of four `i8` per
/// row. AVX2 has two entries of `i16` pairs: channels 0 and 2, then 1 and 3.
#[derive(Clone, Debug)]
pub(crate) struct Packed {
    simd: Simd,
    w: Vec<[i32; LANES]>,
    start: Vec<[i32; LANES]>,
}

impl Packed {
    /// `None` when this layer or this CPU needs the portable path.
    pub(crate) fn new(q_w: &[i8], oc: usize, ic: usize, k: usize, stride: usize) -> Option<Self> {
        if !crate::conv_i8::i8_conv_on() {
            return None;
        }
        Self::for_simd(q_w, oc, ic, k, stride, simd()?)
    }

    fn for_simd(
        q_w: &[i8],
        oc: usize,
        ic: usize,
        k: usize,
        stride: usize,
        simd: Simd,
    ) -> Option<Self> {
        if oc == 0
            || ic == 0
            || !oc.is_multiple_of(LANES)
            || !ic.is_multiple_of(4)
            || q_w.len() != oc * ic * k * k
            || !matches!(k, 1 | 3)
            || !matches!(stride, 1 | 2)
        {
            return None;
        }
        let taps = k * k;
        let pair = |a: i8, b: i8| (i32::from(b) << 16) | (i32::from(a) & 0xffff);
        let mut w = Vec::new();
        for block in (0..oc).step_by(LANES) {
            for t in 0..taps {
                for c in (0..ic).step_by(4) {
                    let at = |r: usize, i: usize| q_w[((block + r) * ic + c + i) * taps + t];
                    match simd {
                        Simd::Vnni => w.push(std::array::from_fn(|r| {
                            i32::from_le_bytes([0, 1, 2, 3].map(|i| at(r, i) as u8))
                        })),
                        Simd::Avx2 => {
                            w.push(std::array::from_fn(|r| pair(at(r, 0), at(r, 2))));
                            w.push(std::array::from_fn(|r| pair(at(r, 1), at(r, 3))));
                        }
                    }
                }
            }
        }
        let row = ic * taps;
        let start = (0..oc)
            .step_by(LANES)
            .map(|b| {
                std::array::from_fn(|r| {
                    -128 * q_w[(b + r) * row..(b + r + 1) * row]
                        .iter()
                        .map(|&v| i32::from(v))
                        .sum::<i32>()
                })
            })
            .collect();
        Some(Self { simd, w, start })
    }
}

/// Where a tile goes: the `f32` map, or the next layer's quantized input.
#[derive(Clone, Copy)]
pub(crate) enum Dest {
    F32(*mut f32),
    I8 { p: *mut i8, scale: f32, zp: i32 },
}

// SAFETY: workers write disjoint output rows, and `run` joins them.
unsafe impl Send for Dest {}
unsafe impl Sync for Dest {}

impl Dest {
    unsafe fn add(self, n: usize) -> Self {
        unsafe {
            match self {
                Self::F32(p) => Self::F32(p.add(n)),
                Self::I8 { p, scale, zp } => Self::I8 {
                    p: p.add(n),
                    scale,
                    zp,
                },
            }
        }
    }
}

/// One tile's inputs: a pointer per tap, and the `i32` step between groups of four channels.
struct Tile {
    taps: [*const i32; 9],
    n_taps: usize,
    groups: usize,
    step: usize,
}

thread_local! {
    static PACKED_ROWS: RefCell<Vec<i32>> = const { RefCell::new(Vec::new()) };
}

struct Shape {
    h: usize,
    w: usize,
    oh: usize,
    ow: usize,
    /// `i32` lanes for one group in one packed row (one parity when the stride is 2).
    step: usize,
}

/// Run the layer over `n` NCHW images. `dest` must have room for `n * oc * oh * ow` values.
pub(crate) unsafe fn run(
    conv: &Conv2d,
    packed: &Packed,
    n: usize,
    h: usize,
    w: usize,
    xq: &[i8],
    dest: Dest,
    relu: bool,
    threads: usize,
) {
    let (oh, ow) = conv.out_hw_dims(h, w);
    let image = conv.ic * h * w;
    assert!(xq.len() >= n * image && conv.stride <= 2);
    let step = (w + 2 * conv.pad).div_ceil(conv.stride).max(LANES + 2);
    let shape = Shape { h, w, oh, ow, step };
    let macs = conv.oc * conv.ic * conv.k * conv.k * oh * ow;
    let jobs = if threads > 1 && macs >= MIN_POOL_MACS {
        threads
            .min(oh)
            .min(std::thread::available_parallelism().map_or(1, usize::from))
    } else {
        1
    };
    for (i, x) in xq[..n * image].chunks_exact(image).enumerate() {
        let out = unsafe { dest.add(i * conv.oc * oh * ow) };
        crate::intra::run(jobs, |job| {
            let rows = oh * job / jobs..oh * (job + 1) / jobs;
            unsafe { run_rows(conv, packed, &shape, x, out, relu, rows) };
        });
    }
}

unsafe fn run_rows(
    conv: &Conv2d,
    packed: &Packed,
    s: &Shape,
    x: &[i8],
    dest: Dest,
    relu: bool,
    rows: std::ops::Range<usize>,
) {
    let groups = conv.ic / 4;
    let row_len = groups * s.step * conv.stride;
    let taps = conv.k * conv.k;
    let block_len = packed.w.len() / packed.start.len();
    PACKED_ROWS.with(|cell| {
        let mut buf = cell.borrow_mut();
        // One spare row is the scratch for the stride-2 split.
        if buf.len() < 4 * row_len {
            buf.resize(4 * row_len, 0);
        }
        // Input row `iy` lives in slot `(iy + pad) % 3`, so the rows of one kernel never collide.
        let mut held = [usize::MAX; 3];
        for oy in rows {
            let top = oy * conv.stride;
            for padded in top..top + conv.k {
                if held[padded % 3] != padded {
                    held[padded % 3] = padded;
                    let (slots, scratch) = buf.split_at_mut(3 * row_len);
                    pack_row(
                        conv,
                        s,
                        x,
                        padded,
                        &mut slots[padded % 3 * row_len..][..row_len],
                        scratch,
                    );
                }
            }
            for (b, (w, start)) in packed
                .w
                .chunks_exact(block_len)
                .zip(&packed.start)
                .enumerate()
            {
                let mut ox = 0;
                while ox < s.ow {
                    // The last tile overlaps the one before it. A map under 16 wide goes through a copy.
                    ox = ox.min(s.ow.saturating_sub(LANES));
                    let tile = Tile {
                        taps: std::array::from_fn(|t| {
                            let (kh, kw) = (t / conv.k, t % conv.k);
                            let parity = kw % conv.stride * groups * s.step;
                            buf[((top + kh.min(conv.k - 1)) % 3) * row_len
                                + parity
                                + kw / conv.stride
                                + ox..]
                                .as_ptr()
                        }),
                        n_taps: taps,
                        groups,
                        step: s.step,
                    };
                    let at = (b * LANES * s.oh + oy) * s.ow + ox;
                    unsafe {
                        match packed.simd {
                            Simd::Vnni => {
                                tile_vnni(conv, b * LANES, w, start, &tile, dest.add(at), s, relu)
                            }
                            Simd::Avx2 => {
                                tile_avx2(conv, b * LANES, w, start, &tile, dest.add(at), s, relu)
                            }
                        }
                    }
                    ox += LANES;
                }
            }
        }
    });
}

/// Interleave four channels per lane as `x + 128`, with the zero point as
/// padding. Stride 2 stores even columns first, then odd columns.
fn pack_row(
    conv: &Conv2d,
    s: &Shape,
    x: &[i8],
    padded: usize,
    dst: &mut [i32],
    scratch: &mut [i32],
) {
    let zp = i32::from_ne_bytes([conv.act_zp as u8 ^ 0x80; 4]);
    let Some(iy) = padded.checked_sub(conv.pad).filter(|&iy| iy < s.h) else {
        dst.fill(zp);
        return;
    };
    let width = s.w + 2 * conv.pad;
    for g in 0..conv.ic / 4 {
        let rows: [&[i8]; 4] = std::array::from_fn(|c| &x[((g * 4 + c) * s.h + iy) * s.w..][..s.w]);
        if conv.stride == 1 {
            interleave(rows, zp, conv.pad, &mut dst[g * s.step..][..width]);
        } else {
            let line = &mut scratch[..width];
            interleave(rows, zp, conv.pad, line);
            let (even, odd) = dst.split_at_mut(conv.ic / 4 * s.step);
            let (even, odd) = (
                &mut even[g * s.step..][..s.step],
                &mut odd[g * s.step..][..s.step],
            );
            let (pairs, last) = line.as_chunks::<2>();
            for ((e, o), &[a, b]) in even.iter_mut().zip(odd.iter_mut()).zip(pairs) {
                (*e, *o) = (a, b);
            }
            if let [a] = last {
                even[pairs.len()] = *a;
            }
        }
    }
}

fn interleave(rows: [&[i8]; 4], zp: i32, pad: usize, dst: &mut [i32]) {
    let n = rows[0].len();
    dst[..pad].fill(zp);
    dst[pad + n..].fill(zp);
    let dst = &mut dst[pad..pad + n];
    let (tiles, tail) = dst.as_chunks_mut::<16>();
    let whole = tiles.len() * 16;
    for (i, tile) in tiles.iter_mut().enumerate() {
        // SAFETY: SSE2 is part of x86_64, and every load is a full 16-byte slice.
        unsafe {
            let [a, b, c, d] = rows.map(|r| _mm_loadu_si128(r[i * 16..][..16].as_ptr().cast()));
            let (ab, cd) = (
                (_mm_unpacklo_epi8(a, b), _mm_unpackhi_epi8(a, b)),
                (_mm_unpacklo_epi8(c, d), _mm_unpackhi_epi8(c, d)),
            );
            let quads = [
                _mm_unpacklo_epi16(ab.0, cd.0),
                _mm_unpackhi_epi16(ab.0, cd.0),
                _mm_unpacklo_epi16(ab.1, cd.1),
                _mm_unpackhi_epi16(ab.1, cd.1),
            ];
            for (j, q) in quads.into_iter().enumerate() {
                _mm_storeu_si128(
                    tile[j * 4..][..4].as_mut_ptr().cast(),
                    _mm_xor_si128(q, _mm_set1_epi8(-128)),
                );
            }
        }
    }
    for (i, v) in tail.iter_mut().enumerate() {
        *v = i32::from_le_bytes(rows.map(|r| r[whole + i] as u8 ^ 0x80));
    }
}

/// Apply an expression to each accumulator as its own local. LLVM keeps an
/// indexed array of vectors on the stack and stores all of it on every step.
macro_rules! each {
    ($($acc:ident $r:tt),+; |$a:ident, $i:ident| $body:expr) => {
        $($acc = {
            let ($a, $i) = ($acc, $r);
            $body
        };)+
    };
}

/// Write `n` values of one output channel through a full-width buffer when the map is narrower than a tile.
macro_rules! store_row {
    ($store:ident, $dest:expr, $ow:expr, $($acc:expr),+ ; $conv:expr, $o:expr, $relu:expr) => {
        if $ow >= LANES {
            $store($conv, $o, $($acc,)+ $dest, $relu);
        } else {
            let (mut f, mut q) = ([0f32; LANES], [0i8; LANES]);
            let tmp = match $dest {
                Dest::F32(_) => Dest::F32(f.as_mut_ptr()),
                Dest::I8 { scale, zp, .. } => Dest::I8 { p: q.as_mut_ptr(), scale, zp },
            };
            $store($conv, $o, $($acc,)+ tmp, $relu);
            match $dest {
                Dest::F32(p) => std::ptr::copy_nonoverlapping(f.as_ptr(), p, $ow),
                Dest::I8 { p, .. } => std::ptr::copy_nonoverlapping(q.as_ptr(), p, $ow),
            }
        }
    };
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn tile_vnni(
    conv: &Conv2d,
    oc: usize,
    w: &[[i32; LANES]],
    start: &[i32; LANES],
    t: &Tile,
    dest: Dest,
    s: &Shape,
    relu: bool,
) {
    let [
        mut a0,
        mut a1,
        mut a2,
        mut a3,
        mut a4,
        mut a5,
        mut a6,
        mut a7,
    ] = std::array::from_fn(|r| _mm512_set1_epi32(start[r]));
    let [
        mut b0,
        mut b1,
        mut b2,
        mut b3,
        mut b4,
        mut b5,
        mut b6,
        mut b7,
    ] = std::array::from_fn(|r| _mm512_set1_epi32(start[8 + r]));
    unsafe {
        for (&tap, rows) in t.taps[..t.n_taps].iter().zip(w.chunks_exact(t.groups)) {
            for (g, row) in rows.iter().enumerate() {
                let x = _mm512_loadu_si512(tap.add(g * t.step).cast());
                each!(a0 0, a1 1, a2 2, a3 3, a4 4, a5 5, a6 6, a7 7, b0 8, b1 9, b2 10, b3 11, b4 12, b5 13, b6 14, b7 15;
                    |a, r| _mm512_dpbusd_epi32(a, x, _mm512_set1_epi32(row[r])));
            }
        }
        for (r, a) in [
            a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7,
        ]
        .into_iter()
        .enumerate()
        {
            store_row!(store_avx512, dest.add(r * s.oh * s.ow), s.ow, a; conv, oc + r, relu);
        }
    }
}

// The predecessor of 0.5 rounds exact ties away from zero without rounding
// the float just below 0.5 up to 1. Limit the input before cvttps: even the
// largest i8 zero point cannot bring a magnitude above 255 back into range.
const ROUND_BIAS: f32 = f32::from_bits(0x3EFF_FFFF);

#[target_feature(enable = "avx512f")]
fn quantize512(v: __m512, scale: f32, zp: i32) -> __m512i {
    let x = _mm512_div_ps(v, _mm512_set1_ps(scale));
    let valid = _mm512_cmp_ps_mask::<_CMP_ORD_Q>(x, x);
    let x = _mm512_max_ps(
        _mm512_min_ps(x, _mm512_set1_ps(255.0)),
        _mm512_set1_ps(-255.0),
    );
    let sign = _mm512_and_si512(_mm512_castps_si512(x), _mm512_set1_epi32(i32::MIN));
    let bias = _mm512_or_si512(sign, _mm512_castps_si512(_mm512_set1_ps(ROUND_BIAS)));
    let rounded = _mm512_cvttps_epi32(_mm512_add_ps(x, _mm512_castsi512_ps(bias)));
    let q = _mm512_maskz_add_epi32(valid, rounded, _mm512_set1_epi32(zp));
    _mm512_max_epi32(
        _mm512_min_epi32(q, _mm512_set1_epi32(127)),
        _mm512_set1_epi32(-128),
    )
}

#[target_feature(enable = "avx512f")]
unsafe fn store_avx512(conv: &Conv2d, o: usize, acc: __m512i, dest: Dest, relu: bool) {
    let mut v = _mm512_fmadd_ps(
        _mm512_cvtepi32_ps(acc),
        _mm512_set1_ps(conv.out_scale[o]),
        _mm512_set1_ps(conv.eff_bias[o]),
    );
    if relu {
        v = _mm512_max_ps(v, _mm512_setzero_ps());
    }
    unsafe {
        match dest {
            Dest::I8 { p, scale, zp } => {
                _mm_storeu_si128(p.cast(), _mm512_cvtsepi32_epi8(quantize512(v, scale, zp)))
            }
            Dest::F32(p) => {
                if let Some((scale, zp)) = conv.out_q {
                    let q = quantize512(v, scale, i32::from(zp));
                    v = _mm512_mask_mul_ps(
                        v,
                        _mm512_cmp_ps_mask::<_CMP_ORD_Q>(v, v),
                        _mm512_sub_ps(_mm512_cvtepi32_ps(q), _mm512_set1_ps(f32::from(zp))),
                        _mm512_set1_ps(scale),
                    );
                }
                _mm512_storeu_ps(p, v);
            }
        }
    }
}

/// `i16` pairs keep every sum inside `i32`. `VPMADDUBSW` would saturate.
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn tile_avx2(
    conv: &Conv2d,
    oc: usize,
    w: &[[i32; LANES]],
    start: &[i32; LANES],
    t: &Tile,
    dest: Dest,
    s: &Shape,
    relu: bool,
) {
    const HALF: usize = LANES / 2;
    let mut sums = [[_mm256_setzero_si256(); 2]; LANES];
    let low = _mm256_set1_epi32(0x00ff_00ff);
    unsafe {
        for half in 0..2 {
            for first in [0, HALF] {
                let [
                    mut a0,
                    mut a1,
                    mut a2,
                    mut a3,
                    mut a4,
                    mut a5,
                    mut a6,
                    mut a7,
                ] = std::array::from_fn(|r| _mm256_set1_epi32(start[first + r]));
                for (&tap, rows) in t.taps[..t.n_taps]
                    .iter()
                    .zip(w.as_chunks::<2>().0.chunks_exact(t.groups))
                {
                    for (g, [even, odd]) in rows.iter().enumerate() {
                        let x = _mm256_loadu_si256(tap.add(g * t.step + half * HALF).cast());
                        let (x02, x13) = (
                            _mm256_and_si256(x, low),
                            _mm256_and_si256(_mm256_srli_epi16::<8>(x), low),
                        );
                        each!(a0 0, a1 1, a2 2, a3 3, a4 4, a5 5, a6 6, a7 7; |a, r| {
                            let even = _mm256_madd_epi16(x02, _mm256_set1_epi32(even[first + r]));
                            let odd = _mm256_madd_epi16(x13, _mm256_set1_epi32(odd[first + r]));
                            _mm256_add_epi32(_mm256_add_epi32(a, even), odd)
                        });
                    }
                }
                for (r, a) in [a0, a1, a2, a3, a4, a5, a6, a7].into_iter().enumerate() {
                    sums[first + r][half] = a;
                }
            }
        }
        for (r, a) in sums.into_iter().enumerate() {
            store_row!(store_avx2, dest.add(r * s.oh * s.ow), s.ow, a; conv, oc + r, relu);
        }
    }
}

#[target_feature(enable = "avx2")]
fn quantize256(v: __m256, scale: f32, zp: i32) -> __m256i {
    let x = _mm256_div_ps(v, _mm256_set1_ps(scale));
    let valid = _mm256_cmp_ps::<_CMP_ORD_Q>(x, x);
    let x = _mm256_max_ps(
        _mm256_min_ps(x, _mm256_set1_ps(255.0)),
        _mm256_set1_ps(-255.0),
    );
    let bias = _mm256_or_ps(
        _mm256_and_ps(x, _mm256_set1_ps(-0.0)),
        _mm256_set1_ps(ROUND_BIAS),
    );
    let rounded = _mm256_cvttps_epi32(_mm256_add_ps(x, bias));
    let q = _mm256_and_si256(
        _mm256_castps_si256(valid),
        _mm256_add_epi32(rounded, _mm256_set1_epi32(zp)),
    );
    _mm256_max_epi32(
        _mm256_min_epi32(q, _mm256_set1_epi32(127)),
        _mm256_set1_epi32(-128),
    )
}

#[target_feature(enable = "avx2,fma")]
unsafe fn store_avx2(conv: &Conv2d, o: usize, acc: [__m256i; 2], dest: Dest, relu: bool) {
    for (i, a) in acc.into_iter().enumerate() {
        let mut v = _mm256_fmadd_ps(
            _mm256_cvtepi32_ps(a),
            _mm256_set1_ps(conv.out_scale[o]),
            _mm256_set1_ps(conv.eff_bias[o]),
        );
        if relu {
            v = _mm256_max_ps(v, _mm256_setzero_ps());
        }
        unsafe {
            match dest.add(i * 8) {
                Dest::I8 { p, scale, zp } => {
                    let q = quantize256(v, scale, zp);
                    let q = _mm_packs_epi32(
                        _mm256_castsi256_si128(q),
                        _mm256_extracti128_si256::<1>(q),
                    );
                    _mm_storel_epi64(p.cast(), _mm_packs_epi16(q, q));
                }
                Dest::F32(p) => {
                    if let Some((scale, zp)) = conv.out_q {
                        let q = quantize256(v, scale, i32::from(zp));
                        let dq = _mm256_mul_ps(
                            _mm256_sub_ps(_mm256_cvtepi32_ps(q), _mm256_set1_ps(f32::from(zp))),
                            _mm256_set1_ps(scale),
                        );
                        v = _mm256_blendv_ps(v, dq, _mm256_cmp_ps::<_CMP_ORD_Q>(v, v));
                    }
                    _mm256_storeu_ps(p, v);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The definition: exact integer sums, then one fused multiply-add per value.
    fn reference(
        conv: &Conv2d,
        x: &[i8],
        h: usize,
        w: usize,
        relu: bool,
        next: Option<(f32, i32)>,
    ) -> Vec<f32> {
        let (oh, ow) = conv.out_hw_dims(h, w);
        let taps = conv.k * conv.k;
        let lattice =
            |v: f32, scale: f32, zp: i32| ((v / scale).round() + zp as f32).clamp(-128.0, 127.0);
        (0..conv.oc * oh * ow)
            .map(|i| {
                let (o, oy, ox) = (i / (oh * ow), i / ow % oh, i % ow);
                let sum: i32 = (0..conv.ic * taps)
                    .map(|j| {
                        let (c, t) = (j / taps, j % taps);
                        let y = (oy * conv.stride + t / conv.k)
                            .checked_sub(conv.pad)
                            .filter(|&y| y < h);
                        let col = (ox * conv.stride + t % conv.k)
                            .checked_sub(conv.pad)
                            .filter(|&col| col < w);
                        let v = y
                            .zip(col)
                            .map_or(conv.act_zp, |(y, col)| x[(c * h + y) * w + col]);
                        i32::from(v) * i32::from(conv.q_w[o * conv.ic * taps + j])
                    })
                    .sum();
                let v = (sum as f32).mul_add(conv.out_scale[o], conv.eff_bias[o]);
                let v = if relu { v.max(0.0) } else { v };
                match (next, conv.out_q) {
                    (Some((scale, zp)), _) => lattice(v, scale, zp),
                    (None, Some((scale, zp))) => {
                        (lattice(v, scale, i32::from(zp)) - f32::from(zp)) * scale
                    }
                    (None, None) => v,
                }
            })
            .collect()
    }

    fn kernels() -> &'static [Simd] {
        if !has_avx2() {
            eprintln!("Skipping x86 kernel tests: AVX2 and FMA are required");
            return &[];
        }
        if simd() == Some(Simd::Vnni) {
            &[Simd::Vnni, Simd::Avx2]
        } else {
            &[Simd::Avx2]
        }
    }

    #[test]
    fn stride_three_uses_portable_weights() {
        let conv = Conv2d::quantized(16, 4, 1, 3, vec![1; 64], vec![1.0; 16], vec![0.0; 16]);
        assert!(conv.x86.is_none());
        assert_eq!(conv.weight.as_slice(), &[1.0; 64]);
    }

    #[test]
    fn quantized_tiles_match_scalar_round_and_clip() {
        let below = 0.5_f32.next_down();
        let bias = [
            below,
            -below,
            0.5,
            -0.5,
            1.5,
            -1.5,
            2_147_483_648.0,
            -2_147_483_648.0,
            f32::MAX,
            f32::MIN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            0.0,
            127.5,
            -128.5,
        ];
        let mut conv = Conv2d::quantized(16, 4, 1, 1, vec![0; 64], vec![1.0; 16], bias.to_vec())
            .with_input_quant(1.0, 0);
        for &simd in kernels() {
            let packed =
                Packed::for_simd(&conv.q_w, 16, 4, 1, conv.stride, simd).expect("supported shape");
            for zp in [0, -128, 127] {
                let mut got = [0i8; LANES];
                let dest = Dest::I8 {
                    p: got.as_mut_ptr(),
                    scale: 1.0,
                    zp,
                };
                unsafe { run(&conv, &packed, 1, 1, 1, &[0; 4], dest, false, 1) };
                let want = bias.map(|v| (v.round() + zp as f32).clamp(-128.0, 127.0) as i8);
                assert_eq!(got, want, "{simd:?} zp={zp}");
                conv.out_q = Some((1.0, zp as i8));
                let mut y = [0.0; LANES];
                let dest = Dest::F32(y.as_mut_ptr());
                unsafe { run(&conv, &packed, 1, 1, 1, &[0; 4], dest, false, 1) };
                let expected =
                    bias.map(|v| (v.round() + zp as f32).clamp(-128.0, 127.0) - zp as f32);
                assert_eq!(y.map(f32::to_bits), expected.map(f32::to_bits));
            }
        }
    }

    #[test]
    fn both_kernels_match_the_definition_for_every_shape() {
        let mut seed = 7u32;
        let mut random = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        let kernels = kernels();
        for (ic, oc, k, stride) in [(4, 16, 3, 1), (8, 32, 3, 2), (8, 32, 1, 2), (4, 16, 1, 1)] {
            for w in [1, 2, 5, 15, 16, 17, 31, 32, 33, 47, 50] {
                let h = 1 + w % 5;
                let weights: Vec<i8> = (0..oc * ic * k * k).map(|_| random() as i8).collect();
                let scales = (0..oc).map(|_| 0.001 + random() as f32 * 1e-10).collect();
                let bias = (0..oc).map(|_| random() as f32 * 1e-7 - 0.8).collect();
                let mut conv = Conv2d::quantized(oc, ic, k, stride, weights, scales, bias)
                    .with_input_quant(0.02, -7);
                // Extreme inputs next to extreme weights saturate an inexact kernel.
                let x: Vec<i8> = (0..2 * ic * h * w)
                    .map(|_| {
                        if random() % 3 == 0 {
                            127
                        } else {
                            random() as i8
                        }
                    })
                    .collect();
                for out_q in [None, Some((0.05, 3))] {
                    conv.out_q = out_q;
                    for (relu, next) in [(false, None), (true, None), (true, Some((0.03, -128)))] {
                        let want: Vec<f32> = x
                            .chunks(ic * h * w)
                            .flat_map(|x| reference(&conv, x, h, w, relu, next))
                            .collect();
                        for &simd in kernels {
                            for threads in [1, 3] {
                                let packed = Packed::for_simd(&conv.q_w, oc, ic, k, stride, simd)
                                    .expect("a shape the kernel takes");
                                let (mut f, mut q) =
                                    (vec![0f32; want.len()], vec![0i8; want.len()]);
                                let dest = match next {
                                    Some((scale, zp)) => Dest::I8 {
                                        p: q.as_mut_ptr(),
                                        scale,
                                        zp,
                                    },
                                    None => Dest::F32(f.as_mut_ptr()),
                                };
                                unsafe { run(&conv, &packed, 2, h, w, &x, dest, relu, threads) };
                                let got: Vec<f32> = if next.is_some() {
                                    q.iter().map(|&v| f32::from(v)).collect()
                                } else {
                                    f
                                };
                                assert_eq!(
                                    got, want,
                                    "{simd:?} ic{ic} oc{oc} k{k} s{stride} {h}x{w} relu {relu} {next:?} {out_q:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
