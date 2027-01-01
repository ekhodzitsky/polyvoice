//! Exact INT8 convolution for x86_64 (3x3 or 1x1, stride 1 or 2).
//!
//! Each input row is packed once, with four channels per 32-bit lane, and each
//! kernel tap reads that row at its own column offset. There is no im2col
//! panel. Activations are stored as `x + 128`, so the accumulators start at
//! `-128 * sum(w)`. AVX-512 VNNI and AVX2 give the same integers, with each
//! path retaining its previous floating-point rounding.

use crate::conv::Conv2d;
use std::arch::x86_64::*;
use std::cell::RefCell;

mod tiles;
use tiles::{tile_avx2, tile_vnni};
#[cfg(test)]
mod tests;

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
    shape: [usize; 4],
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

    pub(crate) fn supports(&self, conv: &Conv2d, h: usize, w: usize) -> bool {
        // Public dimensions may have changed since the weights were packed.
        if self.shape != [conv.oc, conv.ic, conv.k, conv.stride]
            || conv.pad != conv.k / 2
            || h == 0
            || w == 0
        {
            return false;
        }
        // Legacy VNNI uses scalar stores below one tile and for the
        // remainder of a stride-2 3x3 row. FMA can change QDQ ties there.
        let ow = w.div_ceil(conv.stride);
        self.simd == Simd::Avx2
            || (ow >= LANES && (conv.k != 3 || conv.stride != 2 || ow.is_multiple_of(LANES)))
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
        let w = pack_weights(q_w, oc, ic, taps, simd);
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
        Some(Self {
            simd,
            shape: [oc, ic, k, stride],
            w,
            start,
        })
    }
}

fn pack_weights(q_w: &[i8], oc: usize, ic: usize, taps: usize, simd: Simd) -> Vec<[i32; LANES]> {
    let pair = |a: i8, b: i8| (i32::from(b) << 16) | (i32::from(a) & 0xffff);
    let mut w =
        Vec::with_capacity(q_w.len() / (4 * LANES) * if simd == Simd::Avx2 { 2 } else { 1 });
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
    w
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
    assert!(xq.len() >= n * image && packed.shape == [conv.oc, conv.ic, conv.k, conv.stride]);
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
            unsafe { run_row(conv, packed, s, &buf, dest, relu, oy) };
        }
    });
}

fn load_tile(conv: &Conv2d, s: &Shape, buf: &[i32], oy: usize, ox: usize) -> Tile {
    let groups = conv.ic / 4;
    let row_len = groups * s.step * conv.stride;
    let top = oy * conv.stride;
    Tile {
        taps: std::array::from_fn(|t| {
            let (kh, kw) = (t / conv.k, t % conv.k);
            let parity = kw % conv.stride * groups * s.step;
            let offset =
                ((top + kh.min(conv.k - 1)) % 3) * row_len + parity + kw / conv.stride + ox;
            // Each tap reads LANES pixels in every group, including the padded last group.
            debug_assert!(offset + (groups - 1) * s.step + LANES <= buf.len());
            buf[offset..].as_ptr()
        }),
        n_taps: conv.k * conv.k,
        groups,
        step: s.step,
    }
}

unsafe fn run_row(
    conv: &Conv2d,
    packed: &Packed,
    s: &Shape,
    buf: &[i32],
    dest: Dest,
    relu: bool,
    oy: usize,
) {
    let block_len = packed.w.len() / packed.start.len();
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
            let tile = load_tile(conv, s, buf, oy, ox);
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
