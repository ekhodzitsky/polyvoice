use super::*;
use crate::conv_i8::{pack_i8_avx512, quantize_avx512};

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
pub(super) unsafe fn tile_vnni(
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
            Dest::I8 { p, scale, zp } => _mm_storeu_si128(
                p.cast(),
                pack_i8_avx512(quantize_avx512(
                    _mm512_div_ps(v, _mm512_set1_ps(scale)),
                    zp as f32,
                )),
            ),
            Dest::F32(p) => {
                if let Some((scale, zp)) = conv.out_q {
                    let z = f32::from(zp);
                    let scale = _mm512_set1_ps(scale);
                    let q = quantize_avx512(_mm512_div_ps(v, scale), z);
                    v = _mm512_mul_ps(_mm512_sub_ps(q, _mm512_set1_ps(z)), scale);
                }
                _mm512_storeu_ps(p, v);
            }
        }
    }
}

/// `i16` pairs keep every sum inside `i32`. `VPMADDUBSW` would saturate.
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn tile_avx2(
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
        // Match write_out_sl, including halfway cases before requantization.
        let mut v = _mm256_add_ps(
            _mm256_mul_ps(_mm256_cvtepi32_ps(a), _mm256_set1_ps(conv.out_scale[o])),
            _mm256_set1_ps(conv.eff_bias[o]),
        );
        if relu {
            v = _mm256_max_ps(_mm256_setzero_ps(), v);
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
