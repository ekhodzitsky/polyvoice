use super::*;

/// The old scalar and VNNI epilogues round differently.
fn reference(
    simd: Simd,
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
            let v = match simd {
                Simd::Vnni => (sum as f32).mul_add(conv.out_scale[o], conv.eff_bias[o]),
                Simd::Avx2 => sum as f32 * conv.out_scale[o] + conv.eff_bias[o],
            };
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
            let expected = bias.map(|v| (v.round() + zp as f32).clamp(-128.0, 127.0) - zp as f32);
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
                    for &simd in kernels {
                        check_tiles(&conv, &x, h, w, relu, next, simd);
                    }
                }
            }
        }
    }
}

#[test]
fn qdq_ties_match_previous_dispatch() {
    use crate::conv_i8::{force_i8, try_from_i8};
    use crate::tensor::Tensor;

    force_i8(true);
    for (k, stride) in [(1, 1), (1, 2), (3, 1), (3, 2)] {
        let mut filter = vec![0; 4 * k * k];
        filter[k * k / 2] = 1;
        let mut conv = Conv2d::quantized(
            16,
            4,
            k,
            stride,
            filter.repeat(16),
            vec![0.2; 16],
            vec![-0.5375; 16],
        )
        .with_input_quant(1.0, 0);
        conv.out_q = Some((0.125, 0));
        for w in [1, 15, 16, 17, 31, 32, 33, 50] {
            let x = vec![3; 4 * w];
            let (_, ow) = conv.out_hw_dims(1, w);
            let mut old = Tensor::zeros(1, 16, 1, ow);
            let mut new = old.clone();
            let packed = conv.x86.take();
            assert!(try_from_i8(&conv, &x, 1, 1, w, &mut old, false));
            conv.x86 = packed;
            assert!(try_from_i8(&conv, &x, 1, 1, w, &mut new, false));
            if w == 1 {
                assert_eq!(old.data, [0.125; 16]);
            }
            assert_eq!(old.data, new.data, "k{k} s{stride} w{w}");
        }
    }
    force_i8(false);
}

fn check_tiles(
    conv: &Conv2d,
    x: &[i8],
    h: usize,
    w: usize,
    relu: bool,
    next: Option<(f32, i32)>,
    simd: Simd,
) {
    let (ic, oc, k, stride, out_q) = (conv.ic, conv.oc, conv.k, conv.stride, conv.out_q);
    let want: Vec<f32> = x
        .chunks(ic * h * w)
        .flat_map(|x| reference(simd, conv, x, h, w, relu, next))
        .collect();

    for threads in [1, 3] {
        let packed =
            Packed::for_simd(&conv.q_w, oc, ic, k, stride, simd).expect("a shape the kernel takes");
        let (mut f, mut q) = (vec![0f32; want.len()], vec![0i8; want.len()]);
        let dest = match next {
            Some((scale, zp)) => Dest::I8 {
                p: q.as_mut_ptr(),
                scale,
                zp,
            },
            None => Dest::F32(f.as_mut_ptr()),
        };
        unsafe { run(conv, &packed, 2, h, w, x, dest, relu, threads) };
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

#[test]
fn vnni_dispatch_preserves_scalar_tails_and_rejects_stale_weights() {
    let mut conv = Conv2d::quantized(16, 4, 3, 2, vec![1; 576], vec![1.0; 16], vec![0.0; 16]);
    let packed = Packed::for_simd(&conv.q_w, 16, 4, 3, 2, Simd::Vnni).expect("supported shape");
    assert!(!packed.supports(&conv, 1, 30));
    assert!(packed.supports(&conv, 1, 31));
    assert!(packed.supports(&conv, 1, 32));
    assert!(!packed.supports(&conv, 1, 33));
    conv.stride = 1;
    assert!(!packed.supports(&conv, 1, 32));
}
