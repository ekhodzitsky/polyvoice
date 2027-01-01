//! Compare row-based extraction with fresh and reused contiguous buffers.
use polyvoice::{FbankConfig, FbankExtractor};
use std::hint::black_box;
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[cfg(legacy)]
#[derive(Default)]
struct Buffers;

#[cfg(not(legacy))]
#[derive(Default)]
struct Buffers {
    scratch: polyvoice::features::FbankWorkspace,
    flat: Vec<f32>,
}

#[cfg(legacy)]
fn prepare(fb: &FbankExtractor, samples: &[f32], _: &mut Buffers) -> Result<Vec<f32>> {
    let padded;
    let audio = if samples.len() < fb.config.win_length {
        padded = {
            let mut pcm = vec![0.0; fb.config.win_length];
            pcm[..samples.len()].copy_from_slice(samples);
            pcm
        };
        &padded
    } else {
        samples
    };
    let mut frames = fb.extract(audio)?;
    polyvoice::features::apply_cmvn_inplace(&mut frames);
    Ok(frames.into_iter().flatten().collect())
}

#[cfg(not(legacy))]
fn prepare<'a>(fb: &FbankExtractor, samples: &[f32], out: &'a mut Buffers) -> Result<&'a [f32]> {
    let [batch, frames, bins] =
        fb.prepare_embedding_into(samples, &mut out.flat, &mut out.scratch)?;
    assert_eq!(batch, 1);
    assert_eq!(frames * bins, out.flat.len());
    Ok(&out.flat)
}

fn snapshot(path: &str, pcm: &[f32]) -> Result<()> {
    let mut bytes = Vec::new();
    let mut work = Buffers::default();
    for (n_fft, win_length, hop_length, n_mels) in [
        (512, 400, 160, 80),
        (513, 321, 87, 41),
        (1024, 800, 240, 64),
    ] {
        let fb = FbankExtractor::try_new(FbankConfig {
            n_fft,
            win_length,
            hop_length,
            n_mels,
            ..Default::default()
        })?;
        for len in [
            0,
            1,
            win_length - 1,
            win_length,
            win_length + hop_length,
            16000,
            32001,
        ] {
            for input in [&pcm[..len], &vec![0.0; len]] {
                for &value in prepare(&fb, input, &mut work)?.iter() {
                    bytes.extend(value.to_le_bytes());
                }
            }
        }
    }
    Ok(std::fs::write(path, bytes)?)
}

#[inline(never)]
fn measured_embed(
    fb: &FbankExtractor,
    pcm: &[f32],
    out: &mut Buffers,
    profile: bool,
) -> Result<Vec<u8>> {
    #[cfg(fresh)]
    let mut temp = Buffers::default();
    #[cfg(fresh)]
    let out = {
        let _ = out;
        &mut temp
    };
    black_box(prepare(fb, black_box(pcm), out)?);
    // Keep one marker live during profiling, even for allocation-free calls.
    Ok(if profile {
        vec![42; black_box(137)]
    } else {
        Vec::new()
    })
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let len = args.next().unwrap_or("16000".into()).parse::<usize>()?;
    let pcm: Vec<_> = (0..len).map(|i| (i as f32 * 0.114).sin() * 0.2).collect();
    if let Some(path) = args.next() {
        if len < 32001 {
            return Err("snapshot input must have at least 32001 samples".into());
        }
        return snapshot(&path, &pcm);
    }
    let fb = FbankExtractor::try_new(FbankConfig::default())?;
    let mut out = Buffers::default();
    black_box(prepare(&fb, &pcm, &mut out)?);
    let profile = std::env::var_os("PROFILE_ALLOC").is_some();
    let count = if profile {
        1
    } else {
        (8_000_000 / len.max(400)).max(5)
    };
    let mut marker = Vec::new();
    let start = Instant::now();
    for _ in 0..count {
        marker = measured_embed(&fb, &pcm, &mut out, profile)?;
    }
    println!("{}", start.elapsed().as_nanos() / count as u128);
    if profile {
        std::io::stdin().read_line(&mut String::new())?;
        black_box(marker);
    }
    Ok(())
}
