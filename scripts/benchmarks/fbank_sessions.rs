//! Standalone comparison driver for a prebuilt polyvoice rlib.
//! Build with --cfg supplied to pass an already loaded Tract session.
use polyvoice::onnx::TractSession;
use polyvoice::{Embedder, FbankOnnxExtractor};
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn build(path: &Path) -> Result<FbankOnnxExtractor> {
    #[cfg(supplied)]
    {
        let session = TractSession::from_path(path, Some(1))?;
        Ok(FbankOnnxExtractor::from_runtimes(vec![session], 256)?)
    }
    #[cfg(not(supplied))]
    {
        use polyvoice::onnx::ExecutionProvider;
        Ok(FbankOnnxExtractor::new(
            path,
            256,
            1,
            ExecutionProvider::Cpu,
        )?)
    }
}

fn snapshot(model: &FbankOnnxExtractor, pcm: &[f32], path: &str) -> Result<()> {
    let mut bytes = Vec::new();
    let silence = vec![0.0; 16_000];
    for clip in [
        &pcm[..0],
        &pcm[..1],
        &pcm[..399],
        &pcm[..400],
        &silence,
        pcm,
    ] {
        for value in model.embed(clip)? {
            bytes.extend(value.to_le_bytes());
        }
    }
    Ok(std::fs::write(path, bytes)?)
}

#[inline(never)]
fn measured_embed(model: &FbankOnnxExtractor, pcm: &[f32]) -> Result<()> {
    black_box(model.embed(black_box(pcm))?);
    Ok(())
}

fn main() -> Result<()> {
    let pcm: Vec<_> = (0..16_000)
        .map(|i| (i as f32 * 0.114).sin() * 0.2)
        .collect();
    let start = Instant::now();
    let model = build(Path::new("models/wespeaker_resnet34.onnx"))?;
    let build_us = start.elapsed().as_micros();
    if let Some(path) = std::env::args().nth(1) {
        return snapshot(&model, &pcm, &path);
    }
    for _ in 0..3 {
        black_box(model.embed(&pcm)?);
    }
    let profile = std::env::var_os("PROFILE_ALLOC").is_some();
    let mut times = Vec::with_capacity(25);
    for _ in 0..if profile { 1 } else { 25 } {
        let start = Instant::now();
        measured_embed(&model, &pcm)?;
        times.push(start.elapsed().as_micros());
    }
    times.sort_unstable();
    println!(
        "{} {} {} {}",
        build_us,
        times[times.len() / 2],
        size_of::<FbankOnnxExtractor>(),
        size_of::<TractSession>()
    );
    if profile {
        std::io::stdin().read_line(&mut String::new())?;
    }
    Ok(())
}
