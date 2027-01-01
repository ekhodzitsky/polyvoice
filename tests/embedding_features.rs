//! Runtime-independent speaker embedding input and output contracts.
use polyvoice::embedder::normalize_embedding;
use polyvoice::features::{FbankError, FbankWorkspace, apply_cmvn_inplace};
use polyvoice::{EmbedderError, FbankConfig, FbankExtractor};

fn reference(fb: &FbankExtractor, pcm: &[f32]) -> Result<Vec<f32>, FbankError> {
    let mut padded = pcm.to_vec();
    padded.resize(pcm.len().max(fb.config.win_length), 0.0);
    let mut rows = fb.extract(&padded)?;
    apply_cmvn_inplace(&mut rows);
    Ok(rows.into_iter().flatten().collect())
}

fn compare(
    fb: &FbankExtractor,
    work: &mut FbankWorkspace,
    out: &mut Vec<f32>,
    pcm: &[f32],
) -> Result<(), FbankError> {
    let shape = fb.prepare_embedding_into(pcm, out, work)?;
    let cfg = fb.config;
    let frames = 1 + pcm.len().saturating_sub(cfg.win_length) / cfg.hop_length;
    assert_eq!(shape, [1, frames, cfg.n_mels]);
    let expected = reference(fb, pcm)?;
    assert_eq!(out.len(), expected.len());
    for (value, original) in out.iter().zip(expected) {
        assert_eq!(value.to_bits(), original.to_bits());
    }
    Ok(())
}

#[test]
fn reuse_across_geometry_changes_and_short_inputs() -> Result<(), FbankError> {
    let mut work = FbankWorkspace::default();
    let mut out = Vec::new();
    for (n_fft, win_length, hop_length, n_mels) in
        [(512, 400, 160, 80), (513, 321, 87, 41), (128, 64, 80, 20)]
    {
        let fb = FbankExtractor::try_new(FbankConfig {
            n_fft,
            win_length,
            hop_length,
            n_mels,
            ..Default::default()
        })?;
        let samples: Vec<_> = (0..16000).map(|i| (i as f32 * 0.2).sin()).collect();
        for n in [
            16000,
            win_length + hop_length,
            win_length,
            win_length - 1,
            1,
            0,
        ] {
            compare(&fb, &mut work, &mut out, &samples[..n])?;
            compare(&fb, &mut work, &mut out, &vec![0.0; n])?;
        }
        assert!(fb.extract(&[])?.is_empty());
    }
    Ok(())
}

#[test]
fn shared_extractor_has_independent_workspaces() -> Result<(), FbankError> {
    let fb = FbankExtractor::try_new(FbankConfig::default())?;
    let start = std::sync::Barrier::new(4);
    std::thread::scope(|scope| {
        for id in 0..4 {
            let (fb, start) = (&fb, &start);
            scope.spawn(move || {
                let mut work = FbankWorkspace::default();
                let mut out = Vec::new();
                start.wait();
                for len in [4000, 0, 1600, 399, 8000] {
                    let mut pcm = vec![0.0; len];
                    if !pcm.is_empty() {
                        pcm[60 + id * 31] = 0.75;
                    }
                    assert!(compare(fb, &mut work, &mut out, &pcm).is_ok());
                }
            });
        }
    });
    Ok(())
}

#[test]
fn output_validation_and_normalization() -> Result<(), EmbedderError> {
    let mut data = [3.0, 4.0];
    assert!(matches!(
        normalize_embedding(&mut data, 3),
        Err(EmbedderError::DimMismatch {
            expected: 3,
            actual: 2
        })
    ));
    assert_eq!(data, [3.0, 4.0]);
    normalize_embedding(&mut data, 2)?;
    assert_eq!(data, [0.6, 0.8]);
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
        let mut bad = [value, 1.0];
        normalize_embedding(&mut bad, 2)?;
        assert_eq!(bad, [0.0; 2]);
    }
    for value in [0.0, 1e-9, 1e-8] {
        let mut tiny = [value, 0.0];
        normalize_embedding(&mut tiny, 2)?;
        assert_eq!(tiny, [value, 0.0]);
    }
    Ok(())
}

#[test]
fn overlapping_frames_preserve_the_previous_pcm_sample() -> Result<(), FbankError> {
    let cfg = FbankConfig::default();
    let pcm: Vec<_> = (0..1600).map(|i| (i as f32 * 0.113).cos()).collect();
    let mut filtered = vec![pcm[0]];
    for pair in pcm.windows(2) {
        filtered.push(pair[1] - cfg.pre_emphasis * pair[0]);
    }
    let reference = FbankExtractor::try_new(FbankConfig {
        pre_emphasis: 0.0,
        ..cfg
    })?;
    let raw = FbankExtractor::try_new(cfg)?;
    assert_eq!(raw.extract(&pcm)?, reference.extract(&filtered)?);
    Ok(())
}
