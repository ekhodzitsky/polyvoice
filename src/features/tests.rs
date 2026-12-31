use super::*;

#[test]
#[cfg_attr(miri, ignore)]
fn test_fbank_shape() {
    let config = FbankConfig::default();
    let samples = vec![0.0f32; 16000 * 2]; // 2 seconds
    let extractor = FbankExtractor::new(config);
    let fb = extractor.extract(&samples).unwrap();
    assert!(!fb.is_empty());
    assert!(fb.iter().all(|f| f.len() == config.n_mels));
}

#[test]
fn test_fbank_short_audio() {
    let config = FbankConfig::default();
    let samples = vec![0.0f32; 100]; // less than win_length
    let extractor = FbankExtractor::new(config);
    let fb = extractor.extract(&samples).unwrap();
    assert!(fb.is_empty());
}

#[test]
fn test_pre_emphasis() {
    let samples = vec![1.0f32, 2.0, 3.0];
    let mut pre = [0.0; 3];
    pre_emphasis(&samples, 0, 0.97, &mut pre);
    assert!((pre[1] - (2.0 - 0.97 * 1.0)).abs() < 1e-5);
}

#[test]
fn test_hamming_window_sum() {
    let w = hamming_window(400);
    let sum: f32 = w.iter().sum();
    // Hamming window sum is approximately 200 (half of length * 0.5 average? No, average ~0.5)
    assert!(sum > 150.0 && sum < 250.0);
}

#[test]
fn test_apply_cmvn() {
    let frames = vec![
        vec![1.0, 2.0, 3.0],
        vec![3.0, 4.0, 5.0],
        vec![5.0, 6.0, 7.0],
    ];
    let normalized = apply_cmvn(&frames);
    assert_eq!(normalized.len(), 3);
    assert!((normalized[0][0] - (-2.0)).abs() < 1e-5);
    assert!((normalized[1][0] - 0.0).abs() < 1e-5);
    assert!((normalized[2][0] - 2.0).abs() < 1e-5);
}

#[test]
fn test_apply_cmvn_empty() {
    let frames: Vec<Vec<f32>> = vec![];
    let normalized = apply_cmvn(&frames);
    assert!(normalized.is_empty());
}

#[test]
fn apply_cmvn_inplace_matches_allocating() {
    let frames = vec![vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]];
    let want = apply_cmvn(&frames);
    assert_eq!(want, [[-2.0, -2.0], [0.0, 0.0], [2.0, 2.0]]);
    let mut got = frames;
    apply_cmvn_inplace(&mut got);
    for (a, b) in got.iter().zip(want.iter()) {
        for (x, y) in a.iter().zip(b.iter()) {
            assert!((x - y).abs() < 1e-6);
        }
    }
}

#[test]
#[should_panic(expected = "FbankConfig::hop_length must be > 0")]
fn fbank_extractor_rejects_zero_hop_length() {
    let config = FbankConfig {
        hop_length: 0,
        ..Default::default()
    };
    let _ = FbankExtractor::new(config);
}

#[test]
#[should_panic(expected = "FbankConfig::win_length (500) must be <= n_fft (400)")]
fn fbank_extractor_rejects_win_longer_than_n_fft() {
    let config = FbankConfig {
        n_fft: 400,
        win_length: 500,
        ..Default::default()
    };
    let _ = FbankExtractor::new(config);
}

#[test]
fn fbank_config_validate_accepts_default() {
    assert!(FbankConfig::default().validate().is_ok());
}

#[test]
fn fbank_config_validate_reports_first_violation() {
    let config = FbankConfig {
        hop_length: 0,
        n_mels: 0,
        ..Default::default()
    };
    let err = config.validate().unwrap_err();
    match err {
        FbankError::InvalidConfig(detail) => {
            assert!(
                detail.contains("hop_length"),
                "first violation is hop_length, got: {detail}"
            );
        }
        other => panic!("expected InvalidConfig, got {other:?}"),
    }
}

#[test]
fn fbank_extractor_try_new_rejects_invalid_config() {
    let config = FbankConfig {
        sample_rate: 0,
        ..Default::default()
    };
    match FbankExtractor::try_new(config) {
        Ok(_) => panic!("expected Err for sample_rate == 0"),
        Err(e) => assert!(matches!(e, FbankError::InvalidConfig(_))),
    }
    assert!(FbankExtractor::try_new(FbankConfig::default()).is_ok());
}

#[test]
fn fbank_config_validate_rejects_each_field() {
    let cases: Vec<FbankConfig> = vec![
        FbankConfig {
            n_fft: 0,
            ..Default::default()
        },
        FbankConfig {
            win_length: 0,
            ..Default::default()
        },
        FbankConfig {
            n_mels: 0,
            ..Default::default()
        },
        FbankConfig {
            f_min: f32::NAN,
            ..Default::default()
        },
        FbankConfig {
            f_min: -1.0,
            ..Default::default()
        },
        FbankConfig {
            f_max: f32::NAN,
            ..Default::default()
        },
        FbankConfig {
            f_min: 100.0,
            f_max: 100.0,
            ..Default::default()
        },
        FbankConfig {
            f_min: 200.0,
            f_max: 100.0,
            ..Default::default()
        },
    ];
    for c in cases {
        assert!(
            matches!(c.validate(), Err(FbankError::InvalidConfig(_))),
            "expected InvalidConfig for {c:?}"
        );
    }
}

#[test]
fn fbank_error_display_messages() {
    assert_eq!(
        FbankError::Fft("boom".into()).to_string(),
        "fft failed: boom"
    );
    assert_eq!(
        FbankError::Shape("bad".into()).to_string(),
        "invalid shape: bad"
    );
    assert_eq!(
        FbankError::InvalidConfig("nope".into()).to_string(),
        "invalid fbank config: nope"
    );
}

#[test]
fn test_pre_emphasis_empty() {
    let mut empty = [];
    pre_emphasis(&[], 0, 0.97, &mut empty);
    assert!(empty.is_empty());
}

#[test]
fn extract_frame_count_matches_hop() {
    let config = FbankConfig::default();
    let extractor = FbankExtractor::new(config);
    let samples = vec![0.01f32; 800];
    let frames = extractor.extract(&samples).unwrap();
    assert_eq!(
        frames.len(),
        1 + (800 - config.win_length) / config.hop_length
    );
    assert!(frames.iter().all(|f| f.len() == config.n_mels));
    let one = extractor.extract(&samples[..config.win_length]).unwrap();
    assert_eq!(one.len(), 1);
}

#[test]
#[cfg_attr(miri, ignore)]
fn fbank_extract_sine_yields_finite_frames() {
    let config = FbankConfig::default();
    let extractor = FbankExtractor::new(config);
    let sr = config.sample_rate as f32;
    let samples: Vec<f32> = (0..16000)
        .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr).sin() * 0.5)
        .collect();
    let fb = extractor.extract(&samples).unwrap();
    assert_eq!(
        fb.len(),
        1 + (16000 - config.win_length) / config.hop_length
    );
    assert!(fb.iter().all(|frame| frame.iter().all(|v| v.is_finite())));
}
