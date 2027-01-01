use super::*;

#[test]
fn pipeline_run_errors_use_ffi_codes() {
    use polyvoice::models::RegistryError;
    use polyvoice::pipeline_v2::{ConfigError, PipelineError};
    let cases = [
        (
            PipelineError::UnsupportedSampleRate { actual: 8000 },
            ERR_INVALID_ARG,
        ),
        (
            PipelineError::AudioTooLong {
                actual_samples: 9,
                max_samples: 8,
            },
            ERR_AUDIO_TOO_LONG,
        ),
        (
            PipelineError::Registry(RegistryError::ModelNotFound {
                model_id: "x".into(),
            }),
            ERR_REGISTRY,
        ),
        (
            PipelineError::Config(ConfigError::RegistryInCustomProfile),
            ERR_INFERENCE,
        ),
    ];
    for (error, code) in cases {
        let data = map_pipeline_run_error(error, Some("canonical"))
            .data
            .expect("data");
        assert_eq!(data["code"], code);
    }
}

#[test]
fn real_overlong_wav_uses_duration_code_only_in_canonical_mode() {
    use std::io::Write;
    // Sparse mono PCM16 WAV, one sample beyond one hour.
    let mut file = tempfile::NamedTempFile::new().unwrap();
    let size = (16_000u32 * 3600 + 1) * 2;
    file.write_all(b"RIFF").unwrap();
    file.write_all(&(36 + size).to_le_bytes()).unwrap();
    file.write_all(b"WAVEfmt ").unwrap();
    file.write_all(&16u32.to_le_bytes()).unwrap();
    file.write_all(&[1, 0, 1, 0]).unwrap();
    file.write_all(&16_000u32.to_le_bytes()).unwrap();
    file.write_all(&32_000u32.to_le_bytes()).unwrap();
    file.write_all(&[2, 0, 16, 0]).unwrap();
    file.write_all(b"data").unwrap();
    file.write_all(&size.to_le_bytes()).unwrap();
    file.as_file().set_len(u64::from(size) + 44).unwrap();
    assert!(matches!(
        read_wav(file.path()),
        Err(polyvoice::wav::WavError::DurationTooLong { .. })
    ));
    for (verbosity, expected) in [(None, 1), (Some("detailed"), 1), (Some(CANONICAL), 3)] {
        let error = read_input(file.path(), verbosity).unwrap_err();
        assert_eq!(error.code.0, -32602);
        assert_eq!(error.data.unwrap()["code"], expected);
    }
}

#[test]
fn registry_errors_are_distinct_from_model_load_errors_in_canonical_mode() {
    use polyvoice::models::RegistryError;
    use polyvoice::pipeline_v2::ConfigError;
    for (verbosity, expected) in [(None, 10), (Some("detailed"), 10), (Some(CANONICAL), 30)] {
        let direct = map_profile_error(RegistryError::CustomProfileUnresolvable, verbosity);
        assert_eq!(direct.data.unwrap()["code"], expected);
        let missing = RegistryError::ModelNotFound {
            model_id: "test".into(),
        };
        let nested = anyhow::Error::new(ConfigError::Registry(missing)).context("build");
        let error = map_model_error(nested, verbosity);
        assert_eq!(error.data.unwrap()["code"], expected);
        let model = map_model_error(anyhow::anyhow!("bad model"), verbosity);
        assert_eq!(model.data.unwrap()["code"], 10);
    }
}
