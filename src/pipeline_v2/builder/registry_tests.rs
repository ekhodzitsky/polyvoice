use super::*;

#[cfg(all(feature = "segmenter-native", feature = "embedder-native"))]
#[test]
fn build_native_unknown_embedder_model_errors() {
    let models = repo_file("models");
    let cache = if models.join("int8/powerset_int8.onnx").is_file() {
        models.join("int8")
    } else {
        models.clone()
    };
    if !cache.join("powerset_int8.onnx").is_file() || !cache.join("resnet34_int8.onnx").is_file() {
        eprintln!("skip: INT8 powerset/resnet missing under models/int8");
        return;
    }
    let registry = ModelRegistry::with_cache_dir(&cache).expect("registry");
    let mut cfg = crate::pipeline_v2::PipelineConfig::default();
    cfg.experimental.embedder_model = Some("not_a_real_embedder".into());
    let err = fresh()
        .config(cfg)
        .with_models_from(registry)
        .build()
        .err()
        .expect("unknown embedder id must fail");
    match err {
        ConfigError::UnknownModel { model_id } => {
            assert_eq!(model_id, "not_a_real_embedder");
        }
        other => panic!("expected UnknownModel, got {other:?}"),
    }
}

#[cfg(all(feature = "segmenter-native", feature = "embedder-native"))]
#[test]
fn build_native_with_local_models_succeeds() {
    let models = repo_file("models");
    let cache = if models.join("int8/powerset_int8.onnx").is_file() {
        models.join("int8")
    } else {
        models.clone()
    };
    if !cache.join("powerset_int8.onnx").is_file() || !cache.join("resnet34_int8.onnx").is_file() {
        eprintln!("skip: INT8 powerset/resnet missing under models/int8");
        return;
    }
    let registry = ModelRegistry::with_cache_dir(&cache).expect("registry");
    let p = fresh()
        .config(PipelineConfig {
            vbx_plda_dir: Some(repo_file("fixtures/vbx-plda")),
            ..PipelineConfig::default()
        })
        .with_models_from(registry)
        .build()
        .expect("native kernels build from local INT8 models");
    assert_eq!(p.config().profile, Profile::Balanced);
}

#[cfg(all(feature = "segmenter-native", feature = "embedder-native"))]
#[test]
fn native_pipeline_runs_short_sine() {
    let models = repo_file("models");
    let cache = if models.join("int8/powerset_int8.onnx").is_file() {
        models.join("int8")
    } else {
        models.clone()
    };
    if !cache.join("powerset_int8.onnx").is_file() || !cache.join("resnet34_int8.onnx").is_file() {
        eprintln!("skip: INT8 models missing");
        return;
    }
    let registry = ModelRegistry::with_cache_dir(&cache).expect("registry");
    let p = fresh()
        .config(PipelineConfig {
            vbx_plda_dir: Some(repo_file("fixtures/vbx-plda")),
            ..PipelineConfig::default()
        })
        .with_models_from(registry)
        .build()
        .expect("build");
    let n = 32_000usize;
    let pcm: Vec<f32> = (0..n)
        .map(|i| 0.2 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 16_000.0).sin())
        .collect();
    let sr = crate::types::SampleRate::new(16_000).expect("sr");
    let result = p.run(&pcm, sr).expect("native pipeline run");
    eprintln!(
        "native run: turns={} speakers={}",
        result.turns.len(),
        result.num_speakers
    );
}

#[test]
fn build_manifest_without_profile_reports_registry_error() {
    let tmp = tempfile::TempDir::new().expect("temp dir");
    // A manifest with no [profiles.balanced] entry: profile resolution
    // fails before any model file is consulted.
    let manifest = Manifest::from_toml_str(
        r#"
        schema = "polyvoice-models-v2"
        [models.local_powerset]
        url      = "https://example.invalid/powerset_fp32.onnx"
        sha256   = "220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079"
        size     = 5992913
        filename = "powerset_fp32.onnx"
        "#,
    )
    .expect("manifest parses");
    let registry = ModelRegistry::with_manifest(manifest, tmp.path()).expect("registry");
    let err = fresh()
        .profile(Profile::Balanced)
        .with_models_from(registry)
        .build()
        .err()
        .expect("build must fail");
    if cfg!(all(
        feature = "segmenter-native",
        feature = "embedder-native"
    )) {
        // Native loading still takes precedence when both engines are enabled.
        let ConfigError::Load { source, .. } = &err else {
            panic!("expected stage-load failure, got {err:?}");
        };
        assert!(matches!(
            source.downcast_ref::<RegistryError>(),
            Some(RegistryError::ModelNotFound { model_id }) if model_id == "powerset_int8"
        ));
    } else {
        assert!(matches!(
            err,
            ConfigError::Registry(RegistryError::ProfileNotFound { profile }) if profile == "balanced"
        ));
    }
}

fn profile_artifacts() -> Option<(PathBuf, &'static str, PathBuf)> {
    let (models, segmenter, embedder) = if cfg!(all(
        feature = "segmenter-native",
        feature = "embedder-native"
    )) {
        (repo_file("models/int8"), "powerset_int8", "resnet34_int8")
    } else {
        (
            repo_file("models"),
            "powerset_fp32_tract",
            "wespeaker_resnet34",
        )
    };
    let plda = repo_file("fixtures/vbx-plda");
    if !models.join(format!("{segmenter}.onnx")).is_file()
        || !models.join(format!("{embedder}.onnx")).is_file()
        || !plda.join("plda_transform.npy").is_file()
    {
        eprintln!("skip: local {segmenter}, {embedder} or PLDA fixture missing");
        return None;
    }
    Some((models, segmenter, plda))
}

#[test]
fn local_dir_and_registry_agree_on_the_same_artifacts() {
    let Some((models, segmenter, plda)) = profile_artifacts() else {
        return;
    };
    let local = ModelRegistry::with_local_dir(&models).expect("local dir");
    assert!(!local.allows_download());
    let cache = ModelRegistry::with_cache_dir(&models).expect("cache dir");
    let lp = local.ensure(segmenter).expect("local powerset");
    let cp = cache.ensure(segmenter).expect("cache powerset");
    assert_eq!(lp, cp);
    let cfg = PipelineConfig {
        vbx_plda_dir: Some(plda),
        // One embedder session: the pool must not reorder reductions.
        embedder_pool_size: 1,
        ..PipelineConfig::default()
    };
    let run = |registry: ModelRegistry| {
        let pipeline = fresh()
            .config(cfg.clone())
            .with_models_from(registry)
            .build()
            .expect("pipeline from verified local artifacts");
        let sr = crate::SampleRate::new(16_000).expect("16 kHz");
        let samples: Vec<f32> = (0..16_000).map(|i| (i as f32 * 0.05).sin() * 0.2).collect();
        pipeline.run(&samples, sr).expect("run")
    };
    let turns = |r: &crate::DiarizationResult| {
        r.turns
            .iter()
            .map(|t| (t.speaker.0, t.time.start, t.time.end))
            .collect::<Vec<_>>()
    };
    let local_again = ModelRegistry::with_local_dir(&models).expect("local dir");
    let a = run(local);
    let a2 = run(local_again);
    assert_eq!(turns(&a), turns(&a2), "local path must be deterministic");
    let b = run(cache);
    assert_eq!(turns(&a), turns(&b));
}
