use super::*;
use crate::models::Manifest;
use crate::pipeline_v2::mocks::{
    MockClusterer, MockEmbedder, MockSegmenter, PassThroughResegmenter,
};
use std::path::PathBuf;

fn fresh() -> PipelineBuilder {
    PipelineBuilder::new()
}

fn repo_file(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(rel)
}

#[test]
fn execution_provider_setter_overrides_config() {
    let b = fresh().execution_provider(crate::pipeline_v2::ExecutionProvider::Cpu);
    assert_eq!(
        b.config.execution_provider,
        crate::pipeline_v2::ExecutionProvider::Cpu
    );
}

#[test]
fn builder_default_profile_balanced() {
    let b = fresh();
    assert_eq!(b.config.profile, Profile::Balanced);
}

#[test]
fn builder_profile_setter() {
    let b = fresh().profile(Profile::Mobile);
    assert_eq!(b.config.profile, Profile::Mobile);
}

fn with_config(mutate: impl FnOnce(&mut PipelineConfig)) -> PipelineBuilder {
    let mut cfg = PipelineConfig::default();
    mutate(&mut cfg);
    fresh().config(cfg)
}

fn assert_invalid(mutate: impl FnOnce(&mut PipelineConfig), field: &str) {
    let err = with_config(mutate).validate().unwrap_err();
    match err {
        ConfigError::InvalidSetting { field: got, detail } => {
            assert_eq!(got, field, "{detail}");
            assert!(!detail.is_empty());
        }
        other => panic!("expected InvalidSetting for {field}, got {other:?}"),
    }
}

#[test]
fn validate_rejects_non_finite_and_out_of_range_before_registry() {
    assert_invalid(|c| c.min_speech_secs = f32::NAN, "min_speech_secs");
    assert_invalid(|c| c.max_gap_secs = f32::INFINITY, "max_gap_secs");
    assert_invalid(|c| c.min_speech_secs = -0.1, "min_speech_secs");
    assert_invalid(|c| c.max_speakers = 0, "max_speakers");
    assert_invalid(|c| c.min_cluster_size = 0, "min_cluster_size");
    assert_invalid(|c| c.embedder_pool_size = 0, "embedder_pool_size");
    assert_invalid(|c| c.embed_window_secs = Some(0.0), "embed_window_secs");
    assert_invalid(
        |c| c.embed_window_secs = Some(f32::NAN),
        "embed_window_secs",
    );
    assert_invalid(
        |c| {
            c.clusterer = ClustererKind::Ahc {
                threshold: f32::NAN,
            }
        },
        "clusterer.threshold",
    );
    assert_invalid(
        |c| c.clusterer = ClustererKind::Ahc { threshold: 1.5 },
        "clusterer.threshold",
    );
    assert_invalid(
        |c| c.sample_rate = crate::SampleRate::new(8_000).expect("8 kHz is a valid SampleRate"),
        "sample_rate",
    );
    assert_invalid(
        |c| c.execution_provider = crate::pipeline_v2::ExecutionProvider::Cuda,
        "execution_provider",
    );
    assert_invalid(
        |c| {
            c.experimental.binarization = Some(crate::segmentation::BinarizationConfig {
                onset: f32::NAN,
                ..crate::segmentation::BinarizationConfig::default()
            })
        },
        "binarization.onset",
    );
    assert_invalid(
        |c| {
            c.as_norm = Some(crate::clusterer::AsNormConfig {
                top_n: 1,
                cohort: crate::clusterer::CohortSource::ModelId("unused".into()),
            })
        },
        "as_norm.top_n",
    );
}

#[test]
fn validate_accepts_documented_boundaries_without_loading_models() {
    // No registry: a numeric pass still stops at MissingRegistry, never Load.
    let err = with_config(|c| {
        c.min_speech_secs = 0.0;
        c.max_gap_secs = 0.0;
        c.max_speakers = 1;
        c.min_cluster_size = 1;
        c.embed_window_secs = Some(0.5);
        c.clusterer = ClustererKind::Ahc { threshold: -1.0 };
        c.execution_provider = crate::pipeline_v2::ExecutionProvider::Cpu;
    })
    .validate()
    .unwrap_err();
    assert!(matches!(err, ConfigError::MissingRegistry { .. }));

    let err = with_config(|c| {
        c.profile = Profile::Custom;
        c.sample_rate = crate::SampleRate::new(8_000).expect("8 kHz");
    })
    .validate()
    .unwrap_err();
    assert!(
        matches!(err, ConfigError::MissingCustomComponent { .. }),
        "custom may use a non-16 kHz rate; got {err:?}"
    );
}

#[test]
fn validate_mobile_without_registry_errors() {
    let err = fresh().profile(Profile::Mobile).validate().unwrap_err();
    assert!(matches!(
        err,
        ConfigError::MissingRegistry {
            profile: Profile::Mobile
        }
    ));
}

#[test]
fn validate_custom_without_components_errors() {
    let err = fresh().profile(Profile::Custom).validate().unwrap_err();
    match err {
        ConfigError::MissingCustomComponent { missing } => {
            assert!(missing.contains(&"segmenter"));
            assert!(missing.contains(&"embedder"));
            assert!(missing.contains(&"clusterer"));
        }
        other => panic!("unexpected error variant: {other:?}"),
    }
}

#[test]
fn validate_custom_with_full_components_succeeds() {
    let b = fresh()
        .profile(Profile::Custom)
        .with_segmenter(Box::new(MockSegmenter::default()))
        .with_embedder(Box::new(MockEmbedder::default()))
        .with_clusterer(Box::new(MockClusterer::default()));
    b.validate().expect("custom + 3 components must validate");
}

#[test]
fn validate_balanced_with_custom_segmenter_errors() {
    let b = fresh()
        .profile(Profile::Balanced)
        .with_segmenter(Box::new(MockSegmenter::default()));
    let err = b.validate().unwrap_err();
    assert!(matches!(
        err,
        ConfigError::CustomComponentInProfile {
            offending: "segmenter",
            ..
        }
    ));
}

#[test]
fn validate_custom_with_registry_errors() {
    let tmp = tempfile::TempDir::new().expect("temp dir");
    let registry = ModelRegistry::with_local_dir(tmp.path()).expect("local registry");
    let b = fresh()
        .profile(Profile::Custom)
        .with_segmenter(Box::new(MockSegmenter::default()))
        .with_embedder(Box::new(MockEmbedder::default()))
        .with_clusterer(Box::new(MockClusterer::default()))
        .with_models_from(registry);
    let err = b.validate().unwrap_err();
    assert!(matches!(err, ConfigError::RegistryInCustomProfile));
}

#[test]
fn embedder_pool_size_clamps_to_1() {
    let b = fresh().embedder_pool_size(0);
    assert_eq!(b.config.embedder_pool_size, 1);
}

#[test]
fn config_setter_replaces_config() {
    let cfg = PipelineConfig {
        max_speakers: 7,
        min_speech_secs: 0.5,
        ..PipelineConfig::default()
    };
    let b = fresh().config(cfg);
    assert_eq!(b.config.max_speakers, 7);
    assert!((b.config.min_speech_secs - 0.5).abs() < f32::EPSILON);
}

#[test]
fn resegment_overlap_setter() {
    let b = fresh().resegment_overlap(false);
    assert!(!b.config.resegment_overlap);
}

#[test]
fn max_speakers_setter() {
    let b = fresh().max_speakers(4);
    assert_eq!(b.config.max_speakers, 4);
}

#[test]
fn validate_fast_without_registry_errors() {
    let err = fresh().profile(Profile::Fast).validate().unwrap_err();
    assert!(matches!(
        err,
        ConfigError::MissingRegistry {
            profile: Profile::Fast
        }
    ));
}

#[test]
fn validate_balanced_with_custom_embedder_errors() {
    let b = fresh()
        .profile(Profile::Balanced)
        .with_embedder(Box::new(MockEmbedder::default()));
    let err = b.validate().unwrap_err();
    assert!(matches!(
        err,
        ConfigError::CustomComponentInProfile {
            profile: Profile::Balanced,
            offending: "embedder",
        }
    ));
}

#[test]
fn validate_balanced_with_custom_clusterer_errors() {
    let b = fresh()
        .profile(Profile::Balanced)
        .with_clusterer(Box::new(MockClusterer::default()));
    let err = b.validate().unwrap_err();
    assert!(matches!(
        err,
        ConfigError::CustomComponentInProfile {
            profile: Profile::Balanced,
            offending: "clusterer",
        }
    ));
}

#[test]
fn validate_custom_reports_only_missing_components() {
    let b = fresh()
        .profile(Profile::Custom)
        .with_segmenter(Box::new(MockSegmenter::default()));
    let err = b.validate().unwrap_err();
    match err {
        ConfigError::MissingCustomComponent { missing } => {
            assert_eq!(missing, vec!["embedder", "clusterer"]);
        }
        other => panic!("unexpected error variant: {other:?}"),
    }
}

#[test]
fn config_error_display_messages() {
    let missing = ConfigError::MissingRegistry {
        profile: Profile::Mobile,
    };
    assert_eq!(
        missing.to_string(),
        "profile Mobile requires .with_models_from() call"
    );

    let custom_in_profile = ConfigError::CustomComponentInProfile {
        profile: Profile::Balanced,
        offending: "embedder",
    };
    assert_eq!(
        custom_in_profile.to_string(),
        "profile Balanced cannot accept .with_embedder() — Custom only"
    );

    let registry_in_custom = ConfigError::RegistryInCustomProfile;
    assert_eq!(
        registry_in_custom.to_string(),
        "Custom profile cannot accept .with_models_from() — supply components individually"
    );

    let missing_custom = ConfigError::MissingCustomComponent {
        missing: vec!["embedder"],
    };
    assert_eq!(
        missing_custom.to_string(),
        "Custom profile missing required components: [\"embedder\"]"
    );

    let unknown = ConfigError::UnknownModel {
        model_id: "vbx".to_owned(),
    };
    assert_eq!(unknown.to_string(), "ONNX model not found in registry: vbx");

    let load = ConfigError::Load {
        model_id: "powerset",
        source: Box::new(std::io::Error::other("boom")),
    };
    assert_eq!(load.to_string(), "failed to load model powerset: boom");
    assert!(std::error::Error::source(&load).is_some());

    let registry = ConfigError::Registry(RegistryError::CustomProfileUnresolvable);
    assert!(
        registry
            .to_string()
            .starts_with("registry resolution failed:")
    );
}

#[test]
fn build_custom_with_mocks_succeeds() {
    let p = fresh()
        .profile(Profile::Custom)
        .with_segmenter(Box::new(MockSegmenter::default()))
        .with_embedder(Box::new(MockEmbedder::default()))
        .with_clusterer(Box::new(MockClusterer::default()))
        .build()
        .expect("custom profile with all components builds");
    assert_eq!(p.config().profile, Profile::Custom);
}

#[test]
fn build_custom_propagates_optional_setters() {
    let p = fresh()
        .profile(Profile::Custom)
        .with_segmenter(Box::new(MockSegmenter::default()))
        .with_embedder(Box::new(MockEmbedder::default()))
        .with_clusterer(Box::new(MockClusterer::default()))
        .with_resegmenter(Box::new(PassThroughResegmenter))
        .resegment_overlap(false)
        .max_speakers(3)
        .embedder_pool_size(2)
        .build()
        .expect("custom build with explicit resegmenter");
    assert!(!p.config().resegment_overlap);
    assert_eq!(p.config().max_speakers, 3);
    assert_eq!(p.config().embedder_pool_size, 2);
}

#[test]
fn build_balanced_without_registry_errors() {
    let err = fresh()
        .profile(Profile::Balanced)
        .build()
        .err()
        .expect("build without registry must fail");
    assert!(matches!(
        err,
        ConfigError::MissingRegistry {
            profile: Profile::Balanced
        }
    ));
}

#[path = "builder/registry_tests.rs"]
mod registry_tests;
#[path = "builder/scoring_tests.rs"]
mod scoring_tests;
