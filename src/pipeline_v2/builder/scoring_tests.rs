use super::*;

// --- AS-norm / domain-profile wiring ---

/// Write a `(rows, dim) <f4` NPY cohort file for the AS-norm tests.
fn write_test_cohort(dir: &std::path::Path, rows: &[Vec<f32>]) -> PathBuf {
    let cols = rows[0].len();
    let dict = format!(
        "{{'descr': '<f4', 'fortran_order': False, 'shape': ({}, {cols}), }}",
        rows.len()
    );
    let pad = (64 - (10 + dict.len() + 1) % 64) % 64;
    let header = format!("{dict}{}{}", " ".repeat(pad), "\n");
    let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
    bytes.extend_from_slice(&(header.len() as u16).to_le_bytes());
    bytes.extend_from_slice(header.as_bytes());
    for row in rows {
        for v in row {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    let path = dir.join("cohort.npy");
    std::fs::write(&path, &bytes).expect("write test cohort");
    path
}

#[test]
fn resolve_clusterer_kind_domain_profile_overrides_ahc_threshold() {
    use crate::clusterer::domain;

    let resolve = |clusterer: ClustererKind, domain: Option<crate::clusterer::DomainProfile>| {
        resolve_clusterer_kind(&PipelineConfig {
            clusterer,
            domain,
            ..PipelineConfig::default()
        })
    };
    let ahc = ClustererKind::Ahc { threshold: 0.5 };

    assert_eq!(
        resolve(ahc, Some(domain::AMI)),
        ClustererKind::Ahc {
            threshold: domain::AMI.ahc_threshold
        },
        "AMI profile replaces the configured threshold"
    );
    // Deterministic: same config, same resolution.
    assert_eq!(
        resolve(ahc, Some(domain::AMI)),
        resolve(ahc, Some(domain::AMI))
    );

    assert_eq!(
        resolve(ahc, Some(domain::VOXCONVERSE)),
        ClustererKind::Ahc {
            threshold: domain::VOXCONVERSE.ahc_threshold
        },
        "VoxConverse profile replaces the configured threshold too"
    );
    // The VoxConverse raw threshold IS the shipped CLI default.
    assert_eq!(
        domain::VOXCONVERSE.ahc_threshold,
        crate::types::DEFAULT_AHC_THRESHOLD
    );
    assert_eq!(
        resolve(ahc, Some(domain::CALLHOME)),
        ClustererKind::Ahc {
            threshold: domain::CALLHOME.ahc_threshold
        }
    );

    // No domain → configured threshold preserved.
    assert_eq!(
        resolve(ClustererKind::Ahc { threshold: 0.42 }, None),
        ClustererKind::Ahc { threshold: 0.42 }
    );

    // Non-AHC kinds are never rewritten by a domain profile.
    assert_eq!(
        resolve(ClustererKind::NmeSc, Some(domain::AMI)),
        ClustererKind::NmeSc
    );
}

#[test]
fn resolve_clusterer_kind_picks_z_threshold_when_as_norm_enabled() {
    use crate::clusterer::{AsNormConfig, CohortSource, domain};

    let mut config = PipelineConfig {
        clusterer: ClustererKind::Ahc { threshold: 0.5 },
        domain: Some(domain::VOXCONVERSE),
        as_norm: Some(AsNormConfig {
            top_n: 100,
            cohort: CohortSource::Path(std::path::PathBuf::from("unused")),
        }),
        ..PipelineConfig::default()
    };
    assert_eq!(
        resolve_clusterer_kind(&config),
        ClustererKind::Ahc {
            threshold: domain::VOXCONVERSE.as_norm_threshold.unwrap()
        },
        "AS-norm runs on z-scores, so the profile's z-threshold applies"
    );

    // A profile without a calibrated z-threshold keeps the configured value.
    config.domain = Some(domain::CALLHOME);
    assert_eq!(
        resolve_clusterer_kind(&config),
        ClustererKind::Ahc { threshold: 0.5 }
    );

    // Same domain without AS-norm resolves to the raw-cosine threshold.
    config.as_norm = None;
    config.domain = Some(domain::AMI);
    assert_eq!(
        resolve_clusterer_kind(&config),
        ClustererKind::Ahc {
            threshold: domain::AMI.ahc_threshold
        }
    );
}

/// Scene where raw cosine and AS-norm z-scores disagree decisively: two
/// tight pairs (within-pair cosine ≈ 0.98, cross-pair ≈ 0), with a cohort
/// anti-aligned with both groups so every cohort stat mean is negative.
/// Then z(within) ≫ z(cross) ≫ 1, so a z-scale threshold above 1 merges
/// nothing under raw cosine but splits the pairs under AS-norm.
fn as_norm_discriminating_scene() -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let embeddings = vec![
        vec![1.0, 0.1, 0.0, 0.0, 0.0],
        vec![1.0, -0.1, 0.0, 0.0, 0.0],
        vec![0.0, 0.0, 1.0, 0.1, 0.0],
        vec![0.0, 0.0, 1.0, -0.1, 0.0],
    ];
    // Cohort rows ≈ -0.7·(axis0 + axis2) with jitter on axis 4, orthogonal
    // to every embedding, so each embedding sees a tight cluster of
    // negative cohort scores (std driven by the jitter only).
    let cohort: Vec<Vec<f32>> = (0..12)
        .map(|k| {
            let o = 0.05 * (k as f32 - 5.5);
            vec![-0.7, 0.0, -0.7, 0.0, o]
        })
        .collect();
    (embeddings, cohort)
}

#[test]
fn build_profile_clusterer_wraps_ahc_with_as_norm_only_when_enabled() {
    use crate::clusterer::asnorm::AsNormScorer;
    use crate::clusterer::{AsNormCohort, AsNormConfig, CohortSource};

    let tmp = tempfile::TempDir::new().expect("temp dir");
    let registry = ModelRegistry::with_cache_dir(tmp.path()).expect("registry");
    let (embeddings, cohort_rows) = as_norm_discriminating_scene();
    let cohort_path = write_test_cohort(tmp.path(), &cohort_rows);

    // Derive the z-scale decision threshold from the scene itself, then
    // confirm it sits above every raw cosine in the scene.
    use crate::ahc::AhcScorer;
    let cohort = AsNormCohort::from_rows(cohort_rows).expect("uniform test cohort");
    let scorer = AsNormScorer::new(&cohort, &embeddings, 10);
    let z_within = scorer.score(&embeddings[0], 0, &embeddings[1], 1);
    let z_cross = scorer.score(&embeddings[0], 0, &embeddings[2], 2);
    assert!(
        z_within > z_cross + 1.0,
        "scene must separate on the z-scale: within={z_within} cross={z_cross}"
    );
    let threshold = (z_within + z_cross) / 2.0;
    assert!(
        threshold > 1.0,
        "threshold {threshold} must exceed every raw cosine for the contrast to bite"
    );

    // Disabled: plain fixed-threshold AHC — nothing reaches a >1 cosine
    // threshold, so every embedding stays its own cluster.
    let plain_cfg = PipelineConfig {
        clusterer: ClustererKind::Ahc { threshold },
        ..PipelineConfig::default()
    };
    let plain = build_profile_clusterer(&plain_cfg, &registry).expect("plain ahc");
    let plain_labels = plain.cluster(&embeddings).expect("cluster");
    assert_eq!(plain_labels, vec![0, 1, 2, 3], "raw cosine merges nothing");

    // Enabled: the same numeric threshold now sits between the within- and
    // cross-speaker z-scores, so the two pairs merge into two speakers.
    let as_norm_cfg = PipelineConfig {
        clusterer: ClustererKind::Ahc { threshold },
        as_norm: Some(AsNormConfig {
            top_n: 10,
            cohort: CohortSource::Path(cohort_path),
        }),
        ..PipelineConfig::default()
    };
    let wrapped = build_profile_clusterer(&as_norm_cfg, &registry).expect("as-norm ahc");
    let labels = wrapped.cluster(&embeddings).expect("cluster");
    assert_eq!(labels, vec![0, 0, 1, 1], "as-norm recovers the two pairs");
}

#[test]
fn load_as_norm_cohort_missing_model_id_guides_to_explicit_path() {
    let tmp = tempfile::TempDir::new().expect("temp dir");
    let manifest =
        Manifest::from_toml_str(r#"schema = "polyvoice-models-v2""#).expect("manifest parses");
    let registry = ModelRegistry::with_manifest(manifest, tmp.path()).expect("registry");
    let cfg = crate::clusterer::AsNormConfig {
        top_n: 10,
        cohort: crate::clusterer::CohortSource::ModelId(
            crate::clusterer::DEFAULT_ASNORM_COHORT_MODEL_ID.to_owned(),
        ),
    };
    // The env override would win over the empty manifest, so clear it under
    // the lock: a concurrent override test or the caller's shell must not
    // turn this offline failure into a success.
    let mut env = crate::test_env::lock();
    env.remove("POLYVOICE_ASNORM_COHORT");
    let err = load_as_norm_cohort(&cfg, &registry).expect_err("must fail offline");
    let msg = err.to_string();
    assert!(msg.contains("asnorm_cohort"), "{msg}");
    assert!(msg.contains("--cohort"), "{msg}");
}

#[test]
fn load_as_norm_cohort_env_override_wins_over_registry() {
    let tmp = tempfile::TempDir::new().expect("temp dir");
    let cohort_path = write_test_cohort(tmp.path(), &[vec![1.0, 0.0], vec![0.0, 1.0]]);
    let manifest =
        Manifest::from_toml_str(r#"schema = "polyvoice-models-v2""#).expect("manifest parses");
    let registry = ModelRegistry::with_manifest(manifest, tmp.path()).expect("registry");
    let cfg = crate::clusterer::AsNormConfig {
        top_n: 2,
        // A model id the manifest does not contain: only the env override
        // can make this load succeed.
        cohort: crate::clusterer::CohortSource::ModelId("absent_cohort".to_owned()),
    };
    let mut env = crate::test_env::lock();
    env.set("POLYVOICE_ASNORM_COHORT", &cohort_path);
    let cohort = load_as_norm_cohort(&cfg, &registry).expect("env override supplies the cohort");
    assert_eq!(cohort.rows().len(), 2);
}

#[test]
fn load_as_norm_cohort_bad_file_reports_load_error() {
    let tmp = tempfile::TempDir::new().expect("temp dir");
    let registry = ModelRegistry::with_cache_dir(tmp.path()).expect("registry");
    let cfg = crate::clusterer::AsNormConfig {
        top_n: 10,
        cohort: crate::clusterer::CohortSource::Path(tmp.path().join("missing.npy")),
    };
    let err = load_as_norm_cohort(&cfg, &registry).expect_err("missing file must fail");
    assert!(matches!(
        err,
        ConfigError::Load {
            model_id: "asnorm_cohort",
            ..
        }
    ));
}
