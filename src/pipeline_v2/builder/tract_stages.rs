//! Load the Tract-compatible powerset and ResNet34 graphs.

use super::{ConfigError, StagePair};
use crate::embedder::ResNet34Adapter;
use crate::models::ModelRegistry;
use crate::pipeline_v2::config::PipelineConfig;
use crate::segmentation::{PowersetConfig, PowersetSegmenter};

pub(super) fn load_profile_stages(
    registry: &ModelRegistry,
    config: &PipelineConfig,
) -> Result<StagePair, ConfigError> {
    let segmenter_id = "powerset_fp32_tract";
    let embedder_id = "wespeaker_resnet34";
    // Preserve profile errors before any I/O. The profile's INT8 pair stays
    // in the manifest; only the two Tract graphs are opened below.
    registry.checked_profile(config.profile)?;
    registry.require_signature_for(segmenter_id)?;
    registry.require_signature_for(embedder_id)?;
    let ep = config.execution_provider;
    let pool = config.embedder_pool_size;
    let mut seg_cfg = PowersetConfig::default();
    seg_cfg.aggregation.binarization = config.experimental.binarization;
    seg_cfg.pool_size = pool;
    tracing::info!("tract backend: loading powerset_fp32_tract (shipping powerset unsupported)");
    let path = registry
        .ensure(segmenter_id)
        .map_err(|e| ConfigError::load(segmenter_id, e))?;
    let segmenter = PowersetSegmenter::with_config(&path, seg_cfg, ep)
        .map_err(|e| ConfigError::load(segmenter_id, e))?;

    tracing::info!("tract backend: loading FP32 wespeaker_resnet34 (INT8 unsafe under tract)");
    let path = registry
        .ensure(embedder_id)
        .map_err(|e| ConfigError::load(embedder_id, e))?;
    let embedder =
        ResNet34Adapter::new(&path, pool, ep).map_err(|e| ConfigError::load(embedder_id, e))?;
    Ok(StagePair {
        segmenter: Box::new(segmenter),
        embedder: Box::new(embedder),
        segmenter_id,
        embedder_id,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{RegistryError, default_manifest};

    #[test]
    fn unsigned_profile_or_tract_entries_fail_before_file_access() {
        let dir = tempfile::tempdir().expect("empty cache");
        for id in [
            "powerset_int8",
            "resnet34_int8",
            "powerset_fp32_tract",
            "wespeaker_resnet34",
        ] {
            let mut manifest = default_manifest();
            manifest
                .models
                .get_mut(id)
                .expect("bundled model")
                .signature = None;
            let registry = ModelRegistry::with_manifest(manifest, dir.path())
                .expect("test manifest")
                .with_require_signatures(true);
            let err = load_profile_stages(&registry, &PipelineConfig::default())
                .err()
                .expect("unsigned model must be rejected");
            assert!(
                matches!(
                    &err,
                    ConfigError::Registry(RegistryError::UnsignedModel { model_id }) if model_id == id
                ),
                "{id}: {err:?}"
            );
        }
    }

    #[test]
    fn valid_profile_loads_only_tract_files() {
        let dir = tempfile::tempdir().expect("empty cache");
        let registry = ModelRegistry::with_local_dir(dir.path())
            .expect("local registry")
            .with_require_signatures(true);
        let err = load_profile_stages(&registry, &PipelineConfig::default())
            .err()
            .expect("no models on disk");
        let ConfigError::Load { source, .. } = err else {
            panic!("expected missing FP32 model, got {err:?}");
        };
        assert!(matches!(
            source.downcast_ref::<RegistryError>(),
            Some(RegistryError::OfflineMissing { model_id }) if model_id == "powerset_fp32_tract"
        ));
    }
}
