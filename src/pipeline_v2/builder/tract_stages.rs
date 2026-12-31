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
