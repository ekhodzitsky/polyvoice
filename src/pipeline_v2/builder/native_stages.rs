//! Native powerset and ResNet34 stage loader.

use super::{ConfigError, StagePair};
use crate::embedder::Embedder;
use crate::models::ModelRegistry;
use crate::pipeline_v2::config::PipelineConfig;
use crate::segmentation::PowersetNative;

pub(super) fn load_profile_stages(
    registry: &ModelRegistry,
    config: &PipelineConfig,
) -> Result<StagePair, ConfigError> {
    tracing::info!("native kernels: powerset_int8 + resnet34_int8");
    let segmenter_id = "powerset_int8";
    let path = registry
        .ensure(segmenter_id)
        .map_err(|e| ConfigError::load(segmenter_id, e))?;
    let segmenter = PowersetNative::from_onnx_path(&path)
        .map_err(|e| ConfigError::load(segmenter_id, e))?
        .with_binarization(config.experimental.binarization);

    let (embedder, embedder_id) = match config.experimental.embedder_model.as_deref() {
        Some(id) => load_native_embedder_override(registry, config, id)?,
        None => {
            let id = "resnet34_int8";
            let path = registry.ensure(id).map_err(|e| ConfigError::load(id, e))?;
            let model = crate::embedder::ResNet34Native::from_onnx_path(&path)
                .map_err(|e| ConfigError::load(id, e))?;
            (Box::new(model) as Box<dyn Embedder>, id)
        }
    };
    Ok(StagePair {
        segmenter: Box::new(segmenter),
        embedder,
        segmenter_id,
        embedder_id,
    })
}

fn load_native_embedder_override(
    registry: &ModelRegistry,
    config: &PipelineConfig,
    id: &str,
) -> Result<(Box<dyn Embedder>, &'static str), ConfigError> {
    let (model_id, dim): (&'static str, usize) = match id {
        "cam_pp_int8" => ("cam_pp_int8", 512),
        "cam_pp_fp32" => ("cam_pp_fp32", 512),
        other => {
            return Err(ConfigError::UnknownModel {
                model_id: other.to_string(),
            });
        }
    };
    #[cfg(feature = "backend-tract")]
    {
        tracing::info!("native powerset + tract embedder override {model_id} ({dim}-d)");
        let path = registry
            .ensure(model_id)
            .map_err(|e| ConfigError::load(model_id, e))?;
        let embedder = crate::embedder::CamPlusPlusExtractor::new(
            &path,
            dim,
            config.embedder_pool_size.max(1),
            config.execution_provider,
        )
        .map_err(|e| ConfigError::load(model_id, e))?;
        Ok((Box::new(embedder), model_id))
    }
    #[cfg(not(feature = "backend-tract"))]
    {
        let _ = (registry, config, dim);
        Err(ConfigError::Load {
            model_id,
            source: Box::new(std::io::Error::other(
                "CAM++ embedder override requires --features cli,backend-tract",
            )),
        })
    }
}
