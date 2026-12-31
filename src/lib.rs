#![cfg_attr(not(test), deny(clippy::unwrap_used))]
#![cfg_attr(not(test), deny(clippy::expect_used))]
#![cfg_attr(not(test), deny(clippy::panic))]
#![deny(unsafe_op_in_unsafe_fn)]

//! # polyvoice
//!
//! Speaker diarization library for Rust — online (streaming) and offline
//! (file-based), ecosystem-agnostic. Default features are empty so
//! BYO-embedder consumers can use [`pipeline::LegacyPipeline`] /
//! `StreamingPipeline` / `EnergyVad` without linking an inference runtime.
//! The product path is hand-written INT8 kernels (`pipeline-native` / `cli`);
//! there is no ONNX Runtime in this crate. Tract is opt-in (`cli-tract` /
//! `backend-tract`).
//!
//! Designed to be embedded into any Rust application that needs to answer
//! the question **"who spoke when?"**. Stable API boundary and versioning rules:
//! `docs/semver.md`.
//!
//! ## Quick start
//!
//! **Product path (CLI / FFI / MCP):** crate-root `Pipeline` via
//! `pipeline-native` (`cli`) — hand-written INT8 kernels, no
//! `libonnxruntime`. Downloader-free native inference uses `pipeline-local`.
//! Experimental tract is `cli-tract`; model access and stage features are
//! selected by the pipeline feature, not required by BYO consumers.
//! With the gate off there is deliberately no crate-root `Pipeline` —
//! inference-free builds use [`pipeline::LegacyPipeline`].
//!
//! **Library mode (no ONNX):** `default-features = false`, implement
//! [`Embedder`], pair with [`EnergyVad`] and [`pipeline::LegacyPipeline`] /
//! [`streaming::StreamingPipeline`] — see the crate README and
//! `docs/library-mode.md`. WAVE ingest (`wav`) is always-on via `ryf`;
//! mp3/flac/ogg/m4a need `--features audio-io`.
//!
//! **Supplied sessions:** enable `infer`, implement `onnx::InferenceRuntime`
//! and pass a session pool to `FbankOnnxExtractor::from_runtimes`.
//!
//! ## Module organization
//!
//! Two intentional pipeline families share math and types:
//!
//! - **Production (`pipeline_v2`, crate-root `Pipeline`):** trait-wired
//!   Segmenter → Embedder → Clusterer → Resegmenter. CLI/FFI/MCP default
//!   to hand-written kernels (`cli`). Tract is `cli-tract`. See
//!   `docs/PIPELINE-ARCHITECTURE.md`.
//! - **BYO ([`pipeline::LegacyPipeline`] + `StreamingPipeline`):**
//!   inject [`Embedder`] + [`VoiceActivityDetector`]. Product CLI does not
//!   run `--legacy`; Silero is an optional tract adapter for BYO callers.
//! - **Shared math:** `ahc`, `kmeans`, `spectral`, `features`, `der`, `utils`.
//! - **Online centroids:** BYO streaming uses
//!   [`streaming::ArrivalOrderSpeakerCache`].

pub mod ahc;
pub mod asr;
pub use asr::{Asr, AsrError};
pub mod der;
pub mod features;
#[cfg(feature = "ffi")]
pub mod ffi;
/// Kuhn-Munkres assignment solver. Always compiled (pure Rust, wasm32-clean):
/// shared by `der` (optimal speaker mapping for DER and WDER via
/// `map_max_cooccurrence`), `segmentation` (window permutation alignment in
/// the aggregator), and `clusterer::assign` (local-to-global label mapping).
pub(crate) mod hungarian;
pub mod kmeans;
#[cfg(feature = "spectral")]
pub mod spectral;
#[cfg(test)]
pub(crate) mod test_env;
pub use features::{FbankConfig, FbankExtractor};
pub mod format;
pub mod overlap;
pub mod rttm;
pub mod streaming;
pub mod types;
pub mod utils;
pub use utils::merge_segments;
pub mod wav;
pub mod window;

#[cfg(feature = "local-models")]
pub mod models;

#[cfg(feature = "segmentation")]
pub mod segmentation;

#[cfg(feature = "segmentation")]
pub use segmentation::{
    AggregationConfig, Aggregator, FrameLabel, MIN_AUDIO_SAMPLES, PowersetClass, PowersetDecoder,
    RawSegment, SegmentationError, Segmenter, WindowOutput,
};

#[cfg(all(feature = "backend-tract", feature = "segmentation"))]
pub use segmentation::{PowersetConfig, PowersetSegmenter};

#[cfg(all(feature = "segmenter-native", feature = "segmentation"))]
pub use segmentation::PowersetNative;

/// Bring-your-own speaker embedder trait (always available; pure Rust core).
/// Tract-backed adapters (`CamPlusPlusExtractor`, `ResNet34Adapter`, …)
/// require `features = ["backend-tract", "embedder"]`. Native ResNet34 is
/// `embedder-native`.
pub mod embedder;

pub use embedder::{DummyExtractor, Embedder, EmbedderError, apply_overlap_mask};

#[cfg(all(feature = "backend-tract", feature = "embedder"))]
pub use embedder::{CamPlusPlusExtractor, ERes2NetV2Extractor, ResNet34Adapter};

#[cfg(feature = "embedder-native")]
pub use embedder::ResNet34Native;

#[cfg(feature = "clusterer")]
pub mod clusterer;

#[cfg(feature = "clusterer")]
pub use clusterer::{
    AhcClusterer, AsNormClusterer, Clusterer, ClustererError, KmeansClusterer,
    MinClusterSizeClusterer,
};

#[cfg(all(feature = "clusterer", feature = "spectral"))]
pub use clusterer::NmeScClusterer;

#[cfg(all(feature = "clusterer", feature = "vbx"))]
pub use clusterer::vbx::{VbxClusterer, VbxClustererConfig};

#[cfg(feature = "resegmentation")]
pub mod resegmentation;

#[cfg(feature = "resegmentation")]
pub use resegmentation::{
    OverlapRegionInput, OverlapResegmenter, ResegmentError, ResegmentInputs, Resegmenter,
    SpeakerCentroid, compute_centroids,
};

#[cfg(all(feature = "resegmentation", feature = "segmentation"))]
pub use resegmentation::extract_overlap_time_ranges;

/// Midpoint word→speaker labeling for STT stacks (always-on, no models).
pub mod labeling;
pub use labeling::{
    UncoveredPolicy, assign_speakers_by_midpoint, label_words, speaker_at, speaker_at_stable,
};

#[cfg(feature = "attribution")]
pub mod attribution;
#[cfg(feature = "attribution")]
pub use attribution::{
    AttributionConfig, SpeakerEmbedding, WhoSaidWhat, WordAnchor, attribute_and_fill,
    attribute_and_fill_with_config, attribute_words, attribute_words_with_config, fill_turn_text,
    fill_turn_text_with_config, interpolate_word_timestamps, speaker_embeddings_from_segments,
    who_said_what, who_said_what_with_config,
};

/// BYO / ort-free legacy pipeline (v1). The crate-root `Pipeline` is the
/// production v2 pipeline (below) when its feature gate is on; with default
/// features there is no crate-root `Pipeline` at all.
pub mod pipeline;

#[cfg(all(
    any(
        feature = "backend-tract",
        all(feature = "segmenter-native", feature = "embedder-native")
    ),
    feature = "local-models",
    feature = "segmentation",
    feature = "embedder",
    feature = "clusterer",
    feature = "resegmentation",
))]
pub mod pipeline_v2;

/// Production pipeline, re-exported at the crate root under the same
/// feature gate as [`pipeline_v2`]. Deliberately absent when the gate is off:
/// backend-free consumers use [`pipeline::LegacyPipeline`].
#[cfg(all(
    any(
        feature = "backend-tract",
        all(feature = "segmenter-native", feature = "embedder-native")
    ),
    feature = "local-models",
    feature = "segmentation",
    feature = "embedder",
    feature = "clusterer",
    feature = "resegmentation",
))]
pub use pipeline_v2::{ClustererKind, Pipeline, PipelineBuilder, PipelineConfig, PipelineError};

/// Shared wiring helpers for the CLI-family binaries (`polyvoice`,
/// `polyvoice-bench`, `polyvoice-measure`, `polyvoice-mcp`): flag-to-config
/// translation, pipeline construction, and bench-dataset walking, so each
/// binary stays a thin wrapper. Compiled with `cli` / `cli-tract`
/// (`cli-bin`) or `mcp`.
///
/// Hidden from docs: not a supported library API (bin wiring only). Kept
/// `pub` (not `pub(crate)`) so field uses from bin targets do not trip
/// `dead_code` when building the lib alone.
///
/// `cli` is the product front door (kernels, no ort). `cli-tract` is the same
/// binaries on tract.
#[doc(hidden)]
#[cfg(any(feature = "cli-bin", feature = "mcp"))]
pub mod cli_common;

pub mod vad;
pub use vad::{EnergyVad, VadConfig, VadError, VoiceActivityDetector, segment_speech};

#[cfg(feature = "backend-tract")]
pub mod silero_vad;
#[cfg(feature = "backend-tract")]
pub use silero_vad::SileroVad;

/// Optional pure-Rust earshot VAD. Opt-in via `--features vad-earshot`.
/// Native batch diarization uses powerset segmentation; this is a BYO option.
#[cfg(feature = "vad-earshot")]
pub mod earshot_vad;
#[cfg(feature = "vad-earshot")]
pub use earshot_vad::{
    ADAPTER_TYPE as EARSHOT_ADAPTER_TYPE, EarshotVad, FRAME_SIZE as EARSHOT_FRAME_SIZE,
};

#[cfg(feature = "infer")]
pub mod onnx;

#[cfg(feature = "infer")]
pub mod fbank_onnx;

// Public re-exports for ergonomic use.
pub use der::{DerDecomposition, DerResult, SpeakerRecall, WderResult, compute_der, compute_wder};
#[cfg(feature = "local-models")]
pub use models::{ModelRegistry, ProfileModels, RegistryError};
pub use overlap::OverlapRegion;
pub use types::ClusterConfig;
pub use types::{
    Confidence, ConfigError, DEFAULT_AHC_THRESHOLD, DiarizationConfig, DiarizationResult, Profile,
    SampleRate, Segment, SpeakerId, SpeakerIdRemap, SpeakerSummary, SpeakerTurn, TimeRange,
    Transcript, Word, WordAlignment, confidence_from_distance, confidence_from_similarity,
    exclusive_turns, mean_speaker_embeddings, remap_segments, remap_turns,
    segment_confidences_from_embeddings,
};
pub use window::{WindowBuffer, WindowIter};

#[cfg(feature = "infer")]
pub use fbank_onnx::FbankOnnxExtractor;
