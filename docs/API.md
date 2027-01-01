# polyvoice API Reference

## Overview

`polyvoice` is a speaker diarization library for Rust. It answers the question
**"who spoke when?"** given a stream or file of audio samples. Stability:
[semver.md](semver.md).

The crate exposes three intentional pipeline layers (see
[PIPELINE-ARCHITECTURE.md](PIPELINE-ARCHITECTURE.md)):

| Layer | Entry point | Status | Best for |
|-------|-------------|--------|----------|
| **BYO / ort-free** (`polyvoice::pipeline::LegacyPipeline`) | `LegacyPipeline::new(DiarizationConfig, VadConfig)` + inject `Embedder` | Stable library surface | Custom embedders; streaming sibling |
| **Native kernels** (`polyvoice::Pipeline` via `pipeline-native`) | `Pipeline::builder()` + `ModelRegistry` | **CLI/FFI/MCP/Python default** (v2 + VBx, hand-written INT8 kernels, no libonnxruntime). Darwin links Accelerate. | CPU deployment without ONNX Runtime |
| **Tract** (`polyvoice::Pipeline` via `pipeline-tract` / `cli-tract`) | `Pipeline::builder()` + `ModelRegistry` | Opt-in ONNX-file runtime (no `libonnxruntime`) | Same v2 pipeline on tract |

```
┌─────────────┐     ┌─────────────────┐     ┌─────────────────┐
│ Audio Bytes │ --> │ Embedding       │ --> │ Speaker Cluster │ --> Turns
│ (f32 PCM)   │     │ Extractor       │     │ (online/offline)│
└─────────────┘     └─────────────────┘     └─────────────────┘
```

## Choosing Online vs Offline

| Mode | Use case | Latency | Accuracy |
|------|----------|---------|----------|
| **Online** (`StreamingPipeline`) | Real-time streaming (WebSocket, microphone) | Tunable via `LatencyPreset` | Lower (no future context) |
| **Offline** (`Pipeline` v2 / `LegacyPipeline`) | File transcription, post-processing | High (full file) | Higher (two-pass + merge) |

### Streaming latency presets

```rust
use polyvoice::streaming::{LatencyPreset, StreamingPipeline};

let mut pipeline = StreamingPipeline::with_latency_preset(
    vad, extractor, LatencyPreset::Realtime, vad_config,
)?;
```

| Preset | window | hop | cache | input-buffer budget @16 kHz |
|--------|--------|-----|-------|-----------------------------|
| `realtime` | 1.0 s | 0.5 s | 16 | ≈ 1.03 s |
| `balanced` | 1.5 s | 0.75 s | 32 | ≈ 1.53 s (default) |
| `accurate` | 2.0 s | 1.0 s | 64 | ≈ 2.28 s |

Turns may carry `stable: false` while a speaker is still provisional; once
`stable: true`, that speaker ID is immutable for the session. See
`docs/BENCHMARKS.md` (latency + RTF + DER reported separately) and the
`streaming` module rustdoc. Those rows are the library `StreamingPipeline`
presets (they set hop and a speaker-cache cap). The CLI
`--latency-preset realtime|balanced|accurate` is separate: it sets only the
v2 embedding window to that preset's `window_secs` (realtime 1.0 s, balanced
1.5 s, accurate 2.0 s). Hop stays half that window. It does not apply the
streaming hop, right-context, or speaker-cache cap. An explicit
`--embed-window` wins. The CLI still processes complete files and does not
expose this streaming API.

## Core Types

### `SpeakerId`
Opaque `u32` wrapper identifying a speaker cluster.

### `DiarizationConfig`
Central configuration struct for the legacy pipeline, composed of three nested
config groups plus a DoS guard:
- `cluster: ClusterConfig` — `threshold: f32` (cosine similarity threshold for
  merging clusters; `DEFAULT_AHC_THRESHOLD` = 0.45 is the shipped default),
  `max_speakers: usize` (clustering ceiling), and `min_cluster_size` /
  `min_cluster_secs` pruning controls.
- `window: WindowConfig` — `window_secs: f32` (analysis window size),
  `hop_secs: f32` (step between consecutive windows), `sample_rate: SampleRate`
  (validated, 8000–192000 Hz).
- `speech_filter: SpeechFilterConfig` — `min_speech_secs: f32` (minimum segment
  duration, post-processing), `max_gap_secs: f32` (merge same-speaker segments
  with gaps ≤ this value).
- `max_duration_secs: f32` — maximum input length (DoS guard).

`DiarizationConfig::validate()` checks the field ranges up front and returns a
typed `ConfigError` on bad input.

### WAV ingest (`wav`)

Always-on. `read_wav` / `load_audio` decode WAVE-family files through `ryf`
(RIFF / RIFX / RF64 / G.711 / G.722 / GSM / ADPCM → mono f32). Caps: 1 GiB
on disk, 1 hour duration, sample rate ≤ 192 kHz. Without `audio-io`, `load_audio`
accepts 16 kHz WAV only. With `audio-io`, mp3/flac/ogg/m4a/… go through
symphonia and any rate is resampled to 16 kHz; `.wav` still uses `ryf`.
`WavError::Read` is a message string (not a decoder crate's error type).

### `DiarizationResult`

Selected fields below; this is not the complete struct definition. The type
is `#[non_exhaustive]`: use `DiarizationResult::new(segments, turns, count)`
and its builders instead of an external struct literal. Metadata includes
`schema_version`, `audio`, `provenance`, `speakers` and `exclusive_turns`.

```rust
pub struct DiarizationResult {
    pub segments: Vec<Segment>,
    pub turns: Vec<SpeakerTurn>,
    pub num_speakers: usize,
}
```

## Library injection pipeline (`LegacyPipeline` / `StreamingPipeline`)

### Bring-your-own embedder (`Embedder`)

`LegacyPipeline` and `StreamingPipeline` accept **`E: Embedder`** — the supported,
non-deprecated library injection surface. No inference feature is required; an
external Candle/tract/custom encoder implements `Embedder` and pairs with
`EnergyVad` (or another `VoiceActivityDetector`).

```rust
use polyvoice::pipeline::LegacyPipeline;
use polyvoice::{DiarizationConfig, Embedder, EmbedderError, EnergyVad, VadConfig};

struct MyEmbedder;

impl Embedder for MyEmbedder {
    fn dim(&self) -> usize { 256 }
    fn embed(&self, audio: &[f32]) -> Result<Vec<f32>, EmbedderError> {
        // Run your encoder; return an L2-normalized vector of length dim().
        let _ = audio;
        let mut v = vec![0.0f32; 256];
        v[0] = 1.0;
        Ok(v)
    }
}

let pipeline = LegacyPipeline::new(DiarizationConfig::default(), VadConfig::default());
let mut vad = EnergyVad::new(-40.0, 16_000, 512);
let result = pipeline.run(&samples, &MyEmbedder, &mut vad)?;
```

Shared encoders behind `Arc` are fine as long as `Embedder` is `Send + Sync`
(the trait requires it).

### `LegacyPipeline::new(config, vad_config)`
Stable offline entry point. The CLI/FFI/MCP front doors default to the
native-kernels `pipeline_v2` since 0.18 (ONNX Runtime is not in this crate);
library consumers keep this generic surface for BYO embedders.

```rust
use polyvoice::pipeline::LegacyPipeline;
use polyvoice::{DiarizationConfig, VadConfig, DummyExtractor, EnergyVad};

let extractor = DummyExtractor::new(256);
let mut vad = EnergyVad::new(-40.0, 16_000, 512);
let result = LegacyPipeline::new(DiarizationConfig::default(), VadConfig::default())
    .run(&samples, &extractor, &mut vad)?;
```

With `backend-tract` + `embedder`, tract adapters (`ResNet34Adapter`,
`CamPlusPlusExtractor`, …) implement `Embedder` and plug into the same
`LegacyPipeline::run`. Native ResNet34 is `embedder-native`.

### Embedders and test doubles

#### `DummyExtractor`
Deterministic pseudo-random unit vectors for tests and benchmarks. Implements
`Embedder` directly.

```rust
let extractor = DummyExtractor::new(256);
assert_eq!(polyvoice::Embedder::dim(&extractor), 256);
```

#### Speaker features and output normalization (no features required)

`FbankExtractor::prepare_embedding_into(samples, &mut input, &mut workspace)`
writes the padded, mean-normalized input to a `Vec<f32>` and returns its
`[1, frames, n_mels]` shape. Create `features::FbankWorkspace::default()` once
per worker. Use `embedder::normalize_embedding(&mut values, expected_dim)`
on the output slice. See [library mode](library-mode.md#prepare-speaker-features-without-a-runtime).

#### `FbankOnnxExtractor` (feature `infer`)

`FbankOnnxExtractor::from_runtimes(sessions, embedding_dim)` takes a nonempty
`Vec<R>` where `R: polyvoice::onnx::InferenceRuntime + 'static`. Each session
receives one positional f32 tensor of shape `[1, frames, 80]` after CMVN.
The extractor reads the first output as f32, checks its element count and
applies L2 normalization. An empty pool or zero dimension returns
`fbank_onnx::SessionPoolError::{EmptyPool, ZeroDimension}`, respectively.
A different output length returns `EmbedderError::DimMismatch` from `embed`.

Enable `backend-tract` for `FbankOnnxExtractor::new(path, dim, pool_size, ep)`
and add `embedder` for model-specific adapters.

### Voice Activity Detection

#### `EnergyVad`
Simple energy-based VAD for tests and fallback scenarios.

```rust
let mut vad = EnergyVad::new(-40.0, 16000, 512);
let segments = segment_speech(&mut vad, &samples, &config, &vad_config)?;
```

#### `SileroVad` (feature `backend-tract`)
ONNX-file Silero VAD for BYO/`LegacyPipeline` callers. Product CLI does not
enable `--legacy` (no Silero runtime). Production v2 path segments with
powerset (no separate Silero stage).

`VadConfig::frame_geometry(sample_rate, min_speech_secs)` derives the frame
geometry (ms per frame, silence/speech duration limits in whole frames) from
the sample rate — the single derivation point, so callers do not re-implement
the conversion.

## Pipeline v2 (production)

> **Since 0.11:** CLI, FFI, Python, and MCP default to `pipeline_v2` with the
> **VBx** clusterer. Escape hatch: `--clusterer ahc`. Product CLI has no
> `--legacy` path (0.21 dropped ONNX Runtime from this crate).
>
> **Since 0.18:** `PipelineConfig::default().clusterer` is **VBx** when the
> `vbx` feature is on (same as the front doors). Without `vbx` it falls back
> to AHC (`DEFAULT_AHC_THRESHOLD` = 0.45). Pass `ClustererKind::Ahc { .. }` to
> opt out.

Features: `pipeline-native` / `pipeline-tract` export crate-root `Pipeline` /
`PipelineConfig` / `PipelineError`. Add `vbx` for the VBx type and the
CLI-parity default. `cli` is `pipeline-native` + `vbx`.

### `PipelineConfig` (selected fields)

| Field | Default | Notes |
|-------|---------|--------|
| `profile` | `Balanced` | `Mobile` / `Balanced` / `Fast` (INT8) / `Custom` |
| `clusterer` | **VBx** when `vbx` is on; else AHC @ 0.45 | Opt out with `ClustererKind::Ahc` |
| `min_cluster_size` | **1** | No prune on powerset; legacy path uses **2** |
| `max_speakers` | 20 | Ceiling for AHC / NME-SC; VBx is prior-driven |
| `vbx_plda_dir` | `None` | Else `POLYVOICE_VBX_PLDA_DIR` → registry download |
| `embed_window_secs` | `None` | `Some(w)` = dense windows inside segments |
| `as_norm` | `None` | **AHC only** — AS-norm z-scores vs imposter cohort |
| `domain` | `None` | **AHC only** — calibrated profile (`voxconverse` / `ami` / `callhome`) |
| `strict_inference` (unreleased) | `false` | Reject invalid dimensions, mismatched counts, batches without a finite embedding and missing reconstruction windows |
| `execution_provider` | `auto()` | Native product accepts `auto` or CPU; other providers are rejected before model loading |

Batch `run` checks the configured sample rate and the inclusive
`max_audio_samples` limit (one hour at 16 kHz by default). The independent
streaming API has no duration cap by default. The next release adds
`StreamingPipeline::with_max_audio_samples`.

The default primary path pairs segments and embeddings in order up to the
shorter length, skips non-finite rows and permits an empty result. With
`strict_inference = true` an empty or incorrectly sized embedding, a count
mismatch or a nonempty batch with no finite row returns
`PipelineError::Embedding`. The strict reconstruction path applies
the same checks. If requested windows are unavailable, the default falls back
to segmentation and strict mode reports a segmentation error. Explicit errors
from an embedder propagate in both modes. A caller-supplied clusterer has an
empty provenance ID.

### AS-norm and domain profiles (0.15)

Optional **AHC** scoring upgrades (ignored when `clusterer` is VBx / NME-SC):

- **`as_norm: Some(AsNormConfig::new(cohort, top_n))`** — pairwise cosine scores
  are z-normalized against an imposter cohort before AHC merge. Threshold is a
  **z-score** (calibrated domains use roughly z = 4–5), not raw cosine.
  Cohort: explicit path, or registry model id / `POLYVOICE_ASNORM_COHORT`.
- **`domain: Some(DomainProfile)`** — data-driven thresholds (and AS-norm
  knobs) for `voxconverse`, `ami`, `callhome`. On the library path,
  `PipelineConfig.domain` **overrides** the AHC threshold at build time.
  CLI inverts that precedence: an explicit `--threshold` clears the domain
  so the flag wins.

```rust
use polyvoice::clusterer::{AsNormConfig, CohortSource};
use polyvoice::pipeline_v2::ClustererKind;
// ...
cfg.clusterer = ClustererKind::Ahc { threshold: 0.45 }; // ignored if domain set
cfg.domain = Some(polyvoice::clusterer::domain::AMI);
cfg.as_norm = Some(AsNormConfig::new(
    CohortSource::ModelId("asnorm_cohort".into()),
    50,
));
```

### CLI flags (feature `cli`)

| Flag | Effect |
|------|--------|
| `--clusterer vbx\|ahc\|…` | Default **`vbx`** |
| `--threshold T` | AHC raw-cosine threshold; with `--as-norm` treat as z-score |
| `--as-norm` | Enable AS-norm (requires `--clusterer ahc`) |
| `--cohort PATH` | Imposter cohort `.npy` (implies / pairs with `--as-norm`) |
| `--domain-profile voxconverse\|ami\|callhome` | Calibrated AHC profile (AHC only) |
| `--legacy` | Rejected; BYO offline processing is available through the Rust `LegacyPipeline` API |

The CLI accepts relative `--vbx-plda-dir` paths. The writable model cache
rejects `..` components. The v2 benchmark accepts `--min-cluster-secs` with
a warning and enables strict inference. A Tract-only benchmark warns when
a CAM++ override is ignored. Native stages take precedence when both
engines are enabled.

### MCP output (development tree)

`polyvoice.diarize` keeps the speaker summary by default. With
`verbosity="detailed"`, `turns[].speaker` is a string and `speaker_id` is
numeric. With `verbosity="canonical"`, `speaker` is numeric, `label` carries
the string and the response includes segments, audio, provenance and turns.
Canonical mode maps unsupported sample rates to 1, overlong WAV or PCM
input to 3, and registry failures to 30, including during profile resolution
and pipeline construction. Other model loading errors use 10. The earlier
modes keep WAV errors at 1, profile and model loading errors at 10, and
pipeline run failures at 11. Registry creation errors use 30 in all modes.

### `PipelineBuilder` (v2 — production)

```rust
use polyvoice::models::ModelRegistry;
use polyvoice::types::{Profile, SampleRate};
use polyvoice::{ClustererKind, Pipeline, PipelineConfig};

// `PipelineConfig` is `#[non_exhaustive]`: start from the default and
// assign the fields you need (struct literals do not compile outside the crate).
let mut cfg = PipelineConfig::default();
cfg.profile = Profile::Balanced;
cfg.clusterer = ClustererKind::Vbx; // CLI parity
let pipeline = Pipeline::builder()
    .config(cfg)
    .with_models_from(ModelRegistry::default()?)
    .build()?;
let sr = SampleRate::new(16000).ok_or("invalid sample rate")?;
let result = pipeline.run(&samples, sr)?;
```

See the `PipelineBuilder` rustdoc for the full builder API.

### VBx tuning (`VbxClustererConfig`)

With feature `vbx`, `polyvoice::VbxClustererConfig` exposes the VBx hyperparameters
(variational-inference `VbxConfig`, AHC seed threshold, embedding scale,
minimum embedding duration) for library consumers that drive
`polyvoice::VbxClusterer` directly; the v2 `Pipeline` wires the shipped
defaults itself.

### Shared CLI wiring (`cli_common`)

With features `cli` / `mcp`, `polyvoice::cli_common` is a **`#[doc(hidden)]`**
helper for the `polyvoice` / `polyvoice-bench` / `polyvoice-measure` /
`polyvoice-mcp` binaries (flag-to-config, pipeline build, dataset walking).
Not a supported public library API.

## Overlap Detection

```rust
use polyvoice::overlap::detect_overlaps;

let overlaps = detect_overlaps(&result.segments);
for ov in overlaps {
    println!("Overlap at {:.2}s - {:.2}s: {:?}",
             ov.time.start, ov.time.end, ov.speakers);
}
```

## FFI

Build with `--features ffi` to generate C symbols:

```bash
cargo build --release --features ffi
```

Full C guide: **[FFI.md](FFI.md)**. Header and example:
`include/polyvoice.h`, `examples/ffi_usage.c`.

## Library mode (no ONNX)

`default = []` is intentional. With no features (or pure-Rust features such as
`clusterer` / `vbx` only), polyvoice never depends on `ort`. Use this path when
you bring your own embedder and want Energy VAD + `LegacyPipeline` /
`StreamingPipeline` without a native ONNX Runtime dylib.

Inventory of always-on vs feature-gated pure-Rust vs tract-gated APIs:
**[docs/library-mode.md](library-mode.md)**. CI job `ort-free-core` enforces the
ort-free graph on every PR.

## WebAssembly

The algorithmic core compiles for `wasm32-unknown-unknown` with **empty
default features** (ort-free). This checks the BYO/algorithm subset:

```bash
cargo check --target wasm32-unknown-unknown --no-default-features --lib
```

The complete native model pipeline is not qualified for WebAssembly. CI job
`wasm32-smoke` verifies the ort-free build on every push.

## Performance Tuning

1. **Reuse `FbankExtractor`** instead of re-creating it per call — it holds the FFT planner, so per-call allocation is avoided.
2. **Increase pool size** for ONNX extractors if you have many concurrent requests.
3. **Use `embed_window_secs`** on the v2 `PipelineConfig` for long recordings — dense-window embeddings give more robust speaker centroids at the cost of more embedder calls.
4. **Tune `threshold`** — lower values merge more aggressively; higher values split more.
5. **Tune `max_gap_secs`** — larger gaps mean fewer turns but may miss real speaker changes.
6. **K-means `max_clusters`** — set a ceiling (e.g. 20) to prevent over-clustering on noisy embeddings. K-means auto-k uses silhouette-based selection; single-speaker files are auto-detected.
