# Library mode (no ONNX)

polyvoice’s default feature set is empty (`default = []`). That is intentional:
the **ort-free library path** is a first-class product surface for consumers that
bring their own embedder (or use pure-Rust clustering / Energy VAD only) and do
not want the ONNX Runtime (`ort`) native dylib.

```toml
# Cargo.toml
[dependencies]
polyvoice = { version = "1", default-features = false }
# optional pure-Rust extras:
# polyvoice = { version = "1", default-features = false, features = ["clusterer", "vbx"] }
```

CI enforces that `ort` never appears in the normal dependency graph for
`--no-default-features` (and for pure-Rust feature combos such as
`clusterer,vbx`). See `scripts/check-ort-free.sh` and the `ort-free-core` CI job.

## Guaranteed public surface without an inference runtime

### Always-on (no features)

| Item | Module / path | Notes |
|------|---------------|-------|
| Offline pipeline | `pipeline::LegacyPipeline`, `pipeline::LegacyPipelineError` | Takes BYO `Embedder` + `VoiceActivityDetector` |
| Streaming pipeline | `streaming::StreamingPipeline`, `LatencyPreset` | Same BYO `Embedder` + VAD pattern |
| Energy VAD | `EnergyVad`, `VadConfig`, `VoiceActivityDetector`, `segment_speech` | Pure-Rust energy VAD |
| Embedding | `Embedder`, `EmbedderError`, `DummyExtractor` | Implement `Embedder` for BYO encoders |
| Config / result types | `DiarizationConfig`, `ClusterConfig`, `SpeakerTurn`, `DiarizationResult`, `Segment`, `SampleRate`, … | `types` |
| AHC / k-means math | `ahc`, `kmeans` | Pure-Rust clustering primitives |
| DER helpers | `compute_der`, `compute_wder`, … | Evaluation |
| Window / overlap / RTTM / WAV | `window`, `overlap`, `rttm`, `wav`, `format` | I/O and post-processing. WAV is `ryf` (WAVE family → mono f32; 16 kHz without `audio-io`) |
| Fbank features | `FbankConfig`, `FbankExtractor` | Pure-Rust front-end features |
| ASR trait stubs | `Asr`, `AsrError` | Trait surface only |
| Word midpoint labeling | `labeling::{speaker_at, speaker_at_stable, assign_speakers_by_midpoint, label_words, UncoveredPolicy}` | STT product join; see module docs for offline vs streaming |
| Example / tests | `examples/byo_embedder`, `tests/byo_embedder_library` | Mock `Embedder`, offline + streaming |

The streaming constructors accept continuous input by default. In the development tree, use
`pipeline.with_max_audio_samples(16_000 * 3_600)` for a one-hour cap at
16 kHz. The cap counts processed frames and the current partial frame.
`flush()` discards the partial frame and retains the timeline and turn
history. A rejected chunk leaves buffered input unchanged.

### Feature-gated pure-Rust (no `ort`)

These features compile algorithmic cores without pulling `ort`. Some also have
ONNX-file adapters that additionally need `backend-tract` (listed under
“Requires `backend-tract`” below).

| Feature | Surface | Notes |
|---------|---------|-------|
| `clusterer` | `Clusterer`, `AhcClusterer`, `KmeansClusterer`, `MinClusterSizeClusterer`, …; `LegacyPipeline::run_with_clusterer` | Trait + AHC adapters; pluggable BYO clustering |
| `vbx` | `VbxClusterer`, `LegacyPipeline::run_with_vbx_from_dir` (requires `clusterer`) | Pure-Rust ndarray; PLDA from local dir (no download) |
| `spectral` | `spectral` + `NmeScClusterer` (with `clusterer`) | Pulls `faer`, not `ort` |
| `segmentation` | `PowersetDecoder`, `Aggregator`, `Segmenter` trait, … | Decoder / aggregator without ONNX segmenter |
| `embedder` | (mostly empty flag) | Tract adapters (`CamPlusPlus`, ResNet34, …) still need `backend-tract` + `embedder`; the `Embedder` **trait** itself is always-on |
| `resegmentation` | `OverlapResegmenter`, `compute_centroids`, … | Post-clustering resegmentation |
| `attribution` | `who_said_what`, `attribute_words`, … | Word → speaker join (no models) |
| `vad-earshot` | `EarshotVad` | Optional pure-Rust VAD (`earshot` crate) |
| `audio-io` | multi-format decode + resample via `wav::load_audio` | `symphonia` + `rubato` for mp3/flac/ogg/m4a/…; WAV still `ryf`; no `ort` |

### Prepare speaker features without a runtime

With default features empty, share one `FbankExtractor` and keep a workspace
and output vector per concurrent caller. The output is contiguous row-major
f32 data. Its shape is `[1, frames, n_mels]`. Reuse the buffers after the
engine has finished reading them.

```rust
use polyvoice::{FbankConfig, FbankExtractor};
use polyvoice::features::FbankWorkspace;
use polyvoice::embedder::normalize_embedding;

let fb = FbankExtractor::try_new(FbankConfig::default())?;
let mut work = FbankWorkspace::default();
let mut input = Vec::new();
for pcm in clips {
    let shape = fb.prepare_embedding_into(pcm, &mut input, &mut work)?;
    let mut embedding = engine.run(shape, &input)?;
    normalize_embedding(&mut embedding, 256)?;
    // Use the normalized embedding here.
}
```

Here `engine.run` is supplied by the application. Short audio, including
empty input, is padded with zeros to one window. The existing `extract`
method still returns zero rows for short audio and leaves CMVN to its caller.
Padding guarantees an input frame. An engine can still require more frames.
In particular the native BNNS ResNet graph on macOS can reject one frame.
A dimension mismatch leaves the output untouched. A non-finite L2 norm
clears the embedding to zeros. Finite norms at or below `1e-8` leave it unchanged.

### Supply inference sessions with `infer`

The `polyvoice::onnx` module exposes `InferenceRuntime`, `InferenceTensor`,
`TensorData`, `NamedTensor` and `InferenceError` without a backend dependency.
Use `resolve_session_pool_size` and `resolve_intra_threads` before creating
your sessions if you want Polyvoice's CPU defaults. Pass the configured
sessions to `FbankOnnxExtractor::from_runtimes(sessions, embedding_dim)`.
The pool uses exactly the supplied sessions and preserves the concrete
`Arc<polyvoice::FbankOnnxExtractor>` type.

```rust
use polyvoice::{FbankOnnxExtractor, fbank_onnx::SessionPoolError, onnx::InferenceRuntime};
use std::sync::Arc;

type SpeakerEncoder = Arc<FbankOnnxExtractor>;

fn encoder<R: InferenceRuntime + 'static>(sessions: Vec<R>) -> Result<SpeakerEncoder, SessionPoolError> {
    FbankOnnxExtractor::from_runtimes(sessions, 256).map(Arc::new)
}
```

The extractor owns each session and returns it to the pool even on an inference
or output error. Sessions need `Send` only. Concurrent calls wait when every
session is in use.

If you call `FbankOnnxExtractor::new`, enable `backend-tract` directly.
Cargo can unify that feature through another normal dependency on the same
Polyvoice package. Removing that dependency can make `new` unavailable
(E0599). To drop Tract, switch the construction site to `from_runtimes`
and keep the `SpeakerEncoder` alias.

### Requires `backend-tract` (ONNX files, no `libonnxruntime`)

| Surface | Notes |
|---------|-------|
| `SileroVad` | ONNX-file Silero VAD (not on the product CLI) |
| `FbankOnnxExtractor::new` | Load an ONNX file with Tract (`Embedder`) |
| `CamPlusPlusExtractor`, `ResNet34Adapter`, `ERes2NetV2Extractor` | Need `backend-tract` + `embedder` |
| `PowersetSegmenter` | Need `backend-tract` + `segmentation` |

### Download / front doors (no `ort` in this crate)

| Feature / surface | Notes |
|-------------------|--------|
| `download` / `ModelRegistry` | HTTP registry + SHA-256 / minisign; **no ort** |
| crate-root `Pipeline` (`pipeline_v2`) | `pipeline-native` (kernels: CLI / FFI / MCP / Python) or `pipeline-local` (local assets, no downloader), or experimental `pipeline-tract` |
| `pipeline-tract` | same v2 stack, tract only — **no ort** |
| `cli`, `ffi`, `mcp`, Python wheel | `pipeline-native` + `vbx` (+ extras). `PipelineConfig::default()` is VBx when `vbx` is on |
| `cli-tract` | same CLI bins as `cli`, tract engine, no `ort`; `--legacy` rejected |
| `pipeline-native` / `cli-native` | same v2 stack on hand-written kernels; **no ort, no tract**; `--legacy` rejected |
| `pipeline-local` | same kernels + VBx from a local directory (`ModelRegistry::with_local_dir` + `vbx_plda_dir`). **No `download`**, so no ureq/rustls/ring. SHA-256 and minisign still apply |

Runnable local-model copy:

```bash
cargo run --no-default-features --features pipeline-local --example local_native -- \
  models/int8 fixtures/vbx-plda audio.wav
```

## Reference consumer pattern

A production BYO-embedder consumer typically:

1. Depends on `polyvoice` with `default-features = false` (optionally `clusterer` / `vbx`).
2. Implements **`Embedder`** with an in-tree / other-runtime model (e.g. Candle WeSpeaker).
3. Uses `EnergyVad` (or its own VAD) with `LegacyPipeline` offline and `StreamingPipeline` online.
4. Does **not** enable `backend-tract`, so no tract graph is linked.
5. After ASR, maps words onto diarization turns (midpoint coverage — see below).
6. Optionally inject VBx with local PLDA (`features = ["clusterer", "vbx"]`) — still no inference runtime.

```rust,ignore
use polyvoice::pipeline::LegacyPipeline;
use polyvoice::{DummyExtractor, Embedder, EnergyVad, DiarizationConfig, VadConfig};

// Replace DummyExtractor with your Embedder impl (Candle WeSpeaker, etc.).
let extractor = DummyExtractor::new(256);
let mut vad = EnergyVad::new(-40.0, 16_000, 512);
let pipeline = LegacyPipeline::new(DiarizationConfig::default(), VadConfig::default());
// Default: free AHC (cosine threshold from DiarizationConfig).
let result = pipeline.run(&samples, &extractor, &mut vad)?;
```

VBx offline (PLDA weights on disk — e.g. side-loaded next to your models, or
`fixtures/vbx-plda` in this repo):

```rust,ignore
// cargo dependency: features = ["clusterer", "vbx"]
let result = pipeline.run_with_vbx_from_dir(
    &samples, &extractor, &mut vad,
    std::path::Path::new("/models/vbx-plda"),
    /* max_speakers */ 20,
)?;
// Or: VbxClusterer::from_dir(...) + pipeline.run_with_clusterer(...)
```

Runnable copy of this path (mock embedder, no models, no network):

```bash
cargo run --no-default-features --example byo_embedder
cargo test --no-default-features --test byo_embedder_library
cargo test --no-default-features --features clusterer,vbx --test library_vbx_from_dir
```

### What you implement

| Method | Contract |
|--------|----------|
| `Embedder::dim` | Fixed embedding length per instance |
| `Embedder::embed` | 16 kHz mono PCM → L2-normalized `Vec<f32>` of length `dim()` |

### What you get

| Item | Notes |
|------|--------|
| `LegacyPipeline::run` | Offline turns (`SpeakerTurn`, always `stable: true`) |
| `StreamingPipeline` | Online turns; may emit `stable: false` until the speaker cache stabilizes |
| `EnergyVad` | Speech regions for diarization only (product endpointing VAD can stay separate) |
| `ClusterConfig.threshold` | Default `0.45` — share offline and streaming for comparable granularity |

### Word → speaker labels (STT)

Use always-on [`labeling`](../src/labeling/mod.rs) helpers (no `attribution` feature):

```rust,ignore
use polyvoice::{
    UncoveredPolicy, assign_speakers_by_midpoint, label_words, speaker_at_stable,
};

// Offline / file: leave uncovered words unlabeled.
let labels = assign_speakers_by_midpoint(word_times, &turns, UncoveredPolicy::None, false);

// Streaming / WS: trailing "now" falls back to the last turn.
let labels = assign_speakers_by_midpoint(word_times, &turns, UncoveredPolicy::LastTurn, false);

// Live UI: only stable covering turns (LastTurn still uses the slice tail).
let id = speaker_at_stable(&turns, t);
```

| Path | Midpoint coverage | Uncovered word |
|------|-------------------|----------------|
| Offline / file | First turn covering word midpoint | leave unlabeled (`UncoveredPolicy::None`) |
| Streaming / WS | Same | last turn (`UncoveredPolicy::LastTurn`) |

When showing speaker IDs in a live UI, prefer turns with `stable: true` (or
`speaker_at_stable` / `stable_only: true`) so labels do not jump after cache hits.
The richer max-overlap join stays behind feature `attribution`.

### Streaming latency

```rust,ignore
use polyvoice::streaming::{LatencyPreset, StreamingPipeline};

let mut pipeline = StreamingPipeline::with_latency_preset(
    vad, extractor, LatencyPreset::Realtime, vad_config,
)?;
```

| Preset | Best for |
|--------|----------|
| `Realtime` | Live STT / WebSocket |
| `Balanced` | Default trade-off |
| `Accurate` | Higher latency, more context |

### Explicit non-goals of library mode

- No bundled WeSpeaker / Silero ONNX weights on this path.
- No `pipeline_v2` — that is the CLI/FFI default (`pipeline-native` kernels
  since 0.18), not the BYO surface.
- DER quality tracks **your** embedder; library mode does not claim SOTA alone.
- VBx PLDA is **caller-supplied** (`from_dir`); library mode never auto-downloads.

## Surface contract (freeze)

The crate-wide freeze, bump rules, and out-of-freeze list are in
[semver.md](semver.md). Breaking changes to the following BYO symbols still
require a deliberate semver bump and an update to this section. CI job
`ort-free-core` must stay green.

| Contract | Gate |
|----------|------|
| `--no-default-features` has no `ort` in the normal dep graph | `scripts/check-ort-free.sh` |
| `clusterer,vbx` same | same script |
| `LegacyPipeline::run` / `StreamingPipeline` accept `E: Embedder` | `cargo test --no-default-features --lib` |
| `LegacyPipeline::run_with_clusterer` / `run_with_vbx_from_dir` | `cargo test --no-default-features --features clusterer,vbx --lib` + `library_vbx_from_dir` |
| Midpoint labeling always-on | `cargo test --no-default-features --lib labeling` |
| BYO example / mock multi-speaker | `byo_embedder` example + `byo_embedder_library` test |

Do **not** move production CLI accuracy onto this path without an explicit
product decision (`pipeline_v2` on kernels remains the CLI default).

## Related docs

- [API reference](API.md) — full type and pipeline documentation
- [README](../README.md) — install paths including library mode
- Example: `examples/byo_embedder.rs`
- PLDA fixtures: `fixtures/vbx-plda/`
- CI job `ort-free-core` / `scripts/check-ort-free.sh` — regression gate

“No ONNX Runtime” does not imply zero Rust dependencies or a fully pure-Rust
native build. See the [dependency/platform contract](strategy/zero-deps.md)
and [1.0 scope](../PRODUCTION-READINESS.md).
