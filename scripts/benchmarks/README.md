# Fbank session comparison

Run from the Polyvoice root with the local WeSpeaker ResNet34 FP32 model.
Use the same toolchain, lockfile and model for both revisions. The standalone
driver takes a compiled library so the baseline can use the original file
constructor. For the baseline omit the second rustc command and keep the
first binary under a separate name.

```sh
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export CARGO_PROFILE_RELEASE_STRIP=false
cargo build --release --locked --lib --no-default-features --features backend-tract
d=target/release
driver=scripts/benchmarks/fbank_sessions.rs
rustc -O --edition 2024 -L dependency=$d/deps --extern polyvoice=$d/libpolyvoice.rlib "$driver" -o target/file
rustc -O --edition 2024 -L dependency=$d/deps --extern polyvoice=$d/libpolyvoice.rlib "$driver" --cfg supplied -o target/supplied
/usr/bin/time -l target/file
/usr/bin/time -l target/supplied
python3 scripts/benchmarks/fbank_allocations.py target/file target/supplied
```

With no arguments the driver prints construction time including model load
(µs), median embed time (µs), extractor size and session size (bytes).
With an output path it writes six raw little-endian f32 embeddings for
byte comparison (0, 1, 399 and 400 samples, one second of silence and one
second of tone). The allocation pass requires macOS permission to profile
the child process. It counts ALLOC events with the measured call on the
stack, tracking corresponding FREE events. It runs separately from timing.

## Local results

Apple Silicon, Rust 1.98.0, one CPU session, 16 kHz mono, one second per call.
Each timing is the median of six processes in rotating order, each with
three warmups and 25 timed calls. RSS includes loading the model. Allocation
figures cover one warmed call, including the model and output destruction.

| Build | Load (ms) | Embed (ms) | Peak RSS (MiB) | Allocations | Allocated bytes | Peak live bytes |
|---|---:|---:|---:|---:|---:|---:|
| 4797cf2 file | 103.40 | 72.88 | 98.54 | 2652 | 153934144 | 11207500 |
| Local file | 101.51 | 73.07 | 98.67 | 2552 | 153900112 | 11173788 |
| Local supplied TractSession | 101.97 | 73.23 | 98.49 | 2552 | 153900112 | 11173788 |

All six outputs matched byte for byte. No tracked allocations remained
after the measured call. The two local paths share the same in-place CMVN.
The timing differences fall within run-to-run variation. This comparison
holds the actual engine constant and does not predict another engine's cost.

## Contiguous embedding inputs

The comparison below starts from the local version with supplied sessions
and in-place CMVN. The earlier file-constructor comparison used a different
baseline. Build the baseline library before the change, then repeat with
the new library. Both builds use empty features, identical release flags
from above, and the same Cargo.lock. Save the old executable before rebuilding.

```sh
cargo build --release --locked --lib --no-default-features
d=target/release
driver=scripts/benchmarks/embedding_input.rs
# Set BEFORE to the absolute path of the older build's target/release.
for variant in legacy fresh reused; do
  lib="$d"
  if [ "$variant" = legacy ]; then lib="${BEFORE:?Set BEFORE to the earlier release directory}"; fi
  rustc --edition 2024 -O --cfg "$variant" -L dependency=$lib/deps \
    --extern polyvoice=$lib/libpolyvoice.rlib "$driver" -o "target/$variant"
  "target/$variant" 32001 "target/$variant.bin"
  /usr/bin/time -l "target/$variant" 16000
done
cmp target/legacy.bin target/reused.bin
python3 scripts/benchmarks/fbank_allocations.py target/legacy target/fresh target/reused
```

The first argument is the number of samples. Supplying a second writes raw
normalized features for 42 cases. The driver prints nanoseconds per call
after warmup. The separate allocation pass keeps a 137-byte control block
alive after the call so zero-allocation runs have a verifiable stack trace.
Subtract one allocation and 137 bytes from the totals. The control block
is absent from timing runs.

Apple Silicon, Rust 1.98.0, 16 kHz, 80 mel bins, nine processes per variant
in rotating order. Times and process peak RSS are medians. Each process
runs approximately eight million input samples after one warmup.

| PCM | Rows + flatten | Flat, fresh | Flat, reused | Peak RSS before → reused |
|---|---:|---:|---:|---:|
| 1 s | 124.2 µs | 103.9 µs | 103.2 µs | 2.25 → 1.92 MiB |
| 10 s | 1.245 ms | 1.061 ms | 1.052 ms | 4.25 → 2.78 MiB |
| 60 s | 7.514 ms | 6.441 ms | 6.347 ms | 13.88 → 7.38 MiB |

On the one-second input the three paths allocated 111, 5 and 0 blocks
(184444, 36812 and 0 bytes). Reuse requires adequate capacity for the
current clip and FFT geometry. Short-input padding can grow its own buffer.

Both raw Fbank and normalized features matched byte for byte across three
geometries, seven lengths and two signals. Six FP32 WeSpeaker outputs and
42 native INT8 outputs (21 individual and 21 batched) matched exactly.
On this Mac the native BNNS graph rejected single-frame inputs in both
versions, including silent or padded clips of 0, 1, 399 and 400 samples.

For a full one-second FP32 WeSpeaker call the median was 71.73 → 71.47 ms
and RSS was 98.56 → 98.36 MiB (six alternating processes, 25 timed calls
each). Warmed allocation counts fell from 2552 to 2440. The model accounts
for most of the runtime.

On native Vox-3, balanced v2 + VBx, zero collar, all 13 turns were identical.
Micro DER stayed at 7.10884% and macro DER at 7.38894% in six paired runs.
Median throughput was 165.47× → 165.08× real time and median peak RSS was
457.36 → 448.30 MiB. Throughput ranges overlapped.
