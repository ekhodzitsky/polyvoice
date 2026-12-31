#!/usr/bin/env bash
# Check feature unification from an independent Cargo consumer.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p target
work=$(mktemp -d "$PWD/target/infer-consumer.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/src" "$work/peer/src"
cp Cargo.lock "$work/"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target}"

cat > "$work/peer/Cargo.toml" <<'TOML'
[package]
name = "peer"
version = "0.0.0"
edition = "2024"

[dependencies]
polyvoice = { path = "../../..", default-features = false, features = ["backend-tract"] }
TOML
echo 'pub use polyvoice::onnx::TractSession;' > "$work/peer/src/lib.rs"

cat > "$work/Cargo.toml" <<'TOML'
[workspace]
resolver = "2"

[package]
name = "infer-consumer"
version = "0.0.0"
edition = "2024"

[dependencies]
polyvoice = { path = "../..", default-features = false, features = ["infer"] }
peer = { path = "peer", optional = true }

[features]
transitive = ["dep:peer"]
direct = ["polyvoice/backend-tract"]
file = []
TOML

cat > "$work/src/lib.rs" <<'RS'
use polyvoice::fbank_onnx::SessionPoolError;
use polyvoice::FbankOnnxExtractor;
use std::sync::Arc;

pub type SpeakerEncoder = Arc<FbankOnnxExtractor>;

pub fn supplied<R: polyvoice::onnx::InferenceRuntime + 'static>(
    sessions: Vec<R>,
) -> Result<SpeakerEncoder, SessionPoolError> {
    FbankOnnxExtractor::from_runtimes(sessions, 256).map(Arc::new)
}

#[cfg(feature = "file")]
use polyvoice::fbank_onnx::FbankExtractorError;

#[cfg(feature = "file")]
pub fn load(path: &std::path::Path) -> Result<SpeakerEncoder, FbankExtractorError> {
    FbankOnnxExtractor::new(path, 256, 1, polyvoice::onnx::ExecutionProvider::Cpu).map(Arc::new)
}
RS

# Adapt the copied lockfile to the two local packages, then freeze it.
check=(cargo check --offline --quiet --manifest-path "$work/Cargo.toml" -p infer-consumer)
"${check[@]}"
echo "OK: supplied sessions with infer alone"
if "${check[@]}" --locked --features file 2>"$work/error"; then
    echo "FAIL: file constructor available without backend-tract" >&2
    exit 1
fi
grep -Eq 'error\[E0599\].*new.*FbankOnnxExtractor' "$work/error" || {
    cat "$work/error" >&2
    exit 1
}
echo "OK: removing the peer makes new unavailable"
for feature in transitive direct; do
    "${check[@]}" --locked --features "file,$feature"
    echo "OK: new and supplied sessions with $feature backend-tract"
done
