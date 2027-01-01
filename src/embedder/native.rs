//! WeSpeaker ResNet34 via `polyvoice-kernels` (no ONNX runtime).

use super::fbank::finish_embedding;
use super::{Embedder, EmbedderError};
use crate::features::{FbankExtractor, FbankWorkspace};
use polyvoice_kernels::{EMBED_DIM, ResNet34};
use std::path::{Path, PathBuf};

/// Hand-written WeSpeaker ResNet34 (256-d). Same fbank + CMVN + L2 as the
/// ONNX adapter; inference is the fused-BN graph in `polyvoice-kernels`.
pub struct ResNet34Native {
    net: ResNet34,
    fbank: FbankExtractor,
    path: PathBuf,
}

const PACK: usize = 8;

enum Job {
    One(usize),
    Many(Vec<usize>),
}

type Row = (usize, Result<Vec<f32>, EmbedderError>);

// Hold at most one pack per worker. Each clip uses one contiguous buffer.
#[derive(Default)]
struct Worker {
    work: FbankWorkspace,
    features: [Vec<f32>; PACK],
    rows: Vec<Row>,
}

impl ResNet34Native {
    /// Load weights from shipping `resnet34_int8.onnx` (initializers only).
    pub fn from_onnx_path(path: impl AsRef<Path>) -> Result<Self, EmbedderError> {
        let path = path.as_ref();
        let net = ResNet34::from_onnx_path(path).map_err(|e| EmbedderError::ModelIo {
            path: path.to_path_buf(),
            detail: e.to_string(),
        })?;
        Ok(Self {
            net,
            fbank: FbankExtractor::new(crate::features::FbankConfig::default()),
            path: path.to_path_buf(),
        })
    }

    pub fn model_path(&self) -> &Path {
        &self.path
    }

    fn prepare(
        &self,
        samples: &[f32],
        flat: &mut Vec<f32>,
        work: &mut FbankWorkspace,
    ) -> Result<usize, EmbedderError> {
        self.fbank
            .prepare_embedding_into(samples, flat, work)
            .map(|[_, frames, _]| frames)
            .map_err(|e| EmbedderError::InferenceFailed {
                detail: e.to_string(),
            })
    }

    fn embed_one(
        &self,
        samples: &[f32],
        flat: &mut Vec<f32>,
        work: &mut FbankWorkspace,
    ) -> Result<Vec<f32>, EmbedderError> {
        let n_frames = self.prepare(samples, flat, work)?;
        let embedding =
            self.net
                .embed_fbank(flat, n_frames)
                .map_err(|e| EmbedderError::InferenceFailed {
                    detail: e.to_string(),
                })?;
        finish_embedding(embedding, EMBED_DIM)
    }

    /// One packed forward failed: every clip that entered it gets this error.
    fn push_batch_inference_failure(local: &mut Vec<Row>, slots: &[usize], detail: &str) {
        for &idx in slots {
            local.push((
                idx,
                Err(EmbedderError::InferenceFailed {
                    detail: detail.to_string(),
                }),
            ));
        }
    }

    fn embed_pack(&self, audios: &[&[f32]], mut slots: Vec<usize>, worker: &mut Worker) {
        let mut frames = [0; PACK];
        let mut count = 0;
        slots.retain(|&slot| {
            match self.prepare(audios[slot], &mut worker.features[count], &mut worker.work) {
                Ok(n) => {
                    frames[count] = n;
                    count += 1;
                    true
                }
                Err(e) => {
                    worker.rows.push((slot, Err(e)));
                    false
                }
            }
        });
        if count == 0 {
            return;
        }
        let flat = worker.features.each_ref().map(Vec::as_slice);
        match self.net.embed_fbank_batch(&flat[..count], &frames[..count]) {
            Ok(embeddings) => {
                for (slot, embedding) in slots.into_iter().zip(embeddings) {
                    worker
                        .rows
                        .push((slot, finish_embedding(embedding, EMBED_DIM)));
                }
            }
            Err(e) => Self::push_batch_inference_failure(&mut worker.rows, &slots, &e.to_string()),
        }
    }

    fn run_worker(&self, jobs: &std::sync::Mutex<Vec<Job>>, audios: &[&[f32]]) -> Vec<Row> {
        let mut worker = Worker::default();
        loop {
            let job = match jobs.lock() {
                Ok(mut jobs) => jobs.pop(),
                Err(_) => break,
            };
            match job {
                Some(Job::One(i)) => {
                    let result =
                        self.embed_one(audios[i], &mut worker.features[0], &mut worker.work);
                    worker.rows.push((i, result));
                }
                Some(Job::Many(slots)) => self.embed_pack(audios, slots, &mut worker),
                None => break,
            }
        }
        worker.rows
    }

    fn jobs(&self, audios: &[&[f32]]) -> Vec<Job> {
        // Group by frame count from the PCM length so Job::Many still
        // batches same-T clips. Extract fbank inside the worker so a
        // long file does not hold every CMVN map at once.
        let mut groups: std::collections::HashMap<usize, Vec<usize>> =
            std::collections::HashMap::new();
        for (i, a) in audios.iter().enumerate() {
            groups
                .entry(self.fbank.frame_count(a.len()))
                .or_default()
                .push(i);
        }
        let mut jobs: Vec<Job> = Vec::new();
        for (t, slots) in groups {
            if slots.len() == 1 {
                jobs.push(Job::One(slots[0]));
            } else {
                // Long clips: n=8 NCHW maps thrash L2. Short clips keep
                // chunks(8) so one ResNet forward reuses W.
                let pack = if t >= 800 { 4 } else { PACK };
                for chunk in slots.chunks(pack) {
                    jobs.push(Job::Many(chunk.to_vec()));
                }
            }
        }
        jobs
    }

    fn worker_count(jobs: &[Job]) -> usize {
        // Unique-T clips cannot pack into Job::Many, so when most jobs are
        // Job::One the packed-batch default leaves a core idle; those
        // batches get one more serial worker. 3 still beats 2/4/8 for
        // packed batches on the Linux ARM VM: more thrash L2 on INT8
        // tiles, fewer leave cores idle. On many-core hosts (x86 servers)
        // the pool keeps scaling to 8 without that thrash, so the default
        // grows with core count instead of staying at 3.
        let ones = jobs.iter().filter(|j| matches!(j, Job::One(_))).count();
        let cores = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
        let cap = std::env::var("POLYVOICE_EMBED_THREADS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| {
                // Several files in flight: shrink the pool so jobs × workers
                // stays near core count. Embedding is the long stage of a
                // shared-pipeline run, so the divisor grows at half the rate
                // of the job count. The env override above keeps priority.
                let per_file = polyvoice_kernels::file_parallelism();
                (if ones * 2 > jobs.len() { 4 } else { 3 }
                    .max(cores / 3)
                    .clamp(1, 8)
                    / per_file.div_ceil(2))
                .max(1)
            })
            .max(1);
        cores.min(jobs.len()).min(cap)
    }

    fn run_jobs(&self, audios: &[&[f32]], jobs: Vec<Job>) -> Result<Vec<Vec<f32>>, EmbedderError> {
        let threads = Self::worker_count(&jobs);
        let jobs = std::sync::Mutex::new(jobs);
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..threads)
                .map(|_| scope.spawn(|| self.run_worker(&jobs, audios)))
                .collect();
            let mut out = vec![None; audios.len()];
            for handle in handles {
                let rows = handle.join().map_err(|_| EmbedderError::InferenceFailed {
                    detail: "native embed worker panicked".into(),
                })?;
                for (i, result) in rows {
                    out[i] = Some(result);
                }
            }
            out.into_iter()
                .map(|entry| {
                    entry.unwrap_or_else(|| {
                        Err(EmbedderError::InferenceFailed {
                            detail: "native embed dropped a clip".into(),
                        })
                    })
                })
                .collect()
        })
    }
}

impl Embedder for ResNet34Native {
    fn dim(&self) -> usize {
        EMBED_DIM
    }

    fn embed_batch(&self, audios: &[&[f32]]) -> Result<Vec<Vec<f32>>, EmbedderError> {
        if audios.len() <= 1 {
            return audios.iter().map(|a| self.embed(a)).collect();
        }
        let jobs = self.jobs(audios);
        // Single-file runs set intra-op width to 3 for this scope and restore
        // 1. Multi-file runs leave the process-wide count alone; the caller
        // owns it for the whole run, so one file finishing cannot shrink it.
        #[cfg(not(target_vendor = "apple"))]
        let own_intra = polyvoice_kernels::file_parallelism() == 1;
        #[cfg(not(target_vendor = "apple"))]
        if own_intra {
            polyvoice_kernels::set_intra_threads(3);
        }
        let result = self.run_jobs(audios, jobs);
        #[cfg(target_vendor = "apple")]
        if std::env::var_os("POLYVOICE_BNNS_PROF").is_some() {
            let (c, h, ns) = polyvoice_kernels::bnns_prof();
            eprintln!(
                "bnns prof creates={c} hits={h} create_ms={:.1}",
                ns as f64 / 1e6
            );
        }
        #[cfg(not(target_vendor = "apple"))]
        if own_intra {
            polyvoice_kernels::set_intra_threads(1);
        }
        result
    }

    fn embed(&self, samples: &[f32]) -> Result<Vec<f32>, EmbedderError> {
        self.embed_one(samples, &mut Vec::new(), &mut FbankWorkspace::default())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod batch_tests {
    use super::*;
    use std::path::Path;

    fn sine_pcm(secs: f32) -> Vec<f32> {
        let n = (secs * 16_000.0) as usize;
        (0..n)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                0.3 * (2.0 * std::f32::consts::PI * 300.0 * t).sin()
            })
            .collect()
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn embed_batch_matches_sequential() {
        let path = Path::new("models/int8/resnet34_int8.onnx");
        if !path.is_file() {
            eprintln!("skip: resnet34_int8.onnx missing");
            return;
        }
        let native = ResNet34Native::from_onnx_path(path).unwrap();
        let a = sine_pcm(0.6);
        let b = sine_pcm(0.8);
        let seq = [
            native.embed(&a).unwrap(),
            native.embed(&b).unwrap(),
            native.embed(&a).unwrap(),
        ];
        let batch = native.embed_batch(&[&a, &b, &a]).unwrap();
        assert_eq!(batch.len(), 3);
        for (i, (s, t)) in seq.iter().zip(batch.iter()).enumerate() {
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&x, &y) in s.iter().zip(t.iter()) {
                dot += f64::from(x) * f64::from(y);
                na += f64::from(x) * f64::from(x);
                nb += f64::from(y) * f64::from(y);
            }
            let c = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
            assert!(c > 0.999, "batch[{i}] cosine={c}");
        }
    }

    #[test]
    fn batch_inference_failure_is_copied_onto_every_slot() {
        let detail = "non-finite activation";
        let mut local = Vec::new();
        ResNet34Native::push_batch_inference_failure(&mut local, &[4, 1, 9], detail);
        assert_eq!(local.len(), 3);
        for (i, (idx, res)) in local.iter().enumerate() {
            assert_eq!(*idx, [4, 1, 9][i]);
            match res {
                Err(EmbedderError::InferenceFailed { detail: got }) => {
                    assert_eq!(got, detail);
                }
                other => panic!("expected InferenceFailed, got {other:?}"),
            }
        }
    }
}
