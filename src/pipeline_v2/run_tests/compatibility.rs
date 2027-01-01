use super::*;

struct Batch(Vec<Vec<f32>>);

impl Embedder for Batch {
    fn dim(&self) -> usize {
        2
    }
    fn embed(&self, _: &[f32]) -> Result<Vec<f32>, EmbedderError> {
        Ok(vec![1.0, 0.0])
    }
    fn embed_batch(&self, chunks: &[&[f32]]) -> Result<Vec<Vec<f32>>, EmbedderError> {
        assert_eq!(chunks.len(), 2);
        Ok(self.0.clone())
    }
}

fn batch_pipeline(values: &[f32]) -> Pipeline {
    pipeline_with_embedder(
        vec![
            raw_segment(0.0, 1.0, 0, false),
            raw_segment(2.0, 3.0, 0, false),
        ],
        Box::new(Batch(values.iter().map(|&x| vec![x, 0.0]).collect())),
    )
}

#[test]
fn default_pairs_the_common_prefix_and_skips_non_finite_rows() {
    let audio = vec![0.0; 48000];
    let sr = SampleRate::new(16000).unwrap();
    for (batch, starts) in [
        (vec![], vec![]),
        (vec![1.0], vec![0.0]),
        (vec![1.0; 3], vec![0.0, 2.0]),
        (vec![f32::NAN, f32::INFINITY], vec![]),
        (vec![f32::NAN, 1.0], vec![2.0]),
    ] {
        let p = batch_pipeline(&batch);
        for result in [
            p.run(&audio, sr).unwrap(),
            p.run_with_timings(&audio, sr).unwrap().0,
        ] {
            let actual: Vec<_> = result.turns.iter().map(|t| t.time.start).collect();
            assert_eq!(actual, starts, "batch {batch:?}");
        }
    }
}

#[test]
fn custom_clusterer_has_no_invented_model_name() {
    let p = batch_pipeline(&[1.0, 1.0]);
    let result = p
        .run(&vec![0.0; 48000], SampleRate::new(16000).unwrap())
        .unwrap();
    assert_eq!(result.provenance.profile, "custom");
    assert!(result.provenance.clusterer.is_empty());
}

#[test]
fn reconstruct_without_windows_uses_the_original_segmenter_by_default() {
    let mut p = batch_pipeline(&[1.0, 1.0]);
    p.config.experimental.reconstruct = true;
    let output = p
        .run(&vec![0.0; 48000], SampleRate::new(16000).unwrap())
        .unwrap();
    assert_eq!(output.turns.len(), 2);
}

#[test]
fn strict_batches_check_count_and_keep_source_positions() {
    let pcm = vec![0.0; 48000];
    let sr = SampleRate::new(16000).unwrap();
    for count in [0, 1, 3] {
        let mut p = batch_pipeline(&vec![1.0; count]);
        p.config.strict_inference = true;
        let err = p.run_with_timings(&pcm, sr).unwrap_err();
        assert!(
            matches!(err, PipelineError::Embedding(EmbedderError::InferenceFailed { detail })
            if detail == format!("embed_batch returned {count} embeddings for 2 units"))
        );
    }
    let mut p = batch_pipeline(&[f32::INFINITY, 1.0]);
    p.config.strict_inference = true;
    let result = p.run(&pcm, sr).unwrap();
    assert_eq!(result.turns.len(), 1);
    assert_eq!(result.turns[0].time.start, 2.0);
}

#[test]
fn strict_reconstruction_rejects_bad_batches_before_clustering() {
    let pcm = vec![0.0; 16000];
    for values in [vec![1.0], vec![f32::NAN; 2]] {
        let mut p = batch_pipeline(&values);
        p.config.strict_inference = true;
        let mut logits = vec![0.0; 70];
        for frame in logits.chunks_mut(7) {
            frame[4] = 10.0;
        }
        let window = WindowOutput::new(0.0, 1.0, logits, 10).unwrap();
        let err = p
            .run_reconstruct(&pcm, vec![window], StageTimings::default())
            .unwrap_err();
        assert!(matches!(
            err,
            PipelineError::Embedding(EmbedderError::InferenceFailed { .. })
        ));
    }
}
