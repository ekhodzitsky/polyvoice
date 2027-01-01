//! Output handling shared by speaker embedding engines.
use super::EmbedderError;
use crate::utils::l2_normalize;

/// Check the model output length and normalize its values in place.
///
/// A dimension mismatch leaves the buffer unchanged. A non-finite L2 norm
/// zeroes the vector. Norms at or below `1e-8` leave finite values unchanged.
///
/// ```
/// let mut output = [3.0, 4.0];
/// polyvoice::embedder::normalize_embedding(&mut output, 2)?;
/// assert_eq!(output, [0.6, 0.8]);
/// # Ok::<(), polyvoice::EmbedderError>(())
/// ```
pub fn normalize_embedding(data: &mut [f32], expected: usize) -> Result<(), EmbedderError> {
    if data.len() != expected {
        return Err(EmbedderError::DimMismatch {
            expected,
            actual: data.len(),
        });
    }
    l2_normalize(data);
    Ok(())
}

#[cfg(any(feature = "infer", feature = "embedder-native"))]
pub(crate) fn finish_embedding(
    mut data: Vec<f32>,
    expected: usize,
) -> Result<Vec<f32>, EmbedderError> {
    normalize_embedding(&mut data, expected)?;
    Ok(data)
}
