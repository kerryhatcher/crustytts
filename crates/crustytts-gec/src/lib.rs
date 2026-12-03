//! T5-small ONNX grammar error correction.
//!
//! Provides a pluggable grammar error correction stage backed by a T5-small
//! model exported to ONNX. When the `onnx` feature is enabled, the corrector
//! loads the model and tokenizer and runs fully offline inference via ONNX
//! Runtime.
//!
//! Without the `onnx` feature, a no-op corrector is provided that passes
//! text through unchanged — useful for development or when the model isn't
//! available.
//!
//! # Model acquisition
//!
//! Download a pre-converted ONNX model from `HuggingFace`:
//!
//! ```bash
//! # T5-small (~240MB) — recommended
//! huggingface-cli download TeXlyre/grammar-t5-small-onnx \
//!   --local-dir ./models/grammar-t5-small-onnx
//!
//! # T5-base (~880MB) — higher quality, slower
//! huggingface-cli download onnx-community/t5-base-grammar-correction-ONNX \
//!   --local-dir ./models/t5-base-grammar-correction-ONNX
//! ```
//!
//! Set `CRUSTYTTS_GEC_MODEL` to the directory containing `model.onnx` and
//! `tokenizer.json`.
//!
//! # Example
//!
//! ```rust,ignore
//! use crustytts_gec::T5OnnxCorrector;
//! use crustytts_core::ProofingStage;
//!
//! let gec = T5OnnxCorrector::load("models/grammar-t5-small-onnx").unwrap();
//! let corrected = gec.proof("She go to the store every day.");
//! assert_eq!(corrected, "She goes to the store every day.");
//! ```

use crustytts_core::ProofingStage;

// ── GEC corrector trait ────────────────────────────────────────────────────────

/// A grammar error corrector.
///
/// Separate from [`ProofingStage`] so correctors can be used standalone or
/// wrapped in a pipeline.
pub trait GecCorrector: Send + Sync {
    /// Correct grammar, spelling, and punctuation in `text`.
    ///
    /// # Errors
    /// Returns an error when the implementation cannot perform the correction.
    fn correct(&self, text: &str) -> Result<String, GecError>;
}

/// Errors that can occur during GEC.
#[derive(Debug)]
pub enum GecError {
    /// The model file was not found.
    ModelNotFound(String),
    /// The model failed to load.
    ModelLoad(String),
    /// Tokenization failed.
    Tokenize(String),
    /// Inference failed.
    Inference(String),
    /// Detokenization failed.
    Detokenize(String),
}

impl std::fmt::Display for GecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GecError::ModelNotFound(m) => write!(f, "GEC model not found: {m}"),
            GecError::ModelLoad(m) => write!(f, "GEC model load failed: {m}"),
            GecError::Tokenize(m) => write!(f, "GEC tokenization failed: {m}"),
            GecError::Inference(m) => write!(f, "GEC inference failed: {m}"),
            GecError::Detokenize(m) => write!(f, "GEC detokenization failed: {m}"),
        }
    }
}

impl std::error::Error for GecError {}

// ── T5 ONNX corrector ──────────────────────────────────────────────────────────

#[cfg(feature = "onnx")]
mod onnx_impl {
    use super::{GecCorrector, GecError, ProofingStage};
    use ort::session::{Session, builder::GraphOptimizationLevel};
    use ort::value::Tensor;
    use std::path::Path;
    use std::sync::Mutex;
    use tokenizers::Tokenizer;

    /// A grammar error corrector backed by a T5-small ONNX model.
    ///
    /// Loads the model once and reuses it for all corrections. Thread-safe.
    pub struct T5OnnxCorrector {
        session: Mutex<Session>,
        tokenizer: Tokenizer,
        max_input_length: usize,
        max_output_length: usize,
    }

    impl T5OnnxCorrector {
        /// Load the model from `model_dir`.
        ///
        /// `model_dir` must contain `model.onnx` and `tokenizer.json`.
        ///
        /// # Errors
        /// Returns an error if a model asset is missing or cannot be loaded.
        pub fn load(model_dir: impl AsRef<Path>) -> Result<Self, GecError> {
            let model_dir = model_dir.as_ref();
            let model_path = model_dir.join("model.onnx");
            let tokenizer_path = model_dir.join("tokenizer.json");

            if !model_path.exists() {
                return Err(GecError::ModelNotFound(model_path.display().to_string()));
            }
            if !tokenizer_path.exists() {
                return Err(GecError::ModelNotFound(
                    tokenizer_path.display().to_string(),
                ));
            }

            let session = Session::builder()
                .map_err(|e| GecError::ModelLoad(e.to_string()))?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| GecError::ModelLoad(e.to_string()))?
                .with_intra_threads(1)
                .map_err(|e| GecError::ModelLoad(e.to_string()))?
                .commit_from_file(&model_path)
                .map_err(|e| GecError::ModelLoad(e.to_string()))?;

            let tokenizer = Tokenizer::from_file(&tokenizer_path)
                .map_err(|e| GecError::ModelLoad(format!("tokenizer: {e}")))?;

            Ok(Self {
                session: Mutex::new(session),
                tokenizer,
                max_input_length: 128,
                max_output_length: 128,
            })
        }

        /// Set the maximum input token length (default: 128).
        #[must_use]
        pub fn with_max_input_length(mut self, len: usize) -> Self {
            self.max_input_length = len;
            self
        }

        /// Set the maximum output token length (default: 128).
        #[must_use]
        pub fn with_max_output_length(mut self, len: usize) -> Self {
            self.max_output_length = len;
            self
        }

        /// Run the T5 model to correct `text`.
        fn run_model(&self, text: &str) -> Result<String, GecError> {
            // T5 expects a task prefix for GEC
            let input_text = format!("grammar: {text}");

            // Tokenize
            let encoding = self
                .tokenizer
                .encode(input_text, true)
                .map_err(|e| GecError::Tokenize(e.to_string()))?;

            let input_ids: Vec<i64> = encoding
                .get_ids()
                .iter()
                .take(self.max_input_length)
                .map(|&id| i64::from(id))
                .collect();

            let attention_mask: Vec<i64> = encoding
                .get_attention_mask()
                .iter()
                .take(self.max_input_length)
                .map(|&m| i64::from(m))
                .collect();

            // T5 emits logits, not token IDs. Greedily decode one token at a
            // time until EOS or the configured output limit is reached.
            let mut decoder_ids = vec![0_i64];
            let mut output_ids = Vec::new();
            let mut session = self
                .session
                .lock()
                .map_err(|_| GecError::Inference("model session lock poisoned".into()))?;
            for _ in 0..self.max_output_length {
                let input = Tensor::from_array(([1, input_ids.len()], input_ids.clone()))
                    .map_err(|e| GecError::Inference(e.to_string()))?;
                let mask = Tensor::from_array(([1, attention_mask.len()], attention_mask.clone()))
                    .map_err(|e| GecError::Inference(e.to_string()))?;
                let decoder = Tensor::from_array(([1, decoder_ids.len()], decoder_ids.clone()))
                    .map_err(|e| GecError::Inference(e.to_string()))?;
                let outputs = session
                    .run(ort::inputs![
                        "input_ids" => input,
                        "attention_mask" => mask,
                        "decoder_input_ids" => decoder,
                    ])
                    .map_err(|e| GecError::Inference(e.to_string()))?;
                let logits = outputs
                    .get("logits")
                    .ok_or_else(|| GecError::Inference("model has no logits output".into()))?;
                let (shape, values) = logits
                    .try_extract_tensor::<f32>()
                    .map_err(|e| GecError::Inference(e.to_string()))?;
                let next = next_token(shape, values)?;
                if next == 1 {
                    break;
                }
                output_ids.push(next);
                decoder_ids.push(i64::from(next));
            }

            // Decode
            let output_text = self
                .tokenizer
                .decode(&output_ids, true)
                .map_err(|e| GecError::Detokenize(e.to_string()))?;

            // Clean up: remove the task prefix if echoed, strip special tokens
            let cleaned = output_text
                .replace("<pad>", "")
                .replace("</s>", "")
                .replace("<unk>", "")
                .trim()
                .to_string();

            Ok(cleaned)
        }
    }

    fn next_token(shape: &[i64], values: &[f32]) -> Result<u32, GecError> {
        let vocabulary_size = match shape {
            [1, sequence, vocabulary] if *sequence > 0 && *vocabulary > 0 => {
                usize::try_from(*vocabulary).ok()
            }
            _ => None,
        }
        .filter(|&size| size <= values.len())
        .ok_or_else(|| GecError::Inference("invalid logits shape".into()))?;
        let next = values[values.len() - vocabulary_size..]
            .iter()
            .enumerate()
            .filter(|(_, value)| value.is_finite())
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(index, _)| index)
            .ok_or_else(|| GecError::Inference("logits contain no finite values".into()))?;
        u32::try_from(next).map_err(|_| GecError::Inference("token ID exceeds u32".into()))
    }

    impl GecCorrector for T5OnnxCorrector {
        fn correct(&self, text: &str) -> Result<String, GecError> {
            self.run_model(text)
        }
    }

    impl ProofingStage for T5OnnxCorrector {
        fn proof(&self, text: &str) -> String {
            match self.correct(text) {
                Ok(corrected) if !corrected.is_empty() => corrected,
                _ => text.to_string(),
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::next_token;

        #[test]
        fn selects_token_from_last_decoder_step() {
            assert_eq!(
                next_token(&[1, 2, 3], &[9.0, 1.0, 2.0, 0.0, 3.0, 2.0]).unwrap(),
                1
            );
        }

        #[test]
        fn rejects_invalid_or_non_finite_logits() {
            assert!(next_token(&[1, 0, 3], &[0.0; 3]).is_err());
            assert!(next_token(&[1, 1, 3], &[f32::NAN; 3]).is_err());
        }
    }
}

#[cfg(feature = "onnx")]
pub use onnx_impl::T5OnnxCorrector;

// ── no-op corrector (when ONNX feature is disabled) ────────────────────────────

/// A no-op corrector that passes text through unchanged.
///
/// Used when the `onnx` feature is disabled. This lets code compile and run
/// without the ONNX model, falling through to other stages in the pipeline.
pub struct NoOpCorrector;

impl GecCorrector for NoOpCorrector {
    fn correct(&self, text: &str) -> Result<String, GecError> {
        Ok(text.to_string())
    }
}

impl ProofingStage for NoOpCorrector {
    fn proof(&self, text: &str) -> String {
        text.to_string()
    }
}

// ── tests ───────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noop_corrector_passes_through() {
        let gec = NoOpCorrector;
        assert_eq!(gec.proof("anything"), "anything");
        assert_eq!(gec.correct("unchanged").unwrap(), "unchanged");
    }
}
