//! T5 ONNX grammar correction using split encoder and decoder graphs.
//!
//! With the `onnx` feature, inference runs offline. Without it, use
//! [`NoOpCorrector`] to pass text through unchanged.
//!
//! # Model acquisition
//!
//! The default model is `onnx-community/t5-base-grammar-correction-ONNX`,
//! pinned to revision `9ca3b14b1021c3c87126bb1cf6b4b3847081fbe7`.
//!
//! ```bash
//! hf download onnx-community/t5-base-grammar-correction-ONNX onnx/encoder_model.onnx onnx/decoder_model.onnx tokenizer.json \
//!   --revision 9ca3b14b1021c3c87126bb1cf6b4b3847081fbe7 --local-dir "$PWD/models/t5-base-grammar-correction-onnx"
//! ```
//!
//! Graphs may be in the model directory or its `onnx/` subdirectory;
//! `tokenizer.json` must be at the root. The encoder requires `input_ids` and
//! `attention_mask`, and returns `last_hidden_state`. The decoder requires
//! `input_ids`, `encoder_attention_mask`, and `encoder_hidden_states`, and
//! returns `logits`. Cache and merged decoder graphs are not supported.
//!
//! The default prompt is `grammar: ` for the model above. For example,
//! `She go to the store every day.` becomes `She goes to the store every day.`
//! The full encoded input, including prompt
//! and EOS, is rejected if it exceeds `max_input_length`; it is never truncated.
//! Split long text into sentences before correction. Greedy decoding runs
//! without a KV cache and may produce different results from beam search.
//!
//! ```rust,no_run
//! # #[cfg(feature = "onnx")]
//! # {
//! use crustytts_gec::T5OnnxCorrector;
//! use crustytts_core::ProofingStage;
//! let gec = T5OnnxCorrector::load("models/t5-base-grammar-correction-onnx").unwrap();
//! let corrected = gec.proof("She go to the store every day.");
//! # }
//! ```

use crustytts_core::ProofingStage;

mod decode;

// ── GEC corrector trait ────────────────────────────────────────────────────────

/// A grammar error corrector.
///
/// Separate from [`ProofingStage`] so correctors can be used standalone or
/// wrapped in a pipeline.
pub trait GecCorrector: Send + Sync {
    /// Correct grammar, spelling, and punctuation in `text`.
    ///
    /// # Errors
    /// Returns an error if correction cannot be completed.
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
    /// Decoding reached the output token limit without an end-of-sequence token.
    DecodeLimit(usize),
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
            GecError::DecodeLimit(max_new) => write!(
                f,
                "GEC inference failed: decoder reached max_new ({max_new}) without EOS"
            ),
            GecError::Detokenize(m) => write!(f, "GEC detokenization failed: {m}"),
        }
    }
}

impl std::error::Error for GecError {}

// ── T5 ONNX corrector ──────────────────────────────────────────────────────────

#[cfg(feature = "onnx")]
mod onnx_impl {
    use super::{GecCorrector, GecError, ProofingStage, decode};
    use ort::{
        inputs,
        session::{Session, builder::GraphOptimizationLevel},
        value::Tensor,
    };
    use std::{
        path::{Path, PathBuf},
        sync::{
            Mutex,
            atomic::{AtomicBool, AtomicU64, Ordering},
        },
    };
    use tokenizers::Tokenizer;

    struct ModelFiles {
        encoder: PathBuf,
        decoder: PathBuf,
        tokenizer: PathBuf,
    }
    fn resolve_files(dir: &Path) -> Result<ModelFiles, GecError> {
        fn graph(dir: &Path, name: &str) -> Result<PathBuf, GecError> {
            let top = dir.join(name);
            if top.is_file() {
                return Ok(top);
            }
            let nested = dir.join("onnx").join(name);
            if nested.is_file() {
                return Ok(nested);
            }
            Err(GecError::ModelNotFound(top.display().to_string()))
        }
        let encoder = graph(dir, "encoder_model.onnx")?;
        let decoder = graph(dir, "decoder_model.onnx")?;
        let tokenizer = dir.join("tokenizer.json");
        if !tokenizer.is_file() {
            return Err(GecError::ModelNotFound(tokenizer.display().to_string()));
        }
        Ok(ModelFiles {
            encoder,
            decoder,
            tokenizer,
        })
    }
    fn session(path: &Path) -> Result<Session, GecError> {
        Session::builder()
            .map_err(|e| GecError::ModelLoad(e.to_string()))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| GecError::ModelLoad(e.to_string()))?
            .with_intra_threads(1)
            .map_err(|e| GecError::ModelLoad(e.to_string()))?
            .commit_from_file(path)
            .map_err(|e| GecError::ModelLoad(format!("{}: {e}", path.display())))
    }
    fn load_tokenizer(path: &Path) -> Result<Tokenizer, GecError> {
        let mut tokenizer = Tokenizer::from_file(path)
            .map_err(|e| GecError::ModelLoad(format!("tokenizer: {e}")))?;
        tokenizer
            .with_truncation(None)
            .map_err(|e| GecError::ModelLoad(format!("tokenizer: {e}")))?;
        Ok(tokenizer)
    }

    fn encode_input(
        tokenizer: &Tokenizer,
        text: &str,
        max_len: usize,
    ) -> Result<(Vec<i64>, Vec<i64>), GecError> {
        let encoded = tokenizer
            .encode(text, true)
            .map_err(|e| GecError::Tokenize(e.to_string()))?;
        let ids: Vec<i64> = encoded.get_ids().iter().map(|&v| i64::from(v)).collect();
        decode::check_input_len(ids.len(), max_len)?;
        let mask = encoded
            .get_attention_mask()
            .iter()
            .map(|&v| i64::from(v))
            .collect();
        Ok((ids, mask))
    }
    /// A thread-safe grammar corrector backed by split T5 ONNX graphs.
    pub struct T5OnnxCorrector {
        encoder: Mutex<Session>,
        decoder: Mutex<Session>,
        tokenizer: Tokenizer,
        max_input_length: usize,
        max_output_length: usize,
        prefix: String,
        start_id: i64,
        eos_id: i64,
        error_fallbacks: AtomicU64,
        warned: AtomicBool,
    }
    impl T5OnnxCorrector {
        /// Load encoder and decoder graphs from the directory or its `onnx` subdirectory.
        /// The tokenizer must be at the directory root.
        ///
        /// # Errors
        /// Returns an error if model files cannot be loaded or their inputs are incompatible.
        pub fn load(model_dir: impl AsRef<Path>) -> Result<Self, GecError> {
            let files = resolve_files(model_dir.as_ref())?;
            let encoder = session(&files.encoder)?;
            let decoder = session(&files.decoder)?;
            for (session, path, check) in [
                (
                    &encoder,
                    &files.encoder,
                    decode::check_encoder_io as fn(&[&str], &[&str]) -> Result<(), GecError>,
                ),
                (&decoder, &files.decoder, decode::check_decoder_io),
            ] {
                let inputs: Vec<_> = session
                    .inputs()
                    .iter()
                    .map(ort::value::Outlet::name)
                    .collect();
                let outputs: Vec<_> = session
                    .outputs()
                    .iter()
                    .map(ort::value::Outlet::name)
                    .collect();
                check(&inputs, &outputs)
                    .map_err(|e| GecError::ModelLoad(format!("{}: {e}", path.display())))?;
            }
            let tokenizer = load_tokenizer(&files.tokenizer)?;
            let start_id = i64::from(tokenizer.token_to_id("<pad>").unwrap_or(0));
            let eos_id = i64::from(tokenizer.token_to_id("</s>").unwrap_or(1));
            Ok(Self {
                encoder: Mutex::new(encoder),
                decoder: Mutex::new(decoder),
                tokenizer,
                max_input_length: 128,
                max_output_length: 128,
                prefix: "grammar: ".into(),
                start_id,
                eos_id,
                error_fallbacks: AtomicU64::new(0),
                warned: AtomicBool::new(false),
            })
        }
        /// Set the task prefix supplied to the model.
        #[must_use]
        pub fn with_prefix(mut self, prefix: impl Into<String>) -> Self {
            self.prefix = prefix.into();
            self
        }
        /// Set the input token limit; longer input is rejected.
        #[must_use]
        pub fn with_max_input_length(mut self, len: usize) -> Self {
            self.max_input_length = len;
            self
        }
        /// Set the maximum number of generated tokens.
        #[must_use]
        pub fn with_max_output_length(mut self, len: usize) -> Self {
            self.max_output_length = len;
            self
        }
        /// Number of errors for which `proof` returned the original text.
        pub fn error_fallback_count(&self) -> u64 {
            self.error_fallbacks.load(Ordering::Relaxed)
        }
        fn run_model(&self, text: &str) -> Result<String, GecError> {
            if self.max_output_length == 0 {
                return Ok(String::new());
            }
            let (ids, mask) = encode_input(
                &self.tokenizer,
                &format!("{}{text}", self.prefix),
                self.max_input_length,
            )?;
            let len = ids.len();
            let infer = |e: ort::Error| GecError::Inference(e.to_string());
            let (shape, hidden) = {
                let mut encoder = self
                    .encoder
                    .lock()
                    .map_err(|e| GecError::Inference(e.to_string()))?;
                let outputs = encoder.run(inputs!["input_ids" => Tensor::from_array(([1, len], ids)).map_err(infer)?, "attention_mask" => Tensor::from_array(([1, len], mask.clone())).map_err(infer)?]).map_err(infer)?;
                let (shape, data) = outputs["last_hidden_state"]
                    .try_extract_tensor::<f32>()
                    .map_err(infer)?;
                decode::last_row(shape, data, len)?;
                (shape.to_vec(), data.to_vec())
            };
            let mut decoder = self
                .decoder
                .lock()
                .map_err(|e| GecError::Inference(e.to_string()))?;
            let generated = decode::greedy_decode(
                self.start_id,
                self.eos_id,
                self.max_output_length,
                |prefix| {
                    let outputs = decoder.run(inputs!["input_ids" => Tensor::from_array(([1, prefix.len()], prefix.to_vec())).map_err(infer)?, "encoder_attention_mask" => Tensor::from_array(([1, len], mask.clone())).map_err(infer)?, "encoder_hidden_states" => Tensor::from_array((shape.clone(), hidden.clone())).map_err(infer)?]).map_err(infer)?;
                    let (shape, data) = outputs["logits"]
                        .try_extract_tensor::<f32>()
                        .map_err(infer)?;
                    Ok(decode::last_row(shape, data, prefix.len())?.to_vec())
                },
            )?;
            let ids: Vec<u32> = generated
                .into_iter()
                .map(|id| u32::try_from(id).map_err(|e| GecError::Detokenize(e.to_string())))
                .collect::<Result<_, _>>()?;
            Ok(self
                .tokenizer
                .decode(&ids, true)
                .map_err(|e| GecError::Detokenize(e.to_string()))?
                .trim()
                .to_owned())
        }
    }
    impl GecCorrector for T5OnnxCorrector {
        fn correct(&self, text: &str) -> Result<String, GecError> {
            self.run_model(text)
        }
    }
    impl ProofingStage for T5OnnxCorrector {
        fn proof(&self, text: &str) -> String {
            let result = self.correct(text);
            if let Err(e) = &result
                && !self.warned.swap(true, Ordering::Relaxed)
            {
                eprintln!("crustytts-gec: correction failed, using original text: {e}");
            }
            decode::proof_or_original(result, text, &self.error_fallbacks)
        }
    }
    #[cfg(test)]
    mod tests {
        use super::*;
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        struct TempDir(PathBuf);
        impl TempDir {
            fn new() -> Self {
                let path = std::env::temp_dir().join(format!(
                    "crustytts-gec-{}-{}",
                    std::process::id(),
                    NEXT.fetch_add(1, Ordering::Relaxed)
                ));
                std::fs::create_dir_all(path.join("onnx")).unwrap();
                for file in [
                    "onnx/encoder_model.onnx",
                    "onnx/decoder_model.onnx",
                    "tokenizer.json",
                ] {
                    std::fs::write(path.join(file), b"garbage").unwrap();
                }
                Self(path)
            }
        }
        impl Drop for TempDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        #[test]
        fn loaded_tokenizer_does_not_truncate_overlong_input() {
            use tokenizers::{
                TruncationParams, models::wordlevel::WordLevel,
                pre_tokenizers::whitespace::Whitespace,
            };

            let temp = TempDir::new();
            let mut tokenizer = Tokenizer::new(
                WordLevel::builder()
                    .vocab(
                        [("[UNK]".to_owned(), 0), ("word".to_owned(), 1)]
                            .into_iter()
                            .collect(),
                    )
                    .unk_token("[UNK]".into())
                    .build()
                    .unwrap(),
            );
            tokenizer.with_pre_tokenizer(Some(Whitespace {}));
            tokenizer
                .with_truncation(Some(TruncationParams {
                    max_length: 2,
                    ..Default::default()
                }))
                .unwrap();
            let path = temp.0.join("tokenizer.json");
            tokenizer.save(&path, false).unwrap();
            assert_eq!(
                Tokenizer::from_file(&path)
                    .unwrap()
                    .encode("word word word", true)
                    .unwrap()
                    .len(),
                2
            );
            let loaded = load_tokenizer(&path).unwrap();
            assert!(matches!(
                encode_input(&loaded, "word word word", 2),
                Err(GecError::Tokenize(_))
            ));
            assert_eq!(encode_input(&loaded, "word word", 2).unwrap().0.len(), 2);
        }
        #[test]
        fn encode_input_preserves_padding_attention_mask() {
            use tokenizers::{PaddingParams, PaddingStrategy, models::wordlevel::WordLevel};

            let mut tokenizer = Tokenizer::new(
                WordLevel::builder()
                    .vocab(
                        [("[UNK]".to_owned(), 0), ("word".to_owned(), 1)]
                            .into_iter()
                            .collect(),
                    )
                    .unk_token("[UNK]".into())
                    .build()
                    .unwrap(),
            );
            tokenizer.with_padding(Some(PaddingParams {
                strategy: PaddingStrategy::Fixed(4),
                ..Default::default()
            }));
            let (ids, mask) = encode_input(&tokenizer, "word", 4).unwrap();
            assert_eq!(ids.len(), 4);
            assert_eq!(mask, [1, 0, 0, 0]);
        }
        #[test]
        fn load_missing_dir_is_model_not_found() {
            let temp = TempDir::new();
            assert!(matches!(
                T5OnnxCorrector::load(temp.0.join("missing")),
                Err(GecError::ModelNotFound(_))
            ));
        }
        #[test]
        fn resolve_files_finds_hf_onnx_subdir() {
            let temp = TempDir::new();
            let files = resolve_files(&temp.0).unwrap();
            assert_eq!(files.encoder, temp.0.join("onnx/encoder_model.onnx"));
            assert_eq!(files.decoder, temp.0.join("onnx/decoder_model.onnx"));
            for name in ["encoder_model.onnx", "decoder_model.onnx"] {
                std::fs::write(temp.0.join(name), b"top").unwrap();
            }
            let files = resolve_files(&temp.0).unwrap();
            assert_eq!(files.encoder, temp.0.join("encoder_model.onnx"));
            assert_eq!(files.decoder, temp.0.join("decoder_model.onnx"));
        }
        #[test]
        fn load_corrupt_file_is_model_load() {
            let temp = TempDir::new();
            assert!(matches!(
                T5OnnxCorrector::load(&temp.0),
                Err(GecError::ModelLoad(_))
            ));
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
