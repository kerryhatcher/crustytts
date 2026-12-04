#![cfg(feature = "onnx")]
use crustytts_core::ProofingStage;
use crustytts_gec::{GecCorrector, GecError, T5OnnxCorrector};
use std::path::PathBuf;

fn model() -> Option<T5OnnxCorrector> {
    let required = std::env::var_os("CRUSTYTTS_GEC_REQUIRE_MODEL").is_some();
    let dir = match std::env::var_os("CRUSTYTTS_GEC_MODEL") {
        Some(d) => PathBuf::from(d),
        None if required => {
            panic!("CRUSTYTTS_GEC_REQUIRE_MODEL is set but CRUSTYTTS_GEC_MODEL is not")
        }
        None => {
            eprintln!("skip: CRUSTYTTS_GEC_MODEL unset");
            return None;
        }
    };
    let missing: Vec<_> = ["encoder_model.onnx", "decoder_model.onnx"]
        .into_iter()
        .filter(|name| !dir.join(name).is_file() && !dir.join("onnx").join(name).is_file())
        .chain(std::iter::once("tokenizer.json").filter(|name| !dir.join(name).is_file()))
        .collect();
    if !missing.is_empty() {
        assert!(!required, "model files missing: {missing:?}");
        eprintln!("skip: model files missing: {missing:?}");
        return None;
    }
    Some(T5OnnxCorrector::load(&dir).expect("model files present but failed to load"))
}
#[test]
#[ignore = "needs CRUSTYTTS_GEC_MODEL"]
fn corrects_subject_verb_agreement() {
    let Some(model) = model() else { return };
    const PROMPT: &str = "grammar: ";
    const INPUT: &str = "She go to the store every day.";
    let out = model.correct(INPUT).unwrap();
    assert_eq!(out, "She goes to the store every day.");
    eprintln!("ASSERTED prompt={PROMPT:?} input={INPUT:?} output={out:?}");
}
#[test]
#[ignore = "needs CRUSTYTTS_GEC_MODEL"]
fn already_correct_text_is_stable() {
    let Some(model) = model() else { return };
    let input = "She goes to the store every day.";
    assert_eq!(model.correct(input).unwrap(), input);
}
#[test]
#[ignore = "needs CRUSTYTTS_GEC_MODEL"]
fn over_limit_input_proof_returns_original() {
    let Some(model) = model() else { return };
    let model = model.with_max_input_length(4);
    let input = "She go to the store every day.";
    assert!(matches!(model.correct(input), Err(GecError::Tokenize(_))));
    assert_eq!(model.proof(input), input);
    assert_eq!(model.error_fallback_count(), 1);
}
#[test]
#[ignore = "needs CRUSTYTTS_GEC_MODEL"]
fn output_limit_returns_error() {
    let Some(model) = model() else { return };
    assert!(matches!(
        model
            .with_max_output_length(3)
            .correct("She go to the store every day."),
        Err(GecError::DecodeLimit(3))
    ));
}
