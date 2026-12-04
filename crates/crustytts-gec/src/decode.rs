#![cfg_attr(not(feature = "onnx"), allow(dead_code))]

use crate::GecError;
use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) const ENCODER_INPUTS: [&str; 2] = ["input_ids", "attention_mask"];
pub(crate) const DECODER_INPUTS: [&str; 3] = [
    "encoder_attention_mask",
    "input_ids",
    "encoder_hidden_states",
];

fn check_io(
    inputs: &[&str],
    outputs: &[&str],
    expected: &[&str],
    output: &str,
) -> Result<(), GecError> {
    if inputs.len() != expected.len()
        || !expected.iter().all(|name| inputs.contains(name))
        || !outputs.contains(&output)
    {
        return Err(GecError::ModelLoad(format!(
            "inputs found {inputs:?}, expected {expected:?}; outputs found {outputs:?}, required {output}"
        )));
    }
    Ok(())
}
pub(crate) fn check_encoder_io(inputs: &[&str], outputs: &[&str]) -> Result<(), GecError> {
    check_io(inputs, outputs, &ENCODER_INPUTS, "last_hidden_state")
}
pub(crate) fn check_decoder_io(inputs: &[&str], outputs: &[&str]) -> Result<(), GecError> {
    check_io(inputs, outputs, &DECODER_INPUTS, "logits")
}
pub(crate) fn check_input_len(len: usize, max: usize) -> Result<(), GecError> {
    if len > max {
        return Err(GecError::Tokenize(format!(
            "input is {len} tokens; max_input_length is {max}"
        )));
    }
    Ok(())
}
pub(crate) fn last_row<'a>(
    shape: &[i64],
    data: &'a [f32],
    prefix_len: usize,
) -> Result<&'a [f32], GecError> {
    if prefix_len == 0 {
        return Err(GecError::Inference("empty decoder prefix".into()));
    }
    let invalid = || {
        GecError::Inference(format!(
            "invalid tensor shape {shape:?} or data length {}",
            data.len()
        ))
    };
    if shape.len() != 3
        || shape[0] != 1
        || i64::try_from(prefix_len).ok() != Some(shape[1])
        || shape[2] <= 0
    {
        return Err(invalid());
    }
    let vocab = usize::try_from(shape[2]).map_err(|_| invalid())?;
    let start = prefix_len
        .checked_sub(1)
        .and_then(|n| n.checked_mul(vocab))
        .ok_or_else(invalid)?;
    let end = start.checked_add(vocab).ok_or_else(invalid)?;
    let expected = prefix_len.checked_mul(vocab).ok_or_else(invalid)?;
    if data.len() != expected {
        return Err(invalid());
    }
    data.get(start..end).ok_or_else(invalid)
}
pub(crate) fn argmax(row: &[f32]) -> Option<usize> {
    let mut best: Option<(usize, f32)> = None;
    for (i, &v) in row.iter().enumerate() {
        if !v.is_nan() && best.is_none_or(|(_, b)| v > b) {
            best = Some((i, v));
        }
    }
    best.map(|(i, _)| i)
}
pub(crate) fn greedy_decode<F>(
    start: i64,
    eos: i64,
    max_new: usize,
    mut step: F,
) -> Result<Vec<i64>, GecError>
where
    F: FnMut(&[i64]) -> Result<Vec<f32>, GecError>,
{
    let mut prefix = vec![start];
    let mut out = Vec::new();
    while out.len() < max_new {
        let row = step(&prefix)?;
        let token = argmax(&row).ok_or_else(|| GecError::Inference("empty logits".into()))?;
        let token = i64::try_from(token).map_err(|e| GecError::Inference(e.to_string()))?;
        if token == eos {
            return Ok(out);
        }
        out.push(token);
        prefix.push(token);
    }
    Err(GecError::DecodeLimit(max_new))
}
pub(crate) fn proof_or_original(
    result: Result<String, GecError>,
    original: &str,
    errors: &AtomicU64,
) -> String {
    match result {
        Err(_) => {
            errors.fetch_add(1, Ordering::Relaxed);
            original.to_owned()
        }
        Ok(s) if s.is_empty() => original.to_owned(),
        Ok(s) => s,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn encoder_io_accepts_optimum_names() {
        for i in [
            ["attention_mask", "input_ids"],
            ["input_ids", "attention_mask"],
        ] {
            assert!(check_encoder_io(&i, &["last_hidden_state"]).is_ok());
        }
    }
    #[test]
    fn encoder_io_rejects_missing_or_extra_input() {
        for i in [
            &["input_ids"][..],
            &["input_ids", "attention_mask", "token_type_ids"][..],
        ] {
            assert!(matches!(
                check_encoder_io(i, &["last_hidden_state"]),
                Err(GecError::ModelLoad(_))
            ));
        }
        assert!(check_encoder_io(&ENCODER_INPUTS, &[]).is_err());
    }
    #[test]
    fn decoder_io_accepts_pinned_exports() {
        assert!(
            check_decoder_io(
                &DECODER_INPUTS,
                &["logits", "present.0.decoder.key", "present.0.encoder.key"]
            )
            .is_ok()
        );
        assert!(
            check_decoder_io(
                &[
                    "input_ids",
                    "encoder_hidden_states",
                    "encoder_attention_mask"
                ],
                &["logits"]
            )
            .is_ok()
        );
    }
    #[test]
    fn decoder_io_rejects_cache_inputs() {
        for extra in ["past_key_values.0.decoder.key", "use_cache_branch"] {
            let mut i = DECODER_INPUTS.to_vec();
            i.push(extra);
            assert!(check_decoder_io(&i, &["logits"]).is_err());
        }
    }
    #[test]
    fn decoder_io_rejects_missing() {
        let e = check_decoder_io(&["input_ids", "encoder_hidden_states"], &["logits"])
            .unwrap_err()
            .to_string();
        assert!(e.contains("encoder_attention_mask") && e.contains("input_ids"));
        assert!(check_decoder_io(&DECODER_INPUTS, &[]).is_err());
    }
    #[test]
    fn input_len_zero_limit() {
        assert!(matches!(check_input_len(1, 0), Err(GecError::Tokenize(_))));
        assert!(check_input_len(0, 0).is_ok());
    }
    #[test]
    fn input_len_exact_limit() {
        assert!(check_input_len(128, 128).is_ok());
    }
    #[test]
    fn input_len_over_limit() {
        let e = check_input_len(129, 128).unwrap_err().to_string();
        assert!(e.contains("129") && e.contains("128"));
    }
    #[test]
    fn last_row_picks_last_position() {
        let v: Vec<f32> = (0_u8..12).map(f32::from).collect();
        assert_eq!(last_row(&[1, 3, 4], &v, 3).unwrap(), &[8., 9., 10., 11.]);
    }
    #[test]
    fn last_row_rejects_wrong_rank() {
        for shape in [&[3, 4][..], &[1, 1, 3, 4][..]] {
            assert!(last_row(shape, &[0.; 12], 3).is_err());
        }
    }
    #[test]
    fn last_row_rejects_batch() {
        assert!(last_row(&[2, 3, 4], &[0.; 24], 3).is_err());
    }
    #[test]
    fn last_row_rejects_transposed() {
        assert!(last_row(&[1, 4, 3], &[0.; 12], 3).is_err());
    }
    #[test]
    fn last_row_rejects_zero_vocab_and_len_mismatch() {
        assert!(last_row(&[1, 3, 0], &[], 3).is_err());
        assert!(last_row(&[1, 3, 4], &[0.; 11], 3).is_err());
    }
    #[test]
    fn last_row_huge_dims_no_overflow() {
        assert!(last_row(&[1, 3, i64::MAX], &[], 3).is_err());
    }
    #[test]
    fn last_row_rejects_zero_prefix() {
        assert!(matches!(
            last_row(&[1, 0, 4], &[], 0),
            Err(GecError::Inference(_))
        ));
    }
    #[test]
    fn argmax_picks_max() {
        assert_eq!(argmax(&[0.1, 3., -1.]), Some(1));
    }
    #[test]
    fn argmax_ties_pick_first() {
        assert_eq!(argmax(&[2., 2.]), Some(0));
    }
    #[test]
    fn argmax_empty_and_nan() {
        assert_eq!(argmax(&[]), None);
        assert_eq!(argmax(&[f32::NAN, 1.]), Some(1));
        assert_eq!(argmax(&[f32::NAN]), None);
    }
    fn row(id: usize) -> Vec<f32> {
        let mut r = vec![0.; 10];
        r[id] = 1.;
        r
    }
    #[test]
    fn greedy_stops_at_eos() {
        let mut calls = 0;
        let out = greedy_decode(0, 1, 10, |p| {
            assert_eq!(p, [&[0][..], &[0, 5][..], &[0, 5, 7][..]][calls]);
            let r = row([5, 7, 1][calls]);
            calls += 1;
            Ok(r)
        })
        .unwrap();
        assert_eq!(out, [5, 7]);
        assert_eq!(calls, 3);
    }
    #[test]
    fn greedy_respects_max_new() {
        let mut calls = 0;
        let result = greedy_decode(0, 1, 4, |_| {
            calls += 1;
            Ok(row(5))
        });
        assert!(matches!(result, Err(GecError::DecodeLimit(4))));
        assert_eq!(calls, 4);
    }
    #[test]
    fn greedy_max_zero() {
        assert!(matches!(
            greedy_decode(0, 1, 0, |_| panic!("called")),
            Err(GecError::DecodeLimit(0))
        ));
    }
    #[test]
    fn greedy_immediate_eos() {
        assert_eq!(
            greedy_decode(0, 1, 5, |_| Ok(row(1))).unwrap(),
            [] as [i64; 0]
        );
    }
    #[test]
    fn greedy_propagates_step_error() {
        let mut n = 0;
        assert!(matches!(
            greedy_decode(0, 1, 5, |_| {
                n += 1;
                if n == 2 {
                    Err(GecError::Inference("failed".into()))
                } else {
                    Ok(row(5))
                }
            }),
            Err(GecError::Inference(_))
        ));
        assert_eq!(n, 2);
    }
    #[test]
    fn greedy_empty_logits_is_error() {
        assert!(matches!(
            greedy_decode(0, 1, 1, |_| Ok(vec![])),
            Err(GecError::Inference(_))
        ));
    }
    #[test]
    fn greedy_uses_given_ids() {
        assert_eq!(
            greedy_decode(9, 3, 5, |p| {
                assert_eq!(p, &[9]);
                Ok(row(3))
            })
            .unwrap(),
            [] as [i64; 0]
        );
    }
    #[test]
    fn proof_error_returns_original_and_counts() {
        let c = AtomicU64::new(0);
        for n in 1..=2 {
            assert_eq!(
                proof_or_original(Err(GecError::Tokenize("bad".into())), "She go.", &c),
                "She go."
            );
            assert_eq!(c.load(Ordering::Relaxed), n);
        }
    }
    #[test]
    fn proof_truncated_decode_returns_original_and_counts() {
        let errors = AtomicU64::new(0);
        let result = greedy_decode(0, 1, 2, |_| Ok(row(5)))
            .map(|tokens| format!("partial correction: {tokens:?}"));
        assert_eq!(proof_or_original(result, "She go.", &errors), "She go.");
        assert_eq!(errors.load(Ordering::Relaxed), 1);
    }
    #[test]
    fn proof_empty_success_returns_original_without_count() {
        let c = AtomicU64::new(0);
        assert_eq!(
            proof_or_original(Ok(String::new()), "original", &c),
            "original"
        );
        assert_eq!(c.load(Ordering::Relaxed), 0);
    }
    #[test]
    fn proof_success_passes_through() {
        let c = AtomicU64::new(0);
        assert_eq!(
            proof_or_original(Ok("She goes.".into()), "She go.", &c),
            "She goes."
        );
        assert_eq!(c.load(Ordering::Relaxed), 0);
    }
}
