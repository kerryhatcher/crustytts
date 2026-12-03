//! English grapheme-to-phoneme for Kokoro TTS that never silently drops a word.
//!
//! Wraps `voice-g2p` (Misaki's 90k-entry dictionary + POS tagger) with:
//!
//! 1. **Normalization** — rewrites clock times and month abbreviations via
//!    [`crustytts_normalize`].
//! 2. **A safety net** — any word that still phonemizes to nothing is spelled
//!    out letter by letter.
//! 3. **Optional OOV phonemizer** — before falling back to letter spelling,
//!    an [`OovPhonemizer`] (e.g. an LLM) can attempt real phonemes. Enable
//!    the `oov-llm` feature for the bundled [`OllamaOovPhonemizer`].
//!
//! # Example
//!
//! ```rust
//! let out = crustytts_phonemize::phonemize("Claude deployed to kubernetes at 1:00");
//! assert!(!out.phonemes.is_empty());
//! assert_eq!(out.spelled_out, vec!["kubernetes"]);
//! ```

use crustytts_core::{OovPhonemizer, Outcome, Phonemizer};
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;
use voice_g2p::lexicon::Lexicon;
use voice_g2p::token::TokenContext;
use voice_g2p::{
    stress::{CONSONANTS, NON_QUOTE_PUNCTS, SUBTOKEN_JUNKS, VOWELS},
    tokenizer::{subtokenize, tokenize_simple},
};
use voice_g2p::{G2PConfig, G2P};

#[cfg(feature = "oov-llm")]
use std::collections::HashMap;
#[cfg(feature = "oov-llm")]
use std::sync::Mutex;

/// Phonemize English text for Kokoro, guaranteeing no word is silently lost.
///
/// This is a convenience wrapper for [`phonemize_with_oov`] with no OOV handler.
/// Unknown words are spelled out letter by letter.
pub fn phonemize(text: &str) -> Outcome {
    phonemize_with_oov(text, None)
}

/// Phonemize English text with an optional out-of-vocabulary handler.
///
/// When `oov` is `Some`, each word the dictionary doesn't know is first sent
/// to the handler. If the handler returns phonemes, they are stitched directly
/// into the output (bypassing the G2P engine). Otherwise the word falls through
/// to letter-by-letter spelling.
pub fn phonemize_with_oov(text: &str, oov: Option<&dyn OovPhonemizer>) -> Outcome {
    let normalized = crustytts_normalize::normalize(text);

    // Pass 1: build the prepared text for the G2P engine, collecting OOV
    // phonemes separately so they aren't fed back through the G2P.
    let mut prepared = String::with_capacity(normalized.len());
    let mut spelled_out = Vec::new();
    let mut mappings = Vec::new();

    for token in normalized.split_whitespace() {
        if !prepared.is_empty() {
            prepared.push(' ');
        }

        let (word, leading, trailing) = split_affixes(token);
        // Input must never reach the converter as one of its override keys.
        if SENTINELS
            .iter()
            .any(|(key, _)| word.eq_ignore_ascii_case(key))
        {
            spelled_out.push(word.to_string());
            prepared.push_str(leading);
            prepared.push_str(&spaced_letters(word));
            prepared.push_str(trailing);
            continue;
        }
        if word.is_empty() || is_known_word(word) {
            // voice-g2p makes every currency, number and punctuation decision
            // from the verbatim token, so only a rescued word core changes it.
            prepared.push_str(&rescue_known_cores(token));
            continue;
        }

        // Try the OOV handler before falling back to letter spelling
        let mut handled = false;
        if let Some(handler) = oov {
            if let Some(phonemes) = handler.phonemize_oov(word) {
                let trimmed = phonemes.trim().to_string();
                if !trimmed.is_empty() {
                    // The sentinel is standalone: grouped tokens bypass overrides.
                    // Unsupported affixes have no spoken output.
                    prepared.extend(
                        leading
                            .chars()
                            .filter(|c| matches!(c, '(' | '"' | '“' | '‘')),
                    );
                    let (sentinel, prefix) = sentinel_for(&trimmed);
                    prepared.push_str(sentinel);
                    prepared.extend(trailing.chars().filter(|c| {
                        matches!(
                            c,
                            ')' | '"'
                                | '”'
                                | '„'
                                | '’'
                                | ','
                                | '.'
                                | '!'
                                | '?'
                                | ':'
                                | ';'
                                | '…'
                                | '—'
                        )
                    }));
                    mappings.push((trimmed, prefix));
                    handled = true;
                }
            }
        }

        if !handled {
            spelled_out.push(word.to_string());
            prepared.push_str(leading);
            prepared.push_str(&spaced_letters(word));
            prepared.push_str(trailing);
        }
    }

    // Replace markers in order, without interpreting symbols in the mapped IPA.
    let converted = g2p().convert(&prepared).unwrap_or_default();
    let mut pieces = converted.split(MARKER);
    let mut phonemes = String::new();
    for (mapping, prefix) in &mappings {
        if let Some(piece) = pieces.next() {
            let piece = if *prefix == '\0' {
                piece
            } else {
                piece.strip_suffix(*prefix).unwrap_or(piece)
            };
            phonemes.push_str(piece);
            phonemes.push_str(mapping);
        }
    }
    for piece in pieces {
        phonemes.push_str(piece);
    }
    let phonemes = phonemes.trim().to_string();

    Outcome {
        phonemes,
        spelled_out,
    }
}

// An empty executable path cannot name a program, even if PATH changes.
fn g2p_config() -> G2PConfig {
    G2PConfig {
        espeak_path: String::new(),
    }
}

// Private-use marker is absent from the Kokoro vocabulary and survives the
// two legacy substitutions (ɾ -> T and ʔ -> t) in voice-g2p.
const MARKER: char = '\u{e000}';
#[cfg(test)]
static G2P_INITIALIZATIONS: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
static LEXICON_INITIALIZATIONS: AtomicUsize = AtomicUsize::new(0);
const SENTINELS: [(&str, char); 4] = [
    ("crustyttsplaceholderconsonant", 'k'),
    ("crustyttsplaceholdervowel", 'a'),
    ("crustyttsplaceholderpunct", '.'),
    ("crustyttsplaceholderneutral", '\0'),
];

fn sentinel_for(phonemes: &str) -> (&'static str, char) {
    let index = phonemes
        .chars()
        .find_map(|c| {
            if VOWELS.contains(c) {
                Some(1)
            } else if CONSONANTS.contains(c) {
                Some(0)
            } else if NON_QUOTE_PUNCTS.contains(c) {
                Some(2)
            } else {
                None
            }
        })
        .unwrap_or(3);
    SENTINELS[index]
}

fn g2p() -> &'static G2P {
    static INSTANCE: OnceLock<G2P> = OnceLock::new();
    INSTANCE.get_or_init(|| {
        #[cfg(test)]
        G2P_INITIALIZATIONS.fetch_add(1, Ordering::SeqCst);
        let overrides = SENTINELS
            .iter()
            .map(|(word, prefix)| {
                let value = if *prefix == '\0' {
                    MARKER.to_string()
                } else {
                    format!("{prefix}{MARKER}")
                };
                ((*word).to_string(), value)
            })
            .collect();
        G2P::with_config(g2p_config()).with_overrides(overrides)
    })
}

/// Convenience wrapper returning just the phoneme string.
pub fn phonemize_str(text: &str) -> String {
    phonemize(text).phonemes
}

/// The bundled phonemizer: Misaki dictionary, POS tagging, letter-spelling net.
#[derive(Debug, Clone, Copy, Default)]
pub struct MisakiPhonemizer;

impl Phonemizer for MisakiPhonemizer {
    fn phonemize(&self, text: &str) -> Outcome {
        phonemize(text)
    }
}

// ── Ollama OOV phonemizer ───────────────────────────────────────────────────────

/// An [`OovPhonemizer`] that asks a local Ollama model for Kokoro IPA phonemes.
///
/// Caches results in memory so repeated words don't re-hit the LLM.
///
/// Requires the `oov-llm` feature.
///
/// ```rust
/// use crustytts_phonemize::{OllamaOovPhonemizer, phonemize_with_oov};
///
/// let oov = OllamaOovPhonemizer::new("qwen3:0.6b");
/// let out = phonemize_with_oov("deployed to kubernetes", Some(&oov));
/// ```
#[cfg(feature = "oov-llm")]
pub struct OllamaOovPhonemizer {
    model: String,
    endpoint: String,
    timeout_secs: u64,
    cache: Mutex<HashMap<String, Option<String>>>,
}

#[cfg(feature = "oov-llm")]
impl OllamaOovPhonemizer {
    /// Create a new OOV phonemizer using the given Ollama `model`.
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            endpoint: "http://localhost:11434/api/generate".into(),
            timeout_secs: 5,
            cache: Mutex::new(HashMap::new()),
        }
    }

    /// Override the Ollama API endpoint.
    pub fn with_endpoint(mut self, url: impl Into<String>) -> Self {
        self.endpoint = url.into();
        self
    }

    /// Override the request timeout in seconds (default: 5).
    pub fn with_timeout(mut self, secs: u64) -> Self {
        self.timeout_secs = secs;
        self
    }
}

#[cfg(feature = "oov-llm")]
impl OovPhonemizer for OllamaOovPhonemizer {
    fn phonemize_oov(&self, word: &str) -> Option<String> {
        // Check cache first
        {
            let cache = self.cache.lock().ok()?;
            if let Some(cached) = cache.get(word) {
                return cached.clone();
            }
        }

        let prompt = format!(
            "Convert this English word to Kokoro IPA phonemes.\n\n\
             Kokoro uses a compact IPA alphabet. Here are examples:\n\
             - deployed -> dəplˈɔɪd\n\
             - kubernetes -> kjˈubɚnɛtɪs\n\
             - application -> æpləkˈAʃən\n\
             - Claude -> klˈɔd\n\
             - nginx -> ˈɛnʤənˈɛks\n\n\
             Rules:\n\
             - Use ONLY lowercase letters and these IPA symbols: ˈ ɔ ɪ ɛ ɚ ɹ ʃ ʒ θ ð ŋ ʤ ʧ æ ɑ ʌ ə ʊ i u o e a b d f g h j k l m n p r s t v w z Y\n\
             - Begin multi-syllable words with stress marker ˈ on the primary stressed syllable.\n\
             - The symbol Y represents the 'eye' diphthong (as in 'my', 'like').\n\
             - The symbol A represents the 'ay' diphthong (as in 'day', 'make').\n\
             - The symbol O represents the 'oh' diphthong (as in 'go', 'no').\n\
             - The symbol W represents the 'ow' diphthong (as in 'now', 'how').\n\
             - The symbol T represents the 'oy' diphthong (as in 'boy', 'toy').\n\
             - The symbol I represents the 'ee' vowel (as in 'see', 'be').\n\
             - The symbol U represents the 'oo' vowel (as in 'blue', 'true').\n\n\
             Word: {word}\n\n\
             Respond with ONLY the phoneme string, nothing else."
        );

        let result = (|| -> Result<Option<String>, String> {
            let resp = reqwest::blocking::Client::new()
                .post(&self.endpoint)
                .timeout(std::time::Duration::from_secs(self.timeout_secs))
                .json(&serde_json::json!({
                    "model": &self.model,
                    "prompt": prompt,
                    "stream": false,
                    "think": false,
                    "options": {"num_predict": 40},
                }))
                .send()
                .map_err(|e| format!("Ollama request failed: {e}"))?;

            #[derive(serde::Deserialize)]
            struct OllamaResponse {
                response: Option<String>,
            }

            let body: OllamaResponse = resp
                .json()
                .map_err(|e| format!("Ollama response parse failed: {e}"))?;

            let text = body.response.unwrap_or_default().trim().to_string();

            Ok(if text.is_empty() { None } else { Some(text) })
        })();

        let phonemes = match result {
            Ok(Some(p)) => {
                // Basic validation: must contain at least some phoneme characters
                if p.chars().any(|c| c.is_alphabetic()) {
                    Some(p)
                } else {
                    None
                }
            }
            _ => None,
        };

        // Cache the result
        if let Ok(mut cache) = self.cache.lock() {
            cache.insert(word.to_string(), phonemes.clone());
        }

        phonemes
    }
}

// ── CustomMapping (deterministic OOV handler) ────────────────────────────────────

/// A deterministic [`OovPhonemizer`] backed by a custom word-to-phoneme map.
///
/// Use this to teach the TTS how to pronounce words the Misaki dictionary
/// doesn't know — as an alternative to the LLM-based [`OllamaOovPhonemizer`].
///
/// # Example
///
/// ```rust
/// use crustytts_phonemize::{CustomMapping, phonemize_with_oov};
///
/// let mut mapping = CustomMapping::new();
/// mapping.insert("kubernetes", "kjˈubɚnɛtɪs");
/// mapping.insert("nginx", "ˈɛnʤənˈɛks");
///
/// let out = phonemize_with_oov("deployed to kubernetes", Some(&mapping));
/// assert!(out.spelled_out.is_empty());
/// assert!(out.phonemes.contains("kjˈu"));
/// ```
///
/// Mappings are case-insensitive: looking up "Kubernetes" or "KUBERNETES"
/// will match an entry for "kubernetes".
#[derive(Debug, Clone, Default)]
pub struct CustomMapping {
    map: std::collections::HashMap<String, String>,
}

impl CustomMapping {
    /// Create an empty custom mapping.
    pub fn new() -> Self {
        Self {
            map: std::collections::HashMap::new(),
        }
    }

    /// Create a custom mapping from an existing word-to-phoneme map.
    ///
    /// Keys should be lowercase words; lookups are case-insensitive.
    pub fn from_map(map: std::collections::HashMap<String, String>) -> Self {
        Self { map }
    }

    /// Add a word-to-phoneme mapping.
    ///
    /// `word` is lowercased internally, so lookups are case-insensitive.
    pub fn insert(&mut self, word: &str, phonemes: &str) {
        self.map.insert(word.to_lowercase(), phonemes.to_string());
    }

    /// Extend from an iterator of (word, phonemes) pairs.
    pub fn extend(&mut self, iter: impl IntoIterator<Item = (impl AsRef<str>, impl AsRef<str>)>) {
        for (word, phonemes) in iter {
            self.insert(word.as_ref(), phonemes.as_ref());
        }
    }

    /// Builder-style: add a mapping and return `self`.
    pub fn with_mapping(mut self, word: &str, phonemes: &str) -> Self {
        self.insert(word, phonemes);
        self
    }

    /// Load mappings from a JSON file where keys are words and values are phoneme strings.
    ///
    /// Supports two formats:
    ///
    /// **Flat** (simple word → phoneme object):
    /// ```json
    /// {
    ///   "kubernetes": "kjˈubɚnɛtɪs",
    ///   "nginx": "ˈɛnʤənˈɛks"
    /// }
    /// ```
    ///
    /// **Wrapped** (with metadata):
    /// ```json
    /// {
    ///   "version": "1.0",
    ///   "description": "...",
    ///   "mappings": {
    ///     "kubernetes": "kjˈubɚnɛtɪs",
    ///     "nginx": "ˈɛnʤənˈɛks"
    ///   }
    /// }
    /// ```
    ///
    /// Requires the `json-import` feature.
    #[cfg(feature = "json-import")]
    pub fn from_json_file(path: impl AsRef<std::path::Path>) -> std::io::Result<Self> {
        let file = std::fs::File::open(path.as_ref())?;
        let reader = std::io::BufReader::new(file);
        let raw: serde_json::Value = serde_json::from_reader(reader)?;

        let map: std::collections::HashMap<String, String> = match raw {
            // Wrapped format: { "version": ..., "mappings": { ... } }
            serde_json::Value::Object(ref obj) if obj.contains_key("mappings") => {
                let mappings =
                    obj.get("mappings")
                        .and_then(|m| m.as_object())
                        .ok_or_else(|| {
                            std::io::Error::new(
                                std::io::ErrorKind::InvalidData,
                                "'mappings' field must be an object",
                            )
                        })?;
                mappings
                    .iter()
                    .map(|(k, v)| {
                        let val = v.as_str().unwrap_or_default().to_string();
                        (k.to_lowercase(), val)
                    })
                    .collect()
            }
            // Flat format: { "word": "phonemes", ... }
            _ => {
                let parsed: std::collections::HashMap<String, String> = serde_json::from_value(raw)
                    .map_err(|e| {
                        std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            format!("invalid phoneme mapping JSON: {e}"),
                        )
                    })?;
                parsed
                    .into_iter()
                    .map(|(k, v)| (k.to_lowercase(), v))
                    .collect()
            }
        };

        Ok(Self { map })
    }

    /// The number of entries in this mapping.
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Whether the mapping is empty.
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

impl OovPhonemizer for CustomMapping {
    fn phonemize_oov(&self, word: &str) -> Option<String> {
        self.map.get(&word.to_lowercase()).cloned()
    }
}

// ── internals ───────────────────────────────────────────────────────────────────

fn lexicon() -> &'static Lexicon {
    static LEXICON: OnceLock<Lexicon> = OnceLock::new();
    LEXICON.get_or_init(|| {
        #[cfg(test)]
        LEXICON_INITIALIZATIONS.fetch_add(1, Ordering::SeqCst);
        Lexicon::new()
    })
}

// The lexicon also resolves inflections, numbers and symbols without espeak.
fn resolves(lexicon: &Lexicon, word: &str) -> bool {
    lexicon.is_known(word, "")
        || lexicon
            .call(
                word,
                None,
                "",
                None,
                None,
                false,
                "",
                &TokenContext::default(),
            )
            .0
            .is_some()
}

/// Check dictionary membership without invoking the G2P fallback.
fn is_known_word(word: &str) -> bool {
    let lexicon = lexicon();
    resolves(lexicon, word) || {
        let parts = subtokenize(word);
        parts.len() > 1
            && parts.concat() == word
            && parts.iter().all(|part| {
                part.chars().all(|c| SUBTOKEN_JUNKS.contains(c)) || resolves(lexicon, part)
            })
    }
}

/// Keep a dictionary word that an unsupported edge character would silence.
///
/// voice-g2p splits a whitespace token into punctuation pieces, then splits
/// each piece into subtokens. A grouped piece whose subtoken neither resolves
/// in the lexicon nor is junk goes to the eSpeak NG fallback, which this crate
/// disables, so the whole piece is silent. When such subtokens only surround a
/// core of letters, drop them so the word is spoken. Every other piece stays
/// verbatim: numbers, currency signs and symbols keep voice-g2p's own handling.
fn rescue_known_cores(token: &str) -> String {
    let pieces = tokenize_simple(token);
    if pieces
        .iter()
        .map(|piece| piece.text.as_str())
        .collect::<String>()
        != token
    {
        return token.to_string();
    }
    let lexicon = lexicon();
    let is_junk = |sub: &str| sub.chars().all(|c| SUBTOKEN_JUNKS.contains(c));
    let unsupported = |sub: &&String| !is_junk(sub) && !resolves(lexicon, sub);
    let is_letters = |sub: &str| {
        sub.chars().any(char::is_alphabetic)
            && sub
                .chars()
                .all(|c| c.is_alphabetic() || matches!(c, '\'' | '‘' | '’'))
    };
    let mut out = String::with_capacity(token.len());
    for piece in &pieces {
        let subs = subtokenize(&piece.text);
        let start = subs.iter().take_while(unsupported).count();
        let end = subs.len() - subs[start..].iter().rev().take_while(unsupported).count();
        let core = &subs[start..end];
        let rescued = (start > 0 || end < subs.len())
            && core.iter().any(|sub| is_letters(sub))
            && core.iter().all(|sub| is_letters(sub) || is_junk(sub));
        if rescued {
            out.extend(core.iter().map(String::as_str));
        } else {
            out.push_str(&piece.text);
        }
    }
    out
}

/// Rewrite a word as space-separated capital letters: "nginx" -> "N G I N X".
fn spaced_letters(word: &str) -> String {
    word.chars()
        .filter(|c| c.is_alphanumeric())
        .map(|c| c.to_uppercase().to_string())
        .collect::<Vec<_>>()
        .join(" ")
}

/// Split leading/trailing punctuation off a token.
fn split_affixes(token: &str) -> (&str, &str, &str) {
    let start = token
        .find(|c: char| c.is_alphanumeric())
        .unwrap_or(token.len());
    let end = token
        .rfind(|c: char| c.is_alphanumeric())
        .map_or(start, |i| {
            i + token[i..].chars().next().map_or(1, char::len_utf8)
        });

    (&token[start..end], &token[..start], &token[end..])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oov_words_are_spelled_not_dropped() {
        let out = phonemize("Claude deployed to kubernetes");
        assert_eq!(out.spelled_out, vec!["kubernetes"]);
        assert!(out.phonemes.contains("kˈA"), "got: {}", out.phonemes);
        assert!(out.phonemes.contains("jˈu"), "got: {}", out.phonemes);
    }

    #[test]
    fn known_words_are_untouched_by_the_safety_net() {
        let out = phonemize("Claude finished the task");
        assert!(out.spelled_out.is_empty());
        assert_eq!(out.phonemes, "klˈɔd fˈɪnəʃt ðə tˈæsk");
    }

    #[test]
    fn reports_every_oov_word() {
        let out = phonemize("restarted nginx and tokio");
        assert_eq!(out.spelled_out, vec!["nginx", "tokio"]);
    }

    #[test]
    fn preserves_pos_disambiguation() {
        assert!(
            phonemize("I read the book yesterday")
                .phonemes
                .contains("ɹˈɛd"),
            "past tense should be ɹˈɛd"
        );
        assert!(
            phonemize("I will read the book tomorrow")
                .phonemes
                .contains("ɹˈid"),
            "future should be ɹˈid"
        );
    }

    #[test]
    fn preserves_pos_disambiguation_alongside_oov() {
        let out = phonemize("I read the kubernetes docs yesterday");
        assert_eq!(out.spelled_out, vec!["kubernetes"]);
        assert!(out.phonemes.contains("ɹˈɛd"), "got: {}", out.phonemes);
    }

    #[test]
    fn preserves_punctuation() {
        let out = phonemize("Claude finished, then stopped.");
        assert!(out.phonemes.contains(','), "got: {}", out.phonemes);
        assert!(out.phonemes.ends_with('.'), "got: {}", out.phonemes);
    }

    #[test]
    fn handles_empty_and_punctuation_only_input() {
        assert_eq!(phonemize("").phonemes, "");
        assert!(phonemize("...").spelled_out.is_empty());
    }

    #[test]
    fn baseline_pronunciations_do_not_require_espeak() {
        assert!(!std::path::Path::new(&g2p_config().espeak_path).exists());
        for (text, expected) in [
            ("NASA", "nˈæsə"),
            ("HELLO", "həlˈO"),
            ("a", "ɐ"),
            ("A", "ˈA"),
            ("q", "kjˈu"),
            ("I", "ˌI"),
            ("x.", "ˈɛks."),
            ("(hello),", "(həlˈO),"),
            ("don’t", "dˈOnt"),
            ("U.S.A.", "jˌuˈɛsˈA."),
        ] {
            let out = phonemize(text);
            assert_eq!(out.phonemes, expected, "input: {text}");
            assert!(out.spelled_out.is_empty(), "input: {text}");
        }
    }

    #[test]
    fn dictionary_compounds_are_not_spelled() {
        let out = phonemize("well-known");
        assert_eq!(out.phonemes, "wˌɛlnˈOn");
        assert!(out.spelled_out.is_empty());
        let out = phonemize("state-of-the-art");
        assert!(out.spelled_out.is_empty());
        assert!(!out.phonemes.is_empty());
    }

    #[test]
    fn dictionary_compounds_with_separator_runs_are_not_spelled() {
        for (text, expected) in [
            ("well--known", "wˌɛlnˈOn"),
            ("and/or", "ænd ɔɹ"),
            ("ice_cream", "ˌIskɹˈim"),
        ] {
            let out = phonemize(text);
            assert_eq!(out.phonemes, expected, "input: {text}");
            assert!(out.spelled_out.is_empty(), "input: {text}");
        }
    }

    #[test]
    fn mappings_follow_expanded_tokens() {
        let mapping = CustomMapping::new().with_mapping("kubernetesx", "mˈæpɪŋ");
        let out = phonemize_with_oov("42 kubernetesx", Some(&mapping));
        assert_eq!(out.phonemes, "fˈɔɹTi tˈu mˈæpɪŋ");
        assert!(out.spelled_out.is_empty());
        let out = phonemize_with_oov("nginx kubernetesx", Some(&mapping));
        assert_eq!(out.phonemes, "ˈɛn ʤˈi ˌI ˈɛn ˈɛks mˈæpɪŋ");
        assert_eq!(out.spelled_out, ["nginx"]);
    }

    #[test]
    fn mapped_conversions_initialize_caches_once() {
        let mapping = CustomMapping::new().with_mapping("kubernetesx", "mˈæpɪŋ");
        for text in ["kubernetesx", "hello kubernetesx", "42 kubernetesx"] {
            assert!(phonemize_with_oov(text, Some(&mapping))
                .phonemes
                .contains("mˈæpɪŋ"));
        }
        assert_eq!(G2P_INITIALIZATIONS.load(Ordering::SeqCst), 1);
        assert_eq!(LEXICON_INITIALIZATIONS.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn input_sentinel_cannot_consume_mapping() {
        let mapping = CustomMapping::new().with_mapping("kubernetesx", "mˈæpɪŋ");
        let key = "CrUsTyTtSpLaCeHoLdErCoNsOnAnT";
        let alone = phonemize(key);
        assert!(!alone.phonemes.is_empty());
        assert_ne!(alone.phonemes, "k");
        let combined = phonemize_with_oov(&format!("{key} kubernetesx"), Some(&mapping));
        assert_eq!(combined.phonemes, format!("{} mˈæpɪŋ", alone.phonemes));
        assert_eq!(combined.spelled_out, [key]);
        let bare = phonemize("crustyttsplaceholderconsonant");
        assert_eq!(bare.phonemes, alone.phonemes);
        assert_eq!(bare.spelled_out, ["crustyttsplaceholderconsonant"]);
    }

    #[test]
    fn mapping_survives_grouped_punctuation() {
        let mapping = CustomMapping::new().with_mapping("kubernetesx", "mˈæpɪŋ");
        for text in ["kubernetesx-", "[kubernetesx]", "kubernetesx"] {
            let out = phonemize_with_oov(text, Some(&mapping));
            assert_eq!(out.phonemes, "mˈæpɪŋ", "input: {text}");
            assert!(out.spelled_out.is_empty(), "input: {text}");
        }
    }

    #[test]
    fn mapping_preserves_supported_pause_and_quote_affixes() {
        let mapping = CustomMapping::new().with_mapping("kubernetesx", "mˈæpɪŋ");
        for (known, mapped, known_expected, mapped_expected) in [
            ("hello…", "kubernetesx…", "həlˈO…", "mˈæpɪŋ…"),
            ("hello—", "kubernetesx—", "həlˈO—", "mˈæpɪŋ—"),
            ("‘hello’", "‘kubernetesx’", "“həlˈO”", "“mˈæpɪŋ”"),
            ("(hello),", "(kubernetesx),", "(həlˈO),", "(mˈæpɪŋ),"),
            ("“hello”", "“kubernetesx”", "“həlˈO”", "“mˈæpɪŋ”"),
        ] {
            assert_eq!(phonemize(known).phonemes, known_expected);
            let out = phonemize_with_oov(mapped, Some(&mapping));
            assert_eq!(out.phonemes, mapped_expected, "input: {mapped}");
            assert!(out.spelled_out.is_empty());
        }
    }

    #[test]
    fn mapping_preserves_raw_phonemes() {
        let mapping = CustomMapping::new().with_mapping("rawipax", "ɾʔt");
        let out = phonemize_with_oov("rawipax", Some(&mapping));
        assert_eq!(out.phonemes, "ɾʔt");
        assert!(out.spelled_out.is_empty());
        let out = phonemize_with_oov("hello rawipax world", Some(&mapping));
        assert_eq!(out.phonemes, "həlˈO ɾʔt wˈɜɹld");
        assert!(out.spelled_out.is_empty());
        let mapping = CustomMapping::new().with_mapping("rawipax", "ɾʔ");
        assert_eq!(phonemize_with_oov("rawipax", Some(&mapping)).phonemes, "ɾʔ");
    }

    #[test]
    fn multiple_mappings_preserve_marker_and_context() {
        let mapping = CustomMapping::new()
            .with_mapping("rawipax", "ɾʔ\u{e000}t")
            .with_mapping("otherunknownx", "ˈæ");
        let out = phonemize_with_oov("rawipax otherunknownx rawipax", Some(&mapping));
        assert_eq!(out.phonemes, "ɾʔ\u{e000}t ˈæ ɾʔ\u{e000}t");
        assert!(out.spelled_out.is_empty());
    }

    #[test]
    fn unsupported_affix_preserves_known_word() {
        let out = phonemize("hello🙂 world");
        assert_eq!(out.phonemes, "həlˈO wˈɜɹld");
        assert!(out.spelled_out.is_empty());
    }

    #[test]
    fn unsupported_ascii_affixes_preserve_known_words() {
        for text in ["hello~ world", "[hello] world"] {
            let out = phonemize(text);
            assert_eq!(out.phonemes, "həlˈO wˈɜɹld", "input: {text}");
            assert!(out.spelled_out.is_empty());
        }
    }

    #[test]
    fn spoken_symbols_match_baseline() {
        for (text, expected) in [
            ("100%", "wˈʌn hˈʌndɹəd pəɹsˈɛnt"),
            ("A & B", "ˈA ænd bˈi"),
            ("2 + 2", "tˈu plˈʌs tˈu"),
            ("C++", "sˈi plˈʌs plˈʌs"),
            ("hello @ world", "həlˈO æt wˈɜɹld"),
        ] {
            let out = phonemize(text);
            assert_eq!(out.phonemes, expected, "input: {text}");
            assert!(out.spelled_out.is_empty(), "input: {text}");
        }
    }

    #[test]
    fn decimal_and_grouped_currency_match_baseline() {
        for (text, expected) in [
            ("£20.50", "twˈɛnti pˈWndz ænd fˈɪfti pˈɛns"),
            ("€20.50", "twˈɛnti jˈʊɹOz ænd fˈɪfti sˈɛnts"),
            ("£1,200", "wˈʌn θˈWzᵊnd tˈu hˈʌndɹəd pˈWndz"),
            ("€1,200", "wˈʌn θˈWzᵊnd tˈu hˈʌndɹəd jˈʊɹOz"),
        ] {
            let out = phonemize(text);
            assert_eq!(out.phonemes, expected, "input: {text}");
            assert!(out.spelled_out.is_empty(), "input: {text}");
        }
    }

    #[test]
    fn separated_currency_matches_baseline() {
        for (text, expected) in [
            ("£ 20", "twˈɛnti pˈWndz"),
            ("€ 20.50", "twˈɛnti jˈʊɹOz ænd fˈɪfti sˈɛnts"),
            (
                "Her rent is € 1,200.",
                "hˌɜɹ ɹˈɛnt ɪz  wˈʌn θˈWzᵊnd tˈu hˈʌndɹəd jˈʊɹOz.",
            ),
        ] {
            let out = phonemize(text);
            assert_eq!(out.phonemes, expected, "input: {text}");
            assert!(out.spelled_out.is_empty(), "input: {text}");
        }
    }

    #[test]
    fn separated_currency_with_leading_decimal_matches_baseline() {
        for (text, expected) in [("£ .50", "fˈɪfti pˈɛns"), ("€ .50", "fˈɪfti sˈɛnts")] {
            let out = phonemize(text);
            assert_eq!(out.phonemes, expected, "input: {text}");
            assert!(out.spelled_out.is_empty(), "input: {text}");
        }
    }

    #[test]
    fn separated_currency_survives_punctuation() {
        for (text, expected) in [
            ("She paid (£ 20).", "ʃˌi pˈAd ( twˈɛnti pˈWndz)."),
            (
                "It cost “€ 20.50”.",
                "ˌɪt kˈɔst “ twˈɛnti jˈʊɹOz ænd fˈɪfti sˈɛnts”.",
            ),
            ("It costs £ ( 20 ).", "ˌɪt kˈɔsts  ( twˈɛnti pˈWndz )."),
        ] {
            let out = phonemize(text);
            assert_eq!(out.phonemes, expected, "input: {text}");
            assert!(out.spelled_out.is_empty(), "input: {text}");
        }
    }

    #[test]
    fn separated_currency_does_not_cross_unsupported_affix() {
        let out = phonemize("A budget of € ~20 a day.");
        assert_eq!(out.phonemes, "ˈA bˈʌʤət ʌv  twˈɛnti ɐ dˈA.");
        assert!(out.spelled_out.is_empty());
    }

    #[test]
    fn separated_currency_rejects_unsupported_sign_affix() {
        for (text, expected) in [
            ("A budget of ~£ 20 a day.", "ˈA bˈʌʤət ʌv  twˈɛnti ɐ dˈA."),
            ("£ 20~", ""),
        ] {
            let out = phonemize(text);
            assert_eq!(out.phonemes, expected, "input: {text}");
            assert!(out.spelled_out.is_empty(), "input: {text}");
        }
    }

    #[test]
    fn currency_sign_affixes_match_baseline() {
        for (text, expected) in [
            ("£ ,50", "fˈɪfti pˈWndz"),
            ("$£ 20", "twˈɛnti"),
            ("¥£ 20", "twˈɛnti pˈWndz"),
            ("¥€ 20", "twˈɛnti jˈʊɹOz"),
            ("It costs —£ 20.", "ˌɪt kˈɔsts  twˈɛnti."),
            ("It costs :£ 20.", "ˌɪt kˈɔsts  twˈɛnti."),
            ("It costs )£ 20.", "ˌɪt kˈɔsts  twˈɛnti."),
            ("£ .50~", ""),
        ] {
            let out = phonemize(text);
            assert_eq!(out.phonemes, expected, "input: {text}");
            assert!(out.spelled_out.is_empty(), "input: {text}");
        }
    }

    #[test]
    fn separated_currency_crosses_colon_and_em_dash() {
        for (text, expected) in [
            (
                "Budget in £: 20 per day.",
                "bˈʌʤət ˈɪn : twˈɛnti pˈWndz pɜɹ dˈA.",
            ),
            (
                "It costs £ — 20, at most.",
                "ˌɪt kˈɔsts  — twˈɛnti pˈWndz, æt mˈOst.",
            ),
        ] {
            let out = phonemize(text);
            assert_eq!(out.phonemes, expected, "input: {text}");
            assert!(out.spelled_out.is_empty(), "input: {text}");
        }
    }

    #[test]
    fn baseline_sentence_punctuation_is_preserved() {
        for (text, expected) in [
            (
                "She said, “Hello!” Then she left.",
                "ʃˌi sˈɛd, “həlˈO!” ðˈɛn ʃi lˈɛft.",
            ),
            (
                "We bought tea (and coffee), too.",
                "wˌi bˈɔt tˈi (ænd kˈɔfi), tˈu.",
            ),
            (
                "The sale is 100% off — really!",
                "ðə sˈAl ɪz wˈʌn hˈʌndɹəd pəɹsˈɛnt ˈɔf — ɹˈiᵊli!",
            ),
            (
                "It cost €1,200, including tax.",
                "ˌɪt kˈɔst wˈʌn θˈWzᵊnd tˈu hˈʌndɹəd jˈʊɹOz, ɪnklˈudɪŋ tˈæks.",
            ),
        ] {
            let out = phonemize(text);
            assert_eq!(out.phonemes, expected, "input: {text}");
            assert!(out.spelled_out.is_empty(), "input: {text}");
        }
    }

    #[test]
    fn unsupported_edges_keep_word_cores_only() {
        for (text, expected) in [
            ("(hello~)", "(həlˈO)"),
            ("well-known🙂", "wˌɛlnˈOn"),
            ("20~", ""),
            ("100%~", ""),
        ] {
            let out = phonemize(text);
            assert_eq!(out.phonemes, expected, "input: {text}");
            assert!(out.spelled_out.is_empty(), "input: {text}");
        }
    }

    #[test]
    fn low_double_quote_closes_known_and_mapped_words() {
        let mapping = CustomMapping::new().with_mapping("kubernetesx", "mˈæpɪŋ");
        for (text, expected) in [("“hello„", "“həlˈO”"), ("“kubernetesx„", "“mˈæpɪŋ”")]
        {
            let out = phonemize_with_oov(text, Some(&mapping));
            assert_eq!(out.phonemes, expected, "input: {text}");
            assert!(out.spelled_out.is_empty(), "input: {text}");
        }
    }

    #[test]
    fn attached_grave_accents_preserve_known_words() {
        for (text, expected) in [
            ("Try `help` for more.", "tɹˈI hˈɛlp fɔɹ mˈɔɹ."),
            ("hello ` world", "həlˈO “ wˈɜɹld"),
        ] {
            let out = phonemize(text);
            assert_eq!(out.phonemes, expected, "input: {text}");
            assert!(out.spelled_out.is_empty(), "input: {text}");
        }
    }

    #[test]
    fn grave_wrapped_symbols_remain_silent() {
        for (text, expected) in [
            ("Try `C++` for more.", "tɹˈI  fɔɹ mˈɔɹ."),
            ("C++", "sˈi plˈʌs plˈʌs"),
        ] {
            let out = phonemize(text);
            assert_eq!(out.phonemes, expected, "input: {text}");
            assert!(out.spelled_out.is_empty(), "input: {text}");
        }
    }

    #[test]
    fn standalone_grave_accent_matches_baseline() {
        let out = phonemize("hello ` world");
        assert_eq!(out.phonemes, "həlˈO “ wˈɜɹld");
        assert!(out.spelled_out.is_empty());
    }

    #[test]
    fn supported_currency_prefixes_are_preserved() {
        for (text, expected) in [("£20", "twˈɛnti pˈWndz"), ("€20", "twˈɛnti jˈʊɹOz")] {
            let out = phonemize(text);
            assert_eq!(out.phonemes, expected, "input: {text}");
            assert!(out.spelled_out.is_empty());
        }
    }

    #[test]
    fn baseline_sentence_context_is_preserved() {
        for (text, expected) in [
            ("I read the book yesterday", "ˌI ɹˈɛd ðə bˈʊk jˈɛstəɹdˌA"),
            (
                "I will read the book tomorrow",
                "ˌI wɪl ɹˈid ðə bˈʊk təmˈɑɹO",
            ),
            ("NASA (hello), don’t move.", "nˈæsə (həlˈO), dˈOnt  mˈuv."),
        ] {
            let out = phonemize(text);
            assert_eq!(out.phonemes, expected, "input: {text}");
            assert!(out.spelled_out.is_empty(), "input: {text}");
        }
    }

    // ── CustomMapping tests ──────────────────────────────────────────────────

    #[test]
    fn custom_mapping_takes_precedence_for_unknown_word() {
        let word = "kubernetesx";
        assert!(!is_known_word(word));
        let mapping = CustomMapping::new().with_mapping(word, "mˈæpɪŋ");

        let out = phonemize_with_oov(word, Some(&mapping));

        assert_eq!(out.phonemes, "mˈæpɪŋ");
        assert!(out.spelled_out.is_empty());
    }

    #[test]
    fn custom_mapping_covers_oov_word() {
        let mut mapping = CustomMapping::new();
        mapping.insert("kubernetes", "kjˈubɚnɛtɪs");
        let out = phonemize_with_oov("deployed to kubernetes", Some(&mapping));
        assert!(
            out.spelled_out.is_empty(),
            "kubernetes should not be spelled out: {:?}",
            out.spelled_out
        );
        assert!(
            out.phonemes.contains("kjˈu"),
            "expected custom phonemes for kubernetes, got: {}",
            out.phonemes
        );
        assert_eq!(out.phonemes, "dəplˈYd tə kjˈubɚnɛtɪs");
    }

    #[test]
    fn custom_mapping_case_insensitive() {
        let mut mapping = CustomMapping::new();
        mapping.insert("nginx", "ˈɛnʤənˈɛks");
        let out = phonemize_with_oov("restarted Nginx", Some(&mapping));
        assert!(
            out.spelled_out.is_empty(),
            "case-insensitive match failed: {:?}",
            out.spelled_out
        );
    }

    #[test]
    fn custom_mapping_unknown_word_still_spelled() {
        let mut mapping = CustomMapping::new();
        mapping.insert("kubernetes", "kjˈubɚnɛtɪs");
        let out = phonemize_with_oov("kubernetes and tokio", Some(&mapping));
        assert_eq!(
            out.spelled_out,
            vec!["tokio"],
            "tokio should still be spelled out"
        );
    }

    #[test]
    fn custom_mapping_empty_is_noop() {
        let mapping = CustomMapping::new();
        let out = phonemize_with_oov("deployed to kubernetes", Some(&mapping));
        assert_eq!(out.spelled_out, vec!["kubernetes"]);
    }

    #[test]
    fn custom_mapping_from_map() {
        let mut map = std::collections::HashMap::new();
        map.insert("tokio".into(), "tˈOkiO".into());
        let mapping = CustomMapping::from_map(map);
        let out = phonemize_with_oov("tokio runtime", Some(&mapping));
        assert!(out.spelled_out.is_empty());
    }

    #[test]
    fn custom_mapping_builder_style() {
        let mapping = CustomMapping::new()
            .with_mapping("kubernetes", "kjˈubɚnɛtɪs")
            .with_mapping("nginx", "ˈɛnʤənˈɛks");
        assert_eq!(mapping.len(), 2);
    }

    #[test]
    fn custom_mapping_extend() {
        let mut mapping = CustomMapping::new();
        mapping.extend([("kubernetes", "kjˈubɚnɛtɪs"), ("nginx", "ˈɛnʤənˈɛks")]);
        assert_eq!(mapping.len(), 2);
        let out = phonemize_with_oov("kubernetes nginx", Some(&mapping));
        assert!(out.spelled_out.is_empty());
    }

    #[test]
    fn custom_mapping_can_be_empty() {
        let mapping = CustomMapping::new();
        assert!(mapping.is_empty());
        assert_eq!(mapping.len(), 0);
    }

    #[test]
    fn phonemize_with_oov_falls_back_when_handler_is_none() {
        let out = phonemize_with_oov("deployed to kubernetes", None);
        assert_eq!(out.spelled_out, vec!["kubernetes"]);
    }

    /// A stub OOV handler that always returns None — behaves like no handler.
    #[test]
    fn phonemize_with_oov_stub_returns_none() {
        struct Stub;
        impl OovPhonemizer for Stub {
            fn phonemize_oov(&self, _word: &str) -> Option<String> {
                None
            }
        }
        let out = phonemize_with_oov("deployed to kubernetes", Some(&Stub));
        assert_eq!(out.spelled_out, vec!["kubernetes"]);
    }

    /// A stub OOV handler that returns fixed phonemes for any word.
    #[test]
    fn phonemize_with_oov_stub_replaces_word() {
        struct Stub;
        impl OovPhonemizer for Stub {
            fn phonemize_oov(&self, _word: &str) -> Option<String> {
                Some("tˈɛst".into())
            }
        }
        let out = phonemize_with_oov("deployed to kubernetes", Some(&Stub));
        assert!(
            out.spelled_out.is_empty(),
            "stub should handle all OOV words"
        );
        assert!(out.phonemes.contains("tˈɛst"), "got: {}", out.phonemes);
    }
}
