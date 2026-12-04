/// Claude Code Stop hook — announces session completion via TTS.
///
/// Fires when Claude finishes a turn and is waiting for user input. Reads the
/// session transcript, asks a local Ollama model for a short summary, then
/// synthesizes and plays it with Kokoro TTS (82M-parameter neural model).
///
/// Fully self-contained Rust binary — no Python, no system TTS packages.
/// Synthesis runs through the individual crustytts crates: text -> phonemes -> tokens -> ONNX
/// Kokoro -> audio, with ONNX Runtime statically linked.
///
/// Architecture: the binary uses a self-spawning pattern. The first invocation
/// reads stdin, writes Claude Code's expected control JSON, spawns a detached
/// child with `--background`, and exits in milliseconds. The child does all
/// the heavy work without blocking the terminal.
///
/// Hook registration — in ~/.claude/settings.json "Stop" array:
///     {"type": "command", "command": "crustytts"}
///
/// Pronunciation is handled by `crustytts-phonemize`, which pairs Misaki's
/// 90k-entry dictionary with a POS tagger — so heteronyms resolve by
/// grammatical role ("I read it yesterday" -> `ɹˈɛd`, "I will read it" ->
/// `ɹˈid`) — and spells out any word the dictionary lacks rather than
/// dropping it silently.
///
/// Environment variables:
///   `CLAUDE_TTS_LLM`              Ollama model for summarization  (default: qwen3:8b)
///   `CLAUDE_TTS_SPELLCHECK_LLM`   Ollama model for spellcheck    (default: qwen3:0.6b)
///   `CLAUDE_TTS_VOICE`            Kokoro voice id                (default: `af_heart`)
///   `CRUSTYTTS_ONNX_MODEL`        Path to Kokoro .onnx file      (auto-detected from HF cache)
///   `CRUSTYTTS_VOICE`             Path to a voice .bin file      (auto-detected from HF cache)
use std::env;
use std::fs::File;
use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};

use anyhow::Context;
use crustytts_core::Outcome;
use serde::Deserialize;

// ── constants ──────────────────────────────────────────────────────────────────

const LOG_FILE: &str = "/tmp/claude-stop-tts.log";
const SPEAKER_LOCK: &str = "/tmp/crustytts-speaker.lock";

fn ollama_model() -> String {
    env::var("CLAUDE_TTS_LLM").unwrap_or_else(|_| "qwen3:8b".into())
}

fn spellcheck_model() -> String {
    env::var("CLAUDE_TTS_SPELLCHECK_LLM").unwrap_or_else(|_| "qwen3:0.6b".into())
}

fn kokoro_voice() -> String {
    env::var("CLAUDE_TTS_VOICE").unwrap_or_else(|_| "af_heart".into())
}

/// Locate the Kokoro ONNX model file.
fn kokoro_model_path() -> Option<PathBuf> {
    if let Ok(p) = env::var("CRUSTYTTS_ONNX_MODEL") {
        let path = PathBuf::from(&p);
        if path.is_file() {
            return Some(path);
        }
    }
    // Prefer the quantized build: a third the size, no audible difference for
    // a one-sentence notification.
    for snapshot in onnx_snapshots() {
        for name in ["model_q8f16.onnx", "model.onnx", "model_quantized.onnx"] {
            let candidate = snapshot.join("onnx").join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

/// Locate the voice embedding for [`kokoro_voice`].
fn kokoro_voice_path() -> Option<PathBuf> {
    if let Ok(p) = env::var("CRUSTYTTS_VOICE") {
        let path = PathBuf::from(&p);
        if path.is_file() {
            return Some(path);
        }
    }
    let file = format!("{}.bin", kokoro_voice());
    for snapshot in onnx_snapshots() {
        let candidate = snapshot.join("voices").join(&file);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Snapshot directories of the Kokoro ONNX repo in the `HuggingFace` cache.
fn onnx_snapshots() -> Vec<PathBuf> {
    let mut found = Vec::new();
    for hf_base in hf_cache_dirs() {
        let snapshots = hf_base.join("hub/models--onnx-community--Kokoro-82M-v1.0-ONNX/snapshots");
        if let Ok(entries) = std::fs::read_dir(&snapshots) {
            found.extend(entries.flatten().map(|e| e.path()).filter(|p| p.is_dir()));
        }
    }
    found
}

fn hf_cache_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(hf) = env::var("HF_HOME") {
        dirs.push(PathBuf::from(hf));
    }
    if let Ok(home) = env::var("HOME") {
        dirs.push(PathBuf::from(home).join(".cache/huggingface"));
    }
    dirs
}

// ── logging ─────────────────────────────────────────────────────────────────────

fn log(msg: &str) {
    if let Ok(mut fh) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(LOG_FILE)
    {
        let _ = writeln!(fh, "{msg}");
    }
}

// ── JSON / transcript parsing ───────────────────────────────────────────────────

#[derive(Deserialize, Debug)]
struct HookPayload {
    transcript_path: Option<String>,
    /// Codex Stop hooks provide the completed response directly. Prefer this
    /// stable field over parsing Codex's intentionally unstable transcript.
    last_assistant_message: Option<String>,
    hook_event_name: Option<String>,
}

fn codex_stop_message(payload: &HookPayload) -> Option<&str> {
    if payload.hook_event_name.as_deref() != Some("Stop") {
        return None;
    }

    payload
        .last_assistant_message
        .as_deref()
        .map(str::trim)
        .filter(|message| !message.is_empty())
}

fn codex_message_context(message: &str) -> String {
    let truncated: String = message.chars().take(3000).collect();
    format!("[Assistant]: {truncated}")
}

/// A single entry from the JSONL transcript. Fields are optional because the
/// format varies: sometimes `type`/`message` wrapper, sometimes bare `role`/`content`.
#[derive(Deserialize, Debug, Clone)]
struct TranscriptEntry {
    #[serde(rename = "type")]
    entry_type: Option<String>,
    role: Option<String>,
    message: Option<MessageBlock>,
    content: Option<serde_json::Value>,
    /// `CherryPi` unified-log field — identifies the working directory for this session.
    #[serde(default)]
    cwd: Option<String>,
}

#[derive(Deserialize, Debug, Clone)]
struct MessageBlock {
    role: Option<String>,
    content: Option<serde_json::Value>,
}

#[derive(Deserialize, Debug)]
struct ContentBlock {
    #[serde(rename = "type")]
    block_type: Option<String>,
    text: Option<String>,
}

fn load_jsonl(path: &str) -> Vec<TranscriptEntry> {
    let mut entries = Vec::new();
    let Ok(data) = std::fs::read_to_string(path) else {
        return entries;
    };
    for line in data.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Ok(entry) = serde_json::from_str::<TranscriptEntry>(line) {
            entries.push(entry);
        }
    }
    entries
}

/// Extract readable text from one transcript entry, tolerating format variations.
fn text_from_entry(entry: &TranscriptEntry) -> String {
    // Claude Code sometimes wraps: {"type":"assistant","message":{"role":..,"content":..}}
    let msg = entry
        .message
        .as_ref()
        .map(|m| (m.role.as_deref(), m.content.as_ref()));
    let (role, content) = match msg {
        Some((r, c)) => (r, c),
        None => (entry.role.as_deref(), entry.content.as_ref()),
    };

    if let Some(s) = content.and_then(|c| c.as_str()) {
        return s.to_string();
    }

    // Content might be an array of blocks: [{"type":"text","text":"..."}]
    if let Some(arr) = content.and_then(|c| c.as_array()) {
        let parts: Vec<String> = arr
            .iter()
            .filter_map(|b| {
                let cb: Option<ContentBlock> = serde_json::from_value(b.clone()).ok();
                cb.and_then(|cb| {
                    if cb.block_type.as_deref() == Some("text") {
                        cb.text
                    } else {
                        None
                    }
                })
            })
            .collect();
        return parts.join(" ");
    }

    // Fallback: use role as a hint for empty content
    let _ = role;
    String::new()
}

/// Filter transcript entries by `cwd` (`CherryPi` unified-log field).
///
/// `CherryPi` writes all sessions to a single `chat.jsonl`, keyed by `cwd`.
/// Returns only entries whose `cwd` matches the given path. When `cwd` is
/// `None`, all entries are returned (Claude Code behavior — one transcript
/// per file).
fn filter_by_cwd(entries: Vec<TranscriptEntry>, cwd: Option<&str>) -> Vec<TranscriptEntry> {
    let cwd = match cwd {
        Some(c) if !c.is_empty() => c,
        _ => return entries,
    };
    entries
        .into_iter()
        .filter(|e| e.cwd.as_deref() == Some(cwd))
        .collect()
}

/// Collect recent exchanges into a compact string for the summarizer.
fn build_context(entries: &[TranscriptEntry], max_chars: usize) -> String {
    let mut segments: Vec<String> = Vec::new();
    for entry in entries.iter().rev() {
        let role = entry
            .role
            .as_deref()
            .or(entry.entry_type.as_deref())
            .or(entry.message.as_ref().and_then(|m| m.role.as_deref()));

        let text = text_from_entry(entry);
        let text = text.trim();
        if text.is_empty() {
            continue;
        }

        match role {
            Some("assistant" | "ai") => {
                let truncated: String = text.chars().take(700).collect();
                segments.push(format!("[Assistant]: {truncated}"));
            }
            Some("user" | "human") if !text.starts_with('<') => {
                let truncated: String = text.chars().take(200).collect();
                segments.push(format!("[User]: {truncated}"));
            }
            _ => {}
        }

        let total: usize = segments.iter().map(std::string::String::len).sum();
        if total > max_chars {
            break;
        }
    }
    segments.reverse();
    // Keep only the last 10 segments
    let start = if segments.len() > 10 {
        segments.len() - 10
    } else {
        0
    };
    segments[start..].join("\n\n")
}

// ── summarization ───────────────────────────────────────────────────────────────

fn build_summary_prompt(context: &str) -> String {
    format!(
        "You are a text-to-speech notification. An AI coding agent just stopped working \
         and is waiting for user input.\n\n\
         Write ONE sentence, strictly under 20 words, describing the single most \
         recent thing the agent did. Past tense. No filler, no \
         preamble — the sentence is the entire response.\n\n\
         Session (most recent last):\n{context}\n\n\
         Respond with the sentence only."
    )
}

/// Extract the first plain sentence of Claude's last message when Ollama is unavailable.
fn naive_fallback(context: &str) -> String {
    for line in context.lines().rev() {
        let line = line.trim();
        if !line.starts_with("[Assistant]:") {
            continue;
        }
        let text = &line["[Assistant]:".len()..].trim();
        // Skip XML, code fences, and markdown artifacts
        if text.starts_with('<')
            || text.starts_with("```")
            || text.starts_with('#')
            || text.starts_with('|')
            || text.starts_with('!')
        {
            continue;
        }
        for end in ['.', '!', '?'] {
            if let Some(idx) = text.find(end)
                && idx > 0
                && idx < 140
            {
                return text[..=idx].to_string();
            }
        }
        if text.len() > 10 {
            return text.chars().take(120).collect();
        }
    }
    "The agent has finished and is waiting for your input.".into()
}

fn summarize(context: &str) -> String {
    if context.trim().is_empty() {
        log("summarize: context was empty");
        return "The agent is ready and waiting for your next instruction.".into();
    }

    let prompt = build_summary_prompt(context);
    let model = ollama_model();

    let req = crustytts_summarize::SummarizeRequest::new(&model, &prompt, "")
        .with_max_tokens(60)
        .with_timeout(8);

    match crustytts_summarize::summarize(&req) {
        Ok(Some(text)) => return text,
        Ok(None) => log("summarize: Ollama returned empty response"),
        Err(e) => log(&format!("summarize: Ollama failed ({e})")),
    }

    naive_fallback(context)
}

// ── TTS ─────────────────────────────────────────────────────────────────────────

/// Acquire an exclusive file lock at `/tmp/crustytts-speaker.lock`.
///
/// Uses the standard library's exclusive file lock — the OS queues waiters, so
/// contending processes block here until the current speaker finishes. The lock
/// is released automatically when the returned `File` is dropped (`speak()` returns
/// or the process exits/crashes). No stale-lock cleanup needed.
fn acquire_speaker_lock() -> Option<File> {
    match File::create(SPEAKER_LOCK) {
        Ok(file) => {
            if let Err(e) = file.lock() {
                log(&format!("speaker lock blocked: {e}"));
                None
            } else {
                Some(file)
            }
        }
        Err(e) => {
            log(&format!("cannot create speaker lock: {e}"));
            None
        }
    }
}

/// Synthesize and play `text`.
///
/// Runs through `crustytts-lib` end to end — no Python, no system TTS
/// packages, nothing beyond `aplay` for output.
fn speak(text: &str) {
    // Serialize audio output — multiple Claude Code sessions won't talk over each other
    let _lock = acquire_speaker_lock();

    if let Err(e) = speak_kokoro(text) {
        log(&format!("speak() failed: {e}"));
    }
}

/// Synthesize `text` with Kokoro and play it through `aplay`.
fn speak_kokoro(text: &str) -> anyhow::Result<()> {
    use crustytts_core::AudioSink;
    use crustytts_sink::AplaySink;

    let audio = synthesize_kokoro(text)?;
    AplaySink::new().play(&audio)?;
    Ok(())
}

const SAY_USAGE: &str =
    "usage: crustytts --say [--output FILE.wav|FILE.ogg] [--ogg-bitrate KBPS] [--] <text>";

/// Parsed `crustytts --say` arguments.
#[derive(Debug, PartialEq)]
struct SayArgs {
    text: String,
    /// Where to write the speech. `None` plays it through `aplay`.
    output: Option<PathBuf>,
    /// Explicit `--ogg-bitrate`. `None` keeps the encoder default.
    ogg_bitrate_kbps: Option<u32>,
}

/// Parse and check `--say` arguments.
///
/// Everything that can be checked without the model is checked here, so a bad
/// command fails before a Kokoro model is loaded. Unknown `--` options are
/// errors rather than speech, so a typo can't make the command play text
/// instead of writing a file. `--` ends option parsing, so text may start
/// with `--`.
fn parse_say_args(args: &[String]) -> anyhow::Result<SayArgs> {
    let mut output: Option<PathBuf> = None;
    let mut ogg_bitrate_kbps: Option<u32> = None;
    let mut words: Vec<&str> = Vec::new();

    let mut rest = args.iter().map(String::as_str);
    while let Some(arg) = rest.next() {
        match arg {
            "--" => {
                words.extend(rest.by_ref());
                break;
            }
            "--output" => {
                anyhow::ensure!(output.is_none(), "--output given more than once");
                let path = rest
                    .next()
                    .filter(|p| !p.starts_with("--"))
                    .context("--output needs a file path")?;
                output = Some(PathBuf::from(path));
            }
            "--ogg-bitrate" => {
                anyhow::ensure!(
                    ogg_bitrate_kbps.is_none(),
                    "--ogg-bitrate given more than once"
                );
                let value = rest
                    .next()
                    .filter(|v| !v.starts_with("--"))
                    .context("--ogg-bitrate needs a value in kbit/s")?;
                ogg_bitrate_kbps = Some(
                    value
                        .parse()
                        .with_context(|| format!("--ogg-bitrate: not a whole number: {value}"))?,
                );
            }
            flag if flag.starts_with("--") => {
                anyhow::bail!("unknown option {flag}\n{SAY_USAGE}");
            }
            word => words.push(word),
        }
    }

    let text = words.join(" ");
    anyhow::ensure!(!text.is_empty(), "no text to speak\n{SAY_USAGE}");

    match &output {
        Some(path) => {
            let format = crustytts_sink::FileFormat::from_path(path)?;
            anyhow::ensure!(
                !path.is_dir(),
                "output path {} is a directory",
                path.display()
            );
            if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
                anyhow::ensure!(
                    dir.is_dir(),
                    "output directory {} does not exist",
                    dir.display()
                );
            }
            match format {
                crustytts_sink::FileFormat::Ogg => {
                    // The sample rate is Kokoro's fixed output rate, so it is known now.
                    crustytts_sink::check_ogg_settings(
                        crustytts_kokoro::SAMPLE_RATE,
                        ogg_bitrate_kbps.unwrap_or(crustytts_sink::DEFAULT_OGG_BITRATE_KBPS),
                    )?;
                }
                crustytts_sink::FileFormat::Wav => {
                    anyhow::ensure!(
                        ogg_bitrate_kbps.is_none(),
                        "--ogg-bitrate only applies to .ogg output"
                    );
                }
            }
        }
        None => anyhow::ensure!(
            ogg_bitrate_kbps.is_none(),
            "--ogg-bitrate needs --output FILE.ogg"
        ),
    }

    Ok(SayArgs {
        text,
        output,
        ogg_bitrate_kbps,
    })
}

/// `crustytts --say [--output FILE] [--ogg-bitrate KBPS] [--] <text...>`
///
/// Without `--output` the speech is played through `aplay`. With it, the speech
/// is written to FILE (`.wav` or `.ogg`) and not played, so a headless job can
/// generate clips for later. Unlike the hook path, failures are returned, so the
/// exit code says whether audio was produced.
fn say(args: &[String]) -> anyhow::Result<()> {
    let args = parse_say_args(args)?;
    if let Some(path) = args.output {
        let opts = crustytts_sink::EncodeOptions {
            ogg_bitrate_kbps: args
                .ogg_bitrate_kbps
                .unwrap_or(crustytts_sink::DEFAULT_OGG_BITRATE_KBPS),
        };
        let audio = synthesize_kokoro(&args.text)?;
        crustytts_sink::write_file(&audio, &path, opts)?;
        eprintln!(
            "wrote {} ({:.2}s at {} Hz)",
            path.display(),
            audio.duration_secs(),
            audio.sample_rate
        );
    } else {
        // Serialize with other speakers, as the hook path does.
        let _lock = acquire_speaker_lock();
        speak_kokoro(&args.text)?;
    }
    Ok(())
}

/// Synthesize with Kokoro: spellcheck → phonemes (with custom mapping + OOV LLM) → tokens → audio.
///
/// Custom phoneme mappings are loaded from `CRUSTYTTS_CUSTOM_PHONEMES` env var (JSON file).
/// When set, those mappings are checked before the OOV LLM handler.
#[expect(
    clippy::too_many_lines,
    reason = "the ordered speech pipeline is kept together"
)]
fn synthesize_kokoro(text: &str) -> anyhow::Result<crustytts_core::Audio> {
    use crustytts_chatspeak::ChatSpeakNormalizer;
    use crustytts_codespell::CodespellDict;
    use crustytts_core::{OovPhonemizer, ProofingPipeline, Synthesizer, Tokenizer};
    use crustytts_kokoro::KokoroOnnx;
    use crustytts_phonemize::{CustomMapping, OllamaOovPhonemizer, phonemize_with_oov};
    use crustytts_sentence::SentenceNormalizer;
    use crustytts_spellcheck::{OllamaProvider, SpellChecker};
    use crustytts_tokenizer::KokoroTokenizer;
    use crustytts_voice::load_voice;
    use std::sync::OnceLock;

    static PREPROCESS: OnceLock<ProofingPipeline> = OnceLock::new();
    static SPELLCHECK: OnceLock<SpellChecker> = OnceLock::new();
    static OOV: OnceLock<OllamaOovPhonemizer> = OnceLock::new();
    static CUSTOM_PHONEMES: OnceLock<Option<CustomMapping>> = OnceLock::new();

    struct ChainedOov<'a> {
        custom: &'a Option<CustomMapping>,
        llm: &'a OllamaOovPhonemizer,
    }
    impl OovPhonemizer for ChainedOov<'_> {
        fn phonemize_oov(&self, word: &str) -> Option<String> {
            self.custom
                .as_ref()
                .and_then(|m| m.phonemize_oov(word))
                .or_else(|| self.llm.phonemize_oov(word))
        }
    }

    // ── Pre-processing pipeline: chatspeak → sentence → codespell ──
    let preprocess = PREPROCESS.get_or_init(|| {
        ProofingPipeline::new()
            .push(ChatSpeakNormalizer::new())
            .push(SentenceNormalizer::new())
            .push(CodespellDict::global().clone())
    });
    let preprocessed = preprocess.run(text);
    if preprocessed != text {
        log(&format!("  preprocess: \"{text}\" -> \"{preprocessed}\""));
    }

    let spellcheck = SPELLCHECK.get_or_init(|| {
        SpellChecker::new()
            .allow("kubernetes")
            .allow("nginx")
            .allow("tokio")
            .allow("claude")
            .allow("crustytts")
            .allow("Kokoro")
            .allow("ONNX")
            .allow("Ollama")
            .allow("Misaki")
            .allow("SIGTERM")
            .allow("fallback")
            .with_llm(OllamaProvider::new(spellcheck_model()).with_timeout(5))
    });

    let oov = OOV.get_or_init(|| OllamaOovPhonemizer::new(spellcheck_model()).with_timeout(5));

    // ── Custom phoneme mappings (loaded once from CRUSTYTTS_CUSTOM_PHONEMES) ──
    let custom = CUSTOM_PHONEMES.get_or_init(|| {
        let env_path = std::env::var("CRUSTYTTS_CUSTOM_PHONEMES").ok()?;
        match CustomMapping::from_json_file(&env_path) {
            Ok(m) => {
                log(&format!(
                    "  loaded {} custom phoneme mappings from {env_path:?}",
                    m.len()
                ));
                Some(m)
            }
            Err(e) => {
                log(&format!(
                    "  failed to load custom phonemes from {env_path:?}: {e}"
                ));
                None
            }
        }
    });

    // Build the OOV handler chain: custom mappings → LLM fallback
    let handler = ChainedOov { custom, llm: oov };

    let corrected = match spellcheck.correct_with_llm(&preprocessed) {
        Ok(c) => c,
        Err(e) => {
            log(&format!(
                "  spellcheck LLM failed ({e}), using dictionary-only"
            ));
            spellcheck.correct(&preprocessed)
        }
    };
    if corrected != preprocessed {
        log(&format!(
            "  spellcheck: \"{preprocessed}\" -> \"{corrected}\""
        ));
    }

    let model_path = kokoro_model_path().context(
        "Kokoro ONNX model not found — set CRUSTYTTS_ONNX_MODEL or download \
         onnx-community/Kokoro-82M-v1.0-ONNX",
    )?;
    let voice_path = kokoro_voice_path().with_context(|| {
        format!(
            "voice '{}' not found — set CRUSTYTTS_VOICE to a .bin file",
            kokoro_voice()
        )
    })?;

    let outcome = phonemize_with_oov(&corrected, Some(&handler as &dyn OovPhonemizer));
    log(&format!("  phonemes: {}", outcome.phonemes));
    if !outcome.spelled_out.is_empty() {
        log(&format!("  spelled out: {:?}", outcome.spelled_out));
    }
    log_spelled_out(text, &outcome);

    let tokens = KokoroTokenizer.encode(&outcome.phonemes);
    let voice = load_voice(&voice_path)?;
    let audio = KokoroOnnx::load(&model_path)?.synthesize(&tokens, &voice)?;

    log(&format!(
        "  synth: {} samples at {} Hz ({:.2}s)",
        audio.samples.len(),
        audio.sample_rate,
        audio.duration_secs()
    ));

    Ok(audio)
}

// ── Spelled-out word logger ─────────────────────────────────────────────────────
//
// Logs every utterance where the G2P dictionary had to spell a word out
// letter by letter.  The log is in JSONL format (~/.crustytts/logs/spellout.jsonl)
// and rotates at 10 MiB, keeping 7 compressed (gzip) archives.
//
// Review these logs to discover which words need custom phoneme mappings.

const SPELLOUT_MAX_BYTES: u64 = 10 * 1024 * 1024;
const SPELLOUT_KEEP: usize = 7;
const SPELLOUT_FILE: &str = "spellout.jsonl";

/// Directory for spellout logs: `$HOME/.crustytts/logs/`.
fn spellout_dir() -> PathBuf {
    let home = env::var("HOME")
        .or_else(|_| env::var("USERPROFILE"))
        .unwrap_or_else(|_| ".".into());
    PathBuf::from(home).join(".crustytts/logs")
}

/// Ensure the log directory exists.
fn ensure_spellout_dir() -> std::io::Result<PathBuf> {
    let dir = spellout_dir();
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

/// Format the current UTC time as an ISO 8601 string (no extra deps needed).
#[expect(
    clippy::many_single_char_names,
    reason = "variables follow the civil date conversion algorithm"
)]
fn utc_iso_now() -> String {
    let dur = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let total = dur.as_secs();
    let days = total / 86400;
    let rem = total % 86400;
    let h = rem / 3600;
    let m = (rem % 3600) / 60;
    let s = rem % 60;

    // Days to date (civil-from-rd algorithm, no leap-second tables)
    let z = i64::try_from(days).unwrap_or(i64::MAX - 719_468) + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let mo = if mp < 10 { mp + 3 } else { mp - 9 };
    let yr = if mo <= 2 { y + 1 } else { y };

    format!("{yr:04}-{mo:02}-{d:02}T{h:02}:{m:02}:{s:02}Z")
}

/// Write a single JSONL entry recording a spelled-out utterance.
fn log_spelled_out(original_text: &str, outcome: &Outcome) {
    use std::io::Write;
    if outcome.spelled_out.is_empty() {
        return;
    }

    let dir = match ensure_spellout_dir() {
        Ok(d) => d,
        Err(e) => {
            log(&format!("spellout: cannot create log dir: {e}"));
            return;
        }
    };

    // A separate, stable lock file serializes rotation and appends across processes.
    let lock_path = dir.join("spellout.lock");
    let lock = match std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)
        .and_then(|file| {
            file.lock()?;
            Ok(file)
        }) {
        Ok(file) => file,
        Err(e) => {
            log(&format!(
                "spellout: cannot lock {}: {e}",
                lock_path.display()
            ));
            return;
        }
    };
    let _lock = lock;
    let log_path = dir.join(SPELLOUT_FILE);

    // Rotate if current log exceeds size limit
    if let Ok(meta) = std::fs::metadata(&log_path)
        && meta.len() >= SPELLOUT_MAX_BYTES
    {
        rotate_spellout_log(&dir);
    }

    let entry = serde_json::json!({
        "timestamp": utc_iso_now(),
        "text": original_text,
        "spelled_out": outcome.spelled_out,
        "phonemes": outcome.phonemes,
    });

    match std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
    {
        Ok(mut fh) => {
            let line = serde_json::to_string(&entry).unwrap_or_default();
            let _ = writeln!(fh, "{line}");
        }
        Err(e) => {
            log(&format!(
                "spellout: cannot write to {}: {e}",
                log_path.display()
            ));
        }
    }
}

/// Rotate the spellout log: shift archives, gzip the current file.
///
/// Before:  spellout.jsonl  (active, ~10 MiB)
/// After:   new spellout.jsonl (empty)
///          spellout.jsonl.1.gz
///          …
///          spellout.jsonl.7.gz  (removed)
fn rotate_spellout_log(dir: &std::path::Path) {
    use std::fs;
    use std::io::{Read, Write};

    let stem = dir.join(SPELLOUT_FILE);

    // Drop oldest archive
    let _ = fs::remove_file(stem.with_extension(format!("jsonl.{SPELLOUT_KEEP}.gz")));

    // Shift archives up: 6->7, 5->6, ..., 1->2
    for i in (1..SPELLOUT_KEEP).rev() {
        let old_name = format!("jsonl.{i}.gz");
        let new_name = format!("jsonl.{}.gz", i + 1);
        let old = stem.with_extension(&old_name);
        let new = stem.with_extension(&new_name);
        if old.exists() {
            let _ = fs::rename(&old, &new);
        }
    }

    // Gzip current file -> .1.gz
    if let Ok(mut src) = fs::File::open(&stem) {
        let gz_path = stem.with_extension("jsonl.1.gz");
        if let Ok(dst) = fs::File::create(&gz_path) {
            use flate2::Compression;
            use flate2::write::GzEncoder;
            let mut encoder = GzEncoder::new(dst, Compression::default());
            let mut buf = Vec::new();
            if src.read_to_end(&mut buf).is_ok() {
                let _ = encoder.write_all(&buf);
                let _ = encoder.finish();
            }
        }
    }

    // Truncate current file for fresh logging
    let _ = fs::File::create(&stem);
}

/// Print spellcheck results for a string — for testing/debugging.
fn spellcheck_test(text: &str, use_llm: bool) {
    use crustytts_spellcheck::{OllamaProvider, SpellChecker};
    use std::sync::OnceLock;

    static SPELLCHECK: OnceLock<SpellChecker> = OnceLock::new();
    let spellcheck = SPELLCHECK.get_or_init(|| {
        SpellChecker::new()
            .allow("kubernetes")
            .allow("nginx")
            .allow("tokio")
            .allow("claude")
            .allow("crustytts")
            .allow("Kokoro")
            .allow("ONNX")
            .allow("Ollama")
            .allow("Misaki")
            .allow("SIGTERM")
            .allow("fallback")
            .with_llm(OllamaProvider::new(spellcheck_model()).with_timeout(5))
    });

    // First, show what the dictionary-only pass finds
    let issues = spellcheck.check(text);
    if issues.is_empty() {
        println!("input:  {text}");
        println!("result: no issues found");
        return;
    }

    println!("input:  {text}");
    for issue in &issues {
        match &issue.suggestion {
            Some(s) => println!("  {:>4}: \"{}\" -> \"{s}\"", "HIGH", issue.word),
            None => println!("  {:>4}: \"{}\" (no close match)", "FLAG", issue.word),
        }
    }

    let corrected = spellcheck.correct(text);
    if corrected != text {
        println!("dict:   {corrected}");
    }

    if use_llm {
        match spellcheck.correct_with_llm(text) {
            Ok(result) => {
                if result == text {
                    println!("llm:    (no changes)");
                } else {
                    println!("llm:    {result}");
                }
            }
            Err(e) => {
                eprintln!("llm error: {e}");
            }
        }
    }
}

/// Run the full proof pipeline: chatspeak → sentence → spellcheck → grammar → LLM.
///
/// Uses the pluggable [`crustytts_core::ProofingStage`] pipeline so each stage can be
/// enabled, disabled, or reordered independently.
fn proof_test(text: &str) {
    use crustytts_chatspeak::ChatSpeakNormalizer;
    use crustytts_codespell::CodespellDict;
    use crustytts_core::ProofingStage;
    use crustytts_sentence::SentenceNormalizer;
    #[cfg(feature = "harper")]
    use crustytts_spellcheck::{GrammarChecker, HarperChecker};
    use crustytts_spellcheck::{OllamaProvider, SpellChecker};
    use std::sync::OnceLock;

    static ENGINE: OnceLock<SpellChecker> = OnceLock::new();

    println!("input:  {text}");

    // ── Stage 1: Chat-speak abbreviation expansion + acronym capitalization ──
    let chatspeak = ChatSpeakNormalizer::new();
    let after_chatspeak = chatspeak.proof(text);
    if after_chatspeak != text {
        println!("--- chatspeak ---");
        println!("  {after_chatspeak}");
    }

    // ── Stage 2: Sentence boundary detection + capitalization + punctuation ──
    let sentence = SentenceNormalizer::new();
    let after_sentence = sentence.proof(&after_chatspeak);
    if after_sentence != after_chatspeak {
        println!("--- sentence ---");
        println!("  {after_sentence}");
    }

    // ── Stage 3: Codespell known-typo dictionary ──
    let codespell = CodespellDict::global();
    let after_codespell = codespell.proof(&after_sentence);
    if after_codespell != after_sentence {
        println!("--- codespell ---");
        println!("  {after_codespell}");
    }

    // ── Stage 4: Spellcheck + grammar + LLM final decision ──
    let checker = ENGINE.get_or_init(|| {
        SpellChecker::new()
            .allow("kubernetes")
            .allow("nginx")
            .allow("tokio")
            .allow("claude")
            .allow("crustytts")
            .allow("Kokoro")
            .allow("ONNX")
            .allow("Ollama")
            .allow("Misaki")
            .allow("SIGTERM")
            .allow("fallback")
            .with_llm(OllamaProvider::new(spellcheck_model()).with_timeout(10))
    });

    // Show spellcheck issues on the codespell-corrected text
    let issues = checker.check(&after_codespell);
    let has_spell_suggestions = issues.iter().any(|i| i.suggestion.is_some());
    if !issues.is_empty() {
        println!("--- spellcheck proposals ---");
        for issue in &issues {
            match &issue.suggestion {
                Some(s) => println!("  [spell] \"{}\" → \"{s}\"", issue.word),
                None => println!("  [spell] \"{}\" (no suggestion)", issue.word),
            }
        }
    }

    // Grammar checker (diagnostic only)
    #[cfg(feature = "harper")]
    let harper = HarperChecker::new();
    #[cfg(feature = "harper")]
    match harper.correct(&after_codespell) {
        Ok(ref corrected) if corrected != &after_codespell => {
            println!("--- grammar: harper ---");
            println!("  [grammar] \"{after_codespell}\" → \"{corrected}\"");
        }
        _ => println!("--- grammar: harper (no changes) ---"),
    }
    #[cfg(not(feature = "harper"))]
    println!("--- grammar: unavailable (build with the harper feature) ---");

    // Apply high-confidence spellcheck fixes (dictionary-only, no LLM).
    // The LLM stage is available via correct_full() for when a reliable model
    // is present, but --proof uses the deterministic path exclusively.
    let final_output = if has_spell_suggestions {
        let fixed = checker.correct(&after_codespell);
        if fixed != after_codespell {
            println!("--- spellcheck applied ---");
            println!("  {fixed}");
        }
        fixed
    } else {
        after_codespell.clone()
    };

    // ── Application output ──────────────────────────────────────────────────
    println!();
    println!("╔══════════════════════════════════════════════════════════════╗");
    println!("║                   APPLICATION OUTPUT                        ║");
    println!("╠══════════════════════════════════════════════════════════════╣");
    println!("║ This is what gets passed to the TTS engine.                 ║");
    println!("╚══════════════════════════════════════════════════════════════╝");
    println!("{final_output}");
}

// ── CherryPi context (from stdin_context in hooks) ─────────────────────────────

/// JSON payload `CherryPi` pipes to stdin when a hook has `stdin_context: true`.
#[derive(Deserialize)]
struct CherryPiContext {
    workspace: Option<CherryPiWorkspace>,
}

#[derive(Deserialize)]
struct CherryPiWorkspace {
    current_dir: Option<String>,
}

/// Locate the `CherryPi` chat log by platform convention.
fn cherrypi_log_path() -> Option<String> {
    // Check XDG_DATA_HOME first
    if let Ok(data_home) = env::var("XDG_DATA_HOME") {
        let path = std::path::Path::new(&data_home).join("cherrypi/logs/chat.jsonl");
        if path.is_file() {
            return Some(path.to_string_lossy().into());
        }
    }
    // Fallback: $HOME/.local/share/cherrypi/logs/chat.jsonl (Linux)
    if let Ok(home) = env::var("HOME") {
        let path = std::path::Path::new(&home).join(".local/share/cherrypi/logs/chat.jsonl");
        if path.is_file() {
            return Some(path.to_string_lossy().into());
        }
        // macOS fallback
        let mac_path = std::path::Path::new(&home)
            .join("Library/Application Support/cherrypi/logs/chat.jsonl");
        if mac_path.is_file() {
            return Some(mac_path.to_string_lossy().into());
        }
    }
    None
}

/// Handle a `CherryPi` hook invocation: read unified log, filter by workspace, speak.
fn handle_cherrypi_hook(current_dir: &str) {
    let Some(log_path) = cherrypi_log_path() else {
        log("cherrypi: cannot locate chat.jsonl — skipping");
        return;
    };

    let mut entries = load_jsonl(&log_path);
    let before = entries.len();
    entries = filter_by_cwd(entries, Some(current_dir));
    log(&format!(
        "cherrypi: loaded {} raw, filtered {} -> {} by cwd={}",
        before,
        before,
        entries.len(),
        current_dir
    ));

    if entries.is_empty() {
        log("cherrypi: no entries match cwd — skipping");
        return;
    }

    let context = build_context(&entries, 3000);
    log(&format!(
        "  context chars: {} | preview: {:.120?}",
        context.len(),
        context
    ));

    let text = summarize(&context);
    log(&format!("  speaking: {text:?}"));
    speak(&text);
}

// ── background work ─────────────────────────────────────────────────────────────

fn background_work(transcript_path: &str) {
    log(&format!(
        "--- stop hook fired | transcript={transcript_path:?}"
    ));

    let entries = load_jsonl(transcript_path);
    log(&format!("  entries loaded: {}", entries.len()));

    let context = build_context(&entries, 3000);
    log(&format!(
        "  context chars: {} | preview: {:.120?}",
        context.len(),
        context
    ));

    let text = summarize(&context);
    log(&format!("  speaking: {text:?}"));

    speak(&text);
}

fn background_message_work(message: &str) {
    log("--- Codex stop hook fired | using last_assistant_message");
    log(&format!(
        "  message chars: {} | preview: {:.120?}",
        message.len(),
        message
    ));

    let context = codex_message_context(message);
    let text = summarize(&context);
    log(&format!("  speaking: {text:?}"));
    speak(&text);
}

// ── setup ───────────────────────────────────────────────────────────────────────

/// Path to the Claude Code settings file.
fn settings_path() -> PathBuf {
    let home = env::var("HOME").unwrap_or_else(|_| "/home/kwhatcher".into());
    PathBuf::from(home).join(".claude/settings.json")
}

/// Path to the Codex user-level lifecycle hooks file.
fn codex_hooks_path() -> PathBuf {
    if let Some(codex_home) = env::var_os("CODEX_HOME") {
        return PathBuf::from(codex_home).join("hooks.json");
    }
    let home = env::var("HOME").unwrap_or_else(|_| "/home/kwhatcher".into());
    PathBuf::from(home).join(".codex/hooks.json")
}

/// Merge the canonical crustytts Stop handler into a Codex hooks document.
///
/// Existing events, matcher groups, and unrelated handlers are preserved.
/// Imported Claude/CherryPi crustytts handlers are normalized for Codex.
fn merge_codex_hook(root: &mut serde_json::Value) -> anyhow::Result<usize> {
    const BIN_NAME: &str = "crustytts";

    let hooks = root
        .as_object_mut()
        .context("hooks.json root is not an object")?
        .entry("hooks")
        .or_insert_with(|| serde_json::json!({}));

    let stop_array = hooks
        .as_object_mut()
        .context("hooks.json 'hooks' is not an object")?
        .entry("Stop")
        .or_insert_with(|| serde_json::json!([]));

    let entries = stop_array
        .as_array_mut()
        .context("hooks.json 'hooks.Stop' is not an array")?;

    let mut matching_handlers = 0;
    let mut changes = 0;

    for entry in entries.iter_mut() {
        let Some(hook_list) = entry
            .as_object_mut()
            .and_then(|entry| entry.get_mut("hooks"))
            .and_then(serde_json::Value::as_array_mut)
        else {
            continue;
        };

        for hook in hook_list.iter_mut() {
            let Some(handler) = hook.as_object_mut() else {
                continue;
            };
            if handler.get("type").and_then(serde_json::Value::as_str) != Some("command") {
                continue;
            }
            let Some(command) = handler.get("command").and_then(serde_json::Value::as_str) else {
                continue;
            };
            if !(command.contains("crustytts") || command.contains("claude-stop-tts")) {
                continue;
            }

            matching_handlers += 1;
            if command != BIN_NAME {
                handler.insert("command".into(), BIN_NAME.into());
                changes += 1;
            }
            if handler.remove("stdin_context").is_some() {
                changes += 1;
            }
            if handler.get("timeout").and_then(serde_json::Value::as_u64) != Some(30) {
                handler.insert("timeout".into(), 30.into());
                changes += 1;
            }
        }
    }

    if matching_handlers == 0 {
        entries.push(serde_json::json!({
            "hooks": [
                {"type": "command", "command": BIN_NAME, "timeout": 30}
            ]
        }));
        changes += 1;
    }

    Ok(changes)
}

fn write_json_atomically(path: &std::path::Path, root: &serde_json::Value) -> anyhow::Result<()> {
    let parent = path
        .parent()
        .with_context(|| format!("{} has no parent directory", path.display()))?;
    std::fs::create_dir_all(parent)
        .with_context(|| format!("cannot create {}", parent.display()))?;

    let temp_path = parent.join(format!(".hooks.json.crustytts-{}.tmp", std::process::id()));
    let result = (|| -> anyhow::Result<()> {
        let out =
            serde_json::to_string_pretty(root).context("failed to serialize Codex hooks.json")?;
        std::fs::write(&temp_path, out + "\n")
            .with_context(|| format!("cannot write {}", temp_path.display()))?;
        std::fs::rename(&temp_path, path)
            .with_context(|| format!("cannot replace {}", path.display()))?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temp_path);
    }
    result
}

fn setup_codex_hook() -> anyhow::Result<()> {
    let path = codex_hooks_path();
    let mut root = if path.exists() {
        let data = std::fs::read_to_string(&path)
            .with_context(|| format!("cannot read {}", path.display()))?;
        serde_json::from_str(&data)
            .with_context(|| format!("invalid JSON in {}", path.display()))?
    } else {
        serde_json::json!({"hooks": {}})
    };

    let changes = merge_codex_hook(&mut root)?;
    if changes == 0 {
        eprintln!(
            "crustytts: Codex hook already configured in {}",
            path.display()
        );
        return Ok(());
    }

    write_json_atomically(&path, &root)?;
    eprintln!(
        "crustytts: configured Codex Stop hook in {}",
        path.display()
    );
    eprintln!("crustytts: open /hooks in Codex to review and trust the new hook");
    Ok(())
}

/// Update ~/.claude/settings.json so the Stop hook points to `crustytts` on PATH.
///
/// Finds any Stop hook entry whose command references crustytts (or the old
/// claude-stop-tts name) and replaces it with the bare binary name. If no
/// matching hook exists, a new Stop hook entry is appended.
fn setup_hook() -> anyhow::Result<()> {
    const BIN_NAME: &str = "crustytts";

    let path = settings_path();
    let data = std::fs::read_to_string(&path)
        .with_context(|| format!("cannot read {}", path.display()))?;

    let mut root: serde_json::Value =
        serde_json::from_str(&data).with_context(|| "invalid JSON in settings.json")?;

    // Navigate into hooks.Stop, creating intermediate objects as needed
    let hooks = root
        .as_object_mut()
        .context("settings.json root is not an object")?
        .entry("hooks")
        .or_insert_with(|| serde_json::json!({}));

    let stop_array = hooks
        .as_object_mut()
        .context("settings.json 'hooks' is not an object")?
        .entry("Stop")
        .or_insert_with(|| serde_json::json!([]));

    let entries = stop_array
        .as_array_mut()
        .context("settings.json 'hooks.Stop' is not an array")?;

    let mut updated = 0;

    for entry in entries.iter_mut() {
        let Some(hook_list) = entry
            .as_object_mut()
            .and_then(|e| e.get_mut("hooks"))
            .and_then(|h| h.as_array_mut())
        else {
            continue;
        };

        for hook in hook_list.iter_mut() {
            let Some(obj) = hook.as_object_mut() else {
                continue;
            };
            if obj.get("type").and_then(|v| v.as_str()) != Some("command") {
                continue;
            }
            let Some(cmd) = obj.get("command").and_then(|v| v.as_str()) else {
                continue;
            };
            if !(cmd.contains("crustytts") || cmd.contains("claude-stop-tts")) {
                continue;
            }
            if cmd == BIN_NAME {
                eprintln!("crustytts: hook already configured");
                return Ok(());
            }
            obj.insert("command".into(), serde_json::Value::String(BIN_NAME.into()));
            updated += 1;
        }
    }

    if updated == 0 {
        // No existing hook found — append a new Stop entry
        entries.push(serde_json::json!({
            "matcher": "",
            "hooks": [
                {"type": "command", "command": BIN_NAME}
            ]
        }));
        updated = 1;
    }

    let out = serde_json::to_string_pretty(&root).context("failed to serialize settings.json")?;
    std::fs::write(&path, out + "\n")
        .with_context(|| format!("cannot write {}", path.display()))?;

    eprintln!("crustytts: updated {updated} hook(s) in {}", path.display());
    Ok(())
}

// ── entry point ─────────────────────────────────────────────────────────────────

#[expect(
    clippy::too_many_lines,
    reason = "the command dispatcher keeps hook modes in priority order"
)]
fn main() -> anyhow::Result<()> {
    let args: Vec<String> = env::args().collect();

    // ── say mode (test TTS directly) ─────────────────────────────────────────
    if args.get(1).is_some_and(|arg| arg == "--say") {
        return say(&args[2..]);
    }

    // ── spellcheck mode (test spellchecker) ──────────────────────────────────
    if args.len() >= 3 && args[1] == "--spellcheck" {
        let text = args[2..].join(" ");
        spellcheck_test(&text, false);
        return Ok(());
    }

    // ── spellcheck + LLM mode ────────────────────────────────────────────────
    if args.len() >= 3 && args[1] == "--spellcheck-llm" {
        let text = args[2..].join(" ");
        spellcheck_test(&text, true);
        return Ok(());
    }

    // ── full proof mode (spellcheck → grammar → LLM final decision) ──────────
    if args.len() >= 3 && args[1] == "--proof" {
        let text = args[2..].join(" ");
        proof_test(&text);
        return Ok(());
    }

    // ── setup mode ───────────────────────────────────────────────────────────
    if args.len() >= 2 && args[1] == "--setup" {
        return setup_hook();
    }

    // ── Codex setup mode ────────────────────────────────────────────────────
    if args.len() >= 2 && args[1] == "--setup-codex" {
        return setup_codex_hook();
    }

    // ── background mode ─────────────────────────────────────────────────────
    if args.len() >= 3 && args[1] == "--background" {
        background_work(&args[2]);
        return Ok(());
    }

    // Codex messages travel over stdin so long responses are not exposed in
    // process listings or constrained by command-line argument limits.
    if args.len() >= 2 && args[1] == "--background-message" {
        let mut message = String::new();
        io::stdin().read_to_string(&mut message)?;
        if !message.trim().is_empty() {
            background_message_work(message.trim());
        }
        return Ok(());
    }

    // ── transcript mode (read + summarize + speak any JSONL transcript) ─────
    // Usage: crustytts --transcript <path> [--cwd <path>]
    // Supports any JSONL transcript format (Claude Code, CherryPi, etc.).
    // When --cwd is provided, entries are filtered by CherryPi's cwd field.
    if args.len() >= 3 && args[1] == "--transcript" {
        let path = &args[2];
        let cwd = if args.len() >= 5 && args[3] == "--cwd" {
            Some(args[4].clone())
        } else {
            // Default to PWD when no explicit cwd is given
            env::var("PWD").ok().filter(|s| !s.is_empty())
        };

        let mut entries = load_jsonl(path);
        log(&format!(
            "transcript: loaded {} raw entries from {}",
            entries.len(),
            path
        ));

        if let Some(ref cwd_val) = cwd {
            let before = entries.len();
            entries = filter_by_cwd(entries, Some(cwd_val));
            log(&format!(
                "transcript: filtered {} -> {} entries by cwd={}",
                before,
                entries.len(),
                cwd_val
            ));
        }

        let context = build_context(&entries, 3000);
        log(&format!(
            "  context chars: {} | preview: {:.120?}",
            context.len(),
            context
        ));

        let text = summarize(&context);
        log(&format!("  speaking: {text:?}"));
        speak(&text);
        return Ok(());
    }

    // ── foreground mode ──────────────────────────────────────────────────────
    let mut raw = String::new();
    io::stdin().read_to_string(&mut raw)?;
    let raw = raw.trim();

    // Codex provides the final response directly. Its transcript format is not
    // a stable hook interface, so avoid parsing it when this field is present.
    if let Ok(payload) = serde_json::from_str::<HookPayload>(raw) {
        if let Some(message) = codex_stop_message(&payload) {
            let exe = env::current_exe().context("cannot determine own executable path")?;
            let mut child = Command::new(exe)
                .arg("--background-message")
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .context("failed to spawn Codex background child")?;
            child
                .stdin
                .take()
                .context("Codex background child stdin was not piped")?
                .write_all(message.as_bytes())
                .context("failed to send message to Codex background child")?;

            println!("{{\"continue\": true, \"suppressOutput\": true}}");
            return Ok(());
        }

        // Claude Code protocol: stdin has {"transcript_path": "..."}.
        if let Some(ref transcript_path) = payload.transcript_path
            && !transcript_path.is_empty()
        {
            // Skip background/observer sessions (claude-mem, subagent summarizers)
            if transcript_path.contains("observer-session") {
                println!("{{\"continue\": true, \"suppressOutput\": true}}");
                return Ok(());
            }

            // Spawn detached child for heavy work
            let exe = env::current_exe().context("cannot determine own executable path")?;
            let _child = Command::new(exe)
                .arg("--background")
                .arg(transcript_path)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .context("failed to spawn background child")?;

            // Signal Claude Code and exit (non-blocking)
            println!("{{\"continue\": true, \"suppressOutput\": true}}");
            return Ok(());
        }
    }

    // Try CherryPi stdin_context protocol: stdin has {"workspace": {"current_dir": "..."}}
    if let Ok(ctx) = serde_json::from_str::<CherryPiContext>(raw)
        && let Some(current_dir) = ctx.workspace.as_ref().and_then(|w| w.current_dir.as_ref())
        && !current_dir.is_empty()
    {
        log(&format!("cherrypi hook: workspace={current_dir}"));
        handle_cherrypi_hook(current_dir);
        return Ok(());
    }

    // Neither protocol matched — silently exit (flag day for old hooks without stdin_context)
    log("stdin: unrecognized payload — neither Claude Code nor CherryPi format");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn argv(items: &[&str]) -> Vec<String> {
        items.iter().map(std::string::ToString::to_string).collect()
    }

    struct TestDir(PathBuf);

    impl TestDir {
        fn new() -> Self {
            use std::sync::atomic::{AtomicU64, Ordering};
            static NEXT: AtomicU64 = AtomicU64::new(0);
            loop {
                let path = env::temp_dir().join(format!(
                    "crustytts-cli-test-{}-{}",
                    std::process::id(),
                    NEXT.fetch_add(1, Ordering::Relaxed)
                ));
                match std::fs::create_dir(&path) {
                    Ok(()) => return Self(path),
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                    Err(e) => panic!("cannot create test directory: {e}"),
                }
            }
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn say_plain_text_plays_and_joins_words() {
        let a = parse_say_args(&argv(&["hello", "there"])).unwrap();
        assert_eq!(a.text, "hello there");
        assert_eq!(a.output, None);
        assert_eq!(a.ogg_bitrate_kbps, None);
    }

    #[test]
    fn say_output_and_bitrate_parse() {
        let dir = TestDir::new();
        let path = dir.0.join("clip.ogg");
        let a = parse_say_args(&argv(&[
            "--output",
            path.to_str().unwrap(),
            "--ogg-bitrate",
            "48",
            "hi",
        ]))
        .unwrap();
        assert_eq!(a.output, Some(path));
        assert_eq!(a.ogg_bitrate_kbps, Some(48));
        assert_eq!(a.text, "hi");
    }

    #[test]
    fn say_double_dash_lets_text_look_like_a_flag() {
        let a = parse_say_args(&argv(&["--", "--output", "x.wav"])).unwrap();
        assert_eq!(a.text, "--output x.wav");
        assert_eq!(a.output, None, "flags after -- are text");
    }

    #[test]
    fn say_unknown_option_is_an_error_not_speech() {
        let err = parse_say_args(&argv(&["--outptu", "f.wav", "hi"])).unwrap_err();
        assert!(err.to_string().contains("unknown option --outptu"));
    }

    #[test]
    fn say_rejects_missing_or_flag_like_values() {
        assert!(parse_say_args(&argv(&["--output"])).is_err());
        assert!(parse_say_args(&argv(&["--output", "--ogg-bitrate", "48", "hi"])).is_err());
        assert!(parse_say_args(&argv(&["--ogg-bitrate"])).is_err());
        assert!(parse_say_args(&argv(&["--ogg-bitrate", "fast", "hi"])).is_err());
    }

    #[test]
    fn say_rejects_repeated_options() {
        let dir = TestDir::new();
        let path = dir.0.join("clip.wav");
        let p = path.to_str().unwrap();
        assert!(parse_say_args(&argv(&["--output", p, "--output", p, "hi"])).is_err());
    }

    #[test]
    fn say_needs_text() {
        assert!(parse_say_args(&argv(&[])).is_err());
        assert!(parse_say_args(&argv(&["--"])).is_err());
    }

    #[test]
    fn say_checks_the_output_before_the_model_loads() {
        // Unknown extension.
        assert!(parse_say_args(&argv(&["--output", "clip.mp3", "hi"])).is_err());
        // Directory that does not exist.
        let dir = TestDir::new();
        let missing = dir.0.join("absent").join("clip.wav");
        let err =
            parse_say_args(&argv(&["--output", missing.to_str().unwrap(), "hi"])).unwrap_err();
        assert!(err.to_string().contains("output directory"));
        assert!(
            err.to_string()
                .contains(&dir.0.join("absent").display().to_string())
        );
    }

    #[test]
    fn say_rejects_existing_output_directory() {
        let dir = TestDir::new();
        let path = dir.0.join("directory.wav");
        std::fs::create_dir(&path).unwrap();
        let error = parse_say_args(&argv(&["--output", path.to_str().unwrap(), "hi"])).unwrap_err();
        assert!(error.to_string().contains(&path.display().to_string()));
        assert!(error.to_string().contains("is a directory"));
    }

    #[test]
    fn say_bitrate_must_match_the_output_format() {
        let dir = TestDir::new();
        let wav = dir.0.join("clip.wav");
        let ogg = dir.0.join("clip.ogg");
        // Silently ignored before this check; now an error.
        assert!(
            parse_say_args(&argv(&[
                "--output",
                wav.to_str().unwrap(),
                "--ogg-bitrate",
                "48",
                "hi"
            ]))
            .is_err()
        );
        // Needs a file at all.
        assert!(parse_say_args(&argv(&["--ogg-bitrate", "48", "hi"])).is_err());
        // Range is checked up front too.
        assert!(
            parse_say_args(&argv(&[
                "--output",
                ogg.to_str().unwrap(),
                "--ogg-bitrate",
                "1",
                "hi"
            ]))
            .is_err()
        );
        assert!(
            parse_say_args(&argv(&[
                "--output",
                ogg.to_str().unwrap(),
                "--ogg-bitrate",
                "511",
                "hi"
            ]))
            .is_err()
        );
        assert!(
            parse_say_args(&argv(&[
                "--output",
                ogg.to_str().unwrap(),
                "--ogg-bitrate",
                "510",
                "hi"
            ]))
            .is_ok()
        );
    }

    #[test]
    #[ignore = "requires a local Kokoro model and voice embedding"]
    fn synthesizes_audio_with_real_kokoro_model() {
        use crustytts_core::{Synthesizer, Tokenizer};
        let model = std::env::var("CRUSTYTTS_ONNX_MODEL").expect("set CRUSTYTTS_ONNX_MODEL");
        let voice_path = std::env::var("CRUSTYTTS_VOICE").expect("set CRUSTYTTS_VOICE");
        let phonemes = crustytts_phonemize::phonemize("Hello world.");
        let tokens = crustytts_tokenizer::KokoroTokenizer.encode(&phonemes.phonemes);
        let voice = crustytts_voice::load_voice(voice_path).expect("load voice");
        let synthesizer = crustytts_kokoro::KokoroOnnx::load(model).expect("load Kokoro model");
        let audio = synthesizer
            .synthesize(&tokens, &voice)
            .expect("synthesize audio");
        assert_ne!(audio.samples, [] as [f32; 0]);
        assert!(audio.samples.iter().all(|sample| sample.is_finite()));
    }

    #[test]
    fn codex_stop_message_uses_nonempty_final_message() {
        let payload: HookPayload = serde_json::from_value(serde_json::json!({
            "hook_event_name": "Stop",
            "transcript_path": "/tmp/unstable-codex-rollout.jsonl",
            "last_assistant_message": "  Finished all tests.  "
        }))
        .unwrap();

        assert_eq!(codex_stop_message(&payload), Some("Finished all tests."));
    }

    #[test]
    fn codex_stop_message_rejects_other_events_and_empty_messages() {
        for value in [
            serde_json::json!({
                "hook_event_name": "SessionEnd",
                "last_assistant_message": "Finished all tests."
            }),
            serde_json::json!({
                "hook_event_name": "Stop",
                "last_assistant_message": "   "
            }),
        ] {
            let payload: HookPayload = serde_json::from_value(value).unwrap();
            assert_eq!(codex_stop_message(&payload), None);
        }
    }

    #[test]
    fn codex_message_context_supports_the_offline_fallback() {
        let context = codex_message_context("Finished all tests. Everything is ready.");
        assert_eq!(naive_fallback(&context), "Finished all tests.");
    }

    #[test]
    fn codex_setup_preserves_existing_hooks() {
        let mut root = serde_json::json!({
            "description": "existing user hooks",
            "hooks": {
                "SessionStart": [{
                    "hooks": [{"type": "command", "command": "session-notes"}]
                }],
                "Stop": [{
                    "hooks": [{
                        "type": "command",
                        "command": "if test -x /opt/orca-hook; then /opt/orca-hook; fi",
                        "timeout": 10
                    }]
                }]
            }
        });
        let original_orca = root["hooks"]["Stop"][0].clone();

        assert_eq!(merge_codex_hook(&mut root).unwrap(), 1);
        assert_eq!(root["description"], "existing user hooks");
        assert_eq!(root["hooks"]["Stop"][0], original_orca);
        assert_eq!(root["hooks"]["Stop"][1]["hooks"][0]["command"], "crustytts");
        assert_eq!(root["hooks"]["Stop"][1]["hooks"][0]["timeout"], 30);

        let once = root.clone();
        assert_eq!(merge_codex_hook(&mut root).unwrap(), 0);
        assert_eq!(root, once);
    }

    #[test]
    fn codex_setup_normalizes_imported_crustytts_hook() {
        let mut root = serde_json::json!({
            "hooks": {
                "Stop": [{
                    "matcher": "",
                    "hooks": [{
                        "type": "command",
                        "command": "/old/path/claude-stop-tts",
                        "stdin_context": true,
                        "statusMessage": "Speaking"
                    }]
                }]
            }
        });

        assert_eq!(merge_codex_hook(&mut root).unwrap(), 3);
        let handler = &root["hooks"]["Stop"][0]["hooks"][0];
        assert_eq!(handler["command"], "crustytts");
        assert_eq!(handler["timeout"], 30);
        assert_eq!(handler["statusMessage"], "Speaking");
        assert!(handler.get("stdin_context").is_none());
    }

    #[test]
    fn codex_setup_rejects_malformed_hook_shapes() {
        let mut root = serde_json::json!({"hooks": []});
        assert!(merge_codex_hook(&mut root).is_err());
    }
}
