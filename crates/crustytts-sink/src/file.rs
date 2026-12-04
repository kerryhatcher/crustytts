//! File output: 16-bit PCM WAV and Ogg/Opus.
//!
//! The format is picked from the file extension (`.wav` or `.ogg`). Audio is
//! encoded in memory and written in one go, so a failed encode never leaves a
//! partial file behind.
//!
//! Ogg output carries Opus, not Vorbis: libopus is the encoder that is
//! available here, and Opus in Ogg is a standard container (RFC 7845).

use std::io::{self, Write};
use std::ops::RangeInclusive;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crustytts_core::{Audio, Error};

/// Input rates libopus accepts without resampling. Kokoro produces 24 kHz.
const OPUS_RATES: [u32; 5] = [8_000, 12_000, 16_000, 24_000, 48_000];

/// Ogg Opus pre-skip and granule positions are always counted at 48 kHz (RFC 7845).
const OPUS_GRANULE_RATE: u64 = 48_000;

/// Opus frame length in milliseconds. 20 ms is the usual speech frame size.
const FRAME_MS: u32 = 20;

/// Largest packet we let libopus emit; 4000 bytes is the RFC 6716 recommendation.
const MAX_PACKET_BYTES: usize = 4000;

/// Default Opus bitrate. Mono speech is transparent at this rate.
pub const DEFAULT_OGG_BITRATE_KBPS: u32 = 64;

/// Opus bitrates the encoder accepts, in kbit/s.
pub const OGG_BITRATE_RANGE_KBPS: RangeInclusive<u32> = 6..=510;

/// Output container, inferred from the file extension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileFormat {
    Wav,
    Ogg,
}

impl FileFormat {
    /// Infer the format from `path`'s extension, case-insensitively.
    ///
    /// # Errors
    /// Returns an error when the extension is not supported.
    pub fn from_path(path: &Path) -> Result<Self, Error> {
        let ext = path
            .extension()
            .and_then(std::ffi::OsStr::to_str)
            .map(str::to_ascii_lowercase);
        match ext.as_deref() {
            Some("wav") => Ok(FileFormat::Wav),
            Some("ogg") => Ok(FileFormat::Ogg),
            _ => Err(Error::Audio(format!(
                "cannot pick an audio format for {}: use a .wav or .ogg extension",
                path.display()
            ))),
        }
    }
}

/// Encoder settings for file output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncodeOptions {
    /// Opus target bitrate in kbit/s, within [`OGG_BITRATE_RANGE_KBPS`]. Ignored for WAV.
    pub ogg_bitrate_kbps: u32,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            ogg_bitrate_kbps: DEFAULT_OGG_BITRATE_KBPS,
        }
    }
}

/// Encode `audio` in the format implied by `path`'s extension and write it there.
///
/// # Errors
/// Returns an error if the format, encoding, or file write fails.
pub fn write_file(audio: &Audio, path: &Path, opts: EncodeOptions) -> Result<(), Error> {
    let bytes = match FileFormat::from_path(path)? {
        FileFormat::Wav => encode_wav(audio)?,
        FileFormat::Ogg => encode_ogg_opus(audio, opts.ogg_bitrate_kbps)?,
    };
    write_atomic(path, |file| file.write_all(&bytes))
        .map_err(|e| Error::Audio(format!("cannot write {}: {e}", path.display())))
}

// Create the temporary file beside the target so the final rename stays on one filesystem.
fn write_atomic(
    path: &Path,
    write: impl FnOnce(&mut std::fs::File) -> io::Result<()>,
) -> io::Result<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let mut target = path.to_path_buf();
    for _ in 0..40 {
        match std::fs::symlink_metadata(&target) {
            Ok(metadata) if metadata.file_type().is_symlink() => {
                let link = std::fs::read_link(&target)?;
                target = if link.is_absolute() {
                    link
                } else {
                    target.parent().unwrap_or(Path::new(".")).join(link)
                };
            }
            Ok(_) => break,
            Err(e) if e.kind() == io::ErrorKind::NotFound => break,
            Err(e) => return Err(e),
        }
    }
    if std::fs::symlink_metadata(&target).is_ok_and(|m| m.file_type().is_symlink()) {
        return Err(io::Error::other("too many symbolic links"));
    }
    let path = target.as_path();
    match std::fs::metadata(path) {
        Ok(metadata) if !metadata.is_file() => {
            return Err(io::Error::other("destination is not a regular file"));
        }
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let (temp, mut file) = loop {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let temp = dir.join(format!(".crustytts-{}-{id}.tmp", std::process::id()));
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        match options.open(&temp) {
            Ok(file) => break (temp, file),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
    };
    let result = write(&mut file).and_then(|()| match std::fs::metadata(path) {
        Ok(metadata) => {
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                if file.metadata()?.gid() != metadata.gid() {
                    std::os::unix::fs::chown(&temp, None, Some(metadata.gid()))?;
                }
            }
            file.set_permissions(metadata.permissions())
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    });
    let result = result.and_then(|()| file.sync_all());
    drop(file);
    let result = result.and_then(|()| std::fs::rename(&temp, path));
    if result.is_err() {
        let _ = std::fs::remove_file(&temp);
    }
    result
}

/// Encode as a canonical 44-byte-header WAV: mono, 16-bit signed PCM.
///
/// Samples outside [-1, 1] are clipped.
///
/// # Errors
/// Returns an error for an invalid sample rate or an oversized audio buffer.
pub fn encode_wav(audio: &Audio) -> Result<Vec<u8>, Error> {
    check_rate(audio.sample_rate)?;

    let (data_len, riff_len, capacity) = wav_lengths(audio.samples.len())?;
    let rate = audio.sample_rate;
    let byte_rate = rate
        .checked_mul(2)
        .ok_or_else(|| Error::Audio(format!("sample rate {rate} Hz is out of range")))?;

    let mut out = Vec::with_capacity(capacity);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_len.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // fmt chunk size for PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // format: PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // channels: mono
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes()); // block align: 1 channel × 2 bytes
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for &s in &audio.samples {
        out.extend_from_slice(&f32_to_i16(s).to_le_bytes());
    }
    Ok(out)
}

fn wav_lengths(samples: usize) -> Result<(u32, u32, usize), Error> {
    let lengths = samples.checked_mul(2).and_then(|n| {
        let data = u32::try_from(n).ok()?;
        Some((data, data.checked_add(36)?, n.checked_add(44)?))
    });
    lengths.ok_or_else(|| Error::Audio("audio is too long for a WAV file".into()))
}

/// Check that Ogg Opus can encode `sample_rate` audio at `bitrate_kbps`.
///
/// Callers can run this before synthesis, so bad settings fail before a model loads.
///
/// # Errors
/// Returns an error if the sample rate or bitrate is unsupported.
pub fn check_ogg_settings(sample_rate: u32, bitrate_kbps: u32) -> Result<(), Error> {
    if !OPUS_RATES.contains(&sample_rate) {
        return Err(Error::Audio(format!(
            "Ogg Opus needs 8, 12, 16, 24 or 48 kHz audio, got {sample_rate} Hz"
        )));
    }
    if !OGG_BITRATE_RANGE_KBPS.contains(&bitrate_kbps) {
        return Err(Error::Audio(format!(
            "Opus bitrate must be {}–{} kbit/s, got {bitrate_kbps}",
            OGG_BITRATE_RANGE_KBPS.start(),
            OGG_BITRATE_RANGE_KBPS.end()
        )));
    }
    Ok(())
}

/// Encode as Opus inside an Ogg container (RFC 7845), mono, at `bitrate_kbps`.
///
/// The input rate must be one libopus accepts (8, 12, 16, 24 or 48 kHz).
/// Silent input still yields one valid frame, so the stream always ends properly.
///
/// # Errors
/// Returns an error if settings are invalid or encoding fails.
pub fn encode_ogg_opus(audio: &Audio, bitrate_kbps: u32) -> Result<Vec<u8>, Error> {
    let rate = audio.sample_rate;
    check_ogg_settings(rate, bitrate_kbps)?;

    let mut encoder = opus::Encoder::new(rate, opus::Channels::Mono, opus::Application::Audio)
        .map_err(opus_err)?;
    encoder
        .set_bitrate(opus::Bitrate::Bits(
            i32::try_from(bitrate_kbps).map_err(|_| Error::Audio("invalid bitrate".into()))? * 1000,
        ))
        .map_err(opus_err)?;

    // Encoder look-ahead is in input samples. The Ogg header wants 48 kHz units.
    let lookahead = usize::try_from(encoder.get_lookahead().map_err(opus_err)?.max(0))
        .map_err(|_| Error::Audio("invalid Opus lookahead".into()))?;
    let pre_skip = u16::try_from(lookahead as u64 * OPUS_GRANULE_RATE / u64::from(rate))
        .map_err(|_| Error::Audio("Opus lookahead is too large".into()))?;

    let frame_len = (rate * FRAME_MS / 1000) as usize;
    let total = audio.samples.len();
    // The encoder holds back `lookahead` samples, so pad with silence until
    // the last real sample has come out. Always at least one frame, so silent
    // or empty input still has audio packets.
    let frames = (total + lookahead).div_ceil(frame_len).max(1);
    // Final granule: pre-skip plus the real length. Decoders trim the padding.
    let final_granule = u64::from(pre_skip) + total as u64 * OPUS_GRANULE_RATE / u64::from(rate);

    let serial = stream_serial();
    let mut out = Vec::new();
    {
        let mut w = ogg::PacketWriter::new(&mut out);
        w.write_packet(
            opus_head(pre_skip, rate),
            serial,
            ogg::PacketWriteEndInfo::EndPage,
            0,
        )
        .map_err(io_err)?;
        w.write_packet(opus_tags(), serial, ogg::PacketWriteEndInfo::EndPage, 0)
            .map_err(io_err)?;

        let mut frame = vec![0f32; frame_len];
        let mut packet = vec![0u8; MAX_PACKET_BYTES];
        for i in 0..frames {
            let start = (i * frame_len).min(total);
            let end = ((i + 1) * frame_len).min(total);
            frame.fill(0.0);
            frame[..end - start].copy_from_slice(&audio.samples[start..end]);

            let n = encoder
                .encode_float(&frame, &mut packet)
                .map_err(opus_err)?;

            // RFC 7845 §4.3: PCM position = granule − pre-skip. So a page's granule
            // counts every decoded sample up to the end of its last packet, pre-skip
            // included. Only the final page subtracts the padding it carries.
            let (granule, info) = if i + 1 == frames {
                (final_granule, ogg::PacketWriteEndInfo::EndStream)
            } else {
                let decoded = ((i + 1) * frame_len) as u64 * OPUS_GRANULE_RATE / u64::from(rate);
                (
                    decoded.min(final_granule),
                    ogg::PacketWriteEndInfo::NormalPacket,
                )
            };
            w.write_packet(packet[..n].to_vec(), serial, info, granule)
                .map_err(io_err)?;
        }
    }
    Ok(out)
}

fn check_rate(rate: u32) -> Result<(), Error> {
    if rate == 0 {
        return Err(Error::Audio("audio has a sample rate of 0 Hz".into()));
    }
    Ok(())
}

/// Clip to [-1, 1] and scale to signed 16-bit.
#[expect(
    clippy::cast_possible_truncation,
    reason = "samples are clamped to the i16 range"
)]
fn f32_to_i16(s: f32) -> i16 {
    (s.clamp(-1.0, 1.0) * 32767.0).round() as i16
}

/// The `OpusHead` identification header (RFC 7845 §5.1).
fn opus_head(pre_skip: u16, input_rate: u32) -> Vec<u8> {
    let mut h = Vec::with_capacity(19);
    h.extend_from_slice(b"OpusHead");
    h.push(1); // version
    h.push(1); // channel count: mono
    h.extend_from_slice(&pre_skip.to_le_bytes());
    h.extend_from_slice(&input_rate.to_le_bytes());
    h.extend_from_slice(&0i16.to_le_bytes()); // output gain
    h.push(0); // channel mapping family 0: mono/stereo
    h
}

/// The `OpusTags` comment header (RFC 7845 §5.2), with no user comments.
fn opus_tags() -> Vec<u8> {
    let vendor = concat!("crustytts ", env!("CARGO_PKG_VERSION"));
    let mut t = Vec::new();
    t.extend_from_slice(b"OpusTags");
    t.extend_from_slice(
        &(u32::try_from(vendor.len()).expect("vendor string fits in u32")).to_le_bytes(),
    );
    t.extend_from_slice(vendor.as_bytes());
    t.extend_from_slice(&0u32.to_le_bytes());
    t
}

/// A serial number for the Ogg logical stream. Only needs to differ between files.
fn stream_serial() -> u32 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(1, |d| d.subsec_nanos())
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "map_err passes errors by value"
)]
fn opus_err(e: opus::Error) -> Error {
    Error::Audio(format!("Opus encoder: {e}"))
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "map_err passes errors by value"
)]
fn io_err(e: io::Error) -> Error {
    Error::Audio(format!("Ogg writer: {e}"))
}

#[cfg(test)]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "test signals use small, positive sample counts"
)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn tone(rate: u32, seconds: f32, amplitude: f32) -> Audio {
        let n = (rate as f32 * seconds) as usize;
        let samples = (0..n)
            .map(|i| {
                amplitude * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / rate as f32).sin()
            })
            .collect();
        Audio {
            samples,
            sample_rate: rate,
        }
    }

    fn rms(xs: &[f32]) -> f32 {
        (xs.iter().map(|x| x * x).sum::<f32>() / xs.len() as f32).sqrt()
    }

    #[test]
    fn format_comes_from_extension() {
        assert_eq!(
            FileFormat::from_path(Path::new("a.wav")).unwrap(),
            FileFormat::Wav
        );
        assert_eq!(
            FileFormat::from_path(Path::new("A.OGG")).unwrap(),
            FileFormat::Ogg
        );
        assert!(FileFormat::from_path(Path::new("a.mp3")).is_err());
        assert!(FileFormat::from_path(Path::new("no_extension")).is_err());
    }

    #[test]
    fn wav_has_canonical_header_and_clipped_samples() {
        let audio = Audio {
            samples: vec![0.0, 1.0, -1.0, 2.0],
            sample_rate: 24_000,
        };
        let b = encode_wav(&audio).unwrap();

        assert_eq!(&b[0..4], b"RIFF");
        assert_eq!(&b[8..12], b"WAVE");
        assert_eq!(&b[12..16], b"fmt ");
        assert_eq!(u16::from_le_bytes([b[20], b[21]]), 1, "PCM");
        assert_eq!(u16::from_le_bytes([b[22], b[23]]), 1, "mono");
        assert_eq!(u32::from_le_bytes(b[24..28].try_into().unwrap()), 24_000);
        assert_eq!(u16::from_le_bytes([b[34], b[35]]), 16, "bits per sample");
        assert_eq!(&b[36..40], b"data");
        assert_eq!(u32::from_le_bytes(b[40..44].try_into().unwrap()), 8);
        assert_eq!(b.len(), 44 + 8);

        let sample = |i: usize| i16::from_le_bytes([b[44 + 2 * i], b[45 + 2 * i]]);
        assert_eq!(sample(0), 0);
        assert_eq!(sample(1), 32767);
        assert_eq!(sample(2), -32767);
        assert_eq!(sample(3), 32767, "out-of-range samples are clipped");
    }

    #[test]
    fn ogg_round_trips_through_an_opus_decoder() {
        let rate = 24_000;
        let audio = tone(rate, 1.0, 0.5);
        let bytes = encode_ogg_opus(&audio, 64).unwrap();

        let mut reader = ogg::PacketReader::new(Cursor::new(bytes));
        let head = reader.read_packet_expected().unwrap();
        assert_eq!(&head.data[0..8], b"OpusHead");
        let pre_skip = u16::from_le_bytes([head.data[10], head.data[11]]) as usize;
        assert_eq!(
            u32::from_le_bytes(head.data[12..16].try_into().unwrap()),
            rate
        );
        let tags = reader.read_packet_expected().unwrap();
        assert_eq!(&tags.data[0..8], b"OpusTags");

        let mut decoder = opus::Decoder::new(rate, opus::Channels::Mono).unwrap();
        let mut decoded_samples = Vec::new();
        let mut buf = vec![0f32; 5760];
        let mut last = None;
        while let Some(packet) = reader.read_packet().unwrap() {
            let n = decoder.decode_float(&packet.data, &mut buf, false).unwrap();
            decoded_samples.extend_from_slice(&buf[..n]);
            last = Some((packet.last_in_stream(), packet.absgp_page()));
        }

        // The final granule is pre-skip plus the real length, at 48 kHz.
        let (is_last, granule) = last.expect("at least one audio packet");
        assert!(is_last, "stream must end with an end-of-stream page");
        assert_eq!(granule, pre_skip as u64 + 2 * audio.samples.len() as u64);

        // Decoding the audio after pre-skip should give back the tone's level.
        let start = pre_skip * rate as usize / 48_000;
        let body = &decoded_samples[start..start + audio.samples.len()];
        let expected = 0.5 / 2f32.sqrt();
        let got = rms(body);
        assert!(
            (got - expected).abs() < expected * 0.1,
            "rms {got} should be close to {expected}"
        );
    }

    #[test]
    fn empty_audio_still_produces_a_valid_stream() {
        let audio = Audio {
            samples: vec![],
            sample_rate: 24_000,
        };
        let bytes = encode_ogg_opus(&audio, 64).unwrap();
        let mut reader = ogg::PacketReader::new(Cursor::new(bytes));
        let mut count = 0;
        let mut last_granule = None;
        while let Some(p) = reader.read_packet().unwrap() {
            count += 1;
            last_granule = Some(p.absgp_page());
        }
        assert_eq!(count, 3, "OpusHead, OpusTags and one silent frame");
        // Nothing to play: the granule is pre-skip alone.
        let pre_skip = last_granule.unwrap();
        assert!(pre_skip < 48_000 / 100);
    }

    /// What the granule tests need from one decoded Ogg Opus packet.
    struct Seen {
        /// Decoder output through this packet, counted at 48 kHz, pre-skip included.
        decoded_48k: u64,
        granule: u64,
        last_in_page: bool,
        last_in_stream: bool,
    }

    /// Decode an Ogg Opus stream. Returns the pre-skip, every decoded sample at
    /// `rate`, and one `Seen` per packet.
    fn decode_stream(bytes: Vec<u8>, rate: u32) -> (usize, Vec<f32>, Vec<Seen>) {
        let mut reader = ogg::PacketReader::new(Cursor::new(bytes));
        let head = reader.read_packet_expected().unwrap();
        assert_eq!(&head.data[0..8], b"OpusHead");
        let pre_skip = u16::from_le_bytes([head.data[10], head.data[11]]) as usize;
        let tags = reader.read_packet_expected().unwrap();
        assert_eq!(&tags.data[0..8], b"OpusTags");

        let mut decoder = opus::Decoder::new(rate, opus::Channels::Mono).unwrap();
        let mut buf = vec![0f32; 5760];
        let mut samples = Vec::new();
        let mut seen = Vec::new();
        while let Some(packet) = reader.read_packet().unwrap() {
            let n = decoder.decode_float(&packet.data, &mut buf, false).unwrap();
            samples.extend_from_slice(&buf[..n]);
            seen.push(Seen {
                decoded_48k: samples.len() as u64 * 48_000 / u64::from(rate),
                granule: packet.absgp_page(),
                last_in_page: packet.last_in_page(),
                last_in_stream: packet.last_in_stream(),
            });
        }
        (pre_skip, samples, seen)
    }

    /// Encode a 1 s tone at `rate`, decode it, and check the end and the level.
    fn round_trips_at(rate: u32) {
        let audio = tone(rate, 1.0, 0.5);
        let (pre_skip, decoded, seen) = decode_stream(encode_ogg_opus(&audio, 64).unwrap(), rate);

        let last = seen.last().expect("at least one audio packet");
        assert!(last.last_in_stream, "stream must end with end-of-stream");
        let n = audio.samples.len() as u64;
        assert_eq!(last.granule, pre_skip as u64 + n * 48_000 / u64::from(rate));

        let start = pre_skip * rate as usize / 48_000;
        let body = &decoded[start..start + audio.samples.len()];
        let expected = 0.5 / 2f32.sqrt();
        let got = rms(body);
        assert!(
            (got - expected).abs() < expected * 0.1,
            "{rate} Hz: rms {got} should be close to {expected}"
        );
    }

    #[test]
    fn ogg_round_trips_at_every_opus_rate() {
        for rate in [8_000, 16_000, 48_000] {
            round_trips_at(rate);
        }
    }

    #[test]
    fn granules_count_decoded_samples_on_every_page() {
        for rate in [24_000, 48_000] {
            let audio = tone(rate, 30.0, 0.5);
            let (pre_skip, _, seen) = decode_stream(encode_ogg_opus(&audio, 64).unwrap(), rate);
            let pages: Vec<&Seen> = seen.iter().filter(|p| p.last_in_page).collect();
            assert!(
                pages.len() >= 4,
                "{rate} Hz: expected at least four audio pages"
            );
            for pair in pages.windows(2) {
                assert!(
                    pair[0].granule <= pair[1].granule,
                    "{rate} Hz: page granules decreased"
                );
            }
            for page in pages.iter().filter(|p| !p.last_in_stream) {
                assert_eq!(
                    page.granule, page.decoded_48k,
                    "{rate} Hz: intermediate page granule must count decoded samples without adding pre-skip"
                );
            }
            let last = pages.last().unwrap();
            assert!(last.last_in_stream);
            assert_eq!(
                last.granule,
                pre_skip as u64 + audio.samples.len() as u64 * 48_000 / u64::from(rate)
            );
        }
    }

    struct TestDir(std::path::PathBuf);

    impl TestDir {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            loop {
                let path = std::env::temp_dir().join(format!(
                    "crustytts-sink-test-{}-{}",
                    std::process::id(),
                    NEXT.fetch_add(1, Ordering::Relaxed)
                ));
                match std::fs::create_dir(&path) {
                    Ok(()) => return Self(path),
                    Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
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
    fn wav_lengths_include_header_overhead() {
        let riff_limit = (u32::MAX as usize - 36) / 2;
        let capacity_limit = (usize::MAX - 44) / 2;
        let limit = riff_limit.min(capacity_limit);
        assert!(wav_lengths(limit).is_ok());
        assert!(wav_lengths(limit + 1).is_err());
        if riff_limit < capacity_limit {
            assert!(wav_lengths(riff_limit + 1).is_err());
        }
    }

    #[cfg(unix)]
    #[test]
    fn overwrite_preserves_private_permissions() {
        use std::os::unix::fs::PermissionsExt;
        let dir = TestDir::new();
        let path = dir.0.join("private.wav");
        std::fs::write(&path, b"old").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        write_atomic(&path, |file| file.write_all(b"new")).unwrap();
        assert_eq!(
            std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }

    #[cfg(unix)]
    #[test]
    fn overwrite_preserves_group_read_permissions() {
        use std::os::unix::fs::PermissionsExt;
        let dir = TestDir::new();
        let path = dir.0.join("group.wav");
        std::fs::write(&path, b"old").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o640)).unwrap();
        write_atomic(&path, |file| file.write_all(b"new")).unwrap();
        assert_eq!(
            std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o640
        );
    }

    #[cfg(unix)]
    #[test]
    #[ignore = "requires membership in a group different from the test directory default"]
    fn overwrite_preserves_destination_group() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};

        let dir = TestDir::new();
        let probe = dir.0.join("probe");
        std::fs::write(&probe, b"").unwrap();
        let default_group = std::fs::metadata(&probe).unwrap().gid();
        let groups = std::process::Command::new("id").arg("-G").output().unwrap();
        assert!(groups.status.success());
        let groups = String::from_utf8(groups.stdout).unwrap();
        let group = groups
            .split_whitespace()
            .map(|g| g.parse::<u32>().unwrap())
            .find(|&g| g != default_group)
            .expect("test requires membership in a group different from the test directory's default file group");

        let path = dir.0.join("group.wav");
        std::fs::write(&path, b"old").unwrap();
        std::os::unix::fs::chown(&path, None, Some(group)).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o640)).unwrap();
        write_atomic(&path, |file| file.write_all(b"new")).unwrap();
        let metadata = std::fs::metadata(&path).unwrap();
        assert_eq!(metadata.gid(), group);
        assert_eq!(metadata.permissions().mode() & 0o777, 0o640);
    }

    #[cfg(unix)]
    #[test]
    fn overwrite_follows_symlink() {
        use std::os::unix::fs::symlink;
        let dir = TestDir::new();
        let target = dir.0.join("target.wav");
        let link = dir.0.join("link.wav");
        std::fs::write(&target, b"old").unwrap();
        symlink("target.wav", &link).unwrap();
        write_atomic(&link, |file| file.write_all(b"new")).unwrap();
        assert!(
            std::fs::symlink_metadata(&link)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(std::fs::read(&target).unwrap(), b"new");
    }

    #[cfg(unix)]
    #[test]
    fn symlink_to_fifo_is_rejected_without_changes() {
        use std::os::unix::fs::{FileTypeExt, symlink};
        let dir = TestDir::new();
        let fifo = dir.0.join("fifo");
        let link = dir.0.join("clip.wav");
        assert!(
            std::process::Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .unwrap()
                .success()
        );
        symlink("fifo", &link).unwrap();
        assert!(write_file(&tone(24_000, 0.1, 0.5), &link, EncodeOptions::default()).is_err());
        assert!(
            std::fs::symlink_metadata(&link)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(std::fs::read_link(&link).unwrap(), Path::new("fifo"));
        assert!(
            std::fs::symlink_metadata(&fifo)
                .unwrap()
                .file_type()
                .is_fifo()
        );
        assert_eq!(std::fs::read_dir(&dir.0).unwrap().count(), 2);
    }

    #[test]
    fn write_file_overwrites_existing_regular_wav() {
        let dir = TestDir::new();
        let path = dir.0.join("clip.wav");
        std::fs::write(&path, b"old").unwrap();
        write_file(&tone(24_000, 0.1, 0.5), &path, EncodeOptions::default()).unwrap();
        assert_eq!(&std::fs::read(&path).unwrap()[..4], b"RIFF");
    }

    #[test]
    fn failed_write_preserves_existing_file() {
        let temp = TestDir::new();
        let dir = &temp.0;
        let path = dir.join("clip.wav");
        std::fs::write(&path, b"existing").unwrap();
        let result = write_atomic(&path, |file| {
            file.write_all(b"partial")?;
            Err(io::Error::other("injected failure"))
        });
        assert!(result.is_err());
        assert_eq!(std::fs::read(&path).unwrap(), b"existing");
        assert_eq!(std::fs::read_dir(dir).unwrap().count(), 1);
    }

    #[test]
    fn write_file_picks_the_format_from_the_extension() {
        let temp = TestDir::new();
        let dir = &temp.0;
        let audio = tone(24_000, 0.5, 0.5);

        let wav = dir.join("clip.WAV");
        write_file(&audio, &wav, EncodeOptions::default()).unwrap();
        assert_eq!(&std::fs::read(&wav).unwrap()[0..4], b"RIFF");

        let ogg_path = dir.join("clip.ogg");
        write_file(
            &audio,
            &ogg_path,
            EncodeOptions {
                ogg_bitrate_kbps: 32,
            },
        )
        .unwrap();
        assert_eq!(&std::fs::read(&ogg_path).unwrap()[0..4], b"OggS");

        let bad = dir.join("clip.mp3");
        assert!(write_file(&audio, &bad, EncodeOptions::default()).is_err());
        assert!(!bad.exists(), "nothing is written for an unknown extension");

        let missing = dir.join("no-such-dir").join("clip.wav");
        assert!(write_file(&audio, &missing, EncodeOptions::default()).is_err());
    }

    #[test]
    fn settings_are_checked_before_encoding() {
        assert!(check_ogg_settings(24_000, 64).is_ok());
        assert!(check_ogg_settings(48_000, 510).is_ok());
        assert!(check_ogg_settings(22_050, 64).is_err());
        assert!(check_ogg_settings(24_000, 5).is_err());
        assert!(check_ogg_settings(24_000, 511).is_err());
    }

    #[test]
    fn unsupported_rates_and_bitrates_are_rejected() {
        let audio = tone(22_050, 0.1, 0.5);
        assert!(encode_ogg_opus(&audio, 64).is_err());
        assert!(encode_ogg_opus(&tone(24_000, 0.1, 0.5), 1).is_err());
    }
}
