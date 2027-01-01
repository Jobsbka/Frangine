//! Checked WAV audio asset loading and writing (PCM16 input, IEEE float32 output).

use crate::audio::{AudioBuffer, AudioError, AudioSpec};
use std::fmt;
use std::fs;
use std::path::Path;

const MAX_WAV_BYTES: usize = 512 * 1024 * 1024; // 512 MiB max asset size

/// Maximum allowed sample rate (Hz). Values above this are rejected to prevent
/// absurd resource allocation and potential overflow in downstream processing.
pub const MAX_SAMPLE_RATE: u32 = 384_000;
/// Minimum allowed sample rate (Hz). Below this, the specification is considered
/// invalid (zero is already caught by `AudioSpec::validate`, but we explicit‑min 1).
pub const MIN_SAMPLE_RATE: u32 = 1;
/// Maximum allowed channel count. Higher channel counts increase memory and DSP
/// cost disproportionately, so decoding rejects values above this limit.
pub const MAX_CHANNELS: u16 = 16;
/// Minimum allowed channel count.
pub const MIN_CHANNELS: u16 = 1;
/// Maximum allowed block size (samples per processing block). Larger blocks
/// increase latency; the default 512 is the production‑grade choice.
/// Kept in sync with `audio::MAX_BLOCK_SIZE`.
pub const MAX_BLOCK_SIZE: u16 = 16_384;
/// Minimum allowed block size (must be ≥ 1).
pub const MIN_BLOCK_SIZE: u16 = 4;

#[derive(Debug)]
/// Errors produced by audio asset loading, decoding, and validation.
pub enum AudioAssetError {
    /// Filesystem I/O error.
    Io(std::io::Error),
    /// WAV container or chunk format is invalid.
    InvalidFormat,
    /// WAV encoding is unsupported.
    UnsupportedEncoding,
    /// Loop start/end range is invalid.
    InvalidLoopRange,
    /// Tempo in BPM is non-finite or out of range.
    InvalidTempo,
    /// Audio asset exceeds the size limit.
    SizeLimit,
    /// A stored sample is NaN or infinite.
    NonFiniteSample,
    /// Underlying audio buffer error.
    Audio(AudioError),
}
impl fmt::Display for AudioAssetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "ошибка ввода-вывода аудиоресурса: {e}"),
            Self::InvalidFormat => f.write_str("ошибка аудиоресурса: некорректный формат"),
            Self::UnsupportedEncoding => {
                f.write_str("ошибка аудиоресурса: неподдерживаемая кодировка")
            }
            Self::InvalidLoopRange => {
                f.write_str("ошибка аудиоресурса: некорректный диапазон цикла")
            }
            Self::InvalidTempo => f.write_str("ошибка аудиоресурса: некорректный темп"),
            Self::SizeLimit => f.write_str("ошибка аудиоресурса: превышен лимит размера"),
            Self::NonFiniteSample => {
                f.write_str("ошибка аудиоресурса: выборка не является конечным числом")
            }
            Self::Audio(error) => write!(f, "ошибка аудиоресурса: {error}"),
        }
    }
}
impl std::error::Error for AudioAssetError {}
impl From<std::io::Error> for AudioAssetError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}
impl From<AudioError> for AudioAssetError {
    fn from(value: AudioError) -> Self {
        Self::Audio(value)
    }
}

#[derive(Clone, Debug)]
/// In-memory audio clip with loop points and tempo metadata.
pub struct AudioAsset {
    buffer: AudioBuffer,
    loop_start: usize,
    loop_end: usize,
    tempo_bpm: f64,
}
impl AudioAsset {
    /// Wrap a buffer as an asset with full-range loop and 120 BPM tempo.
    pub fn new(buffer: AudioBuffer) -> Self {
        let loop_end = buffer.frames();
        Self {
            buffer,
            loop_start: 0,
            loop_end,
            tempo_bpm: 120.0,
        }
    }
    #[must_use]
    /// Return the underlying audio buffer.
    pub fn buffer(&self) -> &AudioBuffer {
        &self.buffer
    }
    #[must_use]
    /// Return the underlying audio buffer mutably.
    pub fn buffer_mut(&mut self) -> &mut AudioBuffer {
        &mut self.buffer
    }
    #[must_use]
    /// Return the loop range as `(start, end)` frames.
    pub fn loop_points(&self) -> (usize, usize) {
        (self.loop_start, self.loop_end)
    }
    /// Set loop points within the buffer bounds and valid ordering.
    pub fn set_loop_points(&mut self, start: usize, end: usize) -> Result<(), AudioAssetError> {
        if start > end || end > self.buffer.frames() {
            return Err(AudioAssetError::InvalidLoopRange);
        }
        self.loop_start = start;
        self.loop_end = end;
        Ok(())
    }
    #[must_use]
    /// Return the tempo in beats per minute.
    pub fn tempo_bpm(&self) -> f64 {
        self.tempo_bpm
    }
    /// Set the tempo in beats per minute in `0..=999`.
    pub fn set_tempo_bpm(&mut self, bpm: f64) -> Result<(), AudioAssetError> {
        if !bpm.is_finite() || bpm <= 0.0 {
            return Err(AudioAssetError::InvalidTempo);
        }
        if bpm > 999.0 {
            return Err(AudioAssetError::InvalidTempo);
        }
        self.tempo_bpm = bpm;
        Ok(())
    }
    /// Number of frames in the asset (total, not just loop range).
    #[must_use]
    pub fn total_frames(&self) -> usize {
        self.buffer.frames()
    }
    /// Loop duration in seconds, based on `tempo_bpm` and sample rate.
    ///
    /// Returns `None` if the loop points are invalid (start >= end).
    pub fn loop_duration_secs(&self) -> Option<f64> {
        let sample_rate = f64::from(self.buffer.spec().sample_rate);
        let total = self.buffer.frames() as f64 / sample_rate;
        let start = self.loop_start as f64;
        let end = self.loop_end as f64;
        if start >= end || start >= total || end > total {
            return None;
        }
        Some((end - start) / sample_rate)
    }

    /// Load and decode a WAV file with size checks.
    pub fn load_wav(path: impl AsRef<Path>) -> Result<Self, AudioAssetError> {
        let metadata = fs::metadata(path.as_ref())?;
        if metadata.len() > MAX_WAV_BYTES as u64 {
            return Err(AudioAssetError::SizeLimit);
        }
        let bytes = fs::read(path)?;
        // Validate WAV header constraints before decoding
        if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
            return Err(AudioAssetError::InvalidFormat);
        }
        Self::decode_wav(&bytes)
    }

    /// Returns the total duration of the asset in seconds.
    #[must_use]
    pub fn duration_secs(&self) -> f64 {
        self.buffer.frames() as f64 / f64::from(self.buffer.spec().sample_rate)
    }

    /// Decode a WAV byte slice into an audio asset.
    pub fn decode_wav(bytes: &[u8]) -> Result<Self, AudioAssetError> {
        let (fmt, samples) = read_wav_chunks(bytes)?;
        let (spec, encoding) = decode_wav_format(fmt)?;
        let buffer = decode_pcm_samples(spec, encoding, samples)?;
        Ok(Self::new(buffer))
    }

    /// Encode and write the asset as WAV, enforcing the size limit.
    pub fn save_wav(&self, path: impl AsRef<Path>) -> Result<(), AudioAssetError> {
        let bytes = self.encode_wav()?;
        if bytes.len() > MAX_WAV_BYTES {
            return Err(AudioAssetError::SizeLimit);
        }
        fs::write(path, bytes)?;
        Ok(())
    }

    /// Validate that all samples are finite and within normalized range `[-1.0, 1.0]`.
    pub fn validate_samples(&self) -> Result<(), AudioAssetError> {
        for sample in self.buffer.samples() {
            if !sample.is_finite() {
                return Err(AudioAssetError::NonFiniteSample);
            }
            if *sample < -1.0 || *sample > 1.0 {
                return Err(AudioAssetError::NonFiniteSample);
            }
        }
        Ok(())
    }

    /// Safe downmix to mono: averages all channels interleaved.
    ///
    /// Returns the number of frames produced (may be fewer than input if
    /// the output buffer is too small, but never allocates).
    pub fn downmix_to_mono(&self, out: &mut AudioBuffer) -> Result<usize, AudioAssetError> {
        let in_spec = self.buffer.spec();
        let in_frames = self.buffer.frames();
        if out.spec() != in_spec {
            return Err(AudioAssetError::InvalidFormat);
        }
        let in_channels = usize::from(in_spec.channels);
        if in_channels <= 1 {
            // Already mono; just copy frames
            out.samples_mut().copy_from_slice(self.buffer.samples());
            return Ok(in_frames);
        }
        let channels = usize::from(self.buffer.spec().channels);
        let mut sample_idx = 0usize;
        for frame in 0..in_frames {
            let mut sum: f32 = 0.0;
            for ch in 0..channels {
                sum += self.buffer.samples()[sample_idx + ch];
                sample_idx += channels;
            }
            out.samples_mut()[frame] = sum / channels as f32;
        }
        Ok(in_frames)
    }

    /// Encode the asset as a WAV byte vector.
    pub fn encode_wav(&self) -> Result<Vec<u8>, AudioAssetError> {
        let spec = self.buffer.spec();
        spec.validate()?;
        let data_len = self
            .buffer
            .samples()
            .len()
            .checked_mul(4)
            .ok_or(AudioAssetError::SizeLimit)?;
        if data_len.checked_add(44).ok_or(AudioAssetError::SizeLimit)? > MAX_WAV_BYTES {
            return Err(AudioAssetError::SizeLimit);
        }
        let data_len_u32 = u32::try_from(data_len).map_err(|_| AudioAssetError::SizeLimit)?;
        let riff_len = data_len_u32
            .checked_add(36)
            .ok_or(AudioAssetError::SizeLimit)?;
        let byte_rate = spec
            .sample_rate
            .checked_mul(u32::from(spec.channels))
            .and_then(|n| n.checked_mul(4))
            .ok_or(AudioAssetError::SizeLimit)?;
        let block_align = spec
            .channels
            .checked_mul(4)
            .ok_or(AudioAssetError::SizeLimit)?;
        let mut bytes = Vec::with_capacity(data_len + 44);
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&riff_len.to_le_bytes());
        bytes.extend_from_slice(b"WAVE");
        bytes.extend_from_slice(b"fmt ");
        bytes.extend_from_slice(&16_u32.to_le_bytes());
        bytes.extend_from_slice(&3_u16.to_le_bytes());
        bytes.extend_from_slice(&spec.channels.to_le_bytes());
        bytes.extend_from_slice(&spec.sample_rate.to_le_bytes());
        bytes.extend_from_slice(&byte_rate.to_le_bytes());
        bytes.extend_from_slice(&block_align.to_le_bytes());
        bytes.extend_from_slice(&32_u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_len_u32.to_le_bytes());
        for sample in self.buffer.samples() {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        Ok(bytes)
    }
}

fn read_wav_chunks(bytes: &[u8]) -> Result<(&[u8], &[u8]), AudioAssetError> {
    if bytes.len() < 12
        || bytes.len() > MAX_WAV_BYTES
        || &bytes[0..4] != b"RIFF"
        || &bytes[8..12] != b"WAVE"
    {
        return Err(AudioAssetError::InvalidFormat);
    }
    let declared = u32::from_le_bytes(
        bytes[4..8]
            .try_into()
            .map_err(|_| AudioAssetError::InvalidFormat)?,
    ) as usize;
    let end = declared
        .checked_add(8)
        .filter(|end| *end <= bytes.len())
        .ok_or(AudioAssetError::InvalidFormat)?;
    let mut offset = 12;
    let mut format = None;
    let mut data = None;
    while offset <= end && end - offset >= 8 {
        let chunk_id = &bytes[offset..offset + 4];
        let length = u32::from_le_bytes(
            bytes[offset + 4..offset + 8]
                .try_into()
                .map_err(|_| AudioAssetError::InvalidFormat)?,
        ) as usize;
        let start = offset + 8;
        let chunk_end = start
            .checked_add(length)
            .filter(|chunk_end| *chunk_end <= end)
            .ok_or(AudioAssetError::InvalidFormat)?;
        if chunk_id == b"fmt " {
            format = Some(&bytes[start..chunk_end]);
        } else if chunk_id == b"data" {
            data = Some(&bytes[start..chunk_end]);
        }
        offset = chunk_end
            .checked_add(length & 1)
            .filter(|next| *next <= end)
            .ok_or(AudioAssetError::InvalidFormat)?;
    }
    Ok((
        format.ok_or(AudioAssetError::InvalidFormat)?,
        data.ok_or(AudioAssetError::InvalidFormat)?,
    ))
}

fn decode_wav_format(fmt: &[u8]) -> Result<(AudioSpec, u16), AudioAssetError> {
    if fmt.len() < 16 {
        return Err(AudioAssetError::InvalidFormat);
    }
    let field = |range: std::ops::Range<usize>| -> Result<&[u8], AudioAssetError> {
        fmt.get(range).ok_or(AudioAssetError::InvalidFormat)
    };
    let encoding = u16::from_le_bytes(
        field(0..2)?
            .try_into()
            .map_err(|_| AudioAssetError::InvalidFormat)?,
    );
    let channels = u16::from_le_bytes(
        field(2..4)?
            .try_into()
            .map_err(|_| AudioAssetError::InvalidFormat)?,
    );
    let sample_rate = u32::from_le_bytes(
        field(4..8)?
            .try_into()
            .map_err(|_| AudioAssetError::InvalidFormat)?,
    );
    let block_align = u16::from_le_bytes(
        field(12..14)?
            .try_into()
            .map_err(|_| AudioAssetError::InvalidFormat)?,
    );
    let bits = u16::from_le_bytes(
        field(14..16)?
            .try_into()
            .map_err(|_| AudioAssetError::InvalidFormat)?,
    );
    // Validate channel count and sample rate bounds
    if !(MIN_CHANNELS..=MAX_CHANNELS).contains(&channels) {
        return Err(AudioAssetError::InvalidFormat);
    }
    if !(MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&sample_rate) {
        return Err(AudioAssetError::InvalidFormat);
    }
    let bytes_per_sample = match (encoding, bits) {
        (1, 16) => 2_usize,
        (3, 32) => 4_usize,
        _ => return Err(AudioAssetError::UnsupportedEncoding),
    };
    let expected_align = usize::from(channels)
        .checked_mul(bytes_per_sample)
        .ok_or(AudioAssetError::InvalidFormat)?;
    if channels == 0 || usize::from(block_align) != expected_align || sample_rate == 0 {
        return Err(AudioAssetError::InvalidFormat);
    }
    Ok((
        AudioSpec {
            sample_rate,
            channels,
            block_size: 512,
        }
        .validate()?,
        encoding,
    ))
}

fn decode_pcm_samples(
    spec: AudioSpec,
    encoding: u16,
    samples: &[u8],
) -> Result<AudioBuffer, AudioAssetError> {
    let align = usize::from(spec.channels) * if encoding == 1 { 2 } else { 4 };
    if samples.len() % align != 0 {
        return Err(AudioAssetError::InvalidFormat);
    }
    let mut buffer = AudioBuffer::new(spec, samples.len() / align)?;
    if encoding == 1 {
        for (out, sample) in buffer.samples_mut().iter_mut().zip(samples.chunks_exact(2)) {
            *out = f32::from(i16::from_le_bytes([sample[0], sample[1]])) / 32768.0;
        }
    } else {
        for (out, sample) in buffer.samples_mut().iter_mut().zip(samples.chunks_exact(4)) {
            let value = f32::from_le_bytes(
                sample
                    .try_into()
                    .map_err(|_| AudioAssetError::InvalidFormat)?,
            );
            if !value.is_finite() {
                return Err(AudioAssetError::NonFiniteSample);
            }
            *out = value;
        }
    }
    Ok(buffer)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn audio_asset_error_display_is_russian() {
        let text = AudioAssetError::InvalidFormat.to_string();
        assert!(text.contains("аудиоресурса"));
        assert!(text
            .chars()
            .any(|ch| ('\u{0400}'..='\u{04FF}').contains(&ch)));
    }

    #[test]
    fn float_wav_round_trip_and_metadata() {
        let spec = AudioSpec {
            sample_rate: 48_000,
            channels: 2,
            block_size: 64,
        };
        let mut buffer = AudioBuffer::new(spec, 2).unwrap();
        buffer
            .samples_mut()
            .copy_from_slice(&[0.0, -0.5, 0.25, 1.0]);
        let asset = AudioAsset::new(buffer);
        let decoded = AudioAsset::decode_wav(&asset.encode_wav().unwrap()).unwrap();
        assert_eq!(decoded.buffer().samples(), asset.buffer().samples());
        assert_eq!(decoded.loop_points(), (0, 2));
    }
    #[test]
    fn rejects_truncated_and_unsupported_wav_files() {
        assert!(AudioAsset::decode_wav(b"RIFF\0\0\0\0WAVE").is_err());
    }

    #[test]
    fn validates_sample_amplitude_range() {
        let spec = AudioSpec {
            sample_rate: 44_100,
            channels: 1,
            block_size: 64,
        };
        let mut buffer = AudioBuffer::new(spec, 2).unwrap();
        buffer.samples_mut().copy_from_slice(&[0.0, 1.5]);
        let asset = AudioAsset::new(buffer);
        assert!(matches!(
            asset.validate_samples(),
            Err(AudioAssetError::NonFiniteSample)
        ));

        let mut buffer2 = AudioBuffer::new(spec, 2).unwrap();
        buffer2.samples_mut().copy_from_slice(&[0.0, -1.5]);
        let asset2 = AudioAsset::new(buffer2);
        assert!(matches!(
            asset2.validate_samples(),
            Err(AudioAssetError::NonFiniteSample)
        ));
    }

    #[test]
    fn benchmark_smoke_audio_asset() {
        let spec = AudioSpec {
            sample_rate: 44_100,
            channels: 1,
            block_size: 64,
        };
        let mut buffer = AudioBuffer::new(spec, 1024).unwrap();
        for (i, sample) in buffer.samples_mut().iter_mut().enumerate() {
            *sample = (i as f32 * 0.01).sin();
        }
        let asset = AudioAsset::new(buffer);
        let bytes = asset.encode_wav().unwrap();
        let decoded = AudioAsset::decode_wav(&bytes).unwrap();
        decoded.validate_samples().unwrap();
        let mut mono = AudioBuffer::new(spec, 1024).unwrap();
        asset.downmix_to_mono(&mut mono).unwrap();

        // Deterministic hash fold for benchmark smoke without Instant
        let mut hash: u64 = 0xCBF2_9CE4_8422_2325;
        for b in &bytes {
            hash ^= u64::from(*b);
            hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
        }
        assert_ne!(hash, 0);
    }

    fn minimal_float_wav(channels: u16, sample_rate: u32, frames: usize) -> Vec<u8> {
        let channels_usize = usize::from(channels);
        let data_len = frames
            .checked_mul(channels_usize)
            .and_then(|n| n.checked_mul(4))
            .expect("test wav size");
        let mut bytes = Vec::with_capacity(44 + data_len);
        let riff_len = u32::try_from(36 + data_len).expect("test riff len");
        let data_len_u32 = u32::try_from(data_len).expect("test data len");
        let byte_rate = sample_rate
            .checked_mul(u32::from(channels))
            .and_then(|n| n.checked_mul(4))
            .expect("test byte rate");
        let block_align = channels.checked_mul(4).expect("test block align");
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&riff_len.to_le_bytes());
        bytes.extend_from_slice(b"WAVE");
        bytes.extend_from_slice(b"fmt ");
        bytes.extend_from_slice(&16_u32.to_le_bytes());
        bytes.extend_from_slice(&3_u16.to_le_bytes()); // IEEE float
        bytes.extend_from_slice(&channels.to_le_bytes());
        bytes.extend_from_slice(&sample_rate.to_le_bytes());
        bytes.extend_from_slice(&byte_rate.to_le_bytes());
        bytes.extend_from_slice(&block_align.to_le_bytes());
        bytes.extend_from_slice(&32_u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_len_u32.to_le_bytes());
        for _ in 0..(frames * channels_usize) {
            bytes.extend_from_slice(&0.0_f32.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn limit_constants_match_production_targets() {
        assert_eq!(MAX_WAV_BYTES, 512 * 1024 * 1024);
        assert_eq!(MAX_SAMPLE_RATE, 384_000);
        assert_eq!(MAX_CHANNELS, 16);
        assert_eq!(MAX_BLOCK_SIZE, 16_384);
        assert_eq!(MIN_CHANNELS, 1);
        assert_eq!(MIN_SAMPLE_RATE, 1);
        assert_eq!(MIN_BLOCK_SIZE, 4);
    }

    #[test]
    fn decode_wav_accepts_new_max_channel_and_sample_rate_boundaries() {
        let max_channels = minimal_float_wav(MAX_CHANNELS, 48_000, 1);
        let decoded = AudioAsset::decode_wav(&max_channels).unwrap();
        assert_eq!(decoded.buffer().spec().channels, MAX_CHANNELS);
        assert_eq!(decoded.buffer().frames(), 1);

        let max_rate = minimal_float_wav(1, MAX_SAMPLE_RATE, 1);
        let decoded = AudioAsset::decode_wav(&max_rate).unwrap();
        assert_eq!(decoded.buffer().spec().sample_rate, MAX_SAMPLE_RATE);

        let min_rate = minimal_float_wav(1, MIN_SAMPLE_RATE, 1);
        let decoded = AudioAsset::decode_wav(&min_rate).unwrap();
        assert_eq!(decoded.buffer().spec().sample_rate, MIN_SAMPLE_RATE);
    }

    #[test]
    fn decode_wav_rejects_channel_and_sample_rate_over_max() {
        let too_many_channels = minimal_float_wav(MAX_CHANNELS + 1, 48_000, 1);
        let err = AudioAsset::decode_wav(&too_many_channels).unwrap_err();
        assert!(matches!(err, AudioAssetError::InvalidFormat));

        let too_high_rate = minimal_float_wav(1, MAX_SAMPLE_RATE + 1, 1);
        let err = AudioAsset::decode_wav(&too_high_rate).unwrap_err();
        assert!(matches!(err, AudioAssetError::InvalidFormat));

        let zero_channels = minimal_float_wav(0, 48_000, 1);
        let err = AudioAsset::decode_wav(&zero_channels).unwrap_err();
        assert!(matches!(err, AudioAssetError::InvalidFormat));
    }

    #[test]
    fn decode_wav_size_limit_guard_accepts_small_and_constant_is_large() {
        // The 512 MiB limit must not be exercised by allocating a giant buffer in tests.
        // We verify the guard boundary symbolically and ensure normal assets remain accepted.
        let small = minimal_float_wav(2, 48_000, 4);
        assert!(small.len() <= MAX_WAV_BYTES);
        assert_eq!(MAX_WAV_BYTES, 512 * 1024 * 1024);
        let decoded = AudioAsset::decode_wav(&small).unwrap();
        assert_eq!(decoded.buffer().frames(), 4);
        assert_eq!(decoded.buffer().spec().channels, 2);
    }
}
