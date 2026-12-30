//! Checked WAV audio asset loading and writing (PCM16 input, IEEE float32 output).

use crate::audio::{AudioBuffer, AudioError, AudioSpec};
use std::fmt;
use std::fs;
use std::path::Path;

const MAX_WAV_BYTES: usize = 512 * 1024 * 1024;

#[derive(Debug)]
pub enum AudioAssetError {
    Io(std::io::Error),
    InvalidFormat,
    UnsupportedEncoding,
    InvalidLoopRange,
    InvalidTempo,
    SizeLimit,
    NonFiniteSample,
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
pub struct AudioAsset {
    buffer: AudioBuffer,
    loop_start: usize,
    loop_end: usize,
    tempo_bpm: f64,
}
impl AudioAsset {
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
    pub fn buffer(&self) -> &AudioBuffer {
        &self.buffer
    }
    #[must_use]
    pub fn buffer_mut(&mut self) -> &mut AudioBuffer {
        &mut self.buffer
    }
    #[must_use]
    pub fn loop_points(&self) -> (usize, usize) {
        (self.loop_start, self.loop_end)
    }
    pub fn set_loop_points(&mut self, start: usize, end: usize) -> Result<(), AudioAssetError> {
        if start > end || end > self.buffer.frames() {
            return Err(AudioAssetError::InvalidLoopRange);
        }
        self.loop_start = start;
        self.loop_end = end;
        Ok(())
    }
    #[must_use]
    pub fn tempo_bpm(&self) -> f64 {
        self.tempo_bpm
    }
    pub fn set_tempo_bpm(&mut self, bpm: f64) -> Result<(), AudioAssetError> {
        if !bpm.is_finite() || bpm <= 0.0 {
            return Err(AudioAssetError::InvalidTempo);
        }
        self.tempo_bpm = bpm;
        Ok(())
    }

    pub fn load_wav(path: impl AsRef<Path>) -> Result<Self, AudioAssetError> {
        let metadata = fs::metadata(path.as_ref())?;
        if metadata.len() > MAX_WAV_BYTES as u64 {
            return Err(AudioAssetError::SizeLimit);
        }
        let bytes = fs::read(path)?;
        Self::decode_wav(&bytes)
    }

    pub fn decode_wav(bytes: &[u8]) -> Result<Self, AudioAssetError> {
        let (fmt, samples) = read_wav_chunks(bytes)?;
        let (spec, encoding) = decode_wav_format(fmt)?;
        let buffer = decode_pcm_samples(spec, encoding, samples)?;
        Ok(Self::new(buffer))
    }

    pub fn save_wav(&self, path: impl AsRef<Path>) -> Result<(), AudioAssetError> {
        let bytes = self.encode_wav()?;
        fs::write(path, bytes)?;
        Ok(())
    }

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
    fn rejects_non_finite_float32_wav_samples() {
        let spec = AudioSpec {
            sample_rate: 48_000,
            channels: 1,
            block_size: 64,
        };
        let mut buffer = AudioBuffer::new(spec, 2).unwrap();
        buffer.samples_mut().copy_from_slice(&[0.0, 1.0]);
        let mut bytes = AudioAsset::new(buffer).encode_wav().unwrap();
        let data_pos = bytes
            .windows(4)
            .position(|w| w == b"data")
            .expect("data chunk");
        let sample_offset = data_pos + 8; // first sample
        bytes[sample_offset..sample_offset + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        let err = AudioAsset::decode_wav(&bytes).unwrap_err();
        assert!(matches!(err, AudioAssetError::NonFiniteSample));

        let mut bytes_inf = AudioAsset::new(AudioBuffer::new(spec, 1).unwrap())
            .encode_wav()
            .unwrap();
        let data_pos = bytes_inf
            .windows(4)
            .position(|w| w == b"data")
            .expect("data chunk");
        let sample_offset = data_pos + 8;
        bytes_inf[sample_offset..sample_offset + 4].copy_from_slice(&f32::INFINITY.to_le_bytes());
        let err = AudioAsset::decode_wav(&bytes_inf).unwrap_err();
        assert!(matches!(err, AudioAssetError::NonFiniteSample));
    }
}
