//! Deterministic lossless LZ block codec (`3LZ1`) with strict bounds checking.
//!
//! The format is a small, self-contained LZ77-style block format inspired by LZ4
//! blocks: literals are stored verbatim and back-references use a 16-bit offset into
//! the already decoded output, which allows overlapping copies. Everything is
//! little-endian, versioned, and requires no third-party crates.
//!
//! # Wire format (version 1)
//!
//! ```text
//! Header (13 bytes):
//!   0..4    magic               b"3LZ1"
//!   4       version             u8, must be 1
//!   5..13   uncompressed_len    u64 LE
//!
//! Body: a sequence stream that stops as soon as the decoded output reaches
//! `uncompressed_len` bytes.
//! ```
//!
//! Each sequence begins with a token byte:
//!
//! ```text
//! token:
//!   bits 7..4  literal length nibble (0..15)
//!   bits 3..0  match length code nibble (0..15); the match length is nibble + 4
//! ```
//!
//! Extended lengths: when a nibble equals 15, additional bytes follow. Starting from
//! 15, bytes are added one by one while they equal 255; the first byte below 255 is
//! added and terminates the extra-byte sequence. For a match, 4 is added after the
//! extended length is decoded (so the minimum match is 4 bytes).
//!
//! A sequence is encoded as:
//!
//! 1. Literal length (nibble plus optional extra bytes), then that many literal
//!    bytes, which are appended to the output.
//! 2. If the output length now equals `uncompressed_len`, the stream ends. In that
//!    case the token's match nibble must be 0 and no offset bytes follow.
//! 3. Otherwise: match length (nibble plus optional extra bytes plus 4), then a
//!    `u16` LE offset. The offset must be nonzero and at most the current output
//!    length. The match is copied byte by byte from `output.len() - offset`, so
//!    overlapping matches (`offset < match_len`) repeat the pattern correctly.
//!
//! After a match the output length must not exceed `uncompressed_len`. If it equals
//! `uncompressed_len`, the stream ends immediately; the encoder does not emit an
//! additional empty literal token when the last sequence is a match. If literals
//! remain, the encoder emits a final literal-only sequence whose match nibble is 0.
//! The decoder requires that all input bytes were consumed once the declared output
//! length is reached (otherwise [`CompressError::TrailingBytes`]).
//!
//! # Limits and determinism
//!
//! * [`compress`] accepts at most [`MAX_INPUT_BYTES`] (64 MiB) of input and uses a
//!   greedy LZ77 matcher with a 16384-entry hash table of 4-byte sequences, a
//!   65535-byte window, and a maximum match length of 65535 bytes. The hash table
//!   and matcher contain no randomness or time dependence, so output is fully
//!   deterministic.
//! * [`decompress`] rejects declared lengths above `max_output` or
//!   [`MAX_DECOMPRESSED_BYTES`] before allocating, rejects compressed inputs above
//!   `MAX_COMPRESSED_BYTES`, validates every token with checked arithmetic, and
//!   only accepts inputs that end exactly at the declared length with no trailing
//!   bytes.

use std::fmt;

const MAGIC: &[u8; 4] = b"3LZ1";
const VERSION: u8 = 1;
const HEADER_LEN: usize = 13;

/// Maximum number of input bytes accepted by [`compress`].
pub const MAX_INPUT_BYTES: usize = 64 * 1024 * 1024;
/// Maximum decoded size accepted by [`decompress`].
pub const MAX_DECOMPRESSED_BYTES: usize = 64 * 1024 * 1024;
/// Maximum compressed input size accepted by [`decompress`]. The worst-case
/// compressed output is slightly larger than its input due to token and extra-length
/// overhead, so this limit leaves room for that.
const MAX_COMPRESSED_BYTES: usize = MAX_INPUT_BYTES + MAX_INPUT_BYTES / 255 + 1024;

const MIN_MATCH: usize = 4;
const MAX_MATCH: usize = 65_535;
const MAX_OFFSET: usize = 65_535;

const HASH_BITS: u32 = 14;
const HASH_SIZE: usize = 1 << HASH_BITS;
const EMPTY_POSITION: usize = usize::MAX;

/// Errors produced by [`compress`] and [`decompress`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CompressError {
    /// The stream does not start with the `3LZ1` magic bytes.
    InvalidMagic,
    /// The stream uses a format version other than 1.
    UnsupportedVersion(u8),
    /// The input ended before the header, token, literal, or offset was complete.
    Truncated,
    /// The stream is structurally invalid (for example a nonzero match nibble on a
    /// terminal literal token).
    InvalidFormat,
    /// A match offset was zero or larger than the bytes decoded so far.
    InvalidOffset,
    /// The decoded output did not match the declared `uncompressed_len`, or a
    /// sequence would produce more bytes than declared.
    LengthMismatch,
    /// Bytes remain after the stream reached the declared output length.
    TrailingBytes,
    /// The declared output length exceeds `max_output` or the global output limit.
    OutputLimitExceeded,
    /// The input exceeds the codec's size limits.
    InputLimitExceeded,
    /// A length computation overflowed its integer type.
    Overflow,
    /// A required output allocation could not be reserved.
    AllocationFailed,
}

impl fmt::Display for CompressError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic => f.write_str("invalid 3LZ1 magic"),
            Self::UnsupportedVersion(version) => {
                write!(f, "unsupported compression format version {version}")
            }
            Self::Truncated => f.write_str("truncated compressed stream"),
            Self::InvalidFormat => f.write_str("invalid compressed stream format"),
            Self::InvalidOffset => f.write_str("invalid match offset"),
            Self::LengthMismatch => f.write_str("decompressed length does not match header"),
            Self::TrailingBytes => f.write_str("trailing bytes after compressed stream"),
            Self::OutputLimitExceeded => f.write_str("decompressed output exceeds limit"),
            Self::InputLimitExceeded => f.write_str("input exceeds compression size limit"),
            Self::Overflow => f.write_str("compressed stream length overflow"),
            Self::AllocationFailed => f.write_str("failed to allocate compression buffer"),
        }
    }
}

impl std::error::Error for CompressError {}

/// Compress `input` into a deterministic `3LZ1` block.
///
/// Returns [`CompressError::InputLimitExceeded`] if `input` is larger than 64 MiB.
/// The output uses a greedy LZ77 match finder (4-byte minimum match, 65535-byte
/// window and match cap) and always round-trips through [`decompress`].
pub fn compress(input: &[u8]) -> Result<Vec<u8>, CompressError> {
    if input.len() > MAX_INPUT_BYTES {
        return Err(CompressError::InputLimitExceeded);
    }
    let input_len = input.len();
    let estimate = HEADER_LEN
        .checked_add(input_len)
        .and_then(|value| value.checked_add(input_len / 255))
        .and_then(|value| value.checked_add(64))
        .ok_or(CompressError::Overflow)?;

    let mut out = Vec::new();
    out.try_reserve_exact(estimate)
        .map_err(|_| CompressError::AllocationFailed)?;
    out.extend_from_slice(MAGIC);
    out.push(VERSION);
    out.extend_from_slice(&(input_len as u64).to_le_bytes());

    let mut table = Vec::new();
    table
        .try_reserve_exact(HASH_SIZE)
        .map_err(|_| CompressError::AllocationFailed)?;
    table.resize(HASH_SIZE, EMPTY_POSITION);

    let mut anchor = 0usize;
    let mut pos = 0usize;
    while input_len - pos >= MIN_MATCH {
        let hash = hash4(input, pos);
        let candidate = table[hash];
        table[hash] = pos;
        let matched = candidate != EMPTY_POSITION
            && candidate < pos
            && pos - candidate <= MAX_OFFSET
            && input[candidate..candidate + MIN_MATCH] == input[pos..pos + MIN_MATCH];
        if matched {
            let offset = pos - candidate;
            let max_len = MAX_MATCH.min(input_len - pos);
            let mut match_len = MIN_MATCH;
            while match_len < max_len && input[candidate + match_len] == input[pos + match_len] {
                match_len += 1;
            }
            emit_sequence(&mut out, &input[anchor..pos], offset as u16, match_len);
            let end = pos + match_len;
            let mut insert = pos + 1;
            while insert < end && input_len - insert >= MIN_MATCH {
                table[hash4(input, insert)] = insert;
                insert += 1;
            }
            pos = end;
            anchor = end;
        } else {
            pos += 1;
        }
    }
    if anchor < input_len {
        emit_tail_literals(&mut out, &input[anchor..]);
    }
    Ok(out)
}

/// Decompress a `3LZ1` block, rejecting outputs larger than `max_output`.
///
/// The declared length is validated against `max_output` and the global 64 MiB
/// limit before any output allocation. The input must be a complete, strictly valid
/// stream: partial tokens, invalid offsets, overlong matches, mismatched lengths,
/// and trailing bytes are all reported as errors without panicking.
pub fn decompress(input: &[u8], max_output: usize) -> Result<Vec<u8>, CompressError> {
    if input.len() > MAX_COMPRESSED_BYTES {
        return Err(CompressError::InputLimitExceeded);
    }
    let magic = input.get(..MAGIC.len()).ok_or(CompressError::Truncated)?;
    if magic != MAGIC {
        return Err(CompressError::InvalidMagic);
    }
    if input.len() < HEADER_LEN {
        return Err(CompressError::Truncated);
    }
    let version = *input.get(4).ok_or(CompressError::Truncated)?;
    if version != VERSION {
        return Err(CompressError::UnsupportedVersion(version));
    }
    let length_bytes: [u8; 8] = input
        .get(5..HEADER_LEN)
        .ok_or(CompressError::Truncated)?
        .try_into()
        .map_err(|_| CompressError::Truncated)?;
    let declared = u64::from_le_bytes(length_bytes);
    if declared > max_output as u64 || declared > MAX_DECOMPRESSED_BYTES as u64 {
        return Err(CompressError::OutputLimitExceeded);
    }
    let expected = declared as usize;

    let mut out = Vec::new();
    out.try_reserve_exact(expected)
        .map_err(|_| CompressError::AllocationFailed)?;
    let mut pos = HEADER_LEN;
    while out.len() < expected {
        decode_sequence(input, &mut pos, expected, &mut out)?;
    }
    if out.len() != expected {
        return Err(CompressError::LengthMismatch);
    }
    if pos != input.len() {
        return Err(CompressError::TrailingBytes);
    }
    Ok(out)
}

fn decode_sequence(
    input: &[u8],
    pos: &mut usize,
    expected: usize,
    out: &mut Vec<u8>,
) -> Result<(), CompressError> {
    let token = *input.get(*pos).ok_or(CompressError::Truncated)?;
    *pos = pos.checked_add(1).ok_or(CompressError::Overflow)?;
    let literal_nibble = token >> 4;
    let match_nibble = token & 0x0f;

    let literal_len = read_length(input, pos, literal_nibble)?;
    let remaining = expected - out.len();
    if literal_len > remaining as u64 {
        return Err(CompressError::LengthMismatch);
    }
    let literal_len = literal_len as usize;
    let literal_end = pos
        .checked_add(literal_len)
        .ok_or(CompressError::Overflow)?;
    let literals = input
        .get(*pos..literal_end)
        .ok_or(CompressError::Truncated)?;
    out.extend_from_slice(literals);
    *pos = literal_end;
    if out.len() == expected {
        if match_nibble != 0 {
            return Err(CompressError::InvalidFormat);
        }
        return Ok(());
    }

    let match_len = read_length(input, pos, match_nibble)?
        .checked_add(MIN_MATCH as u64)
        .ok_or(CompressError::Overflow)?;
    let offset_end = pos.checked_add(2).ok_or(CompressError::Overflow)?;
    let offset_slice = input
        .get(*pos..offset_end)
        .ok_or(CompressError::Truncated)?;
    let offset_bytes: [u8; 2] = offset_slice
        .try_into()
        .map_err(|_| CompressError::Truncated)?;
    let offset = usize::from(u16::from_le_bytes(offset_bytes));
    *pos = offset_end;
    if offset == 0 || offset > out.len() {
        return Err(CompressError::InvalidOffset);
    }
    let remaining = expected - out.len();
    if match_len > remaining as u64 {
        return Err(CompressError::LengthMismatch);
    }
    let match_len = match_len as usize;
    for _ in 0..match_len {
        let byte = out[out.len() - offset];
        out.push(byte);
    }
    Ok(())
}

fn read_length(input: &[u8], pos: &mut usize, nibble: u8) -> Result<u64, CompressError> {
    let mut length = u64::from(nibble);
    if nibble == 15 {
        loop {
            let byte = *input.get(*pos).ok_or(CompressError::Truncated)?;
            *pos = pos.checked_add(1).ok_or(CompressError::Overflow)?;
            length = length
                .checked_add(u64::from(byte))
                .ok_or(CompressError::Overflow)?;
            if byte != 255 {
                break;
            }
        }
    }
    Ok(length)
}

fn hash4(input: &[u8], pos: usize) -> usize {
    let value = u32::from_le_bytes([input[pos], input[pos + 1], input[pos + 2], input[pos + 3]]);
    (value.wrapping_mul(2_654_435_761) >> (32 - HASH_BITS)) as usize
}

fn write_extended_length(out: &mut Vec<u8>, mut remainder: usize) {
    while remainder >= 255 {
        out.push(255);
        remainder -= 255;
    }
    out.push(remainder as u8);
}

fn emit_sequence(out: &mut Vec<u8>, literals: &[u8], offset: u16, match_len: usize) {
    let literal_len = literals.len();
    let match_code = match_len - MIN_MATCH;
    let high = literal_len.min(15) as u8;
    let low = match_code.min(15) as u8;
    out.push((high << 4) | low);
    if literal_len >= 15 {
        write_extended_length(out, literal_len - 15);
    }
    out.extend_from_slice(literals);
    if match_code >= 15 {
        write_extended_length(out, match_code - 15);
    }
    out.extend_from_slice(&offset.to_le_bytes());
}

fn emit_tail_literals(out: &mut Vec<u8>, literals: &[u8]) {
    let literal_len = literals.len();
    let high = literal_len.min(15) as u8;
    out.push(high << 4);
    if literal_len >= 15 {
        write_extended_length(out, literal_len - 15);
    }
    out.extend_from_slice(literals);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_bytes(seed: u32, len: usize) -> Vec<u8> {
        let mut state = seed;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            out.push((state >> 24) as u8);
        }
        out
    }

    fn raw_header(uncompressed_len: u64) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER_LEN + 16);
        out.extend_from_slice(MAGIC);
        out.push(VERSION);
        out.extend_from_slice(&uncompressed_len.to_le_bytes());
        out
    }

    fn stream(uncompressed_len: u64, body: &[u8]) -> Vec<u8> {
        let mut out = raw_header(uncompressed_len);
        out.extend_from_slice(body);
        out
    }

    fn roundtrip(data: &[u8]) {
        let compressed = compress(data).unwrap();
        let again = compress(data).unwrap();
        assert_eq!(compressed, again);
        assert_eq!(&compressed[..4], MAGIC);
        assert_eq!(compressed[4], VERSION);
        let declared = u64::from_le_bytes(compressed[5..13].try_into().unwrap());
        assert_eq!(declared, data.len() as u64);
        let decoded = decompress(&compressed, data.len()).unwrap();
        assert_eq!(decoded.as_slice(), data);
        let slack = data.len().saturating_add(16);
        let decoded_slack = decompress(&compressed, slack).unwrap();
        assert_eq!(decoded_slack.as_slice(), data);
    }

    #[test]
    fn encodes_documented_wire_format() {
        let compressed = compress(b"aaaaaaaaaa").unwrap();
        let mut expected = raw_header(10);
        expected.extend_from_slice(&[0x15, b'a', 0x01, 0x00]);
        assert_eq!(compressed, expected);
        assert_eq!(decompress(&compressed, 10).unwrap(), b"aaaaaaaaaa");

        let literal = compress(b"abcd").unwrap();
        let mut expected_literal = raw_header(4);
        expected_literal.extend_from_slice(&[0x40, b'a', b'b', b'c', b'd']);
        assert_eq!(literal, expected_literal);
        assert_eq!(decompress(&literal, 4).unwrap(), b"abcd");
    }

    #[test]
    fn round_trips_empty_short_and_all_byte_values() {
        roundtrip(&[]);
        roundtrip(&[0]);
        roundtrip(&[255]);
        roundtrip(&[1, 2]);
        roundtrip(&[1, 2, 3]);
        roundtrip(&[0, 0, 0, 0]);
        roundtrip(b"hello");
        roundtrip(b"hello, world!");
        roundtrip(b"the quick brown fox jumps over the lazy dog");
        let all: Vec<u8> = (0..=255u8).collect();
        roundtrip(&all);
        let tripled: Vec<u8> = all.iter().flat_map(|&byte| [byte, byte, byte]).collect();
        roundtrip(&tripled);
        let text =
            "3Tone lossless LZ codec: \u{043f}\u{0440}\u{0438}\u{0432}\u{0435}\u{0442} \u{1f600}\n";
        roundtrip(text.repeat(40).as_bytes());
    }

    #[test]
    fn round_trips_repetitions_patterns_and_length_boundaries() {
        roundtrip(&vec![0u8; 10_000]);
        roundtrip(&vec![b'a'; 5_000]);
        roundtrip(&b"abcdefgh".repeat(750));
        roundtrip(&[0x55u8, 0xaa].repeat(3_000));
        roundtrip(&b"abcabcabcXYZabcabcabcXYZ".repeat(200));

        for len in 0..=40 {
            roundtrip(&vec![b'q'; len]);
            roundtrip(&vec![7u8; len]);
        }
        for len in [254, 255, 256, 269, 270, 271, 274, 512, 4096, 65_535, 65_536] {
            roundtrip(&vec![b'z'; len]);
        }
        for len in 0..=40 {
            roundtrip(&lcg_bytes(0x1234_5678 ^ (len as u32), len));
        }
        for len in [254, 255, 256, 269, 270, 271, 274, 512, 1024] {
            roundtrip(&lcg_bytes(0x9e37_79b9 ^ (len as u32), len));
        }
    }

    #[test]
    fn round_trips_large_random_and_mixed_data() {
        let random = lcg_bytes(0xdead_beef, 100_000);
        roundtrip(&random);
        let random_large = lcg_bytes(0x0bad_f00d, 300 * 1024);
        roundtrip(&random_large);

        let block = lcg_bytes(0x1357_9bdf, 1024);
        let mut mixed = Vec::with_capacity(200 * 1024);
        while mixed.len() < 200 * 1024 {
            mixed.extend_from_slice(b"3Tone asset pack block ");
            mixed.extend_from_slice(&block);
            mixed.extend_from_slice(&[0u8; 32]);
        }
        mixed.truncate(200 * 1024);
        roundtrip(&mixed);
    }

    #[test]
    fn compresses_repetitive_data_below_quarter_size() {
        let a = vec![b'a'; 4096];
        let compressed = compress(&a).unwrap();
        assert!(compressed.len() < a.len() / 4);
        assert_eq!(decompress(&compressed, a.len()).unwrap(), a);

        let pattern = b"abcdefgh".repeat(512);
        let compressed_pattern = compress(&pattern).unwrap();
        assert!(compressed_pattern.len() < pattern.len() / 4);
        assert_eq!(
            decompress(&compressed_pattern, pattern.len()).unwrap(),
            pattern
        );

        let zeros = vec![0u8; 100_000];
        let compressed_zeros = compress(&zeros).unwrap();
        assert!(compressed_zeros.len() < zeros.len() / 4);
        assert_eq!(decompress(&compressed_zeros, zeros.len()).unwrap(), zeros);
    }

    #[test]
    fn rejects_bad_magic_version_and_truncated_streams() {
        assert_eq!(decompress(&[], 100), Err(CompressError::Truncated));
        assert_eq!(decompress(b"3LZ", 100), Err(CompressError::Truncated));
        assert_eq!(decompress(b"3L", 100), Err(CompressError::Truncated));

        let mut bad_magic = raw_header(0);
        bad_magic[0] = b'X';
        assert_eq!(
            decompress(&bad_magic, 100),
            Err(CompressError::InvalidMagic)
        );
        assert_eq!(
            decompress(&[0u8; HEADER_LEN], 100),
            Err(CompressError::InvalidMagic)
        );

        let mut bad_version = raw_header(0);
        bad_version[4] = 2;
        assert_eq!(
            decompress(&bad_version, 100),
            Err(CompressError::UnsupportedVersion(2))
        );

        let header = raw_header(0);
        for cut in 4..HEADER_LEN {
            assert_eq!(
                decompress(&header[..cut], 100),
                Err(CompressError::Truncated)
            );
        }

        let data = b"some data repeated some data repeated some data repeated".repeat(4);
        let good = compress(&data).unwrap();
        for cut in 0..good.len() {
            assert!(decompress(&good[..cut], data.len()).is_err());
        }
    }

    #[test]
    fn rejects_invalid_offsets_lengths_and_trailing_bytes() {
        assert_eq!(
            decompress(&stream(5, &[0x10, b'a', 0x00, 0x00]), 16),
            Err(CompressError::InvalidOffset)
        );
        assert_eq!(
            decompress(&stream(5, &[0x10, b'a', 0x02, 0x00]), 16),
            Err(CompressError::InvalidOffset)
        );
        assert_eq!(
            decompress(&stream(4, &[0x00, 0x01, 0x00]), 16),
            Err(CompressError::InvalidOffset)
        );
        assert_eq!(
            decompress(&stream(3, &[0x10, b'a', 0x01, 0x00]), 16),
            Err(CompressError::LengthMismatch)
        );
        assert_eq!(
            decompress(&stream(2, &[0x50, b'a', b'b', b'c', b'd', b'e']), 16),
            Err(CompressError::LengthMismatch)
        );
        assert_eq!(
            decompress(&stream(1, &[]), 16),
            Err(CompressError::Truncated)
        );
        assert_eq!(
            decompress(&stream(5, &[0x50, b'a', b'b']), 16),
            Err(CompressError::Truncated)
        );
        assert_eq!(
            decompress(&stream(5, &[0x10, b'a', 0x01]), 16),
            Err(CompressError::Truncated)
        );
        assert_eq!(
            decompress(&stream(100, &[0x1F, b'a', 0xFF, 0xFF]), 1000),
            Err(CompressError::Truncated)
        );
        assert_eq!(
            decompress(&stream(1, &[0x11, b'a']), 16),
            Err(CompressError::InvalidFormat)
        );

        let good = compress(b"trailing test trailing test trailing test").unwrap();
        let mut trailing = good;
        trailing.push(0);
        assert_eq!(
            decompress(&trailing, 1000),
            Err(CompressError::TrailingBytes)
        );
        assert_eq!(
            decompress(&stream(0, &[0]), 16),
            Err(CompressError::TrailingBytes)
        );

        let mut bomb = raw_header(64);
        bomb.push(0xF0);
        bomb.extend_from_slice(&[0xFFu8; 4096]);
        bomb.push(0x00);
        assert_eq!(decompress(&bomb, 64), Err(CompressError::LengthMismatch));

        let mut unterminated = raw_header(64);
        unterminated.push(0xF0);
        unterminated.extend_from_slice(&[0xFFu8; 4096]);
        assert_eq!(decompress(&unterminated, 64), Err(CompressError::Truncated));
    }

    #[test]
    fn enforces_max_output_and_declared_length_limits() {
        let data = b"abcabcabcabcabcabcabcabcabcabc";
        let compressed = compress(data).unwrap();
        assert_eq!(decompress(&compressed, data.len()).unwrap(), data);
        assert_eq!(
            decompress(&compressed, data.len() - 1),
            Err(CompressError::OutputLimitExceeded)
        );
        assert_eq!(
            decompress(&compressed, 0),
            Err(CompressError::OutputLimitExceeded)
        );

        let huge = raw_header(u64::MAX);
        assert_eq!(
            decompress(&huge, 1024),
            Err(CompressError::OutputLimitExceeded)
        );
        let over_global = raw_header(MAX_DECOMPRESSED_BYTES as u64 + 1);
        assert_eq!(
            decompress(&over_global, usize::MAX),
            Err(CompressError::OutputLimitExceeded)
        );
        let over_limit = raw_header(4097);
        assert_eq!(
            decompress(&over_limit, 4096),
            Err(CompressError::OutputLimitExceeded)
        );

        let empty = compress(&[]).unwrap();
        assert_eq!(decompress(&empty, 0).unwrap(), Vec::<u8>::new());
    }

    #[test]
    fn decodes_overlap_copies_and_terminal_matches() {
        let aaa = stream(5, &[0x10, b'a', 0x01, 0x00]);
        assert_eq!(decompress(&aaa, 5).unwrap(), b"aaaaa");

        let abab = stream(10, &[0x24, b'a', b'b', 0x02, 0x00]);
        assert_eq!(decompress(&abab, 10).unwrap(), b"ababababab");

        let multi = stream(
            13,
            &[
                0x40, b'a', b'b', b'c', b'd', 0x04, 0x00, 0x00, 0x04, 0x00, 0x10, b'e',
            ],
        );
        assert_eq!(decompress(&multi, 13).unwrap(), b"abcdabcdabcde");

        let long = stream(301, &[0x1F, b'x', 0xFF, 26, 0x01, 0x00]);
        assert_eq!(decompress(&long, 301).unwrap(), vec![b'x'; 301]);

        let repeated = vec![b'a'; 200];
        let compressed = compress(&repeated).unwrap();
        assert_eq!(decompress(&compressed, 200).unwrap(), repeated);
    }

    #[test]
    fn never_panics_on_random_or_mutated_inputs() {
        let samples = [
            compress(&[]).unwrap(),
            compress(b"a").unwrap(),
            compress(b"abcabcabcabcabcabc").unwrap(),
            compress(&vec![0u8; 512]).unwrap(),
            compress(&lcg_bytes(42, 300)).unwrap(),
            compress(&b"3Tone text with repeats 3Tone text with repeats".repeat(8)).unwrap(),
        ];
        let mut state = 0x9e37_79b9_u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        };

        for _ in 0..600 {
            let sample = &samples[(next() as usize) % samples.len()];
            let mut mutated = sample.clone();
            match next() % 4 {
                0 if !mutated.is_empty() => {
                    let index = (next() as usize) % mutated.len();
                    mutated[index] ^= (next() & 0xff) as u8;
                }
                1 if !mutated.is_empty() => {
                    let cut = (next() as usize) % mutated.len();
                    mutated.truncate(cut);
                }
                2 => mutated.push((next() & 0xff) as u8),
                _ if mutated.len() > HEADER_LEN => {
                    let body_len = mutated.len() - HEADER_LEN;
                    let index = HEADER_LEN + (next() as usize) % body_len;
                    mutated[index] = (next() & 0xff) as u8;
                }
                _ => {}
            }
            let limit = match next() % 3 {
                0 => 0,
                1 => 64,
                _ => 4096,
            };
            let _ = decompress(&mutated, limit);
        }

        for _ in 0..800 {
            let len = (next() as usize) % 96;
            let mut input = raw_header(u64::from(next() % 400));
            for _ in 0..len {
                input.push(next() as u8);
            }
            if let Ok(decoded) = decompress(&input, 400) {
                let declared = u64::from_le_bytes(input[5..13].try_into().unwrap());
                assert_eq!(decoded.len() as u64, declared);
            }
            let random = lcg_bytes(next(), len);
            let _ = decompress(&random, 128);
        }
    }

    #[test]
    fn errors_expose_display_and_std_error() {
        fn assert_error<E: std::error::Error + Send + Sync + 'static>() {}
        assert_error::<CompressError>();

        let errors = [
            CompressError::InvalidMagic,
            CompressError::UnsupportedVersion(9),
            CompressError::Truncated,
            CompressError::InvalidFormat,
            CompressError::InvalidOffset,
            CompressError::LengthMismatch,
            CompressError::TrailingBytes,
            CompressError::OutputLimitExceeded,
            CompressError::InputLimitExceeded,
            CompressError::Overflow,
            CompressError::AllocationFailed,
        ];
        for error in errors {
            let text = error.to_string();
            assert!(!text.is_empty());
            assert_eq!(format!("{error}"), text);
            assert_eq!(error.clone(), error);
            let dyn_error: &dyn std::error::Error = &error;
            assert!(dyn_error.source().is_none());
        }
        assert_eq!(
            CompressError::UnsupportedVersion(9).to_string(),
            "unsupported compression format version 9"
        );
        assert!(CompressError::InvalidMagic.to_string().contains("magic"));
    }

    #[test]
    fn hardening_rejects_declared_length_above_max_output_and_global_limit() {
        let compressed = compress(b"abcabcabcabc").unwrap();
        assert_eq!(
            decompress(&compressed, 3),
            Err(CompressError::OutputLimitExceeded)
        );
        let over_global = raw_header(MAX_DECOMPRESSED_BYTES as u64 + 1);
        assert_eq!(
            decompress(&over_global, usize::MAX),
            Err(CompressError::OutputLimitExceeded)
        );
        let huge_declared = raw_header(u64::MAX);
        assert_eq!(
            decompress(&huge_declared, usize::MAX),
            Err(CompressError::OutputLimitExceeded)
        );
    }

    #[test]
    fn hardening_rejects_input_size_above_compressed_limit() {
        let oversized = vec![0u8; MAX_COMPRESSED_BYTES + 1];
        assert_eq!(
            decompress(&oversized, MAX_DECOMPRESSED_BYTES),
            Err(CompressError::InputLimitExceeded)
        );
        let too_much_input = vec![0u8; MAX_INPUT_BYTES + 1];
        assert_eq!(
            compress(&too_much_input),
            Err(CompressError::InputLimitExceeded)
        );
    }

    #[test]
    fn hardening_round_trips_boundary_and_incompressible_lengths() {
        for len in [
            0usize, 1, 2, 3, 4, 5, 14, 15, 16, 254, 255, 256, 257, 65534, 65535, 65536,
        ] {
            let data: Vec<u8> = (0..len)
                .map(|i| (i as u8).wrapping_mul(37).wrapping_add(11))
                .collect();
            let compressed = compress(&data).unwrap();
            let decoded = decompress(&compressed, data.len()).unwrap();
            assert_eq!(decoded, data, "round-trip failed for length {len}");
            assert_eq!(decompress(&compressed, data.len() + 7).unwrap(), data);
        }
    }

    #[test]
    fn hardening_rejects_match_overflow_and_overlong_match() {
        // Match length field overflow must not panic and must be rejected.
        let mut data = raw_header(8);
        data.extend_from_slice(&[0x0F, b'a', 0xFF, 0xFF, 0xFF, 0xFF, 0x01, 0x00]);
        assert!(decompress(&data, 8).is_err());

        // A match that would extend past the declared length is rejected.
        let overlong = stream(4, &[0x00, 0x01, 0x00]);
        assert_eq!(decompress(&overlong, 16), Err(CompressError::InvalidOffset));
    }

    #[test]
    fn hardening_rejects_trailing_bytes_in_all_terminal_forms() {
        let empty = compress(&[]).unwrap();
        let mut trailing_empty = empty.clone();
        trailing_empty.push(0);
        assert_eq!(
            decompress(&trailing_empty, 0),
            Err(CompressError::TrailingBytes)
        );

        let good = compress(b"abcabcabcabc").unwrap();
        let mut trailing_good = good;
        trailing_good.push(0);
        assert_eq!(
            decompress(&trailing_good, 100),
            Err(CompressError::TrailingBytes)
        );

        assert_eq!(
            decompress(&stream(0, &[0]), 16),
            Err(CompressError::TrailingBytes)
        );
    }

    #[test]
    fn hardening_terminal_literal_requires_zero_match_nibble() {
        // Filling the output with literals while carrying a nonzero match nibble is invalid.
        assert_eq!(
            decompress(&stream(1, &[0x11, b'a']), 16),
            Err(CompressError::InvalidFormat)
        );
        // A terminal match that lands exactly on the declared length is accepted.
        let exact = stream(5, &[0x10, b'a', 0x01, 0x00]);
        assert_eq!(decompress(&exact, 5).unwrap(), b"aaaaa");
    }

    #[test]
    fn benchmark_smoke_compress_decompress_deterministic_fold() {
        let mut data = Vec::with_capacity(256 * 1024);
        let mut state = 0x85eb_ca6b_u32;
        while data.len() < 256 * 1024 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            data.push((state >> 24) as u8);
            // Add some repeated structure to exercise matches.
            if data.len() % 97 == 0 {
                data.extend_from_slice(b"3Tone compression benchmark smoke");
            }
        }
        data.truncate(256 * 1024);

        let compressed_first = compress(&data).unwrap();
        let compressed_second = compress(&data).unwrap();
        assert_eq!(compressed_first, compressed_second);

        let decoded_first = decompress(&compressed_first, data.len()).unwrap();
        let decoded_second = decompress(&compressed_second, data.len()).unwrap();
        assert_eq!(decoded_first, data);
        assert_eq!(decoded_second, data);

        let fold_bytes = |bytes: &[u8]| -> u64 {
            let mut hash = 0xcbf2_9ce4_8422_2325u64;
            for &byte in bytes {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0100_0000_01b3);
            }
            hash
        };
        let compressed_fold_first = fold_bytes(&compressed_first);
        let compressed_fold_second = fold_bytes(&compressed_second);
        let decoded_fold_first = fold_bytes(&decoded_first);
        let decoded_fold_second = fold_bytes(&decoded_second);
        assert_eq!(compressed_fold_first, compressed_fold_second);
        assert_eq!(decoded_fold_first, decoded_fold_second);
        assert_eq!(decoded_fold_first, fold_bytes(&data));
    }
}
