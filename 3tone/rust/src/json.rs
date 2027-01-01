//! Dependency-free JSON reader and writer for portable engine persistence.
//!
//! The core stays independent of third-party crates so the engine can be built for any
//! platform with only the Rust standard library. The parser is strict (RFC 8259):
//! duplicate object keys, trailing data, invalid escapes, and malformed numbers are
//! rejected. Depth and length limits keep untrusted files from exhausting memory.

use std::fmt;

const MAX_DEPTH: usize = 128;
/// Maximum accepted input size in bytes.
const MAX_LENGTH: usize = 512 * 1024 * 1024;
/// Maximum number of elements in a single array or object.
const MAX_CONTAINER_LEN: usize = 1_000_000;
/// Maximum serialized output size in bytes.
const MAX_OUTPUT_LENGTH: usize = 512 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq)]
/// Dependency-free JSON value with insertion-ordered object entries.
pub enum Value {
    /// JSON null literal.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON number (finite `f64`).
    Number(f64),
    /// JSON string.
    String(String),
    /// JSON array.
    Array(Vec<Value>),
    /// JSON object as ordered key/value pairs.
    Object(Vec<(String, Value)>),
}

impl Value {
    #[must_use]
    /// Create an empty JSON object.
    pub fn object() -> Self {
        Self::Object(Vec::new())
    }

    /// Insert a key/value pair into an object, rejecting duplicates or non-objects.
    pub fn insert(&mut self, key: impl Into<String>, value: Value) -> Result<(), JsonError> {
        let Self::Object(entries) = self else {
            return Err(JsonError::Type);
        };
        let key = key.into();
        if entries.iter().any(|(existing, _)| existing == &key) {
            return Err(JsonError::DuplicateKey);
        }
        if entries.len() >= MAX_CONTAINER_LEN {
            return Err(JsonError::LengthLimit);
        }
        entries.push((key, value));
        Ok(())
    }

    #[must_use]
    /// Look up a value by key in a JSON object.
    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Self::Object(entries) => entries.iter().find(|(name, _)| name == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// Remove and return a required value by key.
    pub fn take(self, key: &str) -> Result<Value, JsonError> {
        let Self::Object(mut entries) = self else {
            return Err(JsonError::Type);
        };
        let index = entries
            .iter()
            .position(|(name, _)| name == key)
            .ok_or(JsonError::MissingField(key.into()))?;
        Ok(entries.remove(index).1)
    }

    #[must_use]
    /// Return the inner string slice if this value is a string.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(value) => Some(value),
            _ => None,
        }
    }

    #[must_use]
    /// Return a non-negative integral number as `u64` when exactly representable.
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Number(value) if value.is_finite() && *value >= 0.0 && value.fract() == 0.0 => {
                // 2^64 is the first integer not representable as u64.
                let upper_exclusive = 18_446_744_073_709_551_616.0_f64;
                if *value >= upper_exclusive {
                    return None;
                }
                let converted = *value as u64;
                if (converted as f64) == *value {
                    Some(converted)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    #[must_use]
    /// Return the slice if this value is an array.
    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Self::Array(values) => Some(values),
            _ => None,
        }
    }

    #[must_use]
    /// Return the entries if this value is an object.
    pub fn as_object(&self) -> Option<&[(String, Value)]> {
        match self {
            Self::Object(entries) => Some(entries),
            _ => None,
        }
    }

    /// Create a JSON string value.
    pub fn string(value: impl Into<String>) -> Self {
        Self::String(value.into())
    }

    /// Create a finite JSON number value.
    pub fn number(value: f64) -> Result<Self, JsonError> {
        if value.is_finite() {
            Ok(Self::Number(value))
        } else {
            Err(JsonError::NonFinite)
        }
    }
}

/// Errors produced by strict JSON parsing and serialization.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum JsonError {
    /// Parser encountered an unexpected byte character.
    UnexpectedCharacter {
        /// Byte offset in the input.
        position: usize,
    },
    /// String literal is missing its closing quote.
    UnterminatedString,
    /// Escape sequence is not valid JSON.
    InvalidEscape {
        /// Byte offset in the input.
        position: usize,
    },
    /// Unicode escape sequence is invalid or incomplete.
    InvalidUnicode {
        /// Byte offset in the input.
        position: usize,
    },
    /// Number literal is malformed or out of range.
    InvalidNumber {
        /// Byte offset in the input.
        position: usize,
    },
    /// Object contains the same key more than once.
    DuplicateKey,
    /// Required object field is missing.
    MissingField(String),
    /// Value has a different JSON type than required.
    Type,
    /// Nesting exceeded the parser depth limit.
    DepthLimit,
    /// Input or output exceeded the length limit.
    LengthLimit,
    /// Extra non-whitespace data follows the JSON value.
    TrailingData,
    /// Non-finite number cannot be serialized as JSON.
    NonFinite,
    /// Runtime value of the given type cannot be serialized inline.
    UnsupportedValue(&'static str),
}

impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedCharacter { position } => {
                write!(f, "неожиданный символ в позиции байта {position}")
            }
            Self::UnterminatedString => f.write_str("незавершённая строка"),
            Self::InvalidEscape { position } => {
                write!(
                    f,
                    "недопустимая escape-последовательность в позиции байта {position}"
                )
            }
            Self::InvalidUnicode { position } => {
                write!(
                    f,
                    "недопустимая Unicode-escape-последовательность в позиции байта {position}"
                )
            }
            Self::InvalidNumber { position } => {
                write!(f, "недопустимое число в позиции байта {position}")
            }
            Self::DuplicateKey => f.write_str("повторяющийся ключ объекта"),
            Self::MissingField(name) => write!(f, "отсутствует поле {name}"),
            Self::Type => f.write_str("неожиданный тип JSON"),
            Self::DepthLimit => f.write_str("вложенность JSON превышает лимит глубины"),
            Self::LengthLimit => f.write_str("JSON превышает лимит длины"),
            Self::TrailingData => f.write_str("лишние данные после значения JSON"),
            Self::NonFinite => f.write_str("нечисловое значение нельзя сериализовать"),
            Self::UnsupportedValue(kind) => {
                write!(
                    f,
                    "значение среды выполнения типа {kind} нельзя сериализовать"
                )
            }
        }
    }
}

impl std::error::Error for JsonError {}

/// Parse strict RFC 8259 JSON text, enforcing depth and length limits.
pub fn parse(input: &str) -> Result<Value, JsonError> {
    if input.len() > MAX_LENGTH {
        return Err(JsonError::LengthLimit);
    }
    let mut parser = Parser {
        bytes: input.as_bytes(),
        position: 0,
    };
    parser.skip_whitespace();
    let value = parser.parse_value(0)?;
    parser.skip_whitespace();
    if parser.position != parser.bytes.len() {
        return Err(JsonError::TrailingData);
    }
    Ok(value)
}

/// Serialize a JSON value to compact text.
pub fn to_string(value: &Value) -> Result<String, JsonError> {
    let mut output = String::new();
    write_value(value, &mut output, 0)?;
    if output.len() > MAX_OUTPUT_LENGTH {
        return Err(JsonError::LengthLimit);
    }
    Ok(output)
}

/// Serialize a JSON value to indented text.
pub fn to_string_pretty(value: &Value) -> Result<String, JsonError> {
    let mut output = String::new();
    write_pretty(value, 0, &mut output, 0)?;
    if output.len() > MAX_OUTPUT_LENGTH {
        return Err(JsonError::LengthLimit);
    }
    Ok(output)
}

fn push_json_string_chunk(
    result: &mut String,
    bytes: &[u8],
    start: usize,
    end: usize,
) -> Result<(), JsonError> {
    if start == end {
        return Ok(());
    }
    let chunk = std::str::from_utf8(&bytes[start..end])
        .map_err(|_| JsonError::InvalidUnicode { position: start })?;
    result.push_str(chunk);
    Ok(())
}

struct Parser<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl Parser<'_> {
    fn skip_whitespace(&mut self) {
        while let Some(byte) = self.bytes.get(self.position) {
            if matches!(byte, b' ' | b'\t' | b'\n' | b'\r') {
                self.position += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.position).copied()
    }

    fn parse_value(&mut self, depth: usize) -> Result<Value, JsonError> {
        if depth > MAX_DEPTH {
            return Err(JsonError::DepthLimit);
        }
        let byte = self.peek().ok_or(JsonError::TrailingData)?;
        match byte {
            b'n' => {
                self.expect(b"null")?;
                Ok(Value::Null)
            }
            b't' => {
                self.expect(b"true")?;
                Ok(Value::Bool(true))
            }
            b'f' => {
                self.expect(b"false")?;
                Ok(Value::Bool(false))
            }
            b'"' => self.parse_string().map(Value::String),
            b'[' => self.parse_array(depth + 1),
            b'{' => self.parse_object(depth + 1),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(JsonError::UnexpectedCharacter {
                position: self.position,
            }),
        }
    }

    fn expect(&mut self, token: &[u8]) -> Result<(), JsonError> {
        let end = self.position.saturating_add(token.len());
        if self.bytes.get(self.position..end) == Some(token) {
            self.position = end;
            Ok(())
        } else {
            Err(JsonError::UnexpectedCharacter {
                position: self.position.min(self.bytes.len()),
            })
        }
    }

    fn parse_string(&mut self) -> Result<String, JsonError> {
        self.position += 1;
        let mut result = String::new();
        let mut chunk_start = self.position;
        loop {
            let byte = self.peek().ok_or(JsonError::UnterminatedString)?;
            match byte {
                b'"' => {
                    push_json_string_chunk(&mut result, self.bytes, chunk_start, self.position)?;
                    self.position += 1;
                    return Ok(result);
                }
                b'\\' => {
                    push_json_string_chunk(&mut result, self.bytes, chunk_start, self.position)?;
                    self.position += 1;
                    let escape_position = self.position;
                    let escape = self.peek().ok_or(JsonError::UnterminatedString)?;
                    self.position += 1;
                    match escape {
                        b'"' => result.push('"'),
                        b'\\' => result.push('\\'),
                        b'/' => result.push('/'),
                        b'b' => result.push('\u{0008}'),
                        b'f' => result.push('\u{000c}'),
                        b'n' => result.push('\n'),
                        b'r' => result.push('\r'),
                        b't' => result.push('\t'),
                        b'u' => {
                            let first = self.parse_hex4(escape_position)?;
                            if (0xD800..=0xDBFF).contains(&first) {
                                if self.peek() != Some(b'\\')
                                    || self.bytes.get(self.position + 1) != Some(&b'u')
                                {
                                    return Err(JsonError::InvalidUnicode {
                                        position: escape_position,
                                    });
                                }
                                self.position += 2;
                                let second = self.parse_hex4(self.position)?;
                                if !(0xDC00..=0xDFFF).contains(&second) {
                                    return Err(JsonError::InvalidUnicode {
                                        position: escape_position,
                                    });
                                }
                                let code = 0x10000
                                    + ((u32::from(first) - 0xD800) << 10)
                                    + (u32::from(second) - 0xDC00);
                                result.push(char::from_u32(code).ok_or(
                                    JsonError::InvalidUnicode {
                                        position: escape_position,
                                    },
                                )?);
                            } else if (0xDC00..=0xDFFF).contains(&first) {
                                return Err(JsonError::InvalidUnicode {
                                    position: escape_position,
                                });
                            } else {
                                result.push(char::from_u32(u32::from(first)).ok_or(
                                    JsonError::InvalidUnicode {
                                        position: escape_position,
                                    },
                                )?);
                            }
                        }
                        _ => {
                            return Err(JsonError::InvalidEscape {
                                position: escape_position,
                            });
                        }
                    }
                    chunk_start = self.position;
                }
                0x00..=0x1F => {
                    return Err(JsonError::UnexpectedCharacter {
                        position: self.position,
                    });
                }
                _ => {
                    // Input is valid UTF-8, and quote/backslash/control bytes are ASCII,
                    // so advancing byte-by-byte keeps chunk boundaries on char edges.
                    self.position += 1;
                }
            }
        }
    }

    fn parse_hex4(&mut self, position: usize) -> Result<u16, JsonError> {
        let bytes = self
            .bytes
            .get(self.position..self.position + 4)
            .ok_or(JsonError::InvalidUnicode { position })?;
        let text =
            std::str::from_utf8(bytes).map_err(|_| JsonError::InvalidUnicode { position })?;
        let value =
            u16::from_str_radix(text, 16).map_err(|_| JsonError::InvalidUnicode { position })?;
        self.position += 4;
        Ok(value)
    }

    fn parse_number(&mut self) -> Result<Value, JsonError> {
        let start = self.position;
        if self.peek() == Some(b'-') {
            self.position += 1;
        }
        match self.peek() {
            Some(b'0') => self.position += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.position += 1;
                }
            }
            _ => {
                return Err(JsonError::InvalidNumber { position: start });
            }
        }
        if self.peek() == Some(b'.') {
            self.position += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(JsonError::InvalidNumber { position: start });
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.position += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.position += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.position += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(JsonError::InvalidNumber { position: start });
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.position += 1;
            }
        }
        let text = std::str::from_utf8(&self.bytes[start..self.position])
            .map_err(|_| JsonError::InvalidNumber { position: start })?;
        let number = text
            .parse::<f64>()
            .map_err(|_| JsonError::InvalidNumber { position: start })?;
        Value::number(number)
    }

    fn parse_array(&mut self, depth: usize) -> Result<Value, JsonError> {
        self.position += 1;
        let mut values = Vec::new();
        self.skip_whitespace();
        if self.peek() == Some(b']') {
            self.position += 1;
            return Ok(Value::Array(values));
        }
        loop {
            self.skip_whitespace();
            values.push(self.parse_value(depth)?);
            if values.len() > MAX_CONTAINER_LEN {
                return Err(JsonError::LengthLimit);
            }
            self.skip_whitespace();
            match self.peek() {
                Some(b',') => self.position += 1,
                Some(b']') => {
                    self.position += 1;
                    return Ok(Value::Array(values));
                }
                _ => {
                    return Err(JsonError::UnexpectedCharacter {
                        position: self.position,
                    });
                }
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<Value, JsonError> {
        self.position += 1;
        let mut entries: Vec<(String, Value)> = Vec::new();
        self.skip_whitespace();
        if self.peek() == Some(b'}') {
            self.position += 1;
            return Ok(Value::Object(entries));
        }
        loop {
            self.skip_whitespace();
            if self.peek() != Some(b'"') {
                return Err(JsonError::UnexpectedCharacter {
                    position: self.position,
                });
            }
            let key = self.parse_string()?;
            self.skip_whitespace();
            if self.peek() != Some(b':') {
                return Err(JsonError::UnexpectedCharacter {
                    position: self.position,
                });
            }
            self.position += 1;
            self.skip_whitespace();
            let value = self.parse_value(depth)?;
            if entries.iter().any(|(existing, _)| existing == &key) {
                return Err(JsonError::DuplicateKey);
            }
            entries.push((key, value));
            if entries.len() > MAX_CONTAINER_LEN {
                return Err(JsonError::LengthLimit);
            }
            self.skip_whitespace();
            match self.peek() {
                Some(b',') => self.position += 1,
                Some(b'}') => {
                    self.position += 1;
                    return Ok(Value::Object(entries));
                }
                _ => {
                    return Err(JsonError::UnexpectedCharacter {
                        position: self.position,
                    });
                }
            }
        }
    }
}

fn check_output_limit(output: &str) -> Result<(), JsonError> {
    if output.len() > MAX_OUTPUT_LENGTH {
        return Err(JsonError::LengthLimit);
    }
    Ok(())
}

fn write_value(value: &Value, output: &mut String, depth: usize) -> Result<(), JsonError> {
    if depth > MAX_DEPTH {
        return Err(JsonError::DepthLimit);
    }
    match value {
        Value::Null => output.push_str("null"),
        Value::Bool(true) => output.push_str("true"),
        Value::Bool(false) => output.push_str("false"),
        Value::Number(number) => {
            if !number.is_finite() {
                return Err(JsonError::NonFinite);
            }
            let rendered = number.to_string();
            output.push_str(&rendered);
        }
        Value::String(text) => write_string(text, output)?,
        Value::Array(values) => {
            output.push('[');
            for (index, value) in values.iter().enumerate() {
                if index != 0 {
                    output.push(',');
                }
                write_value(value, output, depth + 1)?;
                check_output_limit(output)?;
            }
            output.push(']');
        }
        Value::Object(entries) => {
            output.push('{');
            for (index, (key, value)) in entries.iter().enumerate() {
                if index != 0 {
                    output.push(',');
                }
                write_string(key, output)?;
                output.push(':');
                write_value(value, output, depth + 1)?;
                check_output_limit(output)?;
            }
            output.push('}');
        }
    }
    check_output_limit(output)?;
    Ok(())
}

fn write_pretty(
    value: &Value,
    indent: usize,
    output: &mut String,
    depth: usize,
) -> Result<(), JsonError> {
    if depth > MAX_DEPTH {
        return Err(JsonError::DepthLimit);
    }
    match value {
        Value::Array(values) if values.is_empty() => output.push_str("[]"),
        Value::Array(values) => {
            output.push_str("[\n");
            for (index, value) in values.iter().enumerate() {
                output.push_str(&"    ".repeat(indent + 1));
                write_pretty(value, indent + 1, output, depth + 1)?;
                if index + 1 != values.len() {
                    output.push(',');
                }
                output.push('\n');
                check_output_limit(output)?;
            }
            output.push_str(&"    ".repeat(indent));
            output.push(']');
        }
        Value::Object(entries) if entries.is_empty() => output.push_str("{}"),
        Value::Object(entries) => {
            output.push_str("{\n");
            for (index, (key, value)) in entries.iter().enumerate() {
                output.push_str(&"    ".repeat(indent + 1));
                write_string(key, output)?;
                output.push_str(": ");
                write_pretty(value, indent + 1, output, depth + 1)?;
                if index + 1 != entries.len() {
                    output.push(',');
                }
                output.push('\n');
                check_output_limit(output)?;
            }
            output.push_str(&"    ".repeat(indent));
            output.push('}');
        }
        other => write_value(other, output, depth)?,
    }
    check_output_limit(output)?;
    Ok(())
}

fn write_string(text: &str, output: &mut String) -> Result<(), JsonError> {
    output.push('"');
    for ch in text.chars() {
        match ch {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\u{0008}' => output.push_str("\\b"),
            '\u{000c}' => output.push_str("\\f"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            c if c < '\u{0020}' => {
                use std::fmt::Write;
                let _ = write!(output, "\\u{:04x}", c as u32);
            }
            c => output.push(c),
        }
        if output.len() > MAX_OUTPUT_LENGTH {
            return Err(JsonError::LengthLimit);
        }
    }
    output.push('"');
    check_output_limit(output)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_nested_values() {
        let mut object = Value::object();
        object
            .insert("name", Value::string("3Tone \u{262f} \"engine\""))
            .unwrap();
        object
            .insert(
                "numbers",
                Value::Array(vec![
                    Value::number(1.5).unwrap(),
                    Value::number(-2.0).unwrap(),
                ]),
            )
            .unwrap();
        let mut nested = Value::object();
        nested.insert("ok", Value::Bool(true)).unwrap();
        object.insert("nested", nested).unwrap();
        let text = to_string_pretty(&object).unwrap();
        assert_eq!(parse(&text).unwrap(), object);
    }

    #[test]
    fn decodes_surrogate_pairs_and_escapes() {
        let value = parse(r#"{"text":"\uD83D\uDE00\n\t"}"#).unwrap();
        assert_eq!(
            value.get("text").and_then(Value::as_str),
            Some("\u{1f600}\n\t")
        );
    }

    #[test]
    fn rejects_malformed_input() {
        assert!(parse(r#"{"a":1,"a":2}"#).is_err());
        assert!(parse("01").is_err());
        assert!(parse(r#""\x""#).is_err());
        assert!(parse("{\"a\":1} trailing").is_err());
        assert!(parse("[1,2,]").is_err());
        assert!(Value::number(f64::NAN).is_err());
    }

    #[test]
    fn enforces_depth_limit() {
        let deep = format!(
            "{}1{}",
            "[".repeat(MAX_DEPTH + 2),
            "]".repeat(MAX_DEPTH + 2)
        );
        assert_eq!(parse(&deep), Err(JsonError::DepthLimit));
    }

    #[test]
    fn rejects_duplicate_keys_and_bad_numbers() {
        assert_eq!(parse(r#"{"a":1,"a":2}"#), Err(JsonError::DuplicateKey));
        // Leading zero is rejected (parser consumes "0" then sees trailing "1").
        assert!(parse("01").is_err());
        assert!(matches!(parse("-"), Err(JsonError::InvalidNumber { .. })));
        assert!(matches!(parse("1e"), Err(JsonError::InvalidNumber { .. })));
        assert!(matches!(parse("1."), Err(JsonError::InvalidNumber { .. })));
        assert!(matches!(
            parse("1e99999999999999999999"),
            Err(JsonError::NonFinite)
        ));
        assert!(matches!(
            parse("-1e99999999999999999999"),
            Err(JsonError::NonFinite)
        ));
        assert!(parse("0").is_ok());
        assert!(parse("-0").is_ok());
        assert!(parse("1e2").is_ok());
        assert!(parse("1.25E-2").is_ok());
    }

    #[test]
    fn rejects_invalid_strings_and_unicode() {
        assert!(matches!(
            parse("\"\\x\""),
            Err(JsonError::InvalidEscape { .. })
        ));
        assert!(matches!(
            parse("\"\\uD800\""),
            Err(JsonError::InvalidUnicode { .. })
        ));
        assert!(matches!(
            parse("\"\\uD800\\u0041\""),
            Err(JsonError::InvalidUnicode { .. })
        ));
        assert!(matches!(
            parse("\"\\uDC00\\uD800\""),
            Err(JsonError::InvalidUnicode { .. })
        ));
        assert!(matches!(
            parse("\"\u{0001}\""),
            Err(JsonError::UnexpectedCharacter { .. })
        ));
        assert_eq!(parse("\"unterminated"), Err(JsonError::UnterminatedString));
    }

    #[test]
    fn rejects_trailing_and_structural_errors() {
        assert_eq!(parse("{\"a\":1} trailing"), Err(JsonError::TrailingData));
        assert!(matches!(
            parse("[1,2,]"),
            Err(JsonError::UnexpectedCharacter { .. })
        ));
        assert!(matches!(
            parse("{\"a\" 1}"),
            Err(JsonError::UnexpectedCharacter { .. })
        ));
        assert!(matches!(
            parse("{1:2}"),
            Err(JsonError::UnexpectedCharacter { .. })
        ));
    }

    #[test]
    fn value_api_validates_types_and_duplicates() {
        let mut object = Value::object();
        object.insert("a", Value::Bool(true)).unwrap();
        assert_eq!(
            object.insert("a", Value::Bool(false)),
            Err(JsonError::DuplicateKey)
        );
        let mut not_object = Value::Array(Vec::new());
        assert_eq!(not_object.insert("a", Value::Null), Err(JsonError::Type));
        assert_eq!(Value::number(f64::NAN), Err(JsonError::NonFinite));
        assert_eq!(Value::number(f64::INFINITY), Err(JsonError::NonFinite));
        assert_eq!(Value::number(f64::NEG_INFINITY), Err(JsonError::NonFinite));

        let object = parse(r#"{"name":"ok","n":42}"#).unwrap();
        assert_eq!(object.get("name").and_then(Value::as_str), Some("ok"));
        assert_eq!(object.get("n").and_then(Value::as_u64), Some(42));
        assert_eq!(object.get("missing"), None);

        let taken = object.clone().take("name").unwrap();
        assert_eq!(taken, Value::string("ok"));
        assert_eq!(
            object.take("missing"),
            Err(JsonError::MissingField("missing".into()))
        );
        assert_eq!(Value::Null.take("x"), Err(JsonError::Type));
    }

    #[test]
    fn as_u64_rejects_imprecise_or_out_of_range_numbers() {
        assert_eq!(Value::Number(0.0).as_u64(), Some(0));
        assert_eq!(Value::Number(-1.0).as_u64(), None);
        assert_eq!(Value::Number(1.5).as_u64(), None);
        // u64::MAX rounds to 2^64 as f64 and must not be accepted as an exact u64.
        assert_eq!(Value::Number(u64::MAX as f64).as_u64(), None);
        // 2^63 is exactly representable.
        assert_eq!(
            Value::Number(9_223_372_036_854_775_808_f64).as_u64(),
            Some(9_223_372_036_854_775_808_u64)
        );
    }

    #[test]
    fn serialization_rejects_non_finite_and_deep_values() {
        let mut bad = Value::object();
        bad.insert("x", Value::Number(f64::NAN)).unwrap();
        assert_eq!(to_string(&bad), Err(JsonError::NonFinite));

        let mut deep = Value::Null;
        for _ in 0..(MAX_DEPTH + 2) {
            deep = Value::Array(vec![deep]);
        }
        assert_eq!(to_string(&deep), Err(JsonError::DepthLimit));
        assert_eq!(to_string_pretty(&deep), Err(JsonError::DepthLimit));
    }

    #[test]
    fn round_trip_preserves_escapes_and_order() {
        let mut object = Value::object();
        object
            .insert("z", Value::string("line\n\"tab\"\t\\"))
            .unwrap();
        object
            .insert("a", Value::Array(vec![Value::Null, Value::Bool(false)]))
            .unwrap();
        let compact = to_string(&object).unwrap();
        let pretty = to_string_pretty(&object).unwrap();
        let parsed_compact = parse(&compact).unwrap();
        let parsed_pretty = parse(&pretty).unwrap();
        assert_eq!(parsed_compact, object);
        assert_eq!(parsed_pretty, object);
        // Insertion order is preserved.
        let keys: Vec<&str> = parsed_compact
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, _)| k.as_str())
            .collect();
        assert_eq!(keys, vec!["z", "a"]);
    }

    #[test]
    fn benchmark_smoke_parse_and_serialize() {
        let mut root = Value::object();
        let mut items = Vec::new();
        for index in 0..256u32 {
            let mut item = Value::object();
            item.insert("id", Value::Number(f64::from(index))).unwrap();
            item.insert("name", Value::string(format!("item-{index}")))
                .unwrap();
            item.insert(
                "flags",
                Value::Array(vec![Value::Bool(index % 2 == 0), Value::Null]),
            )
            .unwrap();
            items.push(item);
        }
        root.insert("items", Value::Array(items)).unwrap();
        root.insert("ok", Value::Bool(true)).unwrap();

        let mut checksum: u64 = 0;
        for _ in 0..64 {
            let text = to_string(&root).unwrap();
            let parsed = parse(&text).unwrap();
            checksum = checksum.wrapping_add(text.len() as u64);
            checksum = checksum.wrapping_add(parsed.as_object().map_or(0, |v| v.len() as u64));
        }
        assert_eq!(
            checksum,
            64 * ((to_string(&root).unwrap().len() as u64) + 2)
        );
    }
}
