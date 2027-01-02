//! Locale selection and user-facing string tables for 3Tone UI.
//!
//! Russian is the primary and default locale. English is an optional secondary
//! locale selected explicitly via [`Locale::En`] (or the `THREETONE_LANG`
//! environment variable). Internal identifiers, JSON keys, and doc comments stay
//! in English; only user-facing text lives in the string tables.
//!
//! The module is stateless: there is no global mutable locale. Callers resolve a
//! [`Locale`] once (for example with [`Locale::from_env`]) and store the
//! resulting [`DialogueStrings`] in their own configuration.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;
use std::str::FromStr;

use crate::ogon::{
    OgonDocument, OgonError, OgonGraph, OgonMetadata, OgonNode, OgonValue, OGON_VERSION,
};

/// Maximum accepted locale code length in bytes after ASCII whitespace trimming.
///
/// This bounds parsing work for hostile or accidental oversized inputs while
/// still accepting all supported locale spellings.
pub const MAX_LOCALE_CODE_LEN: usize = 16;

/// Maximum accepted length for a single dialogue UI string in bytes.
///
/// Built-in strings are much shorter; the limit exists to make validation
/// explicit and deterministic for custom/localized tables.
pub const MAX_DIALOGUE_UI_TEXT_LEN: usize = 256;

/// Supported user-facing locales.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Locale {
    /// Russian — primary and default locale.
    #[default]
    Ru,
    /// English — optional secondary locale.
    En,
}

/// Typed error returned when parsing a locale code fails.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LocaleParseError {
    /// The input was empty after trimming ASCII whitespace.
    Empty,
    /// The input exceeded [`MAX_LOCALE_CODE_LEN`] bytes after trimming.
    TooLong {
        /// Actual trimmed input length in bytes.
        len: usize,
        /// Maximum accepted length in bytes.
        max: usize,
    },
    /// The input was not a supported locale code.
    Unknown {
        /// The trimmed, original-casing input.
        value: String,
    },
}

impl fmt::Display for LocaleParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("locale code is empty"),
            Self::TooLong { len, max } => {
                write!(f, "locale code is too long: {len} bytes (max {max})")
            }
            Self::Unknown { value } => write!(f, "unknown locale code: {value:?}"),
        }
    }
}

impl Error for LocaleParseError {}

impl Locale {
    /// Environment variable consulted by [`Locale::from_env`].
    pub const ENV_VAR: &'static str = "THREETONE_LANG";

    /// All supported locales in deterministic order.
    pub const ALL: [Self; 2] = [Self::Ru, Self::En];

    /// Stable lowercase locale code (`"ru"` or `"en"`).
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Ru => "ru",
            Self::En => "en",
        }
    }

    /// Parse a locale code case-insensitively.
    ///
    /// Accepted spellings are `ru`, `ru-RU`, `ru_RU`, `en`, `en-US`, and
    /// `en_US`. Leading/trailing ASCII whitespace is ignored. Unknown, empty,
    /// or oversized values return `None`.
    #[must_use]
    pub fn from_code(code: &str) -> Option<Self> {
        Self::try_from_code(code).ok()
    }

    /// Parse a locale code with a typed error.
    ///
    /// This is the strict counterpart of [`Locale::from_code`]. It rejects
    /// empty, oversized, and unknown values with a [`LocaleParseError`].
    pub fn try_from_code(code: &str) -> Result<Self, LocaleParseError> {
        let trimmed = code.trim_matches(|ch: char| ch.is_ascii_whitespace());
        if trimmed.is_empty() {
            return Err(LocaleParseError::Empty);
        }
        let len = trimmed.len();
        if len > MAX_LOCALE_CODE_LEN {
            return Err(LocaleParseError::TooLong {
                len,
                max: MAX_LOCALE_CODE_LEN,
            });
        }
        let normalized = trimmed.to_ascii_lowercase();
        match normalized.as_str() {
            "ru" | "ru-ru" | "ru_ru" => Ok(Self::Ru),
            "en" | "en-us" | "en_us" => Ok(Self::En),
            _ => Err(LocaleParseError::Unknown {
                value: trimmed.to_string(),
            }),
        }
    }

    /// Resolve an optional locale code, falling back to [`Locale::Ru`].
    ///
    /// Missing (`None`), empty, oversized, or unknown values all map to Russian.
    #[must_use]
    pub fn from_code_or_default(code: Option<&str>) -> Self {
        code.and_then(Self::from_code).unwrap_or(Self::Ru)
    }

    /// Resolve the process locale from the `THREETONE_LANG` environment variable.
    ///
    /// An unset, empty, non-Unicode, or unknown value falls back to
    /// [`Locale::Ru`]; this function never fails. Callers that need to reject
    /// unknown values should use [`Locale::try_from_code`] directly.
    #[must_use]
    pub fn from_env() -> Self {
        let value = std::env::var(Self::ENV_VAR).ok();
        Self::from_code_or_default(value.as_deref())
    }
}

impl fmt::Display for Locale {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

impl FromStr for Locale {
    type Err = LocaleParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::try_from_code(s)
    }
}

/// User-facing strings for the dialogue UI panel
/// ([`crate::ui_dialogue::DialogueUi`]).
///
/// The page indicator is rendered as a language-neutral `N/M` counter and
/// therefore needs no localized template. User-supplied dialogue text (speaker
/// names, page bodies, choices) is never translated by the engine.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct DialogueStrings {
    /// Label of the advance/next button.
    pub next_button_label: &'static str,
    /// Footer hint shown while pages are being advanced.
    pub advance_hint: &'static str,
    /// Footer hint shown while choices are awaiting selection.
    pub choice_hint: &'static str,
}

/// Typed validation error for [`DialogueStrings`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DialogueStringsError {
    /// A required string field was empty.
    EmptyField {
        /// Stable field name.
        field: &'static str,
    },
    /// A string field exceeded the configured byte limit.
    TooLong {
        /// Stable field name.
        field: &'static str,
        /// Actual length in bytes.
        len: usize,
        /// Maximum allowed length in bytes.
        max: usize,
    },
    /// A string field contained a disallowed ASCII control character.
    ControlChar {
        /// Stable field name.
        field: &'static str,
        /// Byte index of the control character.
        index: usize,
        /// The disallowed control byte value.
        byte: u8,
    },
}

impl fmt::Display for DialogueStringsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyField { field } => write!(f, "dialogue string field {field:?} is empty"),
            Self::TooLong { field, len, max } => write!(
                f,
                "dialogue string field {field:?} is too long: {len} bytes (max {max})"
            ),
            Self::ControlChar { field, index, byte } => write!(
                f,
                "dialogue string field {field:?} contains disallowed control byte 0x{byte:02X} at index {index}"
            ),
        }
    }
}

impl Error for DialogueStringsError {}

impl DialogueStrings {
    /// Russian (default) dialogue UI strings.
    pub const RU: Self = Self {
        next_button_label: "Далее",
        advance_hint: "Enter / Пробел / мышь: далее    Esc: закрыть",
        choice_hint:
            "1-9 / мышь: выбор   Вверх/Вниз: движение   Enter / Пробел: подтвердить   Esc: закрыть",
    };

    /// English (optional secondary locale) dialogue UI strings.
    pub const EN: Self = Self {
        next_button_label: "Next",
        advance_hint: "Enter / Space / mouse: next    Esc: close",
        choice_hint: "1-9 / mouse: choose   Up/Down: move   Enter / Space: confirm   Esc: close",
    };

    /// String table for the given locale.
    #[must_use]
    pub const fn for_locale(locale: Locale) -> Self {
        match locale {
            Locale::Ru => Self::RU,
            Locale::En => Self::EN,
        }
    }

    /// Russian string table (alias for [`Self::RU`]).
    #[must_use]
    pub const fn ru() -> Self {
        Self::RU
    }

    /// English string table (alias for [`Self::EN`]).
    #[must_use]
    pub const fn en() -> Self {
        Self::EN
    }

    /// Validate that all fields are non-empty, within limits, and free of
    /// disallowed ASCII control characters.
    ///
    /// Allowed control characters are space-adjacent formatting already encoded
    /// as UTF-8 text; ASCII control bytes below `0x20` (except none) and DEL
    /// (`0x7F`) are rejected to keep UI strings safe for single-line rendering
    /// and log/markup contexts.
    pub fn validate(&self) -> Result<(), DialogueStringsError> {
        validate_dialogue_ui_text("next_button_label", self.next_button_label)?;
        validate_dialogue_ui_text("advance_hint", self.advance_hint)?;
        validate_dialogue_ui_text("choice_hint", self.choice_hint)?;
        Ok(())
    }
}

impl Default for DialogueStrings {
    fn default() -> Self {
        Self::RU
    }
}

fn validate_dialogue_ui_text(field: &'static str, value: &str) -> Result<(), DialogueStringsError> {
    if value.is_empty() {
        return Err(DialogueStringsError::EmptyField { field });
    }
    let len = value.len();
    if len > MAX_DIALOGUE_UI_TEXT_LEN {
        return Err(DialogueStringsError::TooLong {
            field,
            len,
            max: MAX_DIALOGUE_UI_TEXT_LEN,
        });
    }
    for (index, byte) in value.bytes().enumerate() {
        if byte < 0x20 || byte == 0x7F {
            return Err(DialogueStringsError::ControlChar { field, index, byte });
        }
    }
    Ok(())
}

/// Sanitize untrusted UI text for safe single-line display.
///
/// The function removes ASCII control bytes (`< 0x20` and `0x7F`), trims ASCII
/// whitespace, and truncates to `max_bytes` on a UTF-8 char boundary. It never
/// panics and never returns invalid UTF-8. An empty or all-control input yields
/// an empty string.
#[must_use]
pub fn sanitize_ui_text(input: &str, max_bytes: usize) -> String {
    if max_bytes == 0 {
        return String::new();
    }
    let trimmed = input.trim_matches(|ch: char| ch.is_ascii_whitespace());
    let mut out = String::new();
    let mut out_len = 0usize;
    for ch in trimmed.chars() {
        if ch.is_ascii_control() {
            continue;
        }
        let ch_len = ch.len_utf8();
        if out_len.saturating_add(ch_len) > max_bytes {
            break;
        }
        out.push(ch);
        out_len += ch_len;
    }
    out
}

/// Maximum accepted length in bytes for locale text processing helpers
/// (`format_*`, `pseudo_localize`, UI width helpers).
pub const MAX_LOCALE_TEXT_LEN: usize = 4096;

/// Maximum decimal digits accepted by [`format_number`].
pub const MAX_FORMAT_DECIMALS: u8 = 12;

/// Maximum absolute value in whole seconds accepted by [`format_duration`].
pub const MAX_DURATION_SECONDS: u64 = 31_622_400; // 366 days

/// Maximum width in display units accepted by UI width helpers.
pub const MAX_UI_WIDTH_UNITS: usize = 4096;

/// Typed error returned by locale formatting/plural/pseudo-localization helpers.
#[derive(Clone, Debug, PartialEq)]
pub enum LocaleError {
    /// The input text/value was empty where a non-empty value is required.
    EmptyInput {
        /// Stable field/parameter name.
        field: &'static str,
    },
    /// The input exceeded a configured limit.
    TooLong {
        /// Stable field/parameter name.
        field: &'static str,
        /// Actual length/size.
        len: usize,
        /// Maximum allowed length/size.
        max: usize,
    },
    /// A numeric value was not finite (NaN or infinity).
    NonFiniteNumber {
        /// Stable field/parameter name.
        field: &'static str,
        /// The non-finite value.
        value: f64,
    },
    /// The requested decimal precision is outside the supported range.
    InvalidDecimals {
        /// Requested decimals.
        decimals: u8,
        /// Maximum allowed decimals.
        max: u8,
    },
    /// A calendar date component was invalid.
    InvalidDate {
        /// Year component.
        year: i32,
        /// Month component (1-12 expected).
        month: u8,
        /// Day component (1-31 expected, month-dependent).
        day: u8,
    },
    /// A duration is outside the supported range.
    DurationOutOfRange {
        /// Provided seconds.
        seconds: u64,
        /// Maximum allowed seconds.
        max: u64,
    },
    /// Plural form selection requires at least one form.
    EmptyPluralForms,
    /// A width limit is invalid for the requested operation.
    InvalidWidth {
        /// Stable field/parameter name.
        field: &'static str,
        /// Provided width.
        value: usize,
    },
    /// A catalog name contained a disallowed ASCII control byte.
    InvalidCatalogName {
        /// Byte index of the control character.
        index: usize,
        /// The disallowed control byte value.
        byte: u8,
    },
    /// A catalog key contained a disallowed byte.
    InvalidCatalogKey {
        /// The rejected key.
        key: String,
        /// Byte index of the disallowed byte.
        index: usize,
        /// The disallowed byte value.
        byte: u8,
    },
    /// A catalog translation contained a disallowed ASCII control byte.
    InvalidCatalogText {
        /// Stable key of the translation.
        key: String,
        /// Locale of the translation.
        locale: Locale,
        /// Byte index of the control character.
        index: usize,
        /// The disallowed control byte value.
        byte: u8,
    },
    /// An operation referenced a locale not declared by the catalog.
    LocaleNotInCatalog {
        /// The undeclared locale.
        locale: Locale,
    },
    /// A catalog declared the same locale more than once.
    DuplicateCatalogLocale {
        /// The duplicated locale.
        locale: Locale,
    },
    /// A catalog entry has an invalid empty structure.
    InvalidCatalogEntry {
        /// The offending entry key.
        key: String,
        /// Stable reason string.
        reason: &'static str,
    },
    /// A catalog count limit was exceeded.
    LimitExceeded {
        /// Stable field/collection name.
        field: &'static str,
        /// Observed count.
        count: usize,
        /// Maximum allowed count.
        max: usize,
    },
    /// An OGON document declared an unsupported catalog format id.
    UnsupportedOgonFormat {
        /// The format id found in the document.
        format: String,
    },
    /// An OGON document declared an unsupported catalog schema version.
    UnsupportedOgonSchema {
        /// The schema version found in the document.
        schema: String,
    },
    /// An OGON document referenced an unknown locale code.
    UnknownLocale {
        /// The rejected locale code.
        code: String,
    },
    /// A locale catalog OGON document failed structural or value validation.
    InvalidOgon(String),
    /// JSON input was supplied where strict OGON is required.
    JsonNotAllowed,
    /// The underlying OGON parser or serializer returned an error.
    Ogon(OgonError),
}

impl fmt::Display for LocaleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput { field } => write!(f, "locale input {field:?} is empty"),
            Self::TooLong { field, len, max } => {
                write!(f, "locale input {field:?} is too long: {len} (max {max})")
            }
            Self::NonFiniteNumber { field, value } => {
                write!(f, "locale input {field:?} must be finite, got {value}")
            }
            Self::InvalidDecimals { decimals, max } => {
                write!(f, "decimal precision {decimals} exceeds max {max}")
            }
            Self::InvalidDate { year, month, day } => {
                write!(f, "invalid date {year:04}-{month:02}-{day:02}")
            }
            Self::DurationOutOfRange { seconds, max } => {
                write!(f, "duration {seconds}s exceeds max {max}s")
            }
            Self::EmptyPluralForms => f.write_str("plural forms must not be empty"),
            Self::InvalidWidth { field, value } => {
                write!(f, "invalid UI width for {field:?}: {value}")
            }
            Self::InvalidCatalogName { index, byte } => write!(
                f,
                "catalog name contains control byte 0x{byte:02X} at index {index}"
            ),
            Self::InvalidCatalogKey { key, index, byte } => write!(
                f,
                "catalog key {key:?} contains disallowed byte 0x{byte:02X} at index {index}"
            ),
            Self::InvalidCatalogText {
                key,
                locale,
                index,
                byte,
            } => write!(
                f,
                "catalog text for key {key:?} locale {locale} contains control byte 0x{byte:02X} at index {index}"
            ),
            Self::LocaleNotInCatalog { locale } => {
                write!(f, "locale {locale} is not declared in the catalog")
            }
            Self::DuplicateCatalogLocale { locale } => {
                write!(f, "catalog locale {locale} is declared more than once")
            }
            Self::InvalidCatalogEntry { key, reason } => {
                write!(f, "invalid catalog entry {key:?}: {reason}")
            }
            Self::LimitExceeded { field, count, max } => {
                write!(f, "locale {field} limit exceeded: {count} (max {max})")
            }
            Self::UnsupportedOgonFormat { format } => {
                write!(f, "unsupported locale catalog OGON format {format:?}")
            }
            Self::UnsupportedOgonSchema { schema } => {
                write!(f, "unsupported locale catalog OGON schema {schema:?}")
            }
            Self::UnknownLocale { code } => {
                write!(f, "unknown locale code in catalog: {code:?}")
            }
            Self::InvalidOgon(message) => {
                write!(f, "invalid locale catalog OGON: {message}")
            }
            Self::JsonNotAllowed => {
                f.write_str("JSON is not allowed for locale catalog OGON")
            }
            Self::Ogon(error) => write!(f, "OGON error: {error}"),
        }
    }
}

impl Error for LocaleError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Ogon(error) => Some(error),
            _ => None,
        }
    }
}

/// Plural category used by [`plural_category`] and [`select_plural`].
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum PluralCategory {
    Zero,
    One,
    Two,
    Few,
    Many,
    Other,
}

impl PluralCategory {
    /// Stable lowercase name for diagnostics/logging.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Zero => "zero",
            Self::One => "one",
            Self::Two => "two",
            Self::Few => "few",
            Self::Many => "many",
            Self::Other => "other",
        }
    }
}

impl fmt::Display for PluralCategory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A validated count input for plural rules.
///
/// Integer counts use exact integer rules. Float counts are finite and have
/// `-0.0` normalized to `0.0`; values with a fractional part use the
/// fractional plural path.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PluralCount {
    Integer(i64),
    Float(f64),
}

impl From<i64> for PluralCount {
    fn from(value: i64) -> Self {
        Self::Integer(value)
    }
}

impl From<i32> for PluralCount {
    fn from(value: i32) -> Self {
        Self::Integer(i64::from(value))
    }
}

impl From<u32> for PluralCount {
    fn from(value: u32) -> Self {
        Self::Integer(i64::from(value))
    }
}

impl From<u64> for PluralCount {
    fn from(value: u64) -> Self {
        let clamped = if value > (i64::MAX as u64) {
            i64::MAX
        } else {
            value as i64
        };
        Self::Integer(clamped)
    }
}

impl PluralCount {
    /// Creates a validated float count.
    ///
    /// Returns [`LocaleError::NonFiniteNumber`] for NaN/infinity. Negative zero
    /// is normalized to `0.0`.
    pub fn from_f64(value: f64) -> Result<Self, LocaleError> {
        if !value.is_finite() {
            return Err(LocaleError::NonFiniteNumber {
                field: "count",
                value,
            });
        }
        let value = if value == 0.0 { 0.0 } else { value };
        Ok(Self::Float(value))
    }

    fn as_abs_integer_u64(self) -> Option<u64> {
        match self {
            Self::Integer(value) => Some(value.unsigned_abs()),
            Self::Float(value) => {
                if value.fract() != 0.0 {
                    return None;
                }
                if value >= 0.0 && value <= (u64::MAX as f64) {
                    // For integer-valued f64 within u64 range the cast is exact for values <= 2^53;
                    // for larger integer-valued f64 we fall back to modulo path in caller.
                    if value <= 9_007_199_254_740_992.0_f64 {
                        return Some(value as u64);
                    }
                }
                if value < 0.0 && value >= (i64::MIN as f64) {
                    let iv = value as i64;
                    if (iv as f64) == value {
                        return Some(iv.unsigned_abs());
                    }
                }
                None
            }
        }
    }
}

fn plural_category_int_abs(locale: Locale, abs: u64) -> PluralCategory {
    match locale {
        Locale::En => {
            if abs == 1 {
                PluralCategory::One
            } else {
                PluralCategory::Other
            }
        }
        Locale::Ru => {
            let mod10 = abs % 10;
            let mod100 = abs % 100;
            if mod10 == 1 && mod100 != 11 {
                PluralCategory::One
            } else if (2..=4).contains(&mod10) && !(12..=14).contains(&mod100) {
                PluralCategory::Few
            } else {
                PluralCategory::Many
            }
        }
    }
}

fn plural_category_float_mod100(locale: Locale, abs_value: f64) -> PluralCategory {
    // abs_value is finite, integer-valued, and too large for exact u64 cast.
    // Plural rules only need mod10/mod100; use f64 rem which is exact for integers.
    let mod10 = (abs_value % 10.0).abs() as u64;
    let mod100 = (abs_value % 100.0).abs() as u64;
    match locale {
        Locale::En => PluralCategory::Other,
        Locale::Ru => {
            if mod10 == 1 && mod100 != 11 {
                PluralCategory::One
            } else if (2..=4).contains(&mod10) && !(12..=14).contains(&mod100) {
                PluralCategory::Few
            } else {
                PluralCategory::Many
            }
        }
    }
}

/// Returns the plural category for `count` in `locale`.
///
/// Rules (deterministic, CLDR-inspired defaults):
/// - English integers: `1` => [`PluralCategory::One`], otherwise [`PluralCategory::Other`].
/// - Russian integers: `1/21/101/...` => One, `2-4/22-24/...` => Few,
///   `0/5-20/11-14/25-30/...` => Many (standard Russian rule).
/// - Negative integers use absolute value (sane default).
/// - Fractional numbers (non-integer finite floats) return [`PluralCategory::Other`]
///   for both locales (sane default; Russian CLDR `v>0` maps to other).
/// - `-0.0` is normalized to `0.0` by [`PluralCount::from_f64`].
#[must_use]
pub fn plural_category(locale: Locale, count: PluralCount) -> PluralCategory {
    match count {
        PluralCount::Integer(value) => plural_category_int_abs(locale, value.unsigned_abs()),
        PluralCount::Float(value) => {
            if value.fract() == 0.0 {
                if let Some(abs) = count.as_abs_integer_u64() {
                    return plural_category_int_abs(locale, abs);
                }
                return plural_category_float_mod100(locale, value.abs());
            }
            // Fractional (non-integer) count: sane default.
            let _ = locale;
            PluralCategory::Other
        }
    }
}

/// Returns the canonical plural form index for `locale`.
///
/// Canonical indices:
/// - English: `0 = one`, `1 = other`.
/// - Russian: `0 = one`, `1 = few`, `2 = many/other`.
#[must_use]
pub fn plural_index(locale: Locale, count: PluralCount) -> usize {
    let category = plural_category(locale, count);
    match locale {
        Locale::En => match category {
            PluralCategory::One => 0,
            _ => 1,
        },
        Locale::Ru => match category {
            PluralCategory::One => 0,
            PluralCategory::Few => 1,
            PluralCategory::Many
            | PluralCategory::Zero
            | PluralCategory::Two
            | PluralCategory::Other => 2,
        },
    }
}

fn plural_form_index(locale: Locale, category: PluralCategory, forms_len: usize) -> usize {
    if forms_len <= 1 {
        return 0;
    }
    match locale {
        Locale::En => match category {
            PluralCategory::One => 0,
            _ => {
                if forms_len == 2 {
                    1
                } else {
                    forms_len - 1
                }
            }
        },
        Locale::Ru => match category {
            PluralCategory::One => 0,
            PluralCategory::Few => usize::from(forms_len >= 2),
            PluralCategory::Many => {
                if forms_len >= 3 {
                    2
                } else {
                    forms_len - 1
                }
            }
            PluralCategory::Zero | PluralCategory::Two | PluralCategory::Other => {
                if forms_len >= 4 {
                    3
                } else if forms_len >= 3 {
                    2
                } else {
                    forms_len - 1
                }
            }
        },
    }
}

/// Selects a plural form for `count` in `locale`.
///
/// `forms` is ordered by the locale's canonical form order:
/// - English: `[one, other]` (2 forms).
/// - Russian: `[one, few, many]` (3 forms) or `[one, few, many, other]` (4 forms).
///
/// The function never panics. If `forms` is shorter than expected, it falls back
/// to the last available form; if `forms` is empty, it returns
/// [`LocaleError::EmptyPluralForms`].
pub fn select_plural<'a>(
    forms: &'a [&'a str],
    locale: Locale,
    count: PluralCount,
) -> Result<&'a str, LocaleError> {
    if forms.is_empty() {
        return Err(LocaleError::EmptyPluralForms);
    }
    let category = plural_category(locale, count);
    let idx = plural_form_index(locale, category, forms.len());
    let idx = if idx < forms.len() {
        idx
    } else {
        forms.len() - 1
    };
    forms.get(idx).copied().ok_or(LocaleError::EmptyPluralForms)
}

/// Formats a finite number using locale-specific separators.
///
/// - Decimal separator: Russian `,`, English `.`.
/// - Integer grouping: Russian space (`U+00A0` NBSP), English `,`, every 3 digits.
/// - `-0.0` is normalized to `0.0`.
/// - `decimals` is clamped by [`MAX_FORMAT_DECIMALS`].
///
/// Returns [`LocaleError`] for NaN/infinity or excessive precision.
pub fn format_number(locale: Locale, value: f64, decimals: u8) -> Result<String, LocaleError> {
    if !value.is_finite() {
        return Err(LocaleError::NonFiniteNumber {
            field: "value",
            value,
        });
    }
    if decimals > MAX_FORMAT_DECIMALS {
        return Err(LocaleError::InvalidDecimals {
            decimals,
            max: MAX_FORMAT_DECIMALS,
        });
    }

    // Normalize -0.0.
    let mut value = if value == 0.0 { 0.0 } else { value };
    let decimals_usize = usize::from(decimals);
    let factor = 10_f64.powi(i32::from(decimals));
    // Round half away from zero for deterministic display.
    let mut rounded = (value.abs() * factor).round() / factor;
    if rounded == 0.0 {
        rounded = 0.0;
        value = 0.0;
    }
    let negative = value.is_sign_negative() && rounded != 0.0;
    let fixed = format!("{rounded:.decimals_usize$}");
    let (int_part, frac_part) = match fixed.split_once('.') {
        Some((i, f)) => (i, Some(f)),
        None => (fixed.as_str(), None),
    };

    let group_sep = match locale {
        Locale::Ru => '\u{00A0}',
        Locale::En => ',',
    };
    let decimal_sep = match locale {
        Locale::Ru => ',',
        Locale::En => '.',
    };

    let mut out = String::new();
    if negative {
        out.push('-');
    }
    let int_bytes = int_part.as_bytes();
    let len = int_bytes.len();
    for (idx, ch) in int_part.chars().enumerate() {
        out.push(ch);
        let remaining = len.saturating_sub(idx + 1);
        if remaining > 0 && remaining % 3 == 0 {
            out.push(group_sep);
        }
    }
    if let Some(frac) = frac_part {
        if !frac.is_empty() {
            out.push(decimal_sep);
            out.push_str(frac);
        }
    }
    Ok(out)
}

fn is_leap_year(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

fn days_in_month(year: i32, month: u8) -> u8 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Formats a validated ISO-like calendar date as `YYYY-MM-DD`.
///
/// The function validates basic Gregorian calendar bounds (`year` 0..=9999,
/// month/day ranges including leap years). It does not perform locale-specific
/// month names; use it as a stable machine/UI-neutral format.
pub fn format_date_iso(year: i32, month: u8, day: u8) -> Result<String, LocaleError> {
    let max_day = days_in_month(year, month);
    let valid =
        (0..=9999).contains(&year) && (1..=12).contains(&month) && day >= 1 && day <= max_day;
    if !valid {
        return Err(LocaleError::InvalidDate { year, month, day });
    }
    Ok(format!("{year:04}-{month:02}-{day:02}"))
}

/// Formats a duration in whole seconds using locale-aware unit abbreviations.
///
/// Output uses non-zero components in `hours minutes seconds` order. A zero
/// duration renders as `0 min` / `0 мин`.
pub fn format_duration(locale: Locale, total_seconds: u64) -> Result<String, LocaleError> {
    if total_seconds > MAX_DURATION_SECONDS {
        return Err(LocaleError::DurationOutOfRange {
            seconds: total_seconds,
            max: MAX_DURATION_SECONDS,
        });
    }
    let hours = total_seconds / 3600;
    let minutes = (total_seconds % 3600) / 60;
    let seconds = total_seconds % 60;

    let (h_unit, min_unit, s_unit) = match locale {
        Locale::Ru => ("ч", "мин", "с"),
        Locale::En => ("h", "min", "s"),
    };

    let mut parts: Vec<String> = Vec::new();
    if hours > 0 {
        parts.push(format!("{hours} {h_unit}"));
    }
    if minutes > 0 {
        parts.push(format!("{minutes} {min_unit}"));
    }
    if seconds > 0 || parts.is_empty() {
        parts.push(format!("{seconds} {s_unit}"));
    }
    Ok(parts.join(" "))
}

/// Pseudo-localization mode.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum PseudoLocaleMode {
    /// Replace ASCII letters with deterministic accented lookalikes and add light expansion.
    Accented,
    /// Wrap text in markers while preserving placeholders/tags.
    Bracketed,
}

/// Applies deterministic pseudo-localization for QA.
///
/// The function preserves:
/// - `{...}` placeholders (including `{0}`, `{name}`) as opaque tokens;
/// - simple `<...>` tags as opaque tokens;
/// - non-ASCII characters (passed through unchanged).
///
/// ASCII letters are replaced by deterministic lookalikes in [`PseudoLocaleMode::Accented`].
/// [`PseudoLocaleMode::Bracketed`] keeps text readable but wraps it with markers.
/// Empty input is accepted and returns an empty string.
pub fn pseudo_localize(text: &str, mode: PseudoLocaleMode) -> Result<String, LocaleError> {
    let len = text.len();
    if len > MAX_LOCALE_TEXT_LEN {
        return Err(LocaleError::TooLong {
            field: "text",
            len,
            max: MAX_LOCALE_TEXT_LEN,
        });
    }
    if text.is_empty() {
        return Ok(String::new());
    }

    let chars: Vec<char> = text.chars().collect();
    let mut out = String::new();
    if matches!(mode, PseudoLocaleMode::Bracketed) {
        out.push_str("[!");
    }

    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        if ch == '{' {
            if let Some(end) = find_closing(&chars, i, '}') {
                for item in chars.iter().take(end + 1).skip(i) {
                    out.push(*item);
                }
                i = end + 1;
                continue;
            }
        }
        if ch == '<' {
            if let Some(end) = find_closing(&chars, i, '>') {
                for item in chars.iter().take(end + 1).skip(i) {
                    out.push(*item);
                }
                i = end + 1;
                continue;
            }
        }

        match mode {
            PseudoLocaleMode::Accented => out.push(pseudo_accent_char(ch)),
            PseudoLocaleMode::Bracketed => out.push(ch),
        }
        i += 1;
    }

    if matches!(mode, PseudoLocaleMode::Bracketed) {
        out.push_str("!]");
    }
    Ok(out)
}

fn find_closing(chars: &[char], start: usize, closing: char) -> Option<usize> {
    let mut i = start + 1;
    while i < chars.len() {
        let ch = chars[i];
        if ch == closing {
            return Some(i);
        }
        // Do not treat nested/unclosed markers as placeholders across lines/control surprises.
        if ch == '{' || ch == '<' || ch == '\n' || ch == '\r' {
            return None;
        }
        i += 1;
    }
    None
}

fn pseudo_accent_char(ch: char) -> char {
    match ch {
        'A' => 'Å',
        'B' => 'Ɓ',
        'C' => 'Ç',
        'D' => 'Ð',
        'E' => 'É',
        'F' => 'Ƒ',
        'G' => 'Ĝ',
        'H' => 'Ĥ',
        'I' => 'Î',
        'J' => 'Ĵ',
        'K' => 'Ķ',
        'L' => 'Ļ',
        'M' => 'Ṁ',
        'N' => 'Ñ',
        'O' => 'Ö',
        'P' => 'Þ',
        'Q' => 'Ǫ',
        'R' => 'Ŕ',
        'S' => 'Š',
        'T' => 'Ţ',
        'U' => 'Û',
        'V' => 'Ṽ',
        'W' => 'Ŵ',
        'X' => 'Ẋ',
        'Y' => 'Ý',
        'Z' => 'Ž',
        'a' => 'å',
        'b' => 'ƀ',
        'c' => 'ç',
        'd' => 'ð',
        'e' => 'é',
        'f' => 'ƒ',
        'g' => 'ĝ',
        'h' => 'ĥ',
        'i' => 'î',
        'j' => 'ĵ',
        'k' => 'ķ',
        'l' => 'ļ',
        'm' => 'ɱ',
        'n' => 'ñ',
        'o' => 'ö',
        'p' => 'þ',
        'q' => 'ǫ',
        'r' => 'ŕ',
        's' => 'š',
        't' => 'ţ',
        'u' => 'û',
        'v' => 'ṽ',
        'w' => 'ŵ',
        'x' => 'ẋ',
        'y' => 'ý',
        'z' => 'ž',
        _ => ch,
    }
}

/// Returns display width units for UI overflow checks.
///
/// The unit is one Unicode scalar value (`char`). This is deterministic,
/// zero-dependency, and stable across Rust versions. It is intentionally
/// simpler than grapheme-cluster width but consistent for QA checks.
#[must_use]
pub fn display_units(text: &str) -> usize {
    text.chars().count()
}

/// Returns whether `text` fits within `max_units` display units.
#[must_use]
pub fn fits_ui_width(text: &str, max_units: usize) -> bool {
    display_units(text) <= max_units
}

/// Alias for [`fits_ui_width`] for callers using the text-fit naming.
#[must_use]
pub fn text_fits(text: &str, max_units: usize) -> bool {
    fits_ui_width(text, max_units)
}

/// Returns overflow ratio as `used / max_units`.
///
/// Returns `0.0` when text is empty. Returns an error when `max_units` is zero
/// or exceeds [`MAX_UI_WIDTH_UNITS`], or when text exceeds [`MAX_LOCALE_TEXT_LEN`].
pub fn overflow_ratio(text: &str, max_units: usize) -> Result<f32, LocaleError> {
    let len = text.len();
    if len > MAX_LOCALE_TEXT_LEN {
        return Err(LocaleError::TooLong {
            field: "text",
            len,
            max: MAX_LOCALE_TEXT_LEN,
        });
    }
    if max_units == 0 || max_units > MAX_UI_WIDTH_UNITS {
        return Err(LocaleError::InvalidWidth {
            field: "max_units",
            value: max_units,
        });
    }
    let used = display_units(text);
    Ok(used as f32 / max_units as f32)
}

/// Truncates text to `max_units` display units, appending `...` when truncated.
///
/// If `max_units` is too small to fit any text plus ellipsis, the result is a
/// truncated ellipsis (`.`, `..`, or `...`) that still respects `max_units`.
/// The function is UTF-8 safe and deterministic.
#[must_use]
pub fn truncate_with_ellipsis(text: &str, max_units: usize) -> String {
    if max_units == 0 {
        return String::new();
    }
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= max_units {
        return text.to_string();
    }
    if max_units <= 3 {
        return ".".repeat(max_units);
    }
    let keep = max_units - 3;
    let mut out: String = chars.into_iter().take(keep).collect();
    out.push_str("...");
    out
}

/// Canonical OGON format id for [`StringCatalog`] documents.
pub const CATALOG_OGON_FORMAT: &str = "3tone.locale.catalog";
/// Canonical OGON schema version for [`StringCatalog`] documents.
pub const CATALOG_OGON_SCHEMA: &str = "1";
/// Maximum UTF-8 byte length of a catalog name/id.
pub const MAX_CATALOG_NAME_BYTES: usize = 128;
/// Maximum ASCII byte length of a catalog key.
pub const MAX_CATALOG_KEY_BYTES: usize = 128;
/// Maximum UTF-8 byte length of one catalog translation.
pub const MAX_CATALOG_TEXT_BYTES: usize = MAX_LOCALE_TEXT_LEN;
/// Maximum number of keys stored in one catalog.
pub const MAX_CATALOG_ENTRIES: usize = 65_536;
/// Maximum number of declared locales in one catalog.
pub const MAX_CATALOG_LOCALES: usize = 16;
/// Maximum accepted OGON source and serialized size in bytes.
pub const MAX_CATALOG_OGON_BYTES: usize = 8 * 1024 * 1024;

const OGON_CATALOG_NODE_TYPE: &str = "LocaleCatalog";
const OGON_CATALOG_NODE_ID: &str = "catalog";
const OGON_CATALOG_ROOT_KEYS: [&str; 3] = ["entries", "locales", "name"];

/// Deterministic report produced by [`StringCatalog::merge_from`].
///
/// Counters are per `(key, locale)` translation pair, not per key.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MergeReport {
    /// Translations inserted because the target catalog did not have them.
    pub added: usize,
    /// Existing translations overwritten because `overwrite` was enabled.
    pub updated: usize,
    /// Existing translations left unchanged (equal values or `overwrite = false`).
    pub skipped: usize,
}

/// One UI-width check result for a translation in a [`StringCatalog`].
#[derive(Clone, Debug, PartialEq)]
pub struct UiWidthCheck {
    /// Stable catalog key.
    pub key: String,
    /// Checked locale.
    pub locale: Locale,
    /// Translation text that was measured.
    pub text: String,
    /// Width in display units (Unicode scalar values).
    pub used_units: usize,
    /// Maximum allowed display units for this key.
    pub max_units: usize,
    /// Whether `used_units <= max_units`.
    pub fits: bool,
    /// Ratio `used_units / max_units`.
    pub ratio: f32,
}

impl UiWidthCheck {
    /// True when the translation overflows its width limit.
    #[must_use]
    pub const fn overflowed(&self) -> bool {
        !self.fits
    }
}

/// Deterministic UI-width QA report for one locale of a [`StringCatalog`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct UiWidthReport {
    /// Checks in ascending key order.
    pub checks: Vec<UiWidthCheck>,
    /// Number of checks with `fits == false`.
    pub overflow_count: usize,
    /// Maximum `ratio` observed (`0.0` when there are no checks).
    pub max_ratio: f32,
}

impl UiWidthReport {
    /// True when every checked translation fits its width limit.
    #[must_use]
    pub const fn fits_all(&self) -> bool {
        self.overflow_count == 0
    }

    /// Iterator over overflowing checks in deterministic key order.
    pub fn overflows(&self) -> impl Iterator<Item = &UiWidthCheck> + '_ {
        self.checks.iter().filter(|check| check.overflowed())
    }
}

/// Deterministic localization catalog with validated keys, texts and locales.
///
/// The catalog is the command-line/QA counterpart of the built-in UI string
/// tables. It stores translations as
/// `key -> locale -> text` in sorted maps so iteration and serialization are
/// deterministic. Validate every mutation via the typed [`LocaleError`]
/// variants: keys are non-empty ASCII `[A-Za-z0-9._-]` tokens up to
/// [`MAX_CATALOG_KEY_BYTES`] bytes, texts are non-empty UTF-8 strings without
/// ASCII control bytes up to [`MAX_CATALOG_TEXT_BYTES`] bytes, and every text
/// belongs to a declared locale.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StringCatalog {
    name: String,
    locales: BTreeSet<Locale>,
    entries: BTreeMap<String, BTreeMap<Locale, String>>,
}

impl StringCatalog {
    /// Creates an empty catalog with the given name/id and all supported
    /// locales ([`Locale::ALL`]).
    pub fn new(name: impl Into<String>) -> Result<Self, LocaleError> {
        Self::with_locales(name, &Locale::ALL)
    }

    /// Creates an empty catalog with an explicit set of declared locales.
    ///
    /// The name must be a non-empty UTF-8 string without ASCII control bytes
    /// and at most [`MAX_CATALOG_NAME_BYTES`] bytes. `locales` must be
    /// non-empty, duplicate-free and at most [`MAX_CATALOG_LOCALES`] entries.
    pub fn with_locales(name: impl Into<String>, locales: &[Locale]) -> Result<Self, LocaleError> {
        let name = name.into();
        validate_catalog_name(&name)?;
        if locales.is_empty() {
            return Err(LocaleError::EmptyInput { field: "locales" });
        }
        if locales.len() > MAX_CATALOG_LOCALES {
            return Err(LocaleError::LimitExceeded {
                field: "locales",
                count: locales.len(),
                max: MAX_CATALOG_LOCALES,
            });
        }
        let mut locale_set = BTreeSet::new();
        for locale in locales {
            if !locale_set.insert(*locale) {
                return Err(LocaleError::DuplicateCatalogLocale { locale: *locale });
            }
        }
        Ok(Self {
            name,
            locales: locale_set,
            entries: BTreeMap::new(),
        })
    }

    /// Catalog name/id.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Alias for [`Self::name`] for callers using id terminology.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.name
    }

    /// Declared locales in deterministic ascending order.
    #[must_use]
    pub fn locales(&self) -> &BTreeSet<Locale> {
        &self.locales
    }

    /// All entries in deterministic ascending key order.
    #[must_use]
    pub fn entries(&self) -> &BTreeMap<String, BTreeMap<Locale, String>> {
        &self.entries
    }

    /// Number of keys in the catalog.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True when the catalog has no keys.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// True when `locale` is declared by this catalog.
    #[must_use]
    pub fn contains_locale(&self, locale: Locale) -> bool {
        self.locales.contains(&locale)
    }

    /// Validate key, locale and text and insert or overwrite one translation.
    ///
    /// The operation is transactional: on error no mutation happens. Adding a
    /// new key enforces [`MAX_CATALOG_ENTRIES`].
    pub fn set(&mut self, key: &str, locale: Locale, text: &str) -> Result<(), LocaleError> {
        validate_catalog_key(key)?;
        if !self.locales.contains(&locale) {
            return Err(LocaleError::LocaleNotInCatalog { locale });
        }
        validate_catalog_text(key, locale, text)?;
        if !self.entries.contains_key(key) && self.entries.len() >= MAX_CATALOG_ENTRIES {
            return Err(LocaleError::LimitExceeded {
                field: "entries",
                count: self.entries.len().saturating_add(1),
                max: MAX_CATALOG_ENTRIES,
            });
        }
        self.entries
            .entry(key.to_owned())
            .or_default()
            .insert(locale, text.to_owned());
        Ok(())
    }

    /// Look up a translation.
    #[must_use]
    pub fn get(&self, key: &str, locale: Locale) -> Option<&str> {
        self.entries
            .get(key)
            .and_then(|translations| translations.get(&locale))
            .map(String::as_str)
    }

    /// Remove one translation, returning its previous value.
    ///
    /// When the last translation for a key is removed the key disappears from
    /// the catalog.
    pub fn remove(&mut self, key: &str, locale: Locale) -> Option<String> {
        let translations = self.entries.get_mut(key)?;
        let removed = translations.remove(&locale);
        if translations.is_empty() {
            self.entries.remove(key);
        }
        removed
    }

    /// Remove a whole key and return all of its translations.
    pub fn remove_key(&mut self, key: &str) -> Option<BTreeMap<Locale, String>> {
        self.entries.remove(key)
    }

    /// All keys in deterministic ascending order.
    pub fn keys(&self) -> impl Iterator<Item = &str> + '_ {
        self.entries.keys().map(String::as_str)
    }

    /// Keys that have no translation for `locale`, in ascending key order.
    #[must_use]
    pub fn missing_keys(&self, locale: Locale) -> Vec<String> {
        self.entries
            .iter()
            .filter(|(_, translations)| !translations.contains_key(&locale))
            .map(|(key, _)| key.clone())
            .collect()
    }

    /// Keys translated in `locale` but absent from the primary locale
    /// [`Locale::Ru`], in ascending key order.
    #[must_use]
    pub fn extra_keys(&self, locale: Locale) -> Vec<String> {
        self.extra_keys_against(locale, Locale::Ru)
    }

    /// Keys translated in `locale` but absent from `reference`.
    #[must_use]
    pub fn extra_keys_against(&self, locale: Locale, reference: Locale) -> Vec<String> {
        if locale == reference {
            return Vec::new();
        }
        self.entries
            .iter()
            .filter(|(_, translations)| {
                translations.contains_key(&locale) && !translations.contains_key(&reference)
            })
            .map(|(key, _)| key.clone())
            .collect()
    }

    /// Union of `extra_keys` over all declared locales.
    #[must_use]
    pub fn extra_keys_any(&self) -> Vec<String> {
        self.entries
            .iter()
            .filter(|(_, translations)| {
                !translations.contains_key(&Locale::Ru)
                    && translations.keys().any(|locale| *locale != Locale::Ru)
            })
            .map(|(key, _)| key.clone())
            .collect()
    }

    /// Validate the complete catalog state.
    pub fn validate(&self) -> Result<(), LocaleError> {
        validate_catalog_name(&self.name)?;
        if self.locales.is_empty() {
            return Err(LocaleError::EmptyInput { field: "locales" });
        }
        if self.locales.len() > MAX_CATALOG_LOCALES {
            return Err(LocaleError::LimitExceeded {
                field: "locales",
                count: self.locales.len(),
                max: MAX_CATALOG_LOCALES,
            });
        }
        if self.entries.len() > MAX_CATALOG_ENTRIES {
            return Err(LocaleError::LimitExceeded {
                field: "entries",
                count: self.entries.len(),
                max: MAX_CATALOG_ENTRIES,
            });
        }
        for (key, translations) in &self.entries {
            validate_catalog_key(key)?;
            if translations.is_empty() {
                return Err(LocaleError::InvalidCatalogEntry {
                    key: key.clone(),
                    reason: "entry must contain at least one translation",
                });
            }
            for (locale, text) in translations {
                if !self.locales.contains(locale) {
                    return Err(LocaleError::LocaleNotInCatalog { locale: *locale });
                }
                validate_catalog_text(key, *locale, text)?;
            }
        }
        Ok(())
    }

    /// Build a pseudo-localized copy of the catalog for QA.
    ///
    /// Every translation is passed through [`pseudo_localize`] with `mode`,
    /// preserving `{...}` and `<...>` placeholders. The original catalog is
    /// unchanged. Resulting texts must still satisfy catalog length and
    /// control-byte limits; expansion past [`MAX_CATALOG_TEXT_BYTES`] is
    /// rejected with [`LocaleError::TooLong`].
    pub fn pseudo_catalog(&self, mode: PseudoLocaleMode) -> Result<Self, LocaleError> {
        self.validate()?;
        let mut entries = BTreeMap::new();
        for (key, translations) in &self.entries {
            let mut pseudo_translations = BTreeMap::new();
            for (locale, text) in translations {
                let pseudo = pseudo_localize(text, mode)?;
                validate_catalog_text(key, *locale, &pseudo)?;
                pseudo_translations.insert(*locale, pseudo);
            }
            entries.insert(key.clone(), pseudo_translations);
        }
        let catalog = Self {
            name: self.name.clone(),
            locales: self.locales.clone(),
            entries,
        };
        catalog.validate()?;
        Ok(catalog)
    }

    /// Check all translations for `locale` against per-key/default width limits.
    ///
    /// `max_units_by_key` overrides `default_max_units` for selected keys. Both
    /// must be in `1..=MAX_UI_WIDTH_UNITS`; invalid widths and an undeclared
    /// locale are rejected. Checks are reported in ascending key order and use
    /// [`display_units`], [`fits_ui_width`] and [`overflow_ratio`].
    pub fn check_ui_widths(
        &self,
        locale: Locale,
        max_units_by_key: &BTreeMap<String, usize>,
        default_max_units: usize,
    ) -> Result<UiWidthReport, LocaleError> {
        self.validate()?;
        if !self.locales.contains(&locale) {
            return Err(LocaleError::LocaleNotInCatalog { locale });
        }
        validate_ui_width_limit("max_units", default_max_units)?;
        for value in max_units_by_key.values() {
            validate_ui_width_limit("max_units_by_key", *value)?;
        }
        let mut checks = Vec::new();
        let mut overflow_count = 0usize;
        let mut max_ratio = 0.0_f32;
        for (key, translations) in &self.entries {
            let Some(text) = translations.get(&locale) else {
                continue;
            };
            let max_units = match max_units_by_key.get(key) {
                Some(limit) => *limit,
                None => default_max_units,
            };
            let used_units = display_units(text);
            let fits = fits_ui_width(text, max_units);
            let ratio = overflow_ratio(text, max_units)?;
            if !fits {
                overflow_count = overflow_count.saturating_add(1);
            }
            if ratio > max_ratio {
                max_ratio = ratio;
            }
            checks.push(UiWidthCheck {
                key: key.clone(),
                locale,
                text: text.clone(),
                used_units,
                max_units,
                fits,
                ratio,
            });
        }
        Ok(UiWidthReport {
            checks,
            overflow_count,
            max_ratio,
        })
    }

    /// Convenience wrapper for [`Self::check_ui_widths`] with one global limit.
    pub fn check_ui_widths_global(
        &self,
        locale: Locale,
        max_units: usize,
    ) -> Result<UiWidthReport, LocaleError> {
        let limits = BTreeMap::new();
        self.check_ui_widths(locale, &limits, max_units)
    }

    /// Merge translations from `other` into this catalog.
    ///
    /// Missing `(key, locale)` pairs are always added. Existing pairs with
    /// identical text are skipped. Existing pairs with different text are
    /// updated only when `overwrite` is true and skipped otherwise. Declared
    /// locales are unioned; the target name is preserved. Both catalogs are
    /// validated and limits are checked before mutation, so on error `self` is
    /// unchanged. The report counts `(key, locale)` pairs deterministically.
    pub fn merge_from(
        &mut self,
        other: &StringCatalog,
        overwrite: bool,
    ) -> Result<MergeReport, LocaleError> {
        self.validate()?;
        other.validate()?;
        let mut merged_locales = self.locales.clone();
        for locale in &other.locales {
            merged_locales.insert(*locale);
        }
        if merged_locales.len() > MAX_CATALOG_LOCALES {
            return Err(LocaleError::LimitExceeded {
                field: "locales",
                count: merged_locales.len(),
                max: MAX_CATALOG_LOCALES,
            });
        }
        let mut merged_entries = self.entries.clone();
        let mut report = MergeReport::default();
        for (key, other_translations) in &other.entries {
            let target = merged_entries.entry(key.clone()).or_default();
            for (locale, text) in other_translations {
                match target.get(locale) {
                    None => {
                        target.insert(*locale, text.clone());
                        report.added = report.added.saturating_add(1);
                    }
                    Some(existing) if existing == text => {
                        report.skipped = report.skipped.saturating_add(1);
                    }
                    Some(_) if overwrite => {
                        target.insert(*locale, text.clone());
                        report.updated = report.updated.saturating_add(1);
                    }
                    Some(_) => {
                        report.skipped = report.skipped.saturating_add(1);
                    }
                }
            }
        }
        if merged_entries.len() > MAX_CATALOG_ENTRIES {
            return Err(LocaleError::LimitExceeded {
                field: "entries",
                count: merged_entries.len(),
                max: MAX_CATALOG_ENTRIES,
            });
        }
        self.locales = merged_locales;
        self.entries = merged_entries;
        Ok(report)
    }

    /// Convert to a canonical schema-1 [`OgonDocument`].
    ///
    /// The document declares `#!ogon version 1.0`, `#!format
    /// "3tone.locale.catalog"`, `#!schema "1"` and exactly one
    /// `@LocaleCatalog catalog` node with `name`, `locales` and `entries`.
    /// Invalid in-memory state is rejected before any document is produced.
    pub fn to_ogon_document(&self) -> Result<OgonDocument, LocaleError> {
        self.validate()?;
        let mut custom = BTreeMap::new();
        custom.insert("format".to_owned(), CATALOG_OGON_FORMAT.to_owned());
        custom.insert("schema".to_owned(), CATALOG_OGON_SCHEMA.to_owned());
        let metadata = OgonMetadata {
            version: Some(OGON_VERSION.to_owned()),
            author: None,
            description: None,
            custom,
        };
        let mut node = OgonNode::new(OGON_CATALOG_NODE_TYPE, OGON_CATALOG_NODE_ID);
        node.attributes
            .insert("name".to_owned(), OgonValue::String(self.name.clone()));
        let locales = self
            .locales
            .iter()
            .map(|locale| OgonValue::String(locale.code().to_owned()))
            .collect();
        node.attributes
            .insert("locales".to_owned(), OgonValue::Array(locales));
        let mut entries = BTreeMap::new();
        for (key, translations) in &self.entries {
            let mut locale_object = BTreeMap::new();
            for (locale, text) in translations {
                locale_object.insert(locale.code().to_owned(), OgonValue::String(text.clone()));
            }
            entries.insert(key.clone(), OgonValue::Object(locale_object));
        }
        node.attributes
            .insert("entries".to_owned(), OgonValue::Object(entries));
        let mut graph = OgonGraph::new();
        graph.add_node(node).map_err(LocaleError::Ogon)?;
        Ok(OgonDocument::from_graph(graph, metadata))
    }

    /// Parse a strict schema-1 [`OgonDocument`] into a new catalog.
    ///
    /// Metadata, node shape, attribute keys, locale codes, keys and texts are
    /// all validated; unknown/extra graph content, duplicate locales, unknown
    /// locales, wrong value types, non-finite values, control bytes and
    /// exceeded limits are rejected without returning a partial catalog.
    pub fn from_ogon_document(document: &OgonDocument) -> Result<Self, LocaleError> {
        validate_catalog_ogon_metadata(&document.metadata)?;
        if !document.schemas.is_empty() {
            return Err(invalid_ogon(
                "locale catalog OGON document must not contain schemas",
            ));
        }
        if !document.graph.edges.is_empty() {
            return Err(invalid_ogon(
                "locale catalog OGON document must not contain edges",
            ));
        }
        if !document.graph.data_blocks.is_empty()
            || !document.graph.tables.is_empty()
            || !document.graph.templates.is_empty()
        {
            return Err(invalid_ogon(
                "locale catalog OGON document must not contain data/table/template blocks",
            ));
        }
        if document.graph.nodes.len() != 1 {
            return Err(invalid_ogon(format!(
                "locale catalog OGON document must contain exactly one node, got {}",
                document.graph.nodes.len()
            )));
        }
        let Some(node) = document.graph.nodes.first() else {
            return Err(invalid_ogon(
                "locale catalog OGON document must contain exactly one node",
            ));
        };
        if node.type_name != OGON_CATALOG_NODE_TYPE {
            return Err(invalid_ogon(format!(
                "locale catalog OGON node type must be {OGON_CATALOG_NODE_TYPE:?}, got {:?}",
                node.type_name
            )));
        }
        if node.id != OGON_CATALOG_NODE_ID {
            return Err(invalid_ogon(format!(
                "locale catalog OGON node id must be {OGON_CATALOG_NODE_ID:?}, got {:?}",
                node.id
            )));
        }
        if !node.tags.is_empty() {
            return Err(invalid_ogon("locale catalog OGON node must not have tags"));
        }
        check_catalog_ogon_keys(&node.attributes, "locale catalog node")?;
        let name_value = node
            .attributes
            .get("name")
            .ok_or_else(|| invalid_ogon("locale catalog node is missing 'name'"))?;
        let name = expect_ogon_string(name_value, "locale catalog 'name'")?;
        let locales_value = node
            .attributes
            .get("locales")
            .ok_or_else(|| invalid_ogon("locale catalog node is missing 'locales'"))?;
        let locales = parse_catalog_locales(locales_value)?;
        let mut catalog = Self::with_locales(name, &locales)?;
        let entries_value = node
            .attributes
            .get("entries")
            .ok_or_else(|| invalid_ogon("locale catalog node is missing 'entries'"))?;
        parse_catalog_entries(entries_value, &mut catalog)?;
        catalog.validate()?;
        Ok(catalog)
    }

    /// Serialize to a canonical deterministic schema-1 OGON string.
    ///
    /// Serialized size is bounded by [`MAX_CATALOG_OGON_BYTES`].
    pub fn to_ogon_string(&self) -> Result<String, LocaleError> {
        let document = self.to_ogon_document()?;
        let text = document.to_ogon().map_err(LocaleError::Ogon)?;
        let len = text.len();
        if len > MAX_CATALOG_OGON_BYTES {
            return Err(LocaleError::TooLong {
                field: "ogon",
                len,
                max: MAX_CATALOG_OGON_BYTES,
            });
        }
        Ok(text)
    }

    /// Parse a strict schema-1 OGON string into a new catalog.
    ///
    /// JSON input, empty input, oversized input, `@include`, malformed OGON
    /// and catalog validation failures are rejected with typed errors.
    pub fn from_ogon_string(text: &str) -> Result<Self, LocaleError> {
        let len = text.len();
        if len > MAX_CATALOG_OGON_BYTES {
            return Err(LocaleError::TooLong {
                field: "ogon",
                len,
                max: MAX_CATALOG_OGON_BYTES,
            });
        }
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err(invalid_ogon("locale catalog OGON is empty"));
        }
        if trimmed.starts_with('{') || trimmed.starts_with('[') {
            return Err(LocaleError::JsonNotAllowed);
        }
        let document = OgonDocument::parse(text).map_err(LocaleError::Ogon)?;
        Self::from_ogon_document(&document)
    }
}

fn validate_catalog_name(name: &str) -> Result<(), LocaleError> {
    if name.is_empty() {
        return Err(LocaleError::EmptyInput {
            field: "catalog_name",
        });
    }
    let len = name.len();
    if len > MAX_CATALOG_NAME_BYTES {
        return Err(LocaleError::TooLong {
            field: "catalog_name",
            len,
            max: MAX_CATALOG_NAME_BYTES,
        });
    }
    for (index, byte) in name.bytes().enumerate() {
        if byte < 0x20 || byte == 0x7F {
            return Err(LocaleError::InvalidCatalogName { index, byte });
        }
    }
    Ok(())
}

fn validate_catalog_key(key: &str) -> Result<(), LocaleError> {
    if key.is_empty() {
        return Err(LocaleError::EmptyInput { field: "key" });
    }
    let len = key.len();
    if len > MAX_CATALOG_KEY_BYTES {
        return Err(LocaleError::TooLong {
            field: "key",
            len,
            max: MAX_CATALOG_KEY_BYTES,
        });
    }
    for (index, byte) in key.bytes().enumerate() {
        if !is_catalog_key_byte(byte) {
            return Err(LocaleError::InvalidCatalogKey {
                key: key.to_owned(),
                index,
                byte,
            });
        }
    }
    Ok(())
}

fn is_catalog_key_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-')
}

fn validate_catalog_text(key: &str, locale: Locale, text: &str) -> Result<(), LocaleError> {
    if text.is_empty() {
        return Err(LocaleError::EmptyInput { field: "text" });
    }
    let len = text.len();
    if len > MAX_CATALOG_TEXT_BYTES {
        return Err(LocaleError::TooLong {
            field: "text",
            len,
            max: MAX_CATALOG_TEXT_BYTES,
        });
    }
    for (index, byte) in text.bytes().enumerate() {
        if byte < 0x20 || byte == 0x7F {
            return Err(LocaleError::InvalidCatalogText {
                key: key.to_owned(),
                locale,
                index,
                byte,
            });
        }
    }
    Ok(())
}

fn validate_ui_width_limit(field: &'static str, value: usize) -> Result<(), LocaleError> {
    if value == 0 || value > MAX_UI_WIDTH_UNITS {
        return Err(LocaleError::InvalidWidth { field, value });
    }
    Ok(())
}

fn invalid_ogon(message: impl Into<String>) -> LocaleError {
    LocaleError::InvalidOgon(message.into())
}

fn expect_ogon_string<'a>(value: &'a OgonValue, context: &str) -> Result<&'a str, LocaleError> {
    match value {
        OgonValue::String(text) => Ok(text),
        OgonValue::Float(number) if !number.is_finite() => Err(LocaleError::NonFiniteNumber {
            field: "value",
            value: *number,
        }),
        other => Err(invalid_ogon(format!(
            "{context} must be a string, found {}",
            other.type_name()
        ))),
    }
}

fn parse_catalog_locale_code(code: &str) -> Result<Locale, LocaleError> {
    Locale::try_from_code(code).map_err(|_| LocaleError::UnknownLocale {
        code: code.to_owned(),
    })
}

fn validate_catalog_ogon_metadata(metadata: &OgonMetadata) -> Result<(), LocaleError> {
    if metadata.version.as_deref() != Some(OGON_VERSION) {
        return Err(invalid_ogon(format!(
            "locale catalog OGON metadata must declare version {OGON_VERSION:?}"
        )));
    }
    if metadata.author.is_some() || metadata.description.is_some() {
        return Err(invalid_ogon(
            "locale catalog OGON must not use author/description metadata",
        ));
    }
    let Some(format) = metadata.custom.get("format") else {
        return Err(invalid_ogon(
            "locale catalog OGON metadata is missing 'format'",
        ));
    };
    if format != CATALOG_OGON_FORMAT {
        return Err(LocaleError::UnsupportedOgonFormat {
            format: format.clone(),
        });
    }
    let Some(schema) = metadata.custom.get("schema") else {
        return Err(invalid_ogon(
            "locale catalog OGON metadata is missing 'schema'",
        ));
    };
    if schema != CATALOG_OGON_SCHEMA {
        return Err(LocaleError::UnsupportedOgonSchema {
            schema: schema.clone(),
        });
    }
    for key in metadata.custom.keys() {
        if key != "format" && key != "schema" {
            return Err(invalid_ogon(format!(
                "unknown locale catalog OGON metadata key {key:?}"
            )));
        }
    }
    Ok(())
}

fn check_catalog_ogon_keys(
    object: &BTreeMap<String, OgonValue>,
    context: &str,
) -> Result<(), LocaleError> {
    for key in object.keys() {
        if !OGON_CATALOG_ROOT_KEYS.contains(&key.as_str()) {
            return Err(invalid_ogon(format!("unknown field {key:?} in {context}")));
        }
    }
    for key in OGON_CATALOG_ROOT_KEYS {
        if !object.contains_key(key) {
            return Err(invalid_ogon(format!("missing field {key:?} in {context}")));
        }
    }
    Ok(())
}

fn parse_catalog_locales(locales_value: &OgonValue) -> Result<Vec<Locale>, LocaleError> {
    let array = locales_value.as_array().ok_or_else(|| {
        invalid_ogon(format!(
            "locale catalog 'locales' must be an array, found {}",
            locales_value.type_name()
        ))
    })?;
    if array.is_empty() {
        return Err(LocaleError::EmptyInput { field: "locales" });
    }
    if array.len() > MAX_CATALOG_LOCALES {
        return Err(LocaleError::LimitExceeded {
            field: "locales",
            count: array.len(),
            max: MAX_CATALOG_LOCALES,
        });
    }
    let mut locales = Vec::with_capacity(array.len());
    let mut seen = BTreeSet::new();
    for value in array {
        let code = expect_ogon_string(value, "locale catalog locale code")?;
        let locale = parse_catalog_locale_code(code)?;
        if !seen.insert(locale) {
            return Err(LocaleError::DuplicateCatalogLocale { locale });
        }
        locales.push(locale);
    }
    Ok(locales)
}

fn parse_catalog_entries(
    entries_value: &OgonValue,
    catalog: &mut StringCatalog,
) -> Result<(), LocaleError> {
    let entries_object = entries_value.as_object().ok_or_else(|| {
        invalid_ogon(format!(
            "locale catalog 'entries' must be an object, found {}",
            entries_value.type_name()
        ))
    })?;
    if entries_object.len() > MAX_CATALOG_ENTRIES {
        return Err(LocaleError::LimitExceeded {
            field: "entries",
            count: entries_object.len(),
            max: MAX_CATALOG_ENTRIES,
        });
    }
    for (key, entry_value) in entries_object {
        validate_catalog_key(key)?;
        let entry_object = entry_value.as_object().ok_or_else(|| {
            invalid_ogon(format!(
                "locale catalog entry {key:?} must be an object, found {}",
                entry_value.type_name()
            ))
        })?;
        if entry_object.is_empty() {
            return Err(LocaleError::InvalidCatalogEntry {
                key: key.clone(),
                reason: "entry must contain at least one translation",
            });
        }
        let mut seen_locales = BTreeSet::new();
        for (code, text_value) in entry_object {
            let locale = parse_catalog_locale_code(code)?;
            if !seen_locales.insert(locale) {
                return Err(invalid_ogon(format!(
                    "locale catalog entry {key:?} contains duplicate locale {code:?}"
                )));
            }
            if !catalog.locales.contains(&locale) {
                return Err(LocaleError::LocaleNotInCatalog { locale });
            }
            let text = expect_ogon_string(text_value, "locale catalog translation")?;
            catalog.set(key, locale, text)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn contains_cyrillic(text: &str) -> bool {
        text.chars()
            .any(|ch| matches!(ch, 'А'..='Я' | 'а'..='я' | 'Ё' | 'ё'))
    }

    #[test]
    fn russian_is_the_default_locale() {
        assert_eq!(Locale::default(), Locale::Ru);
        assert_eq!(Locale::Ru.code(), "ru");
        assert_eq!(Locale::Ru.to_string(), "ru");
        assert_eq!(Locale::Ru.to_string(), Locale::Ru.code());
        assert_eq!(Locale::ALL, [Locale::Ru, Locale::En]);
    }

    #[test]
    fn english_code_and_display() {
        assert_eq!(Locale::En.code(), "en");
        assert_eq!(Locale::En.to_string(), "en");
        assert_ne!(Locale::Ru, Locale::En);
    }

    #[test]
    fn from_code_is_case_insensitive_and_accepts_regions() {
        for code in [
            "ru",
            "RU",
            "Ru",
            "ru-ru",
            "ru-RU",
            "RU_ru",
            " ru ",
            "\tru-RU\n",
        ] {
            assert_eq!(Locale::from_code(code), Some(Locale::Ru), "code {code:?}");
        }
        for code in ["en", "EN", "En", "en-us", "en-US", "EN_us", " en-US "] {
            assert_eq!(Locale::from_code(code), Some(Locale::En), "code {code:?}");
        }
        for code in [
            "", "   ", "de", "en-GB", "ru-RU-x", "russian", "en1", "fr-FR",
        ] {
            assert_eq!(Locale::from_code(code), None, "code {code:?}");
        }
    }

    #[test]
    fn unknown_or_missing_code_falls_back_to_russian() {
        assert_eq!(Locale::from_code_or_default(None), Locale::Ru);
        assert_eq!(Locale::from_code_or_default(Some("")), Locale::Ru);
        assert_eq!(Locale::from_code_or_default(Some("unknown")), Locale::Ru);
        assert_eq!(Locale::from_code_or_default(Some("en-US")), Locale::En);
        assert_eq!(Locale::from_code_or_default(Some("ru-RU")), Locale::Ru);
    }

    #[test]
    fn from_env_matches_environment_or_falls_back_to_russian() {
        let expected = Locale::from_code_or_default(std::env::var(Locale::ENV_VAR).ok().as_deref());
        assert_eq!(Locale::from_env(), expected);
        assert!(matches!(Locale::from_env(), Locale::Ru | Locale::En));
        assert_eq!(Locale::ENV_VAR, "THREETONE_LANG");
    }

    #[test]
    fn dialogue_strings_default_to_russian_with_cyrillic() {
        let default = DialogueStrings::default();
        assert_eq!(default, DialogueStrings::RU);
        assert_eq!(default, DialogueStrings::ru());
        assert_eq!(default, DialogueStrings::for_locale(Locale::Ru));
        assert!(contains_cyrillic(default.next_button_label));
        assert!(contains_cyrillic(default.advance_hint));
        assert!(contains_cyrillic(default.choice_hint));
        assert!(!default.next_button_label.is_empty());
        assert!(!default.advance_hint.is_empty());
        assert!(!default.choice_hint.is_empty());
    }

    #[test]
    fn dialogue_strings_english_is_selectable_and_non_empty() {
        let english = DialogueStrings::for_locale(Locale::En);
        assert_eq!(english, DialogueStrings::EN);
        assert_eq!(english, DialogueStrings::en());
        assert_eq!(english.next_button_label, "Next");
        assert!(!contains_cyrillic(english.next_button_label));
        assert!(!contains_cyrillic(english.advance_hint));
        assert!(!contains_cyrillic(english.choice_hint));
        assert!(!english.advance_hint.is_empty());
        assert!(!english.choice_hint.is_empty());
        assert_ne!(english, DialogueStrings::RU);
    }

    #[test]
    fn russian_hints_mention_supported_input() {
        let ru = DialogueStrings::RU;
        for needle in ["Enter", "Пробел", "Esc", "мышь"] {
            assert!(ru.advance_hint.contains(needle), "advance hint: {needle}");
        }
        for needle in ["1-9", "мышь", "Вверх/Вниз", "Enter", "Пробел", "Esc"] {
            assert!(ru.choice_hint.contains(needle), "choice hint: {needle}");
        }
        let en = DialogueStrings::EN;
        for needle in ["Enter", "Space", "Esc", "mouse"] {
            assert!(en.advance_hint.contains(needle), "advance hint: {needle}");
        }
        for needle in ["1-9", "mouse", "Up/Down", "Enter", "Space", "Esc"] {
            assert!(en.choice_hint.contains(needle), "choice hint: {needle}");
        }
    }

    #[test]
    fn try_from_code_reports_typed_errors() {
        assert_eq!(Locale::try_from_code("  EN-us  "), Ok(Locale::En));
        assert_eq!(Locale::try_from_code(""), Err(LocaleParseError::Empty));
        assert_eq!(
            Locale::try_from_code("   \t\n  "),
            Err(LocaleParseError::Empty)
        );
        let too_long = "en-us-xxxxxxxxxxxxxxx";
        let err = Locale::try_from_code(too_long).expect_err("oversized code must fail");
        assert_eq!(
            err,
            LocaleParseError::TooLong {
                len: too_long.len(),
                max: MAX_LOCALE_CODE_LEN,
            }
        );
        let unknown = Locale::try_from_code("de-DE").expect_err("unknown code must fail");
        assert_eq!(
            unknown,
            LocaleParseError::Unknown {
                value: "de-DE".to_string(),
            }
        );
        assert!(unknown.to_string().contains("unknown locale code"));
    }

    #[test]
    fn from_str_uses_typed_locale_parse_error() {
        let parsed: Locale = "ru_RU".parse().expect("valid locale");
        assert_eq!(parsed, Locale::Ru);
        let err = "xx".parse::<Locale>().expect_err("invalid locale");
        assert_eq!(
            err,
            LocaleParseError::Unknown {
                value: "xx".to_string(),
            }
        );
        let msg = err.to_string();
        assert!(!msg.is_empty());
        // Compile-time assertion that the typed error is exposed as a trait object.
        let _: &dyn std::error::Error = &err;
    }

    #[test]
    fn from_code_rejects_oversized_input() {
        let oversized = "r".repeat(MAX_LOCALE_CODE_LEN + 1);
        assert_eq!(Locale::from_code(&oversized), None);
        assert_eq!(Locale::from_code_or_default(Some(&oversized)), Locale::Ru);
    }

    #[test]
    fn built_in_dialogue_strings_validate_and_are_within_limits() {
        DialogueStrings::RU
            .validate()
            .expect("RU strings must validate");
        DialogueStrings::EN
            .validate()
            .expect("EN strings must validate");
        for locale in Locale::ALL {
            let strings = DialogueStrings::for_locale(locale);
            strings.validate().expect("locale strings must validate");
            assert!(strings.next_button_label.len() <= MAX_DIALOGUE_UI_TEXT_LEN);
            assert!(strings.advance_hint.len() <= MAX_DIALOGUE_UI_TEXT_LEN);
            assert!(strings.choice_hint.len() <= MAX_DIALOGUE_UI_TEXT_LEN);
        }
    }

    #[test]
    fn dialogue_strings_validation_rejects_empty_too_long_and_control_chars() {
        let empty = DialogueStrings {
            next_button_label: "",
            ..DialogueStrings::EN
        };
        assert_eq!(
            empty.validate(),
            Err(DialogueStringsError::EmptyField {
                field: "next_button_label",
            })
        );

        let too_long_text = "x".repeat(MAX_DIALOGUE_UI_TEXT_LEN + 1);
        let too_long = DialogueStrings {
            advance_hint: Box::leak(too_long_text.into_boxed_str()),
            ..DialogueStrings::EN
        };
        let err = too_long.validate().expect_err("too long must fail");
        match err {
            DialogueStringsError::TooLong { field, len, max } => {
                assert_eq!(field, "advance_hint");
                assert_eq!(len, MAX_DIALOGUE_UI_TEXT_LEN + 1);
                assert_eq!(max, MAX_DIALOGUE_UI_TEXT_LEN);
            }
            other => panic!("unexpected error: {other:?}"),
        }

        let control = DialogueStrings {
            choice_hint: "ok\nbad",
            ..DialogueStrings::EN
        };
        assert_eq!(
            control.validate(),
            Err(DialogueStringsError::ControlChar {
                field: "choice_hint",
                index: 2,
                byte: b'\n',
            })
        );
        let control_msg = DialogueStringsError::ControlChar {
            field: "choice_hint",
            index: 2,
            byte: b'\n',
        }
        .to_string();
        assert!(control_msg.contains("0x0A"));
    }

    #[test]
    fn sanitize_ui_text_removes_controls_trims_and_truncates_on_char_boundary() {
        assert_eq!(sanitize_ui_text("  hello \n world\t", 64), "hello  world");
        assert_eq!(sanitize_ui_text("\u{0000}\u{0007}abc\u{007F}", 64), "abc");
        assert_eq!(sanitize_ui_text("   ", 64), "");
        assert_eq!(sanitize_ui_text("abc", 0), "");

        let cyrillic = "Привет";
        // "Пр" is 4 bytes in UTF-8; truncation must not split a char.
        assert_eq!(sanitize_ui_text(cyrillic, 5), "Пр");
        assert_eq!(sanitize_ui_text(cyrillic, 4), "Пр");
        assert_eq!(sanitize_ui_text(cyrillic, 3), "П");
        assert!(sanitize_ui_text(cyrillic, 1).is_empty());
    }

    #[test]
    fn sanitize_ui_text_is_deterministic_for_representative_inputs() {
        let inputs = [
            "",
            "  spaced  ",
            "line\nbreak\r\nand\t tab",
            "mixed Русский / English",
            "null\0bell\u{0007}del\u{007F}",
        ];
        for input in inputs {
            let a = sanitize_ui_text(input, 48);
            let b = sanitize_ui_text(input, 48);
            assert_eq!(a, b, "sanitize must be deterministic for {input:?}");
            assert!(!a.bytes().any(|byte| byte < 0x20 || byte == 0x7F));
        }
    }

    #[test]
    fn locale_codes_are_unique_and_roundtrip() {
        let mut seen = BTreeSet::new();
        for locale in Locale::ALL {
            assert!(seen.insert(locale.code().to_string()));
            let parsed = Locale::from_code(locale.code()).expect("code must parse");
            assert_eq!(parsed, locale);
            let strict = Locale::try_from_code(locale.code()).expect("strict parse must work");
            assert_eq!(strict, locale);
        }
        assert_eq!(seen.len(), Locale::ALL.len());
    }

    #[test]
    fn locale_parse_benchmark_smoke_deterministic() {
        let inputs = [
            "ru",
            "RU",
            "ru-RU",
            "en",
            "EN_us",
            " en-US ",
            "bad",
            "",
            "ru-ru-xxxxxxxxxxxxxxx",
        ];
        let mut acc: u64 = 0xcbf2_9ce4_8422_2325;
        for i in 0..2_000u64 {
            let input = inputs[(i as usize) % inputs.len()];
            let parsed = Locale::from_code(input);
            let code = parsed.map_or("-", |locale| locale.code());
            acc ^= i.wrapping_mul(0x9e37_79b1_85eb_ca87);
            acc = acc.wrapping_add(code.len() as u64);
            acc ^= code
                .bytes()
                .fold(0u64, |h, b| h.wrapping_mul(131).wrapping_add(u64::from(b)));
            acc = acc.rotate_left(5);
        }
        // Deterministic fold over stable parse outcomes.
        assert_eq!(acc, 6_597_936_592_151_764_227_u64);
    }

    #[test]
    fn plural_category_ru_integer_rules() {
        let cases = [
            (0_i64, PluralCategory::Many),
            (1, PluralCategory::One),
            (2, PluralCategory::Few),
            (4, PluralCategory::Few),
            (5, PluralCategory::Many),
            (11, PluralCategory::Many),
            (12, PluralCategory::Many),
            (14, PluralCategory::Many),
            (21, PluralCategory::One),
            (22, PluralCategory::Few),
            (25, PluralCategory::Many),
            (101, PluralCategory::One),
            (111, PluralCategory::Many),
            (-1, PluralCategory::One),
        ];
        for (count, expected) in cases {
            assert_eq!(
                plural_category(Locale::Ru, PluralCount::from(count)),
                expected,
                "ru count {count}"
            );
        }
    }

    #[test]
    fn plural_category_en_integer_rules() {
        let cases = [
            (0_i64, PluralCategory::Other),
            (1, PluralCategory::One),
            (2, PluralCategory::Other),
            (4, PluralCategory::Other),
            (5, PluralCategory::Other),
            (11, PluralCategory::Other),
            (12, PluralCategory::Other),
            (14, PluralCategory::Other),
            (21, PluralCategory::Other),
            (22, PluralCategory::Other),
            (25, PluralCategory::Other),
            (101, PluralCategory::Other),
            (111, PluralCategory::Other),
            (-1, PluralCategory::One),
        ];
        for (count, expected) in cases {
            assert_eq!(
                plural_category(Locale::En, PluralCount::from(count)),
                expected,
                "en count {count}"
            );
        }
    }

    #[test]
    fn plural_category_fractional_and_negative_zero() {
        let frac = PluralCount::from_f64(1.5).expect("finite");
        assert_eq!(plural_category(Locale::Ru, frac), PluralCategory::Other);
        assert_eq!(plural_category(Locale::En, frac), PluralCategory::Other);

        let neg_zero = PluralCount::from_f64(-0.0).expect("finite");
        assert_eq!(plural_category(Locale::Ru, neg_zero), PluralCategory::Many);
        assert_eq!(plural_category(Locale::En, neg_zero), PluralCategory::Other);

        let err = PluralCount::from_f64(f64::NAN).expect_err("nan must fail");
        assert!(matches!(
            err,
            LocaleError::NonFiniteNumber { field: "count", .. }
        ));
        let err = PluralCount::from_f64(f64::INFINITY).expect_err("inf must fail");
        assert!(matches!(
            err,
            LocaleError::NonFiniteNumber { field: "count", .. }
        ));
    }

    #[test]
    fn select_plural_ru_en_and_fallbacks() {
        let ru_forms = ["файл", "файла", "файлов"];
        assert_eq!(
            select_plural(&ru_forms, Locale::Ru, PluralCount::from(1_i64)).unwrap(),
            "файл"
        );
        assert_eq!(
            select_plural(&ru_forms, Locale::Ru, PluralCount::from(2_i64)).unwrap(),
            "файла"
        );
        assert_eq!(
            select_plural(&ru_forms, Locale::Ru, PluralCount::from(5_i64)).unwrap(),
            "файлов"
        );
        assert_eq!(
            select_plural(&ru_forms, Locale::Ru, PluralCount::from(21_i64)).unwrap(),
            "файл"
        );
        assert_eq!(
            select_plural(&ru_forms, Locale::Ru, PluralCount::from_f64(1.5).unwrap()).unwrap(),
            "файлов"
        );

        let en_forms = ["file", "files"];
        assert_eq!(
            select_plural(&en_forms, Locale::En, PluralCount::from(1_i64)).unwrap(),
            "file"
        );
        assert_eq!(
            select_plural(&en_forms, Locale::En, PluralCount::from(2_i64)).unwrap(),
            "files"
        );
        assert_eq!(
            select_plural(&en_forms, Locale::En, PluralCount::from(0_i64)).unwrap(),
            "files"
        );

        // Safe fallbacks.
        assert_eq!(
            select_plural(&["only"], Locale::Ru, PluralCount::from(5_i64)).unwrap(),
            "only"
        );
        let err =
            select_plural(&[], Locale::En, PluralCount::from(1_i64)).expect_err("empty forms");
        assert_eq!(err, LocaleError::EmptyPluralForms);
    }

    #[test]
    fn plural_index_canonical() {
        assert_eq!(plural_index(Locale::En, PluralCount::from(1_i64)), 0);
        assert_eq!(plural_index(Locale::En, PluralCount::from(2_i64)), 1);
        assert_eq!(plural_index(Locale::Ru, PluralCount::from(1_i64)), 0);
        assert_eq!(plural_index(Locale::Ru, PluralCount::from(2_i64)), 1);
        assert_eq!(plural_index(Locale::Ru, PluralCount::from(5_i64)), 2);
    }

    #[test]
    fn format_number_ru_en_and_boundaries() {
        assert_eq!(
            format_number(Locale::En, 1_234_567.5, 1).unwrap(),
            "1,234,567.5"
        );
        assert_eq!(
            format_number(Locale::Ru, 1_234_567.5, 1).unwrap(),
            "1\u{00A0}234\u{00A0}567,5"
        );
        assert_eq!(format_number(Locale::En, -0.0, 2).unwrap(), "0.00");
        assert_eq!(format_number(Locale::Ru, 0.0, 1).unwrap(), "0,0");
        assert_eq!(format_number(Locale::En, -12_345.0, 0).unwrap(), "-12,345");

        let nan = format_number(Locale::En, f64::NAN, 2).expect_err("nan");
        assert!(matches!(
            nan,
            LocaleError::NonFiniteNumber { field: "value", .. }
        ));
        let inf = format_number(Locale::Ru, f64::INFINITY, 2).expect_err("inf");
        assert!(matches!(
            inf,
            LocaleError::NonFiniteNumber { field: "value", .. }
        ));
        let dec = format_number(Locale::En, 1.0, MAX_FORMAT_DECIMALS + 1).expect_err("decimals");
        assert_eq!(
            dec,
            LocaleError::InvalidDecimals {
                decimals: MAX_FORMAT_DECIMALS + 1,
                max: MAX_FORMAT_DECIMALS,
            }
        );
    }

    #[test]
    fn format_number_is_deterministic() {
        let a = format_number(Locale::Ru, 12345.6789, 3).unwrap();
        let b = format_number(Locale::Ru, 12345.6789, 3).unwrap();
        assert_eq!(a, b);
        assert_eq!(a, "12\u{00A0}345,679");
    }

    #[test]
    fn format_date_iso_validates() {
        assert_eq!(format_date_iso(2027, 1, 2).unwrap(), "2027-01-02");
        assert_eq!(format_date_iso(2024, 2, 29).unwrap(), "2024-02-29");
        assert!(format_date_iso(2027, 2, 29).is_err());
        assert!(format_date_iso(2027, 13, 1).is_err());
        assert!(format_date_iso(2027, 0, 1).is_err());
        assert!(format_date_iso(2027, 1, 0).is_err());
        assert!(format_date_iso(10000, 1, 1).is_err());
        let err = format_date_iso(2027, 2, 30).expect_err("invalid date");
        assert_eq!(
            err,
            LocaleError::InvalidDate {
                year: 2027,
                month: 2,
                day: 30
            }
        );
    }

    #[test]
    fn format_duration_ru_en() {
        assert_eq!(format_duration(Locale::Ru, 0).unwrap(), "0 с");
        assert_eq!(format_duration(Locale::En, 0).unwrap(), "0 s");
        assert_eq!(format_duration(Locale::Ru, 125).unwrap(), "2 мин 5 с");
        assert_eq!(format_duration(Locale::En, 125).unwrap(), "2 min 5 s");
        assert_eq!(format_duration(Locale::Ru, 3661).unwrap(), "1 ч 1 мин 1 с");
        assert_eq!(format_duration(Locale::En, 7200).unwrap(), "2 h");
        let err = format_duration(Locale::En, MAX_DURATION_SECONDS + 1).expect_err("range");
        assert!(matches!(err, LocaleError::DurationOutOfRange { .. }));
    }

    #[test]
    fn pseudo_localize_preserves_placeholders_and_is_deterministic() {
        let input = "Hello {name}, you have {0} <b>new</b> items!";
        let a = pseudo_localize(input, PseudoLocaleMode::Accented).unwrap();
        let b = pseudo_localize(input, PseudoLocaleMode::Accented).unwrap();
        assert_eq!(a, b);
        assert!(a.contains("{name}"));
        assert!(a.contains("{0}"));
        assert!(a.contains("<b>"));
        assert!(a.contains("</b>"));
        assert!(!a.contains("Hello")); // letters replaced
        assert!(a.contains('!')); // punctuation preserved

        let bracketed = pseudo_localize(input, PseudoLocaleMode::Bracketed).unwrap();
        assert!(bracketed.starts_with("[!"));
        assert!(bracketed.ends_with("!]"));
        assert!(bracketed.contains("{name}"));
        assert!(bracketed.contains("{0}"));
        assert!(bracketed.contains("<b>new</b>"));
    }

    #[test]
    fn pseudo_localize_empty_and_long() {
        assert_eq!(pseudo_localize("", PseudoLocaleMode::Accented).unwrap(), "");
        assert_eq!(
            pseudo_localize("", PseudoLocaleMode::Bracketed).unwrap(),
            ""
        );
        let long = "a".repeat(MAX_LOCALE_TEXT_LEN + 1);
        let err = pseudo_localize(&long, PseudoLocaleMode::Accented).expect_err("too long");
        assert!(matches!(err, LocaleError::TooLong { field: "text", .. }));
    }

    #[test]
    fn ui_width_helpers_ascii_cyrillic_and_long() {
        assert_eq!(display_units("hello"), 5);
        assert_eq!(display_units("Привет"), 6);
        assert!(fits_ui_width("hello", 5));
        assert!(!fits_ui_width("hello", 4));
        assert!(text_fits("Привет", 6));
        assert!(!text_fits("Привет", 5));

        assert_eq!(overflow_ratio("hello", 10).unwrap(), 0.5);
        assert_eq!(overflow_ratio("", 10).unwrap(), 0.0);
        let err = overflow_ratio("hello", 0).expect_err("zero width");
        assert!(matches!(
            err,
            LocaleError::InvalidWidth {
                field: "max_units",
                value: 0
            }
        ));

        assert_eq!(truncate_with_ellipsis("hello", 5), "hello");
        assert_eq!(truncate_with_ellipsis("hello world", 8), "hello...");
        assert_eq!(truncate_with_ellipsis("Привет мир", 7), "Прив...");
        assert_eq!(truncate_with_ellipsis("hello", 2), "..");
        assert_eq!(truncate_with_ellipsis("hello", 0), "");
    }

    #[test]
    fn locale_error_display_is_stable_and_non_empty() {
        let errors = [
            LocaleError::EmptyInput { field: "text" },
            LocaleError::TooLong {
                field: "text",
                len: 5,
                max: 4,
            },
            LocaleError::NonFiniteNumber {
                field: "value",
                value: f64::NAN,
            },
            LocaleError::InvalidDecimals {
                decimals: 99,
                max: 12,
            },
            LocaleError::InvalidDate {
                year: 2027,
                month: 2,
                day: 30,
            },
            LocaleError::DurationOutOfRange {
                seconds: 999,
                max: 10,
            },
            LocaleError::EmptyPluralForms,
            LocaleError::InvalidWidth {
                field: "max_units",
                value: 0,
            },
        ];
        for err in errors {
            let msg = err.to_string();
            assert!(!msg.is_empty(), "{err:?}");
            let obj: &dyn std::error::Error = &err;
            assert!(!obj.to_string().is_empty());
        }
    }

    fn new_catalog(name: &str) -> StringCatalog {
        let result = StringCatalog::new(name);
        assert!(result.is_ok(), "catalog creation failed: {result:?}");
        match result {
            Ok(catalog) => catalog,
            Err(_) => StringCatalog {
                name: String::new(),
                locales: BTreeSet::new(),
                entries: BTreeMap::new(),
            },
        }
    }

    fn with_locales_catalog(name: &str, locales: &[Locale]) -> StringCatalog {
        let result = StringCatalog::with_locales(name, locales);
        assert!(result.is_ok(), "catalog creation failed: {result:?}");
        match result {
            Ok(catalog) => catalog,
            Err(_) => StringCatalog {
                name: String::new(),
                locales: BTreeSet::new(),
                entries: BTreeMap::new(),
            },
        }
    }

    fn set_ok(catalog: &mut StringCatalog, key: &str, locale: Locale, text: &str) {
        let result = catalog.set(key, locale, text);
        assert!(
            result.is_ok(),
            "set({key:?}, {locale}, {text:?}) failed: {result:?}"
        );
    }

    fn sample_catalog() -> StringCatalog {
        let mut catalog = new_catalog("ui");
        set_ok(&mut catalog, "menu.file", Locale::Ru, "Файл");
        set_ok(&mut catalog, "menu.file", Locale::En, "File");
        set_ok(&mut catalog, "menu.quit", Locale::Ru, "Выход");
        set_ok(&mut catalog, "menu.quit", Locale::En, "Quit");
        catalog
    }

    fn pseudo_ok(catalog: &StringCatalog, mode: PseudoLocaleMode) -> StringCatalog {
        let result = catalog.pseudo_catalog(mode);
        assert!(result.is_ok(), "pseudo_catalog failed: {result:?}");
        match result {
            Ok(pseudo) => pseudo,
            Err(_) => StringCatalog {
                name: String::new(),
                locales: BTreeSet::new(),
                entries: BTreeMap::new(),
            },
        }
    }

    fn width_report_ok(
        catalog: &StringCatalog,
        locale: Locale,
        limits: &BTreeMap<String, usize>,
        default_max_units: usize,
    ) -> UiWidthReport {
        let result = catalog.check_ui_widths(locale, limits, default_max_units);
        assert!(result.is_ok(), "check_ui_widths failed: {result:?}");
        result.unwrap_or_default()
    }

    fn merge_ok(target: &mut StringCatalog, other: &StringCatalog, overwrite: bool) -> MergeReport {
        let result = target.merge_from(other, overwrite);
        assert!(result.is_ok(), "merge failed: {result:?}");
        result.unwrap_or_default()
    }

    fn ogon_text(catalog: &StringCatalog) -> String {
        let result = catalog.to_ogon_string();
        assert!(result.is_ok(), "to_ogon_string failed: {result:?}");
        result.unwrap_or_default()
    }

    fn fresh_catalog_document() -> OgonDocument {
        let result = sample_catalog().to_ogon_document();
        assert!(result.is_ok(), "to_ogon_document failed: {result:?}");
        match result {
            Ok(document) => document,
            Err(_) => OgonDocument::new(),
        }
    }

    fn catalog_from_ogon_text(text: &str) -> StringCatalog {
        let result = StringCatalog::from_ogon_string(text);
        assert!(result.is_ok(), "from_ogon_string failed: {result:?}");
        match result {
            Ok(catalog) => catalog,
            Err(_) => StringCatalog {
                name: String::new(),
                locales: BTreeSet::new(),
                entries: BTreeMap::new(),
            },
        }
    }

    #[test]
    fn string_catalog_set_get_remove_and_keys() {
        let mut catalog = new_catalog("ui");
        assert!(catalog.is_empty());
        assert_eq!(catalog.name(), "ui");
        assert_eq!(catalog.id(), "ui");
        assert_eq!(catalog.locales().len(), 2);
        assert!(catalog.contains_locale(Locale::Ru));
        assert!(catalog.contains_locale(Locale::En));

        set_ok(&mut catalog, "menu.file", Locale::Ru, "Файл");
        set_ok(&mut catalog, "menu.file", Locale::En, "File");
        set_ok(&mut catalog, "menu.quit", Locale::Ru, "Выход");
        assert_eq!(catalog.len(), 2);
        assert_eq!(catalog.get("menu.file", Locale::Ru), Some("Файл"));
        assert_eq!(catalog.get("menu.file", Locale::En), Some("File"));
        assert_eq!(catalog.get("menu.quit", Locale::En), None);
        assert_eq!(catalog.get("missing", Locale::Ru), None);
        assert_eq!(
            catalog.keys().collect::<Vec<_>>(),
            vec!["menu.file", "menu.quit"]
        );
        assert_eq!(catalog.entries().len(), 2);

        set_ok(&mut catalog, "menu.file", Locale::Ru, "Файлы");
        assert_eq!(catalog.get("menu.file", Locale::Ru), Some("Файлы"));
        assert_eq!(
            catalog.remove("menu.file", Locale::Ru),
            Some("Файлы".to_owned())
        );
        assert_eq!(catalog.get("menu.file", Locale::Ru), None);
        assert_eq!(catalog.get("menu.file", Locale::En), Some("File"));
        assert!(catalog.remove("menu.file", Locale::Ru).is_none());
        assert_eq!(
            catalog.remove("menu.file", Locale::En),
            Some("File".to_owned())
        );
        assert_eq!(catalog.keys().collect::<Vec<_>>(), vec!["menu.quit"]);
        assert_eq!(
            catalog.remove_key("menu.quit").map(|map| map.len()),
            Some(1)
        );
        assert!(catalog.is_empty());
        assert_eq!(catalog.remove_key("menu.quit"), None);
        assert_eq!(catalog.validate(), Ok(()));
    }

    #[test]
    fn string_catalog_validates_names_and_locales() {
        assert!(matches!(
            StringCatalog::new(""),
            Err(LocaleError::EmptyInput {
                field: "catalog_name"
            })
        ));
        let long_name = "n".repeat(MAX_CATALOG_NAME_BYTES + 1);
        assert!(matches!(
            StringCatalog::new(long_name),
            Err(LocaleError::TooLong {
                field: "catalog_name",
                ..
            })
        ));
        assert!(matches!(
            StringCatalog::new("bad\nname"),
            Err(LocaleError::InvalidCatalogName { byte: 0x0A, .. })
        ));
        assert!(matches!(
            StringCatalog::with_locales("ui", &[]),
            Err(LocaleError::EmptyInput { field: "locales" })
        ));
        assert!(matches!(
            StringCatalog::with_locales("ui", &[Locale::Ru, Locale::Ru]),
            Err(LocaleError::DuplicateCatalogLocale { locale: Locale::Ru })
        ));
        let too_many = vec![Locale::Ru; MAX_CATALOG_LOCALES + 1];
        assert!(matches!(
            StringCatalog::with_locales("ui", &too_many),
            Err(LocaleError::LimitExceeded {
                field: "locales",
                ..
            })
        ));

        let mut ru_only = with_locales_catalog("ru", &[Locale::Ru]);
        assert!(matches!(
            ru_only.set("key", Locale::En, "text"),
            Err(LocaleError::LocaleNotInCatalog { locale: Locale::En })
        ));
        assert!(ru_only.is_empty());
    }

    #[test]
    fn string_catalog_validates_keys_texts_and_limits() {
        let mut catalog = new_catalog("ui");
        for invalid in ["", "bad key", "a/b", "ключ", "a\tb", "a:b"] {
            let result = catalog.set(invalid, Locale::Ru, "ok");
            if invalid.is_empty() {
                assert_eq!(result, Err(LocaleError::EmptyInput { field: "key" }));
            } else {
                assert!(matches!(result, Err(LocaleError::InvalidCatalogKey { .. })));
            }
        }
        let long_key = "k".repeat(MAX_CATALOG_KEY_BYTES + 1);
        assert!(matches!(
            catalog.set(&long_key, Locale::Ru, "ok"),
            Err(LocaleError::TooLong { field: "key", .. })
        ));
        let max_key = "k".repeat(MAX_CATALOG_KEY_BYTES);
        set_ok(&mut catalog, &max_key, Locale::Ru, "ok");
        set_ok(&mut catalog, "a.Z_0-9", Locale::Ru, "ok");
        assert_eq!(catalog.get("a.Z_0-9", Locale::Ru), Some("ok"));

        assert_eq!(
            catalog.set("empty", Locale::Ru, ""),
            Err(LocaleError::EmptyInput { field: "text" })
        );
        let long_text = "t".repeat(MAX_CATALOG_TEXT_BYTES + 1);
        assert!(matches!(
            catalog.set("long", Locale::Ru, &long_text),
            Err(LocaleError::TooLong { field: "text", .. })
        ));
        for bad in ["line\nbreak", "nul\0byte", "del\u{007F}byte"] {
            assert!(matches!(
                catalog.set("control", Locale::Ru, bad),
                Err(LocaleError::InvalidCatalogText {
                    locale: Locale::Ru,
                    ..
                })
            ));
        }
        let max_text = "t".repeat(MAX_CATALOG_TEXT_BYTES);
        set_ok(&mut catalog, "max", Locale::Ru, &max_text);
        assert_eq!(catalog.get("max", Locale::Ru), Some(max_text.as_str()));
        set_ok(&mut catalog, "cyrillic", Locale::Ru, "Привет, ёжик! {n}");
        assert_eq!(
            catalog.get("cyrillic", Locale::Ru),
            Some("Привет, ёжик! {n}")
        );

        let mut full = new_catalog("full");
        let mut entries = BTreeMap::new();
        for index in 0..MAX_CATALOG_ENTRIES {
            let mut translations = BTreeMap::new();
            translations.insert(Locale::Ru, "x".to_owned());
            entries.insert(format!("key{index}"), translations);
        }
        full.entries = entries;
        assert!(matches!(
            full.set("extra", Locale::Ru, "x"),
            Err(LocaleError::LimitExceeded {
                field: "entries",
                ..
            })
        ));
        assert_eq!(full.len(), MAX_CATALOG_ENTRIES);
        set_ok(&mut full, "key0", Locale::Ru, "updated");
        assert_eq!(full.get("key0", Locale::Ru), Some("updated"));
    }

    #[test]
    fn string_catalog_missing_and_extra_keys() {
        let mut catalog = new_catalog("ui");
        set_ok(&mut catalog, "both", Locale::Ru, "Оба");
        set_ok(&mut catalog, "both", Locale::En, "Both");
        set_ok(&mut catalog, "ru_only", Locale::Ru, "Только РУ");
        set_ok(&mut catalog, "en_only", Locale::En, "Only EN");

        assert_eq!(catalog.missing_keys(Locale::En), vec!["ru_only"]);
        assert_eq!(catalog.missing_keys(Locale::Ru), vec!["en_only"]);
        assert!(catalog
            .missing_keys(Locale::Ru)
            .iter()
            .all(|key| key != "both"));
        assert_eq!(catalog.extra_keys(Locale::En), vec!["en_only"]);
        assert!(catalog.extra_keys(Locale::Ru).is_empty());
        assert_eq!(
            catalog.extra_keys_against(Locale::Ru, Locale::En),
            vec!["ru_only"]
        );
        assert_eq!(catalog.extra_keys_any(), vec!["en_only"]);

        let mut complete = new_catalog("complete");
        set_ok(&mut complete, "a", Locale::Ru, "А");
        set_ok(&mut complete, "a", Locale::En, "A");
        assert!(complete.missing_keys(Locale::Ru).is_empty());
        assert!(complete.missing_keys(Locale::En).is_empty());
        assert!(complete.extra_keys_any().is_empty());
    }

    #[test]
    fn string_catalog_pseudo_catalog_preserves_placeholders_and_is_deterministic() {
        let mut catalog = new_catalog("ui");
        set_ok(&mut catalog, "greeting", Locale::Ru, "Привет, {name}!");
        set_ok(
            &mut catalog,
            "greeting",
            Locale::En,
            "Hello {name}, you have {0} <b>new</b> items!",
        );

        let accented_a = pseudo_ok(&catalog, PseudoLocaleMode::Accented);
        let accented_b = pseudo_ok(&catalog, PseudoLocaleMode::Accented);
        assert_eq!(accented_a, accented_b);
        assert_eq!(accented_a.name(), "ui");
        assert_eq!(accented_a.locales(), catalog.locales());
        assert_eq!(
            accented_a.get("greeting", Locale::Ru),
            Some("Привет, {name}!")
        );
        let en_pseudo = accented_a.get("greeting", Locale::En);
        assert!(en_pseudo.is_some());
        if let Some(text) = en_pseudo {
            assert!(text.contains("{name}"));
            assert!(text.contains("{0}"));
            assert!(text.contains("<b>"));
            assert!(text.contains("</b>"));
            assert!(!text.contains("Hello"));
        }

        let bracketed = pseudo_ok(&catalog, PseudoLocaleMode::Bracketed);
        let bracketed_en = bracketed.get("greeting", Locale::En);
        assert!(bracketed_en.is_some());
        if let Some(text) = bracketed_en {
            assert!(text.starts_with("[!"));
            assert!(text.ends_with("!]"));
            assert!(text.contains("{name}"));
            assert!(text.contains("{0}"));
            assert!(text.contains("<b>new</b>"));
        }
        assert_eq!(
            catalog.get("greeting", Locale::En),
            Some("Hello {name}, you have {0} <b>new</b> items!")
        );

        let mut huge = new_catalog("huge");
        set_ok(
            &mut huge,
            "expanded",
            Locale::En,
            &"a".repeat(MAX_CATALOG_TEXT_BYTES),
        );
        assert!(matches!(
            huge.pseudo_catalog(PseudoLocaleMode::Accented),
            Err(LocaleError::TooLong { field: "text", .. })
        ));
    }

    #[test]
    fn string_catalog_check_ui_widths_ru_en_and_overflow() {
        let mut catalog = new_catalog("ui");
        set_ok(&mut catalog, "short", Locale::Ru, "Ок");
        set_ok(&mut catalog, "short", Locale::En, "OK");
        set_ok(&mut catalog, "long", Locale::Ru, "Очень длинная строка");
        set_ok(&mut catalog, "long", Locale::En, "A very long label");

        let mut limits = BTreeMap::new();
        limits.insert("long".to_owned(), 12);
        let ru = width_report_ok(&catalog, Locale::Ru, &limits, 8);
        assert_eq!(ru.checks.len(), 2);
        assert_eq!(ru.overflow_count, 1);
        assert!(!ru.fits_all());
        assert_eq!(ru.overflows().count(), 1);
        assert_eq!(
            ru.checks.first().map(|check| check.key.as_str()),
            Some("long")
        );
        if let Some(long) = ru.checks.first() {
            assert_eq!(long.locale, Locale::Ru);
            assert_eq!(long.used_units, 20);
            assert_eq!(long.max_units, 12);
            assert!(!long.fits);
            assert!(long.overflowed());
            assert!((long.ratio - (20.0_f32 / 12.0_f32)).abs() < 1e-6);
        }
        assert!((ru.max_ratio - (20.0_f32 / 12.0_f32)).abs() < 1e-6);

        let en = width_report_ok(&catalog, Locale::En, &limits, 8);
        assert_eq!(en.overflow_count, 1);
        if let Some(long) = en.checks.first() {
            assert_eq!(long.locale, Locale::En);
            assert_eq!(long.used_units, 17);
            assert_eq!(long.max_units, 12);
            assert!(!long.fits);
            assert!((long.ratio - (17.0_f32 / 12.0_f32)).abs() < 1e-6);
        }
        if let Some(short) = en.checks.get(1) {
            assert_eq!(short.key, "short");
            assert!(short.fits);
            assert!(!short.overflowed());
            assert_eq!(short.ratio, 0.25);
        }

        let wide = width_report_ok(&catalog, Locale::En, &BTreeMap::new(), 32);
        assert!(wide.fits_all());
        assert_eq!(wide.overflow_count, 0);
        assert_eq!(wide.overflows().count(), 0);
        assert_eq!(wide.checks.len(), 2);

        assert!(matches!(
            catalog.check_ui_widths(Locale::En, &limits, 0),
            Err(LocaleError::InvalidWidth {
                field: "max_units",
                value: 0
            })
        ));
        let mut bad_limits = BTreeMap::new();
        bad_limits.insert("short".to_owned(), MAX_UI_WIDTH_UNITS + 1);
        assert!(matches!(
            catalog.check_ui_widths(Locale::En, &bad_limits, 8),
            Err(LocaleError::InvalidWidth {
                field: "max_units_by_key",
                ..
            })
        ));

        let ru_only = with_locales_catalog("ru", &[Locale::Ru]);
        assert!(matches!(
            ru_only.check_ui_widths_global(Locale::En, 8),
            Err(LocaleError::LocaleNotInCatalog { locale: Locale::En })
        ));
        let empty = new_catalog("empty");
        let empty_report = width_report_ok(&empty, Locale::Ru, &BTreeMap::new(), 8);
        assert!(empty_report.fits_all());
        assert_eq!(empty_report.checks.len(), 0);
        assert_eq!(empty_report.max_ratio, 0.0);
    }

    #[test]
    fn string_catalog_merge_overwrite_false_and_true() {
        let mut base = new_catalog("base");
        set_ok(&mut base, "a", Locale::Ru, "А");
        set_ok(&mut base, "a", Locale::En, "A");
        set_ok(&mut base, "b", Locale::Ru, "Б");
        set_ok(&mut base, "b", Locale::En, "B");

        let mut other = new_catalog("other");
        set_ok(&mut other, "a", Locale::Ru, "А2");
        set_ok(&mut other, "a", Locale::En, "A");
        set_ok(&mut other, "b", Locale::Ru, "Б");
        set_ok(&mut other, "b", Locale::En, "B2");
        set_ok(&mut other, "c", Locale::Ru, "Ц");
        set_ok(&mut other, "c", Locale::En, "C");
        set_ok(&mut other, "d", Locale::En, "D");

        let mut merged = base.clone();
        let report = merge_ok(&mut merged, &other, false);
        assert_eq!(
            report,
            MergeReport {
                added: 3,
                updated: 0,
                skipped: 4
            }
        );
        assert_eq!(merged.name(), "base");
        assert_eq!(merged.get("a", Locale::Ru), Some("А"));
        assert_eq!(merged.get("b", Locale::En), Some("B"));
        assert_eq!(merged.get("c", Locale::Ru), Some("Ц"));
        assert_eq!(merged.get("c", Locale::En), Some("C"));
        assert_eq!(merged.get("d", Locale::En), Some("D"));
        assert_eq!(merged.get("d", Locale::Ru), None);

        let mut overwritten = base.clone();
        let report = merge_ok(&mut overwritten, &other, true);
        assert_eq!(
            report,
            MergeReport {
                added: 3,
                updated: 2,
                skipped: 2
            }
        );
        assert_eq!(overwritten.get("a", Locale::Ru), Some("А2"));
        assert_eq!(overwritten.get("a", Locale::En), Some("A"));
        assert_eq!(overwritten.get("b", Locale::Ru), Some("Б"));
        assert_eq!(overwritten.get("b", Locale::En), Some("B2"));
        assert_eq!(overwritten.get("c", Locale::Ru), Some("Ц"));
        assert_eq!(overwritten.get("d", Locale::En), Some("D"));

        let mut ru_catalog = with_locales_catalog("ru", &[Locale::Ru]);
        set_ok(&mut ru_catalog, "x", Locale::Ru, "Икс");
        let mut en_catalog = with_locales_catalog("en", &[Locale::En]);
        set_ok(&mut en_catalog, "x", Locale::En, "X");
        set_ok(&mut en_catalog, "y", Locale::En, "Y");
        let locale_report = merge_ok(&mut ru_catalog, &en_catalog, false);
        assert_eq!(
            locale_report,
            MergeReport {
                added: 2,
                updated: 0,
                skipped: 0
            }
        );
        assert!(ru_catalog.contains_locale(Locale::En));
        assert_eq!(ru_catalog.get("x", Locale::En), Some("X"));
        assert_eq!(ru_catalog.get("y", Locale::En), Some("Y"));
        assert_eq!(ru_catalog.name(), "ru");

        let mut invalid = new_catalog("bad");
        invalid.entries.insert("broken".to_owned(), BTreeMap::new());
        let before = ru_catalog.clone();
        assert!(matches!(
            ru_catalog.merge_from(&invalid, true),
            Err(LocaleError::InvalidCatalogEntry { .. })
        ));
        assert_eq!(ru_catalog, before);
    }

    #[test]
    fn string_catalog_ogon_round_trip_and_canonical() {
        let catalog = sample_catalog();
        let text = ogon_text(&catalog);
        assert!(text.starts_with(
            "#!ogon version 1.0\n#!format \"3tone.locale.catalog\"\n#!schema \"1\"\n"
        ));
        assert!(text.contains("@LocaleCatalog catalog "));
        let restored = catalog_from_ogon_text(&text);
        assert_eq!(restored, catalog);
        assert_eq!(
            restored.to_ogon_string().ok().as_deref(),
            Some(text.as_str())
        );
        assert_eq!(restored.name(), "ui");
        assert_eq!(restored.get("menu.file", Locale::Ru), Some("Файл"));
        assert_eq!(restored.get("menu.file", Locale::En), Some("File"));
        assert_eq!(restored.get("menu.quit", Locale::Ru), Some("Выход"));
        assert_eq!(restored.get("menu.quit", Locale::En), Some("Quit"));

        let noncanonical = "#!ogon version 1.0\n#!schema \"1\"\n#!format \"3tone.locale.catalog\"\n// caption\n@LocaleCatalog catalog (name=\"ui\", locales=[\"en\", \"ru\"], entries={\"menu.quit\"={en=\"Quit\", ru=\"Выход\"}, \"menu.file\"={ru=\"Файл\", en=\"File\"}})\n";
        let normalized = catalog_from_ogon_text(noncanonical);
        assert_eq!(normalized, catalog);
        assert_eq!(
            normalized.to_ogon_string().ok().as_deref(),
            Some(text.as_str())
        );

        let empty = new_catalog("empty");
        let empty_text = ogon_text(&empty);
        assert_eq!(catalog_from_ogon_text(&empty_text), empty);
    }

    #[test]
    fn string_catalog_ogon_rejects_json_broken_and_invalid_metadata() {
        for json in ["{\"name\":\"ui\"}", "  {\"a\":1}", "[1, 2]"] {
            assert_eq!(
                StringCatalog::from_ogon_string(json),
                Err(LocaleError::JsonNotAllowed)
            );
        }
        for empty in ["", "   \n\t "] {
            assert!(matches!(
                StringCatalog::from_ogon_string(empty),
                Err(LocaleError::InvalidOgon(_))
            ));
        }
        assert!(matches!(
            StringCatalog::from_ogon_string("@LocaleCatalog catalog ("),
            Err(LocaleError::Ogon(_))
        ));
        let oversized = "x".repeat(MAX_CATALOG_OGON_BYTES + 1);
        assert!(matches!(
            StringCatalog::from_ogon_string(&oversized),
            Err(LocaleError::TooLong { field: "ogon", .. })
        ));

        let valid = ogon_text(&sample_catalog());
        let wrong_format = valid.replace("3tone.locale.catalog", "3tone.other");
        assert_eq!(
            StringCatalog::from_ogon_string(&wrong_format)
                .err()
                .map(|error| matches!(
                    error,
                    LocaleError::UnsupportedOgonFormat { ref format }
                        if format == "3tone.other"
                )),
            Some(true)
        );
        let wrong_schema = valid.replace("#!schema \"1\"", "#!schema \"2\"");
        assert_eq!(
            StringCatalog::from_ogon_string(&wrong_schema)
                .err()
                .map(|error| matches!(
                    error,
                    LocaleError::UnsupportedOgonSchema { ref schema } if schema == "2"
                )),
            Some(true)
        );
        let missing_format = valid.replace("#!format \"3tone.locale.catalog\"\n", "");
        assert!(matches!(
            StringCatalog::from_ogon_string(&missing_format),
            Err(LocaleError::InvalidOgon(_))
        ));
        let missing_schema = valid.replace("#!schema \"1\"\n", "");
        assert!(matches!(
            StringCatalog::from_ogon_string(&missing_schema),
            Err(LocaleError::InvalidOgon(_))
        ));
        let extra_metadata = format!("{valid}#!extra \"value\"\n");
        assert!(matches!(
            StringCatalog::from_ogon_string(&extra_metadata),
            Err(LocaleError::InvalidOgon(_))
        ));
        let author = format!("{valid}#!author \"me\"\n");
        assert!(matches!(
            StringCatalog::from_ogon_string(&author),
            Err(LocaleError::InvalidOgon(_))
        ));
        let include = format!("{valid}@include \"sub.ogon\"\n");
        assert!(matches!(
            StringCatalog::from_ogon_string(&include),
            Err(LocaleError::Ogon(OgonError::IncludeNotAllowed { .. }))
        ));
        let extra_node = format!("{valid}@Extra extra\n");
        assert!(matches!(
            StringCatalog::from_ogon_string(&extra_node),
            Err(LocaleError::InvalidOgon(_))
        ));
        let node_line = valid
            .lines()
            .find(|line| line.starts_with('@'))
            .unwrap_or_default();
        assert!(!node_line.is_empty());
        let duplicate = format!("{valid}{node_line}\n");
        assert!(matches!(
            StringCatalog::from_ogon_string(&duplicate),
            Err(LocaleError::Ogon(OgonError::DuplicateNode { .. }))
        ));
    }

    #[test]
    fn string_catalog_ogon_rejects_invalid_metadata_and_graph_content() {
        let mut doc = fresh_catalog_document();
        doc.metadata.version = None;
        assert!(matches!(
            StringCatalog::from_ogon_document(&doc),
            Err(LocaleError::InvalidOgon(_))
        ));
        let mut doc = fresh_catalog_document();
        doc.metadata.description = Some("extra".to_owned());
        assert!(matches!(
            StringCatalog::from_ogon_document(&doc),
            Err(LocaleError::InvalidOgon(_))
        ));
        let mut doc = fresh_catalog_document();
        doc.metadata
            .custom
            .insert("extra".to_owned(), "value".to_owned());
        assert!(matches!(
            StringCatalog::from_ogon_document(&doc),
            Err(LocaleError::InvalidOgon(_))
        ));
        let mut doc = fresh_catalog_document();
        doc.schemas.nodes.insert(
            "Extra".to_owned(),
            crate::ogon::OgonNodeSchema {
                type_name: "Extra".to_owned(),
                attributes: Vec::new(),
            },
        );
        assert!(matches!(
            StringCatalog::from_ogon_document(&doc),
            Err(LocaleError::InvalidOgon(_))
        ));
        let mut doc = fresh_catalog_document();
        doc.graph
            .edges
            .push(crate::ogon::OgonEdge::directed("e", Vec::new(), Vec::new()));
        assert!(matches!(
            StringCatalog::from_ogon_document(&doc),
            Err(LocaleError::InvalidOgon(_))
        ));
        let mut doc = fresh_catalog_document();
        doc.graph
            .data_blocks
            .insert("extra".to_owned(), OgonValue::Object(BTreeMap::new()));
        assert!(matches!(
            StringCatalog::from_ogon_document(&doc),
            Err(LocaleError::InvalidOgon(_))
        ));
        let mut doc = fresh_catalog_document();
        doc.graph.tables.insert(
            "t".to_owned(),
            crate::ogon::OgonTable {
                name: "t".to_owned(),
                columns: vec!["c".to_owned()],
                rows: vec![vec![OgonValue::String("v".to_owned())]],
            },
        );
        assert!(matches!(
            StringCatalog::from_ogon_document(&doc),
            Err(LocaleError::InvalidOgon(_))
        ));
        let mut doc = fresh_catalog_document();
        doc.graph.templates.insert(
            "t".to_owned(),
            crate::ogon::OgonTemplate {
                name: "t".to_owned(),
                params: Vec::new(),
                body: String::new(),
            },
        );
        assert!(matches!(
            StringCatalog::from_ogon_document(&doc),
            Err(LocaleError::InvalidOgon(_))
        ));
    }

    #[test]
    fn string_catalog_ogon_rejects_invalid_node_shape() {
        let mut doc = fresh_catalog_document();
        if let Some(node) = doc.graph.nodes.first_mut() {
            node.type_name = "Other".to_owned();
        }
        assert!(matches!(
            StringCatalog::from_ogon_document(&doc),
            Err(LocaleError::InvalidOgon(_))
        ));
        let mut doc = fresh_catalog_document();
        if let Some(node) = doc.graph.nodes.first_mut() {
            node.id = "other".to_owned();
        }
        assert!(matches!(
            StringCatalog::from_ogon_document(&doc),
            Err(LocaleError::InvalidOgon(_))
        ));
        let mut doc = fresh_catalog_document();
        if let Some(node) = doc.graph.nodes.first_mut() {
            node.tags.push("tag".to_owned());
        }
        assert!(matches!(
            StringCatalog::from_ogon_document(&doc),
            Err(LocaleError::InvalidOgon(_))
        ));
        let mut doc = fresh_catalog_document();
        if let Some(node) = doc.graph.nodes.first_mut() {
            node.attributes.insert("extra".to_owned(), OgonValue::Null);
        }
        assert!(matches!(
            StringCatalog::from_ogon_document(&doc),
            Err(LocaleError::InvalidOgon(_))
        ));
        let mut doc = fresh_catalog_document();
        if let Some(node) = doc.graph.nodes.first_mut() {
            node.attributes.remove("name");
        }
        assert!(matches!(
            StringCatalog::from_ogon_document(&doc),
            Err(LocaleError::InvalidOgon(_))
        ));
    }

    #[test]
    #[allow(clippy::too_many_lines)] // Large deterministic test scenario preserves ordered setup/rejection checks.
    fn string_catalog_ogon_rejects_invalid_locales_entries_and_values() {
        let mut doc = fresh_catalog_document();
        if let Some(node) = doc.graph.nodes.first_mut() {
            node.attributes
                .insert("locales".to_owned(), OgonValue::String("ru".to_owned()));
        }
        assert!(matches!(
            StringCatalog::from_ogon_document(&doc),
            Err(LocaleError::InvalidOgon(_))
        ));
        let mut doc = fresh_catalog_document();
        if let Some(node) = doc.graph.nodes.first_mut() {
            node.attributes
                .insert("locales".to_owned(), OgonValue::Array(Vec::new()));
        }
        assert!(matches!(
            StringCatalog::from_ogon_document(&doc),
            Err(LocaleError::EmptyInput { field: "locales" })
        ));
        let mut doc = fresh_catalog_document();
        if let Some(node) = doc.graph.nodes.first_mut() {
            node.attributes.insert(
                "locales".to_owned(),
                OgonValue::Array(vec![OgonValue::String("de".to_owned())]),
            );
        }
        assert_eq!(
            StringCatalog::from_ogon_document(&doc)
                .err()
                .map(|error| matches!(
                    error,
                    LocaleError::UnknownLocale { ref code } if code == "de"
                )),
            Some(true)
        );
        let mut doc = fresh_catalog_document();
        if let Some(node) = doc.graph.nodes.first_mut() {
            node.attributes.insert(
                "locales".to_owned(),
                OgonValue::Array(vec![
                    OgonValue::String("ru".to_owned()),
                    OgonValue::String("RU".to_owned()),
                ]),
            );
        }
        assert!(matches!(
            StringCatalog::from_ogon_document(&doc),
            Err(LocaleError::DuplicateCatalogLocale { locale: Locale::Ru })
        ));

        let mut doc = fresh_catalog_document();
        if let Some(node) = doc.graph.nodes.first_mut() {
            node.attributes
                .insert("entries".to_owned(), OgonValue::String("bad".to_owned()));
        }
        assert!(matches!(
            StringCatalog::from_ogon_document(&doc),
            Err(LocaleError::InvalidOgon(_))
        ));
        let mut doc = fresh_catalog_document();
        if let Some(node) = doc.graph.nodes.first_mut() {
            let mut entries = BTreeMap::new();
            entries.insert("key".to_owned(), OgonValue::String("bad".to_owned()));
            node.attributes
                .insert("entries".to_owned(), OgonValue::Object(entries));
        }
        assert!(matches!(
            StringCatalog::from_ogon_document(&doc),
            Err(LocaleError::InvalidOgon(_))
        ));

        let mut doc = fresh_catalog_document();
        if let Some(node) = doc.graph.nodes.first_mut() {
            let mut entries = BTreeMap::new();
            entries.insert("key".to_owned(), OgonValue::Object(BTreeMap::new()));
            node.attributes
                .insert("entries".to_owned(), OgonValue::Object(entries));
        }
        assert!(matches!(
            StringCatalog::from_ogon_document(&doc),
            Err(LocaleError::InvalidCatalogEntry { .. })
        ));

        let mut doc = fresh_catalog_document();
        if let Some(node) = doc.graph.nodes.first_mut() {
            node.attributes.insert(
                "entries".to_owned(),
                OgonValue::Object(BTreeMap::from([(
                    "key".to_owned(),
                    OgonValue::Object(BTreeMap::from([
                        ("ru".to_owned(), OgonValue::Int(1)),
                        ("en".to_owned(), OgonValue::String("ok".to_owned())),
                    ])),
                )])),
            );
        }
        assert!(matches!(
            StringCatalog::from_ogon_document(&doc),
            Err(LocaleError::InvalidOgon(_))
        ));

        let mut doc = fresh_catalog_document();
        if let Some(node) = doc.graph.nodes.first_mut() {
            node.attributes.insert(
                "entries".to_owned(),
                OgonValue::Object(BTreeMap::from([(
                    "key".to_owned(),
                    OgonValue::Object(BTreeMap::from([(
                        "ru".to_owned(),
                        OgonValue::Float(f64::NAN),
                    )])),
                )])),
            );
        }
        assert!(matches!(
            StringCatalog::from_ogon_document(&doc),
            Err(LocaleError::NonFiniteNumber { value, .. }) if value.is_nan()
        ));

        let mut doc = fresh_catalog_document();
        if let Some(node) = doc.graph.nodes.first_mut() {
            node.attributes.insert(
                "entries".to_owned(),
                OgonValue::Object(BTreeMap::from([(
                    "key".to_owned(),
                    OgonValue::Object(BTreeMap::from([
                        ("ru".to_owned(), OgonValue::String("a".to_owned())),
                        ("RU".to_owned(), OgonValue::String("b".to_owned())),
                    ])),
                )])),
            );
        }
        assert!(matches!(
            StringCatalog::from_ogon_document(&doc),
            Err(LocaleError::InvalidOgon(_))
        ));

        let mut doc = fresh_catalog_document();
        if let Some(node) = doc.graph.nodes.first_mut() {
            node.attributes.insert(
                "locales".to_owned(),
                OgonValue::Array(vec![OgonValue::String("ru".to_owned())]),
            );
            node.attributes.insert(
                "entries".to_owned(),
                OgonValue::Object(BTreeMap::from([(
                    "key".to_owned(),
                    OgonValue::Object(BTreeMap::from([(
                        "en".to_owned(),
                        OgonValue::String("text".to_owned()),
                    )])),
                )])),
            );
        }
        assert!(matches!(
            StringCatalog::from_ogon_document(&doc),
            Err(LocaleError::LocaleNotInCatalog { locale: Locale::En })
        ));

        let mut doc = fresh_catalog_document();
        if let Some(node) = doc.graph.nodes.first_mut() {
            node.attributes.insert(
                "entries".to_owned(),
                OgonValue::Object(BTreeMap::from([(
                    "bad key".to_owned(),
                    OgonValue::Object(BTreeMap::from([(
                        "ru".to_owned(),
                        OgonValue::String("text".to_owned()),
                    )])),
                )])),
            );
        }
        assert!(matches!(
            StringCatalog::from_ogon_document(&doc),
            Err(LocaleError::InvalidCatalogKey { .. })
        ));

        let mut doc = fresh_catalog_document();
        if let Some(node) = doc.graph.nodes.first_mut() {
            node.attributes.insert(
                "entries".to_owned(),
                OgonValue::Object(BTreeMap::from([(
                    "key".to_owned(),
                    OgonValue::Object(BTreeMap::from([(
                        "ru".to_owned(),
                        OgonValue::String("line\nbreak".to_owned()),
                    )])),
                )])),
            );
        }
        assert!(matches!(
            StringCatalog::from_ogon_document(&doc),
            Err(LocaleError::InvalidCatalogText { .. })
        ));
    }

    #[test]
    fn string_catalog_error_display_and_source() {
        let ogon_error = LocaleError::Ogon(OgonError::IncludeNotAllowed {
            path: "sub.ogon".to_owned(),
            position: crate::ogon::OgonPosition::start(),
        });
        let errors = [
            LocaleError::InvalidCatalogName {
                index: 1,
                byte: 0x0A,
            },
            LocaleError::InvalidCatalogKey {
                key: "a b".to_owned(),
                index: 1,
                byte: b' ',
            },
            LocaleError::InvalidCatalogText {
                key: "k".to_owned(),
                locale: Locale::Ru,
                index: 2,
                byte: 0x0A,
            },
            LocaleError::LocaleNotInCatalog { locale: Locale::En },
            LocaleError::DuplicateCatalogLocale { locale: Locale::Ru },
            LocaleError::InvalidCatalogEntry {
                key: "k".to_owned(),
                reason: "empty",
            },
            LocaleError::LimitExceeded {
                field: "entries",
                count: 9,
                max: 8,
            },
            LocaleError::UnsupportedOgonFormat {
                format: "x".to_owned(),
            },
            LocaleError::UnsupportedOgonSchema {
                schema: "2".to_owned(),
            },
            LocaleError::UnknownLocale {
                code: "de".to_owned(),
            },
            LocaleError::InvalidOgon("bad".to_owned()),
            LocaleError::JsonNotAllowed,
            ogon_error,
        ];
        for error in errors {
            let message = error.to_string();
            assert!(!message.is_empty(), "{error:?}");
            let object: &dyn std::error::Error = &error;
            assert!(!object.to_string().is_empty());
            if matches!(error, LocaleError::Ogon(_)) {
                assert!(object.source().is_some());
            }
        }
    }
}
