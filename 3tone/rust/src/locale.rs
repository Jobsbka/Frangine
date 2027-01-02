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

use std::error::Error;
use std::fmt;
use std::str::FromStr;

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
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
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
        }
    }
}

impl Error for LocaleError {}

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
}
