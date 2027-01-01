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
}
