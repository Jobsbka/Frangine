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

use std::fmt;

/// Supported user-facing locales.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub enum Locale {
    /// Russian — primary and default locale.
    #[default]
    Ru,
    /// English — optional secondary locale.
    En,
}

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
    /// `en_US`. Leading/trailing ASCII whitespace is ignored. Unknown or empty
    /// values return `None`.
    #[must_use]
    pub fn from_code(code: &str) -> Option<Self> {
        let normalized = code.trim().to_ascii_lowercase();
        match normalized.as_str() {
            "ru" | "ru-ru" | "ru_ru" => Some(Self::Ru),
            "en" | "en-us" | "en_us" => Some(Self::En),
            _ => None,
        }
    }

    /// Resolve an optional locale code, falling back to [`Locale::Ru`].
    ///
    /// Missing (`None`), empty, or unknown values all map to Russian.
    #[must_use]
    pub fn from_code_or_default(code: Option<&str>) -> Self {
        code.and_then(Self::from_code).unwrap_or(Self::Ru)
    }

    /// Resolve the process locale from the `THREETONE_LANG` environment variable.
    ///
    /// An unset, empty, non-Unicode, or unknown value falls back to
    /// [`Locale::Ru`]; this function never fails. Callers that need to reject
    /// unknown values should use [`Locale::from_code`] directly.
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
}

impl Default for DialogueStrings {
    fn default() -> Self {
        Self::RU
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
