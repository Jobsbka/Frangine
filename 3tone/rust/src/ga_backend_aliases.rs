//! RU/EN alias layer for the proprietary GA native backend.
//!
//! This module provides a deterministic, dependency-free localization/alias map
//! for canonical GA-backend terms (types, instructions, backends, error kinds,
//! and field names). Canonical Rust identifiers and wire names remain English;
//! this layer accepts Russian and English user input and returns localized
//! labels/descriptions for UI, CLI, editor, and diagnostics.
//!
//! Integration contract (owner wires modules in `lib.rs`):
//! - `pub mod ga_backend_aliases;` is added by the owner.
//! - `ga_backend` keeps canonical English IDs in IR/bytecode/PTX.
//! - User-facing parsing/help/errors may call [`resolve_term_strict`] and
//!   [`localize_error_key`] to accept both languages.
//! - Error localization is key/class based and does not depend on `ga_backend`
//!   types so both modules compile independently.
//!
//! Russian is the default locale ([`BackendLocale::Ru`]).

use std::error::Error;
use std::fmt;

/// Maximum accepted alias input length in bytes after trimming ASCII whitespace.
///
/// This bounds normalization work for hostile or accidental oversized input
/// while accepting all supported terms and reasonable user phrases.
pub const MAX_ALIAS_INPUT_LEN: usize = 128;

/// Maximum number of aliases stored for one language side of a term.
///
/// This is a compile-time catalog invariant checked by tests.
pub const MAX_ALIASES_PER_SIDE: usize = 8;

/// Supported user-facing locales for backend terms.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub enum BackendLocale {
    /// Russian - primary/default locale.
    #[default]
    Ru,
    /// English - secondary locale.
    En,
}

impl BackendLocale {
    /// Stable lowercase locale code.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::Ru => "ru",
            Self::En => "en",
        }
    }

    /// Parse a locale code (ASCII case-insensitive, trims ASCII whitespace).
    #[must_use]
    pub fn from_code(code: &str) -> Option<Self> {
        Self::try_from_code(code).ok()
    }

    /// Parse a locale code with a typed error.
    pub fn try_from_code(code: &str) -> Result<Self, AliasError> {
        let trimmed = trim_ascii_ws(code);
        if trimmed.is_empty() {
            return Err(AliasError::EmptyInput);
        }
        if trimmed.len() > MAX_ALIAS_INPUT_LEN {
            return Err(AliasError::InputTooLong {
                len: trimmed.len(),
                max: MAX_ALIAS_INPUT_LEN,
            });
        }
        let lower = trimmed.to_ascii_lowercase();
        match lower.as_str() {
            "ru" | "ru-ru" | "ru_ru" | "rus" | "russian" => Ok(Self::Ru),
            "en" | "en-us" | "en_us" | "eng" | "english" => Ok(Self::En),
            _ => Err(AliasError::UnknownLocale {
                value: trimmed.to_string(),
            }),
        }
    }
}

/// Semantic category of a canonical backend term.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum TermKind {
    /// Algebra/signature/type concept.
    Type,
    /// IR instruction.
    Instruction,
    /// Backend target.
    Backend,
    /// Error kind/class.
    Error,
    /// Field or structural term.
    Field,
    /// General/runtime/module term.
    General,
}

impl TermKind {
    /// Russian label for the term category.
    #[must_use]
    pub const fn label_ru(self) -> &'static str {
        match self {
            Self::Type => "тип",
            Self::Instruction => "инструкция",
            Self::Backend => "бекенд",
            Self::Error => "ошибка",
            Self::Field => "поле",
            Self::General => "термин",
        }
    }

    /// English label for the term category.
    #[must_use]
    pub const fn label_en(self) -> &'static str {
        match self {
            Self::Type => "type",
            Self::Instruction => "instruction",
            Self::Backend => "backend",
            Self::Error => "error",
            Self::Field => "field",
            Self::General => "term",
        }
    }

    /// Localized category label.
    #[must_use]
    pub const fn label(self, locale: BackendLocale) -> &'static str {
        match locale {
            BackendLocale::Ru => self.label_ru(),
            BackendLocale::En => self.label_en(),
        }
    }
}

/// Canonical backend term identifier.
///
/// IDs are stable English identifiers used by code and wire contracts.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum TermId {
    // Types / algebra
    /// Clifford algebra signature.
    Signature,
    /// GA typed value/mask carrier.
    GaType,
    /// Active blade bit mask.
    BladeMask,
    /// SSA value.
    Value,
    /// IR module.
    Module,
    /// IR function.
    Function,

    // Instructions
    /// Geometric product.
    GeomMul,
    /// Sandwich product.
    Sandwich,
    /// Exponential/map.
    Exp,
    /// Multivector addition (per-blade).
    GaAdd,
    /// Multivector subtraction (per-blade).
    GaSub,
    /// Multivector scaling by a scalar value.
    GaScale,
    /// Multivector reverse (grade-dependent sign).
    Reverse,
    /// Grade projection to a selected grade.
    GradeProject,
    /// Outer/wedge product.
    Wedge,
    /// Left contraction (inner product variant).
    LeftContraction,
    /// Floating-point add.
    FAdd,
    /// Floating-point multiply.
    FMul,
    /// Load.
    Load,
    /// Store.
    Store,
    /// Floating-point division.
    FDiv,
    /// Floating-point square root.
    FSqrt,
    /// Floating-point sine.
    FSin,
    /// Floating-point cosine.
    FCos,
    /// Constant.
    Const,
    /// Return.
    Ret,

    // Backends
    /// NVIDIA PTX backend.
    Nvptx,
    /// CPU SIMD/fallback backend.
    CpuSimd,
    /// AMD GPU backend.
    AmdGpu,

    // Error kinds/classes
    /// Unsupported algebra signature.
    UnsupportedSignature,
    /// Lowering failed.
    LoweringFailed,
    /// Unsupported instruction.
    UnsupportedInst,
    /// Emit/codegen failed.
    EmitFailed,
    /// A configured limit was exceeded.
    LimitExceeded,
    /// Driver unavailable.
    DriverUnavailable,
    /// IR error class.
    IrError,
    /// Lowering error class.
    LowerError,
    /// Backend error class.
    BackendError,
    /// Runtime error class.
    RuntimeError,

    // Fields / structural terms
    /// Destination field.
    Dst,
    /// Source field.
    Src,
    /// Mask field.
    Mask,
    /// Instruction field/term.
    Instruction,
    /// Lowering stage.
    Lowering,
    /// Runtime stage.
    Runtime,
    /// Left-hand operand.
    Lhs,
    /// Right-hand operand.
    Rhs,
    /// Parameter.
    Param,
    /// Result.
    ResultValue,
}

impl TermId {
    /// Canonical stable English ID (wire/code name).
    #[must_use]
    pub const fn canonical(self) -> &'static str {
        match self {
            Self::Signature => "Signature",
            Self::GaType => "GaType",
            Self::BladeMask => "BladeMask",
            Self::Value => "Value",
            Self::Module => "Module",
            Self::Function => "Function",
            Self::GeomMul => "GeomMul",
            Self::Sandwich => "Sandwich",
            Self::Exp => "Exp",
            Self::GaAdd => "GaAdd",
            Self::GaSub => "GaSub",
            Self::GaScale => "GaScale",
            Self::Reverse => "Reverse",
            Self::GradeProject => "GradeProject",
            Self::Wedge => "Wedge",
            Self::LeftContraction => "LeftContraction",
            Self::FAdd => "FAdd",
            Self::FMul => "FMul",
            Self::Load => "Load",
            Self::Store => "Store",
            Self::FDiv => "FDiv",
            Self::FSqrt => "FSqrt",
            Self::FSin => "FSin",
            Self::FCos => "FCos",
            Self::Const => "Const",
            Self::Ret => "Ret",
            Self::Nvptx => "nvptx",
            Self::CpuSimd => "cpu-simd",
            Self::AmdGpu => "amdgpu",
            Self::UnsupportedSignature => "UnsupportedSignature",
            Self::LoweringFailed => "LoweringFailed",
            Self::UnsupportedInst => "UnsupportedInst",
            Self::EmitFailed => "EmitFailed",
            Self::LimitExceeded => "LimitExceeded",
            Self::DriverUnavailable => "DriverUnavailable",
            Self::IrError => "IrError",
            Self::LowerError => "LowerError",
            Self::BackendError => "BackendError",
            Self::RuntimeError => "RuntimeError",
            Self::Dst => "dst",
            Self::Src => "src",
            Self::Mask => "mask",
            Self::Instruction => "instruction",
            Self::Lowering => "lowering",
            Self::Runtime => "runtime",
            Self::Lhs => "lhs",
            Self::Rhs => "rhs",
            Self::Param => "param",
            Self::ResultValue => "result",
        }
    }

    /// Canonical term kind.
    #[must_use]
    pub const fn kind(self) -> TermKind {
        match self {
            Self::Signature
            | Self::GaType
            | Self::BladeMask
            | Self::Value
            | Self::Module
            | Self::Function => TermKind::Type,
            Self::GeomMul
            | Self::Sandwich
            | Self::Exp
            | Self::GaAdd
            | Self::GaSub
            | Self::GaScale
            | Self::Reverse
            | Self::GradeProject
            | Self::Wedge
            | Self::LeftContraction
            | Self::FAdd
            | Self::FMul
            | Self::Load
            | Self::Store
            | Self::FDiv
            | Self::FSqrt
            | Self::FSin
            | Self::FCos
            | Self::Const
            | Self::Ret => TermKind::Instruction,
            Self::Nvptx | Self::CpuSimd | Self::AmdGpu => TermKind::Backend,
            Self::UnsupportedSignature
            | Self::LoweringFailed
            | Self::UnsupportedInst
            | Self::EmitFailed
            | Self::LimitExceeded
            | Self::DriverUnavailable
            | Self::IrError
            | Self::LowerError
            | Self::BackendError
            | Self::RuntimeError => TermKind::Error,
            Self::Dst
            | Self::Src
            | Self::Mask
            | Self::Lhs
            | Self::Rhs
            | Self::Param
            | Self::ResultValue => TermKind::Field,
            Self::Instruction | Self::Lowering | Self::Runtime => TermKind::General,
        }
    }
}

/// A canonical term with Russian and English labels/aliases/descriptions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AliasTerm {
    /// Canonical identifier.
    pub id: TermId,
    /// Russian primary label.
    pub label_ru: &'static str,
    /// English primary label.
    pub label_en: &'static str,
    /// Russian aliases (include primary/common forms).
    pub aliases_ru: &'static [&'static str],
    /// English aliases (include canonical/common forms).
    pub aliases_en: &'static [&'static str],
    /// Short Russian description.
    pub description_ru: &'static str,
    /// Short English description.
    pub description_en: &'static str,
}

impl AliasTerm {
    /// Localized primary label.
    #[must_use]
    pub const fn label(&self, locale: BackendLocale) -> &'static str {
        match locale {
            BackendLocale::Ru => self.label_ru,
            BackendLocale::En => self.label_en,
        }
    }

    /// Localized description.
    #[must_use]
    pub const fn description(&self, locale: BackendLocale) -> &'static str {
        match locale {
            BackendLocale::Ru => self.description_ru,
            BackendLocale::En => self.description_en,
        }
    }

    /// Aliases for the selected locale.
    #[must_use]
    pub const fn aliases(&self, locale: BackendLocale) -> &'static [&'static str] {
        match locale {
            BackendLocale::Ru => self.aliases_ru,
            BackendLocale::En => self.aliases_en,
        }
    }
}

/// Typed alias/locale resolution error.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AliasError {
    /// Input was empty after trimming.
    EmptyInput,
    /// Input exceeded the configured limit.
    InputTooLong {
        /// Actual trimmed length in bytes.
        len: usize,
        /// Maximum accepted length.
        max: usize,
    },
    /// Locale code is not supported.
    UnknownLocale {
        /// The trimmed original value.
        value: String,
    },
    /// Alias is not known in RU/EN catalog.
    UnknownAlias {
        /// The trimmed original value.
        value: String,
    },
}

impl fmt::Display for AliasError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput => {
                f.write_str("пустой алиас/код локали (empty alias/locale code)")
            }
            Self::InputTooLong { len, max } => write!(
                f,
                "слишком длинный ввод алиаса: {len} байт (макс. {max}) / alias input too long: {len} bytes (max {max})"
            ),
            Self::UnknownLocale { value } => write!(
                f,
                "неизвестный код локали: {value:?} / unknown locale code: {value:?}"
            ),
            Self::UnknownAlias { value } => write!(
                f,
                "неизвестный термин/алиас: {value:?} / unknown term alias: {value:?}"
            ),
        }
    }
}

impl Error for AliasError {}

impl AliasError {
    /// Localized message for the error.
    #[must_use]
    pub fn localized(&self, locale: BackendLocale) -> String {
        match (locale, self) {
            (BackendLocale::Ru, Self::EmptyInput) => "пустой алиас/код локали".to_string(),
            (BackendLocale::En, Self::EmptyInput) => "empty alias/locale code".to_string(),
            (BackendLocale::Ru, Self::InputTooLong { len, max }) => {
                format!("слишком длинный ввод алиаса: {len} байт (макс. {max})")
            }
            (BackendLocale::En, Self::InputTooLong { len, max }) => {
                format!("alias input too long: {len} bytes (max {max})")
            }
            (BackendLocale::Ru, Self::UnknownLocale { value }) => {
                format!("неизвестный код локали: {value:?}")
            }
            (BackendLocale::En, Self::UnknownLocale { value }) => {
                format!("unknown locale code: {value:?}")
            }
            (BackendLocale::Ru, Self::UnknownAlias { value }) => {
                format!("неизвестный термин/алиас: {value:?}")
            }
            (BackendLocale::En, Self::UnknownAlias { value }) => {
                format!("unknown term alias: {value:?}")
            }
        }
    }
}

const TERMS: &[AliasTerm] = &[
    AliasTerm {
        id: TermId::Signature,
        label_ru: "Сигнатура",
        label_en: "Signature",
        aliases_ru: &["сигнатура", "сигн"],
        aliases_en: &["signature", "sig"],
        description_ru: "Сигнатура алгебры Клиффорда Cl(p,q,r).",
        description_en: "Clifford algebra signature Cl(p,q,r).",
    },
    AliasTerm {
        id: TermId::GaType,
        label_ru: "ТипGA",
        label_en: "GaType",
        aliases_ru: &["типga", "тип-га", "тип_га", "га-тип", "га_тип"],
        aliases_en: &["gatype", "ga-type", "ga_type", "typega"],
        description_ru: "Тип GA-значения: сигнатура + маска блейдов.",
        description_en: "GA value type: signature plus blade mask.",
    },
    AliasTerm {
        id: TermId::BladeMask,
        label_ru: "МаскаБлейдов",
        label_en: "BladeMask",
        aliases_ru: &["маскаблейдов", "маска-блейдов", "маска_блейдов"],
        aliases_en: &["blademask", "blade-mask", "blade_mask"],
        description_ru: "Битовая маска активных блейдов.",
        description_en: "Bit mask of active blades.",
    },
    AliasTerm {
        id: TermId::Value,
        label_ru: "Значение",
        label_en: "Value",
        aliases_ru: &["значение", "знач"],
        aliases_en: &["value", "val"],
        description_ru: "SSA-значение IR.",
        description_en: "IR SSA value.",
    },
    AliasTerm {
        id: TermId::Module,
        label_ru: "Модуль",
        label_en: "Module",
        aliases_ru: &["модуль"],
        aliases_en: &["module", "mod"],
        description_ru: "Модуль IR GA-бекенда.",
        description_en: "GA backend IR module.",
    },
    AliasTerm {
        id: TermId::Function,
        label_ru: "Функция",
        label_en: "Function",
        aliases_ru: &["функция", "фн"],
        aliases_en: &["function", "func", "fn"],
        description_ru: "Функция IR GA-бекенда.",
        description_en: "GA backend IR function.",
    },
    AliasTerm {
        id: TermId::GeomMul,
        label_ru: "ГеомУмн",
        label_en: "GeomMul",
        aliases_ru: &[
            "геомумн",
            "геом-умн",
            "геом_умн",
            "геомпроизв",
            "геом-произв",
            "геомпроизведение",
            "геометрическоеумножение",
        ],
        aliases_en: &[
            "geommul",
            "geom-mul",
            "geom_mul",
            "geometricproduct",
            "geometric-product",
            "gp",
        ],
        description_ru: "Геометрическое произведение (Clifford product).",
        description_en: "Geometric/Clifford product.",
    },
    AliasTerm {
        id: TermId::Sandwich,
        label_ru: "Сэндвич",
        label_en: "Sandwich",
        aliases_ru: &["сэндвич", "сандвич", "сэндвич-произведение"],
        aliases_en: &["sandwich", "sandwich-product", "sw"],
        description_ru: "Сэндвич-произведение m * a * reverse(m).",
        description_en: "Sandwich product m * a * reverse(m).",
    },
    AliasTerm {
        id: TermId::Exp,
        label_ru: "Экспонента",
        label_en: "Exp",
        aliases_ru: &["экспонента", "эксп", "exp"],
        aliases_en: &["exp", "exponential"],
        description_ru: "Экспонента GA-элемента (например бивектора/мотора).",
        description_en: "GA exponential (for supported bivector/motor cases).",
    },
    AliasTerm {
        id: TermId::GaAdd,
        label_ru: "ГАСлож",
        label_en: "GaAdd",
        aliases_ru: &["гаслож", "га-слож", "га_слож", "сложениега", "гаплюс"],
        aliases_en: &["gaadd", "ga-add", "ga_add", "mvadd", "multivector-add"],
        description_ru: "Поблейдовое сложение мультивекторов.",
        description_en: "Per-blade multivector addition.",
    },
    AliasTerm {
        id: TermId::GaSub,
        label_ru: "ГАВычит",
        label_en: "GaSub",
        aliases_ru: &["гавычит", "га-вычит", "га_вычит", "вычитаниега", "гаминус"],
        aliases_en: &["gasub", "ga-sub", "ga_sub", "mvsub", "multivector-sub"],
        description_ru: "Поблейдовое вычитание мультивекторов.",
        description_en: "Per-blade multivector subtraction.",
    },
    AliasTerm {
        id: TermId::GaScale,
        label_ru: "ГАМасшт",
        label_en: "GaScale",
        aliases_ru: &[
            "гамасшт",
            "га-масшт",
            "га_масшт",
            "масштабга",
            "масштабированиега",
        ],
        aliases_en: &[
            "gascale",
            "ga-scale",
            "ga_scale",
            "mvscale",
            "multivector-scale",
        ],
        description_ru: "Масштабирование мультивектора скалярным значением.",
        description_en: "Scale a multivector by a scalar value.",
    },
    AliasTerm {
        id: TermId::Reverse,
        label_ru: "Реверс",
        label_en: "Reverse",
        aliases_ru: &["реверс", "обращение", "разворот"],
        aliases_en: &["reverse", "rev"],
        description_ru: "Реверс мультивектора (знак по grade*(grade-1)/2).",
        description_en: "Multivector reverse (sign by grade*(grade-1)/2).",
    },
    AliasTerm {
        id: TermId::GradeProject,
        label_ru: "ГрейдПроекция",
        label_en: "GradeProject",
        aliases_ru: &[
            "грейдпроекция",
            "грейд-проекция",
            "проекциягрейда",
            "проекция-грейда",
            "грейд",
        ],
        aliases_en: &[
            "gradeproject",
            "grade-project",
            "grade_project",
            "grade",
            "projectgrade",
        ],
        description_ru: "Проекция мультивектора на выбранный грейд.",
        description_en: "Project a multivector to a selected grade.",
    },
    AliasTerm {
        id: TermId::Wedge,
        label_ru: "Внешнее",
        label_en: "Wedge",
        aliases_ru: &["внешнее", "внешпроизв", "клин", "внешнееумножение"],
        aliases_en: &["wedge", "outer", "outer-product", "exterior"],
        description_ru: "Внешнее (клиновое) произведение мультивекторов.",
        description_en: "Outer/wedge product of multivectors.",
    },
    AliasTerm {
        id: TermId::LeftContraction,
        label_ru: "ЛевСжатие",
        label_en: "LeftContraction",
        aliases_ru: &[
            "левсжатие",
            "левое-сжатие",
            "сжатие",
            "внутреннее",
            "внутрпроизв",
        ],
        aliases_en: &[
            "leftcontraction",
            "left-contraction",
            "left_contraction",
            "lcontract",
            "inner",
            "inner-product",
        ],
        description_ru: "Левое сжатие/внутреннее произведение мультивекторов.",
        description_en: "Left contraction / inner product of multivectors.",
    },
    AliasTerm {
        id: TermId::FAdd,
        label_ru: "Слож",
        label_en: "FAdd",
        aliases_ru: &["слож", "сложение", "фслож"],
        aliases_en: &["fadd", "add", "f-add"],
        description_ru: "Скалярное сложение чисел с плавающей точкой.",
        description_en: "Floating-point scalar addition.",
    },
    AliasTerm {
        id: TermId::FMul,
        label_ru: "Умн",
        label_en: "FMul",
        aliases_ru: &["умн", "умножение", "фумн"],
        aliases_en: &["fmul", "mul", "f-mul"],
        description_ru: "Скалярное умножение чисел с плавающей точкой.",
        description_en: "Floating-point scalar multiplication.",
    },
    AliasTerm {
        id: TermId::Load,
        label_ru: "Загрузка",
        label_en: "Load",
        aliases_ru: &["загрузка", "загрузить", "чтение"],
        aliases_en: &["load", "ld"],
        description_ru: "Загрузка значения.",
        description_en: "Load a value.",
    },
    AliasTerm {
        id: TermId::Store,
        label_ru: "Запись",
        label_en: "Store",
        aliases_ru: &["запись", "записать", "сохранить"],
        aliases_en: &["store", "st"],
        description_ru: "Запись значения.",
        description_en: "Store a value.",
    },
    AliasTerm {
        id: TermId::FDiv,
        label_ru: "Деление",
        label_en: "FDiv",
        aliases_ru: &["деление", "фдел"],
        aliases_en: &["fdiv", "f-div"],
        description_ru: "Скалярное деление чисел с плавающей точкой.",
        description_en: "Floating-point scalar division.",
    },
    AliasTerm {
        id: TermId::FSqrt,
        label_ru: "Корень",
        label_en: "FSqrt",
        aliases_ru: &["корень", "фкор", "квкорень"],
        aliases_en: &["fsqrt", "f-sqrt", "sqrt"],
        description_ru: "Квадратный корень числа с плавающей точкой.",
        description_en: "Floating-point square root.",
    },
    AliasTerm {
        id: TermId::FSin,
        label_ru: "Синус",
        label_en: "FSin",
        aliases_ru: &["синус", "фсин"],
        aliases_en: &["fsin", "f-sin", "sin"],
        description_ru: "Синус числа с плавающей точкой.",
        description_en: "Floating-point sine.",
    },
    AliasTerm {
        id: TermId::FCos,
        label_ru: "Косинус",
        label_en: "FCos",
        aliases_ru: &["косинус", "фкос"],
        aliases_en: &["fcos", "f-cos", "cos"],
        description_ru: "Косинус числа с плавающей точкой.",
        description_en: "Floating-point cosine.",
    },
    AliasTerm {
        id: TermId::Const,
        label_ru: "Константа",
        label_en: "Const",
        aliases_ru: &["константа", "конст"],
        aliases_en: &["const", "constant"],
        description_ru: "Константное значение.",
        description_en: "Constant value.",
    },
    AliasTerm {
        id: TermId::Ret,
        label_ru: "Возврат",
        label_en: "Ret",
        aliases_ru: &["возврат", "вернуть", "рет"],
        aliases_en: &["ret", "return"],
        description_ru: "Возврат из функции.",
        description_en: "Return from function.",
    },
    AliasTerm {
        id: TermId::Nvptx,
        label_ru: "ПТХ",
        label_en: "NVPTX",
        aliases_ru: &["птх", "нвптх", "нвидиа-птх"],
        aliases_en: &["nvptx", "ptx"],
        description_ru: "Бекенд NVIDIA PTX.",
        description_en: "NVIDIA PTX backend.",
    },
    AliasTerm {
        id: TermId::CpuSimd,
        label_ru: "ЦПУ",
        label_en: "CPU-SIMD",
        aliases_ru: &["цпу", "цп", "процессор", "cpu-simd", "цпу-симд"],
        aliases_en: &["cpu-simd", "cpusimd", "cpu", "simd"],
        description_ru: "CPU fallback/backend с авто-векторизацией.",
        description_en: "CPU fallback/backend with auto-vectorized loops.",
    },
    AliasTerm {
        id: TermId::AmdGpu,
        label_ru: "ГПУ-AMD",
        label_en: "AMDGPU",
        aliases_ru: &["гпу-amd", "гпу_amd", "гпуамд", "амдгпу", "амд"],
        aliases_en: &["amdgpu", "amd-gpu", "amd_gpu", "gpu-amd"],
        description_ru: "Бекенд AMD GPU (контракт/будущий адаптер).",
        description_en: "AMD GPU backend (contract/future adapter).",
    },
    AliasTerm {
        id: TermId::UnsupportedSignature,
        label_ru: "НеподдерживаемаяСигнатура",
        label_en: "UnsupportedSignature",
        aliases_ru: &[
            "неподдерживаемаясигнатура",
            "неподдерживаемая-сигнатура",
            "неподдерживаемая_сигнатура",
        ],
        aliases_en: &[
            "unsupportedsignature",
            "unsupported-signature",
            "unsupported_signature",
        ],
        description_ru: "Сигнатура алгебры не поддерживается бекендом/IR.",
        description_en: "The algebra signature is not supported by backend/IR.",
    },
    AliasTerm {
        id: TermId::LoweringFailed,
        label_ru: "ОшибкаЛоуверинга",
        label_en: "LoweringFailed",
        aliases_ru: &["ошибкалоуверинга", "ошибка-лоуверинга", "лоуверинг-ошибка"],
        aliases_en: &["loweringfailed", "lowering-failed", "lowering_failed"],
        description_ru: "Ошибка понижения GA-инструкций в скалярный IR.",
        description_en: "Lowering GA instructions to scalar IR failed.",
    },
    AliasTerm {
        id: TermId::UnsupportedInst,
        label_ru: "НеподдерживаемаяИнструкция",
        label_en: "UnsupportedInst",
        aliases_ru: &[
            "неподдерживаемаяинструкция",
            "неподдерживаемая-инструкция",
            "неподдерживаемая_инструкция",
        ],
        aliases_en: &[
            "unsupportedinst",
            "unsupported-inst",
            "unsupported_inst",
            "unsupportedinstruction",
        ],
        description_ru: "Инструкция не поддерживается выбранным бекендом/этапом.",
        description_en: "Instruction is not supported by the selected backend/stage.",
    },
    AliasTerm {
        id: TermId::EmitFailed,
        label_ru: "ОшибкаГенерации",
        label_en: "EmitFailed",
        aliases_ru: &["ошибкагенерации", "ошибка-генерации", "ошибка_генерации"],
        aliases_en: &["emitfailed", "emit-failed", "emit_failed", "codegenfailed"],
        description_ru: "Ошибка генерации кода/байткода.",
        description_en: "Code/bytecode emission failed.",
    },
    AliasTerm {
        id: TermId::LimitExceeded,
        label_ru: "ПревышениеЛимита",
        label_en: "LimitExceeded",
        aliases_ru: &[
            "превышениелимита",
            "превышение-лимита",
            "превышение_лимита",
            "лимитпревышен",
        ],
        aliases_en: &["limitexceeded", "limit-exceeded", "limit_exceeded"],
        description_ru: "Превышен настроенный лимит ресурсов.",
        description_en: "A configured resource limit was exceeded.",
    },
    AliasTerm {
        id: TermId::DriverUnavailable,
        label_ru: "ДрайверНедоступен",
        label_en: "DriverUnavailable",
        aliases_ru: &["драйвернедоступен", "драйвер-недоступен", "нетдрайвера"],
        aliases_en: &[
            "driverunavailable",
            "driver-unavailable",
            "driver_unavailable",
        ],
        description_ru: "Драйвер/устройство GPU недоступны.",
        description_en: "GPU driver/device is unavailable.",
    },
    AliasTerm {
        id: TermId::IrError,
        label_ru: "ОшибкаIR",
        label_en: "IrError",
        aliases_ru: &["ошибкаir", "ошибка-ir", "ошибка_ир", "ир-ошибка"],
        aliases_en: &["irerror", "ir-error", "ir_error"],
        description_ru: "Класс ошибок IR.",
        description_en: "IR error class.",
    },
    AliasTerm {
        id: TermId::LowerError,
        label_ru: "ОшибкаПонижения",
        label_en: "LowerError",
        aliases_ru: &["ошибкапонижения", "ошибка-понижения", "ошибка_понижения"],
        aliases_en: &["lowererror", "lower-error", "lower_error"],
        description_ru: "Класс ошибок понижения GA-операций.",
        description_en: "GA lowering error class.",
    },
    AliasTerm {
        id: TermId::BackendError,
        label_ru: "ОшибкаБекенда",
        label_en: "BackendError",
        aliases_ru: &["ошибкабекенда", "ошибка-бекенда", "ошибка_бекенда"],
        aliases_en: &["backenderror", "backend-error", "backend_error"],
        description_ru: "Класс ошибок бекенда.",
        description_en: "Backend error class.",
    },
    AliasTerm {
        id: TermId::RuntimeError,
        label_ru: "ОшибкаРантайма",
        label_en: "RuntimeError",
        aliases_ru: &["ошибкарантайма", "ошибка-рантайма", "ошибка_рантайма"],
        aliases_en: &["runtimeerror", "runtime-error", "runtime_error"],
        description_ru: "Класс ошибок рантайма.",
        description_en: "Runtime error class.",
    },
    AliasTerm {
        id: TermId::Dst,
        label_ru: "Назначение",
        label_en: "dst",
        aliases_ru: &["назначение", "приемник", "dst"],
        aliases_en: &["dst", "dest", "destination"],
        description_ru: "Поле назначения результата.",
        description_en: "Destination/result field.",
    },
    AliasTerm {
        id: TermId::Src,
        label_ru: "Источник",
        label_en: "src",
        aliases_ru: &["источник", "исх", "src"],
        aliases_en: &["src", "source"],
        description_ru: "Поле источника.",
        description_en: "Source field.",
    },
    AliasTerm {
        id: TermId::Mask,
        label_ru: "Маска",
        label_en: "mask",
        aliases_ru: &["маска"],
        aliases_en: &["mask"],
        description_ru: "Поле маски блейдов.",
        description_en: "Blade mask field.",
    },
    AliasTerm {
        id: TermId::Instruction,
        label_ru: "Инструкция",
        label_en: "instruction",
        aliases_ru: &["инструкция", "инстр"],
        aliases_en: &["instruction", "inst", "op"],
        description_ru: "Инструкция IR.",
        description_en: "IR instruction.",
    },
    AliasTerm {
        id: TermId::Lowering,
        label_ru: "Лоуверинг",
        label_en: "lowering",
        aliases_ru: &["лоуверинг", "понижение", "снижение"],
        aliases_en: &["lowering", "lower"],
        description_ru: "Понижение GA-операций в скалярный IR.",
        description_en: "Lowering GA operations to scalar IR.",
    },
    AliasTerm {
        id: TermId::Runtime,
        label_ru: "Рантайм",
        label_en: "runtime",
        aliases_ru: &["рантайм", "средавыполнения", "исполнение"],
        aliases_en: &["runtime", "rt", "execution"],
        description_ru: "Исполнение IR/байткода.",
        description_en: "IR/bytecode execution runtime.",
    },
    AliasTerm {
        id: TermId::Lhs,
        label_ru: "Левый",
        label_en: "lhs",
        aliases_ru: &["левый", "лев", "lhs"],
        aliases_en: &["lhs", "left"],
        description_ru: "Левый операнд.",
        description_en: "Left-hand operand.",
    },
    AliasTerm {
        id: TermId::Rhs,
        label_ru: "Правый",
        label_en: "rhs",
        aliases_ru: &["правый", "прав", "rhs"],
        aliases_en: &["rhs", "right"],
        description_ru: "Правый операнд.",
        description_en: "Right-hand operand.",
    },
    AliasTerm {
        id: TermId::Param,
        label_ru: "Параметр",
        label_en: "param",
        aliases_ru: &["параметр", "парам", "аргумент"],
        aliases_en: &["param", "parameter", "arg"],
        description_ru: "Параметр функции.",
        description_en: "Function parameter.",
    },
    AliasTerm {
        id: TermId::ResultValue,
        label_ru: "Результат",
        label_en: "result",
        aliases_ru: &["результат", "рез"],
        aliases_en: &["result", "res"],
        description_ru: "Результат операции/функции.",
        description_en: "Operation/function result.",
    },
];

/// Returns the full deterministic term catalog.
#[must_use]
pub const fn all_terms() -> &'static [AliasTerm] {
    TERMS
}

const FALLBACK_TERM: AliasTerm = AliasTerm {
    id: TermId::Signature,
    label_ru: "Сигнатура",
    label_en: "Signature",
    aliases_ru: &["сигнатура"],
    aliases_en: &["signature"],
    description_ru: "Сигнатура алгебры Клиффорда.",
    description_en: "Clifford algebra signature.",
};

/// Find a canonical term by id.
#[must_use]
pub fn term(id: TermId) -> &'static AliasTerm {
    // The catalog is small and fixed; linear scan keeps it dependency-free and
    // deterministic. The invariant is checked by tests.
    for entry in TERMS {
        if entry.id as u8 == id as u8 {
            return entry;
        }
    }
    // Catalog invariant: every TermId must exist. This is unreachable when
    // TERMS is complete; keep a safe fallback to avoid panic in library code.
    &FALLBACK_TERM
}

/// Localized primary label for a canonical term.
#[must_use]
pub fn label(id: TermId, locale: BackendLocale) -> &'static str {
    term(id).label(locale)
}

/// Localized description for a canonical term.
#[must_use]
pub fn description(id: TermId, locale: BackendLocale) -> &'static str {
    term(id).description(locale)
}

/// Localized aliases for a canonical term.
#[must_use]
pub fn aliases(id: TermId, locale: BackendLocale) -> &'static [&'static str] {
    term(id).aliases(locale)
}

/// Resolve an alias in Russian or English.
///
/// Returns `None` for empty/oversized/unknown input. For a typed error use
/// [`resolve_term_strict`].
#[must_use]
pub fn resolve_term(input: &str) -> Option<TermId> {
    resolve_term_strict(input).ok()
}

/// Resolve an alias in Russian or English with a typed error.
///
/// Normalization rules:
/// - trims ASCII whitespace;
/// - rejects empty and oversized input;
/// - case-insensitive;
/// - maps Cyrillic `ё`/`Ё` to `е`;
/// - treats `-`, `_`, space, `.`, and `:` as equivalent separators.
pub fn resolve_term_strict(input: &str) -> Result<TermId, AliasError> {
    let trimmed = trim_ascii_ws(input);
    if trimmed.is_empty() {
        return Err(AliasError::EmptyInput);
    }
    if trimmed.len() > MAX_ALIAS_INPUT_LEN {
        return Err(AliasError::InputTooLong {
            len: trimmed.len(),
            max: MAX_ALIAS_INPUT_LEN,
        });
    }
    let normalized = normalize_alias(trimmed);
    if normalized.is_empty() {
        return Err(AliasError::EmptyInput);
    }
    for entry in TERMS {
        if matches_alias_list(&normalized, entry.aliases_en) {
            return Ok(entry.id);
        }
        if matches_alias_list(&normalized, entry.aliases_ru) {
            return Ok(entry.id);
        }
        // Also accept canonical id as a fallback (case/separator-insensitive).
        if normalize_alias(entry.id.canonical()) == normalized {
            return Ok(entry.id);
        }
    }
    Err(AliasError::UnknownAlias {
        value: trimmed.to_string(),
    })
}

/// Localize a backend/IR/runtime error key or class name.
///
/// Accepts canonical English keys (e.g. `UnsupportedSignature`, `IrError`) and
/// known RU/EN aliases. Returns `None` for unknown keys.
#[must_use]
pub fn localize_error_key(key: &str, locale: BackendLocale) -> Option<&'static str> {
    let id = resolve_term(key)?;
    match id.kind() {
        TermKind::Error => Some(label(id, locale)),
        _ => None,
    }
}

/// Translate a canonical error kind identifier into a localized label.
///
/// This is a convenience wrapper over [`localize_error_key`].
#[must_use]
pub fn translate_error_kind(kind: &str, locale: BackendLocale) -> Option<&'static str> {
    localize_error_key(kind, locale)
}

/// Localized human-readable message for a known error kind key.
///
/// Returns a formatted fallback for unknown keys so callers can still show a
/// deterministic message without depending on `ga_backend` error types.
#[must_use]
pub fn localize_error_message(key: &str, locale: BackendLocale) -> String {
    if let Some(id) = resolve_term(key) {
        if id.kind() == TermKind::Error {
            let term_entry = term(id);
            return match locale {
                BackendLocale::Ru => format!("{} ({})", term_entry.label_ru, term_entry.label_en),
                BackendLocale::En => format!("{} ({})", term_entry.label_en, term_entry.label_ru),
            };
        }
    }
    let trimmed = trim_ascii_ws(key);
    if trimmed.is_empty() {
        return match locale {
            BackendLocale::Ru => "неизвестная ошибка".to_string(),
            BackendLocale::En => "unknown error".to_string(),
        };
    }
    let safe = if trimmed.len() > MAX_ALIAS_INPUT_LEN {
        &trimmed[..MAX_ALIAS_INPUT_LEN]
    } else {
        trimmed
    };
    match locale {
        BackendLocale::Ru => format!("неизвестная ошибка: {safe}"),
        BackendLocale::En => format!("unknown error: {safe}"),
    }
}

/// Localize a resource/quantity name used in `LimitExceeded` diagnostics.
///
/// Known English names used by `ga_backend` are translated; unknown names are
/// returned unchanged so diagnostics never lose information.
#[must_use]
pub fn localize_quantity(what: &'static str, locale: BackendLocale) -> &'static str {
    match (locale, what) {
        (BackendLocale::Ru, "function parameter count") => "число параметров функции",
        (BackendLocale::Ru, "function instruction count") => "число инструкций функции",
        (BackendLocale::Ru, "memory slot index") => "индекс слота памяти",
        (BackendLocale::Ru, "module function count") => "число функций модуля",
        (BackendLocale::Ru, "SSA value count") => "число SSA-значений",
        (BackendLocale::Ru, "bridge node count") => "число узлов моста",
        (BackendLocale::Ru, "bridge edge count") => "число рёбер моста",
        (_, other) => other,
    }
}

fn matches_alias_list(normalized_input: &str, aliases: &[&str]) -> bool {
    for alias in aliases {
        if normalize_alias(alias) == normalized_input {
            return true;
        }
    }
    false
}

fn trim_ascii_ws(input: &str) -> &str {
    input.trim_matches(|ch: char| ch.is_ascii_whitespace())
}

fn is_separator(ch: char) -> bool {
    matches!(ch, '-' | '_' | ' ' | '\t' | '\n' | '\r' | '.' | ':')
}

/// Normalize an alias for deterministic case/separator-insensitive matching.
///
/// Rules: Unicode lowercase, `ё` -> `е`, separators (`- _ space . :` and ASCII
/// whitespace) removed.
#[must_use]
fn normalize_alias(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        if is_separator(ch) {
            continue;
        }
        let mapped = match ch {
            'Ё' | 'ё' => 'е',
            _ => ch,
        };
        for lower in mapped.to_lowercase() {
            let lower = match lower {
                'ё' => 'е',
                _ => lower,
            };
            out.push(lower);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all_ids() -> Vec<TermId> {
        vec![
            TermId::Signature,
            TermId::GaType,
            TermId::BladeMask,
            TermId::Value,
            TermId::Module,
            TermId::Function,
            TermId::GeomMul,
            TermId::Sandwich,
            TermId::Exp,
            TermId::GaAdd,
            TermId::GaSub,
            TermId::GaScale,
            TermId::Reverse,
            TermId::GradeProject,
            TermId::Wedge,
            TermId::LeftContraction,
            TermId::FAdd,
            TermId::FMul,
            TermId::Load,
            TermId::Store,
            TermId::FDiv,
            TermId::FSqrt,
            TermId::FSin,
            TermId::FCos,
            TermId::Const,
            TermId::Ret,
            TermId::Nvptx,
            TermId::CpuSimd,
            TermId::AmdGpu,
            TermId::UnsupportedSignature,
            TermId::LoweringFailed,
            TermId::UnsupportedInst,
            TermId::EmitFailed,
            TermId::LimitExceeded,
            TermId::DriverUnavailable,
            TermId::IrError,
            TermId::LowerError,
            TermId::BackendError,
            TermId::RuntimeError,
            TermId::Dst,
            TermId::Src,
            TermId::Mask,
            TermId::Instruction,
            TermId::Lowering,
            TermId::Runtime,
            TermId::Lhs,
            TermId::Rhs,
            TermId::Param,
            TermId::ResultValue,
        ]
    }

    #[test]
    fn locale_default_is_ru() {
        assert_eq!(BackendLocale::default(), BackendLocale::Ru);
        assert_eq!(BackendLocale::Ru.code(), "ru");
        assert_eq!(BackendLocale::En.code(), "en");
    }

    #[test]
    fn locale_parse_accepts_common_forms() {
        assert_eq!(BackendLocale::from_code("ru"), Some(BackendLocale::Ru));
        assert_eq!(BackendLocale::from_code("RU"), Some(BackendLocale::Ru));
        assert_eq!(BackendLocale::from_code(" ru_RU "), Some(BackendLocale::Ru));
        assert_eq!(BackendLocale::from_code("en"), Some(BackendLocale::En));
        assert_eq!(BackendLocale::from_code("en-US"), Some(BackendLocale::En));
        assert_eq!(BackendLocale::from_code("english"), Some(BackendLocale::En));
    }

    #[test]
    fn locale_parse_rejects_bad_input() {
        assert_eq!(
            BackendLocale::try_from_code(""),
            Err(AliasError::EmptyInput)
        );
        assert_eq!(
            BackendLocale::try_from_code("   "),
            Err(AliasError::EmptyInput)
        );
        let err = BackendLocale::try_from_code("de").unwrap_err();
        match err {
            AliasError::UnknownLocale { value } => assert_eq!(value, "de"),
            other => panic!("unexpected error: {other:?}"),
        }
        let long = "a".repeat(MAX_ALIAS_INPUT_LEN + 1);
        let err = BackendLocale::try_from_code(&long).unwrap_err();
        match err {
            AliasError::InputTooLong { len, max } => {
                assert_eq!(len, MAX_ALIAS_INPUT_LEN + 1);
                assert_eq!(max, MAX_ALIAS_INPUT_LEN);
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn catalog_contains_all_ids_once() {
        let ids = all_ids();
        assert_eq!(ids.len(), TERMS.len());
        for id in ids {
            let count = TERMS.iter().filter(|entry| entry.id == id).count();
            assert_eq!(count, 1, "term id must appear once: {id:?}");
            let entry = term(id);
            assert_eq!(entry.id, id);
        }
    }

    #[test]
    fn catalog_is_deterministic_and_valid() {
        let first: Vec<TermId> = all_terms().iter().map(|entry| entry.id).collect();
        let second: Vec<TermId> = all_terms().iter().map(|entry| entry.id).collect();
        assert_eq!(first, second);
        for entry in TERMS {
            assert!(!entry.label_ru.is_empty());
            assert!(!entry.label_en.is_empty());
            assert!(!entry.description_ru.is_empty());
            assert!(!entry.description_en.is_empty());
            assert!(!entry.aliases_ru.is_empty());
            assert!(!entry.aliases_en.is_empty());
            assert!(entry.aliases_ru.len() <= MAX_ALIASES_PER_SIDE);
            assert!(entry.aliases_en.len() <= MAX_ALIASES_PER_SIDE);
            for alias in entry.aliases_ru.iter().chain(entry.aliases_en.iter()) {
                let trimmed = trim_ascii_ws(alias);
                assert_eq!(trimmed, *alias, "alias must be pre-trimmed: {alias:?}");
                assert!(!trimmed.is_empty());
                assert!(trimmed.len() <= MAX_ALIAS_INPUT_LEN);
                let normalized = normalize_alias(trimmed);
                assert!(
                    !normalized.is_empty(),
                    "normalized alias must not be empty: {alias:?}"
                );
            }
        }
    }

    #[test]
    fn aliases_have_no_cross_term_collisions() {
        let mut seen: Vec<(String, TermId, &'static str)> = Vec::new();
        for entry in TERMS {
            for alias in entry.aliases_ru.iter().chain(entry.aliases_en.iter()) {
                let normalized = normalize_alias(alias);
                for (prev_norm, prev_id, prev_alias) in &seen {
                    assert!(
                        prev_norm != &normalized || *prev_id == entry.id,
                        "alias collision: {alias:?} ({:?}) collides with {prev_alias:?} ({:?}) as {:?}",
                        entry.id, prev_id, normalized
                    );
                }
                seen.push((normalized, entry.id, *alias));
            }
            let canonical_norm = normalize_alias(entry.id.canonical());
            for (prev_norm, prev_id, prev_alias) in &seen {
                assert!(
                    prev_norm != &canonical_norm || *prev_id == entry.id,
                    "canonical collision: {:?} ({}) collides with {prev_alias:?} ({:?})",
                    entry.id,
                    entry.id.canonical(),
                    prev_id
                );
            }
            seen.push((canonical_norm, entry.id, entry.id.canonical()));
        }
    }

    #[test]
    fn resolves_ru_en_and_canonical_aliases() {
        assert_eq!(resolve_term("Signature"), Some(TermId::Signature));
        assert_eq!(resolve_term("сигнатура"), Some(TermId::Signature));
        assert_eq!(resolve_term("СИГН"), Some(TermId::Signature));
        assert_eq!(resolve_term("GeomMul"), Some(TermId::GeomMul));
        assert_eq!(resolve_term("геомумн"), Some(TermId::GeomMul));
        assert_eq!(resolve_term("Геом-Произв"), Some(TermId::GeomMul));
        assert_eq!(
            resolve_term("геометрическое_умножение"),
            Some(TermId::GeomMul)
        );
        assert_eq!(resolve_term("Sandwich"), Some(TermId::Sandwich));
        assert_eq!(resolve_term("сэндвич"), Some(TermId::Sandwich));
        assert_eq!(resolve_term("Exp"), Some(TermId::Exp));
        assert_eq!(resolve_term("экспонента"), Some(TermId::Exp));
        assert_eq!(resolve_term("FAdd"), Some(TermId::FAdd));
        assert_eq!(resolve_term("Слож"), Some(TermId::FAdd));
        assert_eq!(resolve_term("FMul"), Some(TermId::FMul));
        assert_eq!(resolve_term("Умн"), Some(TermId::FMul));
        assert_eq!(resolve_term("Load"), Some(TermId::Load));
        assert_eq!(resolve_term("загрузка"), Some(TermId::Load));
        assert_eq!(resolve_term("Store"), Some(TermId::Store));
        assert_eq!(resolve_term("запись"), Some(TermId::Store));
        assert_eq!(resolve_term("nvptx"), Some(TermId::Nvptx));
        assert_eq!(resolve_term("ПТХ"), Some(TermId::Nvptx));
        assert_eq!(resolve_term("cpu-simd"), Some(TermId::CpuSimd));
        assert_eq!(resolve_term("ЦПУ"), Some(TermId::CpuSimd));
        assert_eq!(resolve_term("amdgpu"), Some(TermId::AmdGpu));
        assert_eq!(resolve_term("ГПУ-AMD"), Some(TermId::AmdGpu));
    }

    #[test]
    fn normalization_handles_whitespace_case_yo_and_separators() {
        assert_eq!(resolve_term("  Геом_Умн  "), Some(TermId::GeomMul));
        assert_eq!(resolve_term("геом-умн"), Some(TermId::GeomMul));
        assert_eq!(resolve_term("ГЕОМ УМН"), Some(TermId::GeomMul));
        // "ё" normalization: "сандвич"/"сэндвич" are both present, also check explicit ё form.
        assert_eq!(resolve_term("СЭНДВИЧ"), Some(TermId::Sandwich));
        assert_eq!(resolve_term("сандвич"), Some(TermId::Sandwich));
        // ё->е normalization via a synthetic check on function behavior.
        assert_eq!(normalize_alias("Ёж_Тест"), "ежтест");
        assert_eq!(normalize_alias("A-B_C D.E:F"), "abcdef");
    }

    #[test]
    fn resolve_unknown_and_empty_are_typed_errors() {
        assert_eq!(resolve_term_strict(""), Err(AliasError::EmptyInput));
        assert_eq!(resolve_term_strict("   \t"), Err(AliasError::EmptyInput));
        let err = resolve_term_strict("неизвестно").unwrap_err();
        match err {
            AliasError::UnknownAlias { value } => assert_eq!(value, "неизвестно"),
            other => panic!("unexpected error: {other:?}"),
        }
        assert_eq!(resolve_term("неизвестно"), None);
    }

    #[test]
    fn resolve_rejects_too_long_input() {
        let long = "x".repeat(MAX_ALIAS_INPUT_LEN + 1);
        let err = resolve_term_strict(&long).unwrap_err();
        match err {
            AliasError::InputTooLong { len, max } => {
                assert_eq!(len, MAX_ALIAS_INPUT_LEN + 1);
                assert_eq!(max, MAX_ALIAS_INPUT_LEN);
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn labels_and_descriptions_are_localized() {
        assert_eq!(label(TermId::Signature, BackendLocale::Ru), "Сигнатура");
        assert_eq!(label(TermId::Signature, BackendLocale::En), "Signature");
        assert_eq!(label(TermId::CpuSimd, BackendLocale::Ru), "ЦПУ");
        assert_eq!(label(TermId::CpuSimd, BackendLocale::En), "CPU-SIMD");
        let ru = description(TermId::GeomMul, BackendLocale::Ru);
        let en = description(TermId::GeomMul, BackendLocale::En);
        assert!(ru.contains("Геометр"));
        assert!(en.to_ascii_lowercase().contains("geometric"));
    }

    #[test]
    fn localizes_error_keys_and_classes() {
        assert_eq!(
            localize_error_key("UnsupportedSignature", BackendLocale::Ru),
            Some("НеподдерживаемаяСигнатура")
        );
        assert_eq!(
            localize_error_key("неподдерживаемая_сигнатура", BackendLocale::En),
            Some("UnsupportedSignature")
        );
        assert_eq!(
            translate_error_kind("DriverUnavailable", BackendLocale::Ru),
            Some("ДрайверНедоступен")
        );
        assert_eq!(
            localize_error_key("IrError", BackendLocale::En),
            Some("IrError")
        );
        assert_eq!(localize_error_key("GeomMul", BackendLocale::Ru), None);
        assert_eq!(localize_error_key("unknown", BackendLocale::Ru), None);
    }

    #[test]
    fn localize_error_message_is_deterministic() {
        let ru = localize_error_message("EmitFailed", BackendLocale::Ru);
        let en = localize_error_message("EmitFailed", BackendLocale::En);
        assert!(ru.contains("ОшибкаГенерации"));
        assert!(ru.contains("EmitFailed"));
        assert!(en.contains("EmitFailed"));
        assert!(en.contains("ОшибкаГенерации"));
        assert_eq!(
            localize_error_message("", BackendLocale::Ru),
            "неизвестная ошибка"
        );
        assert_eq!(
            localize_error_message("", BackendLocale::En),
            "unknown error"
        );
    }

    #[test]
    fn alias_error_localized_messages() {
        let err = AliasError::UnknownAlias {
            value: "oops".to_string(),
        };
        let ru = err.localized(BackendLocale::Ru);
        let en = err.localized(BackendLocale::En);
        assert!(ru.contains("неизвестный термин"));
        assert!(en.contains("unknown term alias"));
        let both = err.to_string();
        assert!(both.contains("неизвестный"));
        assert!(both.contains("unknown"));
    }

    #[test]
    fn all_aliases_resolve_to_declared_term() {
        for entry in TERMS {
            for alias in entry.aliases_ru.iter().chain(entry.aliases_en.iter()) {
                let resolved = resolve_term_strict(alias);
                assert_eq!(resolved, Ok(entry.id), "alias did not resolve: {alias}");
            }
            // Canonical ID also resolves.
            assert_eq!(resolve_term_strict(entry.id.canonical()), Ok(entry.id));
        }
    }

    #[test]
    fn extended_instructions_and_error_classes_resolve() {
        assert_eq!(resolve_term("FDiv"), Some(TermId::FDiv));
        assert_eq!(resolve_term("деление"), Some(TermId::FDiv));
        assert_eq!(resolve_term("FSqrt"), Some(TermId::FSqrt));
        assert_eq!(resolve_term("корень"), Some(TermId::FSqrt));
        assert_eq!(resolve_term("FSin"), Some(TermId::FSin));
        assert_eq!(resolve_term("синус"), Some(TermId::FSin));
        assert_eq!(resolve_term("FCos"), Some(TermId::FCos));
        assert_eq!(resolve_term("косинус"), Some(TermId::FCos));
        assert_eq!(resolve_term("LowerError"), Some(TermId::LowerError));
        assert_eq!(resolve_term("ошибка понижения"), Some(TermId::LowerError));
        assert_eq!(resolve_term("LimitExceeded"), Some(TermId::LimitExceeded));
        assert_eq!(
            resolve_term("превышение лимита"),
            Some(TermId::LimitExceeded)
        );
        assert_eq!(
            localize_error_key("LowerError", BackendLocale::Ru),
            Some("ОшибкаПонижения")
        );
        assert_eq!(
            localize_error_key("превышение-лимита", BackendLocale::En),
            Some("LimitExceeded")
        );
        assert_eq!(
            localize_quantity("bridge node count", BackendLocale::Ru),
            "число узлов моста"
        );
        assert_eq!(
            localize_quantity("bridge node count", BackendLocale::En),
            "bridge node count"
        );
        assert_eq!(localize_quantity("other", BackendLocale::Ru), "other");
    }

    #[test]
    fn benchmark_smoke_alias_lookup_is_deterministic() {
        // Deterministic smoke workload (no wall-clock timing).
        let probes: &[&str] = &[
            "GeomMul",
            "геомумн",
            "Сэндвич",
            "unsupported_signature",
            "НеподдерживаемаяИнструкция",
            "cpu-simd",
            "ЦПУ",
            "Load",
            "запись",
            "runtime",
        ];
        let mut first: Vec<Option<TermId>> = Vec::new();
        let mut second: Vec<Option<TermId>> = Vec::new();
        let mut iter = 0usize;
        while iter < 2000 {
            for probe in probes {
                first.push(resolve_term(probe));
            }
            iter += 1;
        }
        iter = 0usize;
        while iter < 2000 {
            for probe in probes {
                second.push(resolve_term(probe));
            }
            iter += 1;
        }
        assert_eq!(first, second);
        assert_eq!(first.len(), probes.len() * 2000);
    }
}
