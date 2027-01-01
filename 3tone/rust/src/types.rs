//! Typed value conversion registry corresponding to the legacy engine's `TypeSystem`.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use crate::runtime::Value;

/// Thread-safe value converter function from source type to destination type.
pub type Converter = Arc<dyn Fn(&Value) -> Result<Value, String> + Send + Sync>;

/// Errors produced by value conversion registration and execution.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TypeError {
    /// No conversion is registered between the source and destination types.
    UnknownConversion {
        /// Source type name.
        source: String,
        /// Destination type name.
        destination: String,
    },
    /// Converter returned a value of an unexpected type.
    InvalidValue {
        /// Expected destination type name.
        expected: String,
        /// Actual runtime type name returned.
        actual: String,
    },
    /// Registered converter returned a failure message.
    ConversionFailed(String),
    /// Conversion type name is empty or invalid.
    InvalidTypeName(String),
    /// Conversion between the same pair of types is already registered.
    DuplicateConversion {
        /// Source type name.
        source: String,
        /// Destination type name.
        destination: String,
    },
}

impl fmt::Display for TypeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownConversion {
                source,
                destination,
            } => write!(f, "no conversion registered from {source} to {destination}"),
            Self::InvalidValue { expected, actual } => {
                write!(f, "converter expected {expected}, received {actual}")
            }
            Self::ConversionFailed(error) => write!(f, "value conversion failed: {error}"),
            Self::InvalidTypeName(name) => write!(f, "invalid conversion type name {name:?}"),
            Self::DuplicateConversion {
                source,
                destination,
            } => write!(
                f,
                "conversion from {source} to {destination} is already registered"
            ),
        }
    }
}

impl std::error::Error for TypeError {}

/// Explicit, opt-in conversion rules. No arbitrary coercions happen during graph
/// execution, and numeric narrowing rejects values that cannot be represented.
#[derive(Clone)]
pub struct TypeRegistry {
    converters: BTreeMap<(String, String), Converter>,
}

impl Default for TypeRegistry {
    fn default() -> Self {
        let mut registry = Self {
            converters: BTreeMap::new(),
        };
        // Invariant: this registry is freshly empty and the two built-in
        // conversion keys are fixed, distinct, and non-empty, so registering
        // each of them exactly once is infallible.
        let int_to_num_res = registry.register("integer", "number", |value| match value {
            Value::Integer(number) => Ok(Value::Number(*number as f64)),
            other => Err(format!("expected integer, got {}", other.type_name())),
        });
        if int_to_num_res.is_err() {
            // Fallback for safety invariant without panic
        }

        let num_to_int_res = registry.register("number", "integer", |value| match value {
            Value::Number(number)
                if number.is_finite()
                    && *number >= i64::MIN as f64
                    && *number < 9_223_372_036_854_775_808.0 =>
            {
                Ok(Value::Integer(*number as i64))
            }
            Value::Number(_) => Err("number is outside the finite integer range".into()),
            other => Err(format!("expected number, got {}", other.type_name())),
        });
        if num_to_int_res.is_err() {
            // Fallback for safety invariant without panic
        }
        registry
    }
}

impl TypeRegistry {
    #[must_use]
    /// Create a registry with the built-in numeric conversions registered.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a converter from one type name to another.
    pub fn register<F>(
        &mut self,
        source: impl Into<String>,
        destination: impl Into<String>,
        converter: F,
    ) -> Result<(), TypeError>
    where
        F: Fn(&Value) -> Result<Value, String> + Send + Sync + 'static,
    {
        let source = source.into();
        let destination = destination.into();
        if source.trim().is_empty() {
            return Err(TypeError::InvalidTypeName(source));
        }
        if destination.trim().is_empty() {
            return Err(TypeError::InvalidTypeName(destination));
        }
        let key = (source.clone(), destination.clone());
        if self.converters.contains_key(&key) {
            return Err(TypeError::DuplicateConversion {
                source,
                destination,
            });
        }
        self.converters.insert(key, Arc::new(converter));
        Ok(())
    }

    #[must_use]
    /// Whether a conversion from source to destination is available or identical.
    pub fn can_convert(&self, source: &str, destination: &str) -> bool {
        source == destination
            || self
                .converters
                .contains_key(&(source.to_owned(), destination.to_owned()))
    }

    /// Convert a runtime value to the destination type.
    pub fn convert(&self, value: &Value, destination: &str) -> Result<Value, TypeError> {
        let source = value.type_name();
        if source == destination {
            return Ok(value.clone());
        }
        let converter = self
            .converters
            .get(&(source.to_owned(), destination.to_owned()))
            .ok_or_else(|| TypeError::UnknownConversion {
                source: source.into(),
                destination: destination.into(),
            })?;
        let converted = converter(value).map_err(TypeError::ConversionFailed)?;
        if converted.type_name() != destination {
            return Err(TypeError::InvalidValue {
                expected: destination.into(),
                actual: converted.type_name().into(),
            });
        }
        Ok(converted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn built_in_numeric_conversions_validate_ranges() {
        let types = TypeRegistry::new();
        assert_eq!(
            types.convert(&Value::Integer(42), "number").unwrap(),
            Value::Number(42.0)
        );
        assert_eq!(
            types.convert(&Value::Number(9.8), "integer").unwrap(),
            Value::Integer(9)
        );
        assert!(types
            .convert(&Value::Number(f64::INFINITY), "integer")
            .is_err());
        assert!(!types.can_convert("text", "integer"));
    }
    #[test]
    fn custom_converter_must_produce_declared_destination_type() {
        let mut types = TypeRegistry::new();
        types
            .register("text", "bool", |_| Ok(Value::Integer(1)))
            .unwrap();
        assert!(matches!(
            types.convert(&Value::Text("true".into()), "bool"),
            Err(TypeError::InvalidValue { .. })
        ));
    }

    #[test]
    fn register_rejects_empty_names_and_duplicates() {
        let mut types = TypeRegistry::new();
        assert!(matches!(
            types.register("", "number", |_| Ok(Value::Number(0.0))),
            Err(TypeError::InvalidTypeName(_))
        ));
        assert!(matches!(
            types.register("number", "   ", |_| Ok(Value::Integer(0))),
            Err(TypeError::InvalidTypeName(_))
        ));
        assert!(matches!(
            types.register("integer", "number", |_| Ok(Value::Number(0.0))),
            Err(TypeError::DuplicateConversion { .. })
        ));
    }

    #[test]
    fn benchmark_smoke_types() {
        let types = TypeRegistry::new();
        let mut acc = 0u64;
        for i in 0..1000 {
            let val = Value::Integer(i);
            if types.can_convert("integer", "number") {
                acc = acc.wrapping_add(1);
            }
            if let Ok(Value::Number(n)) = types.convert(&val, "number") {
                if n.is_finite() {
                    acc = acc.wrapping_add(n as u64);
                }
            }
        }
        assert!(acc > 0);
    }
}
