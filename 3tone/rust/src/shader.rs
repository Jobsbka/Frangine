//! GLSL-compatible shader source layer with validation, reflection, and a small library.
//!
//! This module is pure `std` Rust: it owns shader source text and metadata only. Backend
//! compilation and GPU resource binding stay in the platform renderer modules. The standard
//! material shaders mirror the fixed-function pipeline contract in [`crate::render`]: each
//! vertex carries a position and UV pair, and a material supplies albedo plus an optional
//! texture.

use std::collections::BTreeSet;
use std::fmt;

/// Maximum accepted source size for a single shader stage (256 KiB).
pub const MAX_SHADER_SOURCE_BYTES: usize = 256 * 1024;

/// GLSL versions accepted by [`ShaderProgram::validate`].
pub const SUPPORTED_VERSIONS: [u32; 2] = [110, 120];

/// Errors produced by shader validation, reflection, and library registration.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ShaderError {
    /// The source is empty or contains only whitespace.
    EmptySource,
    /// The source exceeds [`MAX_SHADER_SOURCE_BYTES`].
    SourceTooLarge { limit: usize, actual: usize },
    /// The source contains a NUL byte at the given byte offset.
    NulByte { offset: usize },
    /// The source contains a non-printable or non-ASCII byte.
    InvalidCharacter { offset: usize, byte: u8 },
    /// A block comment was opened but never closed.
    UnterminatedComment,
    /// The source does not start with a `#version` directive.
    MissingVersion,
    /// The `#version` directive does not contain a valid numeric version.
    MalformedVersion,
    /// The `#version` directive names a version outside [`SUPPORTED_VERSIONS`].
    UnsupportedVersion(u32),
    /// The source does not define `void main(...)`.
    MissingMain,
    /// Curly braces are unbalanced.
    UnbalancedBraces,
    /// The library already contains a program with this name.
    DuplicateName(String),
}

impl fmt::Display for ShaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptySource => f.write_str("shader source is empty"),
            Self::SourceTooLarge { limit, actual } => write!(
                f,
                "shader source is too large: {actual} bytes exceeds the {limit}-byte limit"
            ),
            Self::NulByte { offset } => {
                write!(f, "shader source contains a NUL byte at offset {offset}")
            }
            Self::InvalidCharacter { offset, byte } => write!(
                f,
                "shader source contains invalid byte 0x{byte:02X} at offset {offset}"
            ),
            Self::UnterminatedComment => {
                f.write_str("shader source has an unterminated block comment")
            }
            Self::MissingVersion => {
                f.write_str("shader source is missing a leading #version directive")
            }
            Self::MalformedVersion => f.write_str("shader #version directive is malformed"),
            Self::UnsupportedVersion(version) => {
                write!(
                    f,
                    "unsupported shader version {version}; expected 110 or 120"
                )
            }
            Self::MissingMain => f.write_str("shader source does not define void main(...)"),
            Self::UnbalancedBraces => f.write_str("shader source has unbalanced braces"),
            Self::DuplicateName(name) => {
                write!(f, "shader library already contains program '{name}'")
            }
        }
    }
}

impl std::error::Error for ShaderError {}

/// A named pair of vertex and fragment shader sources.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ShaderProgram {
    pub name: String,
    pub vertex: String,
    pub fragment: String,
}

impl ShaderProgram {
    /// Create a program from owned or borrowed source strings.
    pub fn new(
        name: impl Into<String>,
        vertex: impl Into<String>,
        fragment: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            vertex: vertex.into(),
            fragment: fragment.into(),
        }
    }

    /// Validate both shader stages.
    ///
    /// Validation requires non-empty, bounded, printable ASCII sources that begin with
    /// `#version 110` or `#version 120`, define `void main(...)`, and have balanced braces.
    pub fn validate(&self) -> Result<(), ShaderError> {
        validate_source(&self.vertex)?;
        validate_source(&self.fragment)
    }

    /// Validate the program and return the sorted, deduplicated uniform and attribute names.
    ///
    /// Declarations are parsed from top-level statements in both stages; array suffixes and
    /// initializers are ignored, and names are sorted lexicographically for deterministic
    /// output. Uniforms declared in both stages appear once.
    pub fn reflect(&self) -> Result<ShaderReflection, ShaderError> {
        self.validate()?;
        let mut uniforms = BTreeSet::new();
        let mut attributes = BTreeSet::new();
        let vertex = strip_comments(&self.vertex)?;
        let fragment = strip_comments(&self.fragment)?;
        collect_declarations(&vertex, &mut uniforms, &mut attributes);
        collect_declarations(&fragment, &mut uniforms, &mut attributes);
        Ok(ShaderReflection {
            uniforms: uniforms.into_iter().collect(),
            attributes: attributes.into_iter().collect(),
        })
    }
}

/// Names of uniforms and attributes discovered in a shader program.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ShaderReflection {
    pub uniforms: Vec<String>,
    pub attributes: Vec<String>,
}

/// Deterministic registry of named shader programs backed by a `BTreeMap`.
#[derive(Clone, Debug, Default)]
pub struct ShaderLibrary {
    programs: std::collections::BTreeMap<String, ShaderProgram>,
}

impl ShaderLibrary {
    /// Create an empty library.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Validate and register a program. Duplicate names are rejected without mutation.
    pub fn register(&mut self, program: ShaderProgram) -> Result<(), ShaderError> {
        program.validate()?;
        if self.programs.contains_key(&program.name) {
            return Err(ShaderError::DuplicateName(program.name));
        }
        self.programs.insert(program.name.clone(), program);
        Ok(())
    }

    /// Look up a registered program by name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&ShaderProgram> {
        self.programs.get(name)
    }

    /// Number of registered programs.
    #[must_use]
    pub fn len(&self) -> usize {
        self.programs.len()
    }

    /// Whether the library contains no programs.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.programs.is_empty()
    }

    /// Registered program names in sorted order.
    #[must_use]
    pub fn names(&self) -> Vec<&str> {
        self.programs.keys().map(String::as_str).collect()
    }
}

/// Build the deterministic GLSL 120 standard material program.
///
/// The vertex stage declares attributes `a_position` (`vec3`) and `a_uv` (`vec2`), uniforms
/// `u_projection`, `u_view`, and `u_model` (`mat4`), and passes `v_uv` to the fragment stage.
/// With `use_texture` set, the fragment stage additionally declares `u_albedo` (`vec4`),
/// `u_texture` (`sampler2D`), and `u_use_texture` (`int`), multiplying albedo by
/// `texture2D` when the flag is nonzero. Without `use_texture`, the fragment stage only
/// declares `u_albedo` and writes it directly; `u_texture`/`u_use_texture` and `texture2D`
/// are intentionally absent.
#[must_use]
pub fn standard_material_shader(use_texture: bool) -> ShaderProgram {
    let (name, fragment) = if use_texture {
        ("standard_textured", TEXTURED_FRAGMENT)
    } else {
        ("standard_untextured", UNTEXTURED_FRAGMENT)
    };
    ShaderProgram {
        name: name.to_owned(),
        vertex: STANDARD_VERTEX.to_owned(),
        fragment: fragment.to_owned(),
    }
}

const STANDARD_VERTEX: &str = "\
#version 120
attribute vec3 a_position;
attribute vec2 a_uv;
uniform mat4 u_projection;
uniform mat4 u_view;
uniform mat4 u_model;
varying vec2 v_uv;
void main() {
    v_uv = a_uv;
    gl_Position = u_projection * u_view * u_model * vec4(a_position, 1.0);
}
";

const TEXTURED_FRAGMENT: &str = "\
#version 120
varying vec2 v_uv;
uniform vec4 u_albedo;
uniform sampler2D u_texture;
uniform int u_use_texture;
void main() {
    vec4 color = u_albedo;
    if (u_use_texture != 0) {
        color *= texture2D(u_texture, v_uv);
    }
    gl_FragColor = color;
}
";

const UNTEXTURED_FRAGMENT: &str = "\
#version 120
varying vec2 v_uv;
uniform vec4 u_albedo;
void main() {
    gl_FragColor = u_albedo;
}
";

/// Build the deterministic GLSL 120 lit standard material program.
///
/// The program keeps the [`standard_material_shader`] contract (attributes `a_position`,
/// `a_uv`; uniforms `u_projection`, `u_view`, `u_model`, `u_albedo`, and for textured
/// variants `u_texture`/`u_use_texture`) and adds attribute `a_normal` (`vec3`), varying
/// `v_normal`, and the Lambert uniforms `u_light_dir`, `u_light_color`, and `u_ambient`
/// (`vec3`). The vertex stage transforms normals with `mat3(u_model)`, which assumes a
/// rigid model matrix (rotation and translation from GA motors, without scale). The
/// fragment stage modulates RGB by
/// `u_ambient + max(dot(normalize(v_normal), normalize(u_light_dir)), 0.0) * u_light_color`.
/// The names are `standard_lit_untextured` and `standard_lit_textured`.
#[must_use]
pub fn standard_material_shader_lit(use_texture: bool) -> ShaderProgram {
    let (name, fragment) = if use_texture {
        ("standard_lit_textured", LIT_TEXTURED_FRAGMENT)
    } else {
        ("standard_lit_untextured", LIT_UNTEXTURED_FRAGMENT)
    };
    ShaderProgram {
        name: name.to_owned(),
        vertex: STANDARD_LIT_VERTEX.to_owned(),
        fragment: fragment.to_owned(),
    }
}

const STANDARD_LIT_VERTEX: &str = "\
#version 120
attribute vec3 a_position;
attribute vec2 a_uv;
attribute vec3 a_normal;
uniform mat4 u_projection;
uniform mat4 u_view;
uniform mat4 u_model;
varying vec2 v_uv;
varying vec3 v_normal;
void main() {
    v_uv = a_uv;
    v_normal = mat3(u_model) * a_normal;
    gl_Position = u_projection * u_view * u_model * vec4(a_position, 1.0);
}
";

const LIT_TEXTURED_FRAGMENT: &str = "\
#version 120
varying vec2 v_uv;
varying vec3 v_normal;
uniform vec4 u_albedo;
uniform sampler2D u_texture;
uniform int u_use_texture;
uniform vec3 u_light_dir;
uniform vec3 u_light_color;
uniform vec3 u_ambient;
void main() {
    vec4 color = u_albedo;
    if (u_use_texture != 0) {
        color *= texture2D(u_texture, v_uv);
    }
    float diff = max(dot(normalize(v_normal), normalize(u_light_dir)), 0.0);
    color.rgb *= u_ambient + diff * u_light_color;
    gl_FragColor = color;
}
";

const LIT_UNTEXTURED_FRAGMENT: &str = "\
#version 120
varying vec2 v_uv;
varying vec3 v_normal;
uniform vec4 u_albedo;
uniform vec3 u_light_dir;
uniform vec3 u_light_color;
uniform vec3 u_ambient;
void main() {
    vec4 color = u_albedo;
    float diff = max(dot(normalize(v_normal), normalize(u_light_dir)), 0.0);
    color.rgb *= u_ambient + diff * u_light_color;
    gl_FragColor = color;
}
";

fn validate_source(source: &str) -> Result<(), ShaderError> {
    if source.trim().is_empty() {
        return Err(ShaderError::EmptySource);
    }
    if source.len() > MAX_SHADER_SOURCE_BYTES {
        return Err(ShaderError::SourceTooLarge {
            limit: MAX_SHADER_SOURCE_BYTES,
            actual: source.len(),
        });
    }
    for (offset, &byte) in source.as_bytes().iter().enumerate() {
        if byte == 0 {
            return Err(ShaderError::NulByte { offset });
        }
        let printable = matches!(byte, b'\t' | b'\n' | b'\r' | 0x20..=0x7e);
        if !printable {
            return Err(ShaderError::InvalidCharacter { offset, byte });
        }
    }
    let stripped = strip_comments(source)?;
    validate_version(&stripped)?;
    validate_main(&stripped)?;
    validate_braces(&stripped)
}

fn strip_comments(source: &str) -> Result<String, ShaderError> {
    let bytes = source.as_bytes();
    let mut output = String::with_capacity(source.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'/' && index + 1 < bytes.len() && bytes[index + 1] == b'/' {
            output.push(' ');
            index += 2;
            while index < bytes.len() && bytes[index] != b'\n' {
                index += 1;
            }
        } else if bytes[index] == b'/' && index + 1 < bytes.len() && bytes[index + 1] == b'*' {
            output.push(' ');
            index += 2;
            let mut closed = false;
            while index < bytes.len() {
                if bytes[index] == b'*' && index + 1 < bytes.len() && bytes[index + 1] == b'/' {
                    index += 2;
                    closed = true;
                    break;
                }
                if bytes[index] == b'\n' {
                    output.push('\n');
                }
                index += 1;
            }
            if !closed {
                return Err(ShaderError::UnterminatedComment);
            }
        } else {
            output.push(char::from(bytes[index]));
            index += 1;
        }
    }
    Ok(output)
}

fn validate_version(stripped: &str) -> Result<(), ShaderError> {
    let trimmed = stripped.trim_start();
    let Some(after_directive) = trimmed.strip_prefix("#version") else {
        return Err(ShaderError::MissingVersion);
    };
    let first = after_directive.as_bytes().first().copied();
    if first.is_some_and(|byte| is_ident_continue(byte)) {
        return Err(ShaderError::MissingVersion);
    }
    let line_end = after_directive.find('\n').unwrap_or(after_directive.len());
    let line = after_directive[..line_end].trim();
    if line.is_empty() {
        return Err(ShaderError::MalformedVersion);
    }
    let digits_end = line
        .find(|character: char| !character.is_ascii_digit())
        .unwrap_or(line.len());
    if digits_end == 0 {
        return Err(ShaderError::MalformedVersion);
    }
    let version = line[..digits_end]
        .parse::<u32>()
        .map_err(|_| ShaderError::MalformedVersion)?;
    if !line[digits_end..].trim().is_empty() {
        return Err(ShaderError::MalformedVersion);
    }
    if !SUPPORTED_VERSIONS.contains(&version) {
        return Err(ShaderError::UnsupportedVersion(version));
    }
    Ok(())
}

fn validate_main(stripped: &str) -> Result<(), ShaderError> {
    let bytes = stripped.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        if !is_ident_start(bytes[index]) {
            index += 1;
            continue;
        }
        let start = index;
        index += 1;
        while index < bytes.len() && is_ident_continue(bytes[index]) {
            index += 1;
        }
        if &stripped[start..index] != "void" {
            continue;
        }
        skip_whitespace(bytes, &mut index);
        if index >= bytes.len() || !is_ident_start(bytes[index]) {
            continue;
        }
        let name_start = index;
        index += 1;
        while index < bytes.len() && is_ident_continue(bytes[index]) {
            index += 1;
        }
        if &stripped[name_start..index] != "main" {
            continue;
        }
        skip_whitespace(bytes, &mut index);
        if bytes.get(index) == Some(&b'(') {
            return Ok(());
        }
    }
    Err(ShaderError::MissingMain)
}

fn validate_braces(stripped: &str) -> Result<(), ShaderError> {
    let mut depth: usize = 0;
    for byte in stripped.bytes() {
        match byte {
            b'{' => depth += 1,
            b'}' => {
                if depth == 0 {
                    return Err(ShaderError::UnbalancedBraces);
                }
                depth -= 1;
            }
            _ => {}
        }
    }
    if depth == 0 {
        Ok(())
    } else {
        Err(ShaderError::UnbalancedBraces)
    }
}

fn collect_declarations(
    stripped: &str,
    uniforms: &mut BTreeSet<String>,
    attributes: &mut BTreeSet<String>,
) {
    let body = strip_directives(stripped);
    let tokens = tokenize(&body);
    let mut depth: usize = 0;
    let mut statement: Vec<&str> = Vec::new();
    for token in &tokens {
        let text = token.as_str();
        match text {
            "{" => {
                if depth == 0 {
                    statement.clear();
                }
                depth += 1;
            }
            "}" => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    statement.clear();
                }
            }
            ";" if depth == 0 => {
                parse_declaration(&statement, uniforms, attributes);
                statement.clear();
            }
            _ if depth == 0 => statement.push(text),
            _ => {}
        }
    }
}

fn strip_directives(stripped: &str) -> String {
    let mut body = String::with_capacity(stripped.len());
    for line in stripped.lines() {
        if line.trim_start().starts_with('#') {
            body.push('\n');
        } else {
            body.push_str(line);
            body.push('\n');
        }
    }
    body
}

fn tokenize(source: &str) -> Vec<String> {
    let bytes = source.as_bytes();
    let mut tokens = Vec::new();
    let mut index = 0;
    while index < bytes.len() {
        let byte = bytes[index];
        if byte.is_ascii_whitespace() {
            index += 1;
        } else if is_ident_start(byte) {
            let start = index;
            index += 1;
            while index < bytes.len() && is_ident_continue(bytes[index]) {
                index += 1;
            }
            tokens.push(source[start..index].to_owned());
        } else {
            tokens.push(char::from(byte).to_string());
            index += 1;
        }
    }
    tokens
}

fn parse_declaration(
    tokens: &[&str],
    uniforms: &mut BTreeSet<String>,
    attributes: &mut BTreeSet<String>,
) {
    if tokens.len() < 3 {
        return;
    }
    let target = match tokens[0] {
        "uniform" => uniforms,
        "attribute" => attributes,
        _ => return,
    };
    if !is_identifier(tokens[1]) {
        return;
    }
    let mut index = 2;
    while index < tokens.len() {
        let Some(&name) = tokens.get(index) else {
            break;
        };
        if !is_identifier(name) {
            break;
        }
        index += 1;
        if tokens.get(index) == Some(&"[") {
            let mut brackets: usize = 1;
            index += 1;
            while index < tokens.len() && brackets > 0 {
                match tokens[index] {
                    "[" => brackets += 1,
                    "]" => brackets -= 1,
                    _ => {}
                }
                index += 1;
            }
        }
        if tokens.get(index) == Some(&"=") {
            let mut nested: usize = 0;
            index += 1;
            while index < tokens.len() {
                match tokens[index] {
                    "(" | "[" => nested += 1,
                    ")" | "]" => nested = nested.saturating_sub(1),
                    "," if nested == 0 => break,
                    _ => {}
                }
                index += 1;
            }
        }
        target.insert(name.to_owned());
        if tokens.get(index) == Some(&",") {
            index += 1;
        } else {
            break;
        }
    }
}

fn skip_whitespace(bytes: &[u8], index: &mut usize) {
    while *index < bytes.len() && bytes[*index].is_ascii_whitespace() {
        *index += 1;
    }
}

fn is_ident_start(byte: u8) -> bool {
    byte.is_ascii_alphabetic() || byte == b'_'
}

fn is_ident_continue(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

fn is_identifier(token: &str) -> bool {
    let bytes = token.as_bytes();
    bytes.first().copied().is_some_and(is_ident_start)
        && bytes.iter().skip(1).copied().all(is_ident_continue)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_shaders_validate_and_reflect() {
        let untextured = standard_material_shader(false);
        assert_eq!(untextured.name, "standard_untextured");
        untextured.validate().unwrap();
        let untextured_reflection = untextured.reflect().unwrap();
        assert_eq!(
            untextured_reflection.attributes,
            vec!["a_position".to_owned(), "a_uv".to_owned()]
        );
        assert_eq!(
            untextured_reflection.uniforms,
            vec![
                "u_albedo".to_owned(),
                "u_model".to_owned(),
                "u_projection".to_owned(),
                "u_view".to_owned(),
            ]
        );
        assert!(!untextured.fragment.contains("texture2D"));
        assert!(!untextured.fragment.contains("u_texture"));

        let textured = standard_material_shader(true);
        assert_eq!(textured.name, "standard_textured");
        textured.validate().unwrap();
        let textured_reflection = textured.reflect().unwrap();
        assert_eq!(
            textured_reflection.attributes,
            vec!["a_position".to_owned(), "a_uv".to_owned()]
        );
        assert_eq!(
            textured_reflection.uniforms,
            vec![
                "u_albedo".to_owned(),
                "u_model".to_owned(),
                "u_projection".to_owned(),
                "u_texture".to_owned(),
                "u_use_texture".to_owned(),
                "u_view".to_owned(),
            ]
        );
        assert!(textured.fragment.contains("texture2D(u_texture, v_uv)"));
        assert!(textured.vertex.contains("u_projection * u_view * u_model"));
        assert!(textured.fragment.contains("u_use_texture != 0"));
    }

    #[test]
    fn standard_shaders_are_deterministic() {
        assert_eq!(
            standard_material_shader(false),
            standard_material_shader(false)
        );
        assert_eq!(
            standard_material_shader(true),
            standard_material_shader(true)
        );
    }

    #[test]
    fn lit_shaders_validate_reflect_and_contain_lighting() {
        let untextured = standard_material_shader_lit(false);
        assert_eq!(untextured.name, "standard_lit_untextured");
        untextured.validate().unwrap();
        let reflection = untextured.reflect().unwrap();
        assert_eq!(
            reflection.attributes,
            vec![
                "a_normal".to_owned(),
                "a_position".to_owned(),
                "a_uv".to_owned()
            ]
        );
        assert_eq!(
            reflection.uniforms,
            vec![
                "u_albedo".to_owned(),
                "u_ambient".to_owned(),
                "u_light_color".to_owned(),
                "u_light_dir".to_owned(),
                "u_model".to_owned(),
                "u_projection".to_owned(),
                "u_view".to_owned(),
            ]
        );
        assert!(untextured.vertex.contains("attribute vec3 a_normal;"));
        assert!(untextured
            .vertex
            .contains("v_normal = mat3(u_model) * a_normal;"));
        assert!(untextured
            .fragment
            .contains("normalize(v_normal), normalize(u_light_dir)"));
        assert!(untextured
            .fragment
            .contains("color.rgb *= u_ambient + diff * u_light_color;"));
        assert!(!untextured.fragment.contains("texture2D"));
        assert!(!untextured.fragment.contains("u_texture"));

        let textured = standard_material_shader_lit(true);
        assert_eq!(textured.name, "standard_lit_textured");
        textured.validate().unwrap();
        let reflection = textured.reflect().unwrap();
        assert_eq!(
            reflection.attributes,
            vec![
                "a_normal".to_owned(),
                "a_position".to_owned(),
                "a_uv".to_owned()
            ]
        );
        assert_eq!(
            reflection.uniforms,
            vec![
                "u_albedo".to_owned(),
                "u_ambient".to_owned(),
                "u_light_color".to_owned(),
                "u_light_dir".to_owned(),
                "u_model".to_owned(),
                "u_projection".to_owned(),
                "u_texture".to_owned(),
                "u_use_texture".to_owned(),
                "u_view".to_owned(),
            ]
        );
        assert!(textured.fragment.contains("texture2D(u_texture, v_uv)"));
        assert!(textured.fragment.contains("u_use_texture != 0"));
        assert!(textured
            .fragment
            .contains("color.rgb *= u_ambient + diff * u_light_color;"));
    }

    #[test]
    fn lit_shaders_are_deterministic_and_register_in_library() {
        assert_eq!(
            standard_material_shader_lit(false),
            standard_material_shader_lit(false)
        );
        assert_eq!(
            standard_material_shader_lit(true),
            standard_material_shader_lit(true)
        );
        let mut library = ShaderLibrary::new();
        library
            .register(standard_material_shader_lit(false))
            .unwrap();
        library
            .register(standard_material_shader_lit(true))
            .unwrap();
        assert_eq!(
            library.names(),
            vec!["standard_lit_textured", "standard_lit_untextured"]
        );
        assert_eq!(
            library
                .get("standard_lit_textured")
                .map(|program| program.name.as_str()),
            Some("standard_lit_textured")
        );
        assert_eq!(
            library
                .get("standard_lit_untextured")
                .map(|program| program.name.as_str()),
            Some("standard_lit_untextured")
        );
    }

    #[test]
    fn rejects_empty_and_oversized_sources() {
        let err = ShaderProgram::new("empty", "", "void main() {}")
            .validate()
            .unwrap_err();
        assert_eq!(err, ShaderError::EmptySource);

        let whitespace = ShaderProgram::new("blank", "   \n\t", "void main() {}")
            .validate()
            .unwrap_err();
        assert_eq!(whitespace, ShaderError::EmptySource);

        let oversized = "a".repeat(MAX_SHADER_SOURCE_BYTES + 1);
        let err = ShaderProgram::new("big", oversized, "void main() {}")
            .validate()
            .unwrap_err();
        assert_eq!(
            err,
            ShaderError::SourceTooLarge {
                limit: MAX_SHADER_SOURCE_BYTES,
                actual: MAX_SHADER_SOURCE_BYTES + 1,
            }
        );
    }

    #[test]
    fn rejects_missing_unsupported_and_malformed_version() {
        let missing = ShaderProgram::new("missing", "void main() {}", "void main() {}")
            .validate()
            .unwrap_err();
        assert_eq!(missing, ShaderError::MissingVersion);

        let unsupported = ShaderProgram::new(
            "330",
            "#version 330\nvoid main() {}",
            "#version 330\nvoid main() {}",
        )
        .validate()
        .unwrap_err();
        assert_eq!(unsupported, ShaderError::UnsupportedVersion(330));

        let malformed = ShaderProgram::new(
            "malformed",
            "#version core\nvoid main() {}",
            "#version 120\nvoid main() {}",
        )
        .validate()
        .unwrap_err();
        assert_eq!(malformed, ShaderError::MalformedVersion);
    }

    #[test]
    fn accepts_supported_versions_and_comments() {
        for version in SUPPORTED_VERSIONS {
            let source = format!("#version {version}\nvoid main() {{}}\n");
            let program = ShaderProgram::new("ok", source.clone(), source);
            program.validate().unwrap();
        }
        let commented = ShaderProgram::new(
            "comment",
            "// header\n#version 120 /* block */\nvoid main() { /* } */ }\n",
            "#version 120\nvoid main() {}\n// trailing",
        );
        commented.validate().unwrap();
    }

    #[test]
    fn rejects_missing_main_and_unbalanced_braces() {
        let missing_main = ShaderProgram::new(
            "no-main",
            "#version 120\nvoid other() {}",
            "#version 120\nvoid main() {}",
        )
        .validate()
        .unwrap_err();
        assert_eq!(missing_main, ShaderError::MissingMain);

        let unclosed = ShaderProgram::new(
            "unclosed",
            "#version 120\nvoid main() {",
            "#version 120\nvoid main() {}",
        )
        .validate()
        .unwrap_err();
        assert_eq!(unclosed, ShaderError::UnbalancedBraces);

        let extra_close = ShaderProgram::new(
            "extra",
            "#version 120\nvoid main() {}",
            "#version 120\nvoid main() {} }",
        )
        .validate()
        .unwrap_err();
        assert_eq!(extra_close, ShaderError::UnbalancedBraces);
    }

    #[test]
    fn rejects_nul_invalid_characters_and_unterminated_comments() {
        let nul = ShaderProgram::new(
            "nul",
            "#version 120\nvoid main() {}\0",
            "#version 120\nvoid main() {}",
        )
        .validate()
        .unwrap_err();
        assert_eq!(
            nul,
            ShaderError::NulByte {
                offset: "#version 120\nvoid main() {}".len()
            }
        );

        let control = ShaderProgram::new(
            "control",
            "#version 120\nvoid main() {}\u{0001}",
            "#version 120\nvoid main() {}",
        )
        .validate()
        .unwrap_err();
        assert!(matches!(
            control,
            ShaderError::InvalidCharacter { byte: 0x01, .. }
        ));

        let non_ascii = ShaderProgram::new(
            "non-ascii",
            "#version 120\nvoid main() {}\u{00e9}",
            "#version 120\nvoid main() {}",
        )
        .validate()
        .unwrap_err();
        assert!(matches!(non_ascii, ShaderError::InvalidCharacter { .. }));

        let comment = ShaderProgram::new(
            "comment",
            "#version 120\n/* open\nvoid main() {}",
            "#version 120\nvoid main() {}",
        )
        .validate()
        .unwrap_err();
        assert_eq!(comment, ShaderError::UnterminatedComment);
    }

    #[test]
    fn reflects_handwritten_shader_deduplicates_and_sorts() {
        let vertex = "\
#version 120
attribute vec3 a_position;
attribute vec2 a_uv;
attribute vec3 a_position;
uniform mat4 u_model;
uniform float u_scale, u_bias;
uniform vec4 u_palette[4];
void main() {
    gl_Position = u_model * vec4(a_position * u_scale + u_bias, 1.0);
}
";
        let fragment = "\
#version 120
uniform mat4 u_model;
uniform vec4 u_tint;
varying vec2 v_uv;
void main() {
    gl_FragColor = u_tint * u_model[0];
}
";
        let program = ShaderProgram::new("handwritten", vertex, fragment);
        let reflection = program.reflect().unwrap();
        assert_eq!(
            reflection.attributes,
            vec!["a_position".to_owned(), "a_uv".to_owned(),]
        );
        assert_eq!(
            reflection.uniforms,
            vec![
                "u_bias".to_owned(),
                "u_model".to_owned(),
                "u_palette".to_owned(),
                "u_scale".to_owned(),
                "u_tint".to_owned(),
            ]
        );
    }

    #[test]
    fn reflection_rejects_invalid_shader() {
        let program = ShaderProgram::new(
            "bad",
            "#version 120\nvoid main() {",
            "#version 120\nvoid main() {}",
        );
        assert!(matches!(
            program.reflect(),
            Err(ShaderError::UnbalancedBraces)
        ));
    }

    #[test]
    fn library_registers_retrieves_and_sorts() {
        let mut library = ShaderLibrary::default();
        assert!(library.is_empty());
        assert_eq!(library.len(), 0);
        assert!(library.names().is_empty());

        library.register(standard_material_shader(true)).unwrap();
        library
            .register(ShaderProgram::new(
                "alpha",
                "#version 110\nvoid main() {}",
                "#version 110\nvoid main() {}",
            ))
            .unwrap();
        assert_eq!(library.len(), 2);
        assert!(!library.is_empty());
        assert_eq!(library.names(), vec!["alpha", "standard_textured"]);
        assert_eq!(
            library
                .get("standard_textured")
                .map(|program| program.name.as_str()),
            Some("standard_textured")
        );
        assert!(library.get("missing").is_none());

        let duplicate = library
            .register(ShaderProgram::new(
                "alpha",
                "#version 120\nvoid main() {}",
                "#version 120\nvoid main() {}",
            ))
            .unwrap_err();
        assert_eq!(duplicate, ShaderError::DuplicateName("alpha".to_owned()));
        assert_eq!(library.len(), 2);
    }

    #[test]
    fn library_rejects_invalid_program_without_mutation() {
        let mut library = ShaderLibrary::new();
        let invalid = ShaderProgram::new("broken", "void main() {}", "void main() {}");
        let error = library.register(invalid).unwrap_err();
        assert_eq!(error, ShaderError::MissingVersion);
        assert!(library.is_empty());
        assert!(library.get("broken").is_none());
    }
}
