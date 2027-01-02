//! GLSL-compatible shader source layer with validation, reflection, and a small library.
//!
//! This module is pure `std` Rust: it owns shader source text and metadata only. Backend
//! compilation and GPU resource binding stay in the platform renderer modules. The standard
//! material shaders mirror the fixed-function pipeline contract in [`crate::render`]: each
//! vertex carries a position and UV pair, and a material supplies albedo plus an optional
//! texture.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Maximum accepted source size for a single shader stage (256 KiB).
pub const MAX_SHADER_SOURCE_BYTES: usize = 256 * 1024;

/// GLSL versions accepted by [`ShaderProgram::validate`].
pub const SUPPORTED_VERSIONS: [u32; 3] = [110, 120, 330];

/// GPU skinning palette size for the GLSL 120/330 palette.
///
/// This is intentionally smaller than [`crate::skeleton::MAX_JOINTS`] (256): the CPU
/// skeleton allows up to 256 joints, but the GL2 uniform palette stays at 64 joints
/// for uniform-count safety. The renderer must reject meshes whose palette exceeds
/// this limit with a typed error. Lifting this limit requires the UBO/texture palette
/// extension (T-076); until then `SKINNED_MAX_JOINTS <= crate::skeleton::MAX_JOINTS`.
pub const SKINNED_MAX_JOINTS: usize = 64;

/// GPU skinning influence count supported by the standard skinned shaders.
///
/// Matches [`crate::skinning::MAX_INFLUENCES`] (8): the first four influences use
/// `a_joints`/`a_weights` and the second four use `a_joints2`/`a_weights2`.
/// Legacy four-influence meshes upload zero-filled second-block attributes and
/// render identically.
pub const SKINNED_MAX_INFLUENCES: usize = crate::skinning::MAX_INFLUENCES;

/// Errors produced by shader validation, reflection, and library registration.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ShaderError {
    /// The source is empty or contains only whitespace.
    EmptySource,
    /// The source exceeds [`MAX_SHADER_SOURCE_BYTES`].
    SourceTooLarge {
        /// Maximum accepted source size in bytes.
        limit: usize,
        /// Actual source size in bytes.
        actual: usize,
    },
    /// The source contains a NUL byte at the given byte offset.
    NulByte {
        /// Byte offset of the NUL byte.
        offset: usize,
    },
    /// The source contains a non-printable or non-ASCII byte.
    InvalidCharacter {
        /// Byte offset of the invalid byte.
        offset: usize,
        /// Invalid byte value.
        byte: u8,
    },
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
    /// A uniform name is declared with different GLSL types in the same program.
    ConflictingUniformType {
        /// Name of the conflicting uniform.
        name: String,
        /// Type seen on the first declaration.
        first: ShaderUniformKind,
        /// Type seen on the later conflicting declaration.
        second: ShaderUniformKind,
    },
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
                    "unsupported shader version {version}; expected 110, 120, or 330"
                )
            }
            Self::MissingMain => f.write_str("shader source does not define void main(...)"),
            Self::UnbalancedBraces => f.write_str("shader source has unbalanced braces"),
            Self::DuplicateName(name) => {
                write!(f, "shader library already contains program '{name}'")
            }
            Self::ConflictingUniformType {
                name,
                first,
                second,
            } => write!(
                f,
                "uniform '{name}' is declared with conflicting types {first} and {second}"
            ),
        }
    }
}

impl std::error::Error for ShaderError {}

/// Deterministic cache key for a compiled shader program.
///
/// The key is ordered so callers can keep it in a `BTreeMap` for deterministic
/// iteration. `version` is the GLSL version parsed from the vertex stage; the
/// fragment stage's `#version` directive is covered by `fragment_hash`.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct ShaderCacheKey {
    /// GLSL version declared by the vertex stage's leading `#version` directive.
    pub version: u32,
    /// Deterministic 64-bit hash of the vertex source text.
    pub vertex_hash: u64,
    /// Deterministic 64-bit hash of the fragment source text.
    pub fragment_hash: u64,
}

impl ShaderCacheKey {
    /// Validate `program` and derive its deterministic cache key.
    pub fn from_program(program: &ShaderProgram) -> Result<Self, ShaderError> {
        program.validate()?;
        let vertex = strip_comments(&program.vertex)?;
        let version = parse_version(&vertex)?;
        Ok(Self {
            version,
            vertex_hash: shader_source_hash(&program.vertex),
            fragment_hash: shader_source_hash(&program.fragment),
        })
    }
}

/// Deterministic 64-bit FNV-1a hash of shader source bytes.
///
/// This is a pure zero-dependency hash whose result is stable across runs and
/// platforms, which keeps [`ShaderCacheKey`] values deterministic.
pub fn shader_source_hash(source: &str) -> u64 {
    const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = FNV_OFFSET_BASIS;
    for &byte in source.as_bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// A named pair of vertex and fragment shader sources.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ShaderProgram {
    /// Program name.
    pub name: String,
    /// Vertex stage GLSL source.
    pub vertex: String,
    /// Fragment stage GLSL source.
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

    /// Derive the deterministic cache key for this program's source text.
    ///
    /// The key depends only on the GLSL version and the vertex/fragment source bytes,
    /// never on the program name or process state. Sources are validated first, so an
    /// invalid program returns the same [`ShaderError`] as [`Self::validate`].
    pub fn cache_key(&self) -> Result<ShaderCacheKey, ShaderError> {
        ShaderCacheKey::from_program(self)
    }

    /// Validate both shader stages.
    ///
    /// Validation requires non-empty, bounded, printable ASCII sources that begin with
    /// `#version 110` or `#version 120`, define `void main(...)`, and have balanced braces.
    pub fn validate(&self) -> Result<(), ShaderError> {
        validate_source(&self.vertex)?;
        validate_source(&self.fragment)
    }

    /// Validate the program and return sorted, deduplicated typed reflection data.
    ///
    /// Declarations are parsed from top-level statements in both stages; array suffixes and
    /// initializers are ignored, and names are sorted lexicographically for deterministic
    /// output. Uniforms declared in both stages appear once and must use the same GLSL type;
    /// a conflicting redeclaration returns [`ShaderError::ConflictingUniformType`].
    pub fn reflect(&self) -> Result<ShaderReflection, ShaderError> {
        self.validate()?;
        let mut uniforms: BTreeMap<String, ShaderUniformKind> = BTreeMap::new();
        let mut attributes = BTreeSet::new();
        let vertex = strip_comments(&self.vertex)?;
        let fragment = strip_comments(&self.fragment)?;
        collect_declarations(&vertex, true, &mut uniforms, &mut attributes)?;
        collect_declarations(&fragment, false, &mut uniforms, &mut attributes)?;
        let uniform_names = uniforms.keys().cloned().collect();
        let uniform_types = uniforms
            .into_iter()
            .map(|(name, kind)| ShaderUniform { name, kind })
            .collect();
        Ok(ShaderReflection {
            uniforms: uniform_names,
            attributes: attributes.into_iter().collect(),
            uniform_types,
        })
    }
}

/// GLSL uniform types recognized by shader reflection.
///
/// The mapping covers the GLSL 120 scalar, vector, matrix, and sampler types used by the
/// standard material shaders. Any other declaration type is represented as [`Self::Other`]
/// so reflection never rejects a syntactically valid declaration it does not model.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum ShaderUniformKind {
    /// `float`
    Float,
    /// `vec2`
    Vec2,
    /// `vec3`
    Vec3,
    /// `vec4`
    Vec4,
    /// `int`
    Int,
    /// `bool`
    Bool,
    /// `mat2`
    Mat2,
    /// `mat3`
    Mat3,
    /// `mat4`
    Mat4,
    /// `sampler2D`
    Sampler2D,
    /// `samplerCube`
    SamplerCube,
    /// Any GLSL type not modeled by the typed reflection.
    Other,
}

impl ShaderUniformKind {
    /// Map a GLSL type token (for example `vec4` or `sampler2D`) to a uniform kind.
    ///
    /// Unrecognized type names map to [`Self::Other`].
    #[must_use]
    pub fn from_glsl(type_name: &str) -> Self {
        match type_name {
            "float" => Self::Float,
            "vec2" => Self::Vec2,
            "vec3" => Self::Vec3,
            "vec4" => Self::Vec4,
            "int" => Self::Int,
            "bool" => Self::Bool,
            "mat2" => Self::Mat2,
            "mat3" => Self::Mat3,
            "mat4" => Self::Mat4,
            "sampler2D" => Self::Sampler2D,
            "samplerCube" => Self::SamplerCube,
            _ => Self::Other,
        }
    }

    /// Canonical GLSL type name for this kind, or `other` for [`Self::Other`].
    #[must_use]
    pub const fn glsl_name(self) -> &'static str {
        match self {
            Self::Float => "float",
            Self::Vec2 => "vec2",
            Self::Vec3 => "vec3",
            Self::Vec4 => "vec4",
            Self::Int => "int",
            Self::Bool => "bool",
            Self::Mat2 => "mat2",
            Self::Mat3 => "mat3",
            Self::Mat4 => "mat4",
            Self::Sampler2D => "sampler2D",
            Self::SamplerCube => "samplerCube",
            Self::Other => "other",
        }
    }
}

impl fmt::Display for ShaderUniformKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.glsl_name())
    }
}

/// A reflected uniform name paired with its GLSL type.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct ShaderUniform {
    /// Declared uniform name.
    pub name: String,
    /// Declared GLSL type.
    pub kind: ShaderUniformKind,
}

/// Names and types of uniforms and attribute names discovered in a shader program.
///
/// `uniform_types` is sorted by name and deduplicated, and `uniforms` always equals the
/// names of `uniform_types` in the same order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ShaderReflection {
    /// Sorted, deduplicated uniform names (mirrors `uniform_types`).
    pub uniforms: Vec<String>,
    /// Sorted, deduplicated attribute names.
    pub attributes: Vec<String>,
    /// Sorted, deduplicated typed uniforms.
    pub uniform_types: Vec<ShaderUniform>,
}

impl ShaderReflection {
    /// Look up the reflected GLSL type of `name`, or `None` when it is not declared.
    #[must_use]
    pub fn uniform_kind(&self, name: &str) -> Option<ShaderUniformKind> {
        self.uniform_types
            .binary_search_by(|uniform| uniform.name.as_str().cmp(name))
            .ok()
            .and_then(|index| self.uniform_types.get(index))
            .map(|uniform| uniform.kind)
    }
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
/// variants `u_texture`/`u_use_texture`) and adds attribute `a_normal` (`vec3`), varyings
/// `v_normal` and `v_world_pos`, and the Lambert uniforms `u_light_dir`, `u_light_color`,
/// and `u_ambient` (`vec3`). The vertex stage transforms normals with `mat3(u_model)`,
/// which assumes a rigid model matrix (rotation and translation from GA motors, without
/// scale), and passes the model-space position as `v_world_pos` for point-light
/// attenuation. The fragment stage modulates RGB by
/// `u_ambient + max(dot(normalize(v_normal), normalize(u_light_dir)), 0.0) * u_light_color`
/// plus the point-light contributions, and additionally declares the point light
/// uniforms `u_point_pos[16]` (`vec4`, xyz + range), `u_point_color[16]` (`vec4`, rgb +
/// 1.0), and `u_point_light_count` (`int`). The loop is the fixed GLSL 120 form
/// `for (int i = 0; i < 16; i++) { if (i < u_point_light_count) { ... } }`.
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
varying vec3 v_world_pos;
void main() {
    v_uv = a_uv;
    v_normal = mat3(u_model) * a_normal;
    v_world_pos = (u_model * vec4(a_position, 1.0)).xyz;
    gl_Position = u_projection * u_view * u_model * vec4(a_position, 1.0);
}
";

const LIT_TEXTURED_FRAGMENT: &str = "\
#version 120
varying vec2 v_uv;
varying vec3 v_normal;
varying vec3 v_world_pos;
uniform vec4 u_albedo;
uniform sampler2D u_texture;
uniform int u_use_texture;
uniform vec3 u_light_dir;
uniform vec3 u_light_color;
uniform vec3 u_ambient;
uniform vec4 u_point_pos[16];
uniform vec4 u_point_color[16];
uniform int u_point_light_count;
void main() {
    vec4 color = u_albedo;
    if (u_use_texture != 0) {
        color *= texture2D(u_texture, v_uv);
    }
    vec3 lit = u_ambient
        + max(dot(normalize(v_normal), normalize(u_light_dir)), 0.0) * u_light_color;
    for (int i = 0; i < 16; i++) {
        if (i < u_point_light_count) {
            vec3 to = u_point_pos[i].xyz - v_world_pos;
            float dist = length(to);
            float range = max(u_point_pos[i].w, 1e-4);
            float att = max(0.0, 1.0 - dist / range);
            att = att * att;
            float diff = max(dot(normalize(v_normal), to / max(dist, 1e-5)), 0.0);
            lit += diff * u_point_color[i].rgb * att;
        }
    }
    color.rgb *= lit;
    gl_FragColor = color;
}
";

const LIT_UNTEXTURED_FRAGMENT: &str = "\
#version 120
varying vec2 v_uv;
varying vec3 v_normal;
varying vec3 v_world_pos;
uniform vec4 u_albedo;
uniform vec3 u_light_dir;
uniform vec3 u_light_color;
uniform vec3 u_ambient;
uniform vec4 u_point_pos[16];
uniform vec4 u_point_color[16];
uniform int u_point_light_count;
void main() {
    vec4 color = u_albedo;
    vec3 lit = u_ambient
        + max(dot(normalize(v_normal), normalize(u_light_dir)), 0.0) * u_light_color;
    for (int i = 0; i < 16; i++) {
        if (i < u_point_light_count) {
            vec3 to = u_point_pos[i].xyz - v_world_pos;
            float dist = length(to);
            float range = max(u_point_pos[i].w, 1e-4);
            float att = max(0.0, 1.0 - dist / range);
            att = att * att;
            float diff = max(dot(normalize(v_normal), to / max(dist, 1e-5)), 0.0);
            lit += diff * u_point_color[i].rgb * att;
        }
    }
    color.rgb *= lit;
    gl_FragColor = color;
}
";

/// Build the deterministic GLSL 120 metallic-roughness PBR lit material program.
///
/// The program keeps the [`standard_material_shader_lit`] contract: attributes `a_position`,
/// `a_uv`, `a_normal`; uniforms `u_projection`, `u_view`, `u_model`, `u_albedo`, textured
/// `u_texture`/`u_use_texture`, `u_light_dir`, `u_light_color`, `u_ambient`,
/// `u_point_pos[16]` (`vec4`, xyz + range), `u_point_color[16]` (`vec4`, rgb + alpha), and
/// `u_point_light_count` (`int`). The fragment stage adds `u_metallic` (`float` in `[0, 1]`),
/// `u_roughness` (`float` clamped to `[0.04, 1]`), `u_emissive` (`vec3`, non-negative), and
/// the optional glTF PBR texture-map inputs `u_metallic_roughness_map`/`u_emissive_map`/
/// `u_occlusion_map` (`sampler2D`) guarded by `u_has_mr_map`/`u_has_emissive_map`/
/// `u_has_occlusion_map` (`int`, `0` = ignore the map so untextured output is unchanged).
/// When enabled, metallic is `u_metallic * sample.B`, roughness is
/// `clamp(u_roughness * sample.G, 0.04, 1)`, emissive is
/// `max(u_emissive * max(sample.rgb, 0), 0)`, and occlusion scales only ambient light by
/// `clamp(sample.R, 0, 1)`. Normal maps are not sampled (no tangent attributes).
///
/// The fragment stage also declares the uniform-controlled color grade block
/// (`u_grade_enabled`, `u_exposure_ev`, `u_tone_map`, `u_gamma`, `u_contrast`,
/// `u_saturation`, `u_temperature`, `u_tint`, `u_vignette`, `u_viewport`) matching
/// `render::ColorGradeSettings::apply_linear_rgb`. When `u_grade_enabled == 0` the shader
/// returns the unmodified legacy PBR colour/alpha byte-for-byte; when enabled the grade
/// runs on linear RGB before output while alpha is preserved.
///
/// Shading is Cook-Torrance GGX specular + Lambert diffuse with Fresnel-Schlick (`f0 =
/// mix(0.04, base_color, metallic)`), ambient diffuse, emissive, one directional light, and
/// up to 16 point lights using the same `(max(0, 1 - dist / range))^2` attenuation loop as
/// [`standard_material_shader_lit`]. The view direction is derived in world space from the
/// rigid orthonormal `u_view` matrix (camera position `-R^T * t`), so no extra camera uniform
/// is required. Fresnel uses multiplication instead of `pow` on non-negative bases, all
/// divisions are clamped, zero-length normals fall back to `(0, 1, 0)`, and zero-length view
/// or light directions skip their contribution. Names are `standard_pbr_lit_untextured` and
/// `standard_pbr_lit_textured`.
#[must_use]
pub fn standard_material_shader_pbr_lit(use_texture: bool) -> ShaderProgram {
    let (name, fragment) = if use_texture {
        ("standard_pbr_lit_textured", PBR_LIT_120_TEXTURED_FRAGMENT)
    } else {
        (
            "standard_pbr_lit_untextured",
            PBR_LIT_120_UNTEXTURED_FRAGMENT,
        )
    };
    ShaderProgram {
        name: name.to_owned(),
        vertex: STANDARD_LIT_VERTEX.to_owned(),
        fragment: fragment.to_owned(),
    }
}

/// Build the deterministic GLSL 330 core-style metallic-roughness PBR lit program.
///
/// Same public contract and shading formula as [`standard_material_shader_pbr_lit`], expressed
/// in GLSL 3.30 (`in`/`out` instead of `attribute`/`varying`, `texture()` instead of
/// `texture2D`, `fragColor` output). Names are `standard_pbr_lit_untextured_330` and
/// `standard_pbr_lit_textured_330`. The runtime may still prefer the 120 variant depending on
/// context; this is an explicit source branch.
#[must_use]
pub fn standard_material_shader_pbr_lit_330(use_texture: bool) -> ShaderProgram {
    let (name, fragment) = if use_texture {
        (
            "standard_pbr_lit_textured_330",
            PBR_LIT_330_TEXTURED_FRAGMENT,
        )
    } else {
        (
            "standard_pbr_lit_untextured_330",
            PBR_LIT_330_UNTEXTURED_FRAGMENT,
        )
    };
    ShaderProgram {
        name: name.to_owned(),
        vertex: STANDARD_LIT_VERTEX_330.to_owned(),
        fragment: fragment.to_owned(),
    }
}

const STANDARD_LIT_VERTEX_330: &str = "\
#version 330
in vec3 a_position;
in vec2 a_uv;
in vec3 a_normal;
uniform mat4 u_projection;
uniform mat4 u_view;
uniform mat4 u_model;
out vec2 v_uv;
out vec3 v_normal;
out vec3 v_world_pos;
void main() {
    v_uv = a_uv;
    v_normal = mat3(u_model) * a_normal;
    v_world_pos = (u_model * vec4(a_position, 1.0)).xyz;
    gl_Position = u_projection * u_view * u_model * vec4(a_position, 1.0);
}
";

const PBR_LIT_120_UNTEXTURED_FRAGMENT: &str = "\
#version 120
varying vec2 v_uv;
varying vec3 v_normal;
varying vec3 v_world_pos;
uniform mat4 u_view;
uniform vec4 u_albedo;
uniform float u_metallic;
uniform float u_roughness;
uniform vec3 u_emissive;
uniform sampler2D u_metallic_roughness_map;
uniform sampler2D u_emissive_map;
uniform sampler2D u_occlusion_map;
uniform int u_has_mr_map;
uniform int u_has_emissive_map;
uniform int u_has_occlusion_map;
// Color grading / tone mapping uniforms (disabled when u_grade_enabled == 0).
uniform int u_grade_enabled;
uniform float u_exposure_ev;
uniform int u_tone_map;
uniform float u_gamma;
uniform float u_contrast;
uniform float u_saturation;
uniform float u_temperature;
uniform float u_tint;
uniform float u_vignette;
uniform vec2 u_viewport;
// Sample optional glTF PBR maps: MR G=roughness/B=metallic, emissive RGB, occlusion R.
void pbr_apply_texture_maps(vec2 uv, float metallic_factor, float roughness_factor, out float metallic, out float roughness, out vec3 emissive, out float occlusion) {
    metallic = metallic_factor;
    roughness = roughness_factor;
    if (u_has_mr_map != 0) {
        vec4 mr = texture2D(u_metallic_roughness_map, uv);
        roughness = clamp(roughness_factor * clamp(mr.g, 0.0, 1.0), 0.04, 1.0);
        metallic = clamp(metallic_factor * clamp(mr.b, 0.0, 1.0), 0.0, 1.0);
    }
    emissive = max(u_emissive, vec3(0.0, 0.0, 0.0));
    if (u_has_emissive_map != 0) {
        vec3 emissive_sample = max(texture2D(u_emissive_map, uv).rgb, vec3(0.0, 0.0, 0.0));
        emissive = max(emissive * emissive_sample, vec3(0.0, 0.0, 0.0));
    }
    occlusion = 1.0;
    if (u_has_occlusion_map != 0) {
        occlusion = clamp(texture2D(u_occlusion_map, uv).r, 0.0, 1.0);
    }
}
uniform vec3 u_light_dir;
uniform vec3 u_light_color;
uniform vec3 u_ambient;
uniform vec4 u_point_pos[16];
uniform vec4 u_point_color[16];
uniform int u_point_light_count;
const float PBR_PI = 3.141592653589793;
const float PBR_MIN_ROUGHNESS = 0.04;
const float PBR_MAX_ROUGHNESS = 1.0;
const float PBR_DIELECTRIC_F0 = 0.04;
// GGX / Trowbridge-Reitz normal distribution.
float ggx_distribution(float n_dot_h, float roughness) {
    float r = clamp(roughness, PBR_MIN_ROUGHNESS, PBR_MAX_ROUGHNESS);
    float a = r * r;
    float a2 = a * a;
    float denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PBR_PI * denom * denom, 1e-20);
}
// Schlick-GGX geometry term (Smith, direct lighting).
float geometry_schlick_ggx(float n_dot_x, float roughness) {
    float r = clamp(roughness, PBR_MIN_ROUGHNESS, PBR_MAX_ROUGHNESS);
    float k = (r + 1.0) * (r + 1.0) / 8.0;
    return n_dot_x / max(n_dot_x * (1.0 - k) + k, 1e-8);
}
float geometry_smith_schlick(float n_dot_v, float n_dot_l, float roughness) {
    return geometry_schlick_ggx(max(n_dot_v, 0.0), roughness)
        * geometry_schlick_ggx(max(n_dot_l, 0.0), roughness);
}
// Fresnel-Schlick without pow on potentially negative bases.
vec3 fresnel_schlick(float cos_theta, vec3 f0) {
    float c = clamp(1.0 - clamp(cos_theta, 0.0, 1.0), 0.0, 1.0);
    float c2 = c * c;
    float c5 = c2 * c2 * c;
    return f0 + (vec3(1.0, 1.0, 1.0) - f0) * c5;
}
// Cook-Torrance GGX specular plus Lambert diffuse for one light.
vec3 pbr_brdf(vec3 n, vec3 l, vec3 v, vec3 base_color, float metallic, float roughness, vec3 f0, vec3 light_color) {
    float n_dot_l = dot(n, l);
    if (n_dot_l <= 0.0) {
        return vec3(0.0, 0.0, 0.0);
    }
    float n_dot_v = dot(n, v);
    if (n_dot_v <= 0.0) {
        return vec3(0.0, 0.0, 0.0);
    }
    vec3 half_sum = l + v;
    float half_len = length(half_sum);
    if (half_len <= 1e-6) {
        return vec3(0.0, 0.0, 0.0);
    }
    vec3 h = half_sum / half_len;
    float n_dot_h = max(dot(n, h), 0.0);
    float v_dot_h = max(dot(v, h), 0.0);
    float r = clamp(roughness, PBR_MIN_ROUGHNESS, PBR_MAX_ROUGHNESS);
    float m = clamp(metallic, 0.0, 1.0);
    float d = ggx_distribution(n_dot_h, r);
    float g = geometry_smith_schlick(n_dot_v, n_dot_l, r);
    vec3 f = fresnel_schlick(v_dot_h, f0);
    vec3 specular = (d * g) * f / max(4.0 * n_dot_v * n_dot_l, 1e-4);
    vec3 kd = (vec3(1.0, 1.0, 1.0) - f) * (1.0 - m);
    vec3 diffuse = kd * base_color / PBR_PI;
    return (diffuse + specular) * light_color * n_dot_l;
}
// Color grade and tone mapping matching render::ColorGradeSettings::apply_linear_rgb.
float pbr_grade_aces(float x) {
    float numerator = x * (2.51 * x + 0.03);
    float denominator = x * (2.43 * x + 0.59) + 0.14;
    if (abs(denominator) <= 1.1920929e-7) {
        return 0.0;
    }
    return clamp(numerator / denominator, 0.0, 1.0);
}
float pbr_grade_neutral(float x) {
    float numerator = x * (1.0 + x / 4.0);
    float denominator = 1.0 + x;
    if (denominator <= 0.0) {
        return 0.0;
    }
    return clamp(numerator / denominator, 0.0, 1.0);
}
float pbr_grade_uncharted2(float x) {
    float a = 0.15;
    float b = 0.50;
    float c = 0.10;
    float d = 0.20;
    float e = 0.02;
    float f = 0.30;
    return ((x * (a * x + c * b) + d * e) / (x * (a * x + b) + d * f)) - e / f;
}
float pbr_grade_filmic(float x) {
    float curr = pbr_grade_uncharted2(2.0 * x);
    float white_scale = 1.0 / pbr_grade_uncharted2(11.2);
    return clamp(curr * white_scale, 0.0, 1.0);
}
float pbr_grade_tonemap_channel(float value) {
    float x = max(value, 0.0);
    float mapped;
    if (u_tone_map == 0) {
        mapped = clamp(x, 0.0, 1.0);
    } else if (u_tone_map == 1) {
        mapped = x / (1.0 + x);
    } else if (u_tone_map == 2) {
        mapped = pbr_grade_aces(x);
    } else if (u_tone_map == 3) {
        mapped = pbr_grade_neutral(x);
    } else if (u_tone_map == 4) {
        mapped = pbr_grade_filmic(x);
    } else {
        mapped = clamp(x, 0.0, 1.0);
    }
    return clamp(mapped, 0.0, 1.0);
}
vec3 pbr_grade_color(vec3 rgb) {
    vec3 graded = rgb * pow(2.0, u_exposure_ev);
    float r_gain = max(1.0 + u_temperature * 0.25 - u_tint * 0.1, 0.0);
    float g_gain = max(1.0 + u_tint * 0.25, 0.0);
    float b_gain = max(1.0 - u_temperature * 0.25 - u_tint * 0.1, 0.0);
    graded *= vec3(r_gain, g_gain, b_gain);
    graded = (graded - vec3(0.18, 0.18, 0.18)) * u_contrast + vec3(0.18, 0.18, 0.18);
    float luma = dot(graded, vec3(0.2126, 0.7152, 0.0722));
    graded = vec3(luma, luma, luma) + (graded - vec3(luma, luma, luma)) * u_saturation;
    if (u_vignette > 0.0) {
        vec2 uv = gl_FragCoord.xy / max(u_viewport, vec2(1.0, 1.0));
        vec2 delta = uv - vec2(0.5, 0.5);
        float dist = sqrt(delta.x * delta.x + delta.y * delta.y) * 1.41421356;
        float factor = clamp(1.0 - u_vignette * dist * dist, 0.0, 1.0);
        graded *= factor;
    }
    graded = max(graded, vec3(0.0, 0.0, 0.0));
    vec3 mapped = vec3(
        pbr_grade_tonemap_channel(graded.r),
        pbr_grade_tonemap_channel(graded.g),
        pbr_grade_tonemap_channel(graded.b)
    );
    float inv_gamma = 1.0 / max(u_gamma, 0.1);
    vec3 encoded = pow(
        clamp(mapped, vec3(0.0, 0.0, 0.0), vec3(1.0, 1.0, 1.0)),
        vec3(inv_gamma, inv_gamma, inv_gamma)
    );
    return clamp(encoded, vec3(0.0, 0.0, 0.0), vec3(1.0, 1.0, 1.0));
}
void main() {
    vec4 color = u_albedo;
    vec3 base_color = color.rgb;
    float metallic = 0.0;
    float roughness = PBR_MIN_ROUGHNESS;
    vec3 emissive = vec3(0.0, 0.0, 0.0);
    float occlusion = 1.0;
    pbr_apply_texture_maps(v_uv, clamp(u_metallic, 0.0, 1.0), clamp(u_roughness, PBR_MIN_ROUGHNESS, PBR_MAX_ROUGHNESS), metallic, roughness, emissive, occlusion);
    vec3 n = vec3(0.0, 1.0, 0.0);
    float normal_len = length(v_normal);
    if (normal_len > 1e-6) {
        n = normalize(v_normal);
    }
    mat3 view_rot = mat3(u_view);
    vec3 view_t = u_view[3].xyz;
    vec3 camera_pos = -(view_rot[0] * view_t.x + view_rot[1] * view_t.y + view_rot[2] * view_t.z);
    vec3 to_view = camera_pos - v_world_pos;
    float view_len = length(to_view);
    vec3 view_dir = view_len > 1e-6 ? to_view / view_len : n;
    vec3 f0 = mix(vec3(PBR_DIELECTRIC_F0, PBR_DIELECTRIC_F0, PBR_DIELECTRIC_F0), base_color, metallic);
    vec3 lit = u_ambient * base_color * occlusion + emissive;
    float light_len = length(u_light_dir);
    if (light_len > 1e-6) {
        lit += pbr_brdf(n, u_light_dir / light_len, view_dir, base_color, metallic, roughness, f0, u_light_color);
    }
    for (int i = 0; i < 16; i++) {
        if (i < u_point_light_count) {
            vec3 to = u_point_pos[i].xyz - v_world_pos;
            float dist = length(to);
            float range = max(u_point_pos[i].w, 1e-4);
            float att = max(0.0, 1.0 - dist / range);
            att = att * att;
            if (dist > 1e-5 && att > 0.0) {
                vec3 point_color = u_point_color[i].rgb * att;
                lit += pbr_brdf(n, to / dist, view_dir, base_color, metallic, roughness, f0, point_color);
            }
        }
    }
    color.rgb = lit;
    if (u_grade_enabled != 0) {
        color.rgb = pbr_grade_color(color.rgb);
    }
    gl_FragColor = color;
}
";

const PBR_LIT_120_TEXTURED_FRAGMENT: &str = "\
#version 120
varying vec2 v_uv;
varying vec3 v_normal;
varying vec3 v_world_pos;
uniform mat4 u_view;
uniform vec4 u_albedo;
uniform sampler2D u_texture;
uniform int u_use_texture;
uniform float u_metallic;
uniform float u_roughness;
uniform vec3 u_emissive;
uniform sampler2D u_metallic_roughness_map;
uniform sampler2D u_emissive_map;
uniform sampler2D u_occlusion_map;
uniform int u_has_mr_map;
uniform int u_has_emissive_map;
uniform int u_has_occlusion_map;
// Color grading / tone mapping uniforms (disabled when u_grade_enabled == 0).
uniform int u_grade_enabled;
uniform float u_exposure_ev;
uniform int u_tone_map;
uniform float u_gamma;
uniform float u_contrast;
uniform float u_saturation;
uniform float u_temperature;
uniform float u_tint;
uniform float u_vignette;
uniform vec2 u_viewport;
// Sample optional glTF PBR maps: MR G=roughness/B=metallic, emissive RGB, occlusion R.
void pbr_apply_texture_maps(vec2 uv, float metallic_factor, float roughness_factor, out float metallic, out float roughness, out vec3 emissive, out float occlusion) {
    metallic = metallic_factor;
    roughness = roughness_factor;
    if (u_has_mr_map != 0) {
        vec4 mr = texture2D(u_metallic_roughness_map, uv);
        roughness = clamp(roughness_factor * clamp(mr.g, 0.0, 1.0), 0.04, 1.0);
        metallic = clamp(metallic_factor * clamp(mr.b, 0.0, 1.0), 0.0, 1.0);
    }
    emissive = max(u_emissive, vec3(0.0, 0.0, 0.0));
    if (u_has_emissive_map != 0) {
        vec3 emissive_sample = max(texture2D(u_emissive_map, uv).rgb, vec3(0.0, 0.0, 0.0));
        emissive = max(emissive * emissive_sample, vec3(0.0, 0.0, 0.0));
    }
    occlusion = 1.0;
    if (u_has_occlusion_map != 0) {
        occlusion = clamp(texture2D(u_occlusion_map, uv).r, 0.0, 1.0);
    }
}
uniform vec3 u_light_dir;
uniform vec3 u_light_color;
uniform vec3 u_ambient;
uniform vec4 u_point_pos[16];
uniform vec4 u_point_color[16];
uniform int u_point_light_count;
const float PBR_PI = 3.141592653589793;
const float PBR_MIN_ROUGHNESS = 0.04;
const float PBR_MAX_ROUGHNESS = 1.0;
const float PBR_DIELECTRIC_F0 = 0.04;
// GGX / Trowbridge-Reitz normal distribution.
float ggx_distribution(float n_dot_h, float roughness) {
    float r = clamp(roughness, PBR_MIN_ROUGHNESS, PBR_MAX_ROUGHNESS);
    float a = r * r;
    float a2 = a * a;
    float denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PBR_PI * denom * denom, 1e-20);
}
// Schlick-GGX geometry term (Smith, direct lighting).
float geometry_schlick_ggx(float n_dot_x, float roughness) {
    float r = clamp(roughness, PBR_MIN_ROUGHNESS, PBR_MAX_ROUGHNESS);
    float k = (r + 1.0) * (r + 1.0) / 8.0;
    return n_dot_x / max(n_dot_x * (1.0 - k) + k, 1e-8);
}
float geometry_smith_schlick(float n_dot_v, float n_dot_l, float roughness) {
    return geometry_schlick_ggx(max(n_dot_v, 0.0), roughness)
        * geometry_schlick_ggx(max(n_dot_l, 0.0), roughness);
}
// Fresnel-Schlick without pow on potentially negative bases.
vec3 fresnel_schlick(float cos_theta, vec3 f0) {
    float c = clamp(1.0 - clamp(cos_theta, 0.0, 1.0), 0.0, 1.0);
    float c2 = c * c;
    float c5 = c2 * c2 * c;
    return f0 + (vec3(1.0, 1.0, 1.0) - f0) * c5;
}
// Cook-Torrance GGX specular plus Lambert diffuse for one light.
vec3 pbr_brdf(vec3 n, vec3 l, vec3 v, vec3 base_color, float metallic, float roughness, vec3 f0, vec3 light_color) {
    float n_dot_l = dot(n, l);
    if (n_dot_l <= 0.0) {
        return vec3(0.0, 0.0, 0.0);
    }
    float n_dot_v = dot(n, v);
    if (n_dot_v <= 0.0) {
        return vec3(0.0, 0.0, 0.0);
    }
    vec3 half_sum = l + v;
    float half_len = length(half_sum);
    if (half_len <= 1e-6) {
        return vec3(0.0, 0.0, 0.0);
    }
    vec3 h = half_sum / half_len;
    float n_dot_h = max(dot(n, h), 0.0);
    float v_dot_h = max(dot(v, h), 0.0);
    float r = clamp(roughness, PBR_MIN_ROUGHNESS, PBR_MAX_ROUGHNESS);
    float m = clamp(metallic, 0.0, 1.0);
    float d = ggx_distribution(n_dot_h, r);
    float g = geometry_smith_schlick(n_dot_v, n_dot_l, r);
    vec3 f = fresnel_schlick(v_dot_h, f0);
    vec3 specular = (d * g) * f / max(4.0 * n_dot_v * n_dot_l, 1e-4);
    vec3 kd = (vec3(1.0, 1.0, 1.0) - f) * (1.0 - m);
    vec3 diffuse = kd * base_color / PBR_PI;
    return (diffuse + specular) * light_color * n_dot_l;
}
// Color grade and tone mapping matching render::ColorGradeSettings::apply_linear_rgb.
float pbr_grade_aces(float x) {
    float numerator = x * (2.51 * x + 0.03);
    float denominator = x * (2.43 * x + 0.59) + 0.14;
    if (abs(denominator) <= 1.1920929e-7) {
        return 0.0;
    }
    return clamp(numerator / denominator, 0.0, 1.0);
}
float pbr_grade_neutral(float x) {
    float numerator = x * (1.0 + x / 4.0);
    float denominator = 1.0 + x;
    if (denominator <= 0.0) {
        return 0.0;
    }
    return clamp(numerator / denominator, 0.0, 1.0);
}
float pbr_grade_uncharted2(float x) {
    float a = 0.15;
    float b = 0.50;
    float c = 0.10;
    float d = 0.20;
    float e = 0.02;
    float f = 0.30;
    return ((x * (a * x + c * b) + d * e) / (x * (a * x + b) + d * f)) - e / f;
}
float pbr_grade_filmic(float x) {
    float curr = pbr_grade_uncharted2(2.0 * x);
    float white_scale = 1.0 / pbr_grade_uncharted2(11.2);
    return clamp(curr * white_scale, 0.0, 1.0);
}
float pbr_grade_tonemap_channel(float value) {
    float x = max(value, 0.0);
    float mapped;
    if (u_tone_map == 0) {
        mapped = clamp(x, 0.0, 1.0);
    } else if (u_tone_map == 1) {
        mapped = x / (1.0 + x);
    } else if (u_tone_map == 2) {
        mapped = pbr_grade_aces(x);
    } else if (u_tone_map == 3) {
        mapped = pbr_grade_neutral(x);
    } else if (u_tone_map == 4) {
        mapped = pbr_grade_filmic(x);
    } else {
        mapped = clamp(x, 0.0, 1.0);
    }
    return clamp(mapped, 0.0, 1.0);
}
vec3 pbr_grade_color(vec3 rgb) {
    vec3 graded = rgb * pow(2.0, u_exposure_ev);
    float r_gain = max(1.0 + u_temperature * 0.25 - u_tint * 0.1, 0.0);
    float g_gain = max(1.0 + u_tint * 0.25, 0.0);
    float b_gain = max(1.0 - u_temperature * 0.25 - u_tint * 0.1, 0.0);
    graded *= vec3(r_gain, g_gain, b_gain);
    graded = (graded - vec3(0.18, 0.18, 0.18)) * u_contrast + vec3(0.18, 0.18, 0.18);
    float luma = dot(graded, vec3(0.2126, 0.7152, 0.0722));
    graded = vec3(luma, luma, luma) + (graded - vec3(luma, luma, luma)) * u_saturation;
    if (u_vignette > 0.0) {
        vec2 uv = gl_FragCoord.xy / max(u_viewport, vec2(1.0, 1.0));
        vec2 delta = uv - vec2(0.5, 0.5);
        float dist = sqrt(delta.x * delta.x + delta.y * delta.y) * 1.41421356;
        float factor = clamp(1.0 - u_vignette * dist * dist, 0.0, 1.0);
        graded *= factor;
    }
    graded = max(graded, vec3(0.0, 0.0, 0.0));
    vec3 mapped = vec3(
        pbr_grade_tonemap_channel(graded.r),
        pbr_grade_tonemap_channel(graded.g),
        pbr_grade_tonemap_channel(graded.b)
    );
    float inv_gamma = 1.0 / max(u_gamma, 0.1);
    vec3 encoded = pow(
        clamp(mapped, vec3(0.0, 0.0, 0.0), vec3(1.0, 1.0, 1.0)),
        vec3(inv_gamma, inv_gamma, inv_gamma)
    );
    return clamp(encoded, vec3(0.0, 0.0, 0.0), vec3(1.0, 1.0, 1.0));
}
void main() {
    vec4 color = u_albedo;
    if (u_use_texture != 0) {
        color *= texture2D(u_texture, v_uv);
    }
    vec3 base_color = color.rgb;
    float metallic = 0.0;
    float roughness = PBR_MIN_ROUGHNESS;
    vec3 emissive = vec3(0.0, 0.0, 0.0);
    float occlusion = 1.0;
    pbr_apply_texture_maps(v_uv, clamp(u_metallic, 0.0, 1.0), clamp(u_roughness, PBR_MIN_ROUGHNESS, PBR_MAX_ROUGHNESS), metallic, roughness, emissive, occlusion);
    vec3 n = vec3(0.0, 1.0, 0.0);
    float normal_len = length(v_normal);
    if (normal_len > 1e-6) {
        n = normalize(v_normal);
    }
    mat3 view_rot = mat3(u_view);
    vec3 view_t = u_view[3].xyz;
    vec3 camera_pos = -(view_rot[0] * view_t.x + view_rot[1] * view_t.y + view_rot[2] * view_t.z);
    vec3 to_view = camera_pos - v_world_pos;
    float view_len = length(to_view);
    vec3 view_dir = view_len > 1e-6 ? to_view / view_len : n;
    vec3 f0 = mix(vec3(PBR_DIELECTRIC_F0, PBR_DIELECTRIC_F0, PBR_DIELECTRIC_F0), base_color, metallic);
    vec3 lit = u_ambient * base_color * occlusion + emissive;
    float light_len = length(u_light_dir);
    if (light_len > 1e-6) {
        lit += pbr_brdf(n, u_light_dir / light_len, view_dir, base_color, metallic, roughness, f0, u_light_color);
    }
    for (int i = 0; i < 16; i++) {
        if (i < u_point_light_count) {
            vec3 to = u_point_pos[i].xyz - v_world_pos;
            float dist = length(to);
            float range = max(u_point_pos[i].w, 1e-4);
            float att = max(0.0, 1.0 - dist / range);
            att = att * att;
            if (dist > 1e-5 && att > 0.0) {
                vec3 point_color = u_point_color[i].rgb * att;
                lit += pbr_brdf(n, to / dist, view_dir, base_color, metallic, roughness, f0, point_color);
            }
        }
    }
    color.rgb = lit;
    if (u_grade_enabled != 0) {
        color.rgb = pbr_grade_color(color.rgb);
    }
    gl_FragColor = color;
}
";

const PBR_LIT_330_UNTEXTURED_FRAGMENT: &str = "\
#version 330
in vec2 v_uv;
in vec3 v_normal;
in vec3 v_world_pos;
uniform mat4 u_view;
uniform vec4 u_albedo;
uniform float u_metallic;
uniform float u_roughness;
uniform vec3 u_emissive;
uniform sampler2D u_metallic_roughness_map;
uniform sampler2D u_emissive_map;
uniform sampler2D u_occlusion_map;
uniform int u_has_mr_map;
uniform int u_has_emissive_map;
uniform int u_has_occlusion_map;
// Color grading / tone mapping uniforms (disabled when u_grade_enabled == 0).
uniform int u_grade_enabled;
uniform float u_exposure_ev;
uniform int u_tone_map;
uniform float u_gamma;
uniform float u_contrast;
uniform float u_saturation;
uniform float u_temperature;
uniform float u_tint;
uniform float u_vignette;
uniform vec2 u_viewport;
// Sample optional glTF PBR maps: MR G=roughness/B=metallic, emissive RGB, occlusion R.
void pbr_apply_texture_maps(vec2 uv, float metallic_factor, float roughness_factor, out float metallic, out float roughness, out vec3 emissive, out float occlusion) {
    metallic = metallic_factor;
    roughness = roughness_factor;
    if (u_has_mr_map != 0) {
        vec4 mr = texture(u_metallic_roughness_map, uv);
        roughness = clamp(roughness_factor * clamp(mr.g, 0.0, 1.0), 0.04, 1.0);
        metallic = clamp(metallic_factor * clamp(mr.b, 0.0, 1.0), 0.0, 1.0);
    }
    emissive = max(u_emissive, vec3(0.0, 0.0, 0.0));
    if (u_has_emissive_map != 0) {
        vec3 emissive_sample = max(texture(u_emissive_map, uv).rgb, vec3(0.0, 0.0, 0.0));
        emissive = max(emissive * emissive_sample, vec3(0.0, 0.0, 0.0));
    }
    occlusion = 1.0;
    if (u_has_occlusion_map != 0) {
        occlusion = clamp(texture(u_occlusion_map, uv).r, 0.0, 1.0);
    }
}
uniform vec3 u_light_dir;
uniform vec3 u_light_color;
uniform vec3 u_ambient;
uniform vec4 u_point_pos[16];
uniform vec4 u_point_color[16];
uniform int u_point_light_count;
out vec4 fragColor;
const float PBR_PI = 3.141592653589793;
const float PBR_MIN_ROUGHNESS = 0.04;
const float PBR_MAX_ROUGHNESS = 1.0;
const float PBR_DIELECTRIC_F0 = 0.04;
// GGX / Trowbridge-Reitz normal distribution.
float ggx_distribution(float n_dot_h, float roughness) {
    float r = clamp(roughness, PBR_MIN_ROUGHNESS, PBR_MAX_ROUGHNESS);
    float a = r * r;
    float a2 = a * a;
    float denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PBR_PI * denom * denom, 1e-20);
}
// Schlick-GGX geometry term (Smith, direct lighting).
float geometry_schlick_ggx(float n_dot_x, float roughness) {
    float r = clamp(roughness, PBR_MIN_ROUGHNESS, PBR_MAX_ROUGHNESS);
    float k = (r + 1.0) * (r + 1.0) / 8.0;
    return n_dot_x / max(n_dot_x * (1.0 - k) + k, 1e-8);
}
float geometry_smith_schlick(float n_dot_v, float n_dot_l, float roughness) {
    return geometry_schlick_ggx(max(n_dot_v, 0.0), roughness)
        * geometry_schlick_ggx(max(n_dot_l, 0.0), roughness);
}
// Fresnel-Schlick without pow on potentially negative bases.
vec3 fresnel_schlick(float cos_theta, vec3 f0) {
    float c = clamp(1.0 - clamp(cos_theta, 0.0, 1.0), 0.0, 1.0);
    float c2 = c * c;
    float c5 = c2 * c2 * c;
    return f0 + (vec3(1.0, 1.0, 1.0) - f0) * c5;
}
// Cook-Torrance GGX specular plus Lambert diffuse for one light.
vec3 pbr_brdf(vec3 n, vec3 l, vec3 v, vec3 base_color, float metallic, float roughness, vec3 f0, vec3 light_color) {
    float n_dot_l = dot(n, l);
    if (n_dot_l <= 0.0) {
        return vec3(0.0, 0.0, 0.0);
    }
    float n_dot_v = dot(n, v);
    if (n_dot_v <= 0.0) {
        return vec3(0.0, 0.0, 0.0);
    }
    vec3 half_sum = l + v;
    float half_len = length(half_sum);
    if (half_len <= 1e-6) {
        return vec3(0.0, 0.0, 0.0);
    }
    vec3 h = half_sum / half_len;
    float n_dot_h = max(dot(n, h), 0.0);
    float v_dot_h = max(dot(v, h), 0.0);
    float r = clamp(roughness, PBR_MIN_ROUGHNESS, PBR_MAX_ROUGHNESS);
    float m = clamp(metallic, 0.0, 1.0);
    float d = ggx_distribution(n_dot_h, r);
    float g = geometry_smith_schlick(n_dot_v, n_dot_l, r);
    vec3 f = fresnel_schlick(v_dot_h, f0);
    vec3 specular = (d * g) * f / max(4.0 * n_dot_v * n_dot_l, 1e-4);
    vec3 kd = (vec3(1.0, 1.0, 1.0) - f) * (1.0 - m);
    vec3 diffuse = kd * base_color / PBR_PI;
    return (diffuse + specular) * light_color * n_dot_l;
}
// Color grade and tone mapping matching render::ColorGradeSettings::apply_linear_rgb.
float pbr_grade_aces(float x) {
    float numerator = x * (2.51 * x + 0.03);
    float denominator = x * (2.43 * x + 0.59) + 0.14;
    if (abs(denominator) <= 1.1920929e-7) {
        return 0.0;
    }
    return clamp(numerator / denominator, 0.0, 1.0);
}
float pbr_grade_neutral(float x) {
    float numerator = x * (1.0 + x / 4.0);
    float denominator = 1.0 + x;
    if (denominator <= 0.0) {
        return 0.0;
    }
    return clamp(numerator / denominator, 0.0, 1.0);
}
float pbr_grade_uncharted2(float x) {
    float a = 0.15;
    float b = 0.50;
    float c = 0.10;
    float d = 0.20;
    float e = 0.02;
    float f = 0.30;
    return ((x * (a * x + c * b) + d * e) / (x * (a * x + b) + d * f)) - e / f;
}
float pbr_grade_filmic(float x) {
    float curr = pbr_grade_uncharted2(2.0 * x);
    float white_scale = 1.0 / pbr_grade_uncharted2(11.2);
    return clamp(curr * white_scale, 0.0, 1.0);
}
float pbr_grade_tonemap_channel(float value) {
    float x = max(value, 0.0);
    float mapped;
    if (u_tone_map == 0) {
        mapped = clamp(x, 0.0, 1.0);
    } else if (u_tone_map == 1) {
        mapped = x / (1.0 + x);
    } else if (u_tone_map == 2) {
        mapped = pbr_grade_aces(x);
    } else if (u_tone_map == 3) {
        mapped = pbr_grade_neutral(x);
    } else if (u_tone_map == 4) {
        mapped = pbr_grade_filmic(x);
    } else {
        mapped = clamp(x, 0.0, 1.0);
    }
    return clamp(mapped, 0.0, 1.0);
}
vec3 pbr_grade_color(vec3 rgb) {
    vec3 graded = rgb * pow(2.0, u_exposure_ev);
    float r_gain = max(1.0 + u_temperature * 0.25 - u_tint * 0.1, 0.0);
    float g_gain = max(1.0 + u_tint * 0.25, 0.0);
    float b_gain = max(1.0 - u_temperature * 0.25 - u_tint * 0.1, 0.0);
    graded *= vec3(r_gain, g_gain, b_gain);
    graded = (graded - vec3(0.18, 0.18, 0.18)) * u_contrast + vec3(0.18, 0.18, 0.18);
    float luma = dot(graded, vec3(0.2126, 0.7152, 0.0722));
    graded = vec3(luma, luma, luma) + (graded - vec3(luma, luma, luma)) * u_saturation;
    if (u_vignette > 0.0) {
        vec2 uv = gl_FragCoord.xy / max(u_viewport, vec2(1.0, 1.0));
        vec2 delta = uv - vec2(0.5, 0.5);
        float dist = sqrt(delta.x * delta.x + delta.y * delta.y) * 1.41421356;
        float factor = clamp(1.0 - u_vignette * dist * dist, 0.0, 1.0);
        graded *= factor;
    }
    graded = max(graded, vec3(0.0, 0.0, 0.0));
    vec3 mapped = vec3(
        pbr_grade_tonemap_channel(graded.r),
        pbr_grade_tonemap_channel(graded.g),
        pbr_grade_tonemap_channel(graded.b)
    );
    float inv_gamma = 1.0 / max(u_gamma, 0.1);
    vec3 encoded = pow(
        clamp(mapped, vec3(0.0, 0.0, 0.0), vec3(1.0, 1.0, 1.0)),
        vec3(inv_gamma, inv_gamma, inv_gamma)
    );
    return clamp(encoded, vec3(0.0, 0.0, 0.0), vec3(1.0, 1.0, 1.0));
}
void main() {
    vec4 color = u_albedo;
    vec3 base_color = color.rgb;
    float metallic = 0.0;
    float roughness = PBR_MIN_ROUGHNESS;
    vec3 emissive = vec3(0.0, 0.0, 0.0);
    float occlusion = 1.0;
    pbr_apply_texture_maps(v_uv, clamp(u_metallic, 0.0, 1.0), clamp(u_roughness, PBR_MIN_ROUGHNESS, PBR_MAX_ROUGHNESS), metallic, roughness, emissive, occlusion);
    vec3 n = vec3(0.0, 1.0, 0.0);
    float normal_len = length(v_normal);
    if (normal_len > 1e-6) {
        n = normalize(v_normal);
    }
    mat3 view_rot = mat3(u_view);
    vec3 view_t = u_view[3].xyz;
    vec3 camera_pos = -(view_rot[0] * view_t.x + view_rot[1] * view_t.y + view_rot[2] * view_t.z);
    vec3 to_view = camera_pos - v_world_pos;
    float view_len = length(to_view);
    vec3 view_dir = view_len > 1e-6 ? to_view / view_len : n;
    vec3 f0 = mix(vec3(PBR_DIELECTRIC_F0, PBR_DIELECTRIC_F0, PBR_DIELECTRIC_F0), base_color, metallic);
    vec3 lit = u_ambient * base_color * occlusion + emissive;
    float light_len = length(u_light_dir);
    if (light_len > 1e-6) {
        lit += pbr_brdf(n, u_light_dir / light_len, view_dir, base_color, metallic, roughness, f0, u_light_color);
    }
    for (int i = 0; i < 16; i++) {
        if (i < u_point_light_count) {
            vec3 to = u_point_pos[i].xyz - v_world_pos;
            float dist = length(to);
            float range = max(u_point_pos[i].w, 1e-4);
            float att = max(0.0, 1.0 - dist / range);
            att = att * att;
            if (dist > 1e-5 && att > 0.0) {
                vec3 point_color = u_point_color[i].rgb * att;
                lit += pbr_brdf(n, to / dist, view_dir, base_color, metallic, roughness, f0, point_color);
            }
        }
    }
    color.rgb = lit;
    if (u_grade_enabled != 0) {
        color.rgb = pbr_grade_color(color.rgb);
    }
    fragColor = color;
}
";

const PBR_LIT_330_TEXTURED_FRAGMENT: &str = "\
#version 330
in vec2 v_uv;
in vec3 v_normal;
in vec3 v_world_pos;
uniform mat4 u_view;
uniform vec4 u_albedo;
uniform sampler2D u_texture;
uniform int u_use_texture;
uniform float u_metallic;
uniform float u_roughness;
uniform vec3 u_emissive;
uniform sampler2D u_metallic_roughness_map;
uniform sampler2D u_emissive_map;
uniform sampler2D u_occlusion_map;
uniform int u_has_mr_map;
uniform int u_has_emissive_map;
uniform int u_has_occlusion_map;
// Color grading / tone mapping uniforms (disabled when u_grade_enabled == 0).
uniform int u_grade_enabled;
uniform float u_exposure_ev;
uniform int u_tone_map;
uniform float u_gamma;
uniform float u_contrast;
uniform float u_saturation;
uniform float u_temperature;
uniform float u_tint;
uniform float u_vignette;
uniform vec2 u_viewport;
// Sample optional glTF PBR maps: MR G=roughness/B=metallic, emissive RGB, occlusion R.
void pbr_apply_texture_maps(vec2 uv, float metallic_factor, float roughness_factor, out float metallic, out float roughness, out vec3 emissive, out float occlusion) {
    metallic = metallic_factor;
    roughness = roughness_factor;
    if (u_has_mr_map != 0) {
        vec4 mr = texture(u_metallic_roughness_map, uv);
        roughness = clamp(roughness_factor * clamp(mr.g, 0.0, 1.0), 0.04, 1.0);
        metallic = clamp(metallic_factor * clamp(mr.b, 0.0, 1.0), 0.0, 1.0);
    }
    emissive = max(u_emissive, vec3(0.0, 0.0, 0.0));
    if (u_has_emissive_map != 0) {
        vec3 emissive_sample = max(texture(u_emissive_map, uv).rgb, vec3(0.0, 0.0, 0.0));
        emissive = max(emissive * emissive_sample, vec3(0.0, 0.0, 0.0));
    }
    occlusion = 1.0;
    if (u_has_occlusion_map != 0) {
        occlusion = clamp(texture(u_occlusion_map, uv).r, 0.0, 1.0);
    }
}
uniform vec3 u_light_dir;
uniform vec3 u_light_color;
uniform vec3 u_ambient;
uniform vec4 u_point_pos[16];
uniform vec4 u_point_color[16];
uniform int u_point_light_count;
out vec4 fragColor;
const float PBR_PI = 3.141592653589793;
const float PBR_MIN_ROUGHNESS = 0.04;
const float PBR_MAX_ROUGHNESS = 1.0;
const float PBR_DIELECTRIC_F0 = 0.04;
// GGX / Trowbridge-Reitz normal distribution.
float ggx_distribution(float n_dot_h, float roughness) {
    float r = clamp(roughness, PBR_MIN_ROUGHNESS, PBR_MAX_ROUGHNESS);
    float a = r * r;
    float a2 = a * a;
    float denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PBR_PI * denom * denom, 1e-20);
}
// Schlick-GGX geometry term (Smith, direct lighting).
float geometry_schlick_ggx(float n_dot_x, float roughness) {
    float r = clamp(roughness, PBR_MIN_ROUGHNESS, PBR_MAX_ROUGHNESS);
    float k = (r + 1.0) * (r + 1.0) / 8.0;
    return n_dot_x / max(n_dot_x * (1.0 - k) + k, 1e-8);
}
float geometry_smith_schlick(float n_dot_v, float n_dot_l, float roughness) {
    return geometry_schlick_ggx(max(n_dot_v, 0.0), roughness)
        * geometry_schlick_ggx(max(n_dot_l, 0.0), roughness);
}
// Fresnel-Schlick without pow on potentially negative bases.
vec3 fresnel_schlick(float cos_theta, vec3 f0) {
    float c = clamp(1.0 - clamp(cos_theta, 0.0, 1.0), 0.0, 1.0);
    float c2 = c * c;
    float c5 = c2 * c2 * c;
    return f0 + (vec3(1.0, 1.0, 1.0) - f0) * c5;
}
// Cook-Torrance GGX specular plus Lambert diffuse for one light.
vec3 pbr_brdf(vec3 n, vec3 l, vec3 v, vec3 base_color, float metallic, float roughness, vec3 f0, vec3 light_color) {
    float n_dot_l = dot(n, l);
    if (n_dot_l <= 0.0) {
        return vec3(0.0, 0.0, 0.0);
    }
    float n_dot_v = dot(n, v);
    if (n_dot_v <= 0.0) {
        return vec3(0.0, 0.0, 0.0);
    }
    vec3 half_sum = l + v;
    float half_len = length(half_sum);
    if (half_len <= 1e-6) {
        return vec3(0.0, 0.0, 0.0);
    }
    vec3 h = half_sum / half_len;
    float n_dot_h = max(dot(n, h), 0.0);
    float v_dot_h = max(dot(v, h), 0.0);
    float r = clamp(roughness, PBR_MIN_ROUGHNESS, PBR_MAX_ROUGHNESS);
    float m = clamp(metallic, 0.0, 1.0);
    float d = ggx_distribution(n_dot_h, r);
    float g = geometry_smith_schlick(n_dot_v, n_dot_l, r);
    vec3 f = fresnel_schlick(v_dot_h, f0);
    vec3 specular = (d * g) * f / max(4.0 * n_dot_v * n_dot_l, 1e-4);
    vec3 kd = (vec3(1.0, 1.0, 1.0) - f) * (1.0 - m);
    vec3 diffuse = kd * base_color / PBR_PI;
    return (diffuse + specular) * light_color * n_dot_l;
}
// Color grade and tone mapping matching render::ColorGradeSettings::apply_linear_rgb.
float pbr_grade_aces(float x) {
    float numerator = x * (2.51 * x + 0.03);
    float denominator = x * (2.43 * x + 0.59) + 0.14;
    if (abs(denominator) <= 1.1920929e-7) {
        return 0.0;
    }
    return clamp(numerator / denominator, 0.0, 1.0);
}
float pbr_grade_neutral(float x) {
    float numerator = x * (1.0 + x / 4.0);
    float denominator = 1.0 + x;
    if (denominator <= 0.0) {
        return 0.0;
    }
    return clamp(numerator / denominator, 0.0, 1.0);
}
float pbr_grade_uncharted2(float x) {
    float a = 0.15;
    float b = 0.50;
    float c = 0.10;
    float d = 0.20;
    float e = 0.02;
    float f = 0.30;
    return ((x * (a * x + c * b) + d * e) / (x * (a * x + b) + d * f)) - e / f;
}
float pbr_grade_filmic(float x) {
    float curr = pbr_grade_uncharted2(2.0 * x);
    float white_scale = 1.0 / pbr_grade_uncharted2(11.2);
    return clamp(curr * white_scale, 0.0, 1.0);
}
float pbr_grade_tonemap_channel(float value) {
    float x = max(value, 0.0);
    float mapped;
    if (u_tone_map == 0) {
        mapped = clamp(x, 0.0, 1.0);
    } else if (u_tone_map == 1) {
        mapped = x / (1.0 + x);
    } else if (u_tone_map == 2) {
        mapped = pbr_grade_aces(x);
    } else if (u_tone_map == 3) {
        mapped = pbr_grade_neutral(x);
    } else if (u_tone_map == 4) {
        mapped = pbr_grade_filmic(x);
    } else {
        mapped = clamp(x, 0.0, 1.0);
    }
    return clamp(mapped, 0.0, 1.0);
}
vec3 pbr_grade_color(vec3 rgb) {
    vec3 graded = rgb * pow(2.0, u_exposure_ev);
    float r_gain = max(1.0 + u_temperature * 0.25 - u_tint * 0.1, 0.0);
    float g_gain = max(1.0 + u_tint * 0.25, 0.0);
    float b_gain = max(1.0 - u_temperature * 0.25 - u_tint * 0.1, 0.0);
    graded *= vec3(r_gain, g_gain, b_gain);
    graded = (graded - vec3(0.18, 0.18, 0.18)) * u_contrast + vec3(0.18, 0.18, 0.18);
    float luma = dot(graded, vec3(0.2126, 0.7152, 0.0722));
    graded = vec3(luma, luma, luma) + (graded - vec3(luma, luma, luma)) * u_saturation;
    if (u_vignette > 0.0) {
        vec2 uv = gl_FragCoord.xy / max(u_viewport, vec2(1.0, 1.0));
        vec2 delta = uv - vec2(0.5, 0.5);
        float dist = sqrt(delta.x * delta.x + delta.y * delta.y) * 1.41421356;
        float factor = clamp(1.0 - u_vignette * dist * dist, 0.0, 1.0);
        graded *= factor;
    }
    graded = max(graded, vec3(0.0, 0.0, 0.0));
    vec3 mapped = vec3(
        pbr_grade_tonemap_channel(graded.r),
        pbr_grade_tonemap_channel(graded.g),
        pbr_grade_tonemap_channel(graded.b)
    );
    float inv_gamma = 1.0 / max(u_gamma, 0.1);
    vec3 encoded = pow(
        clamp(mapped, vec3(0.0, 0.0, 0.0), vec3(1.0, 1.0, 1.0)),
        vec3(inv_gamma, inv_gamma, inv_gamma)
    );
    return clamp(encoded, vec3(0.0, 0.0, 0.0), vec3(1.0, 1.0, 1.0));
}
void main() {
    vec4 color = u_albedo;
    if (u_use_texture != 0) {
        color *= texture(u_texture, v_uv);
    }
    vec3 base_color = color.rgb;
    float metallic = 0.0;
    float roughness = PBR_MIN_ROUGHNESS;
    vec3 emissive = vec3(0.0, 0.0, 0.0);
    float occlusion = 1.0;
    pbr_apply_texture_maps(v_uv, clamp(u_metallic, 0.0, 1.0), clamp(u_roughness, PBR_MIN_ROUGHNESS, PBR_MAX_ROUGHNESS), metallic, roughness, emissive, occlusion);
    vec3 n = vec3(0.0, 1.0, 0.0);
    float normal_len = length(v_normal);
    if (normal_len > 1e-6) {
        n = normalize(v_normal);
    }
    mat3 view_rot = mat3(u_view);
    vec3 view_t = u_view[3].xyz;
    vec3 camera_pos = -(view_rot[0] * view_t.x + view_rot[1] * view_t.y + view_rot[2] * view_t.z);
    vec3 to_view = camera_pos - v_world_pos;
    float view_len = length(to_view);
    vec3 view_dir = view_len > 1e-6 ? to_view / view_len : n;
    vec3 f0 = mix(vec3(PBR_DIELECTRIC_F0, PBR_DIELECTRIC_F0, PBR_DIELECTRIC_F0), base_color, metallic);
    vec3 lit = u_ambient * base_color * occlusion + emissive;
    float light_len = length(u_light_dir);
    if (light_len > 1e-6) {
        lit += pbr_brdf(n, u_light_dir / light_len, view_dir, base_color, metallic, roughness, f0, u_light_color);
    }
    for (int i = 0; i < 16; i++) {
        if (i < u_point_light_count) {
            vec3 to = u_point_pos[i].xyz - v_world_pos;
            float dist = length(to);
            float range = max(u_point_pos[i].w, 1e-4);
            float att = max(0.0, 1.0 - dist / range);
            att = att * att;
            if (dist > 1e-5 && att > 0.0) {
                vec3 point_color = u_point_color[i].rgb * att;
                lit += pbr_brdf(n, to / dist, view_dir, base_color, metallic, roughness, f0, point_color);
            }
        }
    }
    color.rgb = lit;
    if (u_grade_enabled != 0) {
        color.rgb = pbr_grade_color(color.rgb);
    }
    fragColor = color;
}
";

/// Build the deterministic GLSL 120 lit skinned standard material program.
///
/// The program extends [`standard_material_shader_lit`] with linear blend skinning (LBS)
/// driven by per-vertex characteristics `a_joints`/`a_weights` and
/// `a_joints2`/`a_weights2` (`vec4`, up to [`SKINNED_MAX_INFLUENCES`] = 8
/// influences) and a matrix palette `uniform mat4 u_bone[64]` declared as
/// [`SKINNED_MAX_JOINTS`] matrices. Skinning runs in model/actor space before the model
/// transform: positions are blended as `Σ w_i * u_bone[joint_i] * vec4(a_position, 1.0)`,
/// normals as `Σ w_i * mat3(u_bone[joint_i]) * a_normal` (normalised with a finite
/// fallback for zero-length blends), and `u_model` is applied exactly once in both the
/// normal (`mat3(u_model)`) and clip position (`u_projection * u_view * u_model`). Joint
/// indices are clamped to the palette range so malformed vertex attributes cannot cause
/// out-of-bounds uniform fetches. Legacy four-influence vertices supply zero weights in
/// `a_weights2`, contributing nothing. The shared vertex and fragment also pass the
/// model-space position as the `v_world_pos` varying for point-light attenuation and
/// declare the point light uniforms `u_point_pos[16]`, `u_point_color[16]`,
/// and `u_point_light_count` (`int`). Fragment lighting and texture handling are
/// identical to [`standard_material_shader_lit`]. The names are
/// `standard_skinned_lit_untextured` and `standard_skinned_lit_textured`.
#[must_use]
pub fn standard_material_shader_skinned_lit(use_texture: bool) -> ShaderProgram {
    let (name, fragment) = if use_texture {
        ("standard_skinned_lit_textured", LIT_TEXTURED_FRAGMENT)
    } else {
        ("standard_skinned_lit_untextured", LIT_UNTEXTURED_FRAGMENT)
    };
    ShaderProgram {
        name: name.to_owned(),
        vertex: SKINNED_LIT_VERTEX.to_owned(),
        fragment: fragment.to_owned(),
    }
}

const SKINNED_LIT_VERTEX: &str = "\
#version 120
attribute vec3 a_position;
attribute vec2 a_uv;
attribute vec3 a_normal;
attribute vec4 a_joints;
attribute vec4 a_weights;
attribute vec4 a_joints2;
attribute vec4 a_weights2;
uniform mat4 u_projection;
uniform mat4 u_view;
uniform mat4 u_model;
uniform mat4 u_bone[64];
varying vec2 v_uv;
varying vec3 v_normal;
varying vec3 v_world_pos;
void main() {
    v_uv = a_uv;
    mat4 m0 = u_bone[int(clamp(a_joints.x, 0.0, 63.0))];
    mat4 m1 = u_bone[int(clamp(a_joints.y, 0.0, 63.0))];
    mat4 m2 = u_bone[int(clamp(a_joints.z, 0.0, 63.0))];
    mat4 m3 = u_bone[int(clamp(a_joints.w, 0.0, 63.0))];
    mat4 m4 = u_bone[int(clamp(a_joints2.x, 0.0, 63.0))];
    mat4 m5 = u_bone[int(clamp(a_joints2.y, 0.0, 63.0))];
    mat4 m6 = u_bone[int(clamp(a_joints2.z, 0.0, 63.0))];
    mat4 m7 = u_bone[int(clamp(a_joints2.w, 0.0, 63.0))];
    vec4 rest = vec4(a_position, 1.0);
    vec4 skinned = a_weights.x * (m0 * rest)
        + a_weights.y * (m1 * rest)
        + a_weights.z * (m2 * rest)
        + a_weights.w * (m3 * rest)
        + a_weights2.x * (m4 * rest)
        + a_weights2.y * (m5 * rest)
        + a_weights2.z * (m6 * rest)
        + a_weights2.w * (m7 * rest);
    vec3 blended_normal = a_weights.x * (mat3(m0) * a_normal)
        + a_weights.y * (mat3(m1) * a_normal)
        + a_weights.z * (mat3(m2) * a_normal)
        + a_weights.w * (mat3(m3) * a_normal)
        + a_weights2.x * (mat3(m4) * a_normal)
        + a_weights2.y * (mat3(m5) * a_normal)
        + a_weights2.z * (mat3(m6) * a_normal)
        + a_weights2.w * (mat3(m7) * a_normal);
    vec3 skinned_normal = length(blended_normal) > 1e-6
        ? normalize(blended_normal)
        : vec3(0.0, 1.0, 0.0);
    v_normal = mat3(u_model) * skinned_normal;
    v_world_pos = (u_model * vec4(skinned.xyz, 1.0)).xyz;
    gl_Position = u_projection * u_view * u_model * vec4(skinned.xyz, 1.0);
}
";

/// GLSL version used by the DQ skinned shader source.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SkinnedShaderGlslVersion {
    /// GLSL 1.20 (attribute/varying, widest compatibility).
    Glsl120,
    /// GLSL 3.30 core-style source branch (in/out). The runtime may still prefer
    /// 120 depending on context; this is an explicit source branch, not a promise
    /// that every platform context compiles it.
    Glsl330,
}

impl SkinnedShaderGlslVersion {
    #[must_use]
    /// Return the `#version` directive line for this GLSL variant.
    pub const fn version_line(self) -> &'static str {
        match self {
            Self::Glsl120 => "#version 120",
            Self::Glsl330 => "#version 330",
        }
    }
}

/// Build the deterministic lit skinned DQ (dual-quaternion) standard material program.
///
/// The program uses the same public vertex/fragment contract as
/// [`standard_material_shader_skinned_lit`] (attributes `a_position`, `a_uv`,
/// `a_normal`, `a_joints`, `a_weights`, `a_joints2`, `a_weights2` for up to
/// [`SKINNED_MAX_INFLUENCES`] = 8 influences; matrices and lighting uniforms
/// unchanged) but replaces the matrix palette with two vec4 arrays:
/// - `u_bone_real[i] = (rx, ry, rz, rw)` (scalar in `w`)
/// - `u_bone_dual[i] = (dx, dy, dz, dw)` (scalar in `w`)
///
/// The shader performs DQS sign alignment (hemisphere alignment against the
/// first active influence), weighted blend, normalization, and Study projection
/// (`dual -= real * dot(real, dual)`) before applying the rigid transform. This
/// preserves volume under twist better than LBS while keeping the same CPU
/// palette source (`Motor`).
#[must_use]
pub fn standard_material_shader_skinned_dq_lit(
    use_texture: bool,
    version: SkinnedShaderGlslVersion,
) -> ShaderProgram {
    let (name, fragment) = match (use_texture, version) {
        (true, SkinnedShaderGlslVersion::Glsl120) => {
            ("standard_skinned_dq_lit_textured", LIT_TEXTURED_FRAGMENT)
        }
        (false, SkinnedShaderGlslVersion::Glsl120) => (
            "standard_skinned_dq_lit_untextured",
            LIT_UNTEXTURED_FRAGMENT,
        ),
        (true, SkinnedShaderGlslVersion::Glsl330) => (
            "standard_skinned_dq_lit_textured_330",
            LIT_TEXTURED_FRAGMENT_330,
        ),
        (false, SkinnedShaderGlslVersion::Glsl330) => (
            "standard_skinned_dq_lit_untextured_330",
            LIT_UNTEXTURED_FRAGMENT_330,
        ),
    };
    ShaderProgram {
        name: name.to_owned(),
        vertex: skinned_dq_vertex_source(version),
        fragment: fragment.to_owned(),
    }
}

fn skinned_dq_vertex_source(version: SkinnedShaderGlslVersion) -> String {
    match version {
        SkinnedShaderGlslVersion::Glsl120 => SKINNED_DQ_LIT_VERTEX_120.to_owned(),
        SkinnedShaderGlslVersion::Glsl330 => SKINNED_DQ_LIT_VERTEX_330.to_owned(),
    }
}

const SKINNED_DQ_LIT_VERTEX_120: &str = "\
#version 120
attribute vec3 a_position;
attribute vec2 a_uv;
attribute vec3 a_normal;
attribute vec4 a_joints;
attribute vec4 a_weights;
attribute vec4 a_joints2;
attribute vec4 a_weights2;
uniform mat4 u_projection;
uniform mat4 u_view;
uniform mat4 u_model;
uniform vec4 u_bone_real[64];
uniform vec4 u_bone_dual[64];
varying vec2 v_uv;
varying vec3 v_normal;
varying vec3 v_world_pos;

vec3 dq_rotate(vec4 q, vec3 v) {
    vec3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

vec3 dq_transform(vec4 qr, vec4 qd, vec3 v) {
    vec3 rotated = dq_rotate(qr, v);
    vec3 translation = 2.0 * vec3(
        qr.w * qd.x - qr.x * qd.w + qr.y * qd.z - qr.z * qd.y,
        qr.w * qd.y - qr.y * qd.w + qr.z * qd.x - qr.x * qd.z,
        qr.w * qd.z - qr.z * qd.w + qr.x * qd.y - qr.y * qd.x
    );
    return rotated + translation;
}

void main() {
    v_uv = a_uv;
    ivec4 ji = ivec4(
        int(clamp(a_joints.x, 0.0, 63.0)),
        int(clamp(a_joints.y, 0.0, 63.0)),
        int(clamp(a_joints.z, 0.0, 63.0)),
        int(clamp(a_joints.w, 0.0, 63.0))
    );
    ivec4 ji2 = ivec4(
        int(clamp(a_joints2.x, 0.0, 63.0)),
        int(clamp(a_joints2.y, 0.0, 63.0)),
        int(clamp(a_joints2.z, 0.0, 63.0)),
        int(clamp(a_joints2.w, 0.0, 63.0))
    );
    vec4 r0 = u_bone_real[ji.x];
    vec4 r1 = u_bone_real[ji.y];
    vec4 r2 = u_bone_real[ji.z];
    vec4 r3 = u_bone_real[ji.w];
    vec4 r4 = u_bone_real[ji2.x];
    vec4 r5 = u_bone_real[ji2.y];
    vec4 r6 = u_bone_real[ji2.z];
    vec4 r7 = u_bone_real[ji2.w];
    vec4 d0 = u_bone_dual[ji.x];
    vec4 d1 = u_bone_dual[ji.y];
    vec4 d2 = u_bone_dual[ji.z];
    vec4 d3 = u_bone_dual[ji.w];
    vec4 d4 = u_bone_dual[ji2.x];
    vec4 d5 = u_bone_dual[ji2.y];
    vec4 d6 = u_bone_dual[ji2.z];
    vec4 d7 = u_bone_dual[ji2.w];
    vec4 pivot = r0;
    if (a_weights.x <= 0.0) {
        if (a_weights.y > 0.0) { pivot = r1; }
        else if (a_weights.z > 0.0) { pivot = r2; }
        else if (a_weights.w > 0.0) { pivot = r3; }
        else if (a_weights2.x > 0.0) { pivot = r4; }
        else if (a_weights2.y > 0.0) { pivot = r5; }
        else if (a_weights2.z > 0.0) { pivot = r6; }
        else if (a_weights2.w > 0.0) { pivot = r7; }
    }
    if (dot(pivot, r1) < 0.0) { r1 = -r1; d1 = -d1; }
    if (dot(pivot, r2) < 0.0) { r2 = -r2; d2 = -d2; }
    if (dot(pivot, r3) < 0.0) { r3 = -r3; d3 = -d3; }
    if (dot(pivot, r4) < 0.0) { r4 = -r4; d4 = -d4; }
    if (dot(pivot, r5) < 0.0) { r5 = -r5; d5 = -d5; }
    if (dot(pivot, r6) < 0.0) { r6 = -r6; d6 = -d6; }
    if (dot(pivot, r7) < 0.0) { r7 = -r7; d7 = -d7; }
    vec4 br = a_weights.x * r0 + a_weights.y * r1 + a_weights.z * r2 + a_weights.w * r3
        + a_weights2.x * r4 + a_weights2.y * r5 + a_weights2.z * r6 + a_weights2.w * r7;
    vec4 bd = a_weights.x * d0 + a_weights.y * d1 + a_weights.z * d2 + a_weights.w * d3
        + a_weights2.x * d4 + a_weights2.y * d5 + a_weights2.z * d6 + a_weights2.w * d7;
    float lenr = length(br);
    if (lenr > 1e-6) {
        br = br / lenr;
        bd = bd / lenr;
    } else {
        br = vec4(0.0, 0.0, 0.0, 1.0);
        bd = vec4(0.0, 0.0, 0.0, 0.0);
    }
    bd = bd - br * dot(br, bd);
    vec3 skinned = dq_transform(br, bd, a_position);
    vec3 blended_normal = dq_rotate(br, a_normal);
    vec3 skinned_normal = length(blended_normal) > 1e-6
        ? normalize(blended_normal)
        : vec3(0.0, 1.0, 0.0);
    v_normal = mat3(u_model) * skinned_normal;
    v_world_pos = (u_model * vec4(skinned, 1.0)).xyz;
    gl_Position = u_projection * u_view * u_model * vec4(skinned, 1.0);
}
";

const SKINNED_DQ_LIT_VERTEX_330: &str = "\
#version 330
in vec3 a_position;
in vec2 a_uv;
in vec3 a_normal;
in vec4 a_joints;
in vec4 a_weights;
in vec4 a_joints2;
in vec4 a_weights2;
uniform mat4 u_projection;
uniform mat4 u_view;
uniform mat4 u_model;
uniform vec4 u_bone_real[64];
uniform vec4 u_bone_dual[64];
out vec2 v_uv;
out vec3 v_normal;
out vec3 v_world_pos;

vec3 dq_rotate(vec4 q, vec3 v) {
    vec3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

vec3 dq_transform(vec4 qr, vec4 qd, vec3 v) {
    vec3 rotated = dq_rotate(qr, v);
    vec3 translation = 2.0 * vec3(
        qr.w * qd.x - qr.x * qd.w + qr.y * qd.z - qr.z * qd.y,
        qr.w * qd.y - qr.y * qd.w + qr.z * qd.x - qr.x * qd.z,
        qr.w * qd.z - qr.z * qd.w + qr.x * qd.y - qr.y * qd.x
    );
    return rotated + translation;
}

void main() {
    v_uv = a_uv;
    ivec4 ji = ivec4(
        int(clamp(a_joints.x, 0.0, 63.0)),
        int(clamp(a_joints.y, 0.0, 63.0)),
        int(clamp(a_joints.z, 0.0, 63.0)),
        int(clamp(a_joints.w, 0.0, 63.0))
    );
    ivec4 ji2 = ivec4(
        int(clamp(a_joints2.x, 0.0, 63.0)),
        int(clamp(a_joints2.y, 0.0, 63.0)),
        int(clamp(a_joints2.z, 0.0, 63.0)),
        int(clamp(a_joints2.w, 0.0, 63.0))
    );
    vec4 r0 = u_bone_real[ji.x];
    vec4 r1 = u_bone_real[ji.y];
    vec4 r2 = u_bone_real[ji.z];
    vec4 r3 = u_bone_real[ji.w];
    vec4 r4 = u_bone_real[ji2.x];
    vec4 r5 = u_bone_real[ji2.y];
    vec4 r6 = u_bone_real[ji2.z];
    vec4 r7 = u_bone_real[ji2.w];
    vec4 d0 = u_bone_dual[ji.x];
    vec4 d1 = u_bone_dual[ji.y];
    vec4 d2 = u_bone_dual[ji.z];
    vec4 d3 = u_bone_dual[ji.w];
    vec4 d4 = u_bone_dual[ji2.x];
    vec4 d5 = u_bone_dual[ji2.y];
    vec4 d6 = u_bone_dual[ji2.z];
    vec4 d7 = u_bone_dual[ji2.w];
    vec4 pivot = r0;
    if (a_weights.x <= 0.0) {
        if (a_weights.y > 0.0) { pivot = r1; }
        else if (a_weights.z > 0.0) { pivot = r2; }
        else if (a_weights.w > 0.0) { pivot = r3; }
        else if (a_weights2.x > 0.0) { pivot = r4; }
        else if (a_weights2.y > 0.0) { pivot = r5; }
        else if (a_weights2.z > 0.0) { pivot = r6; }
        else if (a_weights2.w > 0.0) { pivot = r7; }
    }
    if (dot(pivot, r1) < 0.0) { r1 = -r1; d1 = -d1; }
    if (dot(pivot, r2) < 0.0) { r2 = -r2; d2 = -d2; }
    if (dot(pivot, r3) < 0.0) { r3 = -r3; d3 = -d3; }
    if (dot(pivot, r4) < 0.0) { r4 = -r4; d4 = -d4; }
    if (dot(pivot, r5) < 0.0) { r5 = -r5; d5 = -d5; }
    if (dot(pivot, r6) < 0.0) { r6 = -r6; d6 = -d6; }
    if (dot(pivot, r7) < 0.0) { r7 = -r7; d7 = -d7; }
    vec4 br = a_weights.x * r0 + a_weights.y * r1 + a_weights.z * r2 + a_weights.w * r3
        + a_weights2.x * r4 + a_weights2.y * r5 + a_weights2.z * r6 + a_weights2.w * r7;
    vec4 bd = a_weights.x * d0 + a_weights.y * d1 + a_weights.z * d2 + a_weights.w * d3
        + a_weights2.x * d4 + a_weights2.y * d5 + a_weights2.z * d6 + a_weights2.w * d7;
    float lenr = length(br);
    if (lenr > 1e-6) {
        br = br / lenr;
        bd = bd / lenr;
    } else {
        br = vec4(0.0, 0.0, 0.0, 1.0);
        bd = vec4(0.0, 0.0, 0.0, 0.0);
    }
    bd = bd - br * dot(br, bd);
    vec3 skinned = dq_transform(br, bd, a_position);
    vec3 blended_normal = dq_rotate(br, a_normal);
    vec3 skinned_normal = length(blended_normal) > 1e-6
        ? normalize(blended_normal)
        : vec3(0.0, 1.0, 0.0);
    v_normal = mat3(u_model) * skinned_normal;
    v_world_pos = (u_model * vec4(skinned, 1.0)).xyz;
    gl_Position = u_projection * u_view * u_model * vec4(skinned, 1.0);
}
";

/// Build the deterministic GLSL 120 metallic-roughness PBR lit skinned LBS program.
///
/// The vertex stage is the linear blend skinning stage from
/// [`standard_material_shader_skinned_lit`] (attributes `a_position`, `a_uv`,
/// `a_normal`, `a_joints`, `a_weights`, `a_joints2`, `a_weights2` for up to
/// [`SKINNED_MAX_INFLUENCES`] = 8 influences and `uniform mat4 u_bone[64]`). Skinning
/// runs in model space before `u_model`, normals are blended through `mat3(u_bone)`
/// and `mat3(u_model)`, and `v_world_pos` carries the model-space position. The
/// fragment stage is the Cook-Torrance GGX/Lambert/Fresnel/emissive PBR contract from
/// [`standard_material_shader_pbr_lit`]: it declares `uniform mat4 u_view;` (required
/// for the world-space camera position used by Fresnel and the view vector), `u_albedo`,
/// `u_metallic`, `u_roughness`, `u_emissive`, `u_light_dir`, `u_light_color`,
/// `u_ambient`, `u_point_pos[16]`, `u_point_color[16]`, `u_point_light_count`, the
/// glTF PBR texture-map samplers/flags (`u_metallic_roughness_map`, `u_emissive_map`,
/// `u_occlusion_map`, `u_has_mr_map`, `u_has_emissive_map`, `u_has_occlusion_map`),
/// the shared uniform-controlled color grade block
/// (`u_grade_enabled`, `u_exposure_ev`, `u_tone_map`, `u_gamma`, `u_contrast`,
/// `u_saturation`, `u_temperature`, `u_tint`, `u_vignette`, `u_viewport`), and for
/// textured variants `u_texture`/`u_use_texture`. The names are
/// `standard_pbr_skinned_lit_untextured` and `standard_pbr_skinned_lit_textured`.
#[must_use]
pub fn standard_material_shader_pbr_skinned_lit(use_texture: bool) -> ShaderProgram {
    let (name, fragment) = if use_texture {
        (
            "standard_pbr_skinned_lit_textured",
            PBR_LIT_120_TEXTURED_FRAGMENT,
        )
    } else {
        (
            "standard_pbr_skinned_lit_untextured",
            PBR_LIT_120_UNTEXTURED_FRAGMENT,
        )
    };
    ShaderProgram {
        name: name.to_owned(),
        vertex: SKINNED_LIT_VERTEX.to_owned(),
        fragment: fragment.to_owned(),
    }
}

/// Build the deterministic metallic-roughness PBR lit skinned DQ (dual-quaternion)
/// program.
///
/// Uses the same DQ vertex contract as [`standard_material_shader_skinned_dq_lit`]
/// (attributes `a_position`, `a_uv`, `a_normal`, `a_joints`, `a_weights`, `a_joints2`,
/// `a_weights2` for up to [`SKINNED_MAX_INFLUENCES`] = 8 influences, palettes
/// `u_bone_real[64]`/`u_bone_dual[64]`, DQS sign alignment, normalization, and Study
/// projection) and the PBR fragment contract from [`standard_material_shader_pbr_lit`],
/// including the mandatory `uniform mat4 u_view;` declaration and the PBR texture-map
/// samplers/flags. `version` selects the
/// matching GLSL 120 or 330 source branch for both stages. The names are
/// `standard_pbr_skinned_dq_lit_untextured`, `standard_pbr_skinned_dq_lit_textured`,
/// `standard_pbr_skinned_dq_lit_untextured_330`, and
/// `standard_pbr_skinned_dq_lit_textured_330`.
#[must_use]
pub fn standard_material_shader_pbr_skinned_dq_lit(
    use_texture: bool,
    version: SkinnedShaderGlslVersion,
) -> ShaderProgram {
    let (name, fragment) = match (use_texture, version) {
        (true, SkinnedShaderGlslVersion::Glsl120) => (
            "standard_pbr_skinned_dq_lit_textured",
            PBR_LIT_120_TEXTURED_FRAGMENT,
        ),
        (false, SkinnedShaderGlslVersion::Glsl120) => (
            "standard_pbr_skinned_dq_lit_untextured",
            PBR_LIT_120_UNTEXTURED_FRAGMENT,
        ),
        (true, SkinnedShaderGlslVersion::Glsl330) => (
            "standard_pbr_skinned_dq_lit_textured_330",
            PBR_LIT_330_TEXTURED_FRAGMENT,
        ),
        (false, SkinnedShaderGlslVersion::Glsl330) => (
            "standard_pbr_skinned_dq_lit_untextured_330",
            PBR_LIT_330_UNTEXTURED_FRAGMENT,
        ),
    };
    ShaderProgram {
        name: name.to_owned(),
        vertex: skinned_dq_vertex_source(version),
        fragment: fragment.to_owned(),
    }
}

const LIT_UNTEXTURED_FRAGMENT_330: &str = "\
#version 330
in vec2 v_uv;
in vec3 v_normal;
in vec3 v_world_pos;
uniform vec4 u_albedo;
uniform vec3 u_light_dir;
uniform vec3 u_light_color;
uniform vec3 u_ambient;
uniform vec4 u_point_pos[16];
uniform vec4 u_point_color[16];
uniform int u_point_light_count;
out vec4 fragColor;
void main() {
    vec4 color = u_albedo;
    vec3 lit = u_ambient
        + max(dot(normalize(v_normal), normalize(u_light_dir)), 0.0) * u_light_color;
    for (int i = 0; i < 16; i++) {
        if (i < u_point_light_count) {
            vec3 to = u_point_pos[i].xyz - v_world_pos;
            float dist = length(to);
            float range = max(u_point_pos[i].w, 1e-4);
            float att = max(0.0, 1.0 - dist / range);
            att = att * att;
            float diff = max(dot(normalize(v_normal), to / max(dist, 1e-5)), 0.0);
            lit += diff * u_point_color[i].rgb * att;
        }
    }
    color.rgb *= lit;
    fragColor = color;
}
";

const LIT_TEXTURED_FRAGMENT_330: &str = "\
#version 330
in vec2 v_uv;
in vec3 v_normal;
in vec3 v_world_pos;
uniform vec4 u_albedo;
uniform sampler2D u_texture;
uniform int u_use_texture;
uniform vec3 u_light_dir;
uniform vec3 u_light_color;
uniform vec3 u_ambient;
uniform vec4 u_point_pos[16];
uniform vec4 u_point_color[16];
uniform int u_point_light_count;
out vec4 fragColor;
void main() {
    vec4 color = u_albedo;
    if (u_use_texture != 0) {
        color *= texture(u_texture, v_uv);
    }
    vec3 lit = u_ambient
        + max(dot(normalize(v_normal), normalize(u_light_dir)), 0.0) * u_light_color;
    for (int i = 0; i < 16; i++) {
        if (i < u_point_light_count) {
            vec3 to = u_point_pos[i].xyz - v_world_pos;
            float dist = length(to);
            float range = max(u_point_pos[i].w, 1e-4);
            float att = max(0.0, 1.0 - dist / range);
            att = att * att;
            float diff = max(dot(normalize(v_normal), to / max(dist, 1e-5)), 0.0);
            lit += diff * u_point_color[i].rgb * att;
        }
    }
    color.rgb *= lit;
    fragColor = color;
}
";

/// Build the deterministic GLSL 120 billboard particle program.
///
/// The vertex stage takes per-instance particle attributes (`a_center` vec3 world
/// position, `a_corner` vec2 in [-1, 1], `a_color` vec4, `a_params` vec3 where x is
/// size, y is rotation in radians and z is unused) and expands a camera-facing quad in
/// view space: the corner is rotated in XY by `a_params.y`, scaled by `a_params.x`, then
/// added to the view-space particle center. This keeps the billboard facing the camera
/// plane (no world-space lighting). `u_model` is applied to the center before the view
/// transform so emitters can be instanced/moved as a whole. Uniforms: `u_projection`,
/// `u_view`, `u_model`, `u_albedo`, and for textured variants `u_texture`/`u_use_texture`.
/// The fragment stage outputs premultiplied-unaware straight-alpha color multiplied by
/// material albedo: textured uses `texture2D * a_color * u_albedo`; untextured uses a smooth
/// circular soft disc (`smoothstep`-equivalent polynomial) with no division by zero or NaN
/// branches, also multiplied by `u_albedo`.
#[must_use]
pub fn particle_billboard_shader(use_texture: bool) -> ShaderProgram {
    let (name, fragment) = if use_texture {
        ("particle_billboard_textured", PARTICLE_TEXTURED_FRAGMENT)
    } else {
        (
            "particle_billboard_untextured",
            PARTICLE_UNTEXTURED_FRAGMENT,
        )
    };
    ShaderProgram {
        name: name.to_owned(),
        vertex: PARTICLE_BILLBOARD_VERTEX.to_owned(),
        fragment: fragment.to_owned(),
    }
}

const PARTICLE_BILLBOARD_VERTEX: &str = "\
#version 120
attribute vec3 a_center;
attribute vec2 a_corner;
attribute vec4 a_color;
attribute vec3 a_params;
uniform mat4 u_projection;
uniform mat4 u_view;
uniform mat4 u_model;
varying vec2 v_uv;
varying vec4 v_color;
void main() {
    vec4 world = u_model * vec4(a_center, 1.0);
    vec4 view = u_view * world;
    float s = sin(a_params.y);
    float c = cos(a_params.y);
    vec2 rotated = vec2(
        a_corner.x * c - a_corner.y * s,
        a_corner.x * s + a_corner.y * c
    );
    view.xy += rotated * a_params.x;
    gl_Position = u_projection * view;
    v_uv = a_corner * 0.5 + 0.5;
    v_color = a_color;
}
";

const PARTICLE_TEXTURED_FRAGMENT: &str = "\
#version 120
varying vec2 v_uv;
varying vec4 v_color;
uniform sampler2D u_texture;
uniform int u_use_texture;
uniform vec4 u_albedo;
void main() {
    vec4 texel = texture2D(u_texture, v_uv);
    if (u_use_texture == 0) {
        texel = vec4(1.0, 1.0, 1.0, 1.0);
    }
    gl_FragColor = vec4(v_color.rgb * texel.rgb * u_albedo.rgb, v_color.a * texel.a * u_albedo.a);
}
";

const PARTICLE_UNTEXTURED_FRAGMENT: &str = "\
#version 120
varying vec2 v_uv;
varying vec4 v_color;
uniform vec4 u_albedo;
void main() {
    float d = length(v_uv - vec2(0.5, 0.5)) * 2.0;
    float alpha = clamp(1.0 - d, 0.0, 1.0);
    alpha = alpha * alpha * (3.0 - 2.0 * alpha);
    gl_FragColor = vec4(v_color.rgb * u_albedo.rgb, v_color.a * alpha * u_albedo.a);
}
";

/// Build the deterministic GLSL 120 instanced billboard particle program.
///
/// Unlike [`particle_billboard_shader`], this variant is designed for real GPU
/// instancing: `a_corner` is a per-vertex quad attribute (divisor 0) while
/// `a_center`/`a_color`/`a_params` are per-instance attributes (divisor 1).
/// The vertex stage expands one quad per instance in view space (camera-facing
/// billboard), identical to the non-instanced math. Uniforms match the
/// non-instanced variant: `u_projection`, `u_view`, `u_model`, `u_albedo`, and
/// for textured variants `u_texture`/`u_use_texture`.
#[must_use]
pub fn particle_billboard_instanced_shader(use_texture: bool) -> ShaderProgram {
    let (name, fragment) = if use_texture {
        (
            "particle_billboard_instanced_textured",
            PARTICLE_TEXTURED_FRAGMENT,
        )
    } else {
        (
            "particle_billboard_instanced_untextured",
            PARTICLE_UNTEXTURED_FRAGMENT,
        )
    };
    ShaderProgram {
        name: name.to_owned(),
        vertex: PARTICLE_BILLBOARD_INSTANCED_VERTEX_120.to_owned(),
        fragment: fragment.to_owned(),
    }
}

/// Build the deterministic GLSL 330 instanced billboard particle program.
///
/// Same attribute/uniform contract as
/// [`particle_billboard_instanced_shader`] but using GLSL 330
/// `in`/`out`/`texture`/`fragColor` syntax for core-profile contexts.
#[must_use]
pub fn particle_billboard_instanced_shader_330(use_texture: bool) -> ShaderProgram {
    let (name, fragment) = if use_texture {
        (
            "particle_billboard_instanced_textured_330",
            PARTICLE_TEXTURED_FRAGMENT_330,
        )
    } else {
        (
            "particle_billboard_instanced_untextured_330",
            PARTICLE_UNTEXTURED_FRAGMENT_330,
        )
    };
    ShaderProgram {
        name: name.to_owned(),
        vertex: PARTICLE_BILLBOARD_INSTANCED_VERTEX_330.to_owned(),
        fragment: fragment.to_owned(),
    }
}

const PARTICLE_BILLBOARD_INSTANCED_VERTEX_120: &str = "\
#version 120
attribute vec2 a_corner;
attribute vec3 a_center;
attribute vec4 a_color;
attribute vec3 a_params;
uniform mat4 u_projection;
uniform mat4 u_view;
uniform mat4 u_model;
varying vec2 v_uv;
varying vec4 v_color;
void main() {
    vec4 world = u_model * vec4(a_center, 1.0);
    vec4 view = u_view * world;
    float s = sin(a_params.y);
    float c = cos(a_params.y);
    vec2 rotated = vec2(
        a_corner.x * c - a_corner.y * s,
        a_corner.x * s + a_corner.y * c
    );
    view.xy += rotated * a_params.x;
    gl_Position = u_projection * view;
    v_uv = a_corner * 0.5 + 0.5;
    v_color = a_color;
}
";

const PARTICLE_BILLBOARD_INSTANCED_VERTEX_330: &str = "\
#version 330
in vec2 a_corner;
in vec3 a_center;
in vec4 a_color;
in vec3 a_params;
uniform mat4 u_projection;
uniform mat4 u_view;
uniform mat4 u_model;
out vec2 v_uv;
out vec4 v_color;
void main() {
    vec4 world = u_model * vec4(a_center, 1.0);
    vec4 view = u_view * world;
    float s = sin(a_params.y);
    float c = cos(a_params.y);
    vec2 rotated = vec2(
        a_corner.x * c - a_corner.y * s,
        a_corner.x * s + a_corner.y * c
    );
    view.xy += rotated * a_params.x;
    gl_Position = u_projection * view;
    v_uv = a_corner * 0.5 + 0.5;
    v_color = a_color;
}
";

const PARTICLE_TEXTURED_FRAGMENT_330: &str = "\
#version 330
in vec2 v_uv;
in vec4 v_color;
uniform sampler2D u_texture;
uniform int u_use_texture;
uniform vec4 u_albedo;
out vec4 fragColor;
void main() {
    vec4 texel = texture(u_texture, v_uv);
    if (u_use_texture == 0) {
        texel = vec4(1.0, 1.0, 1.0, 1.0);
    }
    fragColor = vec4(v_color.rgb * texel.rgb * u_albedo.rgb, v_color.a * texel.a * u_albedo.a);
}
";

const PARTICLE_UNTEXTURED_FRAGMENT_330: &str = "\
#version 330
in vec2 v_uv;
in vec4 v_color;
uniform vec4 u_albedo;
out vec4 fragColor;
void main() {
    float d = length(v_uv - vec2(0.5, 0.5)) * 2.0;
    float alpha = clamp(1.0 - d, 0.0, 1.0);
    alpha = alpha * alpha * (3.0 - 2.0 * alpha);
    fragColor = vec4(v_color.rgb * u_albedo.rgb, v_color.a * alpha * u_albedo.a);
}
";

/// Build the deterministic GLSL 120 planar reflection surface program.
///
/// The vertex stage transforms positions/normals to world and view space and computes
/// reflected clip coordinates using `u_reflection_vp * world_pos` for projective texture
/// sampling. The fragment stage discards fragments below `u_clip_plane` (`dot(world, n)+d < 0`),
/// samples `u_reflection_texture` with perspective divide and optional UV distortion, applies
/// tint and a simple Fresnel blend toward `u_albedo`, and outputs the resulting color.
#[must_use]
pub fn planar_reflection_shader() -> ShaderProgram {
    ShaderProgram {
        name: "planar_reflection".to_owned(),
        vertex: PLANAR_REFLECTION_VERTEX.to_owned(),
        fragment: PLANAR_REFLECTION_FRAGMENT.to_owned(),
    }
}

const PLANAR_REFLECTION_VERTEX: &str = "\
#version 120
attribute vec3 a_position;
attribute vec2 a_uv;
attribute vec3 a_normal;
uniform mat4 u_projection;
uniform mat4 u_view;
uniform mat4 u_model;
uniform mat4 u_reflection_vp;
varying vec2 v_uv;
varying vec3 v_world_pos;
varying vec3 v_world_normal;
varying vec4 v_reflect_clip;
varying vec3 v_view_pos;
void main() {
    vec4 world = u_model * vec4(a_position, 1.0);
    v_world_pos = world.xyz;
    v_world_normal = mat3(u_model) * a_normal;
    v_reflect_clip = u_reflection_vp * world;
    vec4 view_pos = u_view * world;
    v_view_pos = view_pos.xyz;
    v_uv = a_uv;
    gl_Position = u_projection * view_pos;
}
";

const PLANAR_REFLECTION_FRAGMENT: &str = "\
#version 120
varying vec2 v_uv;
varying vec3 v_world_pos;
varying vec3 v_world_normal;
varying vec4 v_reflect_clip;
varying vec3 v_view_pos;
uniform sampler2D u_reflection_texture;
uniform vec4 u_albedo;
uniform vec4 u_tint;
uniform vec4 u_clip_plane;
uniform vec4 u_params; // x=distortion amplitude, y=phase, z=fresnel, w=reserved
void main() {
    if (dot(v_world_pos, u_clip_plane.xyz) + u_clip_plane.w < 0.0) {
        discard;
    }
    float denom = v_reflect_clip.w;
    if (abs(denom) < 0.0001) {
        denom = 0.0001;
    }
    vec2 uv = v_reflect_clip.xy / denom;
    uv = uv * 0.5 + vec2(0.5, 0.5);
    float distortion = max(u_params.x, 0.0);
    float phase = u_params.y;
    float fresnel_strength = clamp(u_params.z, 0.0, 1.0);
    float wave = sin((v_uv.y + phase) * 12.0) * 0.5 + cos((v_uv.x - phase) * 9.0) * 0.5;
    uv += vec2(wave, sin((v_uv.x + phase) * 10.0)) * distortion;
    uv = clamp(uv, 0.001, 0.999);
    vec4 refl = texture2D(u_reflection_texture, uv);
    vec3 n = normalize(v_world_normal);
    if (length(v_world_normal) < 0.0001) {
        n = vec3(0.0, 1.0, 0.0);
    }
    vec3 view_dir = normalize(-v_view_pos);
    float fresnel = fresnel_strength * pow(1.0 - clamp(abs(dot(n, view_dir)), 0.0, 1.0), 2.0);
    vec4 color = mix(refl * u_tint, u_albedo, clamp(fresnel, 0.0, 1.0));
    color.a = clamp(refl.a * u_tint.a * u_albedo.a, 0.0, 1.0);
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
    parse_version(stripped).map(|_| ())
}

fn parse_version(stripped: &str) -> Result<u32, ShaderError> {
    let trimmed = stripped.trim_start();
    let Some(after_directive) = trimmed.strip_prefix("#version") else {
        return Err(ShaderError::MissingVersion);
    };
    let first = after_directive.as_bytes().first().copied();
    if first.is_some_and(is_ident_continue) {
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
    Ok(version)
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
    is_vertex_stage: bool,
    uniforms: &mut BTreeMap<String, ShaderUniformKind>,
    attributes: &mut BTreeSet<String>,
) -> Result<(), ShaderError> {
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
                parse_declaration(&statement, is_vertex_stage, uniforms, attributes)?;
                statement.clear();
            }
            _ if depth == 0 => statement.push(text),
            _ => {}
        }
    }
    Ok(())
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
    is_vertex_stage: bool,
    uniforms: &mut BTreeMap<String, ShaderUniformKind>,
    attributes: &mut BTreeSet<String>,
) -> Result<(), ShaderError> {
    if tokens.len() < 3 {
        return Ok(());
    }
    match tokens[0] {
        "uniform" => parse_uniform(tokens, uniforms),
        "attribute" => {
            if is_identifier(tokens[1]) {
                parse_declared_names(tokens, 2, |name| {
                    attributes.insert(name.to_owned());
                    Ok(())
                })?;
            }
            Ok(())
        }
        "in" if is_vertex_stage => {
            if is_identifier(tokens[1]) {
                parse_declared_names(tokens, 2, |name| {
                    attributes.insert(name.to_owned());
                    Ok(())
                })?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Parse `uniform [precision] <type> <name>[, <name2>]...`.
///
/// Precision qualifiers (`highp`, `mediump`, `lowp`) are skipped, array suffixes and
/// initializers are ignored, and array uniforms are reflected with their base element type.
/// A name declared again with a different kind is a hard error.
fn parse_uniform(
    tokens: &[&str],
    uniforms: &mut BTreeMap<String, ShaderUniformKind>,
) -> Result<(), ShaderError> {
    let Some(&first) = tokens.get(1) else {
        return Ok(());
    };
    if !is_identifier(first) {
        return Ok(());
    }
    let (type_name, names_start) = if is_precision_qualifier(first) {
        let Some(&next) = tokens.get(2) else {
            return Ok(());
        };
        if !is_identifier(next) {
            return Ok(());
        }
        (next, 3)
    } else {
        (first, 2)
    };
    let kind = ShaderUniformKind::from_glsl(type_name);
    parse_declared_names(tokens, names_start, |name| {
        if let Some(&existing) = uniforms.get(name) {
            if existing != kind {
                return Err(ShaderError::ConflictingUniformType {
                    name: name.to_owned(),
                    first: existing,
                    second: kind,
                });
            }
        } else {
            uniforms.insert(name.to_owned(), kind);
        }
        Ok(())
    })
}

fn is_precision_qualifier(token: &str) -> bool {
    matches!(token, "highp" | "mediump" | "lowp")
}

fn parse_declared_names(
    tokens: &[&str],
    mut index: usize,
    mut on_name: impl FnMut(&str) -> Result<(), ShaderError>,
) -> Result<(), ShaderError> {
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
        on_name(name)?;
        if tokens.get(index) == Some(&",") {
            index += 1;
        } else {
            break;
        }
    }
    Ok(())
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
    fn planar_reflection_shader_validates_and_reflects() {
        let program = planar_reflection_shader();
        assert_eq!(program.name, "planar_reflection");
        program.validate().unwrap();
        let reflection = program.reflect().unwrap();
        assert_eq!(
            reflection.attributes,
            vec![
                "a_normal".to_owned(),
                "a_position".to_owned(),
                "a_uv".to_owned(),
            ]
        );
        assert!(reflection.uniforms.contains(&"u_reflection_vp".to_owned()));
        assert!(reflection
            .uniforms
            .contains(&"u_reflection_texture".to_owned()));
        assert!(reflection.uniforms.contains(&"u_clip_plane".to_owned()));
        assert!(reflection.uniforms.contains(&"u_params".to_owned()));
        assert_eq!(
            reflection.uniform_kind("u_reflection_texture"),
            Some(ShaderUniformKind::Sampler2D)
        );
        assert_eq!(
            reflection.uniform_kind("u_reflection_vp"),
            Some(ShaderUniformKind::Mat4)
        );
        assert_eq!(
            reflection.uniform_kind("u_clip_plane"),
            Some(ShaderUniformKind::Vec4)
        );
        assert!(program.fragment.contains("texture2D(u_reflection_texture"));
        assert!(program.fragment.contains("discard"));
        assert!(program.vertex.contains("u_reflection_vp * world"));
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
                "u_point_color".to_owned(),
                "u_point_light_count".to_owned(),
                "u_point_pos".to_owned(),
                "u_projection".to_owned(),
                "u_view".to_owned(),
            ]
        );
        assert!(untextured.vertex.contains("attribute vec3 a_normal;"));
        assert!(untextured
            .vertex
            .contains("v_normal = mat3(u_model) * a_normal;"));
        assert!(untextured.vertex.contains("varying vec3 v_world_pos;"));
        assert!(untextured
            .vertex
            .contains("v_world_pos = (u_model * vec4(a_position, 1.0)).xyz;"));
        assert!(untextured
            .fragment
            .contains("normalize(v_normal), normalize(u_light_dir)"));
        assert!(untextured
            .fragment
            .contains("uniform vec4 u_point_pos[16];"));
        assert!(untextured
            .fragment
            .contains("uniform vec4 u_point_color[16];"));
        assert!(untextured
            .fragment
            .contains("uniform int u_point_light_count;"));
        assert!(untextured.fragment.contains("for (int i = 0; i < 16; i++)"));
        assert!(untextured.fragment.contains("if (i < u_point_light_count)"));
        assert!(untextured
            .fragment
            .contains("float att = max(0.0, 1.0 - dist / range);"));
        assert!(untextured.fragment.contains("att = att * att;"));
        assert!(untextured
            .fragment
            .contains("vec3 to = u_point_pos[i].xyz - v_world_pos;"));
        assert!(untextured.fragment.contains("color.rgb *= lit;"));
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
                "u_point_color".to_owned(),
                "u_point_light_count".to_owned(),
                "u_point_pos".to_owned(),
                "u_projection".to_owned(),
                "u_texture".to_owned(),
                "u_use_texture".to_owned(),
                "u_view".to_owned(),
            ]
        );
        assert!(textured.fragment.contains("texture2D(u_texture, v_uv)"));
        assert!(textured.fragment.contains("u_use_texture != 0"));
        assert!(textured.fragment.contains("uniform vec4 u_point_pos[16];"));
        assert!(textured
            .fragment
            .contains("uniform vec4 u_point_color[16];"));
        assert!(textured
            .fragment
            .contains("uniform int u_point_light_count;"));
        assert!(textured.fragment.contains("color.rgb *= lit;"));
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
            "450",
            "#version 450\nvoid main() {}",
            "#version 450\nvoid main() {}",
        )
        .validate()
        .unwrap_err();
        assert_eq!(unsupported, ShaderError::UnsupportedVersion(450));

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

    fn uniform_types(program: &ShaderProgram) -> Vec<(String, ShaderUniformKind)> {
        let reflection = program.reflect().unwrap();
        assert_eq!(
            reflection.uniforms.len(),
            reflection.uniform_types.len(),
            "uniform names and typed uniforms must stay in sync"
        );
        for (name, uniform) in reflection.uniforms.iter().zip(&reflection.uniform_types) {
            assert_eq!(name, &uniform.name);
            assert_eq!(
                reflection.uniform_kind(name),
                Some(uniform.kind),
                "uniform_kind must find every reflected uniform"
            );
        }
        assert_eq!(reflection.uniform_kind("u_missing"), None);
        reflection
            .uniform_types
            .into_iter()
            .map(|uniform| (uniform.name, uniform.kind))
            .collect()
    }

    #[test]
    fn standard_shader_reflection_reports_typed_uniforms() {
        let untextured = uniform_types(&standard_material_shader(false));
        assert_eq!(
            untextured,
            vec![
                ("u_albedo".to_owned(), ShaderUniformKind::Vec4),
                ("u_model".to_owned(), ShaderUniformKind::Mat4),
                ("u_projection".to_owned(), ShaderUniformKind::Mat4),
                ("u_view".to_owned(), ShaderUniformKind::Mat4),
            ]
        );

        let textured = uniform_types(&standard_material_shader(true));
        assert_eq!(
            textured,
            vec![
                ("u_albedo".to_owned(), ShaderUniformKind::Vec4),
                ("u_model".to_owned(), ShaderUniformKind::Mat4),
                ("u_projection".to_owned(), ShaderUniformKind::Mat4),
                ("u_texture".to_owned(), ShaderUniformKind::Sampler2D),
                ("u_use_texture".to_owned(), ShaderUniformKind::Int),
                ("u_view".to_owned(), ShaderUniformKind::Mat4),
            ]
        );
    }

    #[test]
    fn lit_shader_reflection_reports_typed_uniforms() {
        let untextured = uniform_types(&standard_material_shader_lit(false));
        assert_eq!(
            untextured,
            vec![
                ("u_albedo".to_owned(), ShaderUniformKind::Vec4),
                ("u_ambient".to_owned(), ShaderUniformKind::Vec3),
                ("u_light_color".to_owned(), ShaderUniformKind::Vec3),
                ("u_light_dir".to_owned(), ShaderUniformKind::Vec3),
                ("u_model".to_owned(), ShaderUniformKind::Mat4),
                ("u_point_color".to_owned(), ShaderUniformKind::Vec4),
                ("u_point_light_count".to_owned(), ShaderUniformKind::Int),
                ("u_point_pos".to_owned(), ShaderUniformKind::Vec4),
                ("u_projection".to_owned(), ShaderUniformKind::Mat4),
                ("u_view".to_owned(), ShaderUniformKind::Mat4),
            ]
        );

        let textured = uniform_types(&standard_material_shader_lit(true));
        assert_eq!(
            textured,
            vec![
                ("u_albedo".to_owned(), ShaderUniformKind::Vec4),
                ("u_ambient".to_owned(), ShaderUniformKind::Vec3),
                ("u_light_color".to_owned(), ShaderUniformKind::Vec3),
                ("u_light_dir".to_owned(), ShaderUniformKind::Vec3),
                ("u_model".to_owned(), ShaderUniformKind::Mat4),
                ("u_point_color".to_owned(), ShaderUniformKind::Vec4),
                ("u_point_light_count".to_owned(), ShaderUniformKind::Int),
                ("u_point_pos".to_owned(), ShaderUniformKind::Vec4),
                ("u_projection".to_owned(), ShaderUniformKind::Mat4),
                ("u_texture".to_owned(), ShaderUniformKind::Sampler2D),
                ("u_use_texture".to_owned(), ShaderUniformKind::Int),
                ("u_view".to_owned(), ShaderUniformKind::Mat4),
            ]
        );
    }

    #[test]
    fn skinned_lit_shaders_validate_reflect_and_match_limits() {
        // CPU skeleton (skeleton::MAX_JOINTS) now supports 256 joints, but the
        // GL2 uniform palette stays at 64 for uniform-count safety (T-076).
        // The renderer must reject meshes with more than 64 joints with a typed
        // error until the GPU palette path is lifted.
        const _: () = assert!(SKINNED_MAX_JOINTS <= crate::skeleton::MAX_JOINTS);
        const _: () = assert!(SKINNED_MAX_INFLUENCES == crate::skinning::MAX_INFLUENCES);
        assert_eq!(SKINNED_MAX_JOINTS, 64);
        assert_eq!(SKINNED_MAX_INFLUENCES, 8);

        let untextured = standard_material_shader_skinned_lit(false);
        assert_eq!(untextured.name, "standard_skinned_lit_untextured");
        untextured.validate().unwrap();
        let reflection = untextured.reflect().unwrap();
        assert_eq!(
            reflection.attributes,
            vec![
                "a_joints".to_owned(),
                "a_joints2".to_owned(),
                "a_normal".to_owned(),
                "a_position".to_owned(),
                "a_uv".to_owned(),
                "a_weights".to_owned(),
                "a_weights2".to_owned(),
            ]
        );
        assert_eq!(
            reflection.uniforms,
            vec![
                "u_albedo".to_owned(),
                "u_ambient".to_owned(),
                "u_bone".to_owned(),
                "u_light_color".to_owned(),
                "u_light_dir".to_owned(),
                "u_model".to_owned(),
                "u_point_color".to_owned(),
                "u_point_light_count".to_owned(),
                "u_point_pos".to_owned(),
                "u_projection".to_owned(),
                "u_view".to_owned(),
            ]
        );
        assert_eq!(
            reflection.uniform_kind("u_bone"),
            Some(ShaderUniformKind::Mat4)
        );
        assert_eq!(
            reflection.uniform_kind("a_weights"),
            None,
            "attributes are not uniforms"
        );

        let textured = standard_material_shader_skinned_lit(true);
        assert_eq!(textured.name, "standard_skinned_lit_textured");
        textured.validate().unwrap();
        let textured_reflection = textured.reflect().unwrap();
        assert_eq!(
            textured_reflection.attributes, reflection.attributes,
            "textured and untextured skinned variants share attributes"
        );
        assert_eq!(
            textured_reflection.uniforms,
            vec![
                "u_albedo".to_owned(),
                "u_ambient".to_owned(),
                "u_bone".to_owned(),
                "u_light_color".to_owned(),
                "u_light_dir".to_owned(),
                "u_model".to_owned(),
                "u_point_color".to_owned(),
                "u_point_light_count".to_owned(),
                "u_point_pos".to_owned(),
                "u_projection".to_owned(),
                "u_texture".to_owned(),
                "u_use_texture".to_owned(),
                "u_view".to_owned(),
            ]
        );
        assert!(textured.fragment.contains("texture2D(u_texture, v_uv)"));
        assert!(textured.fragment.contains("u_use_texture != 0"));
        assert!(!untextured.fragment.contains("texture2D"));
        assert!(!untextured.fragment.contains("u_texture"));
        assert_eq!(
            untextured.vertex, textured.vertex,
            "both skinned variants share the LBS vertex stage"
        );
        assert_ne!(untextured.fragment, textured.fragment);
    }

    #[test]
    fn skinned_lit_vertex_shader_implements_lbs_in_model_space() {
        let program = standard_material_shader_skinned_lit(false);
        assert_eq!(program.vertex.matches("#version 120").count(), 1);
        assert!(!program.vertex.contains("#version 330"));
        assert!(!program.fragment.contains("#version 330"));
        assert!(program.vertex.contains("attribute vec3 a_position;"));
        assert!(program.vertex.contains("attribute vec2 a_uv;"));
        assert!(program.vertex.contains("attribute vec3 a_normal;"));
        assert!(program.vertex.contains("attribute vec4 a_joints;"));
        assert!(program.vertex.contains("attribute vec4 a_weights;"));
        assert!(program.vertex.contains("attribute vec4 a_joints2;"));
        assert!(program.vertex.contains("attribute vec4 a_weights2;"));
        assert!(program
            .vertex
            .contains("mat4 m7 = u_bone[int(clamp(a_joints2.w, 0.0, 63.0))];"));
        assert!(program.vertex.contains("a_weights2.w * (m7 * rest)"));
        assert!(program
            .vertex
            .contains("a_weights2.w * (mat3(m7) * a_normal)"));
        assert!(program.vertex.contains("uniform mat4 u_bone[64];"));
        assert!(program.vertex.contains("uniform mat4 u_projection;"));
        assert!(program.vertex.contains("uniform mat4 u_view;"));
        assert!(program.vertex.contains("uniform mat4 u_model;"));
        assert!(program.vertex.contains("mat3(m0) * a_normal"));
        assert!(program.vertex.contains("length(blended_normal) > 1e-6"));
        assert!(program.vertex.contains("? normalize(blended_normal)"));
        assert!(program.vertex.contains(": vec3(0.0, 1.0, 0.0);"));
        assert!(program
            .vertex
            .contains("v_normal = mat3(u_model) * skinned_normal;"));
        assert!(program
            .vertex
            .contains("gl_Position = u_projection * u_view * u_model * vec4(skinned.xyz, 1.0);"));
        assert!(program.vertex.contains("varying vec3 v_world_pos;"));
        assert!(program
            .vertex
            .contains("v_world_pos = (u_model * vec4(skinned.xyz, 1.0)).xyz;"));
        assert!(program
            .fragment
            .contains("normalize(v_normal), normalize(u_light_dir)"));
        assert!(program.fragment.contains("color.rgb *= lit;"));
        assert!(program.fragment.contains("uniform vec4 u_point_pos[16];"));
        assert!(program.fragment.contains("for (int i = 0; i < 16; i++)"));
    }

    #[test]
    fn skinned_lit_shaders_are_deterministic_and_unique_in_library() {
        assert_eq!(
            standard_material_shader_skinned_lit(false),
            standard_material_shader_skinned_lit(false)
        );
        assert_eq!(
            standard_material_shader_skinned_lit(true),
            standard_material_shader_skinned_lit(true)
        );
        let mut library = ShaderLibrary::new();
        for program in [
            standard_material_shader(false),
            standard_material_shader(true),
            standard_material_shader_lit(false),
            standard_material_shader_lit(true),
            standard_material_shader_skinned_lit(false),
            standard_material_shader_skinned_lit(true),
        ] {
            library.register(program).unwrap();
        }
        assert_eq!(
            library.names(),
            vec![
                "standard_lit_textured",
                "standard_lit_untextured",
                "standard_skinned_lit_textured",
                "standard_skinned_lit_untextured",
                "standard_textured",
                "standard_untextured",
            ]
        );
        let duplicate = library
            .register(standard_material_shader_skinned_lit(false))
            .unwrap_err();
        assert_eq!(
            duplicate,
            ShaderError::DuplicateName("standard_skinned_lit_untextured".to_owned())
        );
    }

    #[test]
    fn skinned_dq_lit_shaders_validate_reflect_and_expose_contract() {
        for version in [
            SkinnedShaderGlslVersion::Glsl120,
            SkinnedShaderGlslVersion::Glsl330,
        ] {
            let untextured = standard_material_shader_skinned_dq_lit(false, version);
            let textured = standard_material_shader_skinned_dq_lit(true, version);
            untextured.validate().unwrap();
            textured.validate().unwrap();
            let refl = untextured.reflect().unwrap();
            assert_eq!(
                refl.uniform_kind("u_bone_real"),
                Some(ShaderUniformKind::Vec4)
            );
            assert_eq!(
                refl.uniform_kind("u_bone_dual"),
                Some(ShaderUniformKind::Vec4)
            );
            assert_eq!(refl.uniform_kind("u_bone"), None);
            assert!(refl.attributes.iter().any(|name| name == "a_joints"));
            assert!(refl.attributes.iter().any(|name| name == "a_weights"));
            assert!(refl.attributes.iter().any(|name| name == "a_joints2"));
            assert!(refl.attributes.iter().any(|name| name == "a_weights2"));
            assert_eq!(refl.attributes.len(), 7);
            assert!(untextured.vertex.contains("dot(pivot, r1)"));
            assert!(untextured.vertex.contains("dot(pivot, r7)"));
            assert!(untextured.vertex.contains("a_weights2.w * r7"));
            assert!(untextured.vertex.contains("a_weights2.w * d7"));
            assert!(untextured.vertex.contains("bd = bd - br * dot(br, bd);"));
            assert!(untextured.vertex.contains("u_bone_real[64]"));
            assert!(untextured.vertex.contains("u_bone_dual[64]"));
            assert!(untextured.vertex.contains("a_joints2"));
            assert!(untextured.vertex.contains("a_weights2"));
            assert!(untextured.vertex.contains("ivec4 ji2"));
            match version {
                SkinnedShaderGlslVersion::Glsl120 => {
                    assert!(untextured.vertex.contains("attribute vec4 a_joints2;"));
                    assert!(untextured.vertex.contains("attribute vec4 a_weights2;"));
                }
                SkinnedShaderGlslVersion::Glsl330 => {
                    assert!(untextured.vertex.contains("in vec4 a_joints2;"));
                    assert!(untextured.vertex.contains("in vec4 a_weights2;"));
                }
            }
            assert_eq!(
                textured.reflect().unwrap().uniform_kind("u_texture"),
                Some(ShaderUniformKind::Sampler2D)
            );
            let version_line = version.version_line();
            assert!(untextured.vertex.starts_with(version_line));
            assert!(textured.fragment.starts_with(version_line));
        }
    }

    #[test]
    fn skinned_shaders_expose_paired_eight_influence_attributes_for_legacy_and_new_data() {
        let programs = [
            standard_material_shader_skinned_lit(false),
            standard_material_shader_skinned_lit(true),
            standard_material_shader_skinned_dq_lit(false, SkinnedShaderGlslVersion::Glsl120),
            standard_material_shader_skinned_dq_lit(true, SkinnedShaderGlslVersion::Glsl120),
            standard_material_shader_skinned_dq_lit(false, SkinnedShaderGlslVersion::Glsl330),
            standard_material_shader_skinned_dq_lit(true, SkinnedShaderGlslVersion::Glsl330),
        ];
        for program in programs {
            program.validate().unwrap();
            let reflection = program.reflect().unwrap();
            for required in [
                "a_joints",
                "a_weights",
                "a_joints2",
                "a_weights2",
                "a_position",
                "a_uv",
                "a_normal",
            ] {
                assert!(
                    reflection.attributes.iter().any(|name| name == required),
                    "{} missing attribute {required}",
                    program.name
                );
            }
            // The first block still matches the legacy four-influence contract;
            // the second block is additive and weighted by a_weights2.
            assert!(
                program.vertex.contains("u_bone[64]") || program.vertex.contains("u_bone_real[64]")
            );
            assert!(!program.vertex.contains("a_joints3"));
            assert!(!program.vertex.contains("a_joints4"));
        }
        let lbs = standard_material_shader_skinned_lit(false);
        for token in [
            "a_weights.x * (m0 * rest)",
            "a_weights.w * (m3 * rest)",
            "a_weights2.x * (m4 * rest)",
            "a_weights2.w * (m7 * rest)",
        ] {
            assert!(lbs.vertex.contains(token), "LBS missing {token}");
        }
        let dq = standard_material_shader_skinned_dq_lit(false, SkinnedShaderGlslVersion::Glsl330);
        for token in [
            "ivec4 ji2 = ivec4(",
            "vec4 r7 = u_bone_real[ji2.w];",
            "vec4 d7 = u_bone_dual[ji2.w];",
            "a_weights2.w * r7",
            "a_weights2.w * d7",
        ] {
            assert!(dq.vertex.contains(token), "DQ missing {token}");
        }
    }

    #[test]
    fn reflection_handles_precision_arrays_initializers_and_other_types() {
        let vertex = "\
#version 120
uniform highp float u_scale, u_bias;
uniform mediump vec3 u_dir, u_axis;
uniform lowp bool u_flag;
uniform highp sampler2D u_tex;
uniform samplerCube u_cube;
uniform mat2 u_m2;
uniform mat3 u_m3;
uniform mat4 u_m4;
uniform int u_i;
uniform vec2 u_v2;
uniform ivec2 u_unknown;
uniform vec4 u_palette[4];
uniform vec4 u_initialized = vec4(1.0, 2.0, 3.0, 4.0);
void main() {
    gl_Position = vec4(0.0);
}
";
        let fragment = "\
#version 120
uniform highp float u_scale;
uniform vec3 u_shared;
void main() {
    gl_FragColor = vec4(u_shared, u_scale);
}
";
        let program = ShaderProgram::new("typed", vertex, fragment);
        let reflection = program.reflect().unwrap();
        let expected = vec![
            ("u_axis".to_owned(), ShaderUniformKind::Vec3),
            ("u_bias".to_owned(), ShaderUniformKind::Float),
            ("u_cube".to_owned(), ShaderUniformKind::SamplerCube),
            ("u_dir".to_owned(), ShaderUniformKind::Vec3),
            ("u_flag".to_owned(), ShaderUniformKind::Bool),
            ("u_i".to_owned(), ShaderUniformKind::Int),
            ("u_initialized".to_owned(), ShaderUniformKind::Vec4),
            ("u_m2".to_owned(), ShaderUniformKind::Mat2),
            ("u_m3".to_owned(), ShaderUniformKind::Mat3),
            ("u_m4".to_owned(), ShaderUniformKind::Mat4),
            ("u_palette".to_owned(), ShaderUniformKind::Vec4),
            ("u_scale".to_owned(), ShaderUniformKind::Float),
            ("u_shared".to_owned(), ShaderUniformKind::Vec3),
            ("u_tex".to_owned(), ShaderUniformKind::Sampler2D),
            ("u_unknown".to_owned(), ShaderUniformKind::Other),
            ("u_v2".to_owned(), ShaderUniformKind::Vec2),
        ];
        assert_eq!(
            reflection
                .uniform_types
                .iter()
                .map(|u| (u.name.clone(), u.kind))
                .collect::<Vec<_>>(),
            expected
        );
        assert_eq!(
            reflection.uniforms,
            expected
                .iter()
                .map(|(name, _)| name.clone())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            reflection.uniform_kind("u_unknown"),
            Some(ShaderUniformKind::Other)
        );
        assert_eq!(reflection.uniform_kind("u_nope"), None);
        assert_eq!(ShaderUniformKind::from_glsl("vec4").glsl_name(), "vec4");
        assert_eq!(ShaderUniformKind::from_glsl("ivec4").glsl_name(), "other");
    }

    #[test]
    fn reflection_rejects_conflicting_uniform_types() {
        let cross_stage = ShaderProgram::new(
            "conflict",
            "#version 120\nuniform vec4 u_shared;\nvoid main() {}",
            "#version 120\nuniform float u_shared;\nvoid main() {}",
        );
        assert_eq!(
            cross_stage.reflect().unwrap_err(),
            ShaderError::ConflictingUniformType {
                name: "u_shared".to_owned(),
                first: ShaderUniformKind::Vec4,
                second: ShaderUniformKind::Float,
            }
        );

        let same_stage = ShaderProgram::new(
            "conflict-same-stage",
            "#version 120\nuniform mat4 u_m;\nuniform sampler2D u_m;\nvoid main() {}",
            "#version 120\nvoid main() {}",
        );
        assert_eq!(
            same_stage.reflect().unwrap_err(),
            ShaderError::ConflictingUniformType {
                name: "u_m".to_owned(),
                first: ShaderUniformKind::Mat4,
                second: ShaderUniformKind::Sampler2D,
            }
        );
        assert_eq!(
            ShaderError::ConflictingUniformType {
                name: "u_m".to_owned(),
                first: ShaderUniformKind::Mat4,
                second: ShaderUniformKind::Sampler2D,
            }
            .to_string(),
            "uniform 'u_m' is declared with conflicting types mat4 and sampler2D"
        );
    }

    #[test]
    fn particle_billboard_shaders_validate_reflect_and_are_distinct() {
        let untextured = particle_billboard_shader(false);
        let textured = particle_billboard_shader(true);
        assert_eq!(untextured.name, "particle_billboard_untextured");
        assert_eq!(textured.name, "particle_billboard_textured");
        untextured.validate().unwrap();
        textured.validate().unwrap();
        assert_eq!(untextured.vertex, textured.vertex);
        assert_ne!(untextured.fragment, textured.fragment);
        for src in [&untextured.vertex, &untextured.fragment, &textured.fragment] {
            assert!(src.contains("#version 120"));
            assert!(!src.contains("#version 330"));
        }
        let ur = untextured.reflect().unwrap();
        assert_eq!(
            ur.attributes,
            vec![
                "a_center".to_owned(),
                "a_color".to_owned(),
                "a_corner".to_owned(),
                "a_params".to_owned()
            ]
        );
        assert_eq!(
            ur.uniforms,
            vec![
                "u_albedo".to_owned(),
                "u_model".to_owned(),
                "u_projection".to_owned(),
                "u_view".to_owned()
            ]
        );
        assert_eq!(ur.uniform_kind("u_albedo"), Some(ShaderUniformKind::Vec4));
        let tr = textured.reflect().unwrap();
        assert_eq!(tr.attributes, ur.attributes);
        assert_eq!(
            tr.uniforms,
            vec![
                "u_albedo".to_owned(),
                "u_model".to_owned(),
                "u_projection".to_owned(),
                "u_texture".to_owned(),
                "u_use_texture".to_owned(),
                "u_view".to_owned()
            ]
        );
        assert_eq!(tr.uniform_kind("u_albedo"), Some(ShaderUniformKind::Vec4));
        assert_eq!(
            tr.uniform_kind("u_texture"),
            Some(ShaderUniformKind::Sampler2D)
        );
        assert_eq!(
            tr.uniform_kind("u_use_texture"),
            Some(ShaderUniformKind::Int)
        );
    }

    #[test]
    fn particle_billboard_shader_source_contract() {
        let untextured = particle_billboard_shader(false);
        let textured = particle_billboard_shader(true);
        let v = &untextured.vertex;
        for token in [
            "attribute vec3 a_center;",
            "attribute vec2 a_corner;",
            "attribute vec4 a_color;",
            "attribute vec3 a_params;",
            "uniform mat4 u_projection;",
            "uniform mat4 u_view;",
            "uniform mat4 u_model;",
            "u_model * vec4(a_center, 1.0)",
            "u_view * world",
            "sin(a_params.y)",
            "cos(a_params.y)",
            "rotated * a_params.x",
            "u_projection * view",
            "a_corner * 0.5 + 0.5",
            "v_color = a_color;",
        ] {
            assert!(v.contains(token), "vertex missing token: {token}");
        }
        for absent in [
            "a_normal",
            "a_uv",
            "u_light_dir",
            "u_ambient",
            "u_bone",
            "a_joints",
        ] {
            assert!(!v.contains(absent), "vertex must not contain {absent}");
            assert!(
                !untextured.fragment.contains(absent),
                "fragment must not contain {absent}"
            );
        }
        let uf = &untextured.fragment;
        assert!(uf.contains("uniform vec4 u_albedo;"));
        assert!(uf.contains("length(v_uv - vec2(0.5, 0.5)) * 2.0"));
        assert!(uf.contains("clamp(1.0 - d, 0.0, 1.0)"));
        assert!(uf.contains("alpha * alpha * (3.0 - 2.0 * alpha)"));
        assert!(uf.contains(
            "gl_FragColor = vec4(v_color.rgb * u_albedo.rgb, v_color.a * alpha * u_albedo.a);"
        ));
        assert!(!uf.contains("texture2D"));
        assert!(!uf.contains('/'));
        let tf = &textured.fragment;
        assert!(tf.contains("uniform sampler2D u_texture;"));
        assert!(tf.contains("uniform int u_use_texture;"));
        assert!(tf.contains("uniform vec4 u_albedo;"));
        assert!(tf.contains("texture2D(u_texture, v_uv)"));
        assert!(tf.contains("u_use_texture == 0"));
        assert!(tf.contains(
            "gl_FragColor = vec4(v_color.rgb * texel.rgb * u_albedo.rgb, v_color.a * texel.a * u_albedo.a);"
        ));
    }

    #[test]
    fn particle_billboard_shader_is_deterministic_and_registry_distinct() {
        assert_eq!(
            particle_billboard_shader(false),
            particle_billboard_shader(false)
        );
        assert_eq!(
            particle_billboard_shader(true),
            particle_billboard_shader(true)
        );
        let mut lib = ShaderLibrary::new();
        lib.register(particle_billboard_shader(false)).unwrap();
        lib.register(particle_billboard_shader(true)).unwrap();
        assert_eq!(
            lib.names(),
            vec![
                "particle_billboard_textured",
                "particle_billboard_untextured"
            ]
        );
        let err = lib.register(particle_billboard_shader(false)).unwrap_err();
        assert_eq!(
            err,
            ShaderError::DuplicateName("particle_billboard_untextured".to_owned())
        );
    }

    #[test]
    fn particle_billboard_instanced_shaders_validate_reflect_and_are_distinct() {
        let untextured = particle_billboard_instanced_shader(false);
        let textured = particle_billboard_instanced_shader(true);
        let untextured_330 = particle_billboard_instanced_shader_330(false);
        let textured_330 = particle_billboard_instanced_shader_330(true);

        untextured.validate().unwrap();
        textured.validate().unwrap();
        untextured_330.validate().unwrap();
        textured_330.validate().unwrap();

        let refl = untextured.reflect().unwrap();
        let names: Vec<&str> = refl.uniforms.iter().map(String::as_str).collect();
        assert!(names.contains(&"u_projection"));
        assert!(names.contains(&"u_view"));
        assert!(names.contains(&"u_model"));
        assert!(names.contains(&"u_albedo"));
        assert!(refl.uniform_kind("u_texture").is_none());

        let refl_t = textured.reflect().unwrap();
        assert_eq!(
            refl_t.uniform_kind("u_texture"),
            Some(ShaderUniformKind::Sampler2D)
        );
        assert_eq!(
            refl_t.uniform_kind("u_use_texture"),
            Some(ShaderUniformKind::Int)
        );

        // 330 variants use same uniform contract.
        let refl_330 = textured_330.reflect().unwrap();
        assert_eq!(
            refl_330.uniform_kind("u_projection"),
            Some(ShaderUniformKind::Mat4)
        );
        assert_eq!(
            refl_330.uniform_kind("u_texture"),
            Some(ShaderUniformKind::Sampler2D)
        );

        assert_ne!(untextured.name, textured.name);
        assert_ne!(untextured.vertex, textured_330.vertex);
        assert!(untextured.vertex.contains("attribute vec2 a_corner;"));
        assert!(untextured.vertex.contains("attribute vec3 a_center;"));
        assert!(untextured_330.vertex.contains("in vec2 a_corner;"));
        assert!(untextured_330.vertex.contains("in vec3 a_center;"));
        assert!(untextured_330.vertex.contains("#version 330"));
        assert!(textured_330.fragment.contains("out vec4 fragColor;"));
    }

    #[test]
    fn particle_billboard_instanced_shader_is_deterministic_and_registry_distinct() {
        assert_eq!(
            particle_billboard_instanced_shader(false),
            particle_billboard_instanced_shader(false)
        );
        assert_eq!(
            particle_billboard_instanced_shader_330(true),
            particle_billboard_instanced_shader_330(true)
        );
        let mut lib = ShaderLibrary::new();
        lib.register(particle_billboard_instanced_shader(false))
            .unwrap();
        lib.register(particle_billboard_instanced_shader(true))
            .unwrap();
        lib.register(particle_billboard_instanced_shader_330(false))
            .unwrap();
        lib.register(particle_billboard_instanced_shader_330(true))
            .unwrap();
        assert_eq!(
            lib.names(),
            vec![
                "particle_billboard_instanced_textured",
                "particle_billboard_instanced_textured_330",
                "particle_billboard_instanced_untextured",
                "particle_billboard_instanced_untextured_330",
            ]
        );
    }

    #[test]
    fn source_hash_matches_fnv1a_vectors_and_is_deterministic() {
        // Standard 64-bit FNV-1a test vectors.
        assert_eq!(shader_source_hash(""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(shader_source_hash("a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(shader_source_hash("foobar"), 0x8594_4171_f739_67e8);
        let source = "#version 120\nvoid main() {}\n";
        assert_eq!(shader_source_hash(source), shader_source_hash(source));
    }

    #[test]
    fn cache_key_is_deterministic_and_depends_only_on_source_and_version() {
        let vertex = "#version 120\nuniform vec4 u_tint;\nvoid main() { gl_Position = vec4(0.0); }";
        let fragment = "#version 120\nuniform vec4 u_tint;\nvoid main() { gl_FragColor = u_tint; }";
        let first = ShaderProgram::new("first", vertex, fragment);
        let renamed = ShaderProgram::new("renamed", vertex, fragment);
        let key_first = first.cache_key().unwrap();
        let key_renamed = renamed.cache_key().unwrap();
        assert_eq!(key_first, key_renamed);
        assert_eq!(key_first, ShaderCacheKey::from_program(&first).unwrap());
        assert_eq!(key_first.version, 120);
        assert_eq!(key_first.vertex_hash, shader_source_hash(vertex));
        assert_eq!(key_first.fragment_hash, shader_source_hash(fragment));

        let other_fragment =
            "#version 120\nuniform vec4 u_tint;\nvoid main() { gl_FragColor = vec4(1.0); }";
        let changed_fragment = ShaderProgram::new("first", vertex, other_fragment);
        let key_fragment = changed_fragment.cache_key().unwrap();
        assert_eq!(key_fragment.vertex_hash, key_first.vertex_hash);
        assert_ne!(key_fragment.fragment_hash, key_first.fragment_hash);
        assert_ne!(key_fragment, key_first);

        let other_vertex =
            "#version 120\nuniform vec4 u_tint;\nvoid main() { gl_Position = vec4(1.0); }";
        let changed_vertex = ShaderProgram::new("first", other_vertex, fragment);
        let key_vertex = changed_vertex.cache_key().unwrap();
        assert_ne!(key_vertex.vertex_hash, key_first.vertex_hash);
        assert_eq!(key_vertex.fragment_hash, key_first.fragment_hash);
        assert_ne!(key_vertex, key_first);

        let older = ShaderProgram::new(
            "old",
            "#version 110\nuniform vec4 u_tint;\nvoid main() { gl_Position = vec4(0.0); }",
            fragment,
        );
        let key_older = older.cache_key().unwrap();
        assert_eq!(key_older.version, 110);
        assert_ne!(key_older, key_first);
    }

    #[test]
    fn cache_key_rejects_invalid_programs_with_typed_errors() {
        let invalid = ShaderProgram::new(
            "broken",
            "#version 450\nvoid main() {}",
            "#version 120\nvoid main() {}",
        );
        assert_eq!(
            invalid.cache_key(),
            Err(ShaderError::UnsupportedVersion(450))
        );
        assert_eq!(
            ShaderCacheKey::from_program(&invalid),
            Err(ShaderError::UnsupportedVersion(450))
        );
        let empty = ShaderProgram::new("empty", "", "#version 120\nvoid main() {}");
        assert_eq!(empty.cache_key(), Err(ShaderError::EmptySource));
    }

    #[test]
    fn cache_key_ordering_is_deterministic_in_btree_map() {
        let mut keys = BTreeMap::new();
        for tag in ["zeta", "alpha", "middle"] {
            let source = ShaderProgram::new(
                tag,
                format!("#version 120\n// {tag}\nvoid main() {{}}"),
                format!("#version 120\n// {tag}\nvoid main() {{}}"),
            );
            keys.insert(source.cache_key().unwrap(), tag);
        }
        let ordered: Vec<ShaderCacheKey> = keys.keys().copied().collect();
        assert_eq!(ordered.len(), 3);
        assert!(ordered.windows(2).all(|pair| pair[0] < pair[1]));
        let reversed: Vec<(ShaderCacheKey, &str)> =
            keys.iter().rev().map(|(k, v)| (*k, *v)).collect();
        let mut forward: Vec<(ShaderCacheKey, &str)> = keys.iter().map(|(k, v)| (*k, *v)).collect();
        forward.reverse();
        assert_eq!(reversed, forward);
    }

    fn pbr_shader_cases() -> [(ShaderProgram, bool, u32, bool); 4] {
        [
            (standard_material_shader_pbr_lit(false), false, 120, false),
            (standard_material_shader_pbr_lit(true), true, 120, true),
            (
                standard_material_shader_pbr_lit_330(false),
                false,
                330,
                false,
            ),
            (standard_material_shader_pbr_lit_330(true), true, 330, true),
        ]
    }

    fn assert_pbr_color_grade_contract(program: &ShaderProgram) {
        let reflection = match program.reflect() {
            Ok(reflection) => reflection,
            Err(error) => panic!("{} reflection failed: {error}", program.name),
        };
        for (name, kind) in [
            ("u_grade_enabled", ShaderUniformKind::Int),
            ("u_exposure_ev", ShaderUniformKind::Float),
            ("u_tone_map", ShaderUniformKind::Int),
            ("u_gamma", ShaderUniformKind::Float),
            ("u_contrast", ShaderUniformKind::Float),
            ("u_saturation", ShaderUniformKind::Float),
            ("u_temperature", ShaderUniformKind::Float),
            ("u_tint", ShaderUniformKind::Float),
            ("u_vignette", ShaderUniformKind::Float),
            ("u_viewport", ShaderUniformKind::Vec2),
        ] {
            assert_eq!(
                reflection.uniform_kind(name),
                Some(kind),
                "{} uniform {name}",
                program.name
            );
        }
        for declaration in [
            "uniform int u_grade_enabled;",
            "uniform float u_exposure_ev;",
            "uniform int u_tone_map;",
            "uniform float u_gamma;",
            "uniform float u_contrast;",
            "uniform float u_saturation;",
            "uniform float u_temperature;",
            "uniform float u_tint;",
            "uniform float u_vignette;",
            "uniform vec2 u_viewport;",
        ] {
            assert!(
                program.fragment.contains(declaration),
                "{} missing {declaration}",
                program.name
            );
        }
        for token in [
            "if (u_grade_enabled != 0)",
            "color.rgb = pbr_grade_color(color.rgb);",
            "vec3 graded = rgb * pow(2.0, u_exposure_ev);",
            "float r_gain = max(1.0 + u_temperature * 0.25 - u_tint * 0.1, 0.0);",
            "float g_gain = max(1.0 + u_tint * 0.25, 0.0);",
            "float b_gain = max(1.0 - u_temperature * 0.25 - u_tint * 0.1, 0.0);",
            "graded = (graded - vec3(0.18, 0.18, 0.18)) * u_contrast + vec3(0.18, 0.18, 0.18);",
            "float luma = dot(graded, vec3(0.2126, 0.7152, 0.0722));",
            "vec2 uv = gl_FragCoord.xy / max(u_viewport, vec2(1.0, 1.0));",
            "float factor = clamp(1.0 - u_vignette * dist * dist, 0.0, 1.0);",
            "pbr_grade_tonemap_channel(graded.r)",
            "if (u_tone_map == 0)",
            "else if (u_tone_map == 1)",
            "else if (u_tone_map == 2)",
            "else if (u_tone_map == 3)",
            "else if (u_tone_map == 4)",
            "float inv_gamma = 1.0 / max(u_gamma, 0.1);",
        ] {
            assert!(
                program.fragment.contains(token),
                "{} missing {token}",
                program.name
            );
        }
    }

    #[test]
    fn pbr_shader_color_grade_contract_matches_all_variants() {
        for (program, _, _, _) in &pbr_shader_cases() {
            assert_pbr_color_grade_contract(program);
        }
        for use_texture in [false, true] {
            assert_pbr_color_grade_contract(&standard_material_shader_pbr_skinned_lit(use_texture));
            for version in [
                SkinnedShaderGlslVersion::Glsl120,
                SkinnedShaderGlslVersion::Glsl330,
            ] {
                assert_pbr_color_grade_contract(&standard_material_shader_pbr_skinned_dq_lit(
                    use_texture,
                    version,
                ));
            }
        }
    }

    #[test]
    fn pbr_shaders_validate_reflect_contract() {
        for (program, textured, _, _) in &pbr_shader_cases() {
            program.validate().unwrap();
            let reflection = program.reflect().unwrap();
            assert_eq!(
                reflection.attributes,
                vec![
                    "a_normal".to_owned(),
                    "a_position".to_owned(),
                    "a_uv".to_owned()
                ]
            );
            let mut expected_uniforms = vec![
                "u_albedo".to_owned(),
                "u_ambient".to_owned(),
                "u_contrast".to_owned(),
                "u_emissive".to_owned(),
                "u_emissive_map".to_owned(),
                "u_exposure_ev".to_owned(),
                "u_gamma".to_owned(),
                "u_grade_enabled".to_owned(),
                "u_has_emissive_map".to_owned(),
                "u_has_mr_map".to_owned(),
                "u_has_occlusion_map".to_owned(),
                "u_light_color".to_owned(),
                "u_light_dir".to_owned(),
                "u_metallic".to_owned(),
                "u_metallic_roughness_map".to_owned(),
                "u_model".to_owned(),
                "u_occlusion_map".to_owned(),
                "u_point_color".to_owned(),
                "u_point_light_count".to_owned(),
                "u_point_pos".to_owned(),
                "u_projection".to_owned(),
                "u_roughness".to_owned(),
                "u_saturation".to_owned(),
                "u_temperature".to_owned(),
                "u_tint".to_owned(),
                "u_tone_map".to_owned(),
                "u_view".to_owned(),
                "u_viewport".to_owned(),
                "u_vignette".to_owned(),
            ];
            if *textured {
                expected_uniforms.push("u_texture".to_owned());
                expected_uniforms.push("u_use_texture".to_owned());
                expected_uniforms.sort();
            }
            assert_eq!(reflection.uniforms, expected_uniforms, "{}", program.name);
            assert_eq!(
                reflection.uniform_kind("u_albedo"),
                Some(ShaderUniformKind::Vec4)
            );
            assert_eq!(
                reflection.uniform_kind("u_metallic"),
                Some(ShaderUniformKind::Float)
            );
            assert_eq!(
                reflection.uniform_kind("u_roughness"),
                Some(ShaderUniformKind::Float)
            );
            assert_eq!(
                reflection.uniform_kind("u_emissive"),
                Some(ShaderUniformKind::Vec3)
            );
            assert_eq!(
                reflection.uniform_kind("u_point_pos"),
                Some(ShaderUniformKind::Vec4)
            );
            assert_eq!(
                reflection.uniform_kind("u_point_color"),
                Some(ShaderUniformKind::Vec4)
            );
            assert_eq!(
                reflection.uniform_kind("u_point_light_count"),
                Some(ShaderUniformKind::Int)
            );
            assert_eq!(
                reflection.uniform_kind("u_model"),
                Some(ShaderUniformKind::Mat4)
            );
            if *textured {
                assert_eq!(
                    reflection.uniform_kind("u_texture"),
                    Some(ShaderUniformKind::Sampler2D)
                );
                assert_eq!(
                    reflection.uniform_kind("u_use_texture"),
                    Some(ShaderUniformKind::Int)
                );
                assert_eq!(
                    reflection.uniform_kind("u_light_dir"),
                    Some(ShaderUniformKind::Vec3)
                );
            } else {
                assert_eq!(reflection.uniform_kind("u_texture"), None);
                assert_eq!(reflection.uniform_kind("u_use_texture"), None);
            }
        }
    }

    #[test]
    fn pbr_shader_sources_contain_pbr_terms() {
        for (program, _textured, version, has_texture_stage) in &pbr_shader_cases() {
            let expected_version = format!("#version {version}\n");
            assert!(program.vertex.starts_with(&expected_version));
            assert!(program.fragment.starts_with(&expected_version));
            assert!(program.vertex.contains("a_position"));
            assert!(program.vertex.contains("a_uv"));
            assert!(program.vertex.contains("a_normal"));
            assert!(program.fragment.contains("GGX"));
            assert!(program.fragment.contains("Fresnel"));
            assert!(program.fragment.contains("Schlick"));
            assert!(program.fragment.contains("u_metallic"));
            assert!(program.fragment.contains("u_roughness"));
            assert!(program.fragment.contains("u_emissive"));
            assert!(program.fragment.contains("uniform vec4 u_point_pos[16];"));
            assert!(program.fragment.contains("uniform vec4 u_point_color[16];"));
            assert!(program
                .fragment
                .contains("uniform int u_point_light_count;"));
            assert!(program.fragment.contains("for (int i = 0; i < 16; i++)"));
            assert!(program.fragment.contains("if (i < u_point_light_count)"));
            assert!(program
                .fragment
                .contains("float att = max(0.0, 1.0 - dist / range);"));
            assert!(program.fragment.contains("att = att * att;"));
            assert!(program.fragment.contains("normalize(v_normal)"));
            assert!(program.fragment.contains("length(v_normal)"));
            assert!(program.fragment.contains("float c5 = c2 * c2 * c;"));
            assert!(!program.fragment.contains("pow(-"));
            assert!(!program.fragment.contains("pow(1.0 - clamp("));

            if *version == 120 {
                assert!(program.vertex.contains("attribute vec3 a_position;"));
                assert!(program.vertex.contains("attribute vec2 a_uv;"));
                assert!(program.vertex.contains("attribute vec3 a_normal;"));
                assert!(!program.fragment.contains("fragColor"));
                if *has_texture_stage {
                    assert!(program.fragment.contains("texture2D(u_texture, v_uv)"));
                    assert!(program.fragment.contains("u_use_texture != 0"));
                } else {
                    assert!(!program.fragment.contains("texture2D(u_texture"));
                    assert!(!program.fragment.contains("sampler2D u_texture;"));
                    assert!(!program.fragment.contains("u_use_texture"));
                }
            } else {
                assert!(program.vertex.contains("in vec3 a_position;"));
                assert!(program.vertex.contains("in vec2 a_uv;"));
                assert!(program.vertex.contains("in vec3 a_normal;"));
                assert!(program.fragment.contains("out vec4 fragColor;"));
                assert!(!program.vertex.contains("attribute "));
                assert!(!program.fragment.contains("varying "));
                assert!(!program.fragment.contains("gl_FragColor"));
                if *has_texture_stage {
                    assert!(program.fragment.contains("texture(u_texture, v_uv)"));
                    assert!(program.fragment.contains("u_use_texture != 0"));
                } else {
                    assert!(!program.fragment.contains("texture(u_texture"));
                    assert!(!program.fragment.contains("sampler2D u_texture;"));
                    assert!(!program.fragment.contains("u_use_texture"));
                }
            }
        }
    }

    #[test]
    fn pbr_shader_texture_map_contract_is_reflected_and_gltf_compatible() {
        let mut programs: Vec<(ShaderProgram, bool, bool)> = Vec::new();
        for (program, textured, version, _) in pbr_shader_cases() {
            programs.push((program, textured, version == 330));
        }
        for use_texture in [false, true] {
            programs.push((
                standard_material_shader_pbr_skinned_lit(use_texture),
                use_texture,
                false,
            ));
            for version in [
                SkinnedShaderGlslVersion::Glsl120,
                SkinnedShaderGlslVersion::Glsl330,
            ] {
                programs.push((
                    standard_material_shader_pbr_skinned_dq_lit(use_texture, version),
                    use_texture,
                    version == SkinnedShaderGlslVersion::Glsl330,
                ));
            }
        }
        for (program, textured, is_330) in programs {
            let reflection = program.reflect().unwrap();
            for (name, kind) in [
                ("u_metallic_roughness_map", ShaderUniformKind::Sampler2D),
                ("u_emissive_map", ShaderUniformKind::Sampler2D),
                ("u_occlusion_map", ShaderUniformKind::Sampler2D),
                ("u_has_mr_map", ShaderUniformKind::Int),
                ("u_has_emissive_map", ShaderUniformKind::Int),
                ("u_has_occlusion_map", ShaderUniformKind::Int),
            ] {
                assert_eq!(
                    reflection.uniform_kind(name),
                    Some(kind),
                    "{} uniform {name}",
                    program.name
                );
            }
            let fragment = &program.fragment;
            for token in [
                "uniform sampler2D u_metallic_roughness_map;",
                "uniform sampler2D u_emissive_map;",
                "uniform sampler2D u_occlusion_map;",
                "uniform int u_has_mr_map;",
                "uniform int u_has_emissive_map;",
                "uniform int u_has_occlusion_map;",
                "if (u_has_mr_map != 0)",
                "clamp(roughness_factor * clamp(mr.g, 0.0, 1.0), 0.04, 1.0)",
                "clamp(metallic_factor * clamp(mr.b, 0.0, 1.0), 0.0, 1.0)",
                "if (u_has_emissive_map != 0)",
                "emissive = max(emissive * emissive_sample, vec3(0.0, 0.0, 0.0));",
                "if (u_has_occlusion_map != 0)",
                "occlusion = clamp(",
                "vec3 lit = u_ambient * base_color * occlusion + emissive;",
                "pbr_apply_texture_maps(v_uv,",
            ] {
                assert!(fragment.contains(token), "{} missing {token}", program.name);
            }
            if is_330 {
                assert!(fragment.contains("texture(u_metallic_roughness_map, uv)"));
                assert!(fragment.contains("texture(u_emissive_map, uv)"));
                assert!(fragment.contains("texture(u_occlusion_map, uv)"));
                assert!(!fragment.contains("texture2D"));
            } else {
                assert!(fragment.contains("texture2D(u_metallic_roughness_map, uv)"));
                assert!(fragment.contains("texture2D(u_emissive_map, uv)"));
                assert!(fragment.contains("texture2D(u_occlusion_map, uv)"));
                assert!(!fragment.contains("texture("));
            }
            if textured {
                assert!(reflection.uniform_kind("u_use_texture").is_some());
            } else {
                assert_eq!(reflection.uniform_kind("u_use_texture"), None);
                assert_eq!(reflection.uniform_kind("u_texture"), None);
            }
        }
    }

    #[test]
    fn pbr_shader_names_and_hashes_are_unique_and_deterministic() {
        let lambert_before = [
            standard_material_shader_lit(false).cache_key().unwrap(),
            standard_material_shader_lit(true).cache_key().unwrap(),
        ];
        let programs = [
            standard_material_shader_pbr_lit(false),
            standard_material_shader_pbr_lit(true),
            standard_material_shader_pbr_lit_330(false),
            standard_material_shader_pbr_lit_330(true),
        ];
        let expected_names = [
            "standard_pbr_lit_untextured",
            "standard_pbr_lit_textured",
            "standard_pbr_lit_untextured_330",
            "standard_pbr_lit_textured_330",
        ];
        for (program, expected_name) in programs.iter().zip(expected_names) {
            assert_eq!(program.name, expected_name);
            assert_eq!(program.cache_key().unwrap(), program.cache_key().unwrap());
            assert_eq!(
                shader_source_hash(&program.vertex),
                program.cache_key().unwrap().vertex_hash
            );
            assert_eq!(
                shader_source_hash(&program.fragment),
                program.cache_key().unwrap().fragment_hash
            );
        }
        let names: BTreeSet<&str> = programs.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names.len(), programs.len());
        let keys: BTreeSet<ShaderCacheKey> = programs
            .iter()
            .map(|program| program.cache_key().unwrap())
            .collect();
        assert_eq!(keys.len(), programs.len());
        // Freshly built PBR programs equal the first build (deterministic source).
        assert_eq!(standard_material_shader_pbr_lit(false), programs[0]);
        assert_eq!(standard_material_shader_pbr_lit(true), programs[1]);
        assert_eq!(standard_material_shader_pbr_lit_330(false), programs[2]);
        assert_eq!(standard_material_shader_pbr_lit_330(true), programs[3]);

        // PBR sources never collide with Lambert programs and never alter them.
        let lambert_after = [
            standard_material_shader_lit(false).cache_key().unwrap(),
            standard_material_shader_lit(true).cache_key().unwrap(),
        ];
        assert_eq!(lambert_before, lambert_after);
        for key in &keys {
            assert!(!lambert_before.contains(key));
        }
        assert_ne!(
            standard_material_shader_lit(false).fragment,
            programs[0].fragment
        );

        let mut library = ShaderLibrary::new();
        for program in programs {
            library.register(program).unwrap();
        }
        library
            .register(standard_material_shader_lit(false))
            .unwrap();
        library
            .register(standard_material_shader_lit(true))
            .unwrap();
        library.register(standard_material_shader(false)).unwrap();
        library.register(standard_material_shader(true)).unwrap();
        assert_eq!(
            library.names(),
            vec![
                "standard_lit_textured",
                "standard_lit_untextured",
                "standard_pbr_lit_textured",
                "standard_pbr_lit_textured_330",
                "standard_pbr_lit_untextured",
                "standard_pbr_lit_untextured_330",
                "standard_textured",
                "standard_untextured",
            ]
        );
    }

    #[test]
    fn pbr_skinned_lbs_shaders_validate_and_reflect_contract() {
        for (use_texture, expected_name) in [
            (false, "standard_pbr_skinned_lit_untextured"),
            (true, "standard_pbr_skinned_lit_textured"),
        ] {
            let program = standard_material_shader_pbr_skinned_lit(use_texture);
            assert_eq!(program.name, expected_name);
            program.validate().unwrap();
            let reflection = program.reflect().unwrap();
            assert_eq!(
                reflection.attributes,
                vec![
                    "a_joints".to_owned(),
                    "a_joints2".to_owned(),
                    "a_normal".to_owned(),
                    "a_position".to_owned(),
                    "a_uv".to_owned(),
                    "a_weights".to_owned(),
                    "a_weights2".to_owned(),
                ]
            );
            let mut expected_uniforms = vec![
                "u_albedo".to_owned(),
                "u_ambient".to_owned(),
                "u_bone".to_owned(),
                "u_contrast".to_owned(),
                "u_emissive".to_owned(),
                "u_emissive_map".to_owned(),
                "u_exposure_ev".to_owned(),
                "u_gamma".to_owned(),
                "u_grade_enabled".to_owned(),
                "u_has_emissive_map".to_owned(),
                "u_has_mr_map".to_owned(),
                "u_has_occlusion_map".to_owned(),
                "u_light_color".to_owned(),
                "u_light_dir".to_owned(),
                "u_metallic".to_owned(),
                "u_metallic_roughness_map".to_owned(),
                "u_model".to_owned(),
                "u_occlusion_map".to_owned(),
                "u_point_color".to_owned(),
                "u_point_light_count".to_owned(),
                "u_point_pos".to_owned(),
                "u_projection".to_owned(),
                "u_roughness".to_owned(),
                "u_saturation".to_owned(),
                "u_temperature".to_owned(),
                "u_tint".to_owned(),
                "u_tone_map".to_owned(),
                "u_view".to_owned(),
                "u_viewport".to_owned(),
                "u_vignette".to_owned(),
            ];
            if use_texture {
                expected_uniforms.push("u_texture".to_owned());
                expected_uniforms.push("u_use_texture".to_owned());
                expected_uniforms.sort();
            }
            assert_eq!(reflection.uniforms, expected_uniforms);
            for (name, kind) in [
                ("u_bone", ShaderUniformKind::Mat4),
                ("u_view", ShaderUniformKind::Mat4),
                ("u_metallic", ShaderUniformKind::Float),
                ("u_roughness", ShaderUniformKind::Float),
                ("u_emissive", ShaderUniformKind::Vec3),
            ] {
                assert_eq!(reflection.uniform_kind(name), Some(kind), "{name}");
            }
            if use_texture {
                assert_eq!(
                    reflection.uniform_kind("u_texture"),
                    Some(ShaderUniformKind::Sampler2D)
                );
                assert_eq!(
                    reflection.uniform_kind("u_use_texture"),
                    Some(ShaderUniformKind::Int)
                );
            } else {
                assert_eq!(reflection.uniform_kind("u_texture"), None);
                assert_eq!(reflection.uniform_kind("u_use_texture"), None);
            }
        }
    }

    #[test]
    fn pbr_skinned_lbs_shader_sources_reuse_skinning_and_pbr_terms() {
        for use_texture in [false, true] {
            let program = standard_material_shader_pbr_skinned_lit(use_texture);
            assert_eq!(
                program.vertex,
                standard_material_shader_skinned_lit(false).vertex,
                "LBS PBR shares the skinned LBS vertex stage"
            );
            assert!(program.vertex.contains("uniform mat4 u_bone[64];"));
            assert!(program.vertex.contains("a_joints2"));
            assert!(program.vertex.contains("a_weights2"));
            assert!(program.fragment.contains("uniform mat4 u_view;"));
            for token in [
                "GGX",
                "Fresnel",
                "Schlick",
                "u_metallic",
                "u_roughness",
                "u_emissive",
                "uniform vec4 u_point_pos[16];",
                "uniform vec4 u_point_color[16];",
                "uniform int u_point_light_count;",
                "for (int i = 0; i < 16; i++)",
                "if (i < u_point_light_count)",
            ] {
                assert!(program.fragment.contains(token), "missing {token}");
            }
            assert!(program.fragment.contains("float c5 = c2 * c2 * c;"));
            assert!(!program.fragment.contains("pow(1.0 - clamp("));
            if use_texture {
                assert!(program.fragment.contains("texture2D(u_texture, v_uv)"));
                assert!(program.fragment.contains("u_use_texture != 0"));
            } else {
                assert!(!program.fragment.contains("texture2D(u_texture"));
                assert!(!program.fragment.contains("sampler2D u_texture;"));
                assert!(!program.fragment.contains("u_use_texture"));
            }
        }
    }

    #[test]
    fn pbr_skinned_dq_shaders_validate_and_reflect_contract() {
        for version in [
            SkinnedShaderGlslVersion::Glsl120,
            SkinnedShaderGlslVersion::Glsl330,
        ] {
            for (use_texture, expected_name) in [
                (false, "standard_pbr_skinned_dq_lit_untextured"),
                (true, "standard_pbr_skinned_dq_lit_textured"),
            ] {
                let expected_name = if version == SkinnedShaderGlslVersion::Glsl330 {
                    format!("{expected_name}_330")
                } else {
                    expected_name.to_owned()
                };
                let program = standard_material_shader_pbr_skinned_dq_lit(use_texture, version);
                assert_eq!(program.name, expected_name);
                program.validate().unwrap();
                let reflection = program.reflect().unwrap();
                assert_eq!(reflection.attributes.len(), 7);
                for required in [
                    "a_joints",
                    "a_weights",
                    "a_joints2",
                    "a_weights2",
                    "a_position",
                    "a_uv",
                    "a_normal",
                ] {
                    assert!(
                        reflection.attributes.iter().any(|name| name == required),
                        "{} missing attribute {required}",
                        program.name
                    );
                }
                for (name, kind) in [
                    ("u_bone_real", ShaderUniformKind::Vec4),
                    ("u_bone_dual", ShaderUniformKind::Vec4),
                    ("u_view", ShaderUniformKind::Mat4),
                    ("u_metallic", ShaderUniformKind::Float),
                    ("u_roughness", ShaderUniformKind::Float),
                    ("u_emissive", ShaderUniformKind::Vec3),
                ] {
                    assert_eq!(reflection.uniform_kind(name), Some(kind), "{name}");
                }
                assert_eq!(reflection.uniform_kind("u_bone"), None);
                if use_texture {
                    assert_eq!(
                        reflection.uniform_kind("u_texture"),
                        Some(ShaderUniformKind::Sampler2D)
                    );
                    assert_eq!(
                        reflection.uniform_kind("u_use_texture"),
                        Some(ShaderUniformKind::Int)
                    );
                } else {
                    assert_eq!(reflection.uniform_kind("u_texture"), None);
                    assert_eq!(reflection.uniform_kind("u_use_texture"), None);
                }
            }
        }
    }

    #[test]
    fn pbr_skinned_dq_shader_sources_match_version_and_skinning_contract() {
        for version in [
            SkinnedShaderGlslVersion::Glsl120,
            SkinnedShaderGlslVersion::Glsl330,
        ] {
            for use_texture in [false, true] {
                let program = standard_material_shader_pbr_skinned_dq_lit(use_texture, version);
                assert_eq!(
                    program.vertex,
                    standard_material_shader_skinned_dq_lit(false, version).vertex,
                    "PBR DQ shares the skinned DQ vertex stage"
                );
                for token in [
                    "u_bone_real[64]",
                    "u_bone_dual[64]",
                    "dot(pivot, r7)",
                    "bd = bd - br * dot(br, bd);",
                ] {
                    assert!(program.vertex.contains(token), "missing {token}");
                }
                for token in [
                    "uniform mat4 u_view;",
                    "GGX",
                    "Fresnel",
                    "Schlick",
                    "u_emissive",
                    "uniform vec4 u_point_pos[16];",
                    "for (int i = 0; i < 16; i++)",
                ] {
                    assert!(program.fragment.contains(token), "missing {token}");
                }
                assert!(program.fragment.contains("float c5 = c2 * c2 * c;"));
                assert!(!program.fragment.contains("pow(1.0 - clamp("));
                let version_line = version.version_line();
                assert!(program.vertex.starts_with(version_line));
                assert!(program.fragment.starts_with(version_line));
                match version {
                    SkinnedShaderGlslVersion::Glsl120 => {
                        assert!(program.vertex.contains("attribute vec4 a_joints2;"));
                        assert!(!program.fragment.contains("fragColor"));
                        if use_texture {
                            assert!(program.fragment.contains("texture2D(u_texture, v_uv)"));
                            assert!(program.fragment.contains("u_use_texture != 0"));
                        } else {
                            assert!(!program.fragment.contains("texture2D(u_texture"));
                            assert!(!program.fragment.contains("sampler2D u_texture;"));
                            assert!(!program.fragment.contains("u_use_texture"));
                        }
                    }
                    SkinnedShaderGlslVersion::Glsl330 => {
                        assert!(program.vertex.contains("in vec4 a_joints2;"));
                        assert!(program.fragment.contains("out vec4 fragColor;"));
                        assert!(!program.vertex.contains("attribute "));
                        assert!(!program.fragment.contains("varying "));
                        assert!(!program.fragment.contains("gl_FragColor"));
                        if use_texture {
                            assert!(program.fragment.contains("texture(u_texture, v_uv)"));
                            assert!(program.fragment.contains("u_use_texture != 0"));
                        } else {
                            assert!(!program.fragment.contains("texture(u_texture"));
                            assert!(!program.fragment.contains("sampler2D u_texture;"));
                            assert!(!program.fragment.contains("u_use_texture"));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn lambert_skinned_shaders_are_unchanged_by_pbr_variants() {
        let lambert = [
            standard_material_shader_skinned_lit(false),
            standard_material_shader_skinned_lit(true),
            standard_material_shader_skinned_dq_lit(false, SkinnedShaderGlslVersion::Glsl120),
            standard_material_shader_skinned_dq_lit(true, SkinnedShaderGlslVersion::Glsl120),
            standard_material_shader_skinned_dq_lit(false, SkinnedShaderGlslVersion::Glsl330),
            standard_material_shader_skinned_dq_lit(true, SkinnedShaderGlslVersion::Glsl330),
        ];
        assert_eq!(lambert[0].vertex, SKINNED_LIT_VERTEX);
        assert_eq!(lambert[0].fragment, LIT_UNTEXTURED_FRAGMENT);
        assert_eq!(lambert[1].fragment, LIT_TEXTURED_FRAGMENT);
        assert_eq!(
            lambert[2].vertex,
            skinned_dq_vertex_source(SkinnedShaderGlslVersion::Glsl120)
        );
        assert_eq!(lambert[2].fragment, LIT_UNTEXTURED_FRAGMENT);
        assert_eq!(lambert[3].fragment, LIT_TEXTURED_FRAGMENT);
        assert_eq!(
            lambert[4].vertex,
            skinned_dq_vertex_source(SkinnedShaderGlslVersion::Glsl330)
        );
        assert_eq!(lambert[4].fragment, LIT_UNTEXTURED_FRAGMENT_330);
        assert_eq!(lambert[5].fragment, LIT_TEXTURED_FRAGMENT_330);
        for program in &lambert {
            assert!(!program.fragment.contains("GGX"));
            assert!(!program.fragment.contains("u_metallic"));
        }
    }

    #[test]
    fn pbr_skinned_shaders_are_unique_deterministic_and_registerable() {
        let pbr_programs = [
            standard_material_shader_pbr_lit(false),
            standard_material_shader_pbr_lit(true),
            standard_material_shader_pbr_lit_330(false),
            standard_material_shader_pbr_lit_330(true),
            standard_material_shader_pbr_skinned_lit(false),
            standard_material_shader_pbr_skinned_lit(true),
            standard_material_shader_pbr_skinned_dq_lit(false, SkinnedShaderGlslVersion::Glsl120),
            standard_material_shader_pbr_skinned_dq_lit(true, SkinnedShaderGlslVersion::Glsl120),
            standard_material_shader_pbr_skinned_dq_lit(false, SkinnedShaderGlslVersion::Glsl330),
            standard_material_shader_pbr_skinned_dq_lit(true, SkinnedShaderGlslVersion::Glsl330),
        ];
        let mut names = BTreeSet::new();
        let mut keys = BTreeSet::new();
        for program in &pbr_programs {
            program.validate().unwrap();
            assert!(
                names.insert(program.name.clone()),
                "duplicate PBR shader name {}",
                program.name
            );
            assert!(
                keys.insert(program.cache_key().unwrap()),
                "duplicate PBR shader cache key for {}",
                program.name
            );
        }
        assert_eq!(names.len(), pbr_programs.len());
        assert_eq!(keys.len(), pbr_programs.len());
        let lambert_keys: BTreeSet<ShaderCacheKey> = [
            standard_material_shader_skinned_lit(false),
            standard_material_shader_skinned_lit(true),
            standard_material_shader_skinned_dq_lit(false, SkinnedShaderGlslVersion::Glsl120),
            standard_material_shader_skinned_dq_lit(true, SkinnedShaderGlslVersion::Glsl120),
            standard_material_shader_skinned_dq_lit(false, SkinnedShaderGlslVersion::Glsl330),
            standard_material_shader_skinned_dq_lit(true, SkinnedShaderGlslVersion::Glsl330),
        ]
        .iter()
        .map(|program| program.cache_key().unwrap())
        .collect();
        assert!(keys.is_disjoint(&lambert_keys));

        assert_eq!(
            standard_material_shader_pbr_skinned_lit(false),
            pbr_programs[4]
        );
        assert_eq!(
            standard_material_shader_pbr_skinned_lit(true),
            pbr_programs[5]
        );
        assert_eq!(
            standard_material_shader_pbr_skinned_dq_lit(false, SkinnedShaderGlslVersion::Glsl120),
            pbr_programs[6]
        );
        assert_eq!(
            standard_material_shader_pbr_skinned_dq_lit(true, SkinnedShaderGlslVersion::Glsl330),
            pbr_programs[9]
        );

        let mut library = ShaderLibrary::new();
        for program in pbr_programs {
            library.register(program).unwrap();
        }
        for program in [
            standard_material_shader_skinned_lit(false),
            standard_material_shader_skinned_lit(true),
            standard_material_shader_skinned_dq_lit(false, SkinnedShaderGlslVersion::Glsl120),
            standard_material_shader_skinned_dq_lit(true, SkinnedShaderGlslVersion::Glsl120),
            standard_material_shader_skinned_dq_lit(false, SkinnedShaderGlslVersion::Glsl330),
            standard_material_shader_skinned_dq_lit(true, SkinnedShaderGlslVersion::Glsl330),
        ] {
            library.register(program).unwrap();
        }
        let registered = library.names();
        for expected in [
            "standard_pbr_skinned_dq_lit_textured",
            "standard_pbr_skinned_dq_lit_textured_330",
            "standard_pbr_skinned_dq_lit_untextured",
            "standard_pbr_skinned_dq_lit_untextured_330",
            "standard_pbr_skinned_lit_textured",
            "standard_pbr_skinned_lit_untextured",
            "standard_skinned_lit_textured",
            "standard_skinned_lit_untextured",
        ] {
            assert!(
                registered.contains(&expected),
                "missing registered shader {expected}"
            );
        }
    }
}
