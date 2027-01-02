//! Dependency-free glTF 2.0 importer and exporter for `.gltf` (JSON) and `.glb`
//! (binary) files.
//!
//! The interchange layer is deliberately limited to the core geometry/material
//! subset and returns [`GltfAsset`] built on existing engine types ([`MeshAsset`],
//! [`Vertex3`]). All JSON reading/writing goes through the strict crate-local
//! `json` module and the existing strict Base64 codec in `ogon`; no third-party
//! crates, no network access, and no `unsafe`.
//!
//! # Supported subset and documented contract
//!
//! * Container: `.gltf` JSON text and `.glb` version 2 (header magic `glTF`,
//!   first chunk `JSON`, optional single `BIN` chunk; unknown trailing chunks
//!   are skipped; chunk lengths must be 4-byte aligned and stay inside the
//!   declared file length). UTF-8 BOM at the start of the JSON text is ignored.
//! * `asset.version` must be `"2.0"`; any other version (including a GLB header
//!   version other than 2) fails with [`GltfError::UnsupportedVersion`]. An
//!   `asset.minVersion` other than `"2.0"` is rejected the same way.
//! * Buffers: embedded data URIs (`data:application/octet-stream;base64,...` or
//!   `data:application/gltf-buffer;base64,...`), the GLB `BIN` chunk for buffer 0
//!   without `uri`, or external relative files loaded through a sanitized loader.
//!   External URIs are percent-decoded, then rejected with
//!   [`GltfError::PathEscape`] if they are absolute, contain a scheme/colon,
//!   a backslash, an empty/`.`/`..` path segment, control characters, or NUL.
//!   Decoded buffer length must match `buffer.byteLength` exactly (the GLB `BIN`
//!   chunk may carry up to 3 zero padding bytes, per the glTF 2.0 specification).
//! * Buffer views and accessors: component types `BYTE` (5120),
//!   `UNSIGNED_BYTE` (5121), `SHORT` (5122), `UNSIGNED_SHORT` (5123),
//!   `UNSIGNED_INT` (5125), `FLOAT`
//!   (5126); types `SCALAR`, `VEC2`, `VEC3`, `VEC4`, `MAT4` (16 floats in
//!   glTF column-major order, used for skin inverse-bind matrices); interleaved
//!   `byteStride` (multiple of 4 in `4..=252`) and `normalized` integer-to-float
//!   conversion (`max(v / 127, -1)`, `v / 255`, `max(v / 32767, -1)`, `v / 65535`,
//!   `v / 4294967295`). Sparse accessors (`accessor.sparse`) are supported on
//!   top of an optional base accessor: `count` must be positive and no larger
//!   than the accessor `count`, indices are `UNSIGNED_BYTE`/`UNSIGNED_SHORT`/
//!   `UNSIGNED_INT` strictly increasing in `0..accessor.count`, sparse
//!   bufferViews must not define `byteStride`, all offsets and spans are
//!   bounds-checked, and sparse values use the accessor's component type,
//!   shape, and `normalized` conversion. `MAT2`/`MAT3` are rejected with typed
//!   errors. Accessors without `bufferView` read as all zeros (which sparse
//!   replacement values then overwrite).
//! * Meshes and primitives: mode `TRIANGLES` (4, default) is required for the
//!   primitive kind; `TRIANGLE_STRIP` (5) and `TRIANGLE_FAN` (6) are converted to
//!   triangle lists (strip winding alternates for odd triangles); all other modes
//!   fail with [`GltfError::UnsupportedPrimitiveMode`]. Attributes `POSITION`
//!   (`VEC3` `FLOAT`, required), `NORMAL` (`VEC3` `FLOAT`, optional),
//!   `TEXCOORD_0` (`VEC2` `FLOAT`, or normalized `UNSIGNED_BYTE`/`UNSIGNED_SHORT`;
//!   optional, zero when absent), `COLOR_0` (`VEC3`/`VEC4`, `FLOAT` or
//!   normalized `UNSIGNED_BYTE`/`UNSIGNED_SHORT`; optional, `None` when absent;
//!   `VEC3` expands to alpha `1.0`, every component must lie in `[0, 1]`;
//!   integer component types require `normalized: true`) and `TANGENT`
//!   (`VEC4` `FLOAT` without `normalized`; optional, `None` when absent; `xyz`
//!   must be non-zero and `w` must be exactly `1.0` or `-1.0`) are imported;
//!   other attributes are validated as accessor references but ignored.
//!   `COLOR_0`/`TANGENT` support interleaved views and sparse accessors through
//!   the shared accessor reader. If any primitive of a mesh carries `COLOR_0`
//!   (respectively `TANGENT`), every primitive of that mesh must carry it too;
//!   a mixed presence is rejected with [`GltfError::InvalidGltf`] rather than
//!   inventing default values. Indices may be `UNSIGNED_BYTE`,
//!   `UNSIGNED_SHORT`, or `UNSIGNED_INT`; without indices sequential indices are
//!   used. Morph targets (`primitive.targets`) are imported as
//!   [`GltfMorphTarget`] deltas: `POSITION` (`VEC3` `FLOAT`, required),
//!   optional `NORMAL` (`VEC3` `FLOAT`), and optional `TANGENT` (`VEC4`
//!   `FLOAT`) with `count == primitive vertex count`; unknown target attributes
//!   are rejected. One list of targets is stored per mesh
//!   ([`GltfAsset::morph_targets`], aligned with `meshes`): when a mesh has
//!   several primitives they must declare the same number of targets and the
//!   same target-attribute layout, and per-target deltas are concatenated in
//!   primitive/vertex order. `mesh.weights` are imported into
//!   [`GltfAsset::morph_weights`] (default all zeros; length must equal the
//!   target count, finite in `[0, 1]`). Target counts and delta value totals are
//!   bounded by [`GltfLimits::max_morph_targets`] and
//!   [`GltfLimits::max_morph_values`].
//! * All primitives of one glTF mesh are merged into one [`MeshAsset`] in document
//!   order. Vertex indices of later primitives are offset accordingly, and
//!   [`GltfAsset::primitive_ranges`] records vertex/index ranges and optional
//!   material indices per primitive. [`GltfAsset::mesh_names`] is aligned with
//!   `meshes` (missing glTF mesh names become empty strings).
//! * Non-finite float values (`NaN`/`Inf`) in accessor data are rejected with
//!   [`GltfError::NonFinite`]. When a primitive has no `NORMAL` attribute, smooth
//!   per-vertex normals are computed by area-weighted face normal accumulation
//!   (in `f64` for determinism); isolated/degenerate vertices receive the
//!   deterministic fallback `[0.0, 0.0, 1.0]`.
//! * Materials: name (default `material_<index>`), `pbrMetallicRoughness.
//!   baseColorFactor` (default `[1, 1, 1, 1]`, values validated in `[0, 1]`),
//!   `metallicFactor`/`roughnessFactor` (default `1`, finite, in `[0, 1]`),
//!   `emissiveFactor` (default `[0, 0, 0]`, in `[0, 1]`), `alphaMode` (`OPAQUE`
//!   default, `MASK`, `BLEND`), `alphaCutoff` (optional, in `[0, 1]`),
//!   `doubleSided` (default `false`), and `baseColorTexture`,
//!   `metallicRoughnessTexture`, `normalTexture` (optional positive `scale`),
//!   `occlusionTexture` (optional positive `strength`), `emissiveTexture`.
//!   Each texture reference is a [`GltfTextureRef`] whose `texture` index is
//!   validated against `textures` and `texCoord` against `limits.max_tex_coord`.
//!   Primitive `material` indices are validated against the material table and
//!   stored in [`GltfPrimitiveRange::material`].
//! * Images: `images` entries are decoded eagerly into [`TextureAsset`]s
//!   (RGBA8) through `crate::image` and exposed in [`GltfAsset::images`]. An
//!   image source is either `uri` (PNG/BMP/TGA data URI with a matching
//!   `image/*` media type, or an external relative file loaded through the same
//!   sanitized loader as buffers) or `bufferView` with a required `mimeType`
//!   (used by GLB). Both `uri` and `bufferView` together, or neither, are
//!   rejected. Encoded image bytes are bounded by `limits.max_image_bytes`,
//!   decoded pixels by `limits.max_image_pixels`, and dimensions by the
//!   `crate::image` decoder (16 384 per axis). Unsupported formats fail with
//!   [`GltfError::UnsupportedImageFormat`]; corrupt payloads fail with
//!   [`GltfError::InvalidImage`].
//! * Textures: `textures` entries carry an optional `name`, a required
//!   `source` image index (validated) and an optional `sampler` index
//!   (validated). `samplers` are summarized as [`GltfSampler`] values
//!   (`magFilter`/`minFilter` validated against the glTF constants, `wrapS`/
//!   `wrapT` default `REPEAT`); sampler names are ignored.
//! * Unknown/extension JSON properties on materials, images, textures, and
//!   samplers are ignored per glTF extensibility, while the type and range of
//!   every known property is validated strictly (documented contract).
//! * Nodes/scenes: `nodes` are imported as [`GltfNode`] entries (name, parent,
//!   children, optional local transform, optional `mesh`/`skin` links). A node
//!   may specify either `matrix`
//!   (column-major glTF array, converted to a row-major `[row][col]` matrix
//!   whose bottom row must be `[0, 0, 0, 1]`) or TRS
//!   (`translation`/`rotation` (x, y, z, w)/`scale`, defaulting to
//!   identity); specifying both `matrix` and any TRS property is rejected.
//!   Node `mesh`, `skin`, and `camera` indices are validated against `meshes`,
//!   `skins`, and `cameras`; per the glTF 2.0 schema a node with `skin` must
//!   also define `mesh` (`skin` without `mesh` is rejected with
//!   [`GltfError::InvalidGltf`]). A node may carry both `mesh` and `camera`
//!   (the glTF 2.0 schema does not exclude that combination); no node may
//!   reference an unknown camera. Unknown node properties are ignored.
//!   Children/duplicate-parent/cycle validation uses DFS from root
//!   nodes; nesting depth is bounded by [`GltfLimits::max_node_depth`] (root
//!   depth 0). [`GltfAsset::node_world_transforms`] returns deterministic
//!   row-major world matrices indexed by node (computed in DFS
//!   parent-before-child order, in `f64` with checked `f32` conversion).
//!   `scenes` are imported as [`GltfScene`] entries (optional name and root
//!   node indices in declared order); root lists are bounded by
//!   [`GltfLimits::max_nodes`] per scene, must reference existing parentless
//!   nodes, and are duplicate-free. Scene count is bounded by
//!   [`GltfLimits::max_scenes`]; `node_count`, `scene_count` (equal to
//!   `scenes.len()`) and `default_scene` (validated against `scenes`) summarize
//!   the document.
//! * Cameras: `cameras` entries are imported as [`GltfCamera`] (optional
//!   `name` bounded by [`GltfLimits::max_string_bytes`], `type` either
//!   `perspective` or `orthographic`, and the matching projection object).
//!   Unknown `type` strings fail with [`GltfError::UnsupportedCameraType`];
//!   missing/wrong fields and out-of-range values fail with
//!   [`GltfError::InvalidCamera`]; non-finite or `f32`-overflowing values fail
//!   with [`GltfError::NonFinite`]. Perspective requires `yfov` in `(0, PI]`
//!   and `znear > 0`, with optional `aspectRatio > 0` and optional `zfar >
//!   znear`. Orthographic requires `xmag > 0`, `ymag > 0`, `znear >= 0`
//!   (per the glTF 2.0 schema), and `zfar > znear` (all finite). `cameras`
//!   is bounded by [`GltfLimits::max_cameras`]; `node.camera` is validated
//!   against the imported camera table.
//! * Skins: `skins` entries are imported as [`GltfSkin`] (name, joint node
//!   indices, optional skeleton node, inverse bind matrices). `joints` is
//!   required, non-empty, duplicate-free, bounded by
//!   [`GltfLimits::max_skin_joints`]; `inverseBindMatrices` must be a `MAT4`
//!   `FLOAT` accessor with one matrix per joint (missing accessor yields
//!   identity matrices) and all entries must be finite.
//! * Animations: `animations` entries are imported as [`GltfAnimation`] with
//!   one [`GltfAnimationChannel`] per glTF channel (sampler `input` is a
//!   `SCALAR FLOAT` accessor with non-negative strictly increasing finite times;
//!   `output` is a `VEC3` for translation/scale or `VEC4` for rotation, `FLOAT`
//!   and non-normalized; `count == times * (3 for CUBICSPLINE else 1)` and all
//!   values are finite). Sampler interpolation `LINEAR` (default), `STEP`, and
//!   `CUBICSPLINE` are imported; unknown strings fail with
//!   [`GltfError::UnsupportedAnimationInterpolation`]. Channels must reference
//!   existing samplers/nodes, unique `(node, path)` pairs, and a non-empty
//!   channel/sampler list. Animation counts/keys/values are bounded by
//!   [`GltfLimits`].
//! * [`GltfAnimation::to_clip`] converts `LINEAR`/`STEP`/`CUBICSPLINE`
//!   translation/rotation channels into one `Track::Motor` per target joint
//!   (translation + rotation merged on the union of their key times; glTF
//!   `LINEAR` and `CUBICSPLINE` map to `Interpolation::Slerp`, `STEP` to
//!   `Interpolation::Step`; rotation quaternions `(x, y, z, w)` become unit
//!   motors and translation becomes a translation motor composed as `T * R`).
//!   `CUBICSPLINE` channels are evaluated as glTF Hermite segments
//!   (`output = [in_tangent, value, out_tangent]` per component) and sampled
//!   deterministically into [`CUBIC_SPLINE_SUBDIVISIONS`] subintervals per
//!   segment before building motor keys; quaternion results are normalized and
//!   fall back to the identity rotation when their norm is zero (at most
//!   `f32::EPSILON`). `scale` channels are rejected with typed
//!   [`GltfError::UnsupportedAnimation`]; scalar scale tracks are not mapped
//!   onto `Track::Scalar` because that target indexes a generic scalar buffer,
//!   not per-joint scale axes.
//! * All inputs are bounded by [`GltfLimits`]; errors are typed [`GltfError`].
//!
//! # Export contract
//!
//! * [`export_gltf_json`] writes a self-contained `.gltf` document whose single
//!   buffer is embedded as a `data:application/octet-stream;base64,...` URI;
//!   [`export_glb`] writes the same document into a GLB v2 container (JSON chunk
//!   padded with spaces, BIN chunk padded with zeros). External `.bin` files are
//!   never emitted.
//! * Output is deterministic: JSON keys are inserted in a fixed order through
//!   `crate::json`, buffer views are emitted in mesh/primitive order, and all
//!   buffers, views, and chunks are 4-byte aligned with zero/space padding.
//! * Every [`GltfPrimitiveRange`] becomes one glTF primitive with tightly packed
//!   `POSITION` (`VEC3` `FLOAT`, required `min`/`max`), optional `NORMAL` when the
//!   source mesh carries normals, `TEXCOORD_0` (`VEC2` `FLOAT` — every
//!   [`Vertex3`] has UV coordinates), optional `COLOR_0` (`VEC4` `FLOAT`, emitted
//!   only when [`MeshAsset::colors`] is present), optional `TANGENT` (`VEC4`
//!   `FLOAT`, emitted only when [`MeshAsset::tangents`] is present), and
//!   triangle-list indices (`UNSIGNED_SHORT` when the primitive has at most
//!   65 536 vertices, otherwise `UNSIGNED_INT`). Attribute keys are emitted in
//!   the fixed order `POSITION`, `NORMAL`, `TEXCOORD_0`, `COLOR_0`, `TANGENT`;
//!   meshes without colors/tangents produce exactly the legacy document shape.
//!   Export validates color components as finite in `[0, 1]` and tangents as
//!   finite with non-zero `xyz` and `w == ±1`.
//!   Materials preserve name, `baseColorFactor`, `doubleSided`, and `alphaMode`.
//! * Nodes/scenes: when [`GltfAsset::nodes`] is non-empty it is exported as
//!   authored (name, `children`, optional `mesh`/`skin`/`camera` links,
//!   optional TRS or column-major `matrix`), after validating hierarchy
//!   consistency, cycles, node depth, finite transforms, affine matrices,
//!   non-degenerate quaternions, and `mesh`/`skin`/`camera` indices (a node
//!   `skin` requires `mesh`).
//!   When [`GltfAsset::scenes`] is non-empty all scenes are exported with their
//!   optional `name` and root `nodes` (omitted when empty), roots are validated
//!   as duplicate-free parentless node references, scene count is bounded by
//!   [`GltfLimits::max_scenes`], and the document `scene` property is emitted
//!   from [`GltfAsset::default_scene`] when present (validated against
//!   `scenes.len()`; omitted when `None`). When `scenes` is empty the legacy
//!   behavior is kept: one scene references all parentless nodes (or all mesh
//!   nodes) in ascending index order with `scene: 0`; `node_count`,
//!   `scene_count`, and `default_scene` are normalized to the exported values.
//!   When `nodes` is empty the legacy behavior is kept: one node per mesh with
//!   a `mesh` link, one scene referencing all of them, and the summary fields
//!   normalized to `meshes.len()`, `1`, and `Some(0)`.
//! * Cameras: [`GltfAsset::cameras`] are exported as `cameras` (omitted when
//!   empty) with optional `name`, `type`, and the projection object; optional
//!   perspective `aspectRatio`/`zfar` are omitted when `None`. Names and
//!   projection fields are validated with the same rules as import, the
//!   camera count is bounded by [`GltfLimits::max_cameras`], and authored
//!   `node.camera` references are validated against the camera table.
//! * Skins: [`GltfAsset::skins`] are exported with name (when non-empty),
//!   `joints`, optional `skeleton`, and `inverseBindMatrices` as a `MAT4`
//!   `FLOAT` accessor in the shared buffer (column-major, one matrix per
//!   joint). When every inverse bind matrix is the identity the accessor and
//!   property are omitted and the importer reconstructs identities. Joint and
//!   skeleton indices are validated against [`GltfAsset::nodes`] (which must
//!   be non-empty for skins/animations); joint counts, duplicates, and limits
//!   are enforced with typed errors.
//! * Animations: [`GltfAsset::animations`] are exported with name (when
//!   non-empty), one sampler and one channel per [`GltfAnimationChannel`]
//!   (`input` as `SCALAR` `FLOAT` keys with `min`/`max`, `output` as
//!   `VEC3`/`VEC4` `FLOAT`, `interpolation` `LINEAR`/`STEP`/`CUBICSPLINE` with
//!   three output elements per key for cubic splines; targets carry `node` and
//!   `path`). Times must be non-negative, finite, and strictly increasing;
//!   value counts must match `times * (3 for CUBICSPLINE else 1) * components`;
//!   all values must be finite; duplicate `(node, path)` targets and all
//!   animation limits return typed errors. Export of non-empty skins or
//!   animations no longer fails with [`GltfError::UnsupportedExport`].
//! * Export requires `asset.version == "2.0"`, at least one mesh, and primitive
//!   ranges that contiguously cover the entire mesh (triangle lists of at least
//!   three indices, multiple of three, referencing only their own vertex range).
//!   Non-finite coordinates return [`GltfError::NonFinite`]; malformed ranges,
//!   indices, materials, or names return typed errors without partial output.
//!   All [`GltfLimits`] bounds (including `max_file_bytes`) are enforced for
//!   export, so an exported document is accepted by the importer with the same
//!   limits. `max_uri_len` applies to external URIs only; embedded data URIs are
//!   bounded by `max_buffer_bytes` and `max_file_bytes`.
//! * Morph targets: when [`GltfAsset::morph_targets`] for a mesh is non-empty,
//!   every exported primitive carries `targets` with per-target `POSITION`
//!   (`VEC3` `FLOAT`), optional `NORMAL` (`VEC3` `FLOAT`), and optional
//!   `TANGENT` (`VEC4` `FLOAT`) delta accessors sliced from the mesh vertex
//!   range, and the glTF mesh carries `weights` from
//!   [`GltfAsset::morph_weights`]. Target positions, normals, and tangents must
//!   have exactly `mesh.vertices.len()` entries and finite values; weights must
//!   match the target count and lie in `[0, 1]`; limits
//!   [`GltfLimits::max_morph_targets`] and [`GltfLimits::max_morph_values`]
//!   apply. Round-trip import/export preserves deltas and weights.
//! * Export material fields: `name`, `baseColorFactor`,
//!   `metallicFactor`, `roughnessFactor`, `baseColorTexture`,
//!   `metallicRoughnessTexture`, `normalTexture`, `occlusionTexture`,
//!   `emissiveTexture`, `emissiveFactor`, `alphaCutoff` (when set),
//!   `doubleSided`, `alphaMode`. Texture references are validated for index
//!   bounds, `texCoord` limit, finite positive `scale`/`strength`, and
//!   `scale`/`strength` are only accepted on the fields where glTF defines
//!   them (normal scale, occlusion strength).
//! * Export textures/images: [`GltfAsset::images`] are re-encoded with
//!   `crate::image::encode_png` (RGBA8). In `.gltf` each image is emitted as
//!   an embedded `data:image/png;base64,...` URI. In `.glb` each PNG is
//!   appended to the shared `BIN` buffer and referenced by a `bufferView` with
//!   `mimeType: "image/png"` (no data URI). `textures` and `samplers` are
//!   emitted only when their tables are non-empty. Images without textures are
//!   allowed; a texture whose `source` index is out of range is rejected.
//! * [`GltfAsset::from_mesh`] builds a single-mesh exportable asset from a
//!   [`MeshAsset`] with one node linked to mesh 0 and one scene rooted at that
//!   node. [`NativeAsset`](crate::native_asset::NativeAsset) is not
//!   converted directly because its skeleton, skin, animation, and submesh
//!   model is outside this triangle-mesh interchange subset.

use std::collections::BTreeMap;
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use crate::animation::{AnimationClip, Interpolation, MotorKey, Track, MAX_KEYS_PER_TRACK};
use crate::assets::{MeshAsset, TextureAsset, Vertex3};
use crate::ga::{Motor, EPSILON as GA_EPSILON};
use crate::image::{self, ImageError};
use crate::json::{self, JsonError, Value as Json};
use crate::math::Quaternion;
use crate::ogon;
use crate::skeleton::{SkeletonAsset, MAX_JOINTS};

const GLB_MAGIC: &[u8; 4] = b"glTF";
const GLB_HEADER_BYTES: usize = 12;
const GLB_CHUNK_HEADER_BYTES: usize = 8;
const GLB_CHUNK_JSON: u32 = 0x4E4F_534A;
const GLB_CHUNK_BIN: u32 = 0x004E_4942;

const GLB_VERSION_2: u32 = 2;
const GLTF_VERSION_2_0: &str = "2.0";

const COMPONENT_BYTE: u32 = 5120;
const COMPONENT_UNSIGNED_BYTE: u32 = 5121;
const COMPONENT_SHORT: u32 = 5122;
const COMPONENT_UNSIGNED_SHORT: u32 = 5123;
const COMPONENT_UNSIGNED_INT: u32 = 5125;
const COMPONENT_FLOAT: u32 = 5126;

const MODE_TRIANGLES: u32 = 4;
const MODE_TRIANGLE_STRIP: u32 = 5;
const MODE_TRIANGLE_FAN: u32 = 6;

const TARGET_ARRAY_BUFFER: u64 = 34_962;
const TARGET_ELEMENT_ARRAY_BUFFER: u64 = 34_963;

const FILTER_NEAREST: u32 = 9_728;
const FILTER_LINEAR: u32 = 9_729;
const FILTER_NEAREST_MIPMAP_NEAREST: u32 = 9_984;
const FILTER_LINEAR_MIPMAP_NEAREST: u32 = 9_985;
const FILTER_NEAREST_MIPMAP_LINEAR: u32 = 9_986;
const FILTER_LINEAR_MIPMAP_LINEAR: u32 = 9_987;
const WRAP_CLAMP_TO_EDGE: u32 = 33_071;
const WRAP_MIRRORED_REPEAT: u32 = 33_648;
const WRAP_REPEAT: u32 = 10_497;

const DATA_URI_MEDIA_IMAGE_PNG: &str = "image/png";
const DATA_URI_MEDIA_IMAGE_BMP: &str = "image/bmp";
const DATA_URI_MEDIA_IMAGE_BMP_SHORT: &str = "image/x-ms-bmp";
const DATA_URI_MEDIA_IMAGE_TGA: &str = "image/tga";
const DATA_URI_MEDIA_IMAGE_TGA_SHORT: &str = "image/x-tga";
const DATA_URI_PREFIX_IMAGE_PNG: &str = "data:image/png;base64,";

/// External buffer loader callback used by the `.gltf` entry points.
///
/// Receives a sanitized, percent-decoded relative URI path with `/` separators
/// (never absolute, never containing `..`, backslash, colon, or NUL) and returns
/// the exact buffer bytes declared by `buffer.byteLength`.
pub type GltfExternalLoader<'a> = &'a mut dyn FnMut(&str) -> Result<Vec<u8>, GltfError>;

/// Tuning limits for one glTF import.
///
/// Defaults are initial production bounds with typed [`GltfError::LimitExceeded`]
/// / [`GltfError::TooLarge`] failures. Callers that need larger assets can pass
/// increased limits through the `*_with_limits` entry points; the absolute
/// `MeshAsset` and JSON limits of the engine still apply.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GltfLimits {
    /// Maximum accepted `.gltf`/`.glb` input size in bytes.
    pub max_file_bytes: usize,
    /// Maximum number of entries in `buffers`.
    pub max_buffers: usize,
    /// Maximum declared/decoded size of a single buffer in bytes.
    pub max_buffer_bytes: usize,
    /// Maximum sum of all declared buffer sizes in bytes.
    pub max_total_buffer_bytes: usize,
    /// Maximum number of entries in `bufferViews`.
    pub max_buffer_views: usize,
    /// Maximum number of entries in `accessors`.
    pub max_accessors: usize,
    /// Maximum element count of a single accessor.
    pub max_accessor_count: usize,
    /// Maximum number of glTF meshes (each becomes one `MeshAsset`).
    pub max_meshes: usize,
    /// Maximum number of primitives per glTF mesh.
    pub max_primitives_per_mesh: usize,
    /// Maximum number of materials.
    pub max_materials: usize,
    /// Maximum number of images.
    pub max_images: usize,
    /// Maximum number of textures.
    pub max_textures: usize,
    /// Maximum number of samplers.
    pub max_samplers: usize,
    /// Maximum encoded/decoded byte length of one image payload.
    pub max_image_bytes: usize,
    /// Maximum decoded pixel count (`width * height`) of one image.
    pub max_image_pixels: usize,
    /// Maximum accepted `texCoord` value in material texture references.
    pub max_tex_coord: u32,
    /// Maximum number of nodes.
    pub max_nodes: usize,
    /// Maximum scene count.
    pub max_scenes: usize,
    /// Maximum number of entries in `cameras`.
    pub max_cameras: usize,
    /// Maximum node hierarchy depth (a root node has depth 0).
    pub max_node_depth: usize,
    /// Maximum number of entries in `skins`.
    pub max_skins: usize,
    /// Maximum number of joints in one skin (aligned with the skeleton limit).
    pub max_skin_joints: usize,
    /// Maximum number of entries in `animations`.
    pub max_animations: usize,
    /// Maximum number of samplers per animation.
    pub max_animation_samplers: usize,
    /// Maximum number of channels per animation.
    pub max_animation_channels: usize,
    /// Maximum number of keyframe times in one animation sampler.
    pub max_animation_keyframes: usize,
    /// Maximum flattened float values in one animation sampler output.
    pub max_animation_values: usize,
    /// Maximum morph targets per mesh.
    pub max_morph_targets: usize,
    /// Maximum flattened morph delta components (positions, normals, tangents)
    /// across all meshes of one document.
    pub max_morph_values: usize,
    /// Maximum merged vertices in one mesh.
    pub max_vertices_per_mesh: usize,
    /// Maximum merged indices in one mesh.
    pub max_indices_per_mesh: usize,
    /// Maximum merged vertices across all meshes.
    pub max_total_vertices: usize,
    /// Maximum merged indices across all meshes.
    pub max_total_indices: usize,
    /// Maximum byte length of imported strings (names, generator, attributes).
    pub max_string_bytes: usize,
    /// Maximum byte length of an external relative buffer URI.
    pub max_uri_len: usize,
}

impl Default for GltfLimits {
    fn default() -> Self {
        Self {
            max_file_bytes: 256 * 1024 * 1024,
            max_buffers: 64,
            max_buffer_bytes: 256 * 1024 * 1024,
            max_total_buffer_bytes: 512 * 1024 * 1024,
            max_buffer_views: 65_536,
            max_accessors: 65_536,
            max_accessor_count: 8_000_000,
            max_meshes: 4_096,
            max_primitives_per_mesh: 4_096,
            max_materials: 1_024,
            max_images: 1_024,
            max_textures: 1_024,
            max_samplers: 256,
            max_image_bytes: 64 * 1024 * 1024,
            max_image_pixels: 33_554_432,
            max_tex_coord: 15,
            max_nodes: 65_536,
            max_scenes: 1_024,
            max_cameras: 1_024,
            max_node_depth: 256,
            max_skins: 1_024,
            max_skin_joints: MAX_JOINTS,
            max_animations: 4_096,
            max_animation_samplers: 16_384,
            max_animation_channels: 16_384,
            max_animation_keyframes: 1_048_576,
            max_animation_values: 16_000_000,
            max_morph_targets: 64,
            max_morph_values: 32_000_000,
            max_vertices_per_mesh: 2_000_000,
            max_indices_per_mesh: 8_000_000,
            max_total_vertices: 8_000_000,
            max_total_indices: 24_000_000,
            max_string_bytes: 16_384,
            max_uri_len: 4_096,
        }
    }
}

/// glTF alpha mode of a material.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GltfAlphaMode {
    /// Fully opaque (glTF default).
    Opaque,
    /// Alpha-tested cutout.
    Mask,
    /// Alpha-blended.
    Blend,
}

/// Texture sampler summary (glTF `samplers` entry).
///
/// Sampler `name` and extension properties are ignored; filter/wrap values are
/// validated against the glTF 2.0 constants when present.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GltfSampler {
    /// Magnification filter (`magFilter`), if specified.
    pub mag_filter: Option<u32>,
    /// Minification filter (`minFilter`), if specified.
    pub min_filter: Option<u32>,
    /// S wrapping mode (`wrapS`), default [`WRAP_REPEAT`].
    pub wrap_s: u32,
    /// T wrapping mode (`wrapT`), default [`WRAP_REPEAT`].
    pub wrap_t: u32,
}

impl Default for GltfSampler {
    fn default() -> Self {
        Self {
            mag_filter: None,
            min_filter: None,
            wrap_s: WRAP_REPEAT,
            wrap_t: WRAP_REPEAT,
        }
    }
}

/// Decoded image imported from glTF (`images` entry).
#[derive(Clone, Debug, PartialEq)]
pub struct GltfImage {
    /// Optional image name (empty when absent).
    pub name: String,
    /// Decoded RGBA8 texture.
    pub texture: TextureAsset,
}

/// Texture table entry referencing a decoded image and an optional sampler.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GltfTexture {
    /// Optional texture name (empty when absent).
    pub name: String,
    /// Index into [`GltfAsset::images`] (validated).
    pub source: usize,
    /// Optional index into [`GltfAsset::samplers`] (validated).
    pub sampler: Option<usize>,
}

/// Material reference to a texture with optional UV set and modifier.
///
/// `scale` is used only by `normalTexture` and `strength` only by
/// `occlusionTexture`; both must be finite and strictly positive when present.
#[derive(Clone, Debug, PartialEq)]
pub struct GltfTextureRef {
    /// Index into [`GltfAsset::textures`] (validated).
    pub texture: usize,
    /// Optional UV set index (`texCoord`), bounded by [`GltfLimits::max_tex_coord`].
    pub tex_coord: Option<u32>,
    /// Optional normal scale (`normalTexture.scale`), strictly positive.
    pub scale: Option<f32>,
    /// Optional occlusion strength (`occlusionTexture.strength`), strictly positive.
    pub strength: Option<f32>,
}

/// PBR material description imported from glTF.
#[derive(Clone, Debug, PartialEq)]
pub struct GltfMaterial {
    /// Material name; missing names become `material_<index>`.
    pub name: String,
    /// Linear base color factor (`baseColorFactor`), default `[1, 1, 1, 1]`.
    pub base_color_factor: [f32; 4],
    /// Metallic factor (`metallicFactor`), default `1.0`, in `[0, 1]`.
    pub metallic_factor: f32,
    /// Roughness factor (`roughnessFactor`), default `1.0`, in `[0, 1]`.
    pub roughness_factor: f32,
    /// Emissive factor (`emissiveFactor`), default `[0, 0, 0]`, in `[0, 1]`.
    pub emissive_factor: [f32; 3],
    /// Base color texture reference (`baseColorTexture`).
    pub base_color_texture: Option<GltfTextureRef>,
    /// Metallic-roughness texture reference (`metallicRoughnessTexture`).
    pub metallic_roughness_texture: Option<GltfTextureRef>,
    /// Normal map reference (`normalTexture`), may carry `scale`.
    pub normal_texture: Option<GltfTextureRef>,
    /// Ambient occlusion reference (`occlusionTexture`), may carry `strength`.
    pub occlusion_texture: Option<GltfTextureRef>,
    /// Emissive texture reference (`emissiveTexture`).
    pub emissive_texture: Option<GltfTextureRef>,
    /// Alpha cutoff (`alphaCutoff`) for [`GltfAlphaMode::Mask`], optional.
    pub alpha_cutoff: Option<f32>,
    /// Whether back faces are rendered (`doubleSided`), default `false`.
    pub double_sided: bool,
    /// Alpha mode (`alphaMode`), default [`GltfAlphaMode::Opaque`].
    pub alpha_mode: GltfAlphaMode,
}

/// Morph target deltas associated with one mesh.
///
/// All vectors are aligned with the merged mesh vertex order (or the primitive
/// vertex order while parsing). `positions` holds `POSITION` deltas (required
/// by the importer, `VEC3` `FLOAT`), `normals` holds optional `NORMAL` deltas
/// (`VEC3` `FLOAT`), and `tangents` holds optional `TANGENT` deltas (`VEC4`
/// `FLOAT`). All values must be finite.
#[derive(Clone, Debug, PartialEq)]
pub struct GltfMorphTarget {
    /// Position deltas (`POSITION`), one per mesh vertex.
    pub positions: Vec<[f32; 3]>,
    /// Optional normal deltas (`NORMAL`), one per mesh vertex.
    pub normals: Option<Vec<[f32; 3]>>,
    /// Optional tangent deltas (`TANGENT`), one per mesh vertex.
    pub tangents: Option<Vec<[f32; 4]>>,
}

/// Mapping of one glTF primitive inside a merged [`MeshAsset`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GltfPrimitiveRange {
    /// Material table index referenced by `primitive.material`, if any.
    pub material: Option<usize>,
    /// First vertex index of the primitive in the merged mesh.
    pub vertex_start: usize,
    /// Number of vertices contributed by the primitive.
    pub vertex_count: usize,
    /// First triangle-list index of the primitive in the merged mesh.
    pub index_start: usize,
    /// Number of triangle-list indices contributed by the primitive.
    pub index_count: usize,
}

/// Local transform of a glTF node.
///
/// Matrices use row-major layout (`matrix[row][column]`, translation in
/// `[0][3]`, `[1][3]`, `[2][3]`) even though glTF stores `node.matrix` in
/// column-major order. TRS values preserve the imported rotation `(x, y, z, w)`
/// and `scale` defaults; world computation normalizes the rotation quaternion.
#[derive(Clone, Debug, PartialEq)]
pub enum GltfNodeTransform {
    /// Translation, rotation quaternion `(x, y, z, w)`, and scale.
    Trs {
        /// Translation vector (`translation`), default `[0, 0, 0]`.
        translation: [f32; 3],
        /// Rotation quaternion (`rotation`, x, y, z, w), default `[0, 0, 0, 1]`.
        rotation: [f32; 4],
        /// Scale vector (`scale`), default `[1, 1, 1]`.
        scale: [f32; 3],
    },
    /// Row-major affine matrix converted from glTF's column-major `matrix`.
    Matrix([[f32; 4]; 4]),
}

/// Projection parameters of an imported glTF camera.
///
/// Perspective parameters follow the glTF 2.0 contract: `yfov` in `(0, PI]`
/// radians, `znear > 0`, optional `aspect_ratio > 0`, and optional `zfar`
/// strictly greater than `znear`. Orthographic parameters require positive
/// `xmag`/`ymag`, `znear >= 0`, and `zfar > znear`; all values are finite.
#[derive(Clone, Debug, PartialEq)]
pub enum GltfCameraKind {
    /// Perspective projection (`type: "perspective"`).
    Perspective {
        /// Vertical field of view in radians (`yfov`), in `(0, PI]`.
        yfov: f32,
        /// Optional aspect ratio (`aspectRatio`), strictly positive.
        aspect_ratio: Option<f32>,
        /// Distance to the near clipping plane (`znear`), strictly positive.
        znear: f32,
        /// Optional distance to the far clipping plane (`zfar`), `> znear`.
        zfar: Option<f32>,
    },
    /// Orthographic projection (`type: "orthographic"`).
    Orthographic {
        /// Half-width of the view volume (`xmag`), strictly positive.
        xmag: f32,
        /// Half-height of the view volume (`ymag`), strictly positive.
        ymag: f32,
        /// Distance to the near clipping plane (`znear`), `>= 0`.
        znear: f32,
        /// Distance to the far clipping plane (`zfar`), `> znear`.
        zfar: f32,
    },
}

/// Alias for [`GltfCameraKind`] (projection type of a glTF camera).
pub type GltfCameraType = GltfCameraKind;

/// Imported glTF camera entry (`cameras[]`).
#[derive(Clone, Debug, PartialEq)]
pub struct GltfCamera {
    /// Optional camera name (`name`), `None` when absent.
    pub name: Option<String>,
    /// Projection type and parameters (`perspective`/`orthographic`).
    pub kind: GltfCameraKind,
}

/// Imported glTF scene entry (optional name and root node indices).
///
/// `roots` preserves the declared order of `scene.nodes` and is validated on
/// import/export as duplicate-free references to parentless existing nodes.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct GltfScene {
    /// Optional scene name (`name`), `None` when absent.
    pub name: Option<String>,
    /// Root node indices in declared order (may be empty).
    pub roots: Vec<usize>,
}

/// Imported glTF node (hierarchy entry, mesh/skin/camera links, optional transform).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GltfNode {
    /// Node name (empty when absent).
    pub name: String,
    /// Child node indices in declared order.
    pub children: Vec<usize>,
    /// Parent node index, filled by the importer; `None` for root nodes.
    pub parent: Option<usize>,
    /// Mesh index (`mesh`) referencing [`GltfAsset::meshes`], if any.
    ///
    /// Validated against `meshes.len()` on import and export.
    pub mesh: Option<usize>,
    /// Skin index (`skin`) referencing [`GltfAsset::skins`], if any.
    ///
    /// Per the glTF 2.0 schema a node with a skin must also define `mesh`;
    /// import and export reject a node with `skin` but no `mesh`.
    /// Index is validated against `skins.len()` on import and export.
    pub skin: Option<usize>,
    /// Camera index (`camera`) referencing [`GltfAsset::cameras`], if any.
    ///
    /// Validated against `cameras.len()` on import and export. A node may
    /// carry both a mesh and a camera (the glTF 2.0 schema does not forbid it).
    pub camera: Option<usize>,
    /// Explicit local transform, or `None` for the identity transform.
    pub transform: Option<GltfNodeTransform>,
}

impl GltfNode {
    /// Build this node's row-major local transform matrix.
    ///
    /// Returns [`GltfError::NonFinite`] for non-finite matrix entries or when
    /// the TRS matrix overflows `f32`, and [`GltfError::InvalidGltf`] for a
    /// degenerate rotation quaternion; missing transforms yield the identity
    /// matrix.
    pub fn local_matrix(&self) -> Result<[[f32; 4]; 4], GltfError> {
        match &self.transform {
            None => Ok(identity_matrix4()),
            Some(GltfNodeTransform::Matrix(matrix)) => {
                validate_matrix4_finite(matrix)?;
                Ok(*matrix)
            }
            Some(GltfNodeTransform::Trs {
                translation,
                rotation,
                scale,
            }) => trs_to_matrix(*translation, *rotation, *scale),
        }
    }
}

/// Imported glTF skin.
#[derive(Clone, Debug, PartialEq)]
pub struct GltfSkin {
    /// Optional skin name (empty when absent).
    pub name: String,
    /// Joint node indices in declared order.
    pub joints: Vec<usize>,
    /// Optional skeleton root node index.
    pub skeleton: Option<usize>,
    /// Inverse bind matrices, row-major `[row][column]`, one per joint.
    ///
    /// When glTF omits `inverseBindMatrices`, this holds one identity matrix per
    /// joint.
    pub inverse_bind_matrices: Vec<[[f32; 4]; 4]>,
}

impl GltfSkin {
    /// Resolve joint node indices to node names.
    ///
    /// Returns [`GltfError::InvalidSkin`] when a joint index is out of range for
    /// `asset.nodes`.
    pub fn joint_names<'a>(&self, asset: &'a GltfAsset) -> Result<Vec<&'a str>, GltfError> {
        let mut names = try_vec_capacity(self.joints.len(), "skin joint names")?;
        for &joint in &self.joints {
            let node = asset.nodes.get(joint).ok_or_else(|| {
                GltfError::InvalidSkin(format!(
                    "узел сустава {joint} вне диапазона узлов {}",
                    asset.nodes.len()
                ))
            })?;
            names.push(node.name.as_str());
        }
        Ok(names)
    }
}

/// Animation channel target property.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GltfAnimationPath {
    /// Node translation channel (`VEC3`).
    Translation,
    /// Node rotation channel (`VEC4` quaternion x, y, z, w).
    Rotation,
    /// Node scale channel (`VEC3`).
    Scale,
}

impl GltfAnimationPath {
    const fn components(self) -> usize {
        match self {
            Self::Translation | Self::Scale => 3,
            Self::Rotation => 4,
        }
    }

    const fn shape(self) -> AccessorShape {
        match self {
            Self::Translation | Self::Scale => AccessorShape::Vec3,
            Self::Rotation => AccessorShape::Vec4,
        }
    }

    const fn key_code(self) -> u8 {
        match self {
            Self::Translation => 0,
            Self::Rotation => 1,
            Self::Scale => 2,
        }
    }

    const fn json_name(self) -> &'static str {
        match self {
            Self::Translation => "translation",
            Self::Rotation => "rotation",
            Self::Scale => "scale",
        }
    }
}

/// Interpolation mode of a glTF animation sampler.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GltfInterpolation {
    /// Linear interpolation (`LINEAR`, default).
    Linear,
    /// Step/hold interpolation (`STEP`).
    Step,
    /// Cubic Hermite spline with in/out tangents (`CUBICSPLINE`).
    CubicSpline,
}

impl GltfInterpolation {
    const fn count_multiplier(self) -> usize {
        match self {
            Self::Linear | Self::Step => 1,
            Self::CubicSpline => 3,
        }
    }

    const fn json_name(self) -> &'static str {
        match self {
            Self::Linear => "LINEAR",
            Self::Step => "STEP",
            Self::CubicSpline => "CUBICSPLINE",
        }
    }
}

/// Imported glTF animation channel with flattened sampler data.
#[derive(Clone, Debug, PartialEq)]
pub struct GltfAnimationChannel {
    /// Target node index validated against `nodes`.
    pub target_node: usize,
    /// Animated node property.
    pub path: GltfAnimationPath,
    /// Sampler interpolation mode.
    pub interpolation: GltfInterpolation,
    /// Keyframe times in seconds (non-negative, finite, strictly increasing).
    pub times: Vec<f32>,
    /// Flattened output values (vec3/vec4 components per keyframe; cubic
    /// spline stores in-tangent, value, out-tangent triplets per keyframe).
    pub values: Vec<f32>,
}

/// Imported glTF animation.
#[derive(Clone, Debug, PartialEq)]
pub struct GltfAnimation {
    /// Optional animation name (empty when absent).
    pub name: String,
    /// Animation channels in document order.
    pub channels: Vec<GltfAnimationChannel>,
}

/// Number of subintervals each `CUBICSPLINE` segment is sampled into when
/// converting a glTF animation channel into [`AnimationClip`] motor keys.
///
/// The value is a fixed part of the conversion contract: a segment between two
/// glTF keyframes produces keys at `t0 + (t1 - t0) * j / 4` for `j = 0..=4`
/// (shared endpoints collapse), giving deterministic keys that interpolate the
/// cubic curve with [`Interpolation::Slerp`].
pub const CUBIC_SPLINE_SUBDIVISIONS: usize = 4;

/// Quaternion lengths at or below `f32::EPSILON` are treated as zero during
/// `CUBICSPLINE` rotation conversion and fall back to the identity rotation.
const CUBIC_ROTATION_ZERO_NORM: f64 = f32::EPSILON as f64;

struct ClipMotorChannels<'a> {
    translation: Option<&'a GltfAnimationChannel>,
    rotation: Option<&'a GltfAnimationChannel>,
}

impl GltfAnimation {
    /// Convert this animation into an [`AnimationClip`] for a skeleton.
    ///
    /// `LINEAR`, `STEP`, and `CUBICSPLINE` translation and rotation channels
    /// are supported. Channels targeting the same joint are merged onto the
    /// union of their key times (equal times collapse), with `LINEAR` and
    /// `CUBICSPLINE` mapped to [`Interpolation::Slerp`] and `STEP` to
    /// [`Interpolation::Step`]. Rotation quaternions `(x, y, z, w)` become unit
    /// motors, translation becomes a translation motor, and both compose as
    /// `T * R`. Tracks are emitted in ascending joint order (deterministic) and
    /// the clip duration is the largest key time across all channels.
    ///
    /// `CUBICSPLINE` channels store three elements per key (`[in_tangent,
    /// value, out_tangent]` per component). Each segment is evaluated with the
    /// glTF Hermite polynomial (tangents are velocities in value units per
    /// second) and sampled deterministically into
    /// [`CUBIC_SPLINE_SUBDIVISIONS`] equal subintervals; at exact key times the
    /// curve reproduces the stored key value. Rotation quaternions produced by
    /// cubic evaluation are normalized and fall back to the identity rotation
    /// when the evaluated norm is at most `f32::EPSILON`.
    ///
    /// `node_to_joint` maps glTF node indices to skeleton joint indices; a
    /// missing entry returns [`GltfError::JointMapOutOfRange`], `None` returns
    /// [`GltfError::MissingJointMapping`], and a joint outside `skeleton`
    /// returns [`GltfError::InvalidJointMapping`]. When `skeleton` is provided
    /// the finished clip is validated against it. `scale` channels return
    /// [`GltfError::UnsupportedAnimation`] because `Track::Scalar` targets a
    /// generic scalar buffer and cannot represent per-joint scale axes.
    /// Malformed channels, duplicate target joints, mixed interpolation modes
    /// for one joint, non-positive durations, and clip/skeleton validation
    /// failures return [`GltfError::InvalidAnimation`],
    /// [`GltfError::NonFinite`], or [`GltfError::AnimationConversion`].
    pub fn to_clip(
        &self,
        clip_name: &str,
        node_to_joint: &[Option<u16>],
        skeleton: Option<&SkeletonAsset>,
    ) -> Result<AnimationClip, GltfError> {
        if self.channels.is_empty() {
            return Err(GltfError::InvalidAnimation(
                "анимация не содержит каналов".into(),
            ));
        }
        validate_channels_for_clip(&self.channels)?;
        let groups = map_channels_to_groups(&self.channels, node_to_joint, skeleton)?;
        let mut tracks = try_vec_capacity(groups.len(), "animation tracks")?;
        let mut duration = 0.0f64;
        for (&joint, group) in &groups {
            tracks.push(build_motor_track(joint, group, &mut duration)?);
        }
        if !duration.is_finite() || duration <= 0.0 {
            return Err(GltfError::AnimationConversion(format!(
                "длительность анимации {duration} должна быть конечной и положительной"
            )));
        }
        let clip = AnimationClip::new(clip_name, duration, tracks, Vec::new())
            .map_err(|error| GltfError::AnimationConversion(error.to_string()))?;
        if let Some(skeleton) = skeleton {
            clip.validate_skeleton(skeleton)
                .map_err(|error| GltfError::AnimationConversion(error.to_string()))?;
        }
        Ok(clip)
    }
}

fn validate_channels_for_clip(channels: &[GltfAnimationChannel]) -> Result<(), GltfError> {
    for (index, channel) in channels.iter().enumerate() {
        validate_channel_for_clip(channel, index)?;
    }
    Ok(())
}

fn map_channels_to_groups<'a>(
    channels: &'a [GltfAnimationChannel],
    node_to_joint: &[Option<u16>],
    skeleton: Option<&SkeletonAsset>,
) -> Result<BTreeMap<u16, ClipMotorChannels<'a>>, GltfError> {
    let mut groups: BTreeMap<u16, ClipMotorChannels<'a>> = BTreeMap::new();
    for (channel_index, channel) in channels.iter().enumerate() {
        let joint = match node_to_joint.get(channel.target_node) {
            Some(Some(joint)) => *joint,
            Some(None) => return Err(GltfError::MissingJointMapping(channel.target_node)),
            None => {
                return Err(GltfError::JointMapOutOfRange {
                    node: channel.target_node,
                    len: node_to_joint.len(),
                })
            }
        };
        if let Some(skeleton) = skeleton {
            if usize::from(joint) >= skeleton.len() {
                return Err(GltfError::InvalidJointMapping {
                    node: channel.target_node,
                    joint,
                    joints: skeleton.len(),
                });
            }
        }
        let entry = groups.entry(joint).or_insert(ClipMotorChannels {
            translation: None,
            rotation: None,
        });
        let slot = match channel.path {
            GltfAnimationPath::Translation => &mut entry.translation,
            GltfAnimationPath::Rotation => &mut entry.rotation,
            GltfAnimationPath::Scale => {
                return Err(GltfError::UnsupportedAnimation(format!(
                    "канал {channel_index}: scale не поддерживается при конвертации в AnimationClip"
                )))
            }
        };
        if slot.is_some() {
            return Err(GltfError::AnimationConversion(format!(
                "канал {channel_index} дублирует путь {:?} для сустава {joint}",
                channel.path
            )));
        }
        *slot = Some(channel);
    }
    Ok(groups)
}

fn sample_time_count(channel: &GltfAnimationChannel) -> Result<usize, GltfError> {
    let key_count = channel.times.len();
    if key_count == 0 {
        return Err(GltfError::InvalidAnimation(
            "канал анимации без времён".into(),
        ));
    }
    match channel.interpolation {
        GltfInterpolation::Linear | GltfInterpolation::Step => Ok(key_count),
        GltfInterpolation::CubicSpline => key_count
            .checked_sub(1)
            .and_then(|segments| segments.checked_mul(CUBIC_SPLINE_SUBDIVISIONS))
            .and_then(|count| count.checked_add(1))
            .ok_or_else(|| GltfError::TooLarge("переполнение числа ключей cubic-канала".into())),
    }
}

fn collect_channel_sample_times(
    channel: &GltfAnimationChannel,
    out: &mut Vec<f64>,
) -> Result<(), GltfError> {
    match channel.interpolation {
        GltfInterpolation::Linear | GltfInterpolation::Step => {
            for &time in &channel.times {
                out.push(f64::from(time));
            }
        }
        GltfInterpolation::CubicSpline => {
            let key_count = channel.times.len();
            let last = *channel
                .times
                .last()
                .ok_or_else(|| GltfError::InvalidAnimation("канал анимации без времён".into()))?;
            if key_count == 1 {
                out.push(f64::from(last));
                return Ok(());
            }
            let divisor = CUBIC_SPLINE_SUBDIVISIONS as f64;
            for segment in 0..key_count - 1 {
                let start_key = *channel.times.get(segment).ok_or_else(|| {
                    GltfError::InvalidAnimation("время ключа анимации недоступно".into())
                })?;
                let end_key = *channel.times.get(segment + 1).ok_or_else(|| {
                    GltfError::InvalidAnimation("время ключа анимации недоступно".into())
                })?;
                let start = f64::from(start_key);
                let end = f64::from(end_key);
                let delta = end - start;
                if !delta.is_finite() || delta <= 0.0 {
                    return Err(GltfError::InvalidAnimation(
                        "некорректный интервал ключей cubic-канала".into(),
                    ));
                }
                out.push(start);
                for step in 1..CUBIC_SPLINE_SUBDIVISIONS {
                    let time = start + delta * (step as f64) / divisor;
                    if !time.is_finite() {
                        return Err(GltfError::NonFinite(
                            "время подвыборки CUBICSPLINE не является конечным".into(),
                        ));
                    }
                    out.push(time);
                }
            }
            out.push(f64::from(last));
        }
    }
    Ok(())
}

fn build_motor_track(
    joint: u16,
    group: &ClipMotorChannels<'_>,
    duration: &mut f64,
) -> Result<Track, GltfError> {
    let interpolation = match (group.translation, group.rotation) {
        (Some(translation), Some(rotation)) => {
            if translation.interpolation != rotation.interpolation {
                return Err(GltfError::UnsupportedAnimation(format!(
                    "сустав {joint}: смешанная интерполяция translation/rotation не поддерживается"
                )));
            }
            translation.interpolation
        }
        (Some(translation), None) => translation.interpolation,
        (None, Some(rotation)) => rotation.interpolation,
        (None, None) => {
            return Err(GltfError::AnimationConversion(format!(
                "сустав {joint}: отсутствуют каналы"
            )))
        }
    };
    let translation_capacity = match group.translation {
        Some(channel) => sample_time_count(channel)?,
        None => 0,
    };
    let rotation_capacity = match group.rotation {
        Some(channel) => sample_time_count(channel)?,
        None => 0,
    };
    if translation_capacity > MAX_KEYS_PER_TRACK || rotation_capacity > MAX_KEYS_PER_TRACK {
        return Err(GltfError::AnimationConversion(format!(
            "сустав {joint}: число ключей после подвыборки превышает лимит {MAX_KEYS_PER_TRACK}"
        )));
    }
    let capacity = translation_capacity
        .checked_add(rotation_capacity)
        .ok_or_else(|| GltfError::TooLarge("переполнение числа времён анимации".into()))?;
    let mut times = try_vec_capacity(capacity, "animation union times")?;
    if let Some(channel) = group.translation {
        collect_channel_sample_times(channel, &mut times)?;
    }
    if let Some(channel) = group.rotation {
        collect_channel_sample_times(channel, &mut times)?;
    }
    times.sort_by(f64::total_cmp);
    times.dedup();
    if times.len() > MAX_KEYS_PER_TRACK {
        return Err(GltfError::AnimationConversion(format!(
            "сустав {joint}: объединённое число ключей {} превышает лимит {MAX_KEYS_PER_TRACK}",
            times.len()
        )));
    }
    let key_interpolation = match interpolation {
        GltfInterpolation::Linear | GltfInterpolation::CubicSpline => Interpolation::Slerp,
        GltfInterpolation::Step => Interpolation::Step,
    };
    let mut keys = try_vec_capacity(times.len(), "animation keys")?;
    for &time in &times {
        let translation = match group.translation {
            Some(channel) => sample_translation(channel, time)?,
            None => [0.0, 0.0, 0.0],
        };
        let rotation = match group.rotation {
            Some(channel) => sample_rotation(channel, time)?,
            None => Motor::identity(),
        };
        let value = combine_motor(
            translation,
            rotation,
            group.translation.is_some(),
            group.rotation.is_some(),
        )?;
        if time > *duration {
            *duration = time;
        }
        keys.push(MotorKey {
            time,
            value,
            interpolation: key_interpolation,
        });
    }
    Ok(Track::Motor { joint, keys })
}

/// Parsed glTF 2.0 asset with geometry, materials, nodes, scenes, cameras,
/// skins, animations, and document summary.
#[derive(Clone, Debug, PartialEq)]
pub struct GltfAsset {
    /// `asset.version` string of the imported document (always `"2.0"`).
    pub version: String,
    /// Optional `asset.generator` string.
    pub generator: Option<String>,
    /// One validated [`MeshAsset`] per glTF mesh, in document order.
    pub meshes: Vec<MeshAsset>,
    /// Mesh names aligned with `meshes`; missing glTF names are empty strings.
    pub mesh_names: Vec<String>,
    /// Per-mesh primitive ranges aligned with `meshes` and document order.
    pub primitive_ranges: Vec<Vec<GltfPrimitiveRange>>,
    /// Per-mesh morph targets aligned with `meshes` (empty when a mesh has no
    /// morph targets).
    pub morph_targets: Vec<Vec<GltfMorphTarget>>,
    /// Per-mesh default morph weights aligned with `meshes` and
    /// `morph_targets` (all zeros when glTF omits `mesh.weights`, finite in
    /// `[0, 1]`).
    pub morph_weights: Vec<Vec<f32>>,
    /// Material table in document order.
    pub materials: Vec<GltfMaterial>,
    /// Decoded image table in document order.
    pub images: Vec<GltfImage>,
    /// Texture table in document order.
    pub textures: Vec<GltfTexture>,
    /// Sampler summary table in document order.
    pub samplers: Vec<GltfSampler>,
    /// Imported node hierarchy in document order.
    pub nodes: Vec<GltfNode>,
    /// Imported camera table in document order (`cameras[]`).
    pub cameras: Vec<GltfCamera>,
    /// Imported scenes in document order (`scene.name`/`scene.nodes`).
    pub scenes: Vec<GltfScene>,
    /// Imported skins in document order.
    pub skins: Vec<GltfSkin>,
    /// Imported animations in document order.
    pub animations: Vec<GltfAnimation>,
    /// Number of entries in `nodes` (always equal to `nodes.len()` on import).
    pub node_count: usize,
    /// Number of entries in `scenes` (equal to `scenes.len()` on import;
    /// normalized on export).
    pub scene_count: usize,
    /// Index of the default scene from `scene`, validated against `scenes`.
    pub default_scene: Option<usize>,
}

/// Typed errors produced by glTF parsing, validation, and loading.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GltfError {
    /// Strict JSON parser error.
    Json(JsonError),
    /// Structurally invalid glTF/GLB document.
    InvalidGltf(String),
    /// Unsupported asset or GLB container version.
    UnsupportedVersion(String),
    /// Buffer has neither a `uri` nor a GLB `BIN` chunk.
    MissingBuffer(usize),
    /// External buffer URI is absolute, escapes the base directory, or has a scheme.
    PathEscape(String),
    /// External buffer could not be loaded.
    ExternalFile {
        /// Original buffer URI from the document.
        uri: String,
        /// Underlying failure description.
        message: String,
    },
    /// Malformed data URI or invalid Base64 payload.
    Base64(String),
    /// Buffer view range lies outside its buffer or overflows.
    BufferOutOfBounds(String),
    /// Accessor range/index lies outside its view, buffer, or vertex array.
    AccessorOutOfBounds(String),
    /// Accessor metadata, alignment, or usage is invalid.
    InvalidAccessor(String),
    /// Primitive `mode` is not supported (only triangles/strip/fan are converted).
    UnsupportedPrimitiveMode(u32),
    /// Accessor `componentType` is not supported.
    UnsupportedComponentType(u32),
    /// Accessor `type` is not `SCALAR`/`VEC2`/`VEC3`/`VEC4`.
    UnsupportedAccessorType(String),
    /// File, buffer, or decoded payload exceeds a byte-size limit.
    TooLarge(String),
    /// Image payload is corrupt or cannot be decoded.
    InvalidImage(String),
    /// Image format or media type is not supported (only PNG/BMP/TGA).
    UnsupportedImageFormat(String),
    /// A count/length limit from [`GltfLimits`] was exceeded.
    LimitExceeded {
        /// Limit name.
        what: &'static str,
        /// Supplied value.
        value: usize,
        /// Maximum allowed value.
        limit: usize,
    },
    /// Accessor data or transform contains `NaN` or infinity.
    NonFinite(String),
    /// Skin metadata or inverse-bind data is invalid.
    InvalidSkin(String),
    /// Animation metadata, sampler, channel, or keyframe data is invalid.
    InvalidAnimation(String),
    /// Morph target metadata, deltas, or weights are invalid.
    InvalidMorphTarget(String),
    /// Camera metadata or projection parameters are invalid.
    InvalidCamera(String),
    /// Camera `type` string is not `perspective` or `orthographic`.
    UnsupportedCameraType(String),
    /// Animation sampler `interpolation` string is not supported.
    UnsupportedAnimationInterpolation(String),
    /// Animation feature is not supported by clip conversion.
    UnsupportedAnimation(String),
    /// A channel target node has no entry in `node_to_joint`.
    MissingJointMapping(usize),
    /// A channel target node lies outside the `node_to_joint` slice.
    JointMapOutOfRange {
        /// Target glTF node index.
        node: usize,
        /// Length of the supplied `node_to_joint` slice.
        len: usize,
    },
    /// A mapped joint index lies outside the supplied skeleton.
    InvalidJointMapping {
        /// Target glTF node index.
        node: usize,
        /// Mapped joint index.
        joint: u16,
        /// Skeleton joint count.
        joints: usize,
    },
    /// Animation clip construction or skeleton validation failed.
    AnimationConversion(String),
    /// An export feature is not supported.
    UnsupportedExport(String),
    /// Filesystem I/O failure while reading the main file or external buffer.
    Io(String),
}

impl fmt::Display for GltfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Json(error) => write!(f, "ошибка JSON glTF: {error}"),
            Self::InvalidGltf(message) => write!(f, "некорректный glTF: {message}"),
            Self::UnsupportedVersion(message) => {
                write!(f, "неподдерживаемая версия glTF: {message}")
            }
            Self::MissingBuffer(index) => {
                write!(f, "буфер {index} не имеет данных (нет URI и BIN-чанка)")
            }
            Self::PathEscape(uri) => write!(f, "небезопасный путь в URI: {uri:?}"),
            Self::ExternalFile { uri, message } => {
                write!(f, "ошибка внешнего файла {uri:?}: {message}")
            }
            Self::Base64(message) => write!(f, "ошибка Base64: {message}"),
            Self::BufferOutOfBounds(message) => write!(f, "выход за границы буфера: {message}"),
            Self::AccessorOutOfBounds(message) => {
                write!(f, "выход за границы аксессора: {message}")
            }
            Self::InvalidAccessor(message) => write!(f, "некорректный аксессор: {message}"),
            Self::UnsupportedPrimitiveMode(mode) => {
                write!(f, "режим примитива {mode} не поддерживается")
            }
            Self::UnsupportedComponentType(code) => {
                write!(f, "тип компонента аксессора {code} не поддерживается")
            }
            Self::UnsupportedAccessorType(name) => {
                write!(f, "тип аксессора {name:?} не поддерживается")
            }
            Self::TooLarge(message) => write!(f, "слишком большой объём данных glTF: {message}"),
            Self::InvalidImage(message) => {
                write!(f, "некорректные данные изображения glTF: {message}")
            }
            Self::UnsupportedImageFormat(format) => {
                write!(f, "формат изображения glTF {format:?} не поддерживается")
            }
            Self::LimitExceeded { what, value, limit } => {
                write!(f, "превышен лимит {what}: {value} при максимуме {limit}")
            }
            Self::NonFinite(message) => {
                write!(f, "нечисловое значение (NaN/Inf) в данных glTF: {message}")
            }
            Self::InvalidSkin(message) => write!(f, "некорректный скин glTF: {message}"),
            Self::InvalidAnimation(message) => write!(f, "некорректная анимация glTF: {message}"),
            Self::InvalidMorphTarget(message) => {
                write!(f, "некорректный morph target glTF: {message}")
            }
            Self::InvalidCamera(message) => write!(f, "некорректная камера glTF: {message}"),
            Self::UnsupportedCameraType(name) => {
                write!(f, "тип камеры glTF {name:?} не поддерживается")
            }
            Self::UnsupportedAnimationInterpolation(name) => {
                write!(f, "интерполяция анимации glTF {name:?} не поддерживается")
            }
            Self::UnsupportedAnimation(message) => {
                write!(f, "анимация glTF не поддерживается: {message}")
            }
            Self::MissingJointMapping(node) => {
                write!(f, "узел {node} не сопоставлен ни одному суставу")
            }
            Self::JointMapOutOfRange { node, len } => {
                write!(f, "узел {node} вне диапазона карты суставов длиной {len}")
            }
            Self::InvalidJointMapping {
                node,
                joint,
                joints,
            } => write!(
                f,
                "узел {node} сопоставлен суставу {joint}, но в скелете {joints} суставов"
            ),
            Self::AnimationConversion(message) => {
                write!(f, "ошибка конвертации анимации glTF: {message}")
            }
            Self::UnsupportedExport(message) => {
                write!(f, "экспорт glTF не поддерживается: {message}")
            }
            Self::Io(message) => write!(f, "ошибка ввода-вывода glTF: {message}"),
        }
    }
}

impl std::error::Error for GltfError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Json(error) => Some(error),
            _ => None,
        }
    }
}

/// Parse `.gltf` JSON text using default limits and embedded data URIs only.
///
/// External buffer URIs fail with [`GltfError::ExternalFile`]; use
/// [`parse_gltf_json_with_loader`] to supply external buffer bytes.
pub fn parse_gltf_json(text: &str) -> Result<GltfAsset, GltfError> {
    let limits = GltfLimits::default();
    parse_document(text, None, &limits, None)
}

/// Parse `.gltf` JSON text using default limits and a caller-provided external loader.
///
/// The loader receives a validated, percent-decoded relative URI path with `/`
/// separators (never absolute, never containing `..`, backslash, colon, or NUL),
/// and must return the exact buffer bytes declared by `buffer.byteLength`.
pub fn parse_gltf_json_with_loader(
    text: &str,
    loader: GltfExternalLoader<'_>,
) -> Result<GltfAsset, GltfError> {
    let limits = GltfLimits::default();
    parse_document(text, None, &limits, Some(loader))
}

/// Parse `.gltf` JSON text with explicit limits and an optional external loader.
pub fn parse_gltf_json_with_limits(
    text: &str,
    limits: &GltfLimits,
    loader: Option<GltfExternalLoader<'_>>,
) -> Result<GltfAsset, GltfError> {
    parse_document(text, None, limits, loader)
}

/// Detect `.gltf` JSON vs `.glb` binary from `bytes`, using default limits.
///
/// For `.gltf` input, external relative buffers are read from `base_dir` with
/// bounded allocation. For `.glb` input, buffer 0 without `uri` resolves to the
/// `BIN` chunk; other external buffers (if any) resolve under `base_dir`.
pub fn load_gltf_bytes(bytes: &[u8], base_dir: &Path) -> Result<GltfAsset, GltfError> {
    let limits = GltfLimits::default();
    load_gltf_bytes_with_limits(bytes, base_dir, &limits)
}

/// [`load_gltf_bytes`] with explicit limits.
pub fn load_gltf_bytes_with_limits(
    bytes: &[u8],
    base_dir: &Path,
    limits: &GltfLimits,
) -> Result<GltfAsset, GltfError> {
    ensure_byte_limit(bytes.len(), limits.max_file_bytes, "размер файла glTF")?;
    let external_limit = limits.max_buffer_bytes.max(limits.max_image_bytes);
    let mut loader = |relative: &str| -> Result<Vec<u8>, GltfError> {
        let path = join_relative_path(base_dir, relative);
        read_bounded_file(&path, external_limit)
    };
    if bytes.starts_with(GLB_MAGIC) {
        let (json_text, bin) = parse_glb_parts(bytes, limits)?;
        parse_document(json_text, bin, limits, Some(&mut loader))
    } else {
        let text = std::str::from_utf8(bytes)
            .map_err(|_| GltfError::InvalidGltf("файл glTF не является корректным UTF-8".into()))?;
        parse_document(text, None, limits, Some(&mut loader))
    }
}

/// Load a `.gltf` or `.glb` file from disk with default limits.
///
/// External buffers are resolved relative to the file's parent directory.
pub fn load_gltf_file(path: &Path) -> Result<GltfAsset, GltfError> {
    let limits = GltfLimits::default();
    load_gltf_file_with_limits(path, &limits)
}

/// [`load_gltf_file`] with explicit limits.
pub fn load_gltf_file_with_limits(
    path: &Path,
    limits: &GltfLimits,
) -> Result<GltfAsset, GltfError> {
    let bytes = read_bounded_file(path, limits.max_file_bytes)?;
    let base_dir = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    load_gltf_bytes_with_limits(&bytes, base_dir, limits)
}

// ---------------------------------------------------------------------------
// GLB container parsing
// ---------------------------------------------------------------------------

fn parse_glb_parts<'a>(
    bytes: &'a [u8],
    limits: &GltfLimits,
) -> Result<(&'a str, Option<&'a [u8]>), GltfError> {
    ensure_byte_limit(bytes.len(), limits.max_file_bytes, "размер файла GLB")?;
    if bytes.len() < GLB_HEADER_BYTES {
        return Err(GltfError::InvalidGltf(
            "заголовок GLB усечён (меньше 12 байт)".into(),
        ));
    }
    let magic = bytes
        .get(..4)
        .ok_or_else(|| GltfError::InvalidGltf("заголовок GLB усечён".into()))?;
    if magic != GLB_MAGIC {
        return Err(GltfError::InvalidGltf(
            "неверная сигнатура GLB (ожидается glTF)".into(),
        ));
    }
    let version = read_u32_le(bytes, 4)?;
    if version != GLB_VERSION_2 {
        return Err(GltfError::UnsupportedVersion(format!(
            "версия контейнера GLB {version}"
        )));
    }
    let declared_len = read_u32_le(bytes, 8)? as usize;
    if declared_len != bytes.len() {
        return Err(GltfError::InvalidGltf(format!(
            "заявленная длина GLB {declared_len} не совпадает с фактической {}",
            bytes.len()
        )));
    }
    let mut offset = GLB_HEADER_BYTES;
    let mut chunk_index = 0usize;
    let mut json_chunk: Option<&'a [u8]> = None;
    let mut bin_chunk: Option<&'a [u8]> = None;
    while offset < declared_len {
        let header_end = offset
            .checked_add(GLB_CHUNK_HEADER_BYTES)
            .ok_or_else(|| GltfError::InvalidGltf("переполнение смещения чанка GLB".into()))?;
        if header_end > declared_len {
            return Err(GltfError::InvalidGltf(
                "заголовок чанка GLB выходит за пределы файла".into(),
            ));
        }
        let chunk_len = read_u32_le(bytes, offset)? as usize;
        let chunk_type = read_u32_le(bytes, offset + 4)?;
        if chunk_len % 4 != 0 {
            return Err(GltfError::InvalidGltf(format!(
                "длина чанка GLB {chunk_len} не кратна 4"
            )));
        }
        let chunk_end = header_end
            .checked_add(chunk_len)
            .ok_or_else(|| GltfError::InvalidGltf("переполнение длины чанка GLB".into()))?;
        if chunk_end > declared_len {
            return Err(GltfError::InvalidGltf(
                "чанк GLB выходит за пределы файла".into(),
            ));
        }
        let chunk_data = bytes
            .get(header_end..chunk_end)
            .ok_or_else(|| GltfError::InvalidGltf("данные чанка GLB недоступны".into()))?;
        accept_glb_chunk(
            chunk_index,
            chunk_type,
            chunk_data,
            &mut json_chunk,
            &mut bin_chunk,
        )?;
        chunk_index = chunk_index.saturating_add(1);
        offset = chunk_end;
    }
    if offset != declared_len {
        return Err(GltfError::InvalidGltf(
            "граница чанков GLB не совпадает с длиной файла".into(),
        ));
    }
    let json_data =
        json_chunk.ok_or_else(|| GltfError::InvalidGltf("в GLB отсутствует JSON-чанк".into()))?;
    let json_text = std::str::from_utf8(json_data)
        .map_err(|_| GltfError::InvalidGltf("JSON-чанк GLB не является UTF-8".into()))?;
    Ok((json_text, bin_chunk))
}

fn accept_glb_chunk<'a>(
    chunk_index: usize,
    chunk_type: u32,
    chunk_data: &'a [u8],
    json_chunk: &mut Option<&'a [u8]>,
    bin_chunk: &mut Option<&'a [u8]>,
) -> Result<(), GltfError> {
    match chunk_type {
        GLB_CHUNK_JSON => {
            if chunk_index != 0 {
                return Err(GltfError::InvalidGltf(
                    "первый чанк GLB должен быть JSON".into(),
                ));
            }
            if json_chunk.is_some() {
                return Err(GltfError::InvalidGltf("повторяющийся JSON-чанк GLB".into()));
            }
            *json_chunk = Some(chunk_data);
        }
        GLB_CHUNK_BIN => {
            if json_chunk.is_none() {
                return Err(GltfError::InvalidGltf(
                    "BIN-чанк GLB должен следовать после JSON-чанка".into(),
                ));
            }
            if bin_chunk.is_some() {
                return Err(GltfError::InvalidGltf("повторяющийся BIN-чанк GLB".into()));
            }
            *bin_chunk = Some(chunk_data);
        }
        _ => {
            if chunk_index == 0 {
                return Err(GltfError::InvalidGltf(
                    "первый чанк GLB должен быть JSON".into(),
                ));
            }
        }
    }
    Ok(())
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32, GltfError> {
    let end = offset
        .checked_add(4)
        .ok_or_else(|| GltfError::InvalidGltf("переполнение смещения чтения".into()))?;
    let slice = bytes
        .get(offset..end)
        .ok_or_else(|| GltfError::InvalidGltf("усечённые двоичные данные".into()))?;
    let array: [u8; 4] = slice
        .try_into()
        .map_err(|_| GltfError::InvalidGltf("усечённые двоичные данные".into()))?;
    Ok(u32::from_le_bytes(array))
}

// ---------------------------------------------------------------------------
// Document parsing
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum AccessorShape {
    Scalar,
    Vec2,
    Vec3,
    Vec4,
    Mat4,
}

impl AccessorShape {
    fn parse(name: &str) -> Result<Self, GltfError> {
        match name {
            "SCALAR" => Ok(Self::Scalar),
            "VEC2" => Ok(Self::Vec2),
            "VEC3" => Ok(Self::Vec3),
            "VEC4" => Ok(Self::Vec4),
            "MAT4" => Ok(Self::Mat4),
            other => Err(GltfError::UnsupportedAccessorType(other.to_owned())),
        }
    }

    const fn components(self) -> usize {
        match self {
            Self::Scalar => 1,
            Self::Vec2 => 2,
            Self::Vec3 => 3,
            Self::Vec4 => 4,
            Self::Mat4 => 16,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ComponentKind {
    Byte,
    UnsignedByte,
    Short,
    UnsignedShort,
    UnsignedInt,
    Float,
}

impl ComponentKind {
    fn from_code(code: u32) -> Result<Self, GltfError> {
        match code {
            COMPONENT_BYTE => Ok(Self::Byte),
            COMPONENT_UNSIGNED_BYTE => Ok(Self::UnsignedByte),
            COMPONENT_SHORT => Ok(Self::Short),
            COMPONENT_UNSIGNED_SHORT => Ok(Self::UnsignedShort),
            COMPONENT_UNSIGNED_INT => Ok(Self::UnsignedInt),
            COMPONENT_FLOAT => Ok(Self::Float),
            other => Err(GltfError::UnsupportedComponentType(other)),
        }
    }

    const fn size(self) -> usize {
        match self {
            Self::Byte | Self::UnsignedByte => 1,
            Self::Short | Self::UnsignedShort => 2,
            Self::UnsignedInt | Self::Float => 4,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct BufferViewInfo {
    buffer: usize,
    byte_offset: usize,
    byte_length: usize,
    byte_stride: Option<usize>,
}

#[derive(Clone, Copy, Debug)]
struct SparseAccessorInfo {
    count: usize,
    indices_view: usize,
    indices_byte_offset: usize,
    indices_component: ComponentKind,
    values_view: usize,
    values_byte_offset: usize,
}

#[derive(Clone, Copy, Debug)]
struct AccessorInfo {
    buffer_view: Option<usize>,
    byte_offset: usize,
    component: ComponentKind,
    shape: AccessorShape,
    count: usize,
    normalized: bool,
    sparse: Option<SparseAccessorInfo>,
}

struct GltfContext<'a> {
    buffers: &'a [Vec<u8>],
    views: &'a [BufferViewInfo],
    accessors: &'a [AccessorInfo],
    limits: &'a GltfLimits,
}

type AccessorLayout<'a> = Option<(&'a [u8], usize, usize)>;

fn parse_document(
    text: &str,
    glb_bin: Option<&[u8]>,
    limits: &GltfLimits,
    loader: Option<GltfExternalLoader<'_>>,
) -> Result<GltfAsset, GltfError> {
    ensure_byte_limit(text.len(), limits.max_file_bytes, "размер JSON glTF")?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let value = json::parse(text).map_err(GltfError::Json)?;
    let root = json_object(&value, "корень")?;
    let (version, generator) = parse_asset_info(root, limits)?;
    let mut loader = loader;
    let buffers = resolve_buffers(root, glb_bin, limits, &mut loader)?;
    let views = parse_buffer_views(root, &buffers, limits)?;
    let accessors = parse_accessors(root, &views, limits)?;
    let samplers = parse_samplers(root, limits)?;
    let images = parse_images(root, &buffers, &views, limits, &mut loader)?;
    let textures = parse_textures(root, images.len(), samplers.len(), limits)?;
    let materials = parse_materials(root, limits, textures.len())?;
    let cameras = parse_cameras(root, limits)?;
    let context = GltfContext {
        buffers: &buffers,
        views: &views,
        accessors: &accessors,
        limits,
    };
    let (meshes, mesh_names, primitive_ranges, morph_targets, morph_weights) =
        parse_meshes(root, &context, materials.len())?;
    let nodes = parse_nodes(root, meshes.len(), cameras.len(), limits)?;
    let node_count = nodes.len();
    let (scenes, default_scene) = parse_scenes(root, &nodes, limits)?;
    let scene_count = scenes.len();
    let skins = parse_skins(root, &context, node_count, limits)?;
    validate_node_skin_references(&nodes, skins.len())?;
    let animations = parse_animations(root, &context, node_count, limits)?;
    Ok(GltfAsset {
        version,
        generator,
        meshes,
        mesh_names,
        primitive_ranges,
        morph_targets,
        morph_weights,
        materials,
        images,
        textures,
        samplers,
        nodes,
        cameras,
        scenes,
        skins,
        animations,
        node_count,
        scene_count,
        default_scene,
    })
}

fn parse_asset_info(
    root: &[(String, Json)],
    limits: &GltfLimits,
) -> Result<(String, Option<String>), GltfError> {
    let asset_value = json_field(root, "asset")
        .ok_or_else(|| GltfError::InvalidGltf("отсутствует обязательный объект asset".into()))?;
    let asset = json_object(asset_value, "asset")?;
    let version_value = json_field(asset, "version")
        .ok_or_else(|| GltfError::InvalidGltf("отсутствует asset.version".into()))?;
    let version = json_string(version_value, "asset.version")?;
    if version != GLTF_VERSION_2_0 {
        return Err(GltfError::UnsupportedVersion(format!(
            "asset.version {version:?}"
        )));
    }
    if let Some(min_value) = json_field(asset, "minVersion") {
        let min = json_string(min_value, "asset.minVersion")?;
        if min != GLTF_VERSION_2_0 {
            return Err(GltfError::UnsupportedVersion(format!(
                "asset.minVersion {min:?}"
            )));
        }
    }
    let generator = match json_field(asset, "generator") {
        None => None,
        Some(value) => {
            let text = json_string(value, "asset.generator")?;
            ensure_string_len(text, "asset.generator", limits)?;
            Some(text.to_owned())
        }
    };
    Ok((version.to_owned(), generator))
}

// ---------------------------------------------------------------------------
// Buffers, data URIs, external files
// ---------------------------------------------------------------------------

fn resolve_buffers(
    root: &[(String, Json)],
    glb_bin: Option<&[u8]>,
    limits: &GltfLimits,
    loader: &mut Option<GltfExternalLoader<'_>>,
) -> Result<Vec<Vec<u8>>, GltfError> {
    let entries = optional_array(root, "buffers", "корень")?;
    ensure_count(entries.len(), limits.max_buffers, "buffers")?;
    let mut buffers: Vec<Vec<u8>> = try_vec_capacity(entries.len(), "buffers")?;
    let mut total_bytes = 0usize;
    for (index, entry) in entries.iter().enumerate() {
        let path = format!("buffers[{index}]");
        let object = json_object(entry, &path)?;
        let declared_len = parse_buffer_length(object, &path, limits)?;
        total_bytes = total_bytes
            .checked_add(declared_len)
            .ok_or_else(|| GltfError::TooLarge("переполнение суммарного размера буферов".into()))?;
        ensure_byte_limit(
            total_bytes,
            limits.max_total_buffer_bytes,
            "суммарный размер буферов",
        )?;
        let uri = match json_field(object, "uri") {
            None => None,
            Some(value) => Some(json_string(value, &format!("{path}.uri"))?),
        };
        let data = match uri {
            Some(uri_text) if uri_text.starts_with("data:") => {
                let decoded = decode_buffer_data_uri(uri_text, limits)?;
                if decoded.len() != declared_len {
                    return Err(GltfError::InvalidGltf(format!(
                        "{path}: длина декодированного data URI {} не совпадает с byteLength {declared_len}",
                        decoded.len()
                    )));
                }
                decoded
            }
            Some(uri_text) => {
                resolve_external_buffer(uri_text, &path, declared_len, limits, loader)?
            }
            None => resolve_binary_chunk(index, declared_len, glb_bin)?,
        };
        buffers.push(data);
    }
    Ok(buffers)
}

fn parse_buffer_length(
    object: &[(String, Json)],
    path: &str,
    limits: &GltfLimits,
) -> Result<usize, GltfError> {
    let value = json_required(object, "byteLength", path)?;
    let raw = json_u64(value, &format!("{path}.byteLength"))?;
    if raw == 0 {
        return Err(GltfError::InvalidGltf(format!(
            "{path}.byteLength должен быть положительным"
        )));
    }
    let declared = usize::try_from(raw)
        .map_err(|_| GltfError::TooLarge(format!("{path}.byteLength {raw} вне диапазона")))?;
    ensure_byte_limit(declared, limits.max_buffer_bytes, "размер буфера")?;
    Ok(declared)
}

fn resolve_binary_chunk(
    index: usize,
    declared_len: usize,
    glb_bin: Option<&[u8]>,
) -> Result<Vec<u8>, GltfError> {
    if index != 0 {
        return Err(GltfError::MissingBuffer(index));
    }
    let bin = glb_bin.ok_or(GltfError::MissingBuffer(index))?;
    if declared_len > bin.len() || bin.len() - declared_len > 3 {
        return Err(GltfError::InvalidGltf(format!(
            "byteLength буфера 0 ({declared_len}) не согласован с BIN-чанком ({} байт)",
            bin.len()
        )));
    }
    let slice = bin
        .get(..declared_len)
        .ok_or_else(|| GltfError::InvalidGltf("BIN-чанк короче byteLength буфера 0".into()))?;
    let mut data = try_vec_capacity(declared_len, "BIN-чанк")?;
    data.extend_from_slice(slice);
    Ok(data)
}

fn resolve_external_buffer(
    uri_text: &str,
    path: &str,
    declared_len: usize,
    limits: &GltfLimits,
    loader: &mut Option<GltfExternalLoader<'_>>,
) -> Result<Vec<u8>, GltfError> {
    let relative = resolve_relative_uri(uri_text, limits)?;
    let callback = loader.as_mut().ok_or_else(|| GltfError::ExternalFile {
        uri: uri_text.to_owned(),
        message: "загрузка внешних буферов отключена".into(),
    })?;
    let data = match callback(&relative) {
        Ok(bytes) => bytes,
        Err(GltfError::Io(message)) => {
            return Err(GltfError::ExternalFile {
                uri: uri_text.to_owned(),
                message,
            })
        }
        Err(other) => return Err(other),
    };
    ensure_byte_limit(
        data.len(),
        limits.max_buffer_bytes,
        "размер внешнего буфера",
    )?;
    if data.len() != declared_len {
        return Err(GltfError::InvalidGltf(format!(
            "{path}: внешний буфер {relative:?} имеет длину {} вместо byteLength {declared_len}",
            data.len()
        )));
    }
    Ok(data)
}

fn decode_data_uri_payload(
    uri_text: &str,
    accept_media: &dyn Fn(&str) -> bool,
    max_bytes: usize,
    what: &'static str,
) -> Result<Vec<u8>, GltfError> {
    let rest = uri_text
        .strip_prefix("data:")
        .ok_or_else(|| GltfError::Base64("data URI должен начинаться с data:".into()))?;
    let comma = rest
        .find(',')
        .ok_or_else(|| GltfError::Base64("data URI не содержит запятой".into()))?;
    let header = rest.get(..comma).unwrap_or_default();
    let payload = rest.get(comma + 1..).unwrap_or_default();
    let mut parts = header.split(';');
    let media = parts.next().unwrap_or_default();
    if !accept_media(media) {
        return Err(GltfError::InvalidGltf(format!(
            "неподдерживаемый media type data URI {media:?}"
        )));
    }
    let mut is_base64 = false;
    for part in parts {
        if part.eq_ignore_ascii_case("base64") {
            is_base64 = true;
        } else if !part.is_empty() {
            return Err(GltfError::InvalidGltf(format!(
                "неподдерживаемый параметр data URI {part:?}"
            )));
        }
    }
    if !is_base64 {
        return Err(GltfError::Base64(
            "data URI обязан использовать base64-кодирование".into(),
        ));
    }
    if let Some(max_payload) = max_bytes
        .checked_mul(4)
        .and_then(|value| value.checked_div(3))
        .and_then(|value| value.checked_add(4))
    {
        if payload.len() > max_payload {
            return Err(GltfError::TooLarge(format!(
                "payload data URI {} байт превышает лимит ({what})",
                payload.len()
            )));
        }
    }
    let decoded =
        ogon::base64_decode(payload).map_err(|error| GltfError::Base64(format!("{error}")))?;
    ensure_byte_limit(decoded.len(), max_bytes, what)?;
    Ok(decoded)
}

fn decode_buffer_data_uri(uri_text: &str, limits: &GltfLimits) -> Result<Vec<u8>, GltfError> {
    decode_data_uri_payload(
        uri_text,
        &|media| {
            media.is_empty()
                || media.eq_ignore_ascii_case("application/octet-stream")
                || media.eq_ignore_ascii_case("application/gltf-buffer")
        },
        limits.max_buffer_bytes,
        "размер data URI буфера",
    )
}

fn is_supported_image_media(media: &str) -> bool {
    media.eq_ignore_ascii_case(DATA_URI_MEDIA_IMAGE_PNG)
        || media.eq_ignore_ascii_case(DATA_URI_MEDIA_IMAGE_BMP)
        || media.eq_ignore_ascii_case(DATA_URI_MEDIA_IMAGE_BMP_SHORT)
        || media.eq_ignore_ascii_case(DATA_URI_MEDIA_IMAGE_TGA)
        || media.eq_ignore_ascii_case(DATA_URI_MEDIA_IMAGE_TGA_SHORT)
}

fn resolve_relative_uri(uri_text: &str, limits: &GltfLimits) -> Result<String, GltfError> {
    if uri_text.is_empty() {
        return Err(GltfError::InvalidGltf("пустой URI буфера".into()));
    }
    if uri_text.len() > limits.max_uri_len {
        return Err(GltfError::LimitExceeded {
            what: "buffer uri length",
            value: uri_text.len(),
            limit: limits.max_uri_len,
        });
    }
    let decoded = percent_decode(uri_text)?;
    if decoded.starts_with('/') || decoded.contains('\\') {
        return Err(GltfError::PathEscape(uri_text.to_owned()));
    }
    let mut segments: Vec<&str> = Vec::new();
    for segment in decoded.split('/') {
        if segment.is_empty() || segment == "." || segment == ".." {
            return Err(GltfError::PathEscape(uri_text.to_owned()));
        }
        if segment.contains(':') || segment.contains('\0') || segment.chars().any(char::is_control)
        {
            return Err(GltfError::PathEscape(uri_text.to_owned()));
        }
        segments.push(segment);
    }
    if segments.is_empty() {
        return Err(GltfError::InvalidGltf("пустой URI буфера".into()));
    }
    Ok(segments.join("/"))
}

fn percent_decode(uri_text: &str) -> Result<String, GltfError> {
    let bytes = uri_text.as_bytes();
    let mut decoded = Vec::new();
    decoded
        .try_reserve_exact(bytes.len())
        .map_err(|_| GltfError::TooLarge("недостаточно памяти для URI".into()))?;
    let mut index = 0usize;
    while index < bytes.len() {
        let byte = *bytes
            .get(index)
            .ok_or_else(|| GltfError::InvalidGltf("переполнение при декодировании URI".into()))?;
        if byte == b'%' {
            let high = bytes
                .get(index + 1)
                .copied()
                .and_then(hex_value)
                .ok_or_else(|| {
                    GltfError::InvalidGltf(format!("некорректный percent-URI {uri_text:?}"))
                })?;
            let low = bytes
                .get(index + 2)
                .copied()
                .and_then(hex_value)
                .ok_or_else(|| {
                    GltfError::InvalidGltf(format!("некорректный percent-URI {uri_text:?}"))
                })?;
            decoded.push((high << 4) | low);
            index += 3;
        } else {
            decoded.push(byte);
            index += 1;
        }
    }
    String::from_utf8(decoded)
        .map_err(|_| GltfError::InvalidGltf(format!("URI не является UTF-8: {uri_text:?}")))
}

fn hex_value(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn join_relative_path(base_dir: &Path, relative: &str) -> PathBuf {
    let mut path = base_dir.to_path_buf();
    for segment in relative.split('/') {
        path.push(segment);
    }
    path
}

fn read_bounded_file(path: &Path, limit: usize) -> Result<Vec<u8>, GltfError> {
    let metadata = std::fs::metadata(path).map_err(|error| {
        GltfError::Io(format!("не удалось открыть {}: {error}", path.display()))
    })?;
    if !metadata.is_file() {
        return Err(GltfError::Io(format!(
            "путь не является файлом: {}",
            path.display()
        )));
    }
    let len = usize::try_from(metadata.len()).map_err(|_| {
        GltfError::TooLarge(format!("размер файла {} вне диапазона", path.display()))
    })?;
    ensure_byte_limit(len, limit, "размер файла")?;
    let file = File::open(path).map_err(|error| {
        GltfError::Io(format!("не удалось открыть {}: {error}", path.display()))
    })?;
    let mut bytes: Vec<u8> = try_vec_capacity(len, "файл")?;
    let read_limit = u64::try_from(limit).unwrap_or(u64::MAX).saturating_add(1);
    file.take(read_limit)
        .read_to_end(&mut bytes)
        .map_err(|error| {
            GltfError::Io(format!("не удалось прочитать {}: {error}", path.display()))
        })?;
    ensure_byte_limit(bytes.len(), limit, "размер файла")?;
    Ok(bytes)
}

// ---------------------------------------------------------------------------
// Buffer views and accessors
// ---------------------------------------------------------------------------

fn parse_buffer_views(
    root: &[(String, Json)],
    buffers: &[Vec<u8>],
    limits: &GltfLimits,
) -> Result<Vec<BufferViewInfo>, GltfError> {
    let entries = optional_array(root, "bufferViews", "корень")?;
    ensure_count(entries.len(), limits.max_buffer_views, "bufferViews")?;
    let mut views = try_vec_capacity(entries.len(), "bufferViews")?;
    for (index, entry) in entries.iter().enumerate() {
        let path = format!("bufferViews[{index}]");
        let object = json_object(entry, &path)?;
        let buffer_raw = json_u64(
            json_required(object, "buffer", &path)?,
            &format!("{path}.buffer"),
        )?;
        let buffer = usize::try_from(buffer_raw)
            .map_err(|_| GltfError::InvalidGltf(format!("{path}.buffer вне диапазона")))?;
        let buffer_len = buffers.get(buffer).map(Vec::len).ok_or_else(|| {
            GltfError::InvalidGltf(format!(
                "{path}.buffer {buffer} вне диапазона буферов {}",
                buffers.len()
            ))
        })?;
        let byte_offset = optional_usize(object, "byteOffset", &path)?;
        let byte_length = json_u64(
            json_required(object, "byteLength", &path)?,
            &format!("{path}.byteLength"),
        )
        .and_then(|raw| {
            usize::try_from(raw)
                .map_err(|_| GltfError::InvalidGltf(format!("{path}.byteLength вне диапазона")))
        })?;
        if byte_length == 0 {
            return Err(GltfError::InvalidGltf(format!(
                "{path}.byteLength должен быть положительным"
            )));
        }
        let end = byte_offset.checked_add(byte_length).ok_or_else(|| {
            GltfError::BufferOutOfBounds(format!("{path}: переполнение диапазона"))
        })?;
        if end > buffer_len {
            return Err(GltfError::BufferOutOfBounds(format!(
                "{path}: конец диапазона {end} превышает длину буфера {buffer_len}"
            )));
        }
        let byte_stride = match json_field(object, "byteStride") {
            None => None,
            Some(value) => {
                let stride = json_u64(value, &format!("{path}.byteStride"))?;
                if !(4..=252).contains(&stride) || stride % 4 != 0 {
                    return Err(GltfError::InvalidGltf(format!(
                        "{path}.byteStride {stride} должен быть кратен 4 в диапазоне 4..=252"
                    )));
                }
                Some(stride as usize)
            }
        };
        if let Some(target_value) = json_field(object, "target") {
            let target = json_u64(target_value, &format!("{path}.target"))?;
            if target != TARGET_ARRAY_BUFFER && target != TARGET_ELEMENT_ARRAY_BUFFER {
                return Err(GltfError::InvalidGltf(format!(
                    "{path}.target {target} не поддерживается"
                )));
            }
        }
        views.push(BufferViewInfo {
            buffer,
            byte_offset,
            byte_length,
            byte_stride,
        });
    }
    Ok(views)
}

fn parse_accessors(
    root: &[(String, Json)],
    views: &[BufferViewInfo],
    limits: &GltfLimits,
) -> Result<Vec<AccessorInfo>, GltfError> {
    let entries = optional_array(root, "accessors", "корень")?;
    ensure_count(entries.len(), limits.max_accessors, "accessors")?;
    let mut accessors = try_vec_capacity(entries.len(), "accessors")?;
    for (index, entry) in entries.iter().enumerate() {
        accessors.push(parse_accessor(entry, index, views, limits)?);
    }
    Ok(accessors)
}

fn parse_accessor(
    value: &Json,
    index: usize,
    views: &[BufferViewInfo],
    limits: &GltfLimits,
) -> Result<AccessorInfo, GltfError> {
    let path = format!("accessors[{index}]");
    let object = json_object(value, &path)?;
    let component_raw = json_u64(
        json_required(object, "componentType", &path)?,
        &format!("{path}.componentType"),
    )?;
    let component_code = u32::try_from(component_raw)
        .map_err(|_| GltfError::InvalidGltf(format!("{path}.componentType вне диапазона")))?;
    let component = ComponentKind::from_code(component_code)?;
    let shape_name = json_string(
        json_required(object, "type", &path)?,
        &format!("{path}.type"),
    )?;
    let shape = AccessorShape::parse(shape_name)?;
    let count_raw = json_u64(
        json_required(object, "count", &path)?,
        &format!("{path}.count"),
    )?;
    let count = usize::try_from(count_raw)
        .map_err(|_| GltfError::InvalidAccessor(format!("{path}.count вне диапазона")))?;
    if count == 0 {
        return Err(GltfError::InvalidAccessor(format!(
            "{path}.count должен быть положительным"
        )));
    }
    ensure_count(count, limits.max_accessor_count, "accessor count")?;
    let normalized = match json_field(object, "normalized") {
        None => false,
        Some(value) => json_bool(value, &format!("{path}.normalized"))?,
    };
    if normalized && component == ComponentKind::Float {
        return Err(GltfError::InvalidAccessor(format!(
            "{path}: FLOAT-аксессор не может быть normalized"
        )));
    }
    validate_accessor_min_max(object, shape, &path)?;
    let byte_offset = optional_usize(object, "byteOffset", &path)?;
    let buffer_view = match json_field(object, "bufferView") {
        None => None,
        Some(value) => {
            let raw = json_u64(value, &format!("{path}.bufferView"))?;
            let view_index = usize::try_from(raw).map_err(|_| {
                GltfError::AccessorOutOfBounds(format!("{path}.bufferView вне диапазона"))
            })?;
            let view = views.get(view_index).ok_or_else(|| {
                GltfError::AccessorOutOfBounds(format!(
                    "{path}.bufferView {view_index} вне диапазона {}",
                    views.len()
                ))
            })?;
            validate_accessor_bounds(view, component, shape, count, byte_offset, &path)?;
            Some(view_index)
        }
    };
    let sparse = match json_field(object, "sparse") {
        None => None,
        Some(value) => Some(parse_accessor_sparse(
            value, index, component, shape, count, views,
        )?),
    };
    Ok(AccessorInfo {
        buffer_view,
        byte_offset,
        component,
        shape,
        count,
        normalized,
        sparse,
    })
}

fn parse_accessor_sparse(
    value: &Json,
    accessor_index: usize,
    component: ComponentKind,
    shape: AccessorShape,
    accessor_count: usize,
    views: &[BufferViewInfo],
) -> Result<SparseAccessorInfo, GltfError> {
    let path = format!("accessors[{accessor_index}].sparse");
    let object = json_object(value, &path)?;
    let count_value = json_field(object, "count").ok_or_else(|| {
        GltfError::InvalidAccessor(format!("{path}: отсутствует обязательное поле count"))
    })?;
    let count_raw = json_u64(count_value, &format!("{path}.count"))?;
    let count = usize::try_from(count_raw)
        .map_err(|_| GltfError::InvalidAccessor(format!("{path}.count вне диапазона")))?;
    if count == 0 {
        return Err(GltfError::InvalidAccessor(format!(
            "{path}.count должен быть положительным"
        )));
    }
    if count > accessor_count {
        return Err(GltfError::InvalidAccessor(format!(
            "{path}.count {count} превышает count аксессора {accessor_count}"
        )));
    }
    let indices_path = format!("{path}.indices");
    let indices_value = json_field(object, "indices").ok_or_else(|| {
        GltfError::InvalidAccessor(format!("{path}: отсутствует обязательное поле indices"))
    })?;
    let indices_object = json_object(indices_value, &indices_path)?;
    let indices_view =
        parse_sparse_view_index(indices_object, &indices_path, views, "sparse indices")?;
    let indices_byte_offset = optional_usize(indices_object, "byteOffset", &indices_path)?;
    let indices_component_raw = json_u64(
        json_required(indices_object, "componentType", &indices_path)?,
        &format!("{indices_path}.componentType"),
    )?;
    let indices_code = u32::try_from(indices_component_raw).map_err(|_| {
        GltfError::InvalidAccessor(format!("{indices_path}.componentType вне диапазона"))
    })?;
    let indices_component = ComponentKind::from_code(indices_code)?;
    if !matches!(
        indices_component,
        ComponentKind::UnsignedByte | ComponentKind::UnsignedShort | ComponentKind::UnsignedInt
    ) {
        return Err(GltfError::InvalidAccessor(format!(
            "{indices_path}.componentType {indices_code} должен быть UNSIGNED_BYTE, UNSIGNED_SHORT или UNSIGNED_INT"
        )));
    }
    let indices_view_info = views.get(indices_view).ok_or_else(|| {
        GltfError::AccessorOutOfBounds(format!(
            "{indices_path}.bufferView {indices_view} вне диапазона {}",
            views.len()
        ))
    })?;
    validate_sparse_bounds(
        indices_view_info,
        indices_byte_offset,
        indices_component.size(),
        count,
        indices_component.size(),
        &indices_path,
        "sparse indices",
    )?;

    let values_path = format!("{path}.values");
    let values_value = json_field(object, "values").ok_or_else(|| {
        GltfError::InvalidAccessor(format!("{path}: отсутствует обязательное поле values"))
    })?;
    let values_object = json_object(values_value, &values_path)?;
    let values_view = parse_sparse_view_index(values_object, &values_path, views, "sparse values")?;
    let values_byte_offset = optional_usize(values_object, "byteOffset", &values_path)?;
    let values_view_info = views.get(values_view).ok_or_else(|| {
        GltfError::AccessorOutOfBounds(format!(
            "{values_path}.bufferView {values_view} вне диапазона {}",
            views.len()
        ))
    })?;
    let component_size = component.size();
    let element_size = component_size
        .checked_mul(shape.components())
        .ok_or_else(|| {
            GltfError::InvalidAccessor(format!("{values_path}: переполнение размера элемента"))
        })?;
    validate_sparse_bounds(
        values_view_info,
        values_byte_offset,
        element_size,
        count,
        component_size,
        &values_path,
        "sparse values",
    )?;
    Ok(SparseAccessorInfo {
        count,
        indices_view,
        indices_byte_offset,
        indices_component,
        values_view,
        values_byte_offset,
    })
}

fn parse_sparse_view_index(
    object: &[(String, Json)],
    path: &str,
    views: &[BufferViewInfo],
    what: &'static str,
) -> Result<usize, GltfError> {
    let raw = json_u64(
        json_required(object, "bufferView", path)?,
        &format!("{path}.bufferView"),
    )?;
    let view_index = usize::try_from(raw)
        .map_err(|_| GltfError::AccessorOutOfBounds(format!("{path}.bufferView вне диапазона")))?;
    let view = views.get(view_index).ok_or_else(|| {
        GltfError::AccessorOutOfBounds(format!(
            "{path}.bufferView {view_index} вне диапазона {}",
            views.len()
        ))
    })?;
    if view.byte_stride.is_some() {
        return Err(GltfError::InvalidAccessor(format!(
            "{path}: bufferView {view_index} для {what} не должен задавать byteStride"
        )));
    }
    Ok(view_index)
}

fn validate_sparse_bounds(
    view: &BufferViewInfo,
    byte_offset: usize,
    element_size: usize,
    count: usize,
    component_size: usize,
    path: &str,
    what: &'static str,
) -> Result<(), GltfError> {
    if byte_offset % component_size != 0 {
        return Err(GltfError::InvalidAccessor(format!(
            "{path}: byteOffset {byte_offset} не выровнен по размеру компонента {component_size} ({what})"
        )));
    }
    let absolute = view.byte_offset.checked_add(byte_offset).ok_or_else(|| {
        GltfError::AccessorOutOfBounds(format!("{path}: переполнение смещения ({what})"))
    })?;
    if absolute % component_size != 0 {
        return Err(GltfError::InvalidAccessor(format!(
            "{path}: смещение {absolute} в буфере не выровнено по размеру компонента {component_size} ({what})"
        )));
    }
    let span = count.checked_mul(element_size).ok_or_else(|| {
        GltfError::AccessorOutOfBounds(format!("{path}: переполнение диапазона ({what})"))
    })?;
    let end = byte_offset.checked_add(span).ok_or_else(|| {
        GltfError::AccessorOutOfBounds(format!("{path}: переполнение диапазона ({what})"))
    })?;
    if end > view.byte_length {
        return Err(GltfError::AccessorOutOfBounds(format!(
            "{path}: диапазон {end} превышает byteLength bufferView {} ({what})",
            view.byte_length
        )));
    }
    Ok(())
}

fn validate_accessor_min_max(
    object: &[(String, Json)],
    shape: AccessorShape,
    path: &str,
) -> Result<(), GltfError> {
    for key in ["min", "max"] {
        if let Some(value) = json_field(object, key) {
            let values = value
                .as_array()
                .ok_or_else(|| GltfError::InvalidGltf(format!("{path}.{key}: ожидается массив")))?;
            if values.len() != shape.components() {
                return Err(GltfError::InvalidGltf(format!(
                    "{path}.{key}: длина {} не совпадает с числом компонент {}",
                    values.len(),
                    shape.components()
                )));
            }
            for (position, item) in values.iter().enumerate() {
                match item {
                    Json::Number(number) if number.is_finite() => {}
                    _ => {
                        return Err(GltfError::InvalidGltf(format!(
                            "{path}.{key}[{position}]: ожидается конечное число"
                        )))
                    }
                }
            }
        }
    }
    Ok(())
}

fn validate_accessor_bounds(
    view: &BufferViewInfo,
    component: ComponentKind,
    shape: AccessorShape,
    count: usize,
    byte_offset: usize,
    path: &str,
) -> Result<(), GltfError> {
    let component_size = component.size();
    let element_size = component_size
        .checked_mul(shape.components())
        .ok_or_else(|| {
            GltfError::InvalidAccessor(format!("{path}: переполнение размера элемента"))
        })?;
    let stride = view.byte_stride.unwrap_or(element_size);
    if stride < element_size {
        return Err(GltfError::InvalidAccessor(format!(
            "{path}: byteStride {stride} меньше размера элемента {element_size}"
        )));
    }
    if byte_offset % component_size != 0 {
        return Err(GltfError::InvalidAccessor(format!(
            "{path}: byteOffset {byte_offset} не выровнен по размеру компонента {component_size}"
        )));
    }
    let absolute = view
        .byte_offset
        .checked_add(byte_offset)
        .ok_or_else(|| GltfError::AccessorOutOfBounds(format!("{path}: переполнение смещения")))?;
    if absolute % component_size != 0 {
        return Err(GltfError::InvalidAccessor(format!(
            "{path}: смещение {absolute} в буфере не выровнено по размеру компонента {component_size}"
        )));
    }
    let span = count
        .checked_sub(1)
        .and_then(|value| value.checked_mul(stride))
        .and_then(|value| value.checked_add(element_size))
        .ok_or_else(|| {
            GltfError::AccessorOutOfBounds(format!("{path}: переполнение диапазона аксессора"))
        })?;
    let end = byte_offset.checked_add(span).ok_or_else(|| {
        GltfError::AccessorOutOfBounds(format!("{path}: переполнение диапазона аксессора"))
    })?;
    if end > view.byte_length {
        return Err(GltfError::AccessorOutOfBounds(format!(
            "{path}: диапазон {end} превышает byteLength bufferView {}",
            view.byte_length
        )));
    }
    Ok(())
}

impl GltfContext<'_> {
    fn accessor(&self, index: usize) -> Result<&AccessorInfo, GltfError> {
        self.accessors.get(index).ok_or_else(|| {
            GltfError::AccessorOutOfBounds(format!(
                "accessor {index} вне диапазона {}",
                self.accessors.len()
            ))
        })
    }

    fn element_layout(
        &self,
        accessor_index: usize,
        expected_shape: AccessorShape,
    ) -> Result<(&AccessorInfo, AccessorLayout<'_>), GltfError> {
        let accessor = self.accessor(accessor_index)?;
        if accessor.shape != expected_shape {
            return Err(GltfError::InvalidAccessor(format!(
                "accessor {accessor_index}: ожидается форма {expected_shape:?}, получена {:?}",
                accessor.shape
            )));
        }
        let element_size = accessor
            .component
            .size()
            .checked_mul(expected_shape.components())
            .ok_or_else(|| {
                GltfError::InvalidAccessor(format!(
                    "accessor {accessor_index}: переполнение размера элемента"
                ))
            })?;
        let Some(view_index) = accessor.buffer_view else {
            return Ok((accessor, None));
        };
        let view = self.views.get(view_index).ok_or_else(|| {
            GltfError::AccessorOutOfBounds(format!(
                "accessor {accessor_index}: bufferView {view_index} вне диапазона"
            ))
        })?;
        let buffer = self.buffers.get(view.buffer).ok_or_else(|| {
            GltfError::BufferOutOfBounds(format!(
                "bufferView {view_index}: буфер {} вне диапазона",
                view.buffer
            ))
        })?;
        let stride = view.byte_stride.unwrap_or(element_size);
        let base = view
            .byte_offset
            .checked_add(accessor.byte_offset)
            .ok_or_else(|| {
                GltfError::AccessorOutOfBounds(format!(
                    "accessor {accessor_index}: переполнение смещения"
                ))
            })?;
        Ok((accessor, Some((buffer.as_slice(), base, stride))))
    }

    fn read_floats(
        &self,
        accessor_index: usize,
        shape: AccessorShape,
    ) -> Result<Vec<f32>, GltfError> {
        let (accessor, layout) = self.element_layout(accessor_index, shape)?;
        let components = shape.components();
        let total = accessor.count.checked_mul(components).ok_or_else(|| {
            GltfError::TooLarge(format!(
                "accessor {accessor_index}: переполнение числа элементов"
            ))
        })?;
        let mut output = try_vec_capacity(total, "значения аксессора")?;
        match layout {
            None => output.resize(total, 0.0),
            Some((buffer, base, stride)) => {
                let component_size = accessor.component.size();
                for element in 0..accessor.count {
                    let element_base = element_offset(base, element, stride, accessor_index)?;
                    for component_index in 0..components {
                        let component_offset = element_base
                            .checked_add(component_index.checked_mul(component_size).ok_or_else(
                                || {
                                    GltfError::AccessorOutOfBounds(format!(
                                        "accessor {accessor_index}: переполнение смещения компоненты"
                                    ))
                                },
                            )?)
                            .ok_or_else(|| {
                                GltfError::AccessorOutOfBounds(format!(
                                    "accessor {accessor_index}: переполнение смещения"
                                ))
                            })?;
                        output.push(read_float_component(
                            buffer,
                            component_offset,
                            accessor.component,
                            accessor.normalized,
                            accessor_index,
                        )?);
                    }
                }
            }
        }
        if let Some(sparse) = accessor.sparse {
            self.apply_sparse_floats(accessor_index, accessor, sparse, &mut output)?;
        }
        Ok(output)
    }

    fn apply_sparse_floats(
        &self,
        accessor_index: usize,
        accessor: &AccessorInfo,
        sparse: SparseAccessorInfo,
        output: &mut [f32],
    ) -> Result<(), GltfError> {
        let components = accessor.shape.components();
        let component_size = accessor.component.size();
        let element_size = component_size.checked_mul(components).ok_or_else(|| {
            GltfError::InvalidAccessor(format!(
                "accessor {accessor_index}: переполнение размера sparse-элемента"
            ))
        })?;
        let indices = self.read_sparse_indices(accessor_index, accessor.count, sparse)?;
        let view = self.views.get(sparse.values_view).ok_or_else(|| {
            GltfError::AccessorOutOfBounds(format!(
                "accessor {accessor_index}: sparse values bufferView {} вне диапазона",
                sparse.values_view
            ))
        })?;
        let buffer = self.buffers.get(view.buffer).ok_or_else(|| {
            GltfError::BufferOutOfBounds(format!(
                "accessor {accessor_index}: буфер {} sparse values вне диапазона",
                view.buffer
            ))
        })?;
        let base = view
            .byte_offset
            .checked_add(sparse.values_byte_offset)
            .ok_or_else(|| {
                GltfError::AccessorOutOfBounds(format!(
                    "accessor {accessor_index}: переполнение смещения sparse values"
                ))
            })?;
        for (slot, &element) in indices.iter().enumerate() {
            let element_base = slot
                .checked_mul(element_size)
                .and_then(|delta| base.checked_add(delta))
                .ok_or_else(|| {
                    GltfError::AccessorOutOfBounds(format!(
                        "accessor {accessor_index}: переполнение смещения sparse values"
                    ))
                })?;
            for component_index in 0..components {
                let component_offset = component_index
                    .checked_mul(component_size)
                    .and_then(|delta| element_base.checked_add(delta))
                    .ok_or_else(|| {
                        GltfError::AccessorOutOfBounds(format!(
                            "accessor {accessor_index}: переполнение смещения sparse values"
                        ))
                    })?;
                let value = read_float_component(
                    buffer,
                    component_offset,
                    accessor.component,
                    accessor.normalized,
                    accessor_index,
                )?;
                let output_offset = element
                    .checked_mul(components)
                    .and_then(|value| value.checked_add(component_index))
                    .and_then(|offset| output.get_mut(offset))
                    .ok_or_else(|| {
                        GltfError::AccessorOutOfBounds(format!(
                            "accessor {accessor_index}: sparse индекс {element} вне диапазона"
                        ))
                    })?;
                *output_offset = value;
            }
        }
        Ok(())
    }

    fn read_sparse_indices(
        &self,
        accessor_index: usize,
        accessor_count: usize,
        sparse: SparseAccessorInfo,
    ) -> Result<Vec<usize>, GltfError> {
        let view = self.views.get(sparse.indices_view).ok_or_else(|| {
            GltfError::AccessorOutOfBounds(format!(
                "accessor {accessor_index}: sparse indices bufferView {} вне диапазона",
                sparse.indices_view
            ))
        })?;
        let buffer = self.buffers.get(view.buffer).ok_or_else(|| {
            GltfError::BufferOutOfBounds(format!(
                "accessor {accessor_index}: буфер {} sparse indices вне диапазона",
                view.buffer
            ))
        })?;
        let base = view
            .byte_offset
            .checked_add(sparse.indices_byte_offset)
            .ok_or_else(|| {
                GltfError::AccessorOutOfBounds(format!(
                    "accessor {accessor_index}: переполнение смещения sparse indices"
                ))
            })?;
        let component_size = sparse.indices_component.size();
        let mut indices = try_vec_capacity(sparse.count, "sparse indices")?;
        let mut previous: Option<u32> = None;
        for slot in 0..sparse.count {
            let offset = slot
                .checked_mul(component_size)
                .and_then(|delta| base.checked_add(delta))
                .ok_or_else(|| {
                    GltfError::AccessorOutOfBounds(format!(
                        "accessor {accessor_index}: переполнение смещения sparse indices"
                    ))
                })?;
            let raw =
                read_unsigned_component(buffer, offset, sparse.indices_component, accessor_index)?;
            if let Some(previous) = previous {
                if raw <= previous {
                    return Err(GltfError::InvalidAccessor(format!(
                        "accessor {accessor_index}: sparse индексы должны строго возрастать (позиция {slot}: {raw} после {previous})"
                    )));
                }
            }
            previous = Some(raw);
            let element = usize::try_from(raw).map_err(|_| {
                GltfError::AccessorOutOfBounds(format!(
                    "accessor {accessor_index}: sparse индекс {raw} вне диапазона"
                ))
            })?;
            if element >= accessor_count {
                return Err(GltfError::AccessorOutOfBounds(format!(
                    "accessor {accessor_index}: sparse индекс {raw} в позиции {slot} вне диапазона {accessor_count}"
                )));
            }
            indices.push(element);
        }
        Ok(indices)
    }

    fn read_indices(&self, accessor_index: usize) -> Result<Vec<u32>, GltfError> {
        let (accessor, layout) = self.element_layout(accessor_index, AccessorShape::Scalar)?;
        if accessor.normalized {
            return Err(GltfError::InvalidAccessor(format!(
                "accessor {accessor_index}: индексы не могут быть normalized"
            )));
        }
        if !matches!(
            accessor.component,
            ComponentKind::UnsignedByte | ComponentKind::UnsignedShort | ComponentKind::UnsignedInt
        ) {
            return Err(GltfError::InvalidAccessor(format!(
                "accessor {accessor_index}: тип компонента индексов {:?} не поддерживается",
                accessor.component
            )));
        }
        let mut output = try_vec_capacity(accessor.count, "индексы аксессора")?;
        match layout {
            None => output.resize(accessor.count, 0),
            Some((buffer, base, stride)) => {
                for element in 0..accessor.count {
                    let offset = element_offset(base, element, stride, accessor_index)?;
                    output.push(read_unsigned_component(
                        buffer,
                        offset,
                        accessor.component,
                        accessor_index,
                    )?);
                }
            }
        }
        if let Some(sparse) = accessor.sparse {
            self.apply_sparse_indices(accessor_index, accessor, sparse, &mut output)?;
        }
        Ok(output)
    }

    fn apply_sparse_indices(
        &self,
        accessor_index: usize,
        accessor: &AccessorInfo,
        sparse: SparseAccessorInfo,
        output: &mut [u32],
    ) -> Result<(), GltfError> {
        if !matches!(
            accessor.component,
            ComponentKind::UnsignedByte | ComponentKind::UnsignedShort | ComponentKind::UnsignedInt
        ) {
            return Err(GltfError::InvalidAccessor(format!(
                "accessor {accessor_index}: sparse-значения индексов имеют недопустимый компонент {:?}",
                accessor.component
            )));
        }
        let indices = self.read_sparse_indices(accessor_index, accessor.count, sparse)?;
        let view = self.views.get(sparse.values_view).ok_or_else(|| {
            GltfError::AccessorOutOfBounds(format!(
                "accessor {accessor_index}: sparse values bufferView {} вне диапазона",
                sparse.values_view
            ))
        })?;
        let buffer = self.buffers.get(view.buffer).ok_or_else(|| {
            GltfError::BufferOutOfBounds(format!(
                "accessor {accessor_index}: буфер {} sparse values вне диапазона",
                view.buffer
            ))
        })?;
        let base = view
            .byte_offset
            .checked_add(sparse.values_byte_offset)
            .ok_or_else(|| {
                GltfError::AccessorOutOfBounds(format!(
                    "accessor {accessor_index}: переполнение смещения sparse values"
                ))
            })?;
        let component_size = accessor.component.size();
        for (slot, &element) in indices.iter().enumerate() {
            let offset = slot
                .checked_mul(component_size)
                .and_then(|delta| base.checked_add(delta))
                .ok_or_else(|| {
                    GltfError::AccessorOutOfBounds(format!(
                        "accessor {accessor_index}: переполнение смещения sparse values"
                    ))
                })?;
            let value =
                read_unsigned_component(buffer, offset, accessor.component, accessor_index)?;
            let slot = output.get_mut(element).ok_or_else(|| {
                GltfError::AccessorOutOfBounds(format!(
                    "accessor {accessor_index}: sparse индекс {element} вне диапазона"
                ))
            })?;
            *slot = value;
        }
        Ok(())
    }
}

fn element_offset(
    base: usize,
    element: usize,
    stride: usize,
    accessor_index: usize,
) -> Result<usize, GltfError> {
    element
        .checked_mul(stride)
        .and_then(|delta| base.checked_add(delta))
        .ok_or_else(|| {
            GltfError::AccessorOutOfBounds(format!(
                "accessor {accessor_index}: переполнение смещения элемента"
            ))
        })
}

fn read_component_slice(
    buffer: &[u8],
    offset: usize,
    size: usize,
    accessor_index: usize,
) -> Result<&[u8], GltfError> {
    let end = offset.checked_add(size).ok_or_else(|| {
        GltfError::AccessorOutOfBounds(format!(
            "accessor {accessor_index}: переполнение смещения чтения"
        ))
    })?;
    buffer.get(offset..end).ok_or_else(|| {
        GltfError::AccessorOutOfBounds(format!(
            "accessor {accessor_index}: чтение по смещению {offset} выходит за границу буфера"
        ))
    })
}

fn read_float_component(
    buffer: &[u8],
    offset: usize,
    component: ComponentKind,
    normalized: bool,
    accessor_index: usize,
) -> Result<f32, GltfError> {
    let slice = read_component_slice(buffer, offset, component.size(), accessor_index)?;
    match component {
        ComponentKind::Float => {
            let array: [u8; 4] = slice.try_into().map_err(|_| {
                GltfError::AccessorOutOfBounds(format!(
                    "accessor {accessor_index}: усечённое FLOAT-значение"
                ))
            })?;
            let value = f32::from_le_bytes(array);
            if !value.is_finite() {
                return Err(GltfError::NonFinite(format!(
                    "accessor {accessor_index}: NaN/Inf по смещению {offset}"
                )));
            }
            Ok(value)
        }
        ComponentKind::Byte => {
            let byte = slice.first().copied().ok_or_else(|| {
                GltfError::AccessorOutOfBounds(format!(
                    "accessor {accessor_index}: пустое BYTE-значение"
                ))
            })?;
            let raw = f32::from(byte as i8);
            Ok(if normalized {
                (raw / 127.0).max(-1.0)
            } else {
                raw
            })
        }
        ComponentKind::UnsignedByte => {
            let byte = slice.first().copied().ok_or_else(|| {
                GltfError::AccessorOutOfBounds(format!(
                    "accessor {accessor_index}: пустое UNSIGNED_BYTE-значение"
                ))
            })?;
            let raw = f32::from(byte);
            Ok(if normalized { raw / 255.0 } else { raw })
        }
        ComponentKind::Short => {
            let array: [u8; 2] = slice.try_into().map_err(|_| {
                GltfError::AccessorOutOfBounds(format!(
                    "accessor {accessor_index}: усечённое SHORT-значение"
                ))
            })?;
            let raw = f32::from(i16::from_le_bytes(array));
            Ok(if normalized {
                (raw / 32_767.0).max(-1.0)
            } else {
                raw
            })
        }
        ComponentKind::UnsignedShort => {
            let array: [u8; 2] = slice.try_into().map_err(|_| {
                GltfError::AccessorOutOfBounds(format!(
                    "accessor {accessor_index}: усечённое UNSIGNED_SHORT-значение"
                ))
            })?;
            let raw = f32::from(u16::from_le_bytes(array));
            Ok(if normalized { raw / 65_535.0 } else { raw })
        }
        ComponentKind::UnsignedInt => {
            let array: [u8; 4] = slice.try_into().map_err(|_| {
                GltfError::AccessorOutOfBounds(format!(
                    "accessor {accessor_index}: усечённое UNSIGNED_INT-значение"
                ))
            })?;
            let raw = u32::from_le_bytes(array);
            let value = raw as f32;
            Ok(if normalized {
                value / 4_294_967_295.0
            } else {
                value
            })
        }
    }
}

fn read_unsigned_component(
    buffer: &[u8],
    offset: usize,
    component: ComponentKind,
    accessor_index: usize,
) -> Result<u32, GltfError> {
    let slice = read_component_slice(buffer, offset, component.size(), accessor_index)?;
    match component {
        ComponentKind::UnsignedByte => slice.first().copied().map(u32::from).ok_or_else(|| {
            GltfError::AccessorOutOfBounds(format!(
                "accessor {accessor_index}: пустое UNSIGNED_BYTE-значение"
            ))
        }),
        ComponentKind::UnsignedShort => {
            let array: [u8; 2] = slice.try_into().map_err(|_| {
                GltfError::AccessorOutOfBounds(format!(
                    "accessor {accessor_index}: усечённое UNSIGNED_SHORT-значение"
                ))
            })?;
            Ok(u32::from(u16::from_le_bytes(array)))
        }
        ComponentKind::UnsignedInt => {
            let array: [u8; 4] = slice.try_into().map_err(|_| {
                GltfError::AccessorOutOfBounds(format!(
                    "accessor {accessor_index}: усечённое UNSIGNED_INT-значение"
                ))
            })?;
            Ok(u32::from_le_bytes(array))
        }
        other => Err(GltfError::InvalidAccessor(format!(
            "accessor {accessor_index}: компонент {other:?} не может быть индексом"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Samplers, images, textures
// ---------------------------------------------------------------------------

fn parse_samplers(
    root: &[(String, Json)],
    limits: &GltfLimits,
) -> Result<Vec<GltfSampler>, GltfError> {
    let entries = optional_array(root, "samplers", "корень")?;
    ensure_count(entries.len(), limits.max_samplers, "samplers")?;
    let mut samplers = try_vec_capacity(entries.len(), "samplers")?;
    for (index, entry) in entries.iter().enumerate() {
        let path = format!("samplers[{index}]");
        let object = json_object(entry, &path)?;
        let mag_filter = match json_field(object, "magFilter") {
            None => None,
            Some(value) => {
                let code = parse_u32_value(value, &format!("{path}.magFilter"))?;
                if code != FILTER_NEAREST && code != FILTER_LINEAR {
                    return Err(GltfError::InvalidGltf(format!(
                        "{path}.magFilter {code} не поддерживается"
                    )));
                }
                Some(code)
            }
        };
        let min_filter = match json_field(object, "minFilter") {
            None => None,
            Some(value) => {
                let code = parse_u32_value(value, &format!("{path}.minFilter"))?;
                if !matches!(
                    code,
                    FILTER_NEAREST
                        | FILTER_LINEAR
                        | FILTER_NEAREST_MIPMAP_NEAREST
                        | FILTER_LINEAR_MIPMAP_NEAREST
                        | FILTER_NEAREST_MIPMAP_LINEAR
                        | FILTER_LINEAR_MIPMAP_LINEAR
                ) {
                    return Err(GltfError::InvalidGltf(format!(
                        "{path}.minFilter {code} не поддерживается"
                    )));
                }
                Some(code)
            }
        };
        let mut sampler = GltfSampler {
            mag_filter,
            min_filter,
            ..GltfSampler::default()
        };
        for (key, slot) in [
            ("wrapS", &mut sampler.wrap_s),
            ("wrapT", &mut sampler.wrap_t),
        ] {
            if let Some(value) = json_field(object, key) {
                let code = parse_u32_value(value, &format!("{path}.{key}"))?;
                if !matches!(
                    code,
                    WRAP_REPEAT | WRAP_CLAMP_TO_EDGE | WRAP_MIRRORED_REPEAT
                ) {
                    return Err(GltfError::InvalidGltf(format!(
                        "{path}.{key} {code} не поддерживается"
                    )));
                }
                *slot = code;
            }
        }
        samplers.push(sampler);
    }
    Ok(samplers)
}

fn parse_u32_value(value: &Json, path: &str) -> Result<u32, GltfError> {
    let raw = json_u64(value, path)?;
    u32::try_from(raw).map_err(|_| GltfError::InvalidGltf(format!("{path} вне диапазона u32")))
}

fn parse_images(
    root: &[(String, Json)],
    buffers: &[Vec<u8>],
    views: &[BufferViewInfo],
    limits: &GltfLimits,
    loader: &mut Option<GltfExternalLoader<'_>>,
) -> Result<Vec<GltfImage>, GltfError> {
    let entries = optional_array(root, "images", "корень")?;
    ensure_count(entries.len(), limits.max_images, "images")?;
    let mut images = try_vec_capacity(entries.len(), "images")?;
    for (index, entry) in entries.iter().enumerate() {
        let path = format!("images[{index}]");
        let object = json_object(entry, &path)?;
        let name = match json_field(object, "name") {
            None => String::new(),
            Some(value) => {
                let text = json_string(value, &format!("{path}.name"))?;
                ensure_string_len(text, "image name", limits)?;
                text.to_owned()
            }
        };
        let uri = match json_field(object, "uri") {
            None => None,
            Some(value) => Some(json_string(value, &format!("{path}.uri"))?),
        };
        let view_index = match json_field(object, "bufferView") {
            None => None,
            Some(value) => Some(usize_from_json(value, &format!("{path}.bufferView"))?),
        };
        let bytes_and_hint = match (uri, view_index) {
            (Some(_), Some(_)) => {
                return Err(GltfError::InvalidGltf(format!(
                    "{path}: нельзя задавать одновременно uri и bufferView"
                )))
            }
            (None, None) => {
                return Err(GltfError::InvalidGltf(format!(
                    "{path}: требуется uri или bufferView"
                )))
            }
            (Some(uri_text), None) => resolve_image_uri(uri_text, limits, loader)?,
            (None, Some(view_index)) => {
                let mime_value = json_required(object, "mimeType", &path)?;
                let mime = json_string(mime_value, &format!("{path}.mimeType"))?;
                if !is_supported_image_media(mime) {
                    return Err(GltfError::UnsupportedImageFormat(mime.to_owned()));
                }
                let view = views.get(view_index).ok_or_else(|| {
                    GltfError::BufferOutOfBounds(format!(
                        "{path}.bufferView {view_index} вне диапазона {}",
                        views.len()
                    ))
                })?;
                if let Some(stride) = view.byte_stride {
                    return Err(GltfError::InvalidGltf(format!(
                        "{path}: изображение bufferView не может иметь byteStride {stride}"
                    )));
                }
                let buffer = buffers.get(view.buffer).ok_or_else(|| {
                    GltfError::BufferOutOfBounds(format!(
                        "{path}.bufferView {view_index}: буфер {} вне диапазона",
                        view.buffer
                    ))
                })?;
                let end = view
                    .byte_offset
                    .checked_add(view.byte_length)
                    .ok_or_else(|| {
                        GltfError::BufferOutOfBounds(format!(
                            "{path}: переполнение диапазона bufferView"
                        ))
                    })?;
                let slice = buffer.get(view.byte_offset..end).ok_or_else(|| {
                    GltfError::BufferOutOfBounds(format!(
                        "{path}: диапазон bufferView выходит за границу буфера"
                    ))
                })?;
                ensure_byte_limit(slice.len(), limits.max_image_bytes, "размер изображения")?;
                (slice.to_vec(), Some(mime.to_owned()))
            }
        };
        let (bytes, hint) = bytes_and_hint;
        let texture = decode_image_payload(&bytes, hint.as_deref(), &path)?;
        ensure_image_pixels(&texture, limits, &path)?;
        images.push(GltfImage { name, texture });
    }
    Ok(images)
}

fn resolve_image_uri(
    uri_text: &str,
    limits: &GltfLimits,
    loader: &mut Option<GltfExternalLoader<'_>>,
) -> Result<(Vec<u8>, Option<String>), GltfError> {
    if uri_text.starts_with("data:") {
        let media = data_uri_media(uri_text).unwrap_or_default();
        if !is_supported_image_media(media) {
            return Err(GltfError::UnsupportedImageFormat(media.to_owned()));
        }
        let decoded = decode_data_uri_payload(
            uri_text,
            &is_supported_image_media,
            limits.max_image_bytes,
            "размер data URI изображения",
        )?;
        return Ok((decoded, Some(media.to_ascii_lowercase())));
    }
    let relative = resolve_relative_uri(uri_text, limits)?;
    let callback = loader.as_mut().ok_or_else(|| GltfError::ExternalFile {
        uri: uri_text.to_owned(),
        message: "загрузка внешних изображений отключена".into(),
    })?;
    let data = match callback(&relative) {
        Ok(bytes) => bytes,
        Err(GltfError::Io(message)) => {
            return Err(GltfError::ExternalFile {
                uri: uri_text.to_owned(),
                message,
            })
        }
        Err(other) => return Err(other),
    };
    ensure_byte_limit(
        data.len(),
        limits.max_image_bytes,
        "размер внешнего изображения",
    )?;
    let extension = relative.rsplit('/').next().and_then(|name| {
        name.rsplit_once('.')
            .map(|(_, ext)| ext.to_ascii_lowercase())
    });
    let hint = match extension.as_deref() {
        Some("png") => Some(DATA_URI_MEDIA_IMAGE_PNG.to_owned()),
        Some("bmp") => Some(DATA_URI_MEDIA_IMAGE_BMP.to_owned()),
        Some("tga") => Some(DATA_URI_MEDIA_IMAGE_TGA.to_owned()),
        _ => None,
    };
    Ok((data, hint))
}

fn data_uri_media(uri_text: &str) -> Option<&str> {
    let rest = uri_text.strip_prefix("data:")?;
    let comma = rest.find(',')?;
    let header = rest.get(..comma)?;
    header.split(';').next()
}

fn decode_image_payload(
    bytes: &[u8],
    hint: Option<&str>,
    path: &str,
) -> Result<TextureAsset, GltfError> {
    let hint_lower = hint.map(str::to_ascii_lowercase);
    let result = match hint_lower.as_deref() {
        Some(media) if media == DATA_URI_MEDIA_IMAGE_PNG => image::decode_png(bytes),
        Some(media)
            if media == DATA_URI_MEDIA_IMAGE_BMP || media == DATA_URI_MEDIA_IMAGE_BMP_SHORT =>
        {
            image::decode_bmp(bytes)
        }
        Some(media)
            if media == DATA_URI_MEDIA_IMAGE_TGA || media == DATA_URI_MEDIA_IMAGE_TGA_SHORT =>
        {
            image::decode_tga(bytes)
        }
        _ => image::decode_image(bytes),
    };
    match result {
        Ok(texture) => Ok(texture),
        Err(ImageError::UnsupportedFormat) => Err(GltfError::UnsupportedImageFormat(format!(
            "{path}: формат не распознан"
        ))),
        Err(ImageError::LimitExceeded) => Err(GltfError::TooLarge(format!(
            "{path}: превышен лимит декодера изображений"
        ))),
        Err(ImageError::InvalidFormat) => Err(GltfError::InvalidImage(format!(
            "{path}: повреждённые данные"
        ))),
        Err(ImageError::Io(error)) => Err(GltfError::InvalidImage(format!("{path}: {error}"))),
    }
}

fn ensure_image_pixels(
    texture: &TextureAsset,
    limits: &GltfLimits,
    path: &str,
) -> Result<(), GltfError> {
    let pixels = usize::try_from(texture.width)
        .ok()
        .and_then(|width| {
            usize::try_from(texture.height)
                .ok()
                .and_then(|height| width.checked_mul(height))
        })
        .ok_or_else(|| GltfError::TooLarge(format!("{path}: переполнение числа пикселей")))?;
    if pixels > limits.max_image_pixels {
        return Err(GltfError::LimitExceeded {
            what: "image pixels",
            value: pixels,
            limit: limits.max_image_pixels,
        });
    }
    Ok(())
}

fn parse_textures(
    root: &[(String, Json)],
    image_count: usize,
    sampler_count: usize,
    limits: &GltfLimits,
) -> Result<Vec<GltfTexture>, GltfError> {
    let entries = optional_array(root, "textures", "корень")?;
    ensure_count(entries.len(), limits.max_textures, "textures")?;
    let mut textures = try_vec_capacity(entries.len(), "textures")?;
    for (index, entry) in entries.iter().enumerate() {
        let path = format!("textures[{index}]");
        let object = json_object(entry, &path)?;
        let name = match json_field(object, "name") {
            None => String::new(),
            Some(value) => {
                let text = json_string(value, &format!("{path}.name"))?;
                ensure_string_len(text, "texture name", limits)?;
                text.to_owned()
            }
        };
        let source = usize_from_json(
            json_required(object, "source", &path)?,
            &format!("{path}.source"),
        )?;
        if source >= image_count {
            return Err(GltfError::InvalidGltf(format!(
                "{path}.source {source} вне диапазона изображений {image_count}"
            )));
        }
        let sampler = match json_field(object, "sampler") {
            None => None,
            Some(value) => {
                let sampler_index = usize_from_json(value, &format!("{path}.sampler"))?;
                if sampler_index >= sampler_count {
                    return Err(GltfError::InvalidGltf(format!(
                        "{path}.sampler {sampler_index} вне диапазона сэмплеров {sampler_count}"
                    )));
                }
                Some(sampler_index)
            }
        };
        textures.push(GltfTexture {
            name,
            source,
            sampler,
        });
    }
    Ok(textures)
}

// ---------------------------------------------------------------------------
// Materials
// ---------------------------------------------------------------------------

fn parse_materials(
    root: &[(String, Json)],
    limits: &GltfLimits,
    texture_count: usize,
) -> Result<Vec<GltfMaterial>, GltfError> {
    let entries = optional_array(root, "materials", "корень")?;
    ensure_count(entries.len(), limits.max_materials, "materials")?;
    let mut materials = try_vec_capacity(entries.len(), "materials")?;
    for (index, entry) in entries.iter().enumerate() {
        materials.push(parse_material(entry, index, limits, texture_count)?);
    }
    Ok(materials)
}

fn parse_material(
    value: &Json,
    index: usize,
    limits: &GltfLimits,
    texture_count: usize,
) -> Result<GltfMaterial, GltfError> {
    let path = format!("materials[{index}]");
    let object = json_object(value, &path)?;
    let name = match json_field(object, "name") {
        None => format!("material_{index}"),
        Some(name_value) => {
            let text = json_string(name_value, &format!("{path}.name"))?;
            ensure_string_len(text, "material name", limits)?;
            text.to_owned()
        }
    };
    let pbr = parse_pbr_fields(object, &path, limits, texture_count)?;
    let normal_texture = parse_texture_ref(
        object,
        "normalTexture",
        &path,
        texture_count,
        limits,
        true,
        false,
    )?;
    let occlusion_texture = parse_texture_ref(
        object,
        "occlusionTexture",
        &path,
        texture_count,
        limits,
        false,
        true,
    )?;
    let emissive_texture = parse_texture_ref(
        object,
        "emissiveTexture",
        &path,
        texture_count,
        limits,
        false,
        false,
    )?;
    let emissive_factor = parse_emissive_factor(object, &path)?;
    let alpha_cutoff = match json_field(object, "alphaCutoff") {
        None => None,
        Some(value) => Some(parse_factor_value(
            value,
            &format!("{path}.alphaCutoff"),
            0.0,
            1.0,
        )?),
    };
    let double_sided = match json_field(object, "doubleSided") {
        None => false,
        Some(value) => json_bool(value, &format!("{path}.doubleSided"))?,
    };
    let alpha_mode = parse_alpha_mode(object, &path)?;
    Ok(GltfMaterial {
        name,
        base_color_factor: pbr.base_color_factor,
        metallic_factor: pbr.metallic_factor,
        roughness_factor: pbr.roughness_factor,
        emissive_factor,
        base_color_texture: pbr.base_color_texture,
        metallic_roughness_texture: pbr.metallic_roughness_texture,
        normal_texture,
        occlusion_texture,
        emissive_texture,
        alpha_cutoff,
        double_sided,
        alpha_mode,
    })
}

struct ParsedPbrFields {
    base_color_factor: [f32; 4],
    metallic_factor: f32,
    roughness_factor: f32,
    base_color_texture: Option<GltfTextureRef>,
    metallic_roughness_texture: Option<GltfTextureRef>,
}

fn parse_pbr_fields(
    object: &[(String, Json)],
    path: &str,
    limits: &GltfLimits,
    texture_count: usize,
) -> Result<ParsedPbrFields, GltfError> {
    let pbr_path = format!("{path}.pbrMetallicRoughness");
    let pbr: &[(String, Json)] = match json_field(object, "pbrMetallicRoughness") {
        None => &[],
        Some(value) => json_object(value, &pbr_path)?,
    };
    Ok(ParsedPbrFields {
        base_color_factor: parse_fixed_factor4(pbr, "baseColorFactor", &pbr_path)?,
        metallic_factor: parse_optional_factor(pbr, "metallicFactor", &pbr_path)?.unwrap_or(1.0),
        roughness_factor: parse_optional_factor(pbr, "roughnessFactor", &pbr_path)?.unwrap_or(1.0),
        base_color_texture: parse_texture_ref(
            pbr,
            "baseColorTexture",
            &pbr_path,
            texture_count,
            limits,
            false,
            false,
        )?,
        metallic_roughness_texture: parse_texture_ref(
            pbr,
            "metallicRoughnessTexture",
            &pbr_path,
            texture_count,
            limits,
            false,
            false,
        )?,
    })
}

fn parse_alpha_mode(object: &[(String, Json)], path: &str) -> Result<GltfAlphaMode, GltfError> {
    match json_field(object, "alphaMode") {
        None => Ok(GltfAlphaMode::Opaque),
        Some(value) => match json_string(value, &format!("{path}.alphaMode"))? {
            "OPAQUE" => Ok(GltfAlphaMode::Opaque),
            "MASK" => Ok(GltfAlphaMode::Mask),
            "BLEND" => Ok(GltfAlphaMode::Blend),
            other => Err(GltfError::InvalidGltf(format!(
                "{path}.alphaMode {other:?} не поддерживается"
            ))),
        },
    }
}

fn parse_factor_value(value: &Json, path: &str, min: f32, max: f32) -> Result<f32, GltfError> {
    let number = match value {
        Json::Number(number) if number.is_finite() => *number,
        _ => {
            return Err(GltfError::InvalidGltf(format!(
                "{path}: ожидается конечное число"
            )))
        }
    };
    let min64 = f64::from(min);
    let max64 = f64::from(max);
    if !(min64..=max64).contains(&number) {
        return Err(GltfError::InvalidGltf(format!(
            "{path}={number} вне диапазона [{min}, {max}]"
        )));
    }
    let converted = number as f32;
    if !converted.is_finite() {
        return Err(GltfError::NonFinite(path.to_owned()));
    }
    Ok(converted)
}

fn parse_optional_factor(
    object: &[(String, Json)],
    key: &str,
    path: &str,
) -> Result<Option<f32>, GltfError> {
    let Some(value) = json_field(object, key) else {
        return Ok(None);
    };
    Ok(Some(parse_factor_value(
        value,
        &format!("{path}.{key}"),
        0.0,
        1.0,
    )?))
}

fn parse_positive_float(value: &Json, path: &str) -> Result<f32, GltfError> {
    let number = match value {
        Json::Number(number) if number.is_finite() => *number,
        _ => {
            return Err(GltfError::InvalidGltf(format!(
                "{path}: ожидается конечное число"
            )))
        }
    };
    if number <= 0.0 {
        return Err(GltfError::InvalidGltf(format!(
            "{path}={number} должно быть положительным"
        )));
    }
    let converted = number as f32;
    if !converted.is_finite() || converted <= 0.0 {
        return Err(GltfError::NonFinite(path.to_owned()));
    }
    Ok(converted)
}

fn parse_fixed_factor4(
    object: &[(String, Json)],
    key: &str,
    path: &str,
) -> Result<[f32; 4], GltfError> {
    let mut factor = [1.0f32; 4];
    let Some(factor_value) = json_field(object, key) else {
        return Ok(factor);
    };
    let values = factor_value
        .as_array()
        .ok_or_else(|| GltfError::InvalidGltf(format!("{path}.{key}: ожидается массив")))?;
    if values.len() != 4 {
        return Err(GltfError::InvalidGltf(format!(
            "{path}.{key}: ожидается 4 компоненты, получено {}",
            values.len()
        )));
    }
    for (position, item) in values.iter().enumerate() {
        factor[position] =
            parse_factor_value(item, &format!("{path}.{key}[{position}]"), 0.0, 1.0)?;
    }
    Ok(factor)
}

fn parse_emissive_factor(object: &[(String, Json)], path: &str) -> Result<[f32; 3], GltfError> {
    let mut factor = [0.0f32; 3];
    let Some(value) = json_field(object, "emissiveFactor") else {
        return Ok(factor);
    };
    let values = value.as_array().ok_or_else(|| {
        GltfError::InvalidGltf(format!("{path}.emissiveFactor: ожидается массив"))
    })?;
    if values.len() != 3 {
        return Err(GltfError::InvalidGltf(format!(
            "{path}.emissiveFactor: ожидается 3 компоненты, получено {}",
            values.len()
        )));
    }
    for (position, item) in values.iter().enumerate() {
        factor[position] = parse_factor_value(
            item,
            &format!("{path}.emissiveFactor[{position}]"),
            0.0,
            1.0,
        )?;
    }
    Ok(factor)
}

fn parse_texture_ref(
    object: &[(String, Json)],
    key: &str,
    path: &str,
    texture_count: usize,
    limits: &GltfLimits,
    allow_scale: bool,
    allow_strength: bool,
) -> Result<Option<GltfTextureRef>, GltfError> {
    let Some(value) = json_field(object, key) else {
        return Ok(None);
    };
    let info_path = format!("{path}.{key}");
    let info = json_object(value, &info_path)?;
    let texture = usize_from_json(
        json_required(info, "index", &info_path)?,
        &format!("{info_path}.index"),
    )?;
    if texture >= texture_count {
        return Err(GltfError::InvalidGltf(format!(
            "{info_path}.index {texture} вне диапазона текстур {texture_count}"
        )));
    }
    let tex_coord = match json_field(info, "texCoord") {
        None => None,
        Some(value) => {
            let coord = parse_u32_value(value, &format!("{info_path}.texCoord"))?;
            if coord > limits.max_tex_coord {
                return Err(GltfError::LimitExceeded {
                    what: "texCoord",
                    value: usize::try_from(coord).unwrap_or(usize::MAX),
                    limit: usize::try_from(limits.max_tex_coord).unwrap_or(usize::MAX),
                });
            }
            Some(coord)
        }
    };
    let scale = match json_field(info, "scale") {
        None => None,
        Some(value) if allow_scale => {
            Some(parse_positive_float(value, &format!("{info_path}.scale"))?)
        }
        Some(value) => {
            // Validate the type even where the property is not meaningful.
            parse_positive_float(value, &format!("{info_path}.scale"))?;
            None
        }
    };
    let strength = match json_field(info, "strength") {
        None => None,
        Some(value) if allow_strength => Some(parse_positive_float(
            value,
            &format!("{info_path}.strength"),
        )?),
        Some(value) => {
            parse_positive_float(value, &format!("{info_path}.strength"))?;
            None
        }
    };
    Ok(Some(GltfTextureRef {
        texture,
        tex_coord,
        scale,
        strength,
    }))
}

// ---------------------------------------------------------------------------
// Meshes and primitives
// ---------------------------------------------------------------------------

struct PrimitiveOutput {
    vertices: Vec<Vertex3>,
    normals: Vec<[f32; 3]>,
    colors: Option<Vec<[f32; 4]>>,
    tangents: Option<Vec<[f32; 4]>>,
    indices: Vec<u32>,
    material: Option<usize>,
    morph_targets: Vec<GltfMorphTarget>,
}

type ParsedMeshes = (
    Vec<MeshAsset>,
    Vec<String>,
    Vec<Vec<GltfPrimitiveRange>>,
    Vec<Vec<GltfMorphTarget>>,
    Vec<Vec<f32>>,
);

struct ParsedMesh {
    mesh: MeshAsset,
    name: String,
    ranges: Vec<GltfPrimitiveRange>,
    morph_targets: Vec<GltfMorphTarget>,
    morph_weights: Vec<f32>,
}

struct MeshMergeState {
    vertices: Vec<Vertex3>,
    normals: Vec<[f32; 3]>,
    colors: Option<Vec<[f32; 4]>>,
    tangents: Option<Vec<[f32; 4]>>,
    indices: Vec<u32>,
    ranges: Vec<GltfPrimitiveRange>,
    morph_targets: Vec<GltfMorphTarget>,
}

fn parse_meshes(
    root: &[(String, Json)],
    context: &GltfContext<'_>,
    material_count: usize,
) -> Result<ParsedMeshes, GltfError> {
    let meshes_value = json_required(root, "meshes", "корень")?;
    let entries = meshes_value
        .as_array()
        .ok_or_else(|| GltfError::InvalidGltf("поле meshes должно быть массивом".into()))?;
    if entries.is_empty() {
        return Err(GltfError::InvalidGltf("документ не содержит мешей".into()));
    }
    ensure_count(entries.len(), context.limits.max_meshes, "meshes")?;
    let mut meshes: Vec<MeshAsset> = try_vec_capacity(entries.len(), "meshes")?;
    let mut mesh_names: Vec<String> = try_vec_capacity(entries.len(), "mesh names")?;
    let mut primitive_ranges: Vec<Vec<GltfPrimitiveRange>> =
        try_vec_capacity(entries.len(), "primitive ranges")?;
    let mut morph_targets: Vec<Vec<GltfMorphTarget>> =
        try_vec_capacity(entries.len(), "morph targets")?;
    let mut morph_weights: Vec<Vec<f32>> = try_vec_capacity(entries.len(), "morph weights")?;
    let mut total_vertices = 0usize;
    let mut total_indices = 0usize;
    let mut total_morph_values = 0usize;
    for (mesh_index, entry) in entries.iter().enumerate() {
        let parsed = parse_one_mesh(
            entry,
            mesh_index,
            context,
            material_count,
            &mut total_vertices,
            &mut total_indices,
            &mut total_morph_values,
        )?;
        meshes.push(parsed.mesh);
        mesh_names.push(parsed.name);
        primitive_ranges.push(parsed.ranges);
        morph_targets.push(parsed.morph_targets);
        morph_weights.push(parsed.morph_weights);
    }
    Ok((
        meshes,
        mesh_names,
        primitive_ranges,
        morph_targets,
        morph_weights,
    ))
}

fn parse_one_mesh(
    entry: &Json,
    mesh_index: usize,
    context: &GltfContext<'_>,
    material_count: usize,
    total_vertices: &mut usize,
    total_indices: &mut usize,
    total_morph_values: &mut usize,
) -> Result<ParsedMesh, GltfError> {
    let path = format!("meshes[{mesh_index}]");
    let object = json_object(entry, &path)?;
    let name = match json_field(object, "name") {
        None => String::new(),
        Some(value) => {
            let text = json_string(value, &format!("{path}.name"))?;
            ensure_string_len(text, "mesh name", context.limits)?;
            text.to_owned()
        }
    };
    let primitives_value = json_required(object, "primitives", &path)?;
    let primitives = primitives_value
        .as_array()
        .ok_or_else(|| GltfError::InvalidGltf(format!("{path}.primitives: ожидается массив")))?;
    if primitives.is_empty() {
        return Err(GltfError::InvalidGltf(format!(
            "{path}: пустой список primitives"
        )));
    }
    ensure_count(
        primitives.len(),
        context.limits.max_primitives_per_mesh,
        "primitives per mesh",
    )?;
    let mut state = MeshMergeState {
        vertices: Vec::new(),
        normals: Vec::new(),
        colors: None,
        tangents: None,
        indices: Vec::new(),
        ranges: Vec::new(),
        morph_targets: Vec::new(),
    };
    for (primitive_index, primitive_value) in primitives.iter().enumerate() {
        let primitive_path = format!("{path}.primitives[{primitive_index}]");
        let primitive_object = json_object(primitive_value, &primitive_path)?;
        let output = parse_primitive(primitive_object, &primitive_path, context, material_count)?;
        merge_primitive(
            &mut state,
            output,
            &path,
            context.limits,
            total_vertices,
            total_indices,
            total_morph_values,
        )?;
    }
    let weights = parse_morph_weights(object, &path, state.morph_targets.len())?;
    let mut mesh = MeshAsset::new(state.vertices, state.indices)
        .and_then(|mesh| mesh.with_normals(state.normals))
        .map_err(|error| GltfError::InvalidGltf(format!("{path}: недопустимый меш: {error}")))?;
    if let Some(colors) = state.colors {
        mesh = mesh.with_colors(colors).map_err(|error| {
            GltfError::InvalidGltf(format!("{path}: недопустимые цвета меша: {error}"))
        })?;
    }
    if let Some(tangents) = state.tangents {
        mesh = mesh.with_tangents(tangents).map_err(|error| {
            GltfError::InvalidGltf(format!("{path}: недопустимые тангенты меша: {error}"))
        })?;
    }
    Ok(ParsedMesh {
        mesh,
        name,
        ranges: state.ranges,
        morph_targets: state.morph_targets,
        morph_weights: weights,
    })
}

fn parse_morph_weights(
    mesh_object: &[(String, Json)],
    path: &str,
    target_count: usize,
) -> Result<Vec<f32>, GltfError> {
    let Some(value) = json_field(mesh_object, "weights") else {
        let mut weights = try_vec_capacity(target_count, "morph weights")?;
        weights.resize(target_count, 0.0);
        return Ok(weights);
    };
    let entries = value.as_array().ok_or_else(|| {
        GltfError::InvalidMorphTarget(format!("{path}.weights: ожидается массив"))
    })?;
    if entries.len() != target_count {
        return Err(GltfError::InvalidMorphTarget(format!(
            "{path}.weights: число весов {} не совпадает с числом morph targets {target_count}",
            entries.len()
        )));
    }
    let mut weights = try_vec_capacity(entries.len(), "morph weights")?;
    for (weight_index, entry) in entries.iter().enumerate() {
        let weight_path = format!("{path}.weights[{weight_index}]");
        let raw = match entry {
            Json::Number(number) => *number,
            _ => {
                return Err(GltfError::InvalidMorphTarget(format!(
                    "{weight_path}: ожидается число"
                )))
            }
        };
        if !raw.is_finite() {
            return Err(GltfError::NonFinite(format!("{weight_path}: NaN/Inf")));
        }
        if !(0.0..=1.0).contains(&raw) {
            return Err(GltfError::InvalidMorphTarget(format!(
                "{weight_path}={raw} вне диапазона [0, 1]"
            )));
        }
        let weight = raw as f32;
        if !weight.is_finite() {
            return Err(GltfError::NonFinite(format!(
                "{weight_path}: значение вне f32"
            )));
        }
        weights.push(weight);
    }
    Ok(weights)
}

#[allow(clippy::too_many_lines)] // Exhaustive schema/GL command dispatch kept linear with strict validation order.
fn merge_primitive(
    state: &mut MeshMergeState,
    output: PrimitiveOutput,
    path: &str,
    limits: &GltfLimits,
    total_vertices: &mut usize,
    total_indices: &mut usize,
    total_morph_values: &mut usize,
) -> Result<(), GltfError> {
    *total_vertices = accumulate_limit(
        *total_vertices,
        output.vertices.len(),
        limits.max_total_vertices,
        "total vertices",
    )?;
    *total_indices = accumulate_limit(
        *total_indices,
        output.indices.len(),
        limits.max_total_indices,
        "total indices",
    )?;
    let primitive_vertex_count = output.vertices.len();
    let primitive_index_count = output.indices.len();
    let vertex_start = state.vertices.len();
    let index_start = state.indices.len();
    let new_vertex_count = state
        .vertices
        .len()
        .checked_add(primitive_vertex_count)
        .ok_or_else(|| GltfError::TooLarge(format!("{path}: переполнение вершин")))?;
    ensure_count(
        new_vertex_count,
        limits.max_vertices_per_mesh,
        "vertices per mesh",
    )?;
    let new_index_count = state
        .indices
        .len()
        .checked_add(primitive_index_count)
        .ok_or_else(|| GltfError::TooLarge(format!("{path}: переполнение индексов")))?;
    ensure_count(
        new_index_count,
        limits.max_indices_per_mesh,
        "indices per mesh",
    )?;
    // Validate vertex-attribute compatibility with previously merged primitives
    // and morph target compatibility before mutating any merge state.
    validate_primitive_vertex_attributes(
        state,
        output.colors.as_deref(),
        output.tangents.as_deref(),
        path,
    )?;
    validate_primitive_morph_targets(state, &output.morph_targets, primitive_vertex_count, path)?;
    let morph_value_count = primitive_morph_value_count(&output.morph_targets, path)?;
    *total_morph_values = accumulate_limit(
        *total_morph_values,
        morph_value_count,
        limits.max_morph_values,
        "morph values",
    )?;
    let offset = u32::try_from(vertex_start)
        .map_err(|_| GltfError::TooLarge(format!("{path}: vertex_start вне u32")))?;
    if state.vertices.try_reserve(primitive_vertex_count).is_err()
        || state.normals.try_reserve(output.normals.len()).is_err()
        || state.indices.try_reserve(primitive_index_count).is_err()
    {
        return Err(GltfError::TooLarge(format!(
            "{path}: недостаточно памяти для объединения примитивов"
        )));
    }
    if let (Some(existing), Some(incoming)) = (&mut state.colors, output.colors.as_ref()) {
        if existing.try_reserve(incoming.len()).is_err() {
            return Err(GltfError::TooLarge(format!(
                "{path}: недостаточно памяти для объединения COLOR_0"
            )));
        }
    }
    if let (Some(existing), Some(incoming)) = (&mut state.tangents, output.tangents.as_ref()) {
        if existing.try_reserve(incoming.len()).is_err() {
            return Err(GltfError::TooLarge(format!(
                "{path}: недостаточно памяти для объединения TANGENT"
            )));
        }
    }
    merge_primitive_morph_targets(state, output.morph_targets, path)?;
    state.vertices.extend(output.vertices);
    state.normals.extend(output.normals);
    if let Some(incoming) = output.colors {
        if let Some(existing) = state.colors.as_mut() {
            existing.extend(incoming);
        } else {
            state.colors = Some(incoming);
        }
    }
    if let Some(incoming) = output.tangents {
        if let Some(existing) = state.tangents.as_mut() {
            existing.extend(incoming);
        } else {
            state.tangents = Some(incoming);
        }
    }
    for index in output.indices {
        state.indices.push(index.checked_add(offset).ok_or_else(|| {
            GltfError::TooLarge(format!("{path}: переполнение глобального индекса"))
        })?);
    }
    state.ranges.push(GltfPrimitiveRange {
        material: output.material,
        vertex_start,
        vertex_count: primitive_vertex_count,
        index_start,
        index_count: primitive_index_count,
    });
    Ok(())
}

fn validate_primitive_vertex_attributes(
    state: &MeshMergeState,
    colors: Option<&[[f32; 4]]>,
    tangents: Option<&[[f32; 4]]>,
    path: &str,
) -> Result<(), GltfError> {
    if state.ranges.is_empty() {
        return Ok(());
    }
    if state.colors.is_some() != colors.is_some() {
        return Err(GltfError::InvalidGltf(format!(
            "{path}: COLOR_0 присутствует не у всех примитивов меша"
        )));
    }
    if state.tangents.is_some() != tangents.is_some() {
        return Err(GltfError::InvalidGltf(format!(
            "{path}: TANGENT присутствует не у всех примитивов меша"
        )));
    }
    Ok(())
}

fn validate_primitive_morph_targets(
    state: &MeshMergeState,
    incoming_targets: &[GltfMorphTarget],
    primitive_vertex_count: usize,
    path: &str,
) -> Result<(), GltfError> {
    for (target_index, target) in incoming_targets.iter().enumerate() {
        if target.positions.len() != primitive_vertex_count {
            return Err(GltfError::InvalidMorphTarget(format!(
                "{path}: target[{target_index}].positions имеет {} значений вместо {primitive_vertex_count}",
                target.positions.len()
            )));
        }
        if let Some(normals) = &target.normals {
            if normals.len() != primitive_vertex_count {
                return Err(GltfError::InvalidMorphTarget(format!(
                    "{path}: target[{target_index}].normals имеет {} значений вместо {primitive_vertex_count}",
                    normals.len()
                )));
            }
        }
        if let Some(tangents) = &target.tangents {
            if tangents.len() != primitive_vertex_count {
                return Err(GltfError::InvalidMorphTarget(format!(
                    "{path}: target[{target_index}].tangents имеет {} значений вместо {primitive_vertex_count}",
                    tangents.len()
                )));
            }
        }
    }
    if state.ranges.is_empty() {
        return Ok(());
    }
    if incoming_targets.len() != state.morph_targets.len() {
        return Err(GltfError::InvalidMorphTarget(format!(
            "{path}: число morph targets {} не совпадает с числом targets {} у предыдущих примитивов",
            incoming_targets.len(),
            state.morph_targets.len()
        )));
    }
    for (target_index, (merged, incoming)) in state
        .morph_targets
        .iter()
        .zip(incoming_targets.iter())
        .enumerate()
    {
        if merged.normals.is_some() != incoming.normals.is_some() {
            return Err(GltfError::InvalidMorphTarget(format!(
                "{path}: target[{target_index}] NORMAL присутствует не у всех примитивов"
            )));
        }
        if merged.tangents.is_some() != incoming.tangents.is_some() {
            return Err(GltfError::InvalidMorphTarget(format!(
                "{path}: target[{target_index}] TANGENT присутствует не у всех примитивов"
            )));
        }
    }
    Ok(())
}

fn primitive_morph_value_count(
    targets: &[GltfMorphTarget],
    path: &str,
) -> Result<usize, GltfError> {
    let mut total = 0usize;
    for target in targets {
        let values = morph_target_value_count(target)?;
        total = total
            .checked_add(values)
            .ok_or_else(|| GltfError::TooLarge(format!("{path}: переполнение morph values")))?;
    }
    Ok(total)
}

fn merge_primitive_morph_targets(
    state: &mut MeshMergeState,
    incoming_targets: Vec<GltfMorphTarget>,
    path: &str,
) -> Result<(), GltfError> {
    if state.ranges.is_empty() {
        if state
            .morph_targets
            .try_reserve(incoming_targets.len())
            .is_err()
        {
            return Err(GltfError::TooLarge(format!(
                "{path}: недостаточно памяти для morph targets"
            )));
        }
        state.morph_targets.extend(incoming_targets);
        return Ok(());
    }
    for (merged, incoming) in state.morph_targets.iter_mut().zip(incoming_targets.iter()) {
        if merged
            .positions
            .try_reserve(incoming.positions.len())
            .is_err()
        {
            return Err(GltfError::TooLarge(format!(
                "{path}: недостаточно памяти для morph positions"
            )));
        }
        if let (Some(merged_normals), Some(incoming_normals)) =
            (&mut merged.normals, &incoming.normals)
        {
            if merged_normals.try_reserve(incoming_normals.len()).is_err() {
                return Err(GltfError::TooLarge(format!(
                    "{path}: недостаточно памяти для morph normals"
                )));
            }
        }
        if let (Some(merged_tangents), Some(incoming_tangents)) =
            (&mut merged.tangents, &incoming.tangents)
        {
            if merged_tangents
                .try_reserve(incoming_tangents.len())
                .is_err()
            {
                return Err(GltfError::TooLarge(format!(
                    "{path}: недостаточно памяти для morph tangents"
                )));
            }
        }
    }
    for (merged, incoming) in state.morph_targets.iter_mut().zip(incoming_targets) {
        merged.positions.extend(incoming.positions);
        if let (Some(merged_normals), Some(incoming_normals)) =
            (&mut merged.normals, incoming.normals)
        {
            merged_normals.extend(incoming_normals);
        }
        if let (Some(merged_tangents), Some(incoming_tangents)) =
            (&mut merged.tangents, incoming.tangents)
        {
            merged_tangents.extend(incoming_tangents);
        }
    }
    Ok(())
}

fn morph_target_value_count(target: &GltfMorphTarget) -> Result<usize, GltfError> {
    let mut total = target
        .positions
        .len()
        .checked_mul(3)
        .ok_or_else(|| GltfError::TooLarge("переполнение morph positions".into()))?;
    if let Some(normals) = &target.normals {
        total = total
            .checked_add(
                normals
                    .len()
                    .checked_mul(3)
                    .ok_or_else(|| GltfError::TooLarge("переполнение morph normals".into()))?,
            )
            .ok_or_else(|| GltfError::TooLarge("переполнение morph values".into()))?;
    }
    if let Some(tangents) = &target.tangents {
        total = total
            .checked_add(
                tangents
                    .len()
                    .checked_mul(4)
                    .ok_or_else(|| GltfError::TooLarge("переполнение morph tangents".into()))?,
            )
            .ok_or_else(|| GltfError::TooLarge("переполнение morph values".into()))?;
    }
    Ok(total)
}

fn accumulate_limit(
    total: usize,
    added: usize,
    limit: usize,
    what: &'static str,
) -> Result<usize, GltfError> {
    let value = total.checked_add(added).ok_or(GltfError::LimitExceeded {
        what,
        value: usize::MAX,
        limit,
    })?;
    ensure_count(value, limit, what)?;
    Ok(value)
}

fn parse_primitive(
    object: &[(String, Json)],
    path: &str,
    context: &GltfContext<'_>,
    material_count: usize,
) -> Result<PrimitiveOutput, GltfError> {
    let attributes_value = json_required(object, "attributes", path)?;
    let attributes = json_object(attributes_value, &format!("{path}.attributes"))?;
    for (name, value) in attributes {
        ensure_string_len(name, "attribute name", context.limits)?;
        accessor_ref(
            value,
            &format!("{path}.attributes.{name}"),
            context.accessors.len(),
        )?;
    }
    let material = parse_primitive_material(object, path, material_count)?;
    let mode = parse_primitive_mode(object, path)?;
    if !matches!(
        mode,
        MODE_TRIANGLES | MODE_TRIANGLE_STRIP | MODE_TRIANGLE_FAN
    ) {
        return Err(GltfError::UnsupportedPrimitiveMode(mode));
    }
    let position_index = accessor_ref(
        json_required(attributes, "POSITION", &format!("{path}.attributes"))?,
        &format!("{path}.attributes.POSITION"),
        context.accessors.len(),
    )?;
    let position_accessor = context.accessor(position_index)?;
    if position_accessor.shape != AccessorShape::Vec3
        || position_accessor.component != ComponentKind::Float
        || position_accessor.normalized
    {
        return Err(GltfError::InvalidAccessor(format!(
            "{path}: POSITION должен быть VEC3 FLOAT без normalized"
        )));
    }
    let vertex_count = position_accessor.count;
    ensure_count(
        vertex_count,
        context.limits.max_vertices_per_mesh,
        "vertices per mesh",
    )?;
    let positions = read_vec3_attribute(context, position_index, vertex_count, path)?;
    let uvs = read_uv_attribute(attributes, context, vertex_count, path)?;
    let provided_normals = read_normal_attribute(attributes, context, vertex_count, path)?;
    let colors = read_color_attribute(attributes, context, vertex_count, path)?;
    let tangents = read_tangent_attribute(attributes, context, vertex_count, path)?;
    let indices = build_primitive_indices(object, path, context, mode, vertex_count)?;
    let morph_targets = parse_morph_targets(object, path, context, vertex_count)?;
    let normals = match provided_normals {
        Some(list) => list,
        None => compute_smooth_normals(&positions, &indices)?,
    };
    let mut vertices = try_vec_capacity(vertex_count, "вершины примитива")?;
    for (position, uv) in positions.iter().zip(uvs.iter()) {
        vertices.push(Vertex3::new(*position, *uv));
    }
    Ok(PrimitiveOutput {
        vertices,
        normals,
        colors,
        tangents,
        indices,
        material,
        morph_targets,
    })
}

fn parse_morph_targets(
    object: &[(String, Json)],
    path: &str,
    context: &GltfContext<'_>,
    vertex_count: usize,
) -> Result<Vec<GltfMorphTarget>, GltfError> {
    let Some(value) = json_field(object, "targets") else {
        return Ok(Vec::new());
    };
    let entries = value.as_array().ok_or_else(|| {
        GltfError::InvalidMorphTarget(format!("{path}.targets: ожидается массив"))
    })?;
    if entries.is_empty() {
        return Ok(Vec::new());
    }
    ensure_count(
        entries.len(),
        context.limits.max_morph_targets,
        "morph targets",
    )?;
    let mut targets = try_vec_capacity(entries.len(), "morph targets")?;
    for (target_index, entry) in entries.iter().enumerate() {
        let target_path = format!("{path}.targets[{target_index}]");
        let target_object = json_object(entry, &target_path).map_err(|_| {
            GltfError::InvalidMorphTarget(format!("{target_path}: ожидается объект"))
        })?;
        for (name, accessor_value) in target_object {
            ensure_string_len(name, "morph target attribute", context.limits)?;
            if !matches!(name.as_str(), "POSITION" | "NORMAL" | "TANGENT") {
                return Err(GltfError::InvalidMorphTarget(format!(
                    "{target_path}: атрибут {name:?} не поддерживается morph target"
                )));
            }
            accessor_ref(
                accessor_value,
                &format!("{target_path}.{name}"),
                context.accessors.len(),
            )?;
        }
        let position_value = json_field(target_object, "POSITION").ok_or_else(|| {
            GltfError::InvalidMorphTarget(format!(
                "{target_path}: отсутствует обязательный атрибут POSITION"
            ))
        })?;
        let position_index = accessor_ref(
            position_value,
            &format!("{target_path}.POSITION"),
            context.accessors.len(),
        )?;
        let positions = read_morph_vec3(
            context,
            position_index,
            vertex_count,
            &format!("{target_path}.POSITION"),
        )?;
        let normals = match json_field(target_object, "NORMAL") {
            None => None,
            Some(value) => {
                let accessor_index = accessor_ref(
                    value,
                    &format!("{target_path}.NORMAL"),
                    context.accessors.len(),
                )?;
                Some(read_morph_vec3(
                    context,
                    accessor_index,
                    vertex_count,
                    &format!("{target_path}.NORMAL"),
                )?)
            }
        };
        let tangents = match json_field(target_object, "TANGENT") {
            None => None,
            Some(value) => {
                let accessor_index = accessor_ref(
                    value,
                    &format!("{target_path}.TANGENT"),
                    context.accessors.len(),
                )?;
                Some(read_morph_vec4(
                    context,
                    accessor_index,
                    vertex_count,
                    &format!("{target_path}.TANGENT"),
                )?)
            }
        };
        targets.push(GltfMorphTarget {
            positions,
            normals,
            tangents,
        });
    }
    Ok(targets)
}

fn read_morph_vec3(
    context: &GltfContext<'_>,
    accessor_index: usize,
    vertex_count: usize,
    path: &str,
) -> Result<Vec<[f32; 3]>, GltfError> {
    let accessor = context.accessor(accessor_index)?;
    if accessor.shape != AccessorShape::Vec3
        || accessor.component != ComponentKind::Float
        || accessor.normalized
    {
        return Err(GltfError::InvalidAccessor(format!(
            "{path}: morph-атрибут должен быть VEC3 FLOAT без normalized"
        )));
    }
    if accessor.count != vertex_count {
        return Err(GltfError::InvalidMorphTarget(format!(
            "{path}: count {} не совпадает с числом вершин {vertex_count}",
            accessor.count
        )));
    }
    let flat = context.read_floats(accessor_index, AccessorShape::Vec3)?;
    let mut result = try_vec_capacity(vertex_count, "morph vec3")?;
    for chunk in flat.chunks_exact(3) {
        result.push([chunk[0], chunk[1], chunk[2]]);
    }
    if result.len() != vertex_count {
        return Err(GltfError::InvalidMorphTarget(format!(
            "{path}: число значений {} не совпадает с count {vertex_count}",
            result.len()
        )));
    }
    Ok(result)
}

fn read_morph_vec4(
    context: &GltfContext<'_>,
    accessor_index: usize,
    vertex_count: usize,
    path: &str,
) -> Result<Vec<[f32; 4]>, GltfError> {
    let accessor = context.accessor(accessor_index)?;
    if accessor.shape != AccessorShape::Vec4
        || accessor.component != ComponentKind::Float
        || accessor.normalized
    {
        return Err(GltfError::InvalidAccessor(format!(
            "{path}: morph-атрибут должен быть VEC4 FLOAT без normalized"
        )));
    }
    if accessor.count != vertex_count {
        return Err(GltfError::InvalidMorphTarget(format!(
            "{path}: count {} не совпадает с числом вершин {vertex_count}",
            accessor.count
        )));
    }
    let flat = context.read_floats(accessor_index, AccessorShape::Vec4)?;
    let mut result = try_vec_capacity(vertex_count, "morph vec4")?;
    for chunk in flat.chunks_exact(4) {
        result.push([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    if result.len() != vertex_count {
        return Err(GltfError::InvalidMorphTarget(format!(
            "{path}: число значений {} не совпадает с count {vertex_count}",
            result.len()
        )));
    }
    Ok(result)
}

fn parse_primitive_material(
    object: &[(String, Json)],
    path: &str,
    material_count: usize,
) -> Result<Option<usize>, GltfError> {
    let Some(value) = json_field(object, "material") else {
        return Ok(None);
    };
    let raw = json_u64(value, &format!("{path}.material"))?;
    let index = usize::try_from(raw)
        .map_err(|_| GltfError::InvalidGltf(format!("{path}.material вне диапазона")))?;
    if index >= material_count {
        return Err(GltfError::InvalidGltf(format!(
            "{path}.material {index} вне диапазона материалов {material_count}"
        )));
    }
    Ok(Some(index))
}

fn parse_primitive_mode(object: &[(String, Json)], path: &str) -> Result<u32, GltfError> {
    let Some(value) = json_field(object, "mode") else {
        return Ok(MODE_TRIANGLES);
    };
    let raw = json_u64(value, &format!("{path}.mode"))?;
    u32::try_from(raw).map_err(|_| GltfError::InvalidGltf(format!("{path}.mode вне диапазона")))
}

fn read_vec3_attribute(
    context: &GltfContext<'_>,
    accessor_index: usize,
    vertex_count: usize,
    path: &str,
) -> Result<Vec<[f32; 3]>, GltfError> {
    let flat = context.read_floats(accessor_index, AccessorShape::Vec3)?;
    let mut result = try_vec_capacity(vertex_count, "позиции примитива")?;
    for chunk in flat.chunks_exact(3) {
        result.push([chunk[0], chunk[1], chunk[2]]);
    }
    if result.len() != vertex_count {
        return Err(GltfError::InvalidAccessor(format!(
            "{path}: число позиций {} не совпадает с count {vertex_count}",
            result.len()
        )));
    }
    Ok(result)
}

fn read_normal_attribute(
    attributes: &[(String, Json)],
    context: &GltfContext<'_>,
    vertex_count: usize,
    path: &str,
) -> Result<Option<Vec<[f32; 3]>>, GltfError> {
    let Some(value) = json_field(attributes, "NORMAL") else {
        return Ok(None);
    };
    let accessor_index = accessor_ref(
        value,
        &format!("{path}.attributes.NORMAL"),
        context.accessors.len(),
    )?;
    let accessor = context.accessor(accessor_index)?;
    if accessor.shape != AccessorShape::Vec3
        || accessor.component != ComponentKind::Float
        || accessor.normalized
    {
        return Err(GltfError::InvalidAccessor(format!(
            "{path}: NORMAL должен быть VEC3 FLOAT без normalized"
        )));
    }
    if accessor.count != vertex_count {
        return Err(GltfError::InvalidAccessor(format!(
            "{path}: число нормалей {} не совпадает с числом вершин {vertex_count}",
            accessor.count
        )));
    }
    let flat = context.read_floats(accessor_index, AccessorShape::Vec3)?;
    let mut result = try_vec_capacity(vertex_count, "нормали примитива")?;
    for chunk in flat.chunks_exact(3) {
        result.push([chunk[0], chunk[1], chunk[2]]);
    }
    Ok(Some(result))
}

fn read_uv_attribute(
    attributes: &[(String, Json)],
    context: &GltfContext<'_>,
    vertex_count: usize,
    path: &str,
) -> Result<Vec<[f32; 2]>, GltfError> {
    let Some(value) = json_field(attributes, "TEXCOORD_0") else {
        let mut result = try_vec_capacity(vertex_count, "UV примитива")?;
        result.resize(vertex_count, [0.0, 0.0]);
        return Ok(result);
    };
    let accessor_index = accessor_ref(
        value,
        &format!("{path}.attributes.TEXCOORD_0"),
        context.accessors.len(),
    )?;
    let accessor = context.accessor(accessor_index)?;
    if accessor.shape != AccessorShape::Vec2 {
        return Err(GltfError::InvalidAccessor(format!(
            "{path}: TEXCOORD_0 должен быть VEC2"
        )));
    }
    let supported_component = accessor.component == ComponentKind::Float
        || (accessor.normalized
            && matches!(
                accessor.component,
                ComponentKind::UnsignedByte | ComponentKind::UnsignedShort
            ));
    if !supported_component {
        return Err(GltfError::InvalidAccessor(format!(
            "{path}: TEXCOORD_0 должен быть FLOAT или normalized UNSIGNED_BYTE/UNSIGNED_SHORT"
        )));
    }
    if accessor.count != vertex_count {
        return Err(GltfError::InvalidAccessor(format!(
            "{path}: число TEXCOORD_0 {} не совпадает с числом вершин {vertex_count}",
            accessor.count
        )));
    }
    let flat = context.read_floats(accessor_index, AccessorShape::Vec2)?;
    let mut result = try_vec_capacity(vertex_count, "UV примитива")?;
    for chunk in flat.chunks_exact(2) {
        result.push([chunk[0], chunk[1]]);
    }
    Ok(result)
}

fn read_color_attribute(
    attributes: &[(String, Json)],
    context: &GltfContext<'_>,
    vertex_count: usize,
    path: &str,
) -> Result<Option<Vec<[f32; 4]>>, GltfError> {
    let Some(value) = json_field(attributes, "COLOR_0") else {
        return Ok(None);
    };
    let accessor_index = accessor_ref(
        value,
        &format!("{path}.attributes.COLOR_0"),
        context.accessors.len(),
    )?;
    let accessor = context.accessor(accessor_index)?;
    let shape = match accessor.shape {
        AccessorShape::Vec3 | AccessorShape::Vec4 => accessor.shape,
        _ => {
            return Err(GltfError::InvalidAccessor(format!(
                "{path}: COLOR_0 должен быть VEC3 или VEC4"
            )))
        }
    };
    let supported_component = accessor.component == ComponentKind::Float
        || (accessor.normalized
            && matches!(
                accessor.component,
                ComponentKind::UnsignedByte | ComponentKind::UnsignedShort
            ));
    if !supported_component {
        return Err(GltfError::InvalidAccessor(format!(
            "{path}: COLOR_0 должен быть FLOAT или normalized UNSIGNED_BYTE/UNSIGNED_SHORT"
        )));
    }
    if accessor.count != vertex_count {
        return Err(GltfError::InvalidAccessor(format!(
            "{path}: число COLOR_0 {} не совпадает с числом вершин {vertex_count}",
            accessor.count
        )));
    }
    let components = if shape == AccessorShape::Vec3 { 3 } else { 4 };
    let flat = context.read_floats(accessor_index, shape)?;
    let mut result = try_vec_capacity(vertex_count, "цвета примитива")?;
    for (color_index, chunk) in flat.chunks_exact(components).enumerate() {
        let color = if components == 3 {
            [chunk[0], chunk[1], chunk[2], 1.0]
        } else {
            [chunk[0], chunk[1], chunk[2], chunk[3]]
        };
        for (component_index, component) in color.iter().enumerate() {
            if !component.is_finite() {
                return Err(GltfError::NonFinite(format!(
                    "{path}: COLOR_0[{color_index}][{component_index}]"
                )));
            }
            if !(0.0..=1.0).contains(component) {
                return Err(GltfError::InvalidGltf(format!(
                    "{path}: COLOR_0[{color_index}][{component_index}]={component} вне диапазона [0, 1]"
                )));
            }
        }
        result.push(color);
    }
    if result.len() != vertex_count {
        return Err(GltfError::InvalidAccessor(format!(
            "{path}: число цветов {} не совпадает с числом вершин {vertex_count}",
            result.len()
        )));
    }
    Ok(Some(result))
}

fn read_tangent_attribute(
    attributes: &[(String, Json)],
    context: &GltfContext<'_>,
    vertex_count: usize,
    path: &str,
) -> Result<Option<Vec<[f32; 4]>>, GltfError> {
    let Some(value) = json_field(attributes, "TANGENT") else {
        return Ok(None);
    };
    let accessor_index = accessor_ref(
        value,
        &format!("{path}.attributes.TANGENT"),
        context.accessors.len(),
    )?;
    let accessor = context.accessor(accessor_index)?;
    if accessor.shape != AccessorShape::Vec4
        || accessor.component != ComponentKind::Float
        || accessor.normalized
    {
        return Err(GltfError::InvalidAccessor(format!(
            "{path}: TANGENT должен быть VEC4 FLOAT без normalized"
        )));
    }
    if accessor.count != vertex_count {
        return Err(GltfError::InvalidAccessor(format!(
            "{path}: число TANGENT {} не совпадает с числом вершин {vertex_count}",
            accessor.count
        )));
    }
    let flat = context.read_floats(accessor_index, AccessorShape::Vec4)?;
    let mut result = try_vec_capacity(vertex_count, "тангенты примитива")?;
    for (tangent_index, chunk) in flat.chunks_exact(4).enumerate() {
        let tangent = [chunk[0], chunk[1], chunk[2], chunk[3]];
        validate_gltf_tangent(&tangent, path, tangent_index)?;
        result.push(tangent);
    }
    if result.len() != vertex_count {
        return Err(GltfError::InvalidAccessor(format!(
            "{path}: число тангентов {} не совпадает с числом вершин {vertex_count}",
            result.len()
        )));
    }
    Ok(Some(result))
}

fn validate_gltf_tangent(
    tangent: &[f32; 4],
    path: &str,
    tangent_index: usize,
) -> Result<(), GltfError> {
    if tangent.iter().any(|component| !component.is_finite()) {
        return Err(GltfError::NonFinite(format!(
            "{path}: TANGENT[{tangent_index}]"
        )));
    }
    let [x, y, z, w] = *tangent;
    if w != 1.0 && w != -1.0 {
        return Err(GltfError::InvalidGltf(format!(
            "{path}: TANGENT[{tangent_index}].w={w} должен быть 1.0 или -1.0"
        )));
    }
    let length_squared =
        f64::from(x) * f64::from(x) + f64::from(y) * f64::from(y) + f64::from(z) * f64::from(z);
    let length = length_squared.sqrt();
    if !length.is_finite() || length <= f64::from(GA_EPSILON) {
        return Err(GltfError::InvalidGltf(format!(
            "{path}: TANGENT[{tangent_index}] имеет нулевой xyz"
        )));
    }
    Ok(())
}

fn build_primitive_indices(
    object: &[(String, Json)],
    path: &str,
    context: &GltfContext<'_>,
    mode: u32,
    vertex_count: usize,
) -> Result<Vec<u32>, GltfError> {
    let source = if let Some(value) = json_field(object, "indices") {
        let accessor_index =
            accessor_ref(value, &format!("{path}.indices"), context.accessors.len())?;
        let list = context.read_indices(accessor_index)?;
        for (position, &index) in list.iter().enumerate() {
            if usize::try_from(index).map_or(true, |value| value >= vertex_count) {
                return Err(GltfError::AccessorOutOfBounds(format!(
                    "{path}: индекс {index} в позиции {position} вне диапазона вершин {vertex_count}"
                )));
            }
        }
        list
    } else {
        let mut sequential = try_vec_capacity(vertex_count, "последовательные индексы")?;
        for index in 0..vertex_count {
            sequential.push(u32::try_from(index).map_err(|_| {
                GltfError::TooLarge(format!("{path}: последовательный индекс вне u32"))
            })?);
        }
        sequential
    };
    let indices = match mode {
        MODE_TRIANGLES => {
            if source.len() < 3 || source.len() % 3 != 0 {
                return Err(GltfError::InvalidGltf(format!(
                    "{path}: для TRIANGLES число индексов {} должно быть кратно 3 и не меньше 3",
                    source.len()
                )));
            }
            source
        }
        MODE_TRIANGLE_STRIP => triangulate_strip(&source, path)?,
        MODE_TRIANGLE_FAN => triangulate_fan(&source, path)?,
        other => return Err(GltfError::UnsupportedPrimitiveMode(other)),
    };
    ensure_count(
        indices.len(),
        context.limits.max_indices_per_mesh,
        "indices per mesh",
    )?;
    Ok(indices)
}

fn triangulate_strip(source: &[u32], path: &str) -> Result<Vec<u32>, GltfError> {
    if source.len() < 3 {
        return Err(GltfError::InvalidGltf(format!(
            "{path}: для TRIANGLE_STRIP нужно не менее 3 вершин"
        )));
    }
    let triangle_count = source.len() - 2;
    let output_len = triangle_count
        .checked_mul(3)
        .ok_or_else(|| GltfError::TooLarge(format!("{path}: переполнение числа индексов")))?;
    let mut output = try_vec_capacity(output_len, "индексы strip")?;
    for triangle in 0..triangle_count {
        let (a, b) = if triangle % 2 == 0 {
            (triangle, triangle + 1)
        } else {
            (triangle + 1, triangle)
        };
        output.push(source[a]);
        output.push(source[b]);
        output.push(source[triangle + 2]);
    }
    Ok(output)
}

fn triangulate_fan(source: &[u32], path: &str) -> Result<Vec<u32>, GltfError> {
    if source.len() < 3 {
        return Err(GltfError::InvalidGltf(format!(
            "{path}: для TRIANGLE_FAN нужно не менее 3 вершин"
        )));
    }
    let first = *source
        .first()
        .ok_or_else(|| GltfError::InvalidGltf(format!("{path}: пустой TRIANGLE_FAN")))?;
    let output_len = (source.len() - 2)
        .checked_mul(3)
        .ok_or_else(|| GltfError::TooLarge(format!("{path}: переполнение числа индексов")))?;
    let mut output = try_vec_capacity(output_len, "индексы fan")?;
    for index in 1..source.len().saturating_sub(1) {
        let current = *source.get(index).ok_or_else(|| {
            GltfError::InvalidGltf(format!("{path}: переполнение индекса TRIANGLE_FAN"))
        })?;
        let next = *source.get(index + 1).ok_or_else(|| {
            GltfError::InvalidGltf(format!("{path}: переполнение индекса TRIANGLE_FAN"))
        })?;
        output.push(first);
        output.push(current);
        output.push(next);
    }
    Ok(output)
}

fn compute_smooth_normals(
    positions: &[[f32; 3]],
    indices: &[u32],
) -> Result<Vec<[f32; 3]>, GltfError> {
    let mut accum = try_vec_capacity(positions.len(), "накопление нормалей")?;
    accum.resize(positions.len(), [0.0f64; 3]);
    for triangle in indices.chunks_exact(3) {
        let ia = usize::try_from(triangle[0]).unwrap_or(usize::MAX);
        let ib = usize::try_from(triangle[1]).unwrap_or(usize::MAX);
        let ic = usize::try_from(triangle[2]).unwrap_or(usize::MAX);
        let (Some(a), Some(b), Some(c)) = (positions.get(ia), positions.get(ib), positions.get(ic))
        else {
            continue;
        };
        let ab = [
            f64::from(b[0]) - f64::from(a[0]),
            f64::from(b[1]) - f64::from(a[1]),
            f64::from(b[2]) - f64::from(a[2]),
        ];
        let ac = [
            f64::from(c[0]) - f64::from(a[0]),
            f64::from(c[1]) - f64::from(a[1]),
            f64::from(c[2]) - f64::from(a[2]),
        ];
        let normal = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        for vertex in [ia, ib, ic] {
            if let Some(slot) = accum.get_mut(vertex) {
                slot[0] += normal[0];
                slot[1] += normal[1];
                slot[2] += normal[2];
            }
        }
    }
    let mut normals = try_vec_capacity(positions.len(), "нормали примитива")?;
    for sum in &accum {
        let length = (sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]).sqrt();
        let normal = if length.is_finite() && length > 1.0e-12 {
            [
                (sum[0] / length) as f32,
                (sum[1] / length) as f32,
                (sum[2] / length) as f32,
            ]
        } else {
            [0.0, 0.0, 1.0]
        };
        if normal.iter().all(|component| component.is_finite()) {
            normals.push(normal);
        } else {
            normals.push([0.0, 0.0, 1.0]);
        }
    }
    Ok(normals)
}

// ---------------------------------------------------------------------------
// Cameras
// ---------------------------------------------------------------------------

fn camera_field<'a>(
    object: &'a [(String, Json)],
    key: &str,
    path: &str,
) -> Result<&'a Json, GltfError> {
    json_field(object, key)
        .ok_or_else(|| GltfError::InvalidCamera(format!("{path}: отсутствует поле {key}")))
}

fn camera_number(object: &[(String, Json)], key: &str, path: &str) -> Result<f32, GltfError> {
    let value = camera_field(object, key, path)?;
    let field_path = format!("{path}.{key}");
    let number = match value {
        Json::Number(number) if number.is_finite() => *number,
        Json::Number(_) => return Err(GltfError::NonFinite(field_path)),
        _ => {
            return Err(GltfError::InvalidCamera(format!(
                "{field_path}: ожидается число"
            )))
        }
    };
    let converted = number as f32;
    if !converted.is_finite() {
        return Err(GltfError::NonFinite(format!(
            "{field_path}: значение {number} вне диапазона f32"
        )));
    }
    Ok(converted)
}

fn camera_optional_number(
    object: &[(String, Json)],
    key: &str,
    path: &str,
) -> Result<Option<f32>, GltfError> {
    if json_field(object, key).is_none() {
        return Ok(None);
    }
    Ok(Some(camera_number(object, key, path)?))
}

fn parse_cameras(
    root: &[(String, Json)],
    limits: &GltfLimits,
) -> Result<Vec<GltfCamera>, GltfError> {
    let entries = optional_array(root, "cameras", "корень")?;
    ensure_count(entries.len(), limits.max_cameras, "cameras")?;
    let mut cameras = try_vec_capacity(entries.len(), "cameras")?;
    for (index, entry) in entries.iter().enumerate() {
        let path = format!("cameras[{index}]");
        let object = json_object(entry, &path)?;
        let name = match json_field(object, "name") {
            None => None,
            Some(value) => {
                let text = match value {
                    Json::String(text) => text.as_str(),
                    _ => {
                        return Err(GltfError::InvalidCamera(format!(
                            "{path}.name: ожидается строка"
                        )))
                    }
                };
                ensure_string_len(text, "camera name", limits)?;
                Some(text.to_owned())
            }
        };
        let type_value = match json_field(object, "type") {
            None => {
                return Err(GltfError::InvalidCamera(format!(
                    "{path}: отсутствует поле type"
                )))
            }
            Some(Json::String(text)) => text.as_str(),
            Some(_) => {
                return Err(GltfError::InvalidCamera(format!(
                    "{path}.type: ожидается строка"
                )))
            }
        };
        let has_perspective = json_field(object, "perspective").is_some();
        let has_orthographic = json_field(object, "orthographic").is_some();
        if has_perspective && has_orthographic {
            return Err(GltfError::InvalidCamera(format!(
                "{path}: нельзя одновременно задавать perspective и orthographic"
            )));
        }
        let kind = match type_value {
            "perspective" => {
                if !has_perspective {
                    return Err(GltfError::InvalidCamera(format!(
                        "{path}: отсутствует объект perspective"
                    )));
                }
                parse_perspective_camera(object, &path)?
            }
            "orthographic" => {
                if !has_orthographic {
                    return Err(GltfError::InvalidCamera(format!(
                        "{path}: отсутствует объект orthographic"
                    )));
                }
                parse_orthographic_camera(object, &path)?
            }
            other => return Err(GltfError::UnsupportedCameraType(other.to_owned())),
        };
        cameras.push(GltfCamera { name, kind });
    }
    Ok(cameras)
}

fn camera_kind_object<'a>(
    object: &'a [(String, Json)],
    key: &str,
    path: &str,
) -> Result<&'a [(String, Json)], GltfError> {
    let kind_path = format!("{path}.{key}");
    let value = camera_field(object, key, path)?;
    value
        .as_object()
        .ok_or_else(|| GltfError::InvalidCamera(format!("{kind_path}: ожидается JSON-объект")))
}

fn parse_perspective_camera(
    object: &[(String, Json)],
    path: &str,
) -> Result<GltfCameraKind, GltfError> {
    let perspective_path = format!("{path}.perspective");
    let perspective = camera_kind_object(object, "perspective", path)?;
    let yfov = camera_number(perspective, "yfov", &perspective_path)?;
    if yfov <= 0.0 || yfov > std::f32::consts::PI {
        return Err(GltfError::InvalidCamera(format!(
            "{perspective_path}.yfov={yfov} должен быть в диапазоне (0, PI]"
        )));
    }
    let znear = camera_number(perspective, "znear", &perspective_path)?;
    if znear <= 0.0 {
        return Err(GltfError::InvalidCamera(format!(
            "{perspective_path}.znear={znear} должен быть положительным"
        )));
    }
    let aspect_ratio = camera_optional_number(perspective, "aspectRatio", &perspective_path)?;
    if let Some(aspect) = aspect_ratio {
        if aspect <= 0.0 {
            return Err(GltfError::InvalidCamera(format!(
                "{perspective_path}.aspectRatio={aspect} должен быть положительным"
            )));
        }
    }
    let zfar = camera_optional_number(perspective, "zfar", &perspective_path)?;
    if let Some(far) = zfar {
        if far <= znear {
            return Err(GltfError::InvalidCamera(format!(
                "{perspective_path}.zfar={far} должен быть больше znear={znear}"
            )));
        }
    }
    Ok(GltfCameraKind::Perspective {
        yfov,
        aspect_ratio,
        znear,
        zfar,
    })
}

fn parse_orthographic_camera(
    object: &[(String, Json)],
    path: &str,
) -> Result<GltfCameraKind, GltfError> {
    let orthographic_path = format!("{path}.orthographic");
    let orthographic = camera_kind_object(object, "orthographic", path)?;
    let xmag = camera_number(orthographic, "xmag", &orthographic_path)?;
    if xmag <= 0.0 {
        return Err(GltfError::InvalidCamera(format!(
            "{orthographic_path}.xmag={xmag} должен быть положительным"
        )));
    }
    let ymag = camera_number(orthographic, "ymag", &orthographic_path)?;
    if ymag <= 0.0 {
        return Err(GltfError::InvalidCamera(format!(
            "{orthographic_path}.ymag={ymag} должен быть положительным"
        )));
    }
    let znear = camera_number(orthographic, "znear", &orthographic_path)?;
    if znear < 0.0 {
        return Err(GltfError::InvalidCamera(format!(
            "{orthographic_path}.znear={znear} должен быть неотрицательным"
        )));
    }
    let zfar = camera_number(orthographic, "zfar", &orthographic_path)?;
    if zfar <= znear {
        return Err(GltfError::InvalidCamera(format!(
            "{orthographic_path}.zfar={zfar} должен быть больше znear={znear}"
        )));
    }
    Ok(GltfCameraKind::Orthographic {
        xmag,
        ymag,
        znear,
        zfar,
    })
}

// ---------------------------------------------------------------------------
// Nodes and scenes summary
// ---------------------------------------------------------------------------

fn parse_nodes(
    root: &[(String, Json)],
    mesh_count: usize,
    camera_count: usize,
    limits: &GltfLimits,
) -> Result<Vec<GltfNode>, GltfError> {
    let entries = optional_array(root, "nodes", "корень")?;
    ensure_count(entries.len(), limits.max_nodes, "nodes")?;
    let node_count = entries.len();
    let mut nodes = try_vec_capacity(node_count, "nodes")?;
    for (index, entry) in entries.iter().enumerate() {
        let path = format!("nodes[{index}]");
        let object = json_object(entry, &path)?;
        let name = match json_field(object, "name") {
            None => String::new(),
            Some(value) => {
                let text = json_string(value, &format!("{path}.name"))?;
                ensure_string_len(text, "node name", limits)?;
                text.to_owned()
            }
        };
        let mesh = match json_field(object, "mesh") {
            None => None,
            Some(mesh_value) => {
                let raw = json_u64(mesh_value, &format!("{path}.mesh"))?;
                let mesh_index = usize::try_from(raw)
                    .map_err(|_| GltfError::InvalidGltf(format!("{path}.mesh вне диапазона")))?;
                if mesh_index >= mesh_count {
                    return Err(GltfError::InvalidGltf(format!(
                        "{path}.mesh {mesh_index} вне диапазона мешей {mesh_count}"
                    )));
                }
                Some(mesh_index)
            }
        };
        let skin = match json_field(object, "skin") {
            None => None,
            Some(skin_value) => {
                let raw = json_u64(skin_value, &format!("{path}.skin"))?;
                let skin_index = usize::try_from(raw)
                    .map_err(|_| GltfError::InvalidGltf(format!("{path}.skin вне диапазона")))?;
                if mesh.is_none() {
                    return Err(GltfError::InvalidGltf(format!(
                        "{path}.skin: по спецификации glTF skin требует mesh у того же узла"
                    )));
                }
                Some(skin_index)
            }
        };
        let camera = match json_field(object, "camera") {
            None => None,
            Some(camera_value) => {
                let raw = json_u64(camera_value, &format!("{path}.camera"))?;
                let camera_index = usize::try_from(raw)
                    .map_err(|_| GltfError::InvalidGltf(format!("{path}.camera вне диапазона")))?;
                if camera_index >= camera_count {
                    return Err(GltfError::InvalidGltf(format!(
                        "{path}.camera {camera_index} вне диапазона камер {camera_count}"
                    )));
                }
                Some(camera_index)
            }
        };
        let mut children = Vec::new();
        if let Some(children_value) = json_field(object, "children") {
            let child_entries = children_value.as_array().ok_or_else(|| {
                GltfError::InvalidGltf(format!("{path}.children: ожидается массив"))
            })?;
            ensure_count(child_entries.len(), limits.max_nodes, "node children")?;
            children = try_vec_capacity(child_entries.len(), "node children")?;
            for (position, child) in child_entries.iter().enumerate() {
                let raw = json_u64(child, &format!("{path}.children[{position}]"))?;
                let child_index = usize::try_from(raw).map_err(|_| {
                    GltfError::InvalidGltf(format!("{path}.children[{position}] вне диапазона"))
                })?;
                if child_index >= node_count {
                    return Err(GltfError::InvalidGltf(format!(
                        "{path}.children[{position}] {child_index} вне диапазона узлов {node_count}"
                    )));
                }
                children.push(child_index);
            }
        }
        let transform = parse_node_transform(object, &path)?;
        nodes.push(GltfNode {
            name,
            children,
            parent: None,
            mesh,
            skin,
            camera,
            transform,
        });
    }
    link_and_validate_nodes(&mut nodes, limits)?;
    Ok(nodes)
}

fn validate_node_skin_references(nodes: &[GltfNode], skin_count: usize) -> Result<(), GltfError> {
    for (index, node) in nodes.iter().enumerate() {
        if let Some(skin) = node.skin {
            if node.mesh.is_none() {
                return Err(GltfError::InvalidGltf(format!(
                    "nodes[{index}].skin: по спецификации glTF skin требует mesh у того же узла"
                )));
            }
            if skin >= skin_count {
                return Err(GltfError::InvalidGltf(format!(
                    "nodes[{index}].skin {skin} вне диапазона скинов {skin_count}"
                )));
            }
        }
    }
    Ok(())
}

fn link_and_validate_nodes(nodes: &mut [GltfNode], limits: &GltfLimits) -> Result<(), GltfError> {
    let node_count = nodes.len();
    for parent in 0..node_count {
        let child_count = nodes.get(parent).map_or(0, |node| node.children.len());
        for position in 0..child_count {
            let child = nodes
                .get(parent)
                .and_then(|node| node.children.get(position))
                .copied()
                .ok_or_else(|| {
                    GltfError::InvalidGltf(format!(
                        "nodes[{parent}].children[{position}] недоступен"
                    ))
                })?;
            if child == parent {
                return Err(GltfError::InvalidGltf(format!(
                    "nodes[{parent}]: узел не может быть собственным потомком"
                )));
            }
            let child_node = nodes.get_mut(child).ok_or_else(|| {
                GltfError::InvalidGltf(format!(
                    "nodes[{parent}].children[{position}] вне диапазона"
                ))
            })?;
            if child_node.parent.is_some() {
                return Err(GltfError::InvalidGltf(format!(
                    "nodes[{child}]: узел имеет несколько родителей или повторяется в children"
                )));
            }
            child_node.parent = Some(parent);
        }
    }
    let mut visited = try_vec_capacity(node_count, "nodes visited")?;
    visited.resize(node_count, false);
    let mut stack = try_vec_capacity(node_count, "nodes stack")?;
    for index in (0..node_count).rev() {
        if nodes.get(index).is_some_and(|node| node.parent.is_none()) {
            stack.push((index, 0usize));
        }
    }
    let mut visited_count = 0usize;
    while let Some((index, depth)) = stack.pop() {
        if depth > limits.max_node_depth {
            return Err(GltfError::LimitExceeded {
                what: "node depth",
                value: depth,
                limit: limits.max_node_depth,
            });
        }
        let slot = visited.get_mut(index).ok_or_else(|| {
            GltfError::InvalidGltf(format!("nodes[{index}]: индекс вне диапазона"))
        })?;
        if *slot {
            return Err(GltfError::InvalidGltf(format!(
                "nodes[{index}]: цикл или повторное посещение"
            )));
        }
        *slot = true;
        visited_count += 1;
        let children = &nodes
            .get(index)
            .ok_or_else(|| GltfError::InvalidGltf(format!("nodes[{index}] недоступен")))?
            .children;
        let child_depth = depth.checked_add(1).ok_or(GltfError::LimitExceeded {
            what: "node depth",
            value: usize::MAX,
            limit: limits.max_node_depth,
        })?;
        for child in children.iter().rev() {
            stack.push((*child, child_depth));
        }
    }
    if visited_count != node_count {
        return Err(GltfError::InvalidGltf(
            "иерархия nodes содержит цикл".into(),
        ));
    }
    Ok(())
}

fn parse_node_transform(
    object: &[(String, Json)],
    path: &str,
) -> Result<Option<GltfNodeTransform>, GltfError> {
    let matrix_value = json_field(object, "matrix");
    let has_trs = ["translation", "rotation", "scale"]
        .iter()
        .any(|key| json_field(object, key).is_some());
    if matrix_value.is_some() && has_trs {
        return Err(GltfError::InvalidGltf(format!(
            "{path}: нельзя одновременно задавать matrix и translation/rotation/scale"
        )));
    }
    if let Some(value) = matrix_value {
        let raw: [f32; 16] = parse_f32_array::<16>(value, &format!("{path}.matrix"))?;
        if raw[3] != 0.0 || raw[7] != 0.0 || raw[11] != 0.0 || raw[15] != 1.0 {
            return Err(GltfError::InvalidGltf(format!(
                "{path}.matrix: нижняя строка аффинной матрицы должна быть [0, 0, 0, 1]"
            )));
        }
        let mut matrix = [[0.0f32; 4]; 4];
        for column in 0..4 {
            for row in 0..4 {
                matrix[row][column] = raw[column * 4 + row];
            }
        }
        return Ok(Some(GltfNodeTransform::Matrix(matrix)));
    }
    if !has_trs {
        return Ok(None);
    }
    let translation = match json_field(object, "translation") {
        None => [0.0f32; 3],
        Some(value) => parse_f32_array::<3>(value, &format!("{path}.translation"))?,
    };
    let rotation = match json_field(object, "rotation") {
        None => [0.0, 0.0, 0.0, 1.0],
        Some(value) => parse_f32_array::<4>(value, &format!("{path}.rotation"))?,
    };
    let magnitude_squared = rotation
        .iter()
        .map(|component| f64::from(*component) * f64::from(*component))
        .sum::<f64>();
    if !magnitude_squared.is_finite() || magnitude_squared <= 1.0e-12 {
        return Err(GltfError::InvalidGltf(format!(
            "{path}.rotation: вырожденный кватернион"
        )));
    }
    let scale = match json_field(object, "scale") {
        None => [1.0f32; 3],
        Some(value) => parse_f32_array::<3>(value, &format!("{path}.scale"))?,
    };
    Ok(Some(GltfNodeTransform::Trs {
        translation,
        rotation,
        scale,
    }))
}

fn parse_f32_array<const N: usize>(value: &Json, path: &str) -> Result<[f32; N], GltfError> {
    let items = value
        .as_array()
        .ok_or_else(|| GltfError::InvalidGltf(format!("{path}: ожидается массив")))?;
    if items.len() != N {
        return Err(GltfError::InvalidGltf(format!(
            "{path}: ожидается {N} чисел, получено {}",
            items.len()
        )));
    }
    let mut output = [0.0f32; N];
    for (index, item) in items.iter().enumerate() {
        let number = match item {
            Json::Number(number) if number.is_finite() => *number,
            Json::Number(_) => {
                return Err(GltfError::NonFinite(format!("{path}[{index}]: NaN/Inf")));
            }
            _ => {
                return Err(GltfError::InvalidGltf(format!(
                    "{path}[{index}]: ожидается число"
                )));
            }
        };
        let converted = number as f32;
        if !converted.is_finite() {
            return Err(GltfError::NonFinite(format!(
                "{path}[{index}]: значение {number} вне диапазона f32"
            )));
        }
        output[index] = converted;
    }
    Ok(output)
}

fn parse_scenes(
    root: &[(String, Json)],
    nodes: &[GltfNode],
    limits: &GltfLimits,
) -> Result<(Vec<GltfScene>, Option<usize>), GltfError> {
    let entries = optional_array(root, "scenes", "корень")?;
    ensure_count(entries.len(), limits.max_scenes, "scenes")?;
    let node_count = nodes.len();
    let mut scenes = try_vec_capacity(entries.len(), "scenes")?;
    for (index, entry) in entries.iter().enumerate() {
        let path = format!("scenes[{index}]");
        let object = json_object(entry, &path)?;
        let name = match json_field(object, "name") {
            None => None,
            Some(value) => {
                let text = json_string(value, &format!("{path}.name"))?;
                ensure_string_len(text, "scene name", limits)?;
                Some(text.to_owned())
            }
        };
        let mut roots = Vec::new();
        if let Some(nodes_value) = json_field(object, "nodes") {
            let scene_nodes = nodes_value
                .as_array()
                .ok_or_else(|| GltfError::InvalidGltf(format!("{path}.nodes: ожидается массив")))?;
            ensure_count(scene_nodes.len(), limits.max_nodes, "scene nodes")?;
            roots = try_vec_capacity(scene_nodes.len(), "scene roots")?;
            for (position, node) in scene_nodes.iter().enumerate() {
                let raw = json_u64(node, &format!("{path}.nodes[{position}]"))?;
                let node_index = usize::try_from(raw).map_err(|_| {
                    GltfError::InvalidGltf(format!("{path}.nodes[{position}] вне диапазона"))
                })?;
                let parsed = nodes.get(node_index).ok_or_else(|| {
                    GltfError::InvalidGltf(format!(
                        "{path}.nodes[{position}] {node_index} вне диапазона узлов {node_count}"
                    ))
                })?;
                if parsed.parent.is_some() {
                    return Err(GltfError::InvalidGltf(format!(
                        "{path}.nodes[{position}]: узел {node_index} не является корневым"
                    )));
                }
                roots.push(node_index);
            }
            let mut sorted = try_vec_capacity(roots.len(), "scene root flags")?;
            sorted.extend_from_slice(&roots);
            sorted.sort_unstable();
            if sorted.windows(2).any(|pair| pair[0] == pair[1]) {
                return Err(GltfError::InvalidGltf(format!(
                    "{path}.nodes: повторяющийся корневой узел"
                )));
            }
        }
        scenes.push(GltfScene { name, roots });
    }
    let scene_count = scenes.len();
    let default_scene = match json_field(root, "scene") {
        None => None,
        Some(value) => {
            let raw = json_u64(value, "scene")?;
            let index = usize::try_from(raw)
                .map_err(|_| GltfError::InvalidGltf("scene вне диапазона".into()))?;
            if index >= scene_count {
                return Err(GltfError::InvalidGltf(format!(
                    "scene {index} вне диапазона сцен {scene_count}"
                )));
            }
            Some(index)
        }
    };
    Ok((scenes, default_scene))
}

fn parse_skins(
    root: &[(String, Json)],
    context: &GltfContext<'_>,
    node_count: usize,
    limits: &GltfLimits,
) -> Result<Vec<GltfSkin>, GltfError> {
    let entries = optional_array(root, "skins", "корень")?;
    ensure_count(entries.len(), limits.max_skins, "skins")?;
    let mut skins = try_vec_capacity(entries.len(), "skins")?;
    for (index, entry) in entries.iter().enumerate() {
        skins.push(parse_skin(entry, index, context, node_count, limits)?);
    }
    Ok(skins)
}

fn parse_skin(
    value: &Json,
    index: usize,
    context: &GltfContext<'_>,
    node_count: usize,
    limits: &GltfLimits,
) -> Result<GltfSkin, GltfError> {
    let path = format!("skins[{index}]");
    let object = json_object(value, &path)?;
    let name = match json_field(object, "name") {
        None => String::new(),
        Some(value) => {
            let text = json_string(value, &format!("{path}.name"))?;
            ensure_string_len(text, "skin name", limits)?;
            text.to_owned()
        }
    };
    let joints_value = json_field(object, "joints")
        .ok_or_else(|| GltfError::InvalidSkin(format!("{path}: отсутствует поле joints")))?;
    let joint_entries = joints_value
        .as_array()
        .ok_or_else(|| GltfError::InvalidSkin(format!("{path}.joints: ожидается массив")))?;
    if joint_entries.is_empty() {
        return Err(GltfError::InvalidSkin(format!(
            "{path}.joints: требуется хотя бы один сустав"
        )));
    }
    ensure_count(joint_entries.len(), limits.max_skin_joints, "skin joints")?;
    let mut joints = try_vec_capacity(joint_entries.len(), "skin joints")?;
    let mut seen = try_vec_capacity(node_count, "skin joint flags")?;
    seen.resize(node_count, false);
    for (position, entry) in joint_entries.iter().enumerate() {
        let raw = json_u64(entry, &format!("{path}.joints[{position}]"))?;
        let joint = usize::try_from(raw).map_err(|_| {
            GltfError::InvalidSkin(format!("{path}.joints[{position}] вне диапазона"))
        })?;
        if joint >= node_count {
            return Err(GltfError::InvalidSkin(format!(
                "{path}.joints[{position}] {joint} вне диапазона узлов {node_count}"
            )));
        }
        let slot = seen.get_mut(joint).ok_or_else(|| {
            GltfError::InvalidSkin(format!("{path}.joints[{position}] вне диапазона"))
        })?;
        if *slot {
            return Err(GltfError::InvalidSkin(format!(
                "{path}.joints: сустав {joint} указан повторно"
            )));
        }
        *slot = true;
        joints.push(joint);
    }
    let skeleton = match json_field(object, "skeleton") {
        None => None,
        Some(value) => {
            let raw = json_u64(value, &format!("{path}.skeleton"))?;
            let node = usize::try_from(raw)
                .map_err(|_| GltfError::InvalidSkin(format!("{path}.skeleton вне диапазона")))?;
            if node >= node_count {
                return Err(GltfError::InvalidSkin(format!(
                    "{path}.skeleton {node} вне диапазона узлов {node_count}"
                )));
            }
            Some(node)
        }
    };
    let inverse_bind_matrices =
        parse_skin_inverse_bind_matrices(object, &path, joints.len(), context)?;
    Ok(GltfSkin {
        name,
        joints,
        skeleton,
        inverse_bind_matrices,
    })
}

fn parse_skin_inverse_bind_matrices(
    object: &[(String, Json)],
    path: &str,
    joint_count: usize,
    context: &GltfContext<'_>,
) -> Result<Vec<[[f32; 4]; 4]>, GltfError> {
    let Some(value) = json_field(object, "inverseBindMatrices") else {
        let mut matrices = try_vec_capacity(joint_count, "inverse bind matrices")?;
        for _ in 0..joint_count {
            matrices.push(identity_matrix4());
        }
        return Ok(matrices);
    };
    let accessor_index = accessor_ref(
        value,
        &format!("{path}.inverseBindMatrices"),
        context.accessors.len(),
    )?;
    let accessor = context.accessor(accessor_index)?;
    if accessor.shape != AccessorShape::Mat4
        || accessor.component != ComponentKind::Float
        || accessor.normalized
    {
        return Err(GltfError::InvalidSkin(format!(
            "{path}.inverseBindMatrices: требуется MAT4 FLOAT без normalized"
        )));
    }
    if accessor.count != joint_count {
        return Err(GltfError::InvalidSkin(format!(
            "{path}.inverseBindMatrices: count {} не равен числу суставов {joint_count}",
            accessor.count
        )));
    }
    let flat = context.read_floats(accessor_index, AccessorShape::Mat4)?;
    let expected = joint_count
        .checked_mul(16)
        .ok_or_else(|| GltfError::TooLarge(format!("{path}: переполнение числа матриц")))?;
    if flat.len() != expected {
        return Err(GltfError::InvalidSkin(format!(
            "{path}.inverseBindMatrices: получено {} значений вместо {expected}",
            flat.len()
        )));
    }
    let mut matrices = try_vec_capacity(joint_count, "inverse bind matrices")?;
    for joint_index in 0..joint_count {
        let base = joint_index * 16;
        let mut matrix = [[0.0f32; 4]; 4];
        for column in 0..4 {
            for row in 0..4 {
                matrix[row][column] = flat[base + column * 4 + row];
            }
        }
        matrices.push(matrix);
    }
    Ok(matrices)
}

fn validate_animation_times(times: &[f32], path: &str) -> Result<(), GltfError> {
    if times.is_empty() {
        return Err(GltfError::InvalidAnimation(format!(
            "{path}: пустой список времён"
        )));
    }
    let mut previous: Option<f32> = None;
    for (index, &time) in times.iter().enumerate() {
        if !time.is_finite() {
            return Err(GltfError::NonFinite(format!(
                "{path}[{index}]: NaN/Inf во времени"
            )));
        }
        if time < 0.0 {
            return Err(GltfError::InvalidAnimation(format!(
                "{path}[{index}]: отрицательное время {time}"
            )));
        }
        if let Some(previous_time) = previous {
            if time <= previous_time {
                return Err(GltfError::InvalidAnimation(format!(
                    "{path}[{index}]: время {time} не строго возрастает после {previous_time}"
                )));
            }
        }
        previous = Some(time);
    }
    Ok(())
}

fn parse_animation_interpolation(
    name: &str,
    limits: &GltfLimits,
) -> Result<GltfInterpolation, GltfError> {
    ensure_string_len(name, "animation interpolation", limits)?;
    match name {
        "LINEAR" => Ok(GltfInterpolation::Linear),
        "STEP" => Ok(GltfInterpolation::Step),
        "CUBICSPLINE" => Ok(GltfInterpolation::CubicSpline),
        other => Err(GltfError::UnsupportedAnimationInterpolation(
            other.to_owned(),
        )),
    }
}

struct ParsedAnimationSampler {
    interpolation: GltfInterpolation,
    shape: AccessorShape,
    times: Vec<f32>,
    values: Vec<f32>,
}

fn parse_animations(
    root: &[(String, Json)],
    context: &GltfContext<'_>,
    node_count: usize,
    limits: &GltfLimits,
) -> Result<Vec<GltfAnimation>, GltfError> {
    let entries = optional_array(root, "animations", "корень")?;
    ensure_count(entries.len(), limits.max_animations, "animations")?;
    let mut animations = try_vec_capacity(entries.len(), "animations")?;
    for (index, entry) in entries.iter().enumerate() {
        animations.push(parse_animation(entry, index, context, node_count, limits)?);
    }
    Ok(animations)
}

fn parse_animation(
    value: &Json,
    index: usize,
    context: &GltfContext<'_>,
    node_count: usize,
    limits: &GltfLimits,
) -> Result<GltfAnimation, GltfError> {
    let path = format!("animations[{index}]");
    let object = json_object(value, &path)?;
    let name = match json_field(object, "name") {
        None => String::new(),
        Some(value) => {
            let text = json_string(value, &format!("{path}.name"))?;
            ensure_string_len(text, "animation name", limits)?;
            text.to_owned()
        }
    };
    let samplers = parse_animation_samplers(object, &path, context, limits)?;
    let channels = parse_animation_channels(object, &path, &samplers, node_count, limits)?;
    Ok(GltfAnimation { name, channels })
}

fn parse_animation_samplers(
    object: &[(String, Json)],
    path: &str,
    context: &GltfContext<'_>,
    limits: &GltfLimits,
) -> Result<Vec<ParsedAnimationSampler>, GltfError> {
    let samplers_value = json_required(object, "samplers", path)?;
    let sampler_entries = samplers_value
        .as_array()
        .ok_or_else(|| GltfError::InvalidAnimation(format!("{path}.samplers: ожидается массив")))?;
    ensure_count(
        sampler_entries.len(),
        limits.max_animation_samplers,
        "animation samplers",
    )?;
    if sampler_entries.is_empty() {
        return Err(GltfError::InvalidAnimation(format!(
            "{path}.samplers: список не может быть пустым"
        )));
    }
    let mut samplers = try_vec_capacity(sampler_entries.len(), "animation samplers")?;
    for (sampler_index, entry) in sampler_entries.iter().enumerate() {
        samplers.push(parse_animation_sampler(
            entry,
            path,
            sampler_index,
            context,
            limits,
        )?);
    }
    Ok(samplers)
}

fn parse_animation_sampler(
    entry: &Json,
    animation_path: &str,
    sampler_index: usize,
    context: &GltfContext<'_>,
    limits: &GltfLimits,
) -> Result<ParsedAnimationSampler, GltfError> {
    let sampler_path = format!("{animation_path}.samplers[{sampler_index}]");
    let sampler_object = json_object(entry, &sampler_path)?;
    let interpolation = match json_field(sampler_object, "interpolation") {
        None => GltfInterpolation::Linear,
        Some(value) => parse_animation_interpolation(
            json_string(value, &format!("{sampler_path}.interpolation"))?,
            limits,
        )?,
    };
    let input_index = accessor_ref(
        json_required(sampler_object, "input", &sampler_path)?,
        &format!("{sampler_path}.input"),
        context.accessors.len(),
    )?;
    let input_accessor = context.accessor(input_index)?;
    if input_accessor.shape != AccessorShape::Scalar
        || input_accessor.component != ComponentKind::Float
        || input_accessor.normalized
    {
        return Err(GltfError::InvalidAnimation(format!(
            "{sampler_path}.input: требуется SCALAR FLOAT без normalized"
        )));
    }
    let times = context.read_floats(input_index, AccessorShape::Scalar)?;
    ensure_count(
        times.len(),
        limits.max_animation_keyframes,
        "animation keyframes",
    )?;
    validate_animation_times(&times, &format!("{sampler_path}.input"))?;
    let output_index = accessor_ref(
        json_required(sampler_object, "output", &sampler_path)?,
        &format!("{sampler_path}.output"),
        context.accessors.len(),
    )?;
    let output_accessor = context.accessor(output_index)?;
    if output_accessor.normalized
        || output_accessor.component != ComponentKind::Float
        || !matches!(
            output_accessor.shape,
            AccessorShape::Vec3 | AccessorShape::Vec4
        )
    {
        return Err(GltfError::InvalidAnimation(format!(
            "{sampler_path}.output: требуется VEC3 или VEC4 FLOAT без normalized"
        )));
    }
    let expected_count = times
        .len()
        .checked_mul(interpolation.count_multiplier())
        .ok_or_else(|| GltfError::TooLarge(format!("{sampler_path}: переполнение числа ключей")))?;
    if output_accessor.count != expected_count {
        return Err(GltfError::InvalidAnimation(format!(
            "{sampler_path}.output: count {} не равен times*{} ({expected_count})",
            output_accessor.count,
            interpolation.count_multiplier()
        )));
    }
    let value_count = expected_count
        .checked_mul(output_accessor.shape.components())
        .ok_or_else(|| {
            GltfError::TooLarge(format!("{sampler_path}: переполнение числа значений"))
        })?;
    ensure_count(value_count, limits.max_animation_values, "animation values")?;
    let values = context.read_floats(output_index, output_accessor.shape)?;
    if values.len() != value_count {
        return Err(GltfError::InvalidAnimation(format!(
            "{sampler_path}.output: получено {} значений вместо {value_count}",
            values.len()
        )));
    }
    Ok(ParsedAnimationSampler {
        interpolation,
        shape: output_accessor.shape,
        times,
        values,
    })
}

fn parse_animation_channels(
    object: &[(String, Json)],
    path: &str,
    samplers: &[ParsedAnimationSampler],
    node_count: usize,
    limits: &GltfLimits,
) -> Result<Vec<GltfAnimationChannel>, GltfError> {
    let channels_value = json_required(object, "channels", path)?;
    let channel_entries = channels_value
        .as_array()
        .ok_or_else(|| GltfError::InvalidAnimation(format!("{path}.channels: ожидается массив")))?;
    ensure_count(
        channel_entries.len(),
        limits.max_animation_channels,
        "animation channels",
    )?;
    if channel_entries.is_empty() {
        return Err(GltfError::InvalidAnimation(format!(
            "{path}.channels: список не может быть пустым"
        )));
    }
    let mut channels = try_vec_capacity(channel_entries.len(), "animation channels")?;
    let mut channel_keys = try_vec_capacity(channel_entries.len(), "animation channel keys")?;
    for (channel_index, entry) in channel_entries.iter().enumerate() {
        let channel = parse_animation_channel(entry, path, channel_index, samplers, node_count)?;
        channel_keys.push((channel.target_node, channel.path.key_code()));
        channels.push(channel);
    }
    channel_keys.sort_unstable();
    for pair in channel_keys.windows(2) {
        if pair[0] == pair[1] {
            return Err(GltfError::InvalidAnimation(format!(
                "{path}: повторяющийся канал node={} пути",
                pair[0].0
            )));
        }
    }
    Ok(channels)
}

fn parse_animation_channel(
    entry: &Json,
    animation_path: &str,
    channel_index: usize,
    samplers: &[ParsedAnimationSampler],
    node_count: usize,
) -> Result<GltfAnimationChannel, GltfError> {
    let channel_path = format!("{animation_path}.channels[{channel_index}]");
    let channel_object = json_object(entry, &channel_path)?;
    let sampler_raw = json_u64(
        json_required(channel_object, "sampler", &channel_path)?,
        &format!("{channel_path}.sampler"),
    )?;
    let sampler_index = usize::try_from(sampler_raw).map_err(|_| {
        GltfError::InvalidAnimation(format!("{channel_path}.sampler вне диапазона"))
    })?;
    let sampler = samplers.get(sampler_index).ok_or_else(|| {
        GltfError::InvalidAnimation(format!(
            "{channel_path}.sampler {sampler_index} вне диапазона {}",
            samplers.len()
        ))
    })?;
    let target_path = format!("{channel_path}.target");
    let target_object = json_object(
        json_required(channel_object, "target", &channel_path)?,
        &target_path,
    )?;
    let node_raw = json_u64(
        json_required(target_object, "node", &target_path)?,
        &format!("{target_path}.node"),
    )?;
    let target_node = usize::try_from(node_raw)
        .map_err(|_| GltfError::InvalidAnimation(format!("{target_path}.node вне диапазона")))?;
    if target_node >= node_count {
        return Err(GltfError::InvalidAnimation(format!(
            "{target_path}.node {target_node} вне диапазона узлов {node_count}"
        )));
    }
    let path_name = json_string(
        json_required(target_object, "path", &target_path)?,
        &format!("{target_path}.path"),
    )?;
    let animation_path = match path_name {
        "translation" => GltfAnimationPath::Translation,
        "rotation" => GltfAnimationPath::Rotation,
        "scale" => GltfAnimationPath::Scale,
        other => {
            return Err(GltfError::InvalidAnimation(format!(
                "{target_path}.path {other:?} не поддерживается"
            )));
        }
    };
    if sampler.shape != animation_path.shape() {
        return Err(GltfError::InvalidAnimation(format!(
            "{channel_path}: форма output {:?} не соответствует пути {:?}",
            sampler.shape, animation_path
        )));
    }
    let mut times = try_vec_capacity(sampler.times.len(), "animation channel times")?;
    times.extend_from_slice(&sampler.times);
    let mut values = try_vec_capacity(sampler.values.len(), "animation channel values")?;
    values.extend_from_slice(&sampler.values);
    Ok(GltfAnimationChannel {
        target_node,
        path: animation_path,
        interpolation: sampler.interpolation,
        times,
        values,
    })
}

fn identity_matrix4() -> [[f32; 4]; 4] {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn validate_matrix4_finite(matrix: &[[f32; 4]; 4]) -> Result<(), GltfError> {
    for (row_index, row) in matrix.iter().enumerate() {
        for (column_index, value) in row.iter().enumerate() {
            if !value.is_finite() {
                return Err(GltfError::NonFinite(format!(
                    "матрица [{row_index}][{column_index}] содержит NaN/Inf"
                )));
            }
        }
    }
    Ok(())
}

fn trs_to_matrix(
    translation: [f32; 3],
    rotation: [f32; 4],
    scale: [f32; 3],
) -> Result<[[f32; 4]; 4], GltfError> {
    let magnitude_squared = rotation
        .iter()
        .map(|component| f64::from(*component) * f64::from(*component))
        .sum::<f64>();
    if !magnitude_squared.is_finite() {
        return Err(GltfError::NonFinite(
            "кватернион трансформа содержит NaN/Inf".into(),
        ));
    }
    let length = magnitude_squared.sqrt();
    if length <= 1.0e-6 {
        return Err(GltfError::InvalidGltf(
            "кватернион трансформа вырожден".into(),
        ));
    }
    let x = f64::from(rotation[0]) / length;
    let y = f64::from(rotation[1]) / length;
    let z = f64::from(rotation[2]) / length;
    let w = f64::from(rotation[3]) / length;
    let (xx, yy, zz) = (x * x, y * y, z * z);
    let (xy, xz, yz) = (x * y, x * z, y * z);
    let (wx, wy, wz) = (w * x, w * y, w * z);
    let rotation_rows = [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ];
    let mut matrix = [[0.0f32; 4]; 4];
    let checked = |value: f64| -> Result<f32, GltfError> {
        if !value.is_finite() {
            return Err(GltfError::NonFinite(
                "трансформ узла содержит NaN/Inf".into(),
            ));
        }
        let converted = value as f32;
        if !converted.is_finite() {
            return Err(GltfError::NonFinite(
                "трансформ узла переполняет f32".into(),
            ));
        }
        Ok(converted)
    };
    for row in 0..3 {
        for column in 0..3 {
            matrix[row][column] = checked(rotation_rows[row][column] * f64::from(scale[column]))?;
        }
        matrix[row][3] = checked(f64::from(translation[row]))?;
    }
    matrix[3] = [0.0, 0.0, 0.0, 1.0];
    Ok(matrix)
}

fn multiply_matrix4(
    left: &[[f32; 4]; 4],
    right: &[[f32; 4]; 4],
) -> Result<[[f32; 4]; 4], GltfError> {
    let mut product = [[0.0f32; 4]; 4];
    for row in 0..4 {
        for column in 0..4 {
            let mut sum = 0.0f64;
            for inner in 0..4 {
                let left_value = left
                    .get(row)
                    .and_then(|values| values.get(inner))
                    .copied()
                    .ok_or_else(|| GltfError::InvalidGltf("матрица узла усечена".into()))?;
                let right_value = right
                    .get(inner)
                    .and_then(|values| values.get(column))
                    .copied()
                    .ok_or_else(|| GltfError::InvalidGltf("матрица узла усечена".into()))?;
                if !left_value.is_finite() || !right_value.is_finite() {
                    return Err(GltfError::NonFinite(
                        "мировая матрица узла содержит NaN/Inf".into(),
                    ));
                }
                sum += f64::from(left_value) * f64::from(right_value);
            }
            if !sum.is_finite() {
                return Err(GltfError::NonFinite(
                    "мировая матрица узла содержит NaN/Inf".into(),
                ));
            }
            let converted = sum as f32;
            if !converted.is_finite() {
                return Err(GltfError::NonFinite(
                    "мировая матрица узла переполняет f32".into(),
                ));
            }
            product[row][column] = converted;
        }
    }
    Ok(product)
}

fn validate_asset_node_hierarchy(nodes: &[GltfNode]) -> Result<(), GltfError> {
    let len = nodes.len();
    let mut seen_parents = try_vec_capacity(len, "node parent map")?;
    seen_parents.resize(len, false);
    for (parent, node) in nodes.iter().enumerate() {
        for (position, &child) in node.children.iter().enumerate() {
            if child >= len {
                return Err(GltfError::InvalidGltf(format!(
                    "nodes[{parent}].children[{position}] {child} вне диапазона узлов {len}"
                )));
            }
            if child == parent {
                return Err(GltfError::InvalidGltf(format!(
                    "nodes[{parent}]: узел не может быть собственным потомком"
                )));
            }
            let slot = seen_parents.get_mut(child).ok_or_else(|| {
                GltfError::InvalidGltf(format!(
                    "nodes[{parent}].children[{position}] вне диапазона"
                ))
            })?;
            if *slot {
                return Err(GltfError::InvalidGltf(format!(
                    "nodes[{child}]: узел имеет несколько родителей или повторяется в children"
                )));
            }
            *slot = true;
            let child_node = nodes
                .get(child)
                .ok_or_else(|| GltfError::InvalidGltf(format!("nodes[{child}] недоступен")))?;
            if child_node.parent != Some(parent) {
                return Err(GltfError::InvalidGltf(format!(
                    "nodes[{child}].parent не соответствует children узла {parent}"
                )));
            }
        }
    }
    for (index, node) in nodes.iter().enumerate() {
        if let Some(parent) = node.parent {
            let parent_node = nodes.get(parent).ok_or_else(|| {
                GltfError::InvalidGltf(format!(
                    "nodes[{index}].parent {parent} вне диапазона узлов {len}"
                ))
            })?;
            if !parent_node.children.contains(&index) {
                return Err(GltfError::InvalidGltf(format!(
                    "nodes[{index}].parent {parent} не содержит узел в children"
                )));
            }
        }
    }
    Ok(())
}

impl GltfAsset {
    /// Compute row-major world matrices (`matrix[row][column]`) for all nodes.
    ///
    /// Nodes are traversed in deterministic DFS parent-before-child order
    /// (roots in ascending node index, children in declared order); the returned
    /// vector is indexed by node index. Matrices are multiplied in `f64` with
    /// checked `f32` conversion. Returns [`GltfError::InvalidGltf`] when the
    /// hierarchy is inconsistent (out-of-range indices, duplicate parents,
    /// parent/children mismatch, cycles) and [`GltfError::NonFinite`] when a
    /// transform or product is non-finite or overflows `f32`.
    pub fn node_world_transforms(&self) -> Result<Vec<[[f32; 4]; 4]>, GltfError> {
        validate_asset_node_hierarchy(&self.nodes)?;
        let len = self.nodes.len();
        let mut world = try_vec_capacity(len, "node world matrices")?;
        world.resize(len, identity_matrix4());
        let mut computed = try_vec_capacity(len, "node computed flags")?;
        computed.resize(len, false);
        let mut stack = try_vec_capacity(len, "node traversal stack")?;
        for index in (0..len).rev() {
            if matches!(self.nodes.get(index), Some(node) if node.parent.is_none()) {
                stack.push(index);
            }
        }
        let mut computed_count = 0usize;
        while let Some(index) = stack.pop() {
            if computed.get(index).copied().unwrap_or(true) {
                return Err(GltfError::InvalidGltf(format!(
                    "nodes[{index}]: цикл или повторное посещение"
                )));
            }
            let node = self
                .nodes
                .get(index)
                .ok_or_else(|| GltfError::InvalidGltf(format!("nodes[{index}] недоступен")))?;
            let local = node.local_matrix()?;
            let world_matrix = match node.parent {
                None => local,
                Some(parent) => {
                    if !computed.get(parent).copied().unwrap_or(false) {
                        return Err(GltfError::InvalidGltf(format!(
                            "nodes[{index}]: родитель {parent} не вычислен до потомка"
                        )));
                    }
                    let parent_world = world.get(parent).ok_or_else(|| {
                        GltfError::InvalidGltf(format!("nodes[{parent}] недоступен"))
                    })?;
                    multiply_matrix4(parent_world, &local)?
                }
            };
            let slot = world
                .get_mut(index)
                .ok_or_else(|| GltfError::InvalidGltf(format!("nodes[{index}] недоступен")))?;
            *slot = world_matrix;
            let flag = computed
                .get_mut(index)
                .ok_or_else(|| GltfError::InvalidGltf(format!("nodes[{index}] недоступен")))?;
            *flag = true;
            computed_count += 1;
            for child in node.children.iter().rev() {
                stack.push(*child);
            }
        }
        if computed_count != len {
            return Err(GltfError::InvalidGltf(
                "иерархия nodes содержит цикл".into(),
            ));
        }
        Ok(world)
    }
}

fn validate_channel_for_clip(
    channel: &GltfAnimationChannel,
    index: usize,
) -> Result<(), GltfError> {
    let path = format!("channels[{index}]");
    validate_animation_times(&channel.times, &path)?;
    if channel.path == GltfAnimationPath::Scale {
        return Err(GltfError::UnsupportedAnimation(format!(
            "{path}: scale не поддерживается при конвертации в AnimationClip: Track::Scalar не представляет покомпонентный масштаб сустава"
        )));
    }
    let expected = channel
        .times
        .len()
        .checked_mul(channel.interpolation.count_multiplier())
        .and_then(|count| count.checked_mul(channel.path.components()))
        .ok_or_else(|| GltfError::TooLarge(format!("{path}: переполнение числа значений")))?;
    if channel.values.len() != expected {
        return Err(GltfError::InvalidAnimation(format!(
            "{path}: число значений {} не соответствует ожидаемому {expected}",
            channel.values.len()
        )));
    }
    for (value_index, &value) in channel.values.iter().enumerate() {
        if !value.is_finite() {
            return Err(GltfError::NonFinite(format!(
                "{path}.values[{value_index}]: NaN/Inf"
            )));
        }
    }
    Ok(())
}

fn find_channel_segment(
    channel: &GltfAnimationChannel,
    time: f64,
    path: &str,
) -> Result<(usize, Option<(usize, f64)>), GltfError> {
    if !time.is_finite() {
        return Err(GltfError::NonFinite(format!(
            "{path}: время выборки не является конечным"
        )));
    }
    let times = &channel.times;
    let len = times.len();
    let first = f64::from(
        *times
            .first()
            .ok_or_else(|| GltfError::InvalidAnimation(format!("{path}: пустые времена")))?,
    );
    let last = f64::from(
        *times
            .last()
            .ok_or_else(|| GltfError::InvalidAnimation(format!("{path}: пустые времена")))?,
    );
    if time <= first {
        return Ok((0, None));
    }
    if time >= last {
        return Ok((len - 1, None));
    }
    let mut low = 0usize;
    let mut high = len - 1;
    while low + 1 < high {
        let middle = low + (high - low) / 2;
        let middle_time = f64::from(*times.get(middle).ok_or_else(|| {
            GltfError::InvalidAnimation(format!("{path}: время ключа недоступно"))
        })?);
        if middle_time <= time {
            low = middle;
        } else {
            high = middle;
        }
    }
    let low_time =
        f64::from(*times.get(low).ok_or_else(|| {
            GltfError::InvalidAnimation(format!("{path}: время ключа недоступно"))
        })?);
    if time == low_time {
        return Ok((low, None));
    }
    let high_time =
        f64::from(*times.get(high).ok_or_else(|| {
            GltfError::InvalidAnimation(format!("{path}: время ключа недоступно"))
        })?);
    let span = high_time - low_time;
    if !span.is_finite() || span <= 0.0 {
        return Err(GltfError::InvalidAnimation(format!(
            "{path}: некорректный интервал ключей"
        )));
    }
    let fraction = (time - low_time) / span;
    if !fraction.is_finite() || !(0.0..=1.0).contains(&fraction) {
        return Err(GltfError::InvalidAnimation(format!(
            "{path}: доля интерполяции вне [0, 1]"
        )));
    }
    Ok((low, Some((high, fraction))))
}

fn segment_duration(
    channel: &GltfAnimationChannel,
    left: usize,
    right: usize,
    path: &str,
) -> Result<f64, GltfError> {
    let left_time = *channel.times.get(left).ok_or_else(|| {
        GltfError::InvalidAnimation(format!("{path}: время ключа {left} недоступно"))
    })?;
    let right_time = *channel.times.get(right).ok_or_else(|| {
        GltfError::InvalidAnimation(format!("{path}: время ключа {right} недоступно"))
    })?;
    let span = f64::from(right_time) - f64::from(left_time);
    if !span.is_finite() || span <= 0.0 {
        return Err(GltfError::InvalidAnimation(format!(
            "{path}: некорректный интервал ключей"
        )));
    }
    Ok(span)
}

fn key_value_base(
    channel: &GltfAnimationChannel,
    key_index: usize,
    path: &str,
) -> Result<usize, GltfError> {
    let element = match channel.interpolation {
        GltfInterpolation::CubicSpline => key_index
            .checked_mul(3)
            .and_then(|value| value.checked_add(1)),
        GltfInterpolation::Linear | GltfInterpolation::Step => Some(key_index),
    }
    .ok_or_else(|| GltfError::InvalidAnimation(format!("{path}: переполнение индекса ключа")))?;
    element
        .checked_mul(channel.path.components())
        .ok_or_else(|| GltfError::InvalidAnimation(format!("{path}: переполнение индекса ключа")))
}

fn key_tangent_base(
    channel: &GltfAnimationChannel,
    key_index: usize,
    out_tangent: bool,
    path: &str,
) -> Result<usize, GltfError> {
    if channel.interpolation != GltfInterpolation::CubicSpline {
        return Err(GltfError::InvalidAnimation(format!(
            "{path}: касательные доступны только для CUBICSPLINE"
        )));
    }
    let block = if out_tangent { 2usize } else { 0usize };
    let element = key_index
        .checked_mul(3)
        .and_then(|value| value.checked_add(block))
        .ok_or_else(|| {
            GltfError::InvalidAnimation(format!("{path}: переполнение индекса ключа"))
        })?;
    element
        .checked_mul(channel.path.components())
        .ok_or_else(|| GltfError::InvalidAnimation(format!("{path}: переполнение индекса ключа")))
}

fn read_translation_base(
    channel: &GltfAnimationChannel,
    base: usize,
    path: &str,
) -> Result<[f32; 3], GltfError> {
    let mut output = [0.0f32; 3];
    for (component, slot) in output.iter_mut().enumerate() {
        let value_index = base
            .checked_add(component)
            .ok_or_else(|| GltfError::InvalidAnimation(format!("{path}: переполнение индекса")))?;
        *slot = *channel.values.get(value_index).ok_or_else(|| {
            GltfError::InvalidAnimation(format!("{path}: значение {value_index} отсутствует"))
        })?;
    }
    Ok(output)
}

fn read_quaternion_components_base(
    channel: &GltfAnimationChannel,
    base: usize,
    path: &str,
) -> Result<[f32; 4], GltfError> {
    let mut components = [0.0f32; 4];
    for (component, slot) in components.iter_mut().enumerate() {
        let value_index = base
            .checked_add(component)
            .ok_or_else(|| GltfError::InvalidAnimation(format!("{path}: переполнение индекса")))?;
        *slot = *channel.values.get(value_index).ok_or_else(|| {
            GltfError::InvalidAnimation(format!("{path}: значение {value_index} отсутствует"))
        })?;
    }
    Ok(components)
}

fn read_translation_key(
    channel: &GltfAnimationChannel,
    key_index: usize,
    path: &str,
) -> Result<[f32; 3], GltfError> {
    let base = key_value_base(channel, key_index, path)?;
    read_translation_base(channel, base, path)
}

fn read_translation_tangent(
    channel: &GltfAnimationChannel,
    key_index: usize,
    out_tangent: bool,
    path: &str,
) -> Result<[f32; 3], GltfError> {
    let base = key_tangent_base(channel, key_index, out_tangent, path)?;
    read_translation_base(channel, base, path)
}

fn read_rotation_components(
    channel: &GltfAnimationChannel,
    key_index: usize,
    path: &str,
) -> Result<[f32; 4], GltfError> {
    let base = key_value_base(channel, key_index, path)?;
    read_quaternion_components_base(channel, base, path)
}

fn read_rotation_key(
    channel: &GltfAnimationChannel,
    key_index: usize,
    path: &str,
) -> Result<Quaternion, GltfError> {
    let components = read_rotation_components(channel, key_index, path)?;
    Ok(Quaternion {
        x: components[0],
        y: components[1],
        z: components[2],
        w: components[3],
    })
}

fn read_rotation_tangent(
    channel: &GltfAnimationChannel,
    key_index: usize,
    out_tangent: bool,
    path: &str,
) -> Result<[f32; 4], GltfError> {
    let base = key_tangent_base(channel, key_index, out_tangent, path)?;
    read_quaternion_components_base(channel, base, path)
}

fn hermite_component(
    start_value: f64,
    out_tangent: f64,
    end_value: f64,
    in_tangent: f64,
    duration: f64,
    fraction: f64,
) -> f64 {
    let squared = fraction * fraction;
    let cubed = squared * fraction;
    let h00 = 2.0 * cubed - 3.0 * squared + 1.0;
    let h10 = cubed - 2.0 * squared + fraction;
    let h01 = -2.0 * cubed + 3.0 * squared;
    let h11 = cubed - squared;
    h00 * start_value + h10 * duration * out_tangent + h01 * end_value + h11 * duration * in_tangent
}

fn sample_translation(channel: &GltfAnimationChannel, time: f64) -> Result<[f32; 3], GltfError> {
    let (left, blend) = find_channel_segment(channel, time, "translation")?;
    let left_key = read_translation_key(channel, left, "translation")?;
    match (channel.interpolation, blend) {
        (GltfInterpolation::Step, _)
        | (GltfInterpolation::Linear | GltfInterpolation::CubicSpline, None) => Ok(left_key),
        (GltfInterpolation::Linear, Some((right, fraction))) => {
            let right_key = read_translation_key(channel, right, "translation")?;
            let mut output = [0.0f32; 3];
            for (component, slot) in output.iter_mut().enumerate() {
                let start = f64::from(left_key[component]);
                let end = f64::from(right_key[component]);
                let value = start * (1.0 - fraction) + end * fraction;
                let converted = value as f32;
                if !converted.is_finite() {
                    return Err(GltfError::NonFinite(
                        "интерполяция translation переполняет f32".into(),
                    ));
                }
                *slot = converted;
            }
            Ok(output)
        }
        (GltfInterpolation::CubicSpline, Some((right, fraction))) => {
            let right_key = read_translation_key(channel, right, "translation")?;
            let out_tangent = read_translation_tangent(channel, left, true, "translation")?;
            let in_tangent = read_translation_tangent(channel, right, false, "translation")?;
            let duration = segment_duration(channel, left, right, "translation")?;
            let mut output = [0.0f32; 3];
            for (component, slot) in output.iter_mut().enumerate() {
                let value = hermite_component(
                    f64::from(left_key[component]),
                    f64::from(out_tangent[component]),
                    f64::from(right_key[component]),
                    f64::from(in_tangent[component]),
                    duration,
                    fraction,
                );
                if !value.is_finite() {
                    return Err(GltfError::NonFinite(
                        "эрмитова интерполяция translation не является конечной".into(),
                    ));
                }
                let converted = value as f32;
                if !converted.is_finite() {
                    return Err(GltfError::NonFinite(
                        "эрмитова интерполяция translation переполняет f32".into(),
                    ));
                }
                *slot = converted;
            }
            Ok(output)
        }
    }
}

fn motor_from_quaternion(quaternion: Quaternion, path: &str) -> Result<Motor, GltfError> {
    Motor::from_quaternion(quaternion).map_err(|error| {
        GltfError::AnimationConversion(format!("{path}: недопустимый кватернион: {error}"))
    })
}

fn cubic_rotation_motor(components: [f64; 4], path: &str) -> Result<Motor, GltfError> {
    for (index, &value) in components.iter().enumerate() {
        if !value.is_finite() {
            return Err(GltfError::NonFinite(format!(
                "{path}: компонента {index} кватерниона содержит NaN/Inf"
            )));
        }
    }
    let length_squared = components
        .iter()
        .map(|component| component * component)
        .sum::<f64>();
    if !length_squared.is_finite() {
        return Err(GltfError::NonFinite(format!(
            "{path}: норма кватерниона не является конечной"
        )));
    }
    let length = length_squared.sqrt();
    if !length.is_finite() {
        return Err(GltfError::NonFinite(format!(
            "{path}: норма кватерниона не является конечной"
        )));
    }
    if length <= CUBIC_ROTATION_ZERO_NORM {
        return Ok(Motor::identity());
    }
    let mut converted = [0.0f32; 4];
    for (index, slot) in converted.iter_mut().enumerate() {
        let value = components[index] / length;
        let narrowed = value as f32;
        if !narrowed.is_finite() {
            return Err(GltfError::NonFinite(format!(
                "{path}: нормализованный кватернион переполняет f32"
            )));
        }
        *slot = narrowed;
    }
    let quaternion = Quaternion {
        x: converted[0],
        y: converted[1],
        z: converted[2],
        w: converted[3],
    };
    motor_from_quaternion(quaternion, path)
}

fn sample_rotation(channel: &GltfAnimationChannel, time: f64) -> Result<Motor, GltfError> {
    let (left, blend) = find_channel_segment(channel, time, "rotation")?;
    match (channel.interpolation, blend) {
        (GltfInterpolation::Step, _) | (GltfInterpolation::Linear, None) => {
            let left_quaternion = read_rotation_key(channel, left, "rotation")?;
            motor_from_quaternion(left_quaternion, "rotation")
        }
        (GltfInterpolation::Linear, Some((right, fraction))) => {
            let left_quaternion = read_rotation_key(channel, left, "rotation")?;
            let right_quaternion = read_rotation_key(channel, right, "rotation")?;
            let weight = fraction as f32;
            if !weight.is_finite() {
                return Err(GltfError::NonFinite(
                    "вес интерполяции rotation не является конечным".into(),
                ));
            }
            let interpolated =
                left_quaternion
                    .slerp(right_quaternion, weight)
                    .map_err(|error| {
                        GltfError::AnimationConversion(format!(
                            "rotation: ошибка интерполяции кватерниона: {error}"
                        ))
                    })?;
            motor_from_quaternion(interpolated, "rotation")
        }
        (GltfInterpolation::CubicSpline, None) => {
            let components = read_rotation_components(channel, left, "rotation")?;
            cubic_rotation_motor(
                [
                    f64::from(components[0]),
                    f64::from(components[1]),
                    f64::from(components[2]),
                    f64::from(components[3]),
                ],
                "rotation",
            )
        }
        (GltfInterpolation::CubicSpline, Some((right, fraction))) => {
            let left_components = read_rotation_components(channel, left, "rotation")?;
            let right_components = read_rotation_components(channel, right, "rotation")?;
            let out_tangent = read_rotation_tangent(channel, left, true, "rotation")?;
            let in_tangent = read_rotation_tangent(channel, right, false, "rotation")?;
            let duration = segment_duration(channel, left, right, "rotation")?;
            let mut evaluated = [0.0f64; 4];
            for (component, slot) in evaluated.iter_mut().enumerate() {
                *slot = hermite_component(
                    f64::from(left_components[component]),
                    f64::from(out_tangent[component]),
                    f64::from(right_components[component]),
                    f64::from(in_tangent[component]),
                    duration,
                    fraction,
                );
            }
            cubic_rotation_motor(evaluated, "rotation")
        }
    }
}

fn combine_motor(
    translation: [f32; 3],
    rotation: Motor,
    has_translation: bool,
    has_rotation: bool,
) -> Result<Motor, GltfError> {
    match (has_translation, has_rotation) {
        (false, false) => Ok(Motor::identity()),
        (true, false) => Motor::translation(translation[0], translation[1], translation[2])
            .map_err(|error| GltfError::AnimationConversion(format!("translation: {error}"))),
        (false, true) => Ok(rotation),
        (true, true) => {
            let translation_motor =
                Motor::translation(translation[0], translation[1], translation[2]).map_err(
                    |error| GltfError::AnimationConversion(format!("translation: {error}")),
                )?;
            translation_motor.compose(&rotation).map_err(|error| {
                GltfError::AnimationConversion(format!("композиция translation*rotation: {error}"))
            })
        }
    }
}

// ---------------------------------------------------------------------------
// JSON and limit helpers
// ---------------------------------------------------------------------------

fn json_object<'a>(value: &'a Json, path: &str) -> Result<&'a [(String, Json)], GltfError> {
    value
        .as_object()
        .ok_or_else(|| GltfError::InvalidGltf(format!("{path}: ожидается JSON-объект")))
}

fn json_field<'a>(object: &'a [(String, Json)], key: &str) -> Option<&'a Json> {
    object
        .iter()
        .find(|(name, _)| name == key)
        .map(|(_, value)| value)
}

fn json_required<'a>(
    object: &'a [(String, Json)],
    key: &str,
    path: &str,
) -> Result<&'a Json, GltfError> {
    json_field(object, key)
        .ok_or_else(|| GltfError::InvalidGltf(format!("{path}: отсутствует поле {key}")))
}

fn json_string<'a>(value: &'a Json, path: &str) -> Result<&'a str, GltfError> {
    value
        .as_str()
        .ok_or_else(|| GltfError::InvalidGltf(format!("{path}: ожидается строка")))
}

fn json_bool(value: &Json, path: &str) -> Result<bool, GltfError> {
    match value {
        Json::Bool(flag) => Ok(*flag),
        _ => Err(GltfError::InvalidGltf(format!(
            "{path}: ожидается булево значение"
        ))),
    }
}

fn json_u64(value: &Json, path: &str) -> Result<u64, GltfError> {
    value.as_u64().ok_or_else(|| {
        GltfError::InvalidGltf(format!("{path}: ожидается неотрицательное целое число"))
    })
}

fn optional_usize(object: &[(String, Json)], key: &str, path: &str) -> Result<usize, GltfError> {
    let Some(value) = json_field(object, key) else {
        return Ok(0);
    };
    let raw = json_u64(value, &format!("{path}.{key}"))?;
    usize::try_from(raw).map_err(|_| GltfError::InvalidGltf(format!("{path}.{key} вне диапазона")))
}

fn usize_from_json(value: &Json, path: &str) -> Result<usize, GltfError> {
    let raw = json_u64(value, path)?;
    usize::try_from(raw).map_err(|_| GltfError::InvalidGltf(format!("{path} вне диапазона")))
}

fn optional_array<'a>(
    root: &'a [(String, Json)],
    key: &str,
    path: &str,
) -> Result<&'a [Json], GltfError> {
    let Some(value) = json_field(root, key) else {
        return Ok(&[]);
    };
    value
        .as_array()
        .ok_or_else(|| GltfError::InvalidGltf(format!("{path}.{key}: ожидается массив")))
}

fn accessor_ref(value: &Json, path: &str, count: usize) -> Result<usize, GltfError> {
    let raw = json_u64(value, path)?;
    let index = usize::try_from(raw).map_err(|_| {
        GltfError::AccessorOutOfBounds(format!("{path}: индекс {raw} вне диапазона"))
    })?;
    if index >= count {
        return Err(GltfError::AccessorOutOfBounds(format!(
            "{path}: индекс аксессора {index} вне диапазона {count}"
        )));
    }
    Ok(index)
}

fn ensure_count(value: usize, limit: usize, what: &'static str) -> Result<(), GltfError> {
    if value > limit {
        return Err(GltfError::LimitExceeded { what, value, limit });
    }
    Ok(())
}

fn ensure_byte_limit(value: usize, limit: usize, what: &'static str) -> Result<(), GltfError> {
    if value > limit {
        return Err(GltfError::TooLarge(format!(
            "{what}: {value} байт при лимите {limit}"
        )));
    }
    Ok(())
}

fn ensure_string_len(text: &str, what: &'static str, limits: &GltfLimits) -> Result<(), GltfError> {
    ensure_count(text.len(), limits.max_string_bytes, what)
}

fn try_vec_capacity<T>(capacity: usize, what: &'static str) -> Result<Vec<T>, GltfError> {
    let mut values = Vec::new();
    values.try_reserve_exact(capacity).map_err(|_| {
        GltfError::TooLarge(format!(
            "недостаточно памяти для {what} ({capacity} элементов)"
        ))
    })?;
    Ok(values)
}

// ---------------------------------------------------------------------------
// Export
// ---------------------------------------------------------------------------

const DATA_URI_PREFIX: &str = "data:application/octet-stream;base64,";
/// Largest integer that JSON (IEEE-754 double) represents without loss.
const MAX_EXACT_JSON_INTEGER: u64 = 9_007_199_254_740_992;
/// A primitive with this many vertices or fewer fits `UNSIGNED_SHORT` indices.
const INDEX_U16_MAX_VERTICES: usize = 65_536;

struct ExportStats {
    accessor_count: usize,
    view_count: usize,
}

struct PreparedExport {
    document: Json,
    buffer: Vec<u8>,
}

impl GltfAsset {
    /// Build a single-mesh exportable asset from a [`MeshAsset`] and a mesh name.
    ///
    /// The mesh becomes one primitive without material assignment. Validation
    /// uses default [`GltfLimits`] (finite coordinates/normals/colors/tangents,
    /// in-range indices, non-empty triangle list whose length is a multiple of
    /// three, name length); colors/tangents are preserved when present and omitted
    /// when absent. Invalid or unrepresentable geometry returns a typed
    /// [`GltfError`]. Callers that need larger limits can construct [`GltfAsset`]
    /// directly and use the `*_with_limits` exporters.
    pub fn from_mesh(mesh: &MeshAsset, name: &str) -> Result<Self, GltfError> {
        let limits = GltfLimits::default();
        ensure_string_len(name, "mesh name", &limits)?;
        let mut meshes = try_vec_capacity(1, "meshes")?;
        meshes.push(mesh.clone());
        let mut mesh_names = try_vec_capacity(1, "mesh names")?;
        mesh_names.push(name.to_owned());
        let mut ranges = try_vec_capacity(1, "primitive ranges")?;
        ranges.push(GltfPrimitiveRange {
            material: None,
            vertex_start: 0,
            vertex_count: mesh.vertices.len(),
            index_start: 0,
            index_count: mesh.indices.len(),
        });
        let mut primitive_ranges = try_vec_capacity(1, "primitive ranges")?;
        primitive_ranges.push(ranges);
        let mut nodes = try_vec_capacity(1, "nodes")?;
        nodes.push(GltfNode {
            mesh: Some(0),
            ..GltfNode::default()
        });
        let mut scenes = try_vec_capacity(1, "scenes")?;
        scenes.push(GltfScene {
            name: None,
            roots: vec![0],
        });
        let asset = Self {
            version: GLTF_VERSION_2_0.to_owned(),
            generator: Some("3tone".to_owned()),
            meshes,
            mesh_names,
            primitive_ranges,
            morph_targets: {
                let mut targets = try_vec_capacity(1, "morph targets")?;
                targets.push(Vec::new());
                targets
            },
            morph_weights: {
                let mut weights = try_vec_capacity(1, "morph weights")?;
                weights.push(Vec::new());
                weights
            },
            materials: Vec::new(),
            images: Vec::new(),
            textures: Vec::new(),
            samplers: Vec::new(),
            nodes,
            cameras: Vec::new(),
            scenes,
            skins: Vec::new(),
            animations: Vec::new(),
            node_count: 1,
            scene_count: 1,
            default_scene: Some(0),
        };
        validate_export_asset(&asset, &limits)?;
        Ok(asset)
    }
}

/// Export a [`GltfAsset`] as a self-contained glTF 2.0 `.gltf` JSON string.
///
/// The single buffer is embedded as a Base64 data URI, so no external `.bin`
/// file is needed. The result is deterministic and valid for
/// [`parse_gltf_json`] with default limits.
pub fn export_gltf_json(asset: &GltfAsset) -> Result<String, GltfError> {
    export_gltf_json_with_limits(asset, &GltfLimits::default())
}

/// [`export_gltf_json`] with explicit [`GltfLimits`].
///
/// Both the buffer size and the final JSON file size are bounded by `limits`;
/// the output is guaranteed to be accepted by the importer with the same limits
/// (aside from normalized node/scene summary fields).
pub fn export_gltf_json_with_limits(
    asset: &GltfAsset,
    limits: &GltfLimits,
) -> Result<String, GltfError> {
    let prepared = build_export(asset, limits, true)?;
    let text = json::to_string(&prepared.document).map_err(GltfError::Json)?;
    ensure_byte_limit(text.len(), limits.max_file_bytes, "размер JSON glTF")?;
    Ok(text)
}

/// Export a [`GltfAsset`] as binary glTF 2.0 (GLB v2).
///
/// The JSON chunk is padded with spaces to a 4-byte boundary, the BIN chunk is
/// padded with zeros to a 4-byte boundary, and all lengths/offsets are checked
/// before allocation. The result is deterministic and accepted by
/// [`load_gltf_bytes`] with default limits.
pub fn export_glb(asset: &GltfAsset) -> Result<Vec<u8>, GltfError> {
    export_glb_with_limits(asset, &GltfLimits::default())
}

/// [`export_glb`] with explicit [`GltfLimits`].
pub fn export_glb_with_limits(
    asset: &GltfAsset,
    limits: &GltfLimits,
) -> Result<Vec<u8>, GltfError> {
    let prepared = build_export(asset, limits, false)?;
    let document = prepared.document;
    let buffer = prepared.buffer;
    let json_text = json::to_string(&document).map_err(GltfError::Json)?;
    let json_bytes = json_text.as_bytes();
    let json_padded_len = align_to_four(json_bytes.len())?;
    let bin_padded_len = align_to_four(buffer.len())?;
    let json_chunk_len = u32::try_from(json_padded_len)
        .map_err(|_| GltfError::TooLarge("JSON-чанк GLB превышает u32".into()))?;
    let bin_chunk_len = u32::try_from(bin_padded_len)
        .map_err(|_| GltfError::TooLarge("BIN-чанк GLB превышает u32".into()))?;
    let total = GLB_HEADER_BYTES
        .checked_add(GLB_CHUNK_HEADER_BYTES)
        .and_then(|value| value.checked_add(json_padded_len))
        .and_then(|value| value.checked_add(GLB_CHUNK_HEADER_BYTES))
        .and_then(|value| value.checked_add(bin_padded_len))
        .ok_or_else(|| GltfError::TooLarge("переполнение размера GLB".into()))?;
    let total_u32 =
        u32::try_from(total).map_err(|_| GltfError::TooLarge("размер GLB превышает u32".into()))?;
    ensure_byte_limit(total, limits.max_file_bytes, "размер GLB")?;
    let mut glb = try_vec_capacity(total, "GLB")?;
    glb.extend_from_slice(GLB_MAGIC);
    glb.extend_from_slice(&GLB_VERSION_2.to_le_bytes());
    glb.extend_from_slice(&total_u32.to_le_bytes());
    glb.extend_from_slice(&json_chunk_len.to_le_bytes());
    glb.extend_from_slice(&GLB_CHUNK_JSON.to_le_bytes());
    glb.extend_from_slice(json_bytes);
    let json_end = GLB_HEADER_BYTES + GLB_CHUNK_HEADER_BYTES + json_padded_len;
    glb.resize(json_end, b' ');
    glb.extend_from_slice(&bin_chunk_len.to_le_bytes());
    glb.extend_from_slice(&GLB_CHUNK_BIN.to_le_bytes());
    glb.extend_from_slice(&buffer);
    glb.resize(total, 0);
    if glb.len() != total {
        return Err(GltfError::InvalidGltf(
            "внутренняя ошибка размера GLB при экспорте".into(),
        ));
    }
    Ok(glb)
}

fn align_to_four(value: usize) -> Result<usize, GltfError> {
    value
        .checked_add(3)
        .map(|padded| padded & !3usize)
        .ok_or_else(|| GltfError::TooLarge("переполнение выравнивания по 4 байта".into()))
}

fn insert_json(object: &mut Json, key: &str, value: Json) -> Result<(), GltfError> {
    object.insert(key, value).map_err(GltfError::Json)
}

fn json_uint(value: u64, what: &str) -> Result<Json, GltfError> {
    if value > MAX_EXACT_JSON_INTEGER {
        return Err(GltfError::TooLarge(format!(
            "{what}: число {value} вне точного диапазона JSON"
        )));
    }
    Json::number(value as f64).map_err(GltfError::Json)
}

fn json_usize(value: usize, what: &str) -> Result<Json, GltfError> {
    let converted = u64::try_from(value)
        .map_err(|_| GltfError::TooLarge(format!("{what}: значение {value} вне диапазона")))?;
    json_uint(converted, what)
}

fn encode_positions(
    buffer: &mut Vec<u8>,
    views: &mut Vec<Json>,
    accessors: &mut Vec<Json>,
    vertices: &[Vertex3],
    limits: &GltfLimits,
) -> Result<usize, GltfError> {
    align_buffer_to_four(buffer, limits)?;
    let start = buffer.len();
    let bytes = vertices
        .len()
        .checked_mul(12)
        .ok_or_else(|| GltfError::TooLarge("переполнение размера POSITION".into()))?;
    reserve_buffer(buffer, bytes, limits)?;
    for vertex in vertices {
        for component in vertex.position {
            buffer.extend_from_slice(&component.to_le_bytes());
        }
    }
    let view = finish_view(buffer, views, start, TARGET_ARRAY_BUFFER)?;
    let bounds = position_bounds(vertices)?;
    push_accessor(
        accessors,
        view,
        COMPONENT_FLOAT,
        vertices.len(),
        "VEC3",
        Some((&bounds.0, &bounds.1)),
    )
}

fn encode_normals(
    buffer: &mut Vec<u8>,
    views: &mut Vec<Json>,
    accessors: &mut Vec<Json>,
    normals: &[[f32; 3]],
    limits: &GltfLimits,
) -> Result<usize, GltfError> {
    align_buffer_to_four(buffer, limits)?;
    let start = buffer.len();
    let bytes = normals
        .len()
        .checked_mul(12)
        .ok_or_else(|| GltfError::TooLarge("переполнение размера NORMAL".into()))?;
    reserve_buffer(buffer, bytes, limits)?;
    for normal in normals {
        for component in *normal {
            buffer.extend_from_slice(&component.to_le_bytes());
        }
    }
    let view = finish_view(buffer, views, start, TARGET_ARRAY_BUFFER)?;
    push_accessor(
        accessors,
        view,
        COMPONENT_FLOAT,
        normals.len(),
        "VEC3",
        None,
    )
}

fn encode_uvs(
    buffer: &mut Vec<u8>,
    views: &mut Vec<Json>,
    accessors: &mut Vec<Json>,
    vertices: &[Vertex3],
    limits: &GltfLimits,
) -> Result<usize, GltfError> {
    align_buffer_to_four(buffer, limits)?;
    let start = buffer.len();
    let bytes = vertices
        .len()
        .checked_mul(8)
        .ok_or_else(|| GltfError::TooLarge("переполнение размера TEXCOORD_0".into()))?;
    reserve_buffer(buffer, bytes, limits)?;
    for vertex in vertices {
        for component in vertex.uv {
            buffer.extend_from_slice(&component.to_le_bytes());
        }
    }
    let view = finish_view(buffer, views, start, TARGET_ARRAY_BUFFER)?;
    push_accessor(
        accessors,
        view,
        COMPONENT_FLOAT,
        vertices.len(),
        "VEC2",
        None,
    )
}

fn encode_vec4_attribute(
    buffer: &mut Vec<u8>,
    views: &mut Vec<Json>,
    accessors: &mut Vec<Json>,
    values: &[[f32; 4]],
    what: &'static str,
    limits: &GltfLimits,
) -> Result<usize, GltfError> {
    align_buffer_to_four(buffer, limits)?;
    let start = buffer.len();
    let bytes = values
        .len()
        .checked_mul(16)
        .ok_or_else(|| GltfError::TooLarge(format!("переполнение размера {what}")))?;
    reserve_buffer(buffer, bytes, limits)?;
    for value in values {
        for component in *value {
            buffer.extend_from_slice(&component.to_le_bytes());
        }
    }
    let view = finish_view(buffer, views, start, TARGET_ARRAY_BUFFER)?;
    push_accessor(accessors, view, COMPONENT_FLOAT, values.len(), "VEC4", None)
}

fn encode_indices(
    buffer: &mut Vec<u8>,
    views: &mut Vec<Json>,
    accessors: &mut Vec<Json>,
    indices: &[u32],
    vertex_start: usize,
    vertex_count: usize,
    limits: &GltfLimits,
) -> Result<usize, GltfError> {
    let use_u16 = vertex_count <= INDEX_U16_MAX_VERTICES;
    let index_size = if use_u16 { 2usize } else { 4usize };
    align_buffer_to_four(buffer, limits)?;
    let start = buffer.len();
    let bytes = indices
        .len()
        .checked_mul(index_size)
        .ok_or_else(|| GltfError::TooLarge("переполнение размера индексов".into()))?;
    reserve_buffer(buffer, bytes, limits)?;
    for &index in indices {
        let converted = usize::try_from(index)
            .map_err(|_| GltfError::InvalidGltf(format!("индекс {index} вне диапазона usize")))?;
        let local = converted.checked_sub(vertex_start).ok_or_else(|| {
            GltfError::InvalidGltf(format!(
                "индекс {index} меньше начала диапазона вершин {vertex_start}"
            ))
        })?;
        if use_u16 {
            let value = u16::try_from(local).map_err(|_| {
                GltfError::InvalidGltf(format!(
                    "локальный индекс {local} не помещается в UNSIGNED_SHORT"
                ))
            })?;
            buffer.extend_from_slice(&value.to_le_bytes());
        } else {
            let value = u32::try_from(local)
                .map_err(|_| GltfError::TooLarge(format!("локальный индекс {local} вне u32")))?;
            buffer.extend_from_slice(&value.to_le_bytes());
        }
    }
    let view = finish_view(buffer, views, start, TARGET_ELEMENT_ARRAY_BUFFER)?;
    let component = if use_u16 {
        COMPONENT_UNSIGNED_SHORT
    } else {
        COMPONENT_UNSIGNED_INT
    };
    push_accessor(accessors, view, component, indices.len(), "SCALAR", None)
}

fn encode_morph_vec4(
    buffer: &mut Vec<u8>,
    views: &mut Vec<Json>,
    accessors: &mut Vec<Json>,
    tangents: &[[f32; 4]],
    limits: &GltfLimits,
) -> Result<usize, GltfError> {
    align_buffer_to_four(buffer, limits)?;
    let start = buffer.len();
    let bytes = tangents
        .len()
        .checked_mul(16)
        .ok_or_else(|| GltfError::TooLarge("переполнение размера morph TANGENT".into()))?;
    reserve_buffer(buffer, bytes, limits)?;
    for tangent in tangents {
        for component in *tangent {
            buffer.extend_from_slice(&component.to_le_bytes());
        }
    }
    let view = finish_view(buffer, views, start, TARGET_ARRAY_BUFFER)?;
    push_accessor(
        accessors,
        view,
        COMPONENT_FLOAT,
        tangents.len(),
        "VEC4",
        None,
    )
}

struct GltfExportCtx<'a> {
    buffer: &'a mut Vec<u8>,
    views: &'a mut Vec<Json>,
    accessors: &'a mut Vec<Json>,
    limits: &'a GltfLimits,
}

fn encode_vertex_color_tangent_attributes(
    mesh: &MeshAsset,
    range: &GltfPrimitiveRange,
    vertex_end: usize,
    attributes: &mut Json,
    ctx: &mut GltfExportCtx<'_>,
) -> Result<(), GltfError> {
    if let Some(colors) = mesh.colors() {
        let color_slice = colors.get(range.vertex_start..vertex_end).ok_or_else(|| {
            GltfError::InvalidGltf("диапазон цветов вне меша при экспорте".into())
        })?;
        let color_accessor = encode_vec4_attribute(
            ctx.buffer,
            ctx.views,
            ctx.accessors,
            color_slice,
            "COLOR_0",
            ctx.limits,
        )?;
        insert_json(
            attributes,
            "COLOR_0",
            json_usize(color_accessor, "COLOR_0 accessor")?,
        )?;
    }
    if let Some(tangents) = mesh.tangents() {
        let tangent_slice = tangents
            .get(range.vertex_start..vertex_end)
            .ok_or_else(|| {
                GltfError::InvalidGltf("диапазон тангентов вне меша при экспорте".into())
            })?;
        let tangent_accessor = encode_vec4_attribute(
            ctx.buffer,
            ctx.views,
            ctx.accessors,
            tangent_slice,
            "TANGENT",
            ctx.limits,
        )?;
        insert_json(
            attributes,
            "TANGENT",
            json_usize(tangent_accessor, "TANGENT accessor")?,
        )?;
    }
    Ok(())
}

fn encode_primitive(
    mesh: &MeshAsset,
    range: &GltfPrimitiveRange,
    morph_targets: &[GltfMorphTarget],
    buffer: &mut Vec<u8>,
    views: &mut Vec<Json>,
    accessors: &mut Vec<Json>,
    limits: &GltfLimits,
) -> Result<Json, GltfError> {
    let vertex_end = range
        .vertex_start
        .checked_add(range.vertex_count)
        .ok_or_else(|| {
            GltfError::InvalidGltf("переполнение диапазона вершин при экспорте".into())
        })?;
    let index_end = range
        .index_start
        .checked_add(range.index_count)
        .ok_or_else(|| {
            GltfError::InvalidGltf("переполнение диапазона индексов при экспорте".into())
        })?;
    let vertices = mesh
        .vertices
        .get(range.vertex_start..vertex_end)
        .ok_or_else(|| GltfError::InvalidGltf("диапазон вершин вне меша при экспорте".into()))?;
    let indices = mesh
        .indices
        .get(range.index_start..index_end)
        .ok_or_else(|| GltfError::InvalidGltf("диапазон индексов вне меша при экспорте".into()))?;

    let mut attributes = Json::object();
    let position = encode_positions(buffer, views, accessors, vertices, limits)?;
    insert_json(
        &mut attributes,
        "POSITION",
        json_usize(position, "POSITION accessor")?,
    )?;
    if let Some(normals) = mesh.normals() {
        let normal_slice = normals.get(range.vertex_start..vertex_end).ok_or_else(|| {
            GltfError::InvalidGltf("диапазон нормалей вне меша при экспорте".into())
        })?;
        let normal_accessor = encode_normals(buffer, views, accessors, normal_slice, limits)?;
        insert_json(
            &mut attributes,
            "NORMAL",
            json_usize(normal_accessor, "NORMAL accessor")?,
        )?;
    }
    let uv = encode_uvs(buffer, views, accessors, vertices, limits)?;
    insert_json(
        &mut attributes,
        "TEXCOORD_0",
        json_usize(uv, "TEXCOORD_0 accessor")?,
    )?;
    encode_vertex_color_tangent_attributes(
        mesh,
        range,
        vertex_end,
        &mut attributes,
        &mut GltfExportCtx {
            buffer,
            views,
            accessors,
            limits,
        },
    )?;
    let indices_accessor = encode_indices(
        buffer,
        views,
        accessors,
        indices,
        range.vertex_start,
        range.vertex_count,
        limits,
    )?;

    let mut primitive = Json::object();
    insert_json(&mut primitive, "attributes", attributes)?;
    insert_json(
        &mut primitive,
        "indices",
        json_usize(indices_accessor, "indices accessor")?,
    )?;
    if let Some(material_index) = range.material {
        insert_json(
            &mut primitive,
            "material",
            json_usize(material_index, "material index")?,
        )?;
    }
    if !morph_targets.is_empty() {
        let targets = encode_morph_targets(
            morph_targets,
            range.vertex_start,
            vertex_end,
            buffer,
            views,
            accessors,
            limits,
        )?;
        insert_json(&mut primitive, "targets", Json::Array(targets))?;
    }
    Ok(primitive)
}

fn encode_morph_targets(
    morph_targets: &[GltfMorphTarget],
    vertex_start: usize,
    vertex_end: usize,
    buffer: &mut Vec<u8>,
    views: &mut Vec<Json>,
    accessors: &mut Vec<Json>,
    limits: &GltfLimits,
) -> Result<Vec<Json>, GltfError> {
    let vertex_range = vertex_start..vertex_end;
    let mut targets = try_vec_capacity(morph_targets.len(), "morph targets JSON")?;
    for target in morph_targets {
        let positions = target.positions.get(vertex_range.clone()).ok_or_else(|| {
            GltfError::InvalidMorphTarget(
                "диапазон вершин morph POSITION вне меша при экспорте".into(),
            )
        })?;
        let mut target_json = Json::object();
        let position_accessor = encode_normals(buffer, views, accessors, positions, limits)?;
        insert_json(
            &mut target_json,
            "POSITION",
            json_usize(position_accessor, "morph POSITION accessor")?,
        )?;
        if let Some(normals) = &target.normals {
            let normals = normals.get(vertex_range.clone()).ok_or_else(|| {
                GltfError::InvalidMorphTarget(
                    "диапазон вершин morph NORMAL вне меша при экспорте".into(),
                )
            })?;
            let normal_accessor = encode_normals(buffer, views, accessors, normals, limits)?;
            insert_json(
                &mut target_json,
                "NORMAL",
                json_usize(normal_accessor, "morph NORMAL accessor")?,
            )?;
        }
        if let Some(tangents) = &target.tangents {
            let tangents = tangents.get(vertex_range.clone()).ok_or_else(|| {
                GltfError::InvalidMorphTarget(
                    "диапазон вершин morph TANGENT вне меша при экспорте".into(),
                )
            })?;
            let tangent_accessor = encode_morph_vec4(buffer, views, accessors, tangents, limits)?;
            insert_json(
                &mut target_json,
                "TANGENT",
                json_usize(tangent_accessor, "morph TANGENT accessor")?,
            )?;
        }
        targets.push(target_json);
    }
    Ok(targets)
}

fn encode_mesh(
    asset: &GltfAsset,
    mesh_index: usize,
    buffer: &mut Vec<u8>,
    views: &mut Vec<Json>,
    accessors: &mut Vec<Json>,
    limits: &GltfLimits,
) -> Result<Json, GltfError> {
    let mesh = asset.meshes.get(mesh_index).ok_or_else(|| {
        GltfError::InvalidGltf(format!("меш {mesh_index} недоступен при экспорте"))
    })?;
    let name = asset.mesh_names.get(mesh_index).ok_or_else(|| {
        GltfError::InvalidGltf(format!("имя меша {mesh_index} недоступно при экспорте"))
    })?;
    let ranges = asset.primitive_ranges.get(mesh_index).ok_or_else(|| {
        GltfError::InvalidGltf(format!(
            "диапазоны примитивов {mesh_index} недоступны при экспорте"
        ))
    })?;
    let morph_targets = asset.morph_targets.get(mesh_index).ok_or_else(|| {
        GltfError::InvalidMorphTarget(format!(
            "morph targets меша {mesh_index} недоступны при экспорте"
        ))
    })?;
    let morph_weights = asset.morph_weights.get(mesh_index).ok_or_else(|| {
        GltfError::InvalidMorphTarget(format!(
            "morph weights меша {mesh_index} недоступны при экспорте"
        ))
    })?;
    let mut primitives = try_vec_capacity(ranges.len(), "primitives JSON")?;
    for range in ranges {
        primitives.push(encode_primitive(
            mesh,
            range,
            morph_targets,
            buffer,
            views,
            accessors,
            limits,
        )?);
    }
    let mut mesh_json = Json::object();
    insert_json(&mut mesh_json, "name", Json::string(name.to_owned()))?;
    insert_json(&mut mesh_json, "primitives", Json::Array(primitives))?;
    if !morph_weights.is_empty() {
        insert_json(&mut mesh_json, "weights", json_f32_values(morph_weights)?)?;
    }
    Ok(mesh_json)
}

fn build_buffer_entry(buffer: &[u8], embed_uri: bool) -> Result<Json, GltfError> {
    let mut entry = Json::object();
    insert_json(
        &mut entry,
        "byteLength",
        json_usize(buffer.len(), "buffer byteLength")?,
    )?;
    if embed_uri {
        let encoded = ogon::base64_encode(buffer);
        let uri_capacity = DATA_URI_PREFIX
            .len()
            .checked_add(encoded.len())
            .ok_or_else(|| GltfError::TooLarge("переполнение длины data URI".into()))?;
        let mut uri = String::new();
        uri.try_reserve_exact(uri_capacity)
            .map_err(|_| GltfError::TooLarge("недостаточно памяти для data URI буфера".into()))?;
        uri.push_str(DATA_URI_PREFIX);
        uri.push_str(&encoded);
        insert_json(&mut entry, "uri", Json::string(uri))?;
    }
    Ok(entry)
}

struct ExportParts {
    meshes: Vec<Json>,
    nodes: Vec<Json>,
    cameras: Vec<Json>,
    scenes: Vec<Json>,
    default_scene: Option<usize>,
    skins: Vec<Json>,
    animations: Vec<Json>,
    materials: Vec<Json>,
    images: Vec<Json>,
    textures: Vec<Json>,
    samplers: Vec<Json>,
    accessors: Vec<Json>,
    views: Vec<Json>,
    buffers: Vec<Json>,
}

fn build_root_document(asset: &GltfAsset, parts: ExportParts) -> Result<Json, GltfError> {
    let mut asset_info = Json::object();
    insert_json(&mut asset_info, "version", Json::string(GLTF_VERSION_2_0))?;
    if let Some(generator) = &asset.generator {
        insert_json(
            &mut asset_info,
            "generator",
            Json::string(generator.clone()),
        )?;
    }

    let mut root = Json::object();
    insert_json(&mut root, "asset", asset_info)?;
    if let Some(default_scene) = parts.default_scene {
        insert_json(&mut root, "scene", json_usize(default_scene, "scene")?)?;
    }
    insert_json(&mut root, "scenes", Json::Array(parts.scenes))?;
    insert_json(&mut root, "nodes", Json::Array(parts.nodes))?;
    if !parts.cameras.is_empty() {
        insert_json(&mut root, "cameras", Json::Array(parts.cameras))?;
    }
    if !parts.skins.is_empty() {
        insert_json(&mut root, "skins", Json::Array(parts.skins))?;
    }
    if !parts.animations.is_empty() {
        insert_json(&mut root, "animations", Json::Array(parts.animations))?;
    }
    insert_json(&mut root, "meshes", Json::Array(parts.meshes))?;
    if !parts.materials.is_empty() {
        insert_json(&mut root, "materials", Json::Array(parts.materials))?;
    }
    if !parts.images.is_empty() {
        insert_json(&mut root, "images", Json::Array(parts.images))?;
    }
    if !parts.textures.is_empty() {
        insert_json(&mut root, "textures", Json::Array(parts.textures))?;
    }
    if !parts.samplers.is_empty() {
        insert_json(&mut root, "samplers", Json::Array(parts.samplers))?;
    }
    insert_json(&mut root, "accessors", Json::Array(parts.accessors))?;
    insert_json(&mut root, "bufferViews", Json::Array(parts.views))?;
    insert_json(&mut root, "buffers", Json::Array(parts.buffers))?;
    Ok(root)
}

fn build_export(
    asset: &GltfAsset,
    limits: &GltfLimits,
    embed_uri: bool,
) -> Result<PreparedExport, GltfError> {
    let stats = validate_export_asset(asset, limits)?;
    let mut buffer: Vec<u8> = Vec::new();
    let mut views: Vec<Json> = try_vec_capacity(stats.view_count, "bufferViews JSON")?;
    let mut accessors: Vec<Json> = try_vec_capacity(stats.accessor_count, "accessors JSON")?;
    let mut meshes: Vec<Json> = try_vec_capacity(asset.meshes.len(), "meshes JSON")?;

    for mesh_index in 0..asset.meshes.len() {
        meshes.push(encode_mesh(
            asset,
            mesh_index,
            &mut buffer,
            &mut views,
            &mut accessors,
            limits,
        )?);
    }

    let (nodes, legacy_scene_roots) = if asset.nodes.is_empty() {
        let mut nodes = try_vec_capacity(asset.meshes.len(), "nodes JSON")?;
        let mut scene_roots = try_vec_capacity(asset.meshes.len(), "scene nodes JSON")?;
        for mesh_index in 0..asset.meshes.len() {
            let mut node = Json::object();
            insert_json(&mut node, "mesh", json_usize(mesh_index, "mesh index")?)?;
            nodes.push(node);
            scene_roots.push(json_usize(mesh_index, "node index")?);
        }
        (nodes, scene_roots)
    } else {
        encode_export_nodes(asset)?
    };
    let (scenes, default_scene) = if asset.scenes.is_empty() {
        let mut scene = Json::object();
        insert_json(&mut scene, "nodes", Json::Array(legacy_scene_roots))?;
        let mut scenes = try_vec_capacity(1, "scenes JSON")?;
        scenes.push(scene);
        (scenes, Some(0usize))
    } else {
        let mut scenes = try_vec_capacity(asset.scenes.len(), "scenes JSON")?;
        for scene in &asset.scenes {
            let mut object = Json::object();
            if let Some(name) = &scene.name {
                insert_json(&mut object, "name", Json::string(name.clone()))?;
            }
            if !scene.roots.is_empty() {
                let mut roots = try_vec_capacity(scene.roots.len(), "scene roots JSON")?;
                for &root in &scene.roots {
                    roots.push(json_usize(root, "scene root node")?);
                }
                insert_json(&mut object, "nodes", Json::Array(roots))?;
            }
            scenes.push(object);
        }
        (scenes, asset.default_scene)
    };

    let cameras_json = encode_export_cameras(asset)?;
    let images_json = encode_export_images(asset, limits, embed_uri, &mut buffer, &mut views)?;
    let skins_json = encode_export_skins(asset, &mut buffer, &mut views, &mut accessors, limits)?;
    let animations_json =
        encode_export_animations(asset, &mut buffer, &mut views, &mut accessors, limits)?;

    align_buffer_to_four(&mut buffer, limits)?;
    if buffer.is_empty() {
        return Err(GltfError::InvalidGltf(
            "пустой буфер при экспорте glTF".into(),
        ));
    }

    let mut materials: Vec<Json> = try_vec_capacity(asset.materials.len(), "materials JSON")?;
    for material in &asset.materials {
        materials.push(material_to_json(material)?);
    }
    let textures_json = encode_export_textures(asset)?;
    let samplers_json = encode_export_samplers(asset)?;
    let mut buffers = try_vec_capacity(1, "buffers JSON")?;
    buffers.push(build_buffer_entry(&buffer, embed_uri)?);
    let document = build_root_document(
        asset,
        ExportParts {
            meshes,
            nodes,
            cameras: cameras_json,
            scenes,
            default_scene,
            skins: skins_json,
            animations: animations_json,
            materials,
            images: images_json,
            textures: textures_json,
            samplers: samplers_json,
            accessors,
            views,
            buffers,
        },
    )?;
    Ok(PreparedExport { document, buffer })
}

fn encode_export_images(
    asset: &GltfAsset,
    limits: &GltfLimits,
    embed_uri: bool,
    buffer: &mut Vec<u8>,
    views: &mut Vec<Json>,
) -> Result<Vec<Json>, GltfError> {
    let mut images_json = try_vec_capacity(asset.images.len(), "images JSON")?;
    for (image_index, image) in asset.images.iter().enumerate() {
        let png = encode_export_image(image, image_index, limits)?;
        let mut image_json = Json::object();
        if !image.name.is_empty() {
            insert_json(&mut image_json, "name", Json::string(image.name.clone()))?;
        }
        if embed_uri {
            let encoded = ogon::base64_encode(&png);
            let uri_capacity = DATA_URI_PREFIX_IMAGE_PNG
                .len()
                .checked_add(encoded.len())
                .ok_or_else(|| {
                    GltfError::TooLarge("переполнение длины data URI изображения".into())
                })?;
            let mut uri = String::new();
            uri.try_reserve_exact(uri_capacity).map_err(|_| {
                GltfError::TooLarge("недостаточно памяти для data URI изображения".into())
            })?;
            uri.push_str(DATA_URI_PREFIX_IMAGE_PNG);
            uri.push_str(&encoded);
            insert_json(&mut image_json, "uri", Json::string(uri))?;
        } else {
            if views.len() >= limits.max_buffer_views {
                return Err(GltfError::LimitExceeded {
                    what: "bufferViews",
                    value: views.len().saturating_add(1),
                    limit: limits.max_buffer_views,
                });
            }
            align_buffer_to_four(buffer, limits)?;
            let start = buffer.len();
            reserve_buffer(buffer, png.len(), limits)?;
            buffer.extend_from_slice(&png);
            let view_index = finish_image_view(buffer, views, start)?;
            insert_json(
                &mut image_json,
                "bufferView",
                json_usize(view_index, "image bufferView")?,
            )?;
            insert_json(
                &mut image_json,
                "mimeType",
                Json::string(DATA_URI_MEDIA_IMAGE_PNG.to_owned()),
            )?;
        }
        images_json.push(image_json);
    }
    Ok(images_json)
}

fn encode_export_textures(asset: &GltfAsset) -> Result<Vec<Json>, GltfError> {
    let mut textures_json = try_vec_capacity(asset.textures.len(), "textures JSON")?;
    for texture in &asset.textures {
        let mut entry = Json::object();
        if !texture.name.is_empty() {
            insert_json(&mut entry, "name", Json::string(texture.name.clone()))?;
        }
        insert_json(
            &mut entry,
            "source",
            json_usize(texture.source, "texture source")?,
        )?;
        if let Some(sampler) = texture.sampler {
            insert_json(
                &mut entry,
                "sampler",
                json_usize(sampler, "texture sampler")?,
            )?;
        }
        textures_json.push(entry);
    }
    Ok(textures_json)
}

fn encode_export_samplers(asset: &GltfAsset) -> Result<Vec<Json>, GltfError> {
    let mut samplers_json = try_vec_capacity(asset.samplers.len(), "samplers JSON")?;
    for sampler in &asset.samplers {
        let mut entry = Json::object();
        if let Some(mag) = sampler.mag_filter {
            insert_json(
                &mut entry,
                "magFilter",
                json_uint(u64::from(mag), "magFilter")?,
            )?;
        }
        if let Some(min) = sampler.min_filter {
            insert_json(
                &mut entry,
                "minFilter",
                json_uint(u64::from(min), "minFilter")?,
            )?;
        }
        insert_json(
            &mut entry,
            "wrapS",
            json_uint(u64::from(sampler.wrap_s), "wrapS")?,
        )?;
        insert_json(
            &mut entry,
            "wrapT",
            json_uint(u64::from(sampler.wrap_t), "wrapT")?,
        )?;
        samplers_json.push(entry);
    }
    Ok(samplers_json)
}

fn encode_export_cameras(asset: &GltfAsset) -> Result<Vec<Json>, GltfError> {
    let mut cameras_json = try_vec_capacity(asset.cameras.len(), "cameras JSON")?;
    for camera in &asset.cameras {
        let mut entry = Json::object();
        if let Some(name) = &camera.name {
            insert_json(&mut entry, "name", Json::string(name.clone()))?;
        }
        match &camera.kind {
            GltfCameraKind::Perspective {
                yfov,
                aspect_ratio,
                znear,
                zfar,
            } => {
                insert_json(&mut entry, "type", Json::string("perspective"))?;
                let mut projection = Json::object();
                insert_json(
                    &mut projection,
                    "yfov",
                    Json::number(f64::from(*yfov)).map_err(GltfError::Json)?,
                )?;
                if let Some(aspect) = aspect_ratio {
                    insert_json(
                        &mut projection,
                        "aspectRatio",
                        Json::number(f64::from(*aspect)).map_err(GltfError::Json)?,
                    )?;
                }
                insert_json(
                    &mut projection,
                    "znear",
                    Json::number(f64::from(*znear)).map_err(GltfError::Json)?,
                )?;
                if let Some(far) = zfar {
                    insert_json(
                        &mut projection,
                        "zfar",
                        Json::number(f64::from(*far)).map_err(GltfError::Json)?,
                    )?;
                }
                insert_json(&mut entry, "perspective", projection)?;
            }
            GltfCameraKind::Orthographic {
                xmag,
                ymag,
                znear,
                zfar,
            } => {
                insert_json(&mut entry, "type", Json::string("orthographic"))?;
                let mut projection = Json::object();
                insert_json(
                    &mut projection,
                    "xmag",
                    Json::number(f64::from(*xmag)).map_err(GltfError::Json)?,
                )?;
                insert_json(
                    &mut projection,
                    "ymag",
                    Json::number(f64::from(*ymag)).map_err(GltfError::Json)?,
                )?;
                insert_json(
                    &mut projection,
                    "znear",
                    Json::number(f64::from(*znear)).map_err(GltfError::Json)?,
                )?;
                insert_json(
                    &mut projection,
                    "zfar",
                    Json::number(f64::from(*zfar)).map_err(GltfError::Json)?,
                )?;
                insert_json(&mut entry, "orthographic", projection)?;
            }
        }
        cameras_json.push(entry);
    }
    Ok(cameras_json)
}

fn encode_export_nodes(asset: &GltfAsset) -> Result<(Vec<Json>, Vec<Json>), GltfError> {
    let mut nodes = try_vec_capacity(asset.nodes.len(), "nodes JSON")?;
    let mut scene_roots = try_vec_capacity(asset.nodes.len(), "scene nodes JSON")?;
    for (node_index, node) in asset.nodes.iter().enumerate() {
        let mut object = Json::object();
        if !node.name.is_empty() {
            insert_json(&mut object, "name", Json::string(node.name.clone()))?;
        }
        if !node.children.is_empty() {
            let mut children = try_vec_capacity(node.children.len(), "node children JSON")?;
            for &child in &node.children {
                children.push(json_usize(child, "node child")?);
            }
            insert_json(&mut object, "children", Json::Array(children))?;
        }
        if let Some(mesh) = node.mesh {
            insert_json(&mut object, "mesh", json_usize(mesh, "node mesh")?)?;
        }
        if let Some(skin) = node.skin {
            insert_json(&mut object, "skin", json_usize(skin, "node skin")?)?;
        }
        if let Some(camera) = node.camera {
            insert_json(&mut object, "camera", json_usize(camera, "node camera")?)?;
        }
        match &node.transform {
            None => {}
            Some(GltfNodeTransform::Trs {
                translation,
                rotation,
                scale,
            }) => {
                insert_json(&mut object, "translation", json_f32_values(translation)?)?;
                insert_json(&mut object, "rotation", json_f32_values(rotation)?)?;
                insert_json(&mut object, "scale", json_f32_values(scale)?)?;
            }
            Some(GltfNodeTransform::Matrix(matrix)) => {
                let mut column_major = [0.0f32; 16];
                for column in 0..4 {
                    for row in 0..4 {
                        column_major[column * 4 + row] = matrix[row][column];
                    }
                }
                insert_json(&mut object, "matrix", json_f32_values(&column_major)?)?;
            }
        }
        if node.parent.is_none() {
            scene_roots.push(json_usize(node_index, "scene root node")?);
        }
        nodes.push(object);
    }
    Ok((nodes, scene_roots))
}

fn skin_needs_inverse_bind_matrices(skin: &GltfSkin) -> bool {
    let identity = identity_matrix4();
    skin.inverse_bind_matrices
        .iter()
        .any(|matrix| *matrix != identity)
}

fn encode_inverse_bind_matrices(
    skin: &GltfSkin,
    buffer: &mut Vec<u8>,
    views: &mut Vec<Json>,
    accessors: &mut Vec<Json>,
    limits: &GltfLimits,
) -> Result<usize, GltfError> {
    align_buffer_to_four(buffer, limits)?;
    let start = buffer.len();
    let bytes =
        skin.joints.len().checked_mul(64).ok_or_else(|| {
            GltfError::TooLarge("переполнение размера inverseBindMatrices".into())
        })?;
    reserve_buffer(buffer, bytes, limits)?;
    for matrix in &skin.inverse_bind_matrices {
        for column in 0..4 {
            for row in 0..4 {
                buffer.extend_from_slice(&matrix[row][column].to_le_bytes());
            }
        }
    }
    let view = finish_view_untargeted(buffer, views, start, "inverseBindMatrices")?;
    push_accessor(
        accessors,
        view,
        COMPONENT_FLOAT,
        skin.joints.len(),
        "MAT4",
        None,
    )
}

fn encode_export_skins(
    asset: &GltfAsset,
    buffer: &mut Vec<u8>,
    views: &mut Vec<Json>,
    accessors: &mut Vec<Json>,
    limits: &GltfLimits,
) -> Result<Vec<Json>, GltfError> {
    let mut skins_json = try_vec_capacity(asset.skins.len(), "skins JSON")?;
    for skin in &asset.skins {
        let mut entry = Json::object();
        if !skin.name.is_empty() {
            insert_json(&mut entry, "name", Json::string(skin.name.clone()))?;
        }
        let mut joints = try_vec_capacity(skin.joints.len(), "skin joints JSON")?;
        for &joint in &skin.joints {
            joints.push(json_usize(joint, "skin joint")?);
        }
        insert_json(&mut entry, "joints", Json::Array(joints))?;
        if let Some(skeleton) = skin.skeleton {
            insert_json(
                &mut entry,
                "skeleton",
                json_usize(skeleton, "skin skeleton")?,
            )?;
        }
        if skin_needs_inverse_bind_matrices(skin) {
            let accessor = encode_inverse_bind_matrices(skin, buffer, views, accessors, limits)?;
            insert_json(
                &mut entry,
                "inverseBindMatrices",
                json_usize(accessor, "inverseBindMatrices accessor")?,
            )?;
        }
        skins_json.push(entry);
    }
    Ok(skins_json)
}

fn encode_animation_times(
    channel: &GltfAnimationChannel,
    buffer: &mut Vec<u8>,
    views: &mut Vec<Json>,
    accessors: &mut Vec<Json>,
    limits: &GltfLimits,
) -> Result<usize, GltfError> {
    align_buffer_to_four(buffer, limits)?;
    let start = buffer.len();
    let bytes = channel
        .times
        .len()
        .checked_mul(4)
        .ok_or_else(|| GltfError::TooLarge("переполнение размера времён анимации".into()))?;
    reserve_buffer(buffer, bytes, limits)?;
    for time in &channel.times {
        buffer.extend_from_slice(&time.to_le_bytes());
    }
    let view = finish_view_untargeted(buffer, views, start, "animation input")?;
    let first = *channel
        .times
        .first()
        .ok_or_else(|| GltfError::InvalidAnimation("канал анимации без времён".into()))?;
    let last = *channel
        .times
        .last()
        .ok_or_else(|| GltfError::InvalidAnimation("канал анимации без времён".into()))?;
    let min = [first];
    let max = [last];
    push_accessor(
        accessors,
        view,
        COMPONENT_FLOAT,
        channel.times.len(),
        "SCALAR",
        Some((&min, &max)),
    )
}

fn encode_animation_values(
    channel: &GltfAnimationChannel,
    buffer: &mut Vec<u8>,
    views: &mut Vec<Json>,
    accessors: &mut Vec<Json>,
    limits: &GltfLimits,
) -> Result<usize, GltfError> {
    let output_count = channel
        .times
        .len()
        .checked_mul(channel.interpolation.count_multiplier())
        .ok_or_else(|| GltfError::TooLarge("переполнение числа ключей анимации".into()))?;
    let expected_values = output_count
        .checked_mul(channel.path.components())
        .ok_or_else(|| GltfError::TooLarge("переполнение числа значений анимации".into()))?;
    if channel.values.len() != expected_values {
        return Err(GltfError::InvalidAnimation(format!(
            "канал {:?}: число значений {} не соответствует ожидаемому {expected_values}",
            channel.path,
            channel.values.len()
        )));
    }
    align_buffer_to_four(buffer, limits)?;
    let start = buffer.len();
    let bytes = channel
        .values
        .len()
        .checked_mul(4)
        .ok_or_else(|| GltfError::TooLarge("переполнение размера значений анимации".into()))?;
    reserve_buffer(buffer, bytes, limits)?;
    for value in &channel.values {
        buffer.extend_from_slice(&value.to_le_bytes());
    }
    let view = finish_view_untargeted(buffer, views, start, "animation output")?;
    let shape = match channel.path {
        GltfAnimationPath::Translation | GltfAnimationPath::Scale => "VEC3",
        GltfAnimationPath::Rotation => "VEC4",
    };
    push_accessor(accessors, view, COMPONENT_FLOAT, output_count, shape, None)
}

fn encode_export_animations(
    asset: &GltfAsset,
    buffer: &mut Vec<u8>,
    views: &mut Vec<Json>,
    accessors: &mut Vec<Json>,
    limits: &GltfLimits,
) -> Result<Vec<Json>, GltfError> {
    let mut animations_json = try_vec_capacity(asset.animations.len(), "animations JSON")?;
    for animation in &asset.animations {
        let mut samplers = try_vec_capacity(animation.channels.len(), "animation samplers JSON")?;
        let mut channels = try_vec_capacity(animation.channels.len(), "animation channels JSON")?;
        for (channel_index, channel) in animation.channels.iter().enumerate() {
            let input = encode_animation_times(channel, buffer, views, accessors, limits)?;
            let output = encode_animation_values(channel, buffer, views, accessors, limits)?;
            let mut sampler = Json::object();
            insert_json(
                &mut sampler,
                "input",
                json_usize(input, "animation input accessor")?,
            )?;
            insert_json(
                &mut sampler,
                "output",
                json_usize(output, "animation output accessor")?,
            )?;
            insert_json(
                &mut sampler,
                "interpolation",
                Json::string(channel.interpolation.json_name()),
            )?;
            samplers.push(sampler);

            let mut target = Json::object();
            insert_json(
                &mut target,
                "node",
                json_usize(channel.target_node, "animation target node")?,
            )?;
            insert_json(&mut target, "path", Json::string(channel.path.json_name()))?;
            let mut channel_json = Json::object();
            insert_json(
                &mut channel_json,
                "sampler",
                json_usize(channel_index, "animation sampler index")?,
            )?;
            insert_json(&mut channel_json, "target", target)?;
            channels.push(channel_json);
        }
        let mut entry = Json::object();
        if !animation.name.is_empty() {
            insert_json(&mut entry, "name", Json::string(animation.name.clone()))?;
        }
        insert_json(&mut entry, "samplers", Json::Array(samplers))?;
        insert_json(&mut entry, "channels", Json::Array(channels))?;
        animations_json.push(entry);
    }
    Ok(animations_json)
}

fn validate_export_tables(asset: &GltfAsset, limits: &GltfLimits) -> Result<(), GltfError> {
    if asset.version != GLTF_VERSION_2_0 {
        return Err(GltfError::UnsupportedVersion(format!(
            "asset.version {:?}",
            asset.version
        )));
    }
    if let Some(generator) = &asset.generator {
        ensure_string_len(generator, "asset.generator", limits)?;
    }
    if asset.meshes.len() != asset.mesh_names.len()
        || asset.meshes.len() != asset.primitive_ranges.len()
    {
        return Err(GltfError::InvalidGltf(
            "размеры meshes, mesh_names и primitive_ranges не совпадают".into(),
        ));
    }
    if asset.meshes.is_empty() {
        return Err(GltfError::InvalidGltf("документ не содержит мешей".into()));
    }
    if asset.meshes.len() != asset.morph_targets.len()
        || asset.meshes.len() != asset.morph_weights.len()
    {
        return Err(GltfError::InvalidMorphTarget(
            "размеры morph_targets и morph_weights не совпадают с числом meshes".into(),
        ));
    }
    ensure_count(asset.meshes.len(), limits.max_meshes, "meshes")?;
    ensure_count(1, limits.max_buffers, "buffers")?;
    ensure_count(asset.materials.len(), limits.max_materials, "materials")?;
    ensure_count(asset.images.len(), limits.max_images, "images")?;
    ensure_count(asset.textures.len(), limits.max_textures, "textures")?;
    ensure_count(asset.samplers.len(), limits.max_samplers, "samplers")?;
    ensure_count(asset.cameras.len(), limits.max_cameras, "cameras")?;
    for (camera_index, camera) in asset.cameras.iter().enumerate() {
        validate_export_camera(camera, camera_index, limits)?;
    }
    for (image_index, image) in asset.images.iter().enumerate() {
        ensure_string_len(&image.name, "image name", limits)?;
        ensure_image_pixels(&image.texture, limits, &format!("images[{image_index}]"))?;
    }
    for (texture_index, texture) in asset.textures.iter().enumerate() {
        ensure_string_len(&texture.name, "texture name", limits)?;
        if texture.source >= asset.images.len() {
            return Err(GltfError::InvalidGltf(format!(
                "textures[{texture_index}].source {} вне диапазона изображений {}",
                texture.source,
                asset.images.len()
            )));
        }
        if let Some(sampler) = texture.sampler {
            if sampler >= asset.samplers.len() {
                return Err(GltfError::InvalidGltf(format!(
                    "textures[{texture_index}].sampler {sampler} вне диапазона сэмплеров {}",
                    asset.samplers.len()
                )));
            }
        }
    }
    for (sampler_index, sampler) in asset.samplers.iter().enumerate() {
        validate_export_sampler(sampler, sampler_index)?;
    }
    for (material_index, material) in asset.materials.iter().enumerate() {
        validate_export_material(material, material_index, limits, asset.textures.len())?;
    }
    Ok(())
}

fn validate_export_camera(
    camera: &GltfCamera,
    index: usize,
    limits: &GltfLimits,
) -> Result<(), GltfError> {
    let path = format!("cameras[{index}]");
    if let Some(name) = &camera.name {
        ensure_string_len(name, "camera name", limits)?;
    }
    match &camera.kind {
        GltfCameraKind::Perspective {
            yfov,
            aspect_ratio,
            znear,
            zfar,
        } => {
            let projection = format!("{path}.perspective");
            if !yfov.is_finite() {
                return Err(GltfError::NonFinite(format!("{projection}.yfov")));
            }
            if *yfov <= 0.0 || *yfov > std::f32::consts::PI {
                return Err(GltfError::InvalidCamera(format!(
                    "{projection}.yfov={yfov} должен быть в диапазоне (0, PI]"
                )));
            }
            if !znear.is_finite() {
                return Err(GltfError::NonFinite(format!("{projection}.znear")));
            }
            if *znear <= 0.0 {
                return Err(GltfError::InvalidCamera(format!(
                    "{projection}.znear={znear} должен быть положительным"
                )));
            }
            if let Some(aspect) = aspect_ratio {
                if !aspect.is_finite() {
                    return Err(GltfError::NonFinite(format!("{projection}.aspectRatio")));
                }
                if *aspect <= 0.0 {
                    return Err(GltfError::InvalidCamera(format!(
                        "{projection}.aspectRatio={aspect} должен быть положительным"
                    )));
                }
            }
            if let Some(far) = zfar {
                if !far.is_finite() {
                    return Err(GltfError::NonFinite(format!("{projection}.zfar")));
                }
                if *far <= *znear {
                    return Err(GltfError::InvalidCamera(format!(
                        "{projection}.zfar={far} должен быть больше znear={znear}"
                    )));
                }
            }
        }
        GltfCameraKind::Orthographic {
            xmag,
            ymag,
            znear,
            zfar,
        } => {
            let projection = format!("{path}.orthographic");
            if !xmag.is_finite() {
                return Err(GltfError::NonFinite(format!("{projection}.xmag")));
            }
            if *xmag <= 0.0 {
                return Err(GltfError::InvalidCamera(format!(
                    "{projection}.xmag={xmag} должен быть положительным"
                )));
            }
            if !ymag.is_finite() {
                return Err(GltfError::NonFinite(format!("{projection}.ymag")));
            }
            if *ymag <= 0.0 {
                return Err(GltfError::InvalidCamera(format!(
                    "{projection}.ymag={ymag} должен быть положительным"
                )));
            }
            if !znear.is_finite() {
                return Err(GltfError::NonFinite(format!("{projection}.znear")));
            }
            if *znear < 0.0 {
                return Err(GltfError::InvalidCamera(format!(
                    "{projection}.znear={znear} должен быть неотрицательным"
                )));
            }
            if !zfar.is_finite() {
                return Err(GltfError::NonFinite(format!("{projection}.zfar")));
            }
            if *zfar <= *znear {
                return Err(GltfError::InvalidCamera(format!(
                    "{projection}.zfar={zfar} должен быть больше znear={znear}"
                )));
            }
        }
    }
    Ok(())
}

fn validate_export_sampler(sampler: &GltfSampler, index: usize) -> Result<(), GltfError> {
    if let Some(mag) = sampler.mag_filter {
        if mag != FILTER_NEAREST && mag != FILTER_LINEAR {
            return Err(GltfError::InvalidGltf(format!(
                "samplers[{index}].magFilter {mag} не поддерживается"
            )));
        }
    }
    if let Some(min) = sampler.min_filter {
        if !matches!(
            min,
            FILTER_NEAREST
                | FILTER_LINEAR
                | FILTER_NEAREST_MIPMAP_NEAREST
                | FILTER_LINEAR_MIPMAP_NEAREST
                | FILTER_NEAREST_MIPMAP_LINEAR
                | FILTER_LINEAR_MIPMAP_LINEAR
        ) {
            return Err(GltfError::InvalidGltf(format!(
                "samplers[{index}].minFilter {min} не поддерживается"
            )));
        }
    }
    for (key, code) in [("wrapS", sampler.wrap_s), ("wrapT", sampler.wrap_t)] {
        if !matches!(
            code,
            WRAP_REPEAT | WRAP_CLAMP_TO_EDGE | WRAP_MIRRORED_REPEAT
        ) {
            return Err(GltfError::InvalidGltf(format!(
                "samplers[{index}].{key} {code} не поддерживается"
            )));
        }
    }
    Ok(())
}

fn encode_export_image(
    image: &GltfImage,
    index: usize,
    limits: &GltfLimits,
) -> Result<Vec<u8>, GltfError> {
    let png = image::encode_png(&image.texture).map_err(|error| match error {
        ImageError::LimitExceeded => {
            GltfError::TooLarge(format!("images[{index}]: превышен лимит кодирования PNG"))
        }
        other => GltfError::InvalidImage(format!("images[{index}]: {other}")),
    })?;
    ensure_byte_limit(png.len(), limits.max_image_bytes, "размер PNG изображения")?;
    Ok(png)
}

fn validate_mesh_geometry(mesh: &MeshAsset, mesh_path: &str) -> Result<(), GltfError> {
    for (vertex_index, vertex) in mesh.vertices.iter().enumerate() {
        if vertex
            .position
            .iter()
            .chain(vertex.uv.iter())
            .any(|component| !component.is_finite())
        {
            return Err(GltfError::NonFinite(format!(
                "{mesh_path}.vertices[{vertex_index}]"
            )));
        }
    }
    if let Some(normals) = mesh.normals() {
        if normals.len() != mesh.vertices.len() {
            return Err(GltfError::InvalidGltf(format!(
                "{mesh_path}: число нормалей {} не совпадает с числом вершин {}",
                normals.len(),
                mesh.vertices.len()
            )));
        }
        for (normal_index, normal) in normals.iter().enumerate() {
            if normal.iter().any(|component| !component.is_finite()) {
                return Err(GltfError::NonFinite(format!(
                    "{mesh_path}.normals[{normal_index}]"
                )));
            }
        }
    }
    if let Some(colors) = mesh.colors() {
        if colors.len() != mesh.vertices.len() {
            return Err(GltfError::InvalidGltf(format!(
                "{mesh_path}: число цветов {} не совпадает с числом вершин {}",
                colors.len(),
                mesh.vertices.len()
            )));
        }
        for (color_index, color) in colors.iter().enumerate() {
            for (component_index, component) in color.iter().enumerate() {
                if !component.is_finite() {
                    return Err(GltfError::NonFinite(format!(
                        "{mesh_path}.colors[{color_index}][{component_index}]"
                    )));
                }
                if !(0.0..=1.0).contains(component) {
                    return Err(GltfError::InvalidGltf(format!(
                        "{mesh_path}.colors[{color_index}][{component_index}]={component} вне диапазона [0, 1]"
                    )));
                }
            }
        }
    }
    if let Some(tangents) = mesh.tangents() {
        if tangents.len() != mesh.vertices.len() {
            return Err(GltfError::InvalidGltf(format!(
                "{mesh_path}: число тангентов {} не совпадает с числом вершин {}",
                tangents.len(),
                mesh.vertices.len()
            )));
        }
        for (tangent_index, tangent) in tangents.iter().enumerate() {
            validate_gltf_tangent(tangent, mesh_path, tangent_index)?;
        }
    }
    for (index_position, &index) in mesh.indices.iter().enumerate() {
        if usize::try_from(index).map_or(true, |value| value >= mesh.vertices.len()) {
            return Err(GltfError::InvalidGltf(format!(
                "{mesh_path}.indices[{index_position}] = {index} вне диапазона вершин {}",
                mesh.vertices.len()
            )));
        }
    }
    Ok(())
}

fn validate_primitive_range(
    mesh: &MeshAsset,
    range: &GltfPrimitiveRange,
    path: &str,
    expected_vertex: usize,
    expected_index: usize,
    material_count: usize,
) -> Result<(usize, usize), GltfError> {
    if let Some(material) = range.material {
        if material >= material_count {
            return Err(GltfError::InvalidGltf(format!(
                "{path}.material {material} вне диапазона материалов {material_count}"
            )));
        }
    }
    if range.vertex_start != expected_vertex {
        return Err(GltfError::InvalidGltf(format!(
            "{path}: vertex_start {} нарушает непрерывное покрытие (ожидается {expected_vertex})",
            range.vertex_start
        )));
    }
    if range.index_start != expected_index {
        return Err(GltfError::InvalidGltf(format!(
            "{path}: index_start {} нарушает непрерывное покрытие (ожидается {expected_index})",
            range.index_start
        )));
    }
    if range.vertex_count == 0 {
        return Err(GltfError::InvalidGltf(format!(
            "{path}: пустой диапазон вершин"
        )));
    }
    if range.index_count < 3 || range.index_count % 3 != 0 {
        return Err(GltfError::InvalidGltf(format!(
            "{path}: число индексов {} должно быть кратно 3 и не меньше 3",
            range.index_count
        )));
    }
    let vertex_end = range
        .vertex_start
        .checked_add(range.vertex_count)
        .ok_or_else(|| GltfError::InvalidGltf(format!("{path}: переполнение диапазона вершин")))?;
    if vertex_end > mesh.vertices.len() {
        return Err(GltfError::InvalidGltf(format!(
            "{path}: диапазон вершин {}..{vertex_end} выходит за пределы {}",
            range.vertex_start,
            mesh.vertices.len()
        )));
    }
    let index_end = range
        .index_start
        .checked_add(range.index_count)
        .ok_or_else(|| {
            GltfError::InvalidGltf(format!("{path}: переполнение диапазона индексов"))
        })?;
    if index_end > mesh.indices.len() {
        return Err(GltfError::InvalidGltf(format!(
            "{path}: диапазон индексов {}..{index_end} выходит за пределы {}",
            range.index_start,
            mesh.indices.len()
        )));
    }
    let index_slice = mesh
        .indices
        .get(range.index_start..index_end)
        .ok_or_else(|| GltfError::InvalidGltf(format!("{path}: индексы недоступны")))?;
    for (position, &index) in index_slice.iter().enumerate() {
        let converted = usize::try_from(index)
            .map_err(|_| GltfError::InvalidGltf(format!("{path}: индекс {index} вне диапазона")))?;
        if converted < range.vertex_start || converted >= vertex_end {
            return Err(GltfError::InvalidGltf(format!(
                "{path}: индекс {index} в позиции {position} вне диапазона вершин примитива {}..{vertex_end}",
                range.vertex_start
            )));
        }
    }
    Ok((vertex_end, index_end))
}

struct ExportTotals {
    vertices: usize,
    indices: usize,
    accessors: usize,
    views: usize,
    morph_values: usize,
}

fn validate_export_asset(asset: &GltfAsset, limits: &GltfLimits) -> Result<ExportStats, GltfError> {
    validate_export_tables(asset, limits)?;
    let mut totals = ExportTotals {
        vertices: 0,
        indices: 0,
        accessors: 0,
        views: 0,
        morph_values: 0,
    };
    validate_export_nodes(asset, limits)?;
    validate_export_skins(asset, limits, &mut totals)?;
    validate_export_animations(asset, limits, &mut totals)?;
    for (mesh_index, mesh) in asset.meshes.iter().enumerate() {
        validate_export_mesh(asset, mesh_index, mesh, limits, &mut totals)?;
    }
    Ok(ExportStats {
        accessor_count: totals.accessors,
        view_count: totals.views,
    })
}

fn validate_export_node_transform(
    transform: &GltfNodeTransform,
    path: &str,
) -> Result<(), GltfError> {
    match transform {
        GltfNodeTransform::Matrix(matrix) => {
            for (row_index, row) in matrix.iter().enumerate() {
                for (column_index, value) in row.iter().enumerate() {
                    if !value.is_finite() {
                        return Err(GltfError::NonFinite(format!(
                            "{path}.matrix[{row_index}][{column_index}]: NaN/Inf"
                        )));
                    }
                }
            }
            if matrix[3] != [0.0, 0.0, 0.0, 1.0] {
                return Err(GltfError::InvalidGltf(format!(
                    "{path}.matrix: нижняя строка аффинной матрицы должна быть [0, 0, 0, 1]"
                )));
            }
        }
        GltfNodeTransform::Trs {
            translation,
            rotation,
            scale,
        } => {
            for (component_index, value) in translation.iter().enumerate() {
                if !value.is_finite() {
                    return Err(GltfError::NonFinite(format!(
                        "{path}.translation[{component_index}]: NaN/Inf"
                    )));
                }
            }
            for (component_index, value) in scale.iter().enumerate() {
                if !value.is_finite() {
                    return Err(GltfError::NonFinite(format!(
                        "{path}.scale[{component_index}]: NaN/Inf"
                    )));
                }
            }
            let mut magnitude_squared = 0.0f64;
            for (component_index, value) in rotation.iter().enumerate() {
                if !value.is_finite() {
                    return Err(GltfError::NonFinite(format!(
                        "{path}.rotation[{component_index}]: NaN/Inf"
                    )));
                }
                magnitude_squared += f64::from(*value) * f64::from(*value);
            }
            if !magnitude_squared.is_finite() {
                return Err(GltfError::NonFinite(format!(
                    "{path}.rotation: квадрат нормы не является конечным"
                )));
            }
            if magnitude_squared <= 1.0e-12 {
                return Err(GltfError::InvalidGltf(format!(
                    "{path}.rotation: вырожденный кватернион"
                )));
            }
        }
    }
    Ok(())
}

fn validate_export_scenes(
    asset: &GltfAsset,
    node_count: usize,
    authored_nodes: bool,
    limits: &GltfLimits,
) -> Result<(), GltfError> {
    if asset.scenes.is_empty() {
        return Ok(());
    }
    for (scene_index, scene) in asset.scenes.iter().enumerate() {
        let path = format!("scenes[{scene_index}]");
        if let Some(name) = &scene.name {
            ensure_string_len(name, "scene name", limits)?;
        }
        ensure_count(scene.roots.len(), limits.max_nodes, "scene nodes")?;
        let mut seen = try_vec_capacity(node_count, "scene root flags")?;
        seen.resize(node_count, false);
        for (position, &root) in scene.roots.iter().enumerate() {
            if root >= node_count {
                return Err(GltfError::InvalidGltf(format!(
                    "{path}.nodes[{position}] {root} вне диапазона узлов {node_count}"
                )));
            }
            if authored_nodes {
                let node = asset.nodes.get(root).ok_or_else(|| {
                    GltfError::InvalidGltf(format!("{path}.nodes[{position}] недоступен"))
                })?;
                if node.parent.is_some() {
                    return Err(GltfError::InvalidGltf(format!(
                        "{path}.nodes[{position}]: узел {root} не является корневым"
                    )));
                }
            }
            let slot = seen.get_mut(root).ok_or_else(|| {
                GltfError::InvalidGltf(format!("{path}.nodes[{position}] вне диапазона"))
            })?;
            if *slot {
                return Err(GltfError::InvalidGltf(format!(
                    "{path}.nodes: повторяющийся корневой узел {root}"
                )));
            }
            *slot = true;
        }
    }
    if let Some(default_scene) = asset.default_scene {
        if default_scene >= asset.scenes.len() {
            return Err(GltfError::InvalidGltf(format!(
                "scene {default_scene} вне диапазона сцен {}",
                asset.scenes.len()
            )));
        }
    }
    Ok(())
}

fn validate_export_node_camera(
    node: &GltfNode,
    camera_count: usize,
    path: &str,
) -> Result<(), GltfError> {
    if let Some(camera) = node.camera {
        if camera >= camera_count {
            return Err(GltfError::InvalidGltf(format!(
                "{path}.camera {camera} вне диапазона камер {camera_count}"
            )));
        }
    }
    Ok(())
}

fn validate_export_nodes(asset: &GltfAsset, limits: &GltfLimits) -> Result<(), GltfError> {
    let authored_nodes = !asset.nodes.is_empty();
    let node_count = if authored_nodes {
        asset.nodes.len()
    } else {
        asset.meshes.len()
    };
    ensure_count(node_count, limits.max_nodes, "nodes")?;
    let scene_count = if asset.scenes.is_empty() {
        1
    } else {
        asset.scenes.len()
    };
    ensure_count(scene_count, limits.max_scenes, "scenes")?;
    validate_export_scenes(asset, node_count, authored_nodes, limits)?;
    if !authored_nodes {
        return Ok(());
    }
    validate_asset_node_hierarchy(&asset.nodes)?;
    for (node_index, node) in asset.nodes.iter().enumerate() {
        let path = format!("nodes[{node_index}]");
        ensure_string_len(&node.name, "node name", limits)?;
        if let Some(mesh) = node.mesh {
            if mesh >= asset.meshes.len() {
                return Err(GltfError::InvalidGltf(format!(
                    "{path}.mesh {mesh} вне диапазона мешей {}",
                    asset.meshes.len()
                )));
            }
        }
        if let Some(skin) = node.skin {
            if node.mesh.is_none() {
                return Err(GltfError::InvalidGltf(format!(
                    "{path}.skin: по спецификации glTF skin требует mesh у того же узла"
                )));
            }
            if skin >= asset.skins.len() {
                return Err(GltfError::InvalidGltf(format!(
                    "{path}.skin {skin} вне диапазона скинов {}",
                    asset.skins.len()
                )));
            }
        }
        validate_export_node_camera(node, asset.cameras.len(), &path)?;
        if let Some(transform) = &node.transform {
            validate_export_node_transform(transform, &path)?;
        }
    }
    let len = asset.nodes.len();
    let mut visited = try_vec_capacity(len, "node visited flags")?;
    visited.resize(len, false);
    let mut stack = try_vec_capacity(len, "node traversal stack")?;
    for node_index in (0..len).rev() {
        if asset
            .nodes
            .get(node_index)
            .is_some_and(|node| node.parent.is_none())
        {
            stack.push((node_index, 0usize));
        }
    }
    let mut visited_count = 0usize;
    while let Some((node_index, depth)) = stack.pop() {
        if depth > limits.max_node_depth {
            return Err(GltfError::LimitExceeded {
                what: "node depth",
                value: depth,
                limit: limits.max_node_depth,
            });
        }
        let slot = visited.get_mut(node_index).ok_or_else(|| {
            GltfError::InvalidGltf(format!("nodes[{node_index}]: индекс вне диапазона"))
        })?;
        if *slot {
            return Err(GltfError::InvalidGltf(format!(
                "nodes[{node_index}]: цикл или повторное посещение"
            )));
        }
        *slot = true;
        visited_count += 1;
        let node = asset
            .nodes
            .get(node_index)
            .ok_or_else(|| GltfError::InvalidGltf(format!("nodes[{node_index}] недоступен")))?;
        let child_depth = depth.checked_add(1).ok_or(GltfError::LimitExceeded {
            what: "node depth",
            value: usize::MAX,
            limit: limits.max_node_depth,
        })?;
        for child in node.children.iter().rev() {
            stack.push((*child, child_depth));
        }
    }
    if visited_count != len {
        return Err(GltfError::InvalidGltf(
            "иерархия nodes содержит цикл".into(),
        ));
    }
    Ok(())
}

fn validate_export_skins(
    asset: &GltfAsset,
    limits: &GltfLimits,
    totals: &mut ExportTotals,
) -> Result<(), GltfError> {
    if asset.skins.is_empty() {
        return Ok(());
    }
    ensure_count(asset.skins.len(), limits.max_skins, "skins")?;
    if asset.nodes.is_empty() {
        return Err(GltfError::InvalidSkin(
            "для экспорта skins требуется непустой список nodes".into(),
        ));
    }
    let node_count = asset.nodes.len();
    for (skin_index, skin) in asset.skins.iter().enumerate() {
        let path = format!("skins[{skin_index}]");
        ensure_string_len(&skin.name, "skin name", limits)?;
        if skin.joints.is_empty() {
            return Err(GltfError::InvalidSkin(format!(
                "{path}.joints: требуется хотя бы один сустав"
            )));
        }
        ensure_count(skin.joints.len(), limits.max_skin_joints, "skin joints")?;
        let mut seen = try_vec_capacity(node_count, "skin joint flags")?;
        seen.resize(node_count, false);
        for (position, &joint) in skin.joints.iter().enumerate() {
            if joint >= node_count {
                return Err(GltfError::InvalidSkin(format!(
                    "{path}.joints[{position}] {joint} вне диапазона узлов {node_count}"
                )));
            }
            let slot = seen.get_mut(joint).ok_or_else(|| {
                GltfError::InvalidSkin(format!("{path}.joints[{position}] вне диапазона"))
            })?;
            if *slot {
                return Err(GltfError::InvalidSkin(format!(
                    "{path}.joints: сустав {joint} указан повторно"
                )));
            }
            *slot = true;
        }
        if let Some(skeleton) = skin.skeleton {
            if skeleton >= node_count {
                return Err(GltfError::InvalidSkin(format!(
                    "{path}.skeleton {skeleton} вне диапазона узлов {node_count}"
                )));
            }
        }
        if skin.inverse_bind_matrices.len() != skin.joints.len() {
            return Err(GltfError::InvalidSkin(format!(
                "{path}.inverse_bind_matrices: число матриц {} не равно числу суставов {}",
                skin.inverse_bind_matrices.len(),
                skin.joints.len()
            )));
        }
        for (matrix_index, matrix) in skin.inverse_bind_matrices.iter().enumerate() {
            for (row_index, row) in matrix.iter().enumerate() {
                for (column_index, value) in row.iter().enumerate() {
                    if !value.is_finite() {
                        return Err(GltfError::NonFinite(format!(
                            "{path}.inverse_bind_matrices[{matrix_index}][{row_index}][{column_index}]: NaN/Inf"
                        )));
                    }
                }
            }
        }
        if skin_needs_inverse_bind_matrices(skin) {
            ensure_count(
                skin.joints.len(),
                limits.max_accessor_count,
                "accessor count",
            )?;
            totals.accessors =
                accumulate_limit(totals.accessors, 1, limits.max_accessors, "accessors")?;
            totals.views =
                accumulate_limit(totals.views, 1, limits.max_buffer_views, "bufferViews")?;
        }
    }
    Ok(())
}

fn validate_export_animations(
    asset: &GltfAsset,
    limits: &GltfLimits,
    totals: &mut ExportTotals,
) -> Result<(), GltfError> {
    if asset.animations.is_empty() {
        return Ok(());
    }
    ensure_count(asset.animations.len(), limits.max_animations, "animations")?;
    if asset.nodes.is_empty() {
        return Err(GltfError::InvalidAnimation(
            "для экспорта animations требуется непустой список nodes".into(),
        ));
    }
    let node_count = asset.nodes.len();
    for (animation_index, animation) in asset.animations.iter().enumerate() {
        let path = format!("animations[{animation_index}]");
        ensure_string_len(&animation.name, "animation name", limits)?;
        if animation.channels.is_empty() {
            return Err(GltfError::InvalidAnimation(format!(
                "{path}.channels: список не может быть пустым"
            )));
        }
        ensure_count(
            animation.channels.len(),
            limits.max_animation_channels,
            "animation channels",
        )?;
        ensure_count(
            animation.channels.len(),
            limits.max_animation_samplers,
            "animation samplers",
        )?;
        let mut channel_keys =
            try_vec_capacity(animation.channels.len(), "animation channel keys")?;
        for (channel_index, channel) in animation.channels.iter().enumerate() {
            let channel_path = format!("{path}.channels[{channel_index}]");
            if channel.target_node >= node_count {
                return Err(GltfError::InvalidAnimation(format!(
                    "{channel_path}.target.node {} вне диапазона узлов {node_count}",
                    channel.target_node
                )));
            }
            channel_keys.push((channel.target_node, channel.path.key_code()));
            ensure_count(
                channel.times.len(),
                limits.max_animation_keyframes,
                "animation keyframes",
            )?;
            ensure_count(
                channel.times.len(),
                limits.max_accessor_count,
                "accessor count",
            )?;
            validate_animation_times(&channel.times, &format!("{channel_path}.input"))?;
            let output_count = channel
                .times
                .len()
                .checked_mul(channel.interpolation.count_multiplier())
                .ok_or_else(|| {
                    GltfError::TooLarge(format!("{channel_path}: переполнение числа ключей"))
                })?;
            ensure_count(output_count, limits.max_accessor_count, "accessor count")?;
            let expected_values = output_count
                .checked_mul(channel.path.components())
                .ok_or_else(|| {
                    GltfError::TooLarge(format!("{channel_path}: переполнение числа значений"))
                })?;
            ensure_count(
                expected_values,
                limits.max_animation_values,
                "animation values",
            )?;
            if channel.values.len() != expected_values {
                return Err(GltfError::InvalidAnimation(format!(
                    "{channel_path}: число значений {} не соответствует ожидаемому {expected_values}",
                    channel.values.len()
                )));
            }
            for (value_index, &value) in channel.values.iter().enumerate() {
                if !value.is_finite() {
                    return Err(GltfError::NonFinite(format!(
                        "{channel_path}.values[{value_index}]: NaN/Inf"
                    )));
                }
            }
            totals.accessors =
                accumulate_limit(totals.accessors, 2, limits.max_accessors, "accessors")?;
            totals.views =
                accumulate_limit(totals.views, 2, limits.max_buffer_views, "bufferViews")?;
        }
        channel_keys.sort_unstable();
        for pair in channel_keys.windows(2) {
            if pair[0] == pair[1] {
                return Err(GltfError::InvalidAnimation(format!(
                    "{path}: повторяющийся канал node={} пути",
                    pair[0].0
                )));
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_lines)] // Exhaustive schema/GL command dispatch kept linear with strict validation order.
fn validate_export_mesh(
    asset: &GltfAsset,
    mesh_index: usize,
    mesh: &MeshAsset,
    limits: &GltfLimits,
    totals: &mut ExportTotals,
) -> Result<(), GltfError> {
    let mesh_path = format!("meshes[{mesh_index}]");
    let mesh_name = asset
        .mesh_names
        .get(mesh_index)
        .ok_or_else(|| GltfError::InvalidGltf(format!("{mesh_path}: отсутствует имя меша")))?;
    ensure_string_len(mesh_name, "mesh name", limits)?;
    let ranges = asset.primitive_ranges.get(mesh_index).ok_or_else(|| {
        GltfError::InvalidGltf(format!("{mesh_path}: отсутствуют диапазоны примитивов"))
    })?;
    validate_mesh_geometry(mesh, &mesh_path)?;
    ensure_count(
        ranges.len(),
        limits.max_primitives_per_mesh,
        "primitives per mesh",
    )?;
    if ranges.is_empty() {
        return Err(GltfError::InvalidGltf(format!(
            "{mesh_path}: нет примитивов"
        )));
    }
    let morph_targets = validate_export_morph_targets(asset, mesh_index, mesh, limits, totals)?;
    let morph_accessors_per_primitive = morph_target_accessor_count(&mesh_path, morph_targets)?;
    let mut expected_vertex = 0usize;
    let mut expected_index = 0usize;
    let mut mesh_vertices = 0usize;
    let mut mesh_indices = 0usize;
    for (range_index, range) in ranges.iter().enumerate() {
        let range_path = format!("{mesh_path}.primitives[{range_index}]");
        let (vertex_end, index_end) = validate_primitive_range(
            mesh,
            range,
            &range_path,
            expected_vertex,
            expected_index,
            asset.materials.len(),
        )?;
        ensure_count(
            range.vertex_count,
            limits.max_accessor_count,
            "accessor count",
        )?;
        ensure_count(
            range.index_count,
            limits.max_accessor_count,
            "accessor count",
        )?;
        mesh_vertices = accumulate_limit(
            mesh_vertices,
            range.vertex_count,
            limits.max_vertices_per_mesh,
            "vertices per mesh",
        )?;
        mesh_indices = accumulate_limit(
            mesh_indices,
            range.index_count,
            limits.max_indices_per_mesh,
            "indices per mesh",
        )?;
        let mut base_accessor_count: usize = 3;
        if mesh.normals().is_some() {
            base_accessor_count += 1;
        }
        if mesh.colors().is_some() {
            base_accessor_count += 1;
        }
        if mesh.tangents().is_some() {
            base_accessor_count += 1;
        }
        let accessor_count = base_accessor_count
            .checked_add(morph_accessors_per_primitive)
            .ok_or_else(|| {
                GltfError::TooLarge(format!("{mesh_path}: переполнение числа аксессоров"))
            })?;
        totals.vertices = accumulate_limit(
            totals.vertices,
            range.vertex_count,
            limits.max_total_vertices,
            "total vertices",
        )?;
        totals.indices = accumulate_limit(
            totals.indices,
            range.index_count,
            limits.max_total_indices,
            "total indices",
        )?;
        totals.accessors = accumulate_limit(
            totals.accessors,
            accessor_count,
            limits.max_accessors,
            "accessors",
        )?;
        totals.views = accumulate_limit(
            totals.views,
            accessor_count,
            limits.max_buffer_views,
            "bufferViews",
        )?;
        expected_vertex = vertex_end;
        expected_index = index_end;
    }
    if expected_vertex != mesh.vertices.len() || expected_index != mesh.indices.len() {
        return Err(GltfError::InvalidGltf(format!(
            "{mesh_path}: примитивы покрывают {expected_vertex} из {} вершин и {expected_index} из {} индексов",
            mesh.vertices.len(),
            mesh.indices.len()
        )));
    }
    Ok(())
}

fn validate_export_morph_targets<'a>(
    asset: &'a GltfAsset,
    mesh_index: usize,
    mesh: &MeshAsset,
    limits: &GltfLimits,
    totals: &mut ExportTotals,
) -> Result<&'a [GltfMorphTarget], GltfError> {
    let mesh_path = format!("meshes[{mesh_index}]");
    let morph_targets = asset.morph_targets.get(mesh_index).ok_or_else(|| {
        GltfError::InvalidMorphTarget(format!("{mesh_path}: отсутствуют morph_targets"))
    })?;
    let morph_weights = asset.morph_weights.get(mesh_index).ok_or_else(|| {
        GltfError::InvalidMorphTarget(format!("{mesh_path}: отсутствуют morph_weights"))
    })?;
    ensure_count(
        morph_targets.len(),
        limits.max_morph_targets,
        "morph targets",
    )?;
    if morph_weights.len() != morph_targets.len() {
        return Err(GltfError::InvalidMorphTarget(format!(
            "{mesh_path}.weights: число весов {} не совпадает с числом morph targets {}",
            morph_weights.len(),
            morph_targets.len()
        )));
    }
    for (weight_index, &weight) in morph_weights.iter().enumerate() {
        if !weight.is_finite() {
            return Err(GltfError::NonFinite(format!(
                "{mesh_path}.weights[{weight_index}]: NaN/Inf"
            )));
        }
        if !(0.0..=1.0).contains(&weight) {
            return Err(GltfError::InvalidMorphTarget(format!(
                "{mesh_path}.weights[{weight_index}]={weight} вне диапазона [0, 1]"
            )));
        }
    }
    for (target_index, target) in morph_targets.iter().enumerate() {
        let target_path = format!("{mesh_path}.targets[{target_index}]");
        validate_export_morph_target_data(target, mesh.vertices.len(), &target_path)?;
        totals.morph_values = accumulate_limit(
            totals.morph_values,
            morph_target_value_count(target)?,
            limits.max_morph_values,
            "morph values",
        )?;
    }
    Ok(morph_targets)
}

fn validate_export_morph_target_data(
    target: &GltfMorphTarget,
    vertex_count: usize,
    target_path: &str,
) -> Result<(), GltfError> {
    if target.positions.len() != vertex_count {
        return Err(GltfError::InvalidMorphTarget(format!(
            "{target_path}.positions: число значений {} не совпадает с числом вершин {vertex_count}",
            target.positions.len()
        )));
    }
    for (position_index, position) in target.positions.iter().enumerate() {
        if position.iter().any(|component| !component.is_finite()) {
            return Err(GltfError::NonFinite(format!(
                "{target_path}.positions[{position_index}]: NaN/Inf"
            )));
        }
    }
    if let Some(normals) = &target.normals {
        if normals.len() != vertex_count {
            return Err(GltfError::InvalidMorphTarget(format!(
                "{target_path}.normals: число значений {} не совпадает с числом вершин {vertex_count}",
                normals.len()
            )));
        }
        for (normal_index, normal) in normals.iter().enumerate() {
            if normal.iter().any(|component| !component.is_finite()) {
                return Err(GltfError::NonFinite(format!(
                    "{target_path}.normals[{normal_index}]: NaN/Inf"
                )));
            }
        }
    }
    if let Some(tangents) = &target.tangents {
        if tangents.len() != vertex_count {
            return Err(GltfError::InvalidMorphTarget(format!(
                "{target_path}.tangents: число значений {} не совпадает с числом вершин {vertex_count}",
                tangents.len()
            )));
        }
        for (tangent_index, tangent) in tangents.iter().enumerate() {
            if tangent.iter().any(|component| !component.is_finite()) {
                return Err(GltfError::NonFinite(format!(
                    "{target_path}.tangents[{tangent_index}]: NaN/Inf"
                )));
            }
        }
    }
    Ok(())
}

fn morph_target_accessor_count(
    mesh_path: &str,
    morph_targets: &[GltfMorphTarget],
) -> Result<usize, GltfError> {
    let mut count = 0usize;
    for target in morph_targets {
        let mut target_accessors = 1usize;
        if target.normals.is_some() {
            target_accessors += 1;
        }
        if target.tangents.is_some() {
            target_accessors += 1;
        }
        count = count.checked_add(target_accessors).ok_or_else(|| {
            GltfError::TooLarge(format!("{mesh_path}: переполнение числа morph аксессоров"))
        })?;
    }
    Ok(count)
}

fn validate_export_factor(value: f32, path: &str, min: f32, max: f32) -> Result<(), GltfError> {
    if !value.is_finite() {
        return Err(GltfError::NonFinite(path.to_owned()));
    }
    if !(min..=max).contains(&value) {
        return Err(GltfError::InvalidGltf(format!(
            "{path}={value} вне диапазона [{min}, {max}]"
        )));
    }
    Ok(())
}

fn validate_export_texture_ref(
    reference: &GltfTextureRef,
    path: &str,
    texture_count: usize,
    limits: &GltfLimits,
    allow_scale: bool,
    allow_strength: bool,
) -> Result<(), GltfError> {
    if reference.texture >= texture_count {
        return Err(GltfError::InvalidGltf(format!(
            "{path}.index {} вне диапазона текстур {texture_count}",
            reference.texture
        )));
    }
    if let Some(coord) = reference.tex_coord {
        if coord > limits.max_tex_coord {
            return Err(GltfError::LimitExceeded {
                what: "texCoord",
                value: usize::try_from(coord).unwrap_or(usize::MAX),
                limit: usize::try_from(limits.max_tex_coord).unwrap_or(usize::MAX),
            });
        }
    }
    match reference.scale {
        Some(scale) if allow_scale => {
            if !scale.is_finite() {
                return Err(GltfError::NonFinite(format!("{path}.scale")));
            }
            if scale <= 0.0 {
                return Err(GltfError::InvalidGltf(format!(
                    "{path}.scale={scale} должно быть положительным"
                )));
            }
        }
        Some(_) => {
            return Err(GltfError::InvalidGltf(format!(
                "{path}.scale недопустим для этого поля текстуры"
            )))
        }
        None => {}
    }
    match reference.strength {
        Some(strength) if allow_strength => {
            if !strength.is_finite() {
                return Err(GltfError::NonFinite(format!("{path}.strength")));
            }
            if strength <= 0.0 {
                return Err(GltfError::InvalidGltf(format!(
                    "{path}.strength={strength} должно быть положительным"
                )));
            }
        }
        Some(_) => {
            return Err(GltfError::InvalidGltf(format!(
                "{path}.strength недопустим для этого поля текстуры"
            )))
        }
        None => {}
    }
    Ok(())
}

fn validate_export_material(
    material: &GltfMaterial,
    index: usize,
    limits: &GltfLimits,
    texture_count: usize,
) -> Result<(), GltfError> {
    let path = format!("materials[{index}]");
    ensure_string_len(&material.name, "material name", limits)?;
    for (component_index, value) in material.base_color_factor.iter().enumerate() {
        validate_export_factor(
            *value,
            &format!("{path}.baseColorFactor[{component_index}]"),
            0.0,
            1.0,
        )?;
    }
    validate_export_factor(
        material.metallic_factor,
        &format!("{path}.metallicFactor"),
        0.0,
        1.0,
    )?;
    validate_export_factor(
        material.roughness_factor,
        &format!("{path}.roughnessFactor"),
        0.0,
        1.0,
    )?;
    for (component_index, value) in material.emissive_factor.iter().enumerate() {
        validate_export_factor(
            *value,
            &format!("{path}.emissiveFactor[{component_index}]"),
            0.0,
            1.0,
        )?;
    }
    if let Some(cutoff) = material.alpha_cutoff {
        validate_export_factor(cutoff, &format!("{path}.alphaCutoff"), 0.0, 1.0)?;
    }
    if let Some(reference) = &material.base_color_texture {
        validate_export_texture_ref(
            reference,
            &format!("{path}.baseColorTexture"),
            texture_count,
            limits,
            false,
            false,
        )?;
    }
    if let Some(reference) = &material.metallic_roughness_texture {
        validate_export_texture_ref(
            reference,
            &format!("{path}.metallicRoughnessTexture"),
            texture_count,
            limits,
            false,
            false,
        )?;
    }
    if let Some(reference) = &material.normal_texture {
        validate_export_texture_ref(
            reference,
            &format!("{path}.normalTexture"),
            texture_count,
            limits,
            true,
            false,
        )?;
    }
    if let Some(reference) = &material.occlusion_texture {
        validate_export_texture_ref(
            reference,
            &format!("{path}.occlusionTexture"),
            texture_count,
            limits,
            false,
            true,
        )?;
    }
    if let Some(reference) = &material.emissive_texture {
        validate_export_texture_ref(
            reference,
            &format!("{path}.emissiveTexture"),
            texture_count,
            limits,
            false,
            false,
        )?;
    }
    Ok(())
}

fn json_f32_values(values: &[f32]) -> Result<Json, GltfError> {
    let mut array = try_vec_capacity(values.len(), "JSON float array")?;
    for value in values {
        if !value.is_finite() {
            return Err(GltfError::NonFinite("float array".to_owned()));
        }
        array.push(Json::number(f64::from(*value)).map_err(GltfError::Json)?);
    }
    Ok(Json::Array(array))
}

fn texture_ref_to_json(
    reference: &GltfTextureRef,
    allow_scale: bool,
    allow_strength: bool,
) -> Result<Json, GltfError> {
    let mut object = Json::object();
    insert_json(
        &mut object,
        "index",
        json_usize(reference.texture, "texture index")?,
    )?;
    if let Some(coord) = reference.tex_coord {
        insert_json(
            &mut object,
            "texCoord",
            json_uint(u64::from(coord), "texCoord")?,
        )?;
    }
    if allow_scale {
        if let Some(scale) = reference.scale {
            insert_json(
                &mut object,
                "scale",
                Json::number(f64::from(scale)).map_err(GltfError::Json)?,
            )?;
        }
    }
    if allow_strength {
        if let Some(strength) = reference.strength {
            insert_json(
                &mut object,
                "strength",
                Json::number(f64::from(strength)).map_err(GltfError::Json)?,
            )?;
        }
    }
    Ok(object)
}

fn material_to_json(material: &GltfMaterial) -> Result<Json, GltfError> {
    let mut pbr = Json::object();
    insert_json(
        &mut pbr,
        "baseColorFactor",
        json_f32_values(&material.base_color_factor)?,
    )?;
    insert_json(
        &mut pbr,
        "metallicFactor",
        Json::number(f64::from(material.metallic_factor)).map_err(GltfError::Json)?,
    )?;
    insert_json(
        &mut pbr,
        "roughnessFactor",
        Json::number(f64::from(material.roughness_factor)).map_err(GltfError::Json)?,
    )?;
    if let Some(reference) = &material.base_color_texture {
        insert_json(
            &mut pbr,
            "baseColorTexture",
            texture_ref_to_json(reference, false, false)?,
        )?;
    }
    if let Some(reference) = &material.metallic_roughness_texture {
        insert_json(
            &mut pbr,
            "metallicRoughnessTexture",
            texture_ref_to_json(reference, false, false)?,
        )?;
    }
    let alpha_mode = match material.alpha_mode {
        GltfAlphaMode::Opaque => "OPAQUE",
        GltfAlphaMode::Mask => "MASK",
        GltfAlphaMode::Blend => "BLEND",
    };
    let mut object = Json::object();
    insert_json(&mut object, "name", Json::string(material.name.clone()))?;
    insert_json(&mut object, "pbrMetallicRoughness", pbr)?;
    if let Some(reference) = &material.normal_texture {
        insert_json(
            &mut object,
            "normalTexture",
            texture_ref_to_json(reference, true, false)?,
        )?;
    }
    if let Some(reference) = &material.occlusion_texture {
        insert_json(
            &mut object,
            "occlusionTexture",
            texture_ref_to_json(reference, false, true)?,
        )?;
    }
    if let Some(reference) = &material.emissive_texture {
        insert_json(
            &mut object,
            "emissiveTexture",
            texture_ref_to_json(reference, false, false)?,
        )?;
    }
    insert_json(
        &mut object,
        "emissiveFactor",
        json_f32_values(&material.emissive_factor)?,
    )?;
    if let Some(cutoff) = material.alpha_cutoff {
        insert_json(
            &mut object,
            "alphaCutoff",
            Json::number(f64::from(cutoff)).map_err(GltfError::Json)?,
        )?;
    }
    insert_json(
        &mut object,
        "doubleSided",
        Json::Bool(material.double_sided),
    )?;
    insert_json(&mut object, "alphaMode", Json::string(alpha_mode))?;
    Ok(object)
}

fn position_bounds(vertices: &[Vertex3]) -> Result<([f32; 3], [f32; 3]), GltfError> {
    let first = vertices
        .first()
        .ok_or_else(|| GltfError::InvalidGltf("примитив без вершин при экспорте".into()))?;
    let mut min = first.position;
    let mut max = first.position;
    for vertex in vertices.iter().skip(1) {
        for component in 0..3 {
            if vertex.position[component] < min[component] {
                min[component] = vertex.position[component];
            }
            if vertex.position[component] > max[component] {
                max[component] = vertex.position[component];
            }
        }
    }
    Ok((min, max))
}

fn align_buffer_to_four(buffer: &mut Vec<u8>, limits: &GltfLimits) -> Result<(), GltfError> {
    let remainder = buffer.len() % 4;
    if remainder != 0 {
        let padding = 4 - remainder;
        reserve_buffer(buffer, padding, limits)?;
        for _ in 0..padding {
            buffer.push(0);
        }
    }
    Ok(())
}

fn reserve_buffer(
    buffer: &mut Vec<u8>,
    additional: usize,
    limits: &GltfLimits,
) -> Result<(), GltfError> {
    let new_len = buffer
        .len()
        .checked_add(additional)
        .ok_or_else(|| GltfError::TooLarge("переполнение размера буфера glTF".into()))?;
    ensure_byte_limit(new_len, limits.max_buffer_bytes, "размер буфера")?;
    ensure_byte_limit(
        new_len,
        limits.max_total_buffer_bytes,
        "суммарный размер буферов",
    )?;
    if additional > 0 {
        buffer
            .try_reserve(additional)
            .map_err(|_| GltfError::TooLarge("недостаточно памяти для буфера glTF".into()))?;
    }
    Ok(())
}

fn finish_view(
    buffer: &[u8],
    views: &mut Vec<Json>,
    start_offset: usize,
    target: u64,
) -> Result<usize, GltfError> {
    let byte_length = buffer
        .len()
        .checked_sub(start_offset)
        .ok_or_else(|| GltfError::InvalidGltf("внутренняя ошибка смещения bufferView".into()))?;
    if byte_length == 0 {
        return Err(GltfError::InvalidGltf(
            "пустой bufferView при экспорте".into(),
        ));
    }
    let view_index = views.len();
    let mut view = Json::object();
    insert_json(&mut view, "buffer", json_uint(0, "buffer index")?)?;
    insert_json(
        &mut view,
        "byteOffset",
        json_usize(start_offset, "bufferView byteOffset")?,
    )?;
    insert_json(
        &mut view,
        "byteLength",
        json_usize(byte_length, "bufferView byteLength")?,
    )?;
    insert_json(&mut view, "target", json_uint(target, "bufferView target")?)?;
    views.push(view);
    Ok(view_index)
}

fn finish_view_untargeted(
    buffer: &[u8],
    views: &mut Vec<Json>,
    start_offset: usize,
    what: &'static str,
) -> Result<usize, GltfError> {
    let byte_length = buffer
        .len()
        .checked_sub(start_offset)
        .ok_or_else(|| GltfError::InvalidGltf("внутренняя ошибка смещения bufferView".into()))?;
    if byte_length == 0 {
        return Err(GltfError::InvalidGltf(format!(
            "пустой bufferView {what} при экспорте"
        )));
    }
    let view_index = views.len();
    let mut view = Json::object();
    insert_json(&mut view, "buffer", json_uint(0, "buffer index")?)?;
    insert_json(
        &mut view,
        "byteOffset",
        json_usize(start_offset, "bufferView byteOffset")?,
    )?;
    insert_json(
        &mut view,
        "byteLength",
        json_usize(byte_length, "bufferView byteLength")?,
    )?;
    views.push(view);
    Ok(view_index)
}

fn finish_image_view(
    buffer: &[u8],
    views: &mut Vec<Json>,
    start_offset: usize,
) -> Result<usize, GltfError> {
    let byte_length = buffer
        .len()
        .checked_sub(start_offset)
        .ok_or_else(|| GltfError::InvalidGltf("внутренняя ошибка смещения bufferView".into()))?;
    if byte_length == 0 {
        return Err(GltfError::InvalidGltf(
            "пустой bufferView изображения при экспорте".into(),
        ));
    }
    let view_index = views.len();
    let mut view = Json::object();
    insert_json(&mut view, "buffer", json_uint(0, "buffer index")?)?;
    insert_json(
        &mut view,
        "byteOffset",
        json_usize(start_offset, "bufferView byteOffset")?,
    )?;
    insert_json(
        &mut view,
        "byteLength",
        json_usize(byte_length, "bufferView byteLength")?,
    )?;
    views.push(view);
    Ok(view_index)
}

fn push_accessor(
    accessors: &mut Vec<Json>,
    view_index: usize,
    component_type: u32,
    count: usize,
    shape: &'static str,
    bounds: Option<(&[f32], &[f32])>,
) -> Result<usize, GltfError> {
    let accessor_index = accessors.len();
    let mut accessor = Json::object();
    insert_json(
        &mut accessor,
        "bufferView",
        json_usize(view_index, "accessor bufferView")?,
    )?;
    insert_json(
        &mut accessor,
        "byteOffset",
        json_uint(0, "accessor byteOffset")?,
    )?;
    insert_json(
        &mut accessor,
        "componentType",
        json_uint(u64::from(component_type), "accessor componentType")?,
    )?;
    insert_json(&mut accessor, "count", json_usize(count, "accessor count")?)?;
    insert_json(&mut accessor, "type", Json::string(shape))?;
    if let Some((min, max)) = bounds {
        if min.len() != max.len() {
            return Err(GltfError::InvalidGltf(
                "внутренняя ошибка границ аксессора при экспорте".into(),
            ));
        }
        let mut min_values = try_vec_capacity(min.len(), "accessor min")?;
        let mut max_values = try_vec_capacity(max.len(), "accessor max")?;
        for component in min {
            min_values.push(Json::number(f64::from(*component)).map_err(GltfError::Json)?);
        }
        for component in max {
            max_values.push(Json::number(f64::from(*component)).map_err(GltfError::Json)?);
        }
        insert_json(&mut accessor, "min", Json::Array(min_values))?;
        insert_json(&mut accessor, "max", Json::Array(max_values))?;
    }
    accessors.push(accessor);
    Ok(accessor_index)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::ogon::base64_encode;

    const JSON_CHUNK: u32 = GLB_CHUNK_JSON;
    const BIN_CHUNK: u32 = GLB_CHUNK_BIN;

    fn data_uri(bytes: &[u8]) -> String {
        format!(
            "data:application/octet-stream;base64,{}",
            base64_encode(bytes)
        )
    }

    fn push_f32(bytes: &mut Vec<u8>, values: &[f32]) {
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }

    fn push_u16(bytes: &mut Vec<u8>, values: &[u16]) {
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }

    fn push_u32(bytes: &mut Vec<u8>, values: &[u32]) {
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }

    fn triangle_buffer() -> Vec<u8> {
        let mut buffer = Vec::new();
        push_f32(&mut buffer, &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        push_f32(&mut buffer, &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]);
        push_f32(&mut buffer, &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0]);
        push_u16(&mut buffer, &[0, 1, 2]);
        buffer
    }

    fn simple_triangle_doc(uri: &str) -> String {
        format!(
            r#"{{"asset":{{"version":"2.0","generator":"3tone-test"}},"buffers":[{{"byteLength":102,"uri":"{uri}"}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":36}},{{"buffer":0,"byteOffset":36,"byteLength":36}},{{"buffer":0,"byteOffset":72,"byteLength":24}},{{"buffer":0,"byteOffset":96,"byteLength":6}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}},{{"bufferView":1,"componentType":5126,"count":3,"type":"VEC3"}},{{"bufferView":2,"componentType":5126,"count":3,"type":"VEC2"}},{{"bufferView":3,"componentType":5123,"count":3,"type":"SCALAR"}}],"materials":[{{"name":"Mat","pbrMetallicRoughness":{{"baseColorFactor":[0.25,0.5,0.75,1.0]}},"doubleSided":true,"alphaMode":"MASK"}}],"meshes":[{{"name":"Tri","primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2}},"indices":3,"material":0}}]}}],"nodes":[{{"mesh":0}}],"scenes":[{{"nodes":[0]}}],"scene":0}}"#
        )
    }

    fn triangle_doc() -> String {
        simple_triangle_doc(&data_uri(&triangle_buffer()))
    }

    fn build_glb(json: &str, bin: Option<&[u8]>) -> Vec<u8> {
        let mut json_bytes = json.as_bytes().to_vec();
        while json_bytes.len() % 4 != 0 {
            json_bytes.push(b' ');
        }
        let mut body = Vec::new();
        body.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        body.extend_from_slice(&JSON_CHUNK.to_le_bytes());
        body.extend_from_slice(&json_bytes);
        if let Some(bin) = bin {
            let mut bin_bytes = bin.to_vec();
            while bin_bytes.len() % 4 != 0 {
                bin_bytes.push(0);
            }
            body.extend_from_slice(&(bin_bytes.len() as u32).to_le_bytes());
            body.extend_from_slice(&BIN_CHUNK.to_le_bytes());
            body.extend_from_slice(&bin_bytes);
        }
        let total = 12 + body.len();
        let mut glb = Vec::new();
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total as u32).to_le_bytes());
        glb.extend_from_slice(&body);
        glb
    }

    fn glb_triangle_json() -> String {
        r#"{"asset":{"version":"2.0","generator":"3tone-test"},"buffers":[{"byteLength":102}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":36},{"buffer":0,"byteOffset":72,"byteLength":24},{"buffer":0,"byteOffset":96,"byteLength":6}],"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},{"bufferView":1,"componentType":5126,"count":3,"type":"VEC3"},{"bufferView":2,"componentType":5126,"count":3,"type":"VEC2"},{"bufferView":3,"componentType":5123,"count":3,"type":"SCALAR"}],"materials":[{"name":"Mat","pbrMetallicRoughness":{"baseColorFactor":[0.25,0.5,0.75,1.0]},"doubleSided":true,"alphaMode":"MASK"}],"meshes":[{"name":"Tri","primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2},"indices":3,"material":0}]}],"nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}],"scene":0}"#.to_owned()
    }

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1.0e-5
    }

    fn assert_vec3_approx(actual: [f32; 3], expected: [f32; 3]) {
        for (a, e) in actual.into_iter().zip(expected) {
            assert!(approx(a, e), "expected {expected:?}, got {actual:?}");
        }
    }

    fn assert_vec2_approx(actual: [f32; 2], expected: [f32; 2]) {
        for (a, e) in actual.into_iter().zip(expected) {
            assert!(approx(a, e), "expected {expected:?}, got {actual:?}");
        }
    }

    struct TestDoc {
        buffer: Vec<u8>,
        views: Vec<String>,
        accessors: Vec<String>,
    }

    impl TestDoc {
        fn new() -> Self {
            let mut buffer = triangle_buffer();
            while buffer.len() % 4 != 0 {
                buffer.push(0);
            }
            Self {
                buffer,
                views: vec![
                    r#"{"buffer":0,"byteOffset":0,"byteLength":36}"#.to_owned(),
                    r#"{"buffer":0,"byteOffset":36,"byteLength":36}"#.to_owned(),
                    r#"{"buffer":0,"byteOffset":72,"byteLength":24}"#.to_owned(),
                    r#"{"buffer":0,"byteOffset":96,"byteLength":6}"#.to_owned(),
                ],
                accessors: vec![
                    r#"{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}"#.to_owned(),
                    r#"{"bufferView":1,"componentType":5126,"count":3,"type":"VEC3"}"#.to_owned(),
                    r#"{"bufferView":2,"componentType":5126,"count":3,"type":"VEC2"}"#.to_owned(),
                    r#"{"bufferView":3,"componentType":5123,"count":3,"type":"SCALAR"}"#.to_owned(),
                ],
            }
        }

        fn add_f32_accessor(&mut self, shape: &str, values: &[f32]) -> usize {
            let components = match shape {
                "SCALAR" => 1,
                "VEC2" => 2,
                "VEC3" => 3,
                "VEC4" => 4,
                "MAT4" => 16,
                other => panic!("unsupported test shape {other}"),
            };
            assert_eq!(values.len() % components, 0);
            while self.buffer.len() % 4 != 0 {
                self.buffer.push(0);
            }
            let offset = self.buffer.len();
            let mut bytes = Vec::new();
            push_f32(&mut bytes, values);
            self.buffer.extend_from_slice(&bytes);
            let view_index = self.views.len();
            self.views.push(format!(
                r#"{{"buffer":0,"byteOffset":{offset},"byteLength":{}}}"#,
                bytes.len()
            ));
            let accessor_index = self.accessors.len();
            self.accessors.push(format!(
                r#"{{"bufferView":{view_index},"componentType":5126,"count":{},"type":"{shape}"}}"#,
                values.len() / components
            ));
            accessor_index
        }

        fn finish(&self, root_extra: &str) -> String {
            self.finish_with_mesh(
                r#"{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2},"indices":3}]}"#,
                root_extra,
            )
        }

        fn finish_with_mesh(&self, mesh: &str, root_extra: &str) -> String {
            let extra = if root_extra.is_empty() {
                String::new()
            } else {
                format!(",{root_extra}")
            };
            format!(
                r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":{},"uri":"{}"}}],"bufferViews":[{}],"accessors":[{}],"meshes":[{}]{}}}"#,
                self.buffer.len(),
                data_uri(&self.buffer),
                self.views.join(","),
                self.accessors.join(","),
                mesh,
                extra
            )
        }

        fn add_view(&mut self, bytes: &[u8]) -> usize {
            while self.buffer.len() % 4 != 0 {
                self.buffer.push(0);
            }
            let offset = self.buffer.len();
            self.buffer.extend_from_slice(bytes);
            let view_index = self.views.len();
            self.views.push(format!(
                r#"{{"buffer":0,"byteOffset":{offset},"byteLength":{}}}"#,
                bytes.len()
            ));
            view_index
        }

        fn add_accessor(&mut self, json: String) -> usize {
            let accessor_index = self.accessors.len();
            self.accessors.push(json);
            accessor_index
        }
    }

    fn assert_matrix_approx(actual: [[f32; 4]; 4], expected: [[f32; 4]; 4]) {
        for row in 0..4 {
            for column in 0..4 {
                assert!(
                    approx(actual[row][column], expected[row][column]),
                    "matrix [{row}][{column}]: expected {}, got {}",
                    expected[row][column],
                    actual[row][column]
                );
            }
        }
    }

    fn approx_slice(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(expected) {
            assert!(approx(*a, *e), "expected {expected:?}, got {actual:?}");
        }
    }

    struct TempDirGuard {
        path: PathBuf,
    }

    impl TempDirGuard {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicUsize = AtomicUsize::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "3tone_gltf_{}_{}_{}",
                std::process::id(),
                tag,
                id
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn parses_minimal_gltf_triangle() {
        let asset = parse_gltf_json(&triangle_doc()).expect("triangle gltf");
        assert_eq!(asset.version, "2.0");
        assert_eq!(asset.generator.as_deref(), Some("3tone-test"));
        assert_eq!(asset.meshes.len(), 1);
        assert_eq!(asset.mesh_names, vec!["Tri".to_owned()]);
        let mesh = &asset.meshes[0];
        assert_eq!(mesh.vertices.len(), 3);
        assert_eq!(mesh.indices, vec![0, 1, 2]);
        assert_vec3_approx(mesh.vertices[0].position, [0.0, 0.0, 0.0]);
        assert_vec3_approx(mesh.vertices[1].position, [1.0, 0.0, 0.0]);
        assert_vec3_approx(mesh.vertices[2].position, [0.0, 1.0, 0.0]);
        assert_vec2_approx(mesh.vertices[0].uv, [0.0, 0.0]);
        assert_vec2_approx(mesh.vertices[1].uv, [1.0, 0.0]);
        assert_vec2_approx(mesh.vertices[2].uv, [0.0, 1.0]);
        let normals = mesh.normals().expect("normals");
        assert_eq!(normals.len(), 3);
        for normal in normals {
            assert_vec3_approx(*normal, [0.0, 0.0, 1.0]);
        }
        assert_eq!(asset.materials.len(), 1);
        assert_eq!(asset.materials[0].name, "Mat");
        assert!(approx(asset.materials[0].base_color_factor[0], 0.25));
        assert!(approx(asset.materials[0].base_color_factor[1], 0.5));
        assert!(approx(asset.materials[0].base_color_factor[2], 0.75));
        assert!(approx(asset.materials[0].base_color_factor[3], 1.0));
        assert!(asset.materials[0].double_sided);
        assert_eq!(asset.materials[0].alpha_mode, GltfAlphaMode::Mask);
        assert_eq!(
            asset.primitive_ranges,
            vec![vec![GltfPrimitiveRange {
                material: Some(0),
                vertex_start: 0,
                vertex_count: 3,
                index_start: 0,
                index_count: 3,
            }]]
        );
        assert_eq!(asset.node_count, 1);
        assert_eq!(asset.scene_count, 1);
        assert_eq!(asset.default_scene, Some(0));
    }

    #[test]
    fn repeated_parse_is_deterministic() {
        let text = triangle_doc();
        assert_eq!(
            parse_gltf_json(&text).expect("first"),
            parse_gltf_json(&text).expect("second")
        );
    }

    #[test]
    fn parses_glb_and_matches_gltf() {
        let glb = build_glb(&glb_triangle_json(), Some(&triangle_buffer()));
        let from_glb = load_gltf_bytes(&glb, Path::new(".")).expect("glb");
        let from_gltf = parse_gltf_json(&triangle_doc()).expect("gltf");
        assert_eq!(from_glb, from_gltf);
        assert_eq!(
            load_gltf_bytes(&glb, Path::new(".")).expect("glb again"),
            from_glb
        );
    }

    #[test]
    fn glb_bin_chunk_allows_up_to_three_padding_bytes() {
        // The 102-byte buffer is padded to 104 bytes in the BIN chunk (2 bytes
        // of zero padding), which the specification allows and the importer must
        // accept because the declared byteLength still matches the actual data.
        let glb = build_glb(&glb_triangle_json(), Some(&triangle_buffer()));
        let from_glb = load_gltf_bytes(&glb, Path::new(".")).expect("padded glb");
        assert_eq!(from_glb.meshes[0].vertices.len(), 3);

        // More than 3 bytes of unexplained BIN padding is rejected.
        let doc = glb_triangle_json().replace(r#""byteLength":102"#, r#""byteLength":97"#);
        let glb = build_glb(&doc, Some(&triangle_buffer()));
        assert!(matches!(
            load_gltf_bytes(&glb, Path::new(".")).expect_err("padding"),
            GltfError::InvalidGltf(_)
        ));
    }

    #[test]
    fn parses_quad_with_u32_indices_and_default_material() {
        let mut buffer = Vec::new();
        push_f32(
            &mut buffer,
            &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0],
        );
        push_u32(&mut buffer, &[0, 1, 2, 0, 3, 2]);
        let json = format!(
            r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":{},"uri":"{}"}}],"bufferViews":[{{"buffer":0,"byteLength":48}},{{"buffer":0,"byteOffset":48,"byteLength":24}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":4,"type":"VEC3"}},{{"bufferView":1,"componentType":5125,"count":6,"type":"SCALAR"}}],"materials":[{{}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},"indices":1,"material":0}}]}}]}}"#,
            buffer.len(),
            data_uri(&buffer)
        );
        let asset = parse_gltf_json(&json).expect("quad");
        let mesh = &asset.meshes[0];
        assert_eq!(mesh.vertices.len(), 4);
        assert_eq!(mesh.indices, vec![0, 1, 2, 0, 3, 2]);
        assert_eq!(asset.materials[0].name, "material_0");
        assert_eq!(asset.materials[0].base_color_factor, [1.0; 4]);
        assert!(!asset.materials[0].double_sided);
        assert_eq!(asset.materials[0].alpha_mode, GltfAlphaMode::Opaque);
        for vertex in &mesh.vertices {
            assert_eq!(vertex.uv, [0.0, 0.0]);
        }
        // Normals are computed smooth and both triangles face +Z.
        let normals = mesh.normals().expect("computed normals");
        for normal in normals {
            assert_vec3_approx(*normal, [0.0, 0.0, 1.0]);
        }
    }

    #[test]
    fn merges_multiple_primitives_with_material_ranges() {
        let mut buffer = Vec::new();
        push_f32(&mut buffer, &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        push_f32(&mut buffer, &[0.0, 0.0, 2.0, 1.0, 0.0, 2.0, 0.0, 1.0, 2.0]);
        let json = format!(
            r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":{},"uri":"{}"}}],"bufferViews":[{{"buffer":0,"byteLength":36}},{{"buffer":0,"byteOffset":36,"byteLength":36}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}},{{"bufferView":1,"componentType":5126,"count":3,"type":"VEC3"}}],"materials":[{{"name":"A"}},{{"name":"B"}}],"meshes":[{{"name":"Two","primitives":[{{"attributes":{{"POSITION":0}},"material":0}},{{"attributes":{{"POSITION":1}},"material":1}}]}}]}}"#,
            buffer.len(),
            data_uri(&buffer)
        );
        let asset = parse_gltf_json(&json).expect("two primitives");
        let mesh = &asset.meshes[0];
        assert_eq!(mesh.vertices.len(), 6);
        assert_eq!(mesh.indices, vec![0, 1, 2, 3, 4, 5]);
        assert_vec3_approx(mesh.vertices[3].position, [0.0, 0.0, 2.0]);
        assert_eq!(
            asset.primitive_ranges[0],
            vec![
                GltfPrimitiveRange {
                    material: Some(0),
                    vertex_start: 0,
                    vertex_count: 3,
                    index_start: 0,
                    index_count: 3,
                },
                GltfPrimitiveRange {
                    material: Some(1),
                    vertex_start: 3,
                    vertex_count: 3,
                    index_start: 3,
                    index_count: 3,
                },
            ]
        );
    }

    #[test]
    fn reads_interleaved_stride() {
        let mut buffer = Vec::new();
        let samples: [[f32; 8]; 3] = [
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
        ];
        for sample in samples {
            push_f32(&mut buffer, &sample);
        }
        let json = format!(
            r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":{},"uri":"{}"}}],"bufferViews":[{{"buffer":0,"byteLength":96,"byteStride":32}}],"accessors":[{{"bufferView":0,"byteOffset":0,"componentType":5126,"count":3,"type":"VEC3"}},{{"bufferView":0,"byteOffset":12,"componentType":5126,"count":3,"type":"VEC3"}},{{"bufferView":0,"byteOffset":24,"componentType":5126,"count":3,"type":"VEC2"}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2}}}}]}}]}}"#,
            buffer.len(),
            data_uri(&buffer)
        );
        let asset = parse_gltf_json(&json).expect("interleaved");
        let mesh = &asset.meshes[0];
        assert_eq!(mesh.vertices.len(), 3);
        assert_vec3_approx(mesh.vertices[1].position, [1.0, 0.0, 0.0]);
        assert_vec2_approx(mesh.vertices[2].uv, [0.0, 1.0]);
        assert_vec3_approx(mesh.normals().expect("normals")[1], [0.0, 0.0, 1.0]);
        assert_eq!(mesh.indices, vec![0, 1, 2]);
    }

    #[test]
    fn converts_normalized_unsigned_short_uv() {
        let mut buffer = Vec::new();
        push_f32(&mut buffer, &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        push_u16(&mut buffer, &[0, 0, 65_535, 0, 0, 32_768]);
        let json = format!(
            r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":{},"uri":"{}"}}],"bufferViews":[{{"buffer":0,"byteLength":36}},{{"buffer":0,"byteOffset":36,"byteLength":12}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}},{{"bufferView":1,"componentType":5123,"normalized":true,"count":3,"type":"VEC2"}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"TEXCOORD_0":1}}}}]}}]}}"#,
            buffer.len(),
            data_uri(&buffer)
        );
        let asset = parse_gltf_json(&json).expect("normalized uv");
        let mesh = &asset.meshes[0];
        assert_vec2_approx(mesh.vertices[0].uv, [0.0, 0.0]);
        assert_vec2_approx(mesh.vertices[1].uv, [1.0, 0.0]);
        assert!(approx(mesh.vertices[2].uv[1], 32_768.0 / 65_535.0));
        assert_eq!(mesh.indices, vec![0, 1, 2]);
    }

    #[test]
    fn converts_triangle_strip_and_fan() {
        let mut buffer = Vec::new();
        push_f32(
            &mut buffer,
            &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0],
        );
        push_u16(&mut buffer, &[0, 1, 2, 3]);
        let make_doc = |mode: u32| {
            format!(
                r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":{},"uri":"{}"}}],"bufferViews":[{{"buffer":0,"byteLength":48}},{{"buffer":0,"byteOffset":48,"byteLength":8}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":4,"type":"VEC3"}},{{"bufferView":1,"componentType":5123,"count":4,"type":"SCALAR"}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},"indices":1,"mode":{mode}}}]}}]}}"#,
                buffer.len(),
                data_uri(&buffer)
            )
        };
        let strip = parse_gltf_json(&make_doc(5)).expect("strip");
        assert_eq!(strip.meshes[0].indices, vec![0, 1, 2, 2, 1, 3]);
        let fan = parse_gltf_json(&make_doc(6)).expect("fan");
        assert_eq!(fan.meshes[0].indices, vec![0, 1, 2, 0, 2, 3]);
    }

    #[test]
    fn accessor_without_buffer_view_reads_zeros() {
        let json = r#"{"asset":{"version":"2.0"},"accessors":[{"componentType":5126,"count":3,"type":"VEC3"}],"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}]}"#;
        let asset = parse_gltf_json(json).expect("zero fill");
        let mesh = &asset.meshes[0];
        assert_eq!(mesh.vertices.len(), 3);
        for vertex in &mesh.vertices {
            assert_eq!(vertex.position, [0.0, 0.0, 0.0]);
        }
        // Degenerate zero-area triangles get the deterministic fallback normal.
        for normal in mesh.normals().expect("fallback normals") {
            assert_eq!(*normal, [0.0, 0.0, 1.0]);
        }
        assert_eq!(mesh.indices, vec![0, 1, 2]);
    }

    #[test]
    fn uses_sequential_indices_without_accessor() {
        let gltf = triangle_doc().replace(r#""indices":3,"#, "");
        let asset = parse_gltf_json(&gltf).expect("sequential");
        assert_eq!(asset.meshes[0].indices, vec![0, 1, 2]);
    }

    #[test]
    fn accepts_data_uri_without_media_type_and_bom() {
        let uri = format!("data:;base64,{}", base64_encode(&triangle_buffer()));
        let doc = format!("\u{feff}{}", simple_triangle_doc(&uri));
        let asset = parse_gltf_json(&doc).expect("bom + minimal data uri");
        assert_eq!(asset.meshes.len(), 1);
    }

    #[test]
    fn external_loader_receives_sanitized_relative_path() {
        let uri = "bufs%20dir/tri%20mesh.bin";
        let doc = simple_triangle_doc(uri);
        let expected = triangle_buffer();
        let mut loader = |relative: &str| -> Result<Vec<u8>, GltfError> {
            assert_eq!(relative, "bufs dir/tri mesh.bin");
            Ok(expected.clone())
        };
        let asset = parse_gltf_json_with_loader(&doc, &mut loader).expect("loader");
        assert_eq!(asset.meshes[0].vertices.len(), 3);
    }

    #[test]
    fn loads_gltf_directory_with_external_and_percent_encoded_buffer() {
        let guard = TempDirGuard::new("external");
        let buffer_path = guard.path.join("mesh data.bin");
        std::fs::write(&buffer_path, triangle_buffer()).expect("write bin");
        let gltf_path = guard.path.join("scene.gltf");
        std::fs::write(&gltf_path, simple_triangle_doc("mesh%20data.bin")).expect("write gltf");
        let asset = load_gltf_file(&gltf_path).expect("load file");
        assert_eq!(asset.meshes[0].vertices.len(), 3);

        // Same JSON through load_gltf_bytes with explicit base dir.
        let bytes = std::fs::read(&gltf_path).expect("read gltf");
        let asset = load_gltf_bytes(&bytes, &guard.path).expect("load bytes");
        assert_eq!(asset.meshes[0].vertices.len(), 3);
    }

    #[test]
    fn missing_external_file_is_typed_error() {
        let guard = TempDirGuard::new("missing_external");
        let gltf_path = guard.path.join("scene.gltf");
        std::fs::write(&gltf_path, simple_triangle_doc("absent.bin")).expect("write gltf");
        let error = load_gltf_file(&gltf_path).expect_err("missing file");
        assert!(matches!(error, GltfError::ExternalFile { .. }), "{error:?}");
    }

    #[test]
    fn rejects_broken_json() {
        let error = parse_gltf_json("{not json").expect_err("broken json");
        assert!(matches!(error, GltfError::Json(_)), "{error:?}");
        let error = parse_gltf_json("").expect_err("empty");
        assert!(matches!(error, GltfError::Json(_)), "{error:?}");
    }

    #[test]
    fn rejects_non_utf8_json_bytes() {
        let error = load_gltf_bytes(&[0xff, 0xfe, 0x00], Path::new(".")).expect_err("utf8");
        assert!(matches!(error, GltfError::InvalidGltf(_)), "{error:?}");
    }

    #[test]
    fn rejects_unsupported_asset_version() {
        let doc = triangle_doc().replace(r#""version":"2.0""#, r#""version":"1.0""#);
        assert!(matches!(
            parse_gltf_json(&doc).expect_err("version"),
            GltfError::UnsupportedVersion(_)
        ));
        let doc = triangle_doc().replace(
            r#""version":"2.0""#,
            r#""version":"2.0","minVersion":"2.1""#,
        );
        assert!(matches!(
            parse_gltf_json(&doc).expect_err("minVersion"),
            GltfError::UnsupportedVersion(_)
        ));
    }

    #[test]
    fn rejects_missing_asset() {
        let error = parse_gltf_json(r#"{"meshes":[]}"#).expect_err("asset");
        assert!(matches!(error, GltfError::InvalidGltf(_)));
    }

    #[test]
    fn rejects_unsupported_mode() {
        let doc = simple_triangle_doc(&data_uri(&triangle_buffer())).replace(
            r#""indices":3,"material":0"#,
            r#""indices":3,"material":0,"mode":1"#,
        );
        assert_eq!(
            parse_gltf_json(&doc).expect_err("mode"),
            GltfError::UnsupportedPrimitiveMode(1)
        );
    }

    #[test]
    fn rejects_unsupported_component_type_and_accessor_type() {
        let doc = triangle_doc().replace(
            r#"{"bufferView":3,"componentType":5123,"count":3,"type":"SCALAR"}"#,
            r#"{"bufferView":3,"componentType":5124,"count":3,"type":"SCALAR"}"#,
        );
        assert_eq!(
            parse_gltf_json(&doc).expect_err("component"),
            GltfError::UnsupportedComponentType(5124)
        );
        let doc = triangle_doc().replace(
            r#"{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}"#,
            r#"{"bufferView":0,"componentType":5126,"count":3,"type":"MAT3"}"#,
        );
        assert_eq!(
            parse_gltf_json(&doc).expect_err("type"),
            GltfError::UnsupportedAccessorType("MAT3".into())
        );
    }

    #[test]
    fn rejects_accessor_out_of_bounds() {
        let doc = triangle_doc().replace(
            r#"{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}"#,
            r#"{"bufferView":0,"componentType":5126,"count":100,"type":"VEC3"}"#,
        );
        assert!(
            matches!(
                parse_gltf_json(&doc).expect_err("oob"),
                GltfError::AccessorOutOfBounds(_)
            ),
            "expected AccessorOutOfBounds"
        );
    }

    #[test]
    fn rejects_buffer_view_out_of_buffer() {
        let doc = triangle_doc().replace(
            r#"{"buffer":0,"byteOffset":96,"byteLength":6}"#,
            r#"{"buffer":0,"byteOffset":96,"byteLength":60}"#,
        );
        assert!(
            matches!(
                parse_gltf_json(&doc).expect_err("view oob"),
                GltfError::BufferOutOfBounds(_)
            ),
            "expected BufferOutOfBounds"
        );
    }

    #[test]
    fn rejects_buffer_length_mismatch() {
        let buffer = triangle_buffer();
        let uri = data_uri(&buffer);
        let doc = simple_triangle_doc(&uri).replace(r#""byteLength":102"#, r#""byteLength":101"#);
        let error = parse_gltf_json(&doc).expect_err("length mismatch");
        assert!(matches!(error, GltfError::InvalidGltf(_)), "{error:?}");
    }

    #[test]
    fn rejects_missing_buffer() {
        let json = r#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":12}],"meshes":[{"primitives":[]}]}"#;
        assert_eq!(
            parse_gltf_json(json).expect_err("missing buffer"),
            GltfError::MissingBuffer(0)
        );
    }

    #[test]
    fn rejects_path_traversal_and_absolute_uris() {
        for uri in [
            "../escape.bin",
            "dir/../../escape.bin",
            "/absolute.bin",
            "C:/windows.bin",
            r"..\\escape.bin",
            "..%5Cescape.bin",
            "%2e%2e/escape.bin",
            "dir/%2e%2e/escape.bin",
            "http://example.com/buf.bin",
            "file:///tmp/buf.bin",
        ] {
            let doc = simple_triangle_doc(uri);
            let error = parse_gltf_json(&doc).expect_err("path escape");
            assert!(
                matches!(error, GltfError::PathEscape(_)),
                "uri {uri:?} produced {error:?}"
            );
        }
    }

    #[test]
    fn rejects_external_uri_without_loader() {
        let doc = simple_triangle_doc("buf.bin");
        let error = parse_gltf_json(&doc).expect_err("no loader");
        assert!(matches!(error, GltfError::ExternalFile { .. }), "{error:?}");
    }

    #[test]
    fn rejects_invalid_base64_and_media_type() {
        let doc = simple_triangle_doc("data:application/octet-stream;base64,!!!!");
        assert!(matches!(
            parse_gltf_json(&doc).expect_err("base64"),
            GltfError::Base64(_)
        ));
        let doc = simple_triangle_doc(&format!(
            "data:application/octet-stream,{}",
            base64_encode(&triangle_buffer())
        ));
        assert!(matches!(
            parse_gltf_json(&doc).expect_err("no base64"),
            GltfError::Base64(_)
        ));
        let doc = simple_triangle_doc(&format!(
            "data:text/plain;base64,{}",
            base64_encode(&triangle_buffer())
        ));
        assert!(matches!(
            parse_gltf_json(&doc).expect_err("media"),
            GltfError::InvalidGltf(_)
        ));
    }

    #[test]
    fn rejects_non_finite_accessor_values() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut buffer = triangle_buffer();
            buffer[..4].copy_from_slice(&bad.to_le_bytes());
            let doc = simple_triangle_doc(&data_uri(&buffer));
            let error = parse_gltf_json(&doc).expect_err("non finite");
            assert!(matches!(error, GltfError::NonFinite(_)), "{error:?}");
        }
    }

    #[test]
    fn rejects_empty_meshes_primitives_and_zero_vertices() {
        let empty_primitives = triangle_doc().replace(
            r#""primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2},"indices":3,"material":0}]"#,
            r#""primitives":[]"#,
        );
        assert!(matches!(
            parse_gltf_json(&empty_primitives).expect_err("empty primitives"),
            GltfError::InvalidGltf(_)
        ));

        let no_meshes = r#"{"asset":{"version":"2.0"},"meshes":[]}"#;
        assert!(matches!(
            parse_gltf_json(no_meshes).expect_err("no meshes"),
            GltfError::InvalidGltf(_)
        ));

        let zero_vertices = triangle_doc().replace(
            r#"{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}"#,
            r#"{"bufferView":0,"componentType":5126,"count":0,"type":"VEC3"}"#,
        );
        assert!(matches!(
            parse_gltf_json(&zero_vertices).expect_err("zero vertices"),
            GltfError::InvalidAccessor(_)
        ));

        let two_vertices = triangle_doc()
            .replace(
                r#"{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}"#,
                r#"{"bufferView":0,"componentType":5126,"count":2,"type":"VEC3"}"#,
            )
            .replace(
                r#"{"bufferView":1,"componentType":5126,"count":3,"type":"VEC3"}"#,
                r#"{"bufferView":1,"componentType":5126,"count":2,"type":"VEC3"}"#,
            )
            .replace(
                r#"{"bufferView":2,"componentType":5126,"count":3,"type":"VEC2"}"#,
                r#"{"bufferView":2,"componentType":5126,"count":2,"type":"VEC2"}"#,
            )
            .replace(
                r#"{"bufferView":3,"componentType":5123,"count":3,"type":"SCALAR"}"#,
                r#"{"bufferView":3,"componentType":5123,"count":2,"type":"SCALAR"}"#,
            );
        assert!(matches!(
            parse_gltf_json(&two_vertices).expect_err("two vertices"),
            GltfError::InvalidGltf(_)
        ));
    }

    #[test]
    fn rejects_missing_position_attribute() {
        let doc = triangle_doc().replace(
            r#""attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2}"#,
            r#""attributes":{"NORMAL":1,"TEXCOORD_0":2}"#,
        );
        assert!(matches!(
            parse_gltf_json(&doc).expect_err("missing position"),
            GltfError::InvalidGltf(_)
        ));
    }

    #[test]
    fn rejects_index_out_of_vertex_range() {
        let mut buffer = Vec::new();
        push_f32(&mut buffer, &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        push_u16(&mut buffer, &[0, 1, 7]);
        let json = format!(
            r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":{},"uri":"{}"}}],"bufferViews":[{{"buffer":0,"byteLength":36}},{{"buffer":0,"byteOffset":36,"byteLength":6}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}},{{"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},"indices":1}}]}}]}}"#,
            buffer.len(),
            data_uri(&buffer)
        );
        assert!(matches!(
            parse_gltf_json(&json).expect_err("index range"),
            GltfError::AccessorOutOfBounds(_)
        ));
    }

    #[test]
    fn rejects_normals_count_mismatch_and_material_out_of_range() {
        let mismatch = triangle_doc().replace(
            r#"{"bufferView":1,"componentType":5126,"count":3,"type":"VEC3"}"#,
            r#"{"bufferView":1,"componentType":5126,"count":2,"type":"VEC3"}"#,
        );
        assert!(matches!(
            parse_gltf_json(&mismatch).expect_err("normal count"),
            GltfError::InvalidAccessor(_)
        ));
        let material = triangle_doc().replace(r#""material":0"#, r#""material":3"#);
        assert!(matches!(
            parse_gltf_json(&material).expect_err("material"),
            GltfError::InvalidGltf(_)
        ));
    }

    #[test]
    fn rejects_invalid_material_fields() {
        let doc = triangle_doc().replace(r#""alphaMode":"MASK""#, r#""alphaMode":"ADD""#);
        assert!(matches!(
            parse_gltf_json(&doc).expect_err("alpha mode"),
            GltfError::InvalidGltf(_)
        ));
        let doc = triangle_doc().replace(
            r#""baseColorFactor":[0.25,0.5,0.75,1.0]"#,
            r#""baseColorFactor":[0.25,0.5,1.5,1.0]"#,
        );
        assert!(matches!(
            parse_gltf_json(&doc).expect_err("base color"),
            GltfError::InvalidGltf(_)
        ));
        let doc = triangle_doc().replace(
            r#""baseColorFactor":[0.25,0.5,0.75,1.0]"#,
            r#""baseColorFactor":[0.25,0.5,0.75]"#,
        );
        assert!(matches!(
            parse_gltf_json(&doc).expect_err("base color len"),
            GltfError::InvalidGltf(_)
        ));
    }

    #[test]
    fn rejects_sparse_accessor_and_bad_alignment_and_stride() {
        let sparse = triangle_doc().replace(
            r#"{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}"#,
            r#"{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","sparse":{}}"#,
        );
        assert!(matches!(
            parse_gltf_json(&sparse).expect_err("sparse"),
            GltfError::InvalidAccessor(_)
        ));
        let unaligned = triangle_doc().replace(
            r#"{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}"#,
            r#"{"bufferView":0,"byteOffset":1,"componentType":5126,"count":3,"type":"VEC3"}"#,
        );
        assert!(matches!(
            parse_gltf_json(&unaligned).expect_err("alignment"),
            GltfError::InvalidAccessor(_)
        ));
        let bad_stride = triangle_doc().replace(
            r#"{"buffer":0,"byteOffset":0,"byteLength":36}"#,
            r#"{"buffer":0,"byteOffset":0,"byteLength":36,"byteStride":2}"#,
        );
        assert!(matches!(
            parse_gltf_json(&bad_stride).expect_err("stride"),
            GltfError::InvalidGltf(_)
        ));
        let short_stride = triangle_doc().replace(
            r#"{"buffer":0,"byteOffset":0,"byteLength":36}"#,
            r#"{"buffer":0,"byteOffset":0,"byteLength":36,"byteStride":4}"#,
        );
        assert!(matches!(
            parse_gltf_json(&short_stride).expect_err("short stride"),
            GltfError::InvalidAccessor(_)
        ));
    }

    #[test]
    fn imports_morph_target_using_position_accessor() {
        let doc = triangle_doc().replace(
            r#""indices":3,"material":0"#,
            r#""indices":3,"material":0,"targets":[{"POSITION":0}]"#,
        );
        let asset = parse_gltf_json(&doc).expect("morph target");
        assert_eq!(asset.morph_targets.len(), 1);
        assert_eq!(asset.morph_targets[0].len(), 1);
        assert_eq!(asset.morph_targets[0][0].positions.len(), 3);
        assert_vec3_approx(asset.morph_targets[0][0].positions[1], [1.0, 0.0, 0.0]);
        assert!(asset.morph_targets[0][0].normals.is_none());
        assert!(asset.morph_targets[0][0].tangents.is_none());
        assert_eq!(asset.morph_weights, vec![vec![0.0]]);
    }

    #[test]
    fn enforces_limits() {
        let doc = triangle_doc();
        let limits = GltfLimits {
            max_meshes: 0,
            ..GltfLimits::default()
        };
        assert_eq!(
            parse_gltf_json_with_limits(&doc, &limits, None).expect_err("meshes limit"),
            GltfError::LimitExceeded {
                what: "meshes",
                value: 1,
                limit: 0
            }
        );
        let limits = GltfLimits {
            max_vertices_per_mesh: 2,
            ..GltfLimits::default()
        };
        assert!(matches!(
            parse_gltf_json_with_limits(&doc, &limits, None).expect_err("vertex limit"),
            GltfError::LimitExceeded {
                what: "vertices per mesh",
                ..
            }
        ));
        let limits = GltfLimits {
            max_file_bytes: 16,
            ..GltfLimits::default()
        };
        assert!(matches!(
            parse_gltf_json_with_limits(&doc, &limits, None).expect_err("file limit"),
            GltfError::TooLarge(_)
        ));
        let limits = GltfLimits {
            max_string_bytes: 2,
            ..GltfLimits::default()
        };
        assert!(matches!(
            parse_gltf_json_with_limits(&doc, &limits, None).expect_err("string limit"),
            GltfError::LimitExceeded { .. }
        ));
        let limits = GltfLimits {
            max_materials: 0,
            ..GltfLimits::default()
        };
        assert!(matches!(
            parse_gltf_json_with_limits(&doc, &limits, None).expect_err("material limit"),
            GltfError::LimitExceeded {
                what: "materials",
                ..
            }
        ));
        let limits = GltfLimits {
            max_accessor_count: 2,
            ..GltfLimits::default()
        };
        assert!(matches!(
            parse_gltf_json_with_limits(&doc, &limits, None).expect_err("accessor count"),
            GltfError::LimitExceeded {
                what: "accessor count",
                ..
            }
        ));
    }

    #[test]
    fn validates_scene_and_node_summary_references() {
        let bad_scene = triangle_doc().replace(r#""scene":0"#, r#""scene":1"#);
        assert!(matches!(
            parse_gltf_json(&bad_scene).expect_err("scene index"),
            GltfError::InvalidGltf(_)
        ));
        let bad_node =
            triangle_doc().replace(r#""scenes":[{"nodes":[0]}]"#, r#""scenes":[{"nodes":[2]}]"#);
        assert!(matches!(
            parse_gltf_json(&bad_node).expect_err("node index"),
            GltfError::InvalidGltf(_)
        ));
        let bad_mesh = triangle_doc().replace(r#""nodes":[{"mesh":0}]"#, r#""nodes":[{"mesh":1}]"#);
        assert!(matches!(
            parse_gltf_json(&bad_mesh).expect_err("mesh index"),
            GltfError::InvalidGltf(_)
        ));
    }

    #[test]
    fn glb_rejects_bad_magic_version_and_lengths() {
        let mut bytes = build_glb(&glb_triangle_json(), Some(&triangle_buffer()));
        let error = parse_glb_parts(b"NOPE", &GltfLimits::default()).expect_err("magic");
        assert!(matches!(error, GltfError::InvalidGltf(_)));

        let error = parse_glb_parts(&bytes[..8], &GltfLimits::default()).expect_err("short");
        assert!(matches!(error, GltfError::InvalidGltf(_)));

        // Wrong version in the GLB header.
        bytes[4..8].copy_from_slice(&1u32.to_le_bytes());
        assert!(matches!(
            parse_glb_parts(&bytes, &GltfLimits::default()).expect_err("version"),
            GltfError::UnsupportedVersion(_)
        ));

        // Declared length mismatch.
        let mut bytes = build_glb(&glb_triangle_json(), Some(&triangle_buffer()));
        let len = bytes.len() as u32;
        bytes[8..12].copy_from_slice(&(len - 4).to_le_bytes());
        assert!(matches!(
            parse_glb_parts(&bytes, &GltfLimits::default()).expect_err("length"),
            GltfError::InvalidGltf(_)
        ));

        // Chunk length pointing past the end of the file.
        let mut bytes = build_glb(&glb_triangle_json(), Some(&triangle_buffer()));
        bytes[12..16].copy_from_slice(&(u32::MAX - 3).to_le_bytes());
        assert!(matches!(
            parse_glb_parts(&bytes, &GltfLimits::default()).expect_err("chunk length"),
            GltfError::InvalidGltf(_)
        ));

        // Non-4-byte-aligned chunk length.
        let mut bytes = build_glb(&glb_triangle_json(), None);
        bytes[12..16].copy_from_slice(&1u32.to_le_bytes());
        let error = parse_glb_parts(&bytes, &GltfLimits::default()).expect_err("alignment");
        assert!(matches!(error, GltfError::InvalidGltf(_)), "{error:?}");
    }

    #[test]
    fn glb_rejects_missing_json_invalid_utf8_and_short_bin() {
        // BIN as first chunk.
        let mut body = Vec::new();
        body.extend_from_slice(&4u32.to_le_bytes());
        body.extend_from_slice(&BIN_CHUNK.to_le_bytes());
        body.extend_from_slice(&[0u8; 4]);
        let total = 12 + body.len();
        let mut glb = Vec::new();
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total as u32).to_le_bytes());
        glb.extend_from_slice(&body);
        assert!(matches!(
            parse_glb_parts(&glb, &GltfLimits::default()).expect_err("bin first"),
            GltfError::InvalidGltf(_)
        ));

        // Only unknown chunk -> no JSON.
        let mut body = Vec::new();
        body.extend_from_slice(&4u32.to_le_bytes());
        body.extend_from_slice(&0x1234_5678u32.to_le_bytes());
        body.extend_from_slice(&[0u8; 4]);
        let total = 12 + body.len();
        let mut glb = Vec::new();
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total as u32).to_le_bytes());
        glb.extend_from_slice(&body);
        assert!(matches!(
            parse_glb_parts(&glb, &GltfLimits::default()).expect_err("no json"),
            GltfError::InvalidGltf(_)
        ));

        // Invalid UTF-8 JSON chunk.
        let mut json_chunk = vec![0xffu8; 4];
        json_chunk[0] = b'{';
        let mut body = Vec::new();
        body.extend_from_slice(&4u32.to_le_bytes());
        body.extend_from_slice(&JSON_CHUNK.to_le_bytes());
        body.extend_from_slice(&json_chunk);
        let total = 12 + body.len();
        let mut glb = Vec::new();
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total as u32).to_le_bytes());
        glb.extend_from_slice(&body);
        assert!(matches!(
            parse_glb_parts(&glb, &GltfLimits::default()).expect_err("utf8"),
            GltfError::InvalidGltf(_)
        ));

        // BIN chunk shorter than declared buffer byteLength.
        let glb = build_glb(&glb_triangle_json(), Some(&triangle_buffer()[..96]));
        assert!(matches!(
            load_gltf_bytes(&glb, Path::new(".")).expect_err("short bin"),
            GltfError::InvalidGltf(_)
        ));
    }

    #[test]
    fn external_file_length_mismatch_is_rejected() {
        let error =
            parse_gltf_json_with_loader(&simple_triangle_doc("buf.bin"), &mut |relative: &str| {
                assert_eq!(relative, "buf.bin");
                Ok(vec![0u8; 64])
            })
            .expect_err("mismatch");
        assert!(matches!(error, GltfError::InvalidGltf(_)), "{error:?}");
    }

    fn sample_export_asset() -> GltfAsset {
        parse_gltf_json(&triangle_doc()).expect("sample gltf")
    }

    fn json_numbers(values: &[Json]) -> Vec<f64> {
        values
            .iter()
            .map(|value| match value {
                Json::Number(number) => *number,
                other => panic!("expected number, got {other:?}"),
            })
            .collect()
    }

    #[test]
    fn export_gltf_json_round_trips_triangle_and_materials() {
        let original = sample_export_asset();
        let text = export_gltf_json(&original).expect("export json");
        let reparsed = parse_gltf_json(&text).expect("reparse exported gltf");
        assert_eq!(reparsed, original);
        assert_eq!(export_gltf_json(&original).expect("again"), text);
        assert_eq!(export_gltf_json(&reparsed).expect("re-export"), text);

        let json_value = json::parse(&text).expect("valid json");
        assert_eq!(
            json_value
                .get("asset")
                .and_then(|asset| asset.get("version"))
                .and_then(Json::as_str),
            Some("2.0")
        );
        let buffers = json_value
            .get("buffers")
            .and_then(Json::as_array)
            .expect("buffers");
        assert_eq!(buffers.len(), 1);
        let uri = buffers[0].get("uri").and_then(Json::as_str).expect("uri");
        assert!(uri.starts_with(DATA_URI_PREFIX));
        let payload = uri.strip_prefix(DATA_URI_PREFIX).expect("prefix");
        let decoded = ogon::base64_decode(payload).expect("base64 decode");
        assert_eq!(decoded.len() % 4, 0);
        assert_eq!(
            u64::try_from(decoded.len()).expect("decoded length"),
            buffers[0]
                .get("byteLength")
                .and_then(Json::as_u64)
                .expect("byteLength")
        );
        let views = json_value
            .get("bufferViews")
            .and_then(Json::as_array)
            .expect("views");
        assert_eq!(views.len(), 4);
        for view in views {
            let offset = view
                .get("byteOffset")
                .and_then(Json::as_u64)
                .expect("offset");
            assert_eq!(offset % 4, 0);
            let length = view
                .get("byteLength")
                .and_then(Json::as_u64)
                .expect("length");
            assert!(length > 0);
            assert!(offset + length <= u64::try_from(decoded.len()).expect("len"));
            let target = view.get("target").and_then(Json::as_u64).expect("target");
            assert!(target == TARGET_ARRAY_BUFFER || target == TARGET_ELEMENT_ARRAY_BUFFER);
        }
        let accessors = json_value
            .get("accessors")
            .and_then(Json::as_array)
            .expect("accessors");
        let position = &accessors[0];
        assert_eq!(position.get("type").and_then(Json::as_str), Some("VEC3"));
        assert_eq!(
            position.get("componentType").and_then(Json::as_u64),
            Some(u64::from(COMPONENT_FLOAT))
        );
        assert_eq!(position.get("count").and_then(Json::as_u64), Some(3));
        assert_eq!(position.get("byteOffset").and_then(Json::as_u64), Some(0));
        let min = position.get("min").and_then(Json::as_array).expect("min");
        let max = position.get("max").and_then(Json::as_array).expect("max");
        assert_eq!(json_numbers(min), vec![0.0, 0.0, 0.0]);
        assert_eq!(json_numbers(max), vec![1.0, 1.0, 0.0]);
    }

    #[test]
    fn export_glb_round_trips_and_has_aligned_chunks() {
        let original = sample_export_asset();
        let glb = export_glb(&original).expect("export glb");
        assert_eq!(export_glb(&original).expect("again"), glb);

        assert_eq!(&glb[..4], &GLB_MAGIC[..]);
        assert_eq!(
            u32::from_le_bytes(glb[4..8].try_into().expect("version")),
            GLB_VERSION_2
        );
        assert_eq!(
            u32::from_le_bytes(glb[8..12].try_into().expect("length")) as usize,
            glb.len()
        );

        let json_len = u32::from_le_bytes(glb[12..16].try_into().expect("json len")) as usize;
        let json_type = u32::from_le_bytes(glb[16..20].try_into().expect("json type"));
        assert_eq!(json_type, GLB_CHUNK_JSON);
        assert_eq!(json_len % 4, 0);
        let json_chunk = glb.get(20..20 + json_len).expect("json chunk");
        let json_text = std::str::from_utf8(json_chunk).expect("utf8");
        let trimmed = json_text.trim_end_matches(' ');
        assert!(trimmed.ends_with('}'));
        assert!(json_text.len() - trimmed.len() < 4);

        let bin_header = 20 + json_len;
        let bin_len = u32::from_le_bytes(
            glb.get(bin_header..bin_header + 4)
                .expect("bin len bytes")
                .try_into()
                .expect("bin len"),
        ) as usize;
        let bin_type = u32::from_le_bytes(
            glb.get(bin_header + 4..bin_header + 8)
                .expect("bin type bytes")
                .try_into()
                .expect("bin type"),
        );
        assert_eq!(bin_type, GLB_CHUNK_BIN);
        assert_eq!(bin_len % 4, 0);
        assert_eq!(bin_header + 8 + bin_len, glb.len());

        let reparsed = load_gltf_bytes(&glb, Path::new(".")).expect("load exported glb");
        assert_eq!(reparsed, original);
        let from_json = parse_gltf_json(&export_gltf_json(&original).expect("json")).expect("json");
        assert_eq!(reparsed, from_json);
    }

    #[test]
    fn export_from_mesh_without_normals_and_rejects_invalid() {
        let mesh = MeshAsset::new(
            vec![
                Vertex3::new([0.0, 0.0, 0.0], [0.0, 0.0]),
                Vertex3::new([2.0, 0.0, 0.0], [1.0, 0.0]),
                Vertex3::new([0.0, 2.0, 0.0], [0.0, 1.0]),
            ],
            vec![0, 1, 2],
        )
        .expect("mesh");
        let asset = GltfAsset::from_mesh(&mesh, "Плоский треугольник").expect("from_mesh");
        assert_eq!(asset.nodes.len(), 1);
        assert_eq!(asset.nodes[0].mesh, Some(0));
        assert_eq!(asset.nodes[0].skin, None);
        assert_eq!(asset.nodes[0].camera, None);
        assert!(asset.cameras.is_empty());
        assert_eq!(
            asset.scenes,
            vec![GltfScene {
                name: None,
                roots: vec![0],
            }]
        );
        let text = export_gltf_json(&asset).expect("export");
        let value = json::parse(&text).expect("json");
        let attributes = value
            .get("meshes")
            .and_then(Json::as_array)
            .and_then(|meshes| meshes.first())
            .and_then(|mesh| mesh.get("primitives"))
            .and_then(Json::as_array)
            .and_then(|primitives| primitives.first())
            .and_then(|primitive| primitive.get("attributes"))
            .expect("attributes");
        assert!(attributes.get("POSITION").is_some());
        assert!(attributes.get("TEXCOORD_0").is_some());
        assert!(attributes.get("NORMAL").is_none());

        let reparsed = parse_gltf_json(&text).expect("reparse");
        assert_eq!(reparsed.meshes[0].vertices, mesh.vertices);
        assert_eq!(reparsed.meshes[0].indices, mesh.indices);
        let normals = reparsed.meshes[0].normals().expect("computed normals");
        assert_eq!(normals.len(), 3);
        for normal in normals {
            assert!(normal.iter().all(|component| component.is_finite()));
        }
        assert_eq!(reparsed.mesh_names, vec!["Плоский треугольник".to_owned()]);
        assert!(reparsed.materials.is_empty());
        assert_eq!(reparsed.primitive_ranges[0][0].material, None);

        let empty = MeshAsset::new(Vec::new(), Vec::new()).expect("empty mesh");
        assert!(matches!(
            GltfAsset::from_mesh(&empty, "empty"),
            Err(GltfError::InvalidGltf(_))
        ));
        let mut bad_topology = mesh.clone();
        bad_topology.indices = vec![0, 1];
        assert!(matches!(
            GltfAsset::from_mesh(&bad_topology, "bad"),
            Err(GltfError::InvalidGltf(_))
        ));
        let mut non_finite = mesh.clone();
        non_finite.vertices[0].position[0] = f32::NAN;
        assert!(matches!(
            GltfAsset::from_mesh(&non_finite, "nan"),
            Err(GltfError::NonFinite(_))
        ));
        let mut out_of_range = mesh.clone();
        out_of_range.indices = vec![0, 1, 9];
        assert!(matches!(
            GltfAsset::from_mesh(&out_of_range, "index"),
            Err(GltfError::InvalidGltf(_))
        ));
        let long_name = "x".repeat(GltfLimits::default().max_string_bytes + 1);
        assert!(matches!(
            GltfAsset::from_mesh(&mesh, &long_name),
            Err(GltfError::LimitExceeded {
                what: "mesh name",
                ..
            })
        ));
    }

    #[test]
    fn export_preserves_multi_primitive_ranges_materials_and_escapes() {
        let vertices = vec![
            Vertex3::new([0.0, 0.0, 0.0], [0.0, 0.0]),
            Vertex3::new([1.0, 0.0, 0.0], [1.0, 0.0]),
            Vertex3::new([0.0, 1.0, 0.0], [0.0, 1.0]),
            Vertex3::new([0.0, 0.0, 2.5], [0.25, 0.5]),
            Vertex3::new([1.0, 0.0, 2.5], [0.75, 0.5]),
            Vertex3::new([0.0, 1.0, 2.5], [0.25, 0.75]),
        ];
        let mesh = MeshAsset::new(vertices, vec![0, 1, 2, 3, 4, 5])
            .and_then(|mesh| mesh.with_normals(vec![[0.0, 0.0, 1.0]; 6]))
            .expect("mesh");
        let asset = GltfAsset {
            version: "2.0".to_owned(),
            generator: Some("3tone-export-test".to_owned()),
            meshes: vec![mesh],
            mesh_names: vec!["Два \"примитива\" \\ 😀".to_owned()],
            primitive_ranges: vec![vec![
                GltfPrimitiveRange {
                    material: Some(0),
                    vertex_start: 0,
                    vertex_count: 3,
                    index_start: 0,
                    index_count: 3,
                },
                GltfPrimitiveRange {
                    material: Some(1),
                    vertex_start: 3,
                    vertex_count: 3,
                    index_start: 3,
                    index_count: 3,
                },
            ]],
            morph_targets: vec![Vec::new()],
            morph_weights: vec![Vec::new()],
            materials: vec![
                GltfMaterial {
                    name: "Материал \"A\"\n\t\\".to_owned(),
                    base_color_factor: [0.25, 0.5, 0.75, 1.0],
                    metallic_factor: 0.75,
                    roughness_factor: 0.25,
                    emissive_factor: [0.5, 0.0, 0.25],
                    base_color_texture: None,
                    metallic_roughness_texture: None,
                    normal_texture: None,
                    occlusion_texture: None,
                    emissive_texture: None,
                    alpha_cutoff: Some(0.5),
                    double_sided: true,
                    alpha_mode: GltfAlphaMode::Mask,
                },
                GltfMaterial {
                    name: "Материал B 😀".to_owned(),
                    base_color_factor: [0.1, 0.2, 0.3, 0.4],
                    metallic_factor: 0.0,
                    roughness_factor: 1.0,
                    emissive_factor: [0.0, 0.0, 0.0],
                    base_color_texture: None,
                    metallic_roughness_texture: None,
                    normal_texture: None,
                    occlusion_texture: None,
                    emissive_texture: None,
                    alpha_cutoff: None,
                    double_sided: false,
                    alpha_mode: GltfAlphaMode::Blend,
                },
            ],
            images: Vec::new(),
            textures: Vec::new(),
            samplers: Vec::new(),
            nodes: vec![GltfNode::default()],
            cameras: Vec::new(),
            scenes: vec![GltfScene {
                name: None,
                roots: vec![0],
            }],
            skins: Vec::new(),
            animations: Vec::new(),
            node_count: 1,
            scene_count: 1,
            default_scene: Some(0),
        };
        let text = export_gltf_json(&asset).expect("export multi");
        assert!(text.contains("\\\""));
        assert!(text.contains("\\n"));
        assert!(text.contains("Материал"));
        let reparsed = parse_gltf_json(&text).expect("reparse multi");
        assert_eq!(reparsed, asset);
        let glb = export_glb(&asset).expect("glb multi");
        let from_glb = load_gltf_bytes(&glb, Path::new(".")).expect("load glb multi");
        assert_eq!(from_glb, asset);
    }

    #[test]
    fn export_multiple_meshes_normalizes_nodes_and_scene_summary() {
        let base = sample_export_asset();
        let asset = GltfAsset {
            version: "2.0".to_owned(),
            generator: None,
            meshes: vec![base.meshes[0].clone(), base.meshes[0].clone()],
            mesh_names: vec!["A".to_owned(), String::new()],
            primitive_ranges: vec![
                base.primitive_ranges[0].clone(),
                base.primitive_ranges[0].clone(),
            ],
            morph_targets: vec![Vec::new(), Vec::new()],
            morph_weights: vec![Vec::new(), Vec::new()],
            materials: base.materials.clone(),
            images: Vec::new(),
            textures: Vec::new(),
            samplers: Vec::new(),
            nodes: Vec::new(),
            cameras: Vec::new(),
            scenes: Vec::new(),
            skins: Vec::new(),
            animations: Vec::new(),
            node_count: 7,
            scene_count: 9,
            default_scene: Some(3),
        };
        let text = export_gltf_json(&asset).expect("export two meshes");
        let reparsed = parse_gltf_json(&text).expect("reparse two meshes");
        assert_eq!(reparsed.meshes.len(), 2);
        assert_eq!(reparsed.mesh_names, vec!["A".to_owned(), String::new()]);
        assert_eq!(reparsed.node_count, 2);
        assert_eq!(reparsed.scene_count, 1);
        assert_eq!(reparsed.default_scene, Some(0));
        assert_eq!(reparsed.primitive_ranges, asset.primitive_ranges);
        assert_eq!(reparsed.materials, asset.materials);
        assert_eq!(reparsed.generator, None);
    }

    #[test]
    fn export_rejects_invalid_assets() {
        let base = sample_export_asset();

        let mut nan_asset = base.clone();
        nan_asset.meshes[0].vertices[0].position[1] = f32::INFINITY;
        assert!(matches!(
            export_gltf_json(&nan_asset),
            Err(GltfError::NonFinite(_))
        ));
        assert!(matches!(
            export_glb(&nan_asset),
            Err(GltfError::NonFinite(_))
        ));

        let mut bad_material = base.clone();
        bad_material.materials[0].base_color_factor[0] = f32::NAN;
        assert!(matches!(
            export_gltf_json(&bad_material),
            Err(GltfError::NonFinite(_))
        ));
        let mut out_of_range_factor = base.clone();
        out_of_range_factor.materials[0].base_color_factor[0] = 1.5;
        assert!(matches!(
            export_gltf_json(&out_of_range_factor),
            Err(GltfError::InvalidGltf(_))
        ));

        let mut bad_material_ref = base.clone();
        bad_material_ref.primitive_ranges[0][0].material = Some(3);
        assert!(matches!(
            export_gltf_json(&bad_material_ref),
            Err(GltfError::InvalidGltf(_))
        ));

        let mut bad_index = base.clone();
        bad_index.meshes[0].indices[0] = 99;
        assert!(matches!(
            export_gltf_json(&bad_index),
            Err(GltfError::InvalidGltf(_))
        ));

        let mut bad_range = base.clone();
        bad_range.primitive_ranges[0][0].index_start = 1;
        assert!(matches!(
            export_gltf_json(&bad_range),
            Err(GltfError::InvalidGltf(_))
        ));

        let mut bad_version = base.clone();
        bad_version.version = "1.0".to_owned();
        assert!(matches!(
            export_gltf_json(&bad_version),
            Err(GltfError::UnsupportedVersion(_))
        ));

        let mut empty = base.clone();
        empty.meshes.clear();
        empty.mesh_names.clear();
        empty.primitive_ranges.clear();
        assert!(matches!(
            export_gltf_json(&empty),
            Err(GltfError::InvalidGltf(_))
        ));

        let mut mismatched = base.clone();
        mismatched.mesh_names.clear();
        assert!(matches!(
            export_gltf_json(&mismatched),
            Err(GltfError::InvalidGltf(_))
        ));
    }

    #[test]
    fn export_enforces_mesh_and_primitive_limits() {
        let base = sample_export_asset();
        let limits = GltfLimits {
            max_meshes: 0,
            ..GltfLimits::default()
        };
        assert_eq!(
            export_gltf_json_with_limits(&base, &limits).expect_err("mesh limit"),
            GltfError::LimitExceeded {
                what: "meshes",
                value: 1,
                limit: 0
            }
        );
        let limits = GltfLimits {
            max_materials: 0,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&base, &limits),
            Err(GltfError::LimitExceeded {
                what: "materials",
                ..
            })
        ));
        let limits = GltfLimits {
            max_primitives_per_mesh: 0,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&base, &limits),
            Err(GltfError::LimitExceeded {
                what: "primitives per mesh",
                ..
            })
        ));
        let limits = GltfLimits {
            max_accessors: 2,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&base, &limits),
            Err(GltfError::LimitExceeded {
                what: "accessors",
                ..
            })
        ));
        let limits = GltfLimits {
            max_buffer_views: 2,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&base, &limits),
            Err(GltfError::LimitExceeded {
                what: "bufferViews",
                ..
            })
        ));
        let limits = GltfLimits {
            max_vertices_per_mesh: 2,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&base, &limits),
            Err(GltfError::LimitExceeded {
                what: "vertices per mesh",
                ..
            })
        ));
        let limits = GltfLimits {
            max_indices_per_mesh: 2,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&base, &limits),
            Err(GltfError::LimitExceeded {
                what: "indices per mesh",
                ..
            })
        ));
    }

    #[test]
    fn export_enforces_total_and_accessor_count_limits() {
        let base = sample_export_asset();
        let limits = GltfLimits {
            max_total_vertices: 2,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&base, &limits),
            Err(GltfError::LimitExceeded {
                what: "total vertices",
                ..
            })
        ));
        let limits = GltfLimits {
            max_total_indices: 2,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&base, &limits),
            Err(GltfError::LimitExceeded {
                what: "total indices",
                ..
            })
        ));
        let limits = GltfLimits {
            max_accessor_count: 2,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&base, &limits),
            Err(GltfError::LimitExceeded {
                what: "accessor count",
                ..
            })
        ));
    }

    #[test]
    fn export_enforces_buffer_string_and_file_limits() {
        let base = sample_export_asset();
        let limits = GltfLimits {
            max_string_bytes: 2,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&base, &limits),
            Err(GltfError::LimitExceeded { .. })
        ));
        let limits = GltfLimits {
            max_file_bytes: 16,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&base, &limits),
            Err(GltfError::TooLarge(_))
        ));
        assert!(matches!(
            export_glb_with_limits(&base, &limits),
            Err(GltfError::TooLarge(_))
        ));
        let limits = GltfLimits {
            max_buffer_bytes: 16,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&base, &limits),
            Err(GltfError::TooLarge(_))
        ));
        let limits = GltfLimits {
            max_total_buffer_bytes: 16,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&base, &limits),
            Err(GltfError::TooLarge(_))
        ));
        let limits = GltfLimits {
            max_buffers: 0,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&base, &limits),
            Err(GltfError::LimitExceeded {
                what: "buffers",
                ..
            })
        ));
        let limits = GltfLimits {
            max_nodes: 0,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&base, &limits),
            Err(GltfError::LimitExceeded { what: "nodes", .. })
        ));
        let limits = GltfLimits {
            max_scenes: 0,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&base, &limits),
            Err(GltfError::LimitExceeded { what: "scenes", .. })
        ));
    }

    #[test]
    fn export_uses_u16_and_u32_indices_by_primitive_size() {
        let build = |vertex_count: usize| -> MeshAsset {
            let mut vertices = Vec::with_capacity(vertex_count);
            for index in 0..vertex_count {
                let value = index as f32;
                vertices.push(Vertex3::new([value, 0.0, 0.0], [0.0, 0.0]));
            }
            let last = u32::try_from(vertex_count - 1).expect("index");
            MeshAsset::new(vertices, vec![0, 1, last]).expect("mesh")
        };

        let small = GltfAsset::from_mesh(&build(65_536), "u16").expect("small");
        let small_text = export_gltf_json(&small).expect("export small");
        let small_json = json::parse(&small_text).expect("json small");
        let small_indices = small_json
            .get("accessors")
            .and_then(Json::as_array)
            .expect("accessors")
            .last()
            .expect("indices accessor");
        assert_eq!(
            small_indices.get("componentType").and_then(Json::as_u64),
            Some(u64::from(COMPONENT_UNSIGNED_SHORT))
        );
        let reparsed_small = parse_gltf_json(&small_text).expect("reparse small");
        assert_eq!(reparsed_small.meshes[0].vertices.len(), 65_536);
        assert_eq!(reparsed_small.meshes[0].indices, vec![0, 1, 65_535]);

        let large = GltfAsset::from_mesh(&build(65_537), "u32").expect("large");
        let large_text = export_gltf_json(&large).expect("export large");
        let large_json = json::parse(&large_text).expect("json large");
        let large_indices = large_json
            .get("accessors")
            .and_then(Json::as_array)
            .expect("accessors")
            .last()
            .expect("indices accessor");
        assert_eq!(
            large_indices.get("componentType").and_then(Json::as_u64),
            Some(u64::from(COMPONENT_UNSIGNED_INT))
        );
        let reparsed_large = parse_gltf_json(&large_text).expect("reparse large");
        assert_eq!(reparsed_large.meshes[0].vertices.len(), 65_537);
        assert_eq!(reparsed_large.meshes[0].indices, vec![0, 1, 65_536]);
    }

    fn sample_texture(seed: u8) -> TextureAsset {
        let rgba = vec![
            seed, 10, 20, 255, 30, seed, 40, 255, 50, 60, seed, 255, 70, 80, 90, 255,
        ];
        TextureAsset::new(2, 2, rgba).expect("sample texture")
    }

    fn image_png_data_uri(texture: &TextureAsset) -> String {
        let png = image::encode_png(texture).expect("encode png");
        format!("data:image/png;base64,{}", base64_encode(&png))
    }

    fn textured_material() -> GltfMaterial {
        GltfMaterial {
            name: "PBR".to_owned(),
            base_color_factor: [0.5, 0.25, 0.125, 1.0],
            metallic_factor: 0.75,
            roughness_factor: 0.25,
            emissive_factor: [0.25, 0.5, 0.75],
            base_color_texture: Some(GltfTextureRef {
                texture: 0,
                tex_coord: Some(0),
                scale: None,
                strength: None,
            }),
            metallic_roughness_texture: Some(GltfTextureRef {
                texture: 1,
                tex_coord: Some(1),
                scale: None,
                strength: None,
            }),
            normal_texture: Some(GltfTextureRef {
                texture: 0,
                tex_coord: None,
                scale: Some(2.0),
                strength: None,
            }),
            occlusion_texture: Some(GltfTextureRef {
                texture: 1,
                tex_coord: Some(0),
                scale: None,
                strength: Some(0.75),
            }),
            emissive_texture: Some(GltfTextureRef {
                texture: 0,
                tex_coord: None,
                scale: None,
                strength: None,
            }),
            alpha_cutoff: Some(0.4),
            double_sided: true,
            alpha_mode: GltfAlphaMode::Mask,
        }
    }

    fn textured_doc(texture: &TextureAsset) -> String {
        let uri = image_png_data_uri(texture);
        format!(
            r#"{{"asset":{{"version":"2.0","generator":"3tone-test"}},"buffers":[{{"byteLength":102,"uri":"{}"}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":36}},{{"buffer":0,"byteOffset":36,"byteLength":36}},{{"buffer":0,"byteOffset":72,"byteLength":24}},{{"buffer":0,"byteOffset":96,"byteLength":6}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}},{{"bufferView":1,"componentType":5126,"count":3,"type":"VEC3"}},{{"bufferView":2,"componentType":5126,"count":3,"type":"VEC2"}},{{"bufferView":3,"componentType":5123,"count":3,"type":"SCALAR"}}],"samplers":[{{"magFilter":9729,"minFilter":9987,"wrapS":33071,"wrapT":10497,"extra":1}}],"images":[{{"name":"Albedo","uri":"{}","extras":{{}}}},{{"uri":"{}"}}],"textures":[{{"name":"Base","source":0,"sampler":0}},{{"source":1}}],"materials":[{{"name":"PBR","pbrMetallicRoughness":{{"baseColorFactor":[0.5,0.25,0.125,1.0],"metallicFactor":0.75,"roughnessFactor":0.25,"baseColorTexture":{{"index":0,"texCoord":0}},"metallicRoughnessTexture":{{"index":1,"texCoord":1}}}},"normalTexture":{{"index":0,"scale":2.0}},"occlusionTexture":{{"index":1,"texCoord":0,"strength":0.75}},"emissiveTexture":{{"index":0}},"emissiveFactor":[0.25,0.5,0.75],"alphaCutoff":0.4,"doubleSided":true,"alphaMode":"MASK","unknown":true}}],"meshes":[{{"name":"Tri","primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2}},"indices":3,"material":0}}]}}],"nodes":[{{"mesh":0}}],"scenes":[{{"nodes":[0]}}],"scene":0}}"#,
            data_uri(&triangle_buffer()),
            uri,
            uri
        )
    }

    fn textured_asset() -> GltfAsset {
        parse_gltf_json(&textured_doc(&sample_texture(7))).expect("textured gltf")
    }

    #[test]
    fn imports_images_textures_samplers_and_pbr_materials() {
        let asset = textured_asset();
        assert_eq!(asset.images.len(), 2);
        assert_eq!(asset.images[0].name, "Albedo");
        assert_eq!(asset.images[1].name, "");
        assert_eq!(asset.images[0].texture, sample_texture(7));
        assert_eq!(asset.images[1].texture, sample_texture(7));
        assert_eq!(
            asset.textures,
            vec![
                GltfTexture {
                    name: "Base".to_owned(),
                    source: 0,
                    sampler: Some(0),
                },
                GltfTexture {
                    name: String::new(),
                    source: 1,
                    sampler: None,
                },
            ]
        );
        assert_eq!(
            asset.samplers,
            vec![GltfSampler {
                mag_filter: Some(FILTER_LINEAR),
                min_filter: Some(FILTER_LINEAR_MIPMAP_LINEAR),
                wrap_s: WRAP_CLAMP_TO_EDGE,
                wrap_t: WRAP_REPEAT,
            }]
        );
        assert_eq!(asset.materials.len(), 1);
        assert_eq!(asset.materials[0], textured_material());
        assert_eq!(
            parse_gltf_json(&textured_doc(&sample_texture(7))).expect("again"),
            asset
        );
    }

    #[test]
    fn sampler_defaults_apply_when_fields_absent() {
        let json = r#"{"asset":{"version":"2.0"},"accessors":[{"componentType":5126,"count":3,"type":"VEC3"}],"samplers":[{}],"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}]}"#;
        let asset = parse_gltf_json(json).expect("sampler defaults");
        assert_eq!(asset.samplers.len(), 1);
        assert_eq!(asset.samplers[0], GltfSampler::default());
        assert_eq!(asset.samplers[0].wrap_s, WRAP_REPEAT);
    }

    #[test]
    fn imports_image_from_glb_buffer_view() {
        let texture = sample_texture(3);
        let png = image::encode_png(&texture).expect("png");
        let mut buffer = triangle_buffer();
        while buffer.len() % 4 != 0 {
            buffer.push(0);
        }
        let image_offset = buffer.len();
        buffer.extend_from_slice(&png);
        let image_length = png.len();
        let json = format!(
            r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":{}}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":36}},{{"buffer":0,"byteOffset":36,"byteLength":36}},{{"buffer":0,"byteOffset":72,"byteLength":24}},{{"buffer":0,"byteOffset":96,"byteLength":6}},{{"buffer":0,"byteOffset":{},"byteLength":{}}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}},{{"bufferView":1,"componentType":5126,"count":3,"type":"VEC3"}},{{"bufferView":2,"componentType":5126,"count":3,"type":"VEC2"}},{{"bufferView":3,"componentType":5123,"count":3,"type":"SCALAR"}}],"images":[{{"name":"Embedded","bufferView":4,"mimeType":"image/png"}}],"textures":[{{"source":0}}],"materials":[{{"pbrMetallicRoughness":{{"baseColorTexture":{{"index":0}}}}}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2}},"indices":3,"material":0}}]}}]}}"#,
            buffer.len(),
            image_offset,
            image_length
        );
        let glb = build_glb(&json, Some(&buffer));
        let asset = load_gltf_bytes(&glb, Path::new(".")).expect("glb image");
        assert_eq!(asset.images.len(), 1);
        assert_eq!(asset.images[0].name, "Embedded");
        assert_eq!(asset.images[0].texture, texture);
        assert_eq!(asset.textures[0].source, 0);
        assert!(asset.materials[0].base_color_texture.is_some());

        // Missing or unsupported mimeType on a bufferView image is rejected.
        let missing_mime = json.replace(r#","mimeType":"image/png""#, "");
        let glb = build_glb(&missing_mime, Some(&buffer));
        assert!(matches!(
            load_gltf_bytes(&glb, Path::new(".")).expect_err("mime missing"),
            GltfError::InvalidGltf(_)
        ));
        let bad_mime = json.replace(r#""image/png""#, r#""image/jpeg""#);
        let glb = build_glb(&bad_mime, Some(&buffer));
        assert!(matches!(
            load_gltf_bytes(&glb, Path::new(".")).expect_err("mime unsupported"),
            GltfError::UnsupportedImageFormat(_)
        ));
    }

    #[test]
    fn exports_and_round_trips_textures_in_gltf_and_glb() {
        let asset = textured_asset();
        let text = export_gltf_json(&asset).expect("export textured gltf");
        let json_value = json::parse(&text).expect("json");
        let images = json_value
            .get("images")
            .and_then(Json::as_array)
            .expect("images");
        assert_eq!(images.len(), 2);
        let first_uri = images[0]
            .get("uri")
            .and_then(Json::as_str)
            .expect("image uri");
        assert!(first_uri.starts_with(DATA_URI_PREFIX_IMAGE_PNG));
        let reparsed = parse_gltf_json(&text).expect("reparse textured gltf");
        assert_eq!(reparsed, asset);
        assert_eq!(export_gltf_json(&reparsed).expect("reexport"), text);

        let glb = export_glb(&asset).expect("export textured glb");
        assert_eq!(export_glb(&asset).expect("again"), glb);
        let from_glb = load_gltf_bytes(&glb, Path::new(".")).expect("load textured glb");
        assert_eq!(from_glb, asset);
        // GLB uses bufferView + mimeType instead of embedded data URIs.
        let glb_json_len = u32::from_le_bytes(glb[12..16].try_into().expect("json len")) as usize;
        let glb_json_text =
            std::str::from_utf8(glb.get(20..20 + glb_json_len).expect("json chunk"))
                .expect("utf8")
                .trim_end_matches(' ');
        let glb_json = json::parse(glb_json_text).expect("glb json");
        let glb_images = glb_json
            .get("images")
            .and_then(Json::as_array)
            .expect("glb images");
        assert!(glb_images[0].get("bufferView").is_some());
        assert_eq!(
            glb_images[0].get("mimeType").and_then(Json::as_str),
            Some("image/png")
        );
        assert!(glb_images[0].get("uri").is_none());

        // Images without textures round-trip too.
        let mut image_only = asset.clone();
        image_only.textures.clear();
        image_only.samplers.clear();
        image_only.materials.clear();
        image_only.primitive_ranges[0][0].material = None;
        let text = export_gltf_json(&image_only).expect("image only");
        assert_eq!(
            parse_gltf_json(&text).expect("reparse image only"),
            image_only
        );
        let glb = export_glb(&image_only).expect("glb image only");
        assert_eq!(
            load_gltf_bytes(&glb, Path::new(".")).expect("load image only glb"),
            image_only
        );
    }

    #[test]
    fn loads_external_relative_image_and_rejects_traversal() {
        let guard = TempDirGuard::new("external_image");
        let texture = sample_texture(5);
        std::fs::write(
            guard.path.join("tex.png"),
            image::encode_png(&texture).expect("png"),
        )
        .expect("write png");
        let doc = format!(
            r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":102,"uri":"{}"}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":36}},{{"buffer":0,"byteOffset":36,"byteLength":36}},{{"buffer":0,"byteOffset":72,"byteLength":24}},{{"buffer":0,"byteOffset":96,"byteLength":6}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}},{{"bufferView":1,"componentType":5126,"count":3,"type":"VEC3"}},{{"bufferView":2,"componentType":5126,"count":3,"type":"VEC2"}},{{"bufferView":3,"componentType":5123,"count":3,"type":"SCALAR"}}],"images":[{{"uri":"tex.png"}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2}},"indices":3}}]}}]}}"#,
            data_uri(&triangle_buffer())
        );
        std::fs::write(guard.path.join("scene.gltf"), &doc).expect("write gltf");
        let asset = load_gltf_file(&guard.path.join("scene.gltf")).expect("load external image");
        assert_eq!(asset.images.len(), 1);
        assert_eq!(asset.images[0].texture, texture);

        // External image path traversal is rejected before the loader runs.
        for uri in [
            "../evil.png",
            "dir/../../evil.png",
            "/abs.png",
            "http://x/y.png",
        ] {
            let bad = doc.replace(r#""uri":"tex.png""#, &format!(r#""uri":"{uri}""#));
            let error = parse_gltf_json(&bad).expect_err("image escape");
            assert!(
                matches!(error, GltfError::PathEscape(_)),
                "uri {uri:?} gave {error:?}"
            );
        }
        assert!(matches!(
            parse_gltf_json(&doc).expect_err("no loader"),
            GltfError::ExternalFile { .. }
        ));
    }

    #[test]
    fn rejects_invalid_image_uri_and_format_errors() {
        let base = simple_triangle_doc(&data_uri(&triangle_buffer()));
        let with_image =
            |image: &str| base.replace(r#""meshes":"#, &format!(r#""images":[{image}],"meshes":"#));

        let missing = with_image(r#"{"name":"x"}"#);
        assert!(matches!(
            parse_gltf_json(&missing).expect_err("no source"),
            GltfError::InvalidGltf(_)
        ));
        let both = with_image(r#"{"uri":"a.png","bufferView":0}"#);
        assert!(matches!(
            parse_gltf_json(&both).expect_err("both sources"),
            GltfError::InvalidGltf(_)
        ));
        let bad_media = with_image(r#"{"uri":"data:image/jpeg;base64,AAAA"}"#);
        assert!(matches!(
            parse_gltf_json(&bad_media).expect_err("bad media"),
            GltfError::UnsupportedImageFormat(_)
        ));
        let bad_base64 = with_image(r#"{"uri":"data:image/png;base64,!!!!"}"#);
        assert!(matches!(
            parse_gltf_json(&bad_base64).expect_err("bad base64"),
            GltfError::Base64(_)
        ));
        let no_base64 = with_image(&format!(
            r#"{{"uri":"data:image/png,{}"}}"#,
            base64_encode(&image::encode_png(&sample_texture(1)).expect("png"))
        ));
        assert!(matches!(
            parse_gltf_json(&no_base64).expect_err("no base64"),
            GltfError::Base64(_)
        ));
        let broken_png = with_image(&format!(
            r#"{{"uri":"data:image/png;base64,{}"}}"#,
            base64_encode(b"not a png")
        ));
        assert!(matches!(
            parse_gltf_json(&broken_png).expect_err("broken png"),
            GltfError::InvalidImage(_)
        ));
        let unsupported_magic = with_image(&format!(
            r#"{{"uri":"data:image/png;base64,{}"}}"#,
            base64_encode(b"GIF89a")
        ));
        assert!(matches!(
            parse_gltf_json(&unsupported_magic).expect_err("bad magic"),
            GltfError::InvalidImage(_)
        ));
    }

    #[test]
    fn rejects_invalid_texture_indices_and_sampler_values() {
        let texture = sample_texture(2);
        let doc = textured_doc(&texture);

        let bad_source = doc.replace(r#""source":1"#, r#""source":5"#);
        assert!(matches!(
            parse_gltf_json(&bad_source).expect_err("source"),
            GltfError::InvalidGltf(_)
        ));
        let bad_sampler = doc.replace(r#""sampler":0"#, r#""sampler":3"#);
        assert!(matches!(
            parse_gltf_json(&bad_sampler).expect_err("sampler"),
            GltfError::InvalidGltf(_)
        ));
        let bad_mag = doc.replace(r#""magFilter":9729"#, r#""magFilter":9984"#);
        assert!(matches!(
            parse_gltf_json(&bad_mag).expect_err("mag"),
            GltfError::InvalidGltf(_)
        ));
        let bad_wrap = doc.replace(r#""wrapS":33071"#, r#""wrapS":1234"#);
        assert!(matches!(
            parse_gltf_json(&bad_wrap).expect_err("wrap"),
            GltfError::InvalidGltf(_)
        ));
        let bad_base_ref = doc.replace(
            r#""baseColorTexture":{"index":0,"texCoord":0}"#,
            r#""baseColorTexture":{"index":4,"texCoord":0}"#,
        );
        assert!(matches!(
            parse_gltf_json(&bad_base_ref).expect_err("material ref"),
            GltfError::InvalidGltf(_)
        ));
        let bad_tex_coord = doc.replace(r#""texCoord":0"#, r#""texCoord":64"#);
        assert!(matches!(
            parse_gltf_json(&bad_tex_coord).expect_err("texCoord limit"),
            GltfError::LimitExceeded {
                what: "texCoord",
                ..
            }
        ));
        let missing_source = doc.replace(r#""source":0,"#, "");
        assert!(matches!(
            parse_gltf_json(&missing_source).expect_err("missing source"),
            GltfError::InvalidGltf(_)
        ));
    }

    #[test]
    fn rejects_invalid_pbr_factor_and_texture_modifier_values() {
        let texture = sample_texture(4);
        let doc = textured_doc(&texture);

        for (from, to) in [
            (r#""metallicFactor":0.75"#, r#""metallicFactor":1.5"#),
            (r#""roughnessFactor":0.25"#, r#""roughnessFactor":-0.1"#),
            (
                r#""emissiveFactor":[0.25,0.5,0.75]"#,
                r#""emissiveFactor":[0.25,0.5]"#,
            ),
            (
                r#""emissiveFactor":[0.25,0.5,0.75]"#,
                r#""emissiveFactor":[0.25,1.5,0.75]"#,
            ),
            (r#""alphaCutoff":0.4"#, r#""alphaCutoff":-1.0"#),
            (r#""scale":2.0"#, r#""scale":-1.0"#),
            (r#""scale":2.0"#, r#""scale":0.0"#),
            (r#""strength":0.75"#, r#""strength":-2.0"#),
            (r#""metallicFactor":0.75"#, r#""metallicFactor":1e39"#),
            (r#""metallicFactor":0.75"#, r#""metallicFactor":"x""#),
        ] {
            let bad = doc.replace(from, to);
            assert_ne!(bad, doc, "replacement did not apply: {from}");
            let error = parse_gltf_json(&bad).expect_err("invalid material value");
            assert!(
                matches!(
                    error,
                    GltfError::InvalidGltf(_) | GltfError::NonFinite(_) | GltfError::Json(_)
                ),
                "replacement {to} gave {error:?}"
            );
        }
    }

    #[test]
    fn enforces_image_texture_and_sampler_import_limits() {
        let texture = sample_texture(6);
        let doc = textured_doc(&texture);

        let limits = GltfLimits {
            max_images: 1,
            ..GltfLimits::default()
        };
        assert_eq!(
            parse_gltf_json_with_limits(&doc, &limits, None).expect_err("images limit"),
            GltfError::LimitExceeded {
                what: "images",
                value: 2,
                limit: 1
            }
        );
        let limits = GltfLimits {
            max_textures: 1,
            ..GltfLimits::default()
        };
        assert!(matches!(
            parse_gltf_json_with_limits(&doc, &limits, None).expect_err("textures limit"),
            GltfError::LimitExceeded {
                what: "textures",
                ..
            }
        ));
        let limits = GltfLimits {
            max_samplers: 0,
            ..GltfLimits::default()
        };
        assert!(matches!(
            parse_gltf_json_with_limits(&doc, &limits, None).expect_err("samplers limit"),
            GltfError::LimitExceeded {
                what: "samplers",
                ..
            }
        ));
        let limits = GltfLimits {
            max_image_pixels: 3,
            ..GltfLimits::default()
        };
        assert_eq!(
            parse_gltf_json_with_limits(&doc, &limits, None).expect_err("pixels limit"),
            GltfError::LimitExceeded {
                what: "image pixels",
                value: 4,
                limit: 3
            }
        );
        let limits = GltfLimits {
            max_image_bytes: 8,
            ..GltfLimits::default()
        };
        assert!(matches!(
            parse_gltf_json_with_limits(&doc, &limits, None).expect_err("image bytes"),
            GltfError::TooLarge(_)
        ));
    }

    #[test]
    fn enforces_image_texture_and_sampler_export_limits() {
        let asset = textured_asset();
        let limits = GltfLimits {
            max_images: 1,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&asset, &limits),
            Err(GltfError::LimitExceeded { what: "images", .. })
        ));
        let limits = GltfLimits {
            max_textures: 1,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&asset, &limits),
            Err(GltfError::LimitExceeded {
                what: "textures",
                ..
            })
        ));
        let limits = GltfLimits {
            max_samplers: 0,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&asset, &limits),
            Err(GltfError::LimitExceeded {
                what: "samplers",
                ..
            })
        ));
        let limits = GltfLimits {
            max_image_pixels: 3,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&asset, &limits),
            Err(GltfError::LimitExceeded {
                what: "image pixels",
                ..
            })
        ));
        let limits = GltfLimits {
            max_image_bytes: 8,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&asset, &limits),
            Err(GltfError::TooLarge(_))
        ));
    }

    #[test]
    fn export_rejects_invalid_texture_tables_and_material_refs() {
        let base = textured_asset();

        let mut bad_texture_source = base.clone();
        bad_texture_source.textures[0].source = 9;
        assert!(matches!(
            export_gltf_json(&bad_texture_source),
            Err(GltfError::InvalidGltf(_))
        ));
        let mut bad_texture_sampler = base.clone();
        bad_texture_sampler.textures[0].sampler = Some(9);
        assert!(matches!(
            export_gltf_json(&bad_texture_sampler),
            Err(GltfError::InvalidGltf(_))
        ));
        let mut bad_sampler = base.clone();
        bad_sampler.samplers[0].wrap_s = 1;
        assert!(matches!(
            export_gltf_json(&bad_sampler),
            Err(GltfError::InvalidGltf(_))
        ));
        let mut bad_ref = base.clone();
        if let Some(reference) = bad_ref.materials[0].base_color_texture.as_mut() {
            reference.texture = 9;
        }
        assert!(matches!(
            export_gltf_json(&bad_ref),
            Err(GltfError::InvalidGltf(_))
        ));
        let mut bad_tex_coord = base.clone();
        if let Some(reference) = bad_tex_coord.materials[0].base_color_texture.as_mut() {
            reference.tex_coord = Some(99);
        }
        assert!(matches!(
            export_gltf_json(&bad_tex_coord),
            Err(GltfError::LimitExceeded {
                what: "texCoord",
                ..
            })
        ));
        let mut misplaced_scale = base.clone();
        if let Some(reference) = misplaced_scale.materials[0].base_color_texture.as_mut() {
            reference.scale = Some(1.0);
        }
        assert!(matches!(
            export_gltf_json(&misplaced_scale),
            Err(GltfError::InvalidGltf(_))
        ));
        let mut negative_strength = base.clone();
        if let Some(reference) = negative_strength.materials[0].occlusion_texture.as_mut() {
            reference.strength = Some(-1.0);
        }
        assert!(matches!(
            export_gltf_json(&negative_strength),
            Err(GltfError::InvalidGltf(_))
        ));
        let mut nan_metallic = base.clone();
        nan_metallic.materials[0].metallic_factor = f32::NAN;
        assert!(matches!(
            export_gltf_json(&nan_metallic),
            Err(GltfError::NonFinite(_))
        ));
        let mut nan_roughness = base.clone();
        nan_roughness.materials[0].roughness_factor = f32::INFINITY;
        assert!(matches!(
            export_gltf_json(&nan_roughness),
            Err(GltfError::NonFinite(_))
        ));
        let mut nan_emissive = base.clone();
        nan_emissive.materials[0].emissive_factor[1] = f32::NAN;
        assert!(matches!(
            export_gltf_json(&nan_emissive),
            Err(GltfError::NonFinite(_))
        ));
        let mut bad_emissive_range = base.clone();
        bad_emissive_range.materials[0].emissive_factor[0] = 2.0;
        assert!(matches!(
            export_gltf_json(&bad_emissive_range),
            Err(GltfError::InvalidGltf(_))
        ));
        let mut bad_cutoff = base.clone();
        bad_cutoff.materials[0].alpha_cutoff = Some(1.5);
        assert!(matches!(
            export_gltf_json(&bad_cutoff),
            Err(GltfError::InvalidGltf(_))
        ));
    }

    #[test]
    fn textured_import_is_deterministic() {
        let doc = textured_doc(&sample_texture(8));
        let first = parse_gltf_json(&doc).expect("first");
        let second = parse_gltf_json(&doc).expect("second");
        assert_eq!(first, second);
        assert_eq!(
            export_glb(&first).expect("glb1"),
            export_glb(&second).expect("glb2")
        );
    }

    #[test]
    fn imports_node_hierarchy_and_world_transforms() {
        let doc = TestDoc::new();
        let text = doc.finish(
            r#""nodes":[{"name":"root","translation":[1,2,3],"children":[1,2]},{"name":"child","translation":[0,1,0],"rotation":[0,0,0.70710677,0.70710677],"scale":[2,2,2]},{"name":"matrix","matrix":[1,0,0,0,0,1,0,0,0,0,1,0,5,0,0,1],"children":[3]},{"name":"empty"}],"scenes":[{"nodes":[0]}],"scene":0"#,
        );
        let asset = parse_gltf_json(&text).expect("nodes");
        assert_eq!(asset.nodes.len(), 4);
        assert_eq!(asset.node_count, 4);
        assert_eq!(asset.nodes[0].name, "root");
        assert_eq!(asset.nodes[0].parent, None);
        assert_eq!(asset.nodes[0].children, vec![1, 2]);
        assert_eq!(asset.nodes[1].parent, Some(0));
        assert_eq!(asset.nodes[2].parent, Some(0));
        assert_eq!(asset.nodes[3].parent, Some(2));
        assert_eq!(asset.nodes[3].transform, None);
        assert!(matches!(
            asset.nodes[0].transform,
            Some(GltfNodeTransform::Trs {
                translation: [1.0, 2.0, 3.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0, 1.0, 1.0],
            })
        ));
        assert!(matches!(
            asset.nodes[2].transform,
            Some(GltfNodeTransform::Matrix(_))
        ));
        let world = asset.node_world_transforms().expect("world");
        assert_eq!(world.len(), 4);
        assert_matrix_approx(
            world[0],
            [
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 2.0],
                [0.0, 0.0, 1.0, 3.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        );
        assert_matrix_approx(
            world[1],
            [
                [0.0, -2.0, 0.0, 1.0],
                [2.0, 0.0, 0.0, 3.0],
                [0.0, 0.0, 2.0, 3.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        );
        assert_matrix_approx(
            world[2],
            [
                [1.0, 0.0, 0.0, 6.0],
                [0.0, 1.0, 0.0, 2.0],
                [0.0, 0.0, 1.0, 3.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        );
        assert_matrix_approx(world[3], world[2]);
        assert_eq!(world, asset.node_world_transforms().expect("world again"));
        assert_eq!(
            parse_gltf_json(&text).expect("parse again"),
            asset,
            "node parsing must be deterministic"
        );
    }

    #[test]
    fn rejects_invalid_node_hierarchies_and_limits() {
        let doc = TestDoc::new();
        let bad_child = doc.finish(r#""nodes":[{"children":[1]}]"#);
        assert!(matches!(
            parse_gltf_json(&bad_child).expect_err("child range"),
            GltfError::InvalidGltf(_)
        ));
        let duplicate_parent = doc.finish(r#""nodes":[{"children":[2]},{"children":[2]},{}]"#);
        assert!(matches!(
            parse_gltf_json(&duplicate_parent).expect_err("duplicate parent"),
            GltfError::InvalidGltf(_)
        ));
        let cycle = doc.finish(r#""nodes":[{"children":[1]},{"children":[0]}]"#);
        assert!(matches!(
            parse_gltf_json(&cycle).expect_err("cycle"),
            GltfError::InvalidGltf(_)
        ));
        let scene_non_root =
            doc.finish(r#""nodes":[{"children":[1]},{}],"scenes":[{"nodes":[1]}]"#);
        assert!(matches!(
            parse_gltf_json(&scene_non_root).expect_err("scene non-root"),
            GltfError::InvalidGltf(_)
        ));
        let duplicate_scene_root = doc.finish(r#""nodes":[{}],"scenes":[{"nodes":[0,0]}]"#);
        assert!(matches!(
            parse_gltf_json(&duplicate_scene_root).expect_err("scene duplicate"),
            GltfError::InvalidGltf(_)
        ));
        let chain = doc.finish(r#""nodes":[{"children":[1]},{"children":[2]},{}]"#);
        let limits = GltfLimits {
            max_node_depth: 1,
            ..GltfLimits::default()
        };
        assert_eq!(
            parse_gltf_json_with_limits(&chain, &limits, None).expect_err("depth"),
            GltfError::LimitExceeded {
                what: "node depth",
                value: 2,
                limit: 1
            }
        );
        let limits = GltfLimits {
            max_nodes: 0,
            ..GltfLimits::default()
        };
        assert!(matches!(
            parse_gltf_json_with_limits(&chain, &limits, None).expect_err("node limit"),
            GltfError::LimitExceeded {
                what: "nodes",
                value: 3,
                limit: 0
            }
        ));
    }

    #[test]
    fn rejects_invalid_node_transforms_and_world_failures() {
        let doc = TestDoc::new();
        let both = doc.finish(
            r#""nodes":[{"matrix":[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1],"translation":[1,2,3]}]"#,
        );
        assert!(matches!(
            parse_gltf_json(&both).expect_err("matrix and TRS"),
            GltfError::InvalidGltf(_)
        ));
        let non_affine = doc.finish(r#""nodes":[{"matrix":[1,0,0,1,0,1,0,0,0,0,1,0,0,0,0,1]}]"#);
        assert!(matches!(
            parse_gltf_json(&non_affine).expect_err("non-affine"),
            GltfError::InvalidGltf(_)
        ));
        let degenerate_rotation = doc.finish(r#""nodes":[{"rotation":[0,0,0,0]}]"#);
        assert!(matches!(
            parse_gltf_json(&degenerate_rotation).expect_err("rotation"),
            GltfError::InvalidGltf(_)
        ));
        let overflow = doc.finish(r#""nodes":[{"translation":[1e39,0,0]}]"#);
        assert!(matches!(
            parse_gltf_json(&overflow).expect_err("overflow"),
            GltfError::NonFinite(_)
        ));
        let identity_node = parse_gltf_json(&doc.finish(r#""nodes":[{"translation":[1,2,3]}]"#))
            .expect("manual asset");
        assert_matrix_approx(
            identity_node
                .node_world_transforms()
                .expect("identity world")[0],
            [
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 2.0],
                [0.0, 0.0, 1.0, 3.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        );
        let mut non_finite_asset = identity_node.clone();
        if let Some(GltfNodeTransform::Trs { translation, .. }) =
            &mut non_finite_asset.nodes[0].transform
        {
            translation[0] = f32::NAN;
        }
        assert!(matches!(
            non_finite_asset.node_world_transforms(),
            Err(GltfError::NonFinite(_))
        ));
        let mut inconsistent = identity_node;
        inconsistent.nodes[0].children.push(0);
        assert!(matches!(
            inconsistent.node_world_transforms(),
            Err(GltfError::InvalidGltf(_))
        ));
    }

    #[test]
    fn imports_node_mesh_and_skin_links_and_round_trips() {
        let doc = TestDoc::new();
        let text = doc.finish(
            r#""nodes":[{"name":"rig","children":[1]},{"name":"mesh_node","mesh":0,"skin":0}],"skins":[{"name":"skin","joints":[0]}],"scenes":[{"name":"main","nodes":[0]}],"scene":0"#,
        );
        let asset = parse_gltf_json(&text).expect("node links");
        assert_eq!(asset.nodes[0].mesh, None);
        assert_eq!(asset.nodes[0].skin, None);
        assert_eq!(asset.nodes[1].mesh, Some(0));
        assert_eq!(asset.nodes[1].skin, Some(0));

        let exported = export_gltf_json(&asset).expect("export node links");
        let value = json::parse(&exported).expect("exported json");
        let nodes = value.get("nodes").and_then(Json::as_array).expect("nodes");
        assert!(nodes[0].get("mesh").is_none());
        assert!(nodes[0].get("skin").is_none());
        assert_eq!(nodes[1].get("mesh").and_then(Json::as_u64), Some(0));
        assert_eq!(nodes[1].get("skin").and_then(Json::as_u64), Some(0));
        assert_eq!(parse_gltf_json(&exported).expect("reparse"), asset);
        let glb = export_glb(&asset).expect("export glb");
        assert_eq!(
            load_gltf_bytes(&glb, Path::new(".")).expect("load glb"),
            asset
        );
    }

    #[test]
    fn rejects_invalid_node_mesh_and_skin_links() {
        let doc = TestDoc::new();
        let cases = [
            (r#""nodes":[{"mesh":1}]"#, "mesh range"),
            (
                r#""nodes":[{"skin":0}],"skins":[{"joints":[0]}]"#,
                "skin without mesh",
            ),
            (
                r#""nodes":[{"mesh":0,"skin":1}],"skins":[{"joints":[0]}]"#,
                "skin range",
            ),
            (r#""nodes":[{"mesh":0,"skin":0}]"#, "skin table missing"),
            (r#""nodes":[{"mesh":-1}]"#, "negative mesh"),
            (r#""nodes":[{"mesh":0,"skin":"zero"}]"#, "skin type"),
        ];
        for (extra, label) in cases {
            let text = doc.finish(extra);
            assert!(
                matches!(
                    parse_gltf_json(&text).expect_err(label),
                    GltfError::InvalidGltf(_)
                ),
                "case {label}"
            );
        }

        let base = sample_export_asset();
        let mut out_of_range_mesh = base.clone();
        out_of_range_mesh.nodes[0].mesh = Some(1);
        expect_export_json_error(&out_of_range_mesh, |error| {
            matches!(error, GltfError::InvalidGltf(_))
        });
        let mut out_of_range_skin = base.clone();
        out_of_range_skin.nodes[0].mesh = Some(0);
        out_of_range_skin.nodes[0].skin = Some(0);
        expect_export_json_error(&out_of_range_skin, |error| {
            matches!(error, GltfError::InvalidGltf(_))
        });
        let mut skin_without_mesh = base.clone();
        skin_without_mesh.nodes[0].mesh = None;
        skin_without_mesh.nodes[0].skin = Some(0);
        skin_without_mesh.skins.push(valid_export_skin());
        expect_export_json_error(&skin_without_mesh, |error| {
            matches!(error, GltfError::InvalidGltf(_))
        });
    }

    #[test]
    fn imports_multiple_scenes_and_round_trips() {
        let doc = TestDoc::new();
        let text = doc.finish(
            r#""nodes":[{"name":"a","children":[2]},{"name":"b"},{"name":"c"}],"scenes":[{"name":"First","nodes":[1,0]},{"name":"Second","nodes":[1]},{"nodes":[]}],"scene":1"#,
        );
        let asset = parse_gltf_json(&text).expect("multi scenes");
        assert_eq!(asset.scenes.len(), 3);
        assert_eq!(asset.scene_count, 3);
        assert_eq!(asset.default_scene, Some(1));
        assert_eq!(
            asset.scenes[0],
            GltfScene {
                name: Some("First".to_owned()),
                roots: vec![1, 0],
            }
        );
        assert_eq!(
            asset.scenes[1],
            GltfScene {
                name: Some("Second".to_owned()),
                roots: vec![1],
            }
        );
        assert_eq!(
            asset.scenes[2],
            GltfScene {
                name: None,
                roots: Vec::new(),
            }
        );

        let exported = export_gltf_json(&asset).expect("export multi scenes");
        let value = json::parse(&exported).expect("exported json");
        assert_eq!(value.get("scene").and_then(Json::as_u64), Some(1));
        let scenes = value
            .get("scenes")
            .and_then(Json::as_array)
            .expect("scenes");
        assert_eq!(scenes.len(), 3);
        assert_eq!(scenes[0].get("name").and_then(Json::as_str), Some("First"));
        assert_eq!(
            json_numbers(
                scenes[0]
                    .get("nodes")
                    .and_then(Json::as_array)
                    .expect("scene 0 nodes")
            ),
            vec![1.0, 0.0]
        );
        assert_eq!(scenes[1].get("name").and_then(Json::as_str), Some("Second"));
        assert_eq!(
            json_numbers(
                scenes[1]
                    .get("nodes")
                    .and_then(Json::as_array)
                    .expect("scene 1 nodes")
            ),
            vec![1.0]
        );
        assert!(scenes[2].get("name").is_none());
        assert!(scenes[2].get("nodes").is_none());

        let reparsed = parse_gltf_json(&exported).expect("reparse multi scenes");
        assert_eq!(reparsed, asset);
        assert_eq!(
            export_gltf_json(&reparsed).expect("re-export multi scenes"),
            exported
        );
        let glb = export_glb(&asset).expect("export multi scenes glb");
        assert_eq!(
            load_gltf_bytes(&glb, Path::new(".")).expect("load multi scenes glb"),
            asset
        );
    }

    #[test]
    fn omits_default_scene_property_when_none_and_keeps_legacy_scene() {
        let doc = TestDoc::new();
        let text = doc.finish(r#""nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}]"#);
        let asset = parse_gltf_json(&text).expect("no default scene");
        assert_eq!(asset.default_scene, None);
        let exported = export_gltf_json(&asset).expect("export no default scene");
        let value = json::parse(&exported).expect("exported json");
        assert!(value.get("scene").is_none());
        assert_eq!(parse_gltf_json(&exported).expect("reparse"), asset);

        let legacy = doc.finish(r#""nodes":[{"mesh":0}]"#);
        let legacy_asset = parse_gltf_json(&legacy).expect("legacy no scenes");
        assert!(legacy_asset.scenes.is_empty());
        assert_eq!(legacy_asset.scene_count, 0);
        let legacy_export = export_gltf_json(&legacy_asset).expect("legacy export");
        let legacy_value = json::parse(&legacy_export).expect("legacy json");
        assert_eq!(legacy_value.get("scene").and_then(Json::as_u64), Some(0));
        let legacy_scenes = legacy_value
            .get("scenes")
            .and_then(Json::as_array)
            .expect("legacy scenes");
        assert_eq!(legacy_scenes.len(), 1);
        assert_eq!(
            json_numbers(
                legacy_scenes[0]
                    .get("nodes")
                    .and_then(Json::as_array)
                    .expect("legacy roots")
            ),
            vec![0.0]
        );
        let legacy_reparsed = parse_gltf_json(&legacy_export).expect("legacy reparse");
        assert_eq!(legacy_reparsed.scene_count, 1);
        assert_eq!(legacy_reparsed.default_scene, Some(0));
        assert_eq!(
            legacy_reparsed.scenes,
            vec![GltfScene {
                name: None,
                roots: vec![0],
            }]
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)] // Large deterministic test scenario preserves ordered setup/rejection checks.
    fn rejects_invalid_scenes_and_enforces_scene_limits() {
        let doc = TestDoc::new();
        let cases = [
            (r#""nodes":[{}],"scenes":[{"nodes":[1]}]"#, "root range"),
            (
                r#""nodes":[{"children":[1]},{}],"scenes":[{"nodes":[1]}]"#,
                "non-root",
            ),
            (
                r#""nodes":[{}],"scenes":[{"nodes":[0,0]}]"#,
                "duplicate root",
            ),
            (r#""scenes":[{"nodes":[0]}]"#, "no nodes"),
            (r#""nodes":[{}],"scenes":[{"name":1}]"#, "name type"),
            (r#""nodes":[{}],"scenes":[{"nodes":0}]"#, "nodes type"),
            (r#""nodes":[{}],"scenes":[{}],"scene":1"#, "default range"),
            (r#""nodes":[{}],"scenes":[{}],"scene":-1"#, "default type"),
        ];
        for (extra, label) in cases {
            let text = doc.finish(extra);
            assert!(
                matches!(
                    parse_gltf_json(&text).expect_err(label),
                    GltfError::InvalidGltf(_)
                ),
                "case {label}"
            );
        }

        let long_name = "с".repeat(GltfLimits::default().max_string_bytes + 1);
        let too_long = doc.finish(&format!(
            r#""nodes":[{{}}],"scenes":[{{"name":"{long_name}"}}]"#
        ));
        assert!(matches!(
            parse_gltf_json(&too_long).expect_err("scene name limit"),
            GltfError::LimitExceeded {
                what: "scene name",
                ..
            }
        ));
        let two_scenes =
            doc.finish(r#""nodes":[{}],"scenes":[{"nodes":[0]},{"nodes":[0]}],"scene":0"#);
        let limits = GltfLimits {
            max_scenes: 1,
            ..GltfLimits::default()
        };
        assert_eq!(
            parse_gltf_json_with_limits(&two_scenes, &limits, None).expect_err("scene limit"),
            GltfError::LimitExceeded {
                what: "scenes",
                value: 2,
                limit: 1,
            }
        );
        let too_many_roots = doc.finish(r#""nodes":[{}],"scenes":[{"nodes":[0,0,0]}]"#);
        let limits = GltfLimits {
            max_nodes: 1,
            ..GltfLimits::default()
        };
        assert_eq!(
            parse_gltf_json_with_limits(&too_many_roots, &limits, None).expect_err("scene roots"),
            GltfError::LimitExceeded {
                what: "scene nodes",
                value: 3,
                limit: 1,
            }
        );

        let base = sample_export_asset();
        let mut root_out_of_range = base.clone();
        root_out_of_range.scenes[0].roots = vec![2];
        expect_export_json_error(&root_out_of_range, |error| {
            matches!(error, GltfError::InvalidGltf(_))
        });
        let mut duplicate_root = base.clone();
        duplicate_root.scenes[0].roots = vec![0, 0];
        expect_export_json_error(&duplicate_root, |error| {
            matches!(error, GltfError::InvalidGltf(_))
        });
        let mut non_root = base.clone();
        non_root.nodes = vec![
            GltfNode {
                children: vec![1],
                ..GltfNode::default()
            },
            GltfNode {
                parent: Some(0),
                mesh: Some(0),
                ..GltfNode::default()
            },
        ];
        non_root.scenes[0].roots = vec![1];
        expect_export_json_error(&non_root, |error| {
            matches!(error, GltfError::InvalidGltf(_))
        });
        let mut bad_default = base.clone();
        bad_default.scenes.push(GltfScene {
            name: None,
            roots: vec![0],
        });
        bad_default.default_scene = Some(2);
        expect_export_json_error(&bad_default, |error| {
            matches!(error, GltfError::InvalidGltf(_))
        });
        let mut long_scene_name = base.clone();
        long_scene_name.scenes[0].name = Some(long_name);
        expect_export_json_error(&long_scene_name, |error| {
            matches!(
                error,
                GltfError::LimitExceeded {
                    what: "scene name",
                    ..
                }
            )
        });
        let mut two = base.clone();
        two.scenes.push(GltfScene {
            name: Some("Second".to_owned()),
            roots: vec![0],
        });
        let limits = GltfLimits {
            max_scenes: 1,
            ..GltfLimits::default()
        };
        assert_eq!(
            export_gltf_json_with_limits(&two, &limits).expect_err("export scene limit"),
            GltfError::LimitExceeded {
                what: "scenes",
                value: 2,
                limit: 1,
            }
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)] // Large deterministic test scenario preserves ordered setup/rejection checks.
    fn imports_and_round_trips_cameras() {
        let doc = TestDoc::new();
        let text = doc.finish(
            r#""nodes":[{"name":"camera_node","camera":0},{"name":"mesh_camera","mesh":0,"camera":1},{"name":"ortho_camera","children":[3],"camera":2},{"name":"child"}],"cameras":[{"name":"Main","type":"perspective","perspective":{"yfov":0.8,"aspectRatio":1.5,"znear":0.1,"zfar":100.0}},{"type":"perspective","perspective":{"yfov":1.2,"znear":0.01}},{"name":"Top","type":"orthographic","orthographic":{"xmag":2.0,"ymag":1.5,"znear":0.0,"zfar":50.0}}],"scenes":[{"name":"main","nodes":[0,2]}],"scene":0"#,
        );
        let asset = parse_gltf_json(&text).expect("cameras");
        assert_eq!(asset.cameras.len(), 3);
        assert_eq!(asset.cameras[0].name.as_deref(), Some("Main"));
        match &asset.cameras[0].kind {
            GltfCameraKind::Perspective {
                yfov,
                aspect_ratio,
                znear,
                zfar,
            } => {
                assert!(approx(*yfov, 0.8));
                assert!(approx(aspect_ratio.expect("aspect"), 1.5));
                assert!(approx(*znear, 0.1));
                assert!(approx(zfar.expect("zfar"), 100.0));
            }
            other @ GltfCameraKind::Orthographic { .. } => {
                panic!("expected perspective, got {other:?}")
            }
        }
        assert_eq!(asset.cameras[1].name, None);
        match &asset.cameras[1].kind {
            GltfCameraKind::Perspective {
                yfov,
                aspect_ratio,
                znear,
                zfar,
            } => {
                assert!(approx(*yfov, 1.2));
                assert_eq!(*aspect_ratio, None);
                assert!(approx(*znear, 0.01));
                assert_eq!(*zfar, None);
            }
            other @ GltfCameraKind::Orthographic { .. } => {
                panic!("expected perspective, got {other:?}")
            }
        }
        assert_eq!(asset.cameras[2].name.as_deref(), Some("Top"));
        match &asset.cameras[2].kind {
            GltfCameraKind::Orthographic {
                xmag,
                ymag,
                znear,
                zfar,
            } => {
                assert!(approx(*xmag, 2.0));
                assert!(approx(*ymag, 1.5));
                assert_eq!(*znear, 0.0);
                assert!(approx(*zfar, 50.0));
            }
            other @ GltfCameraKind::Perspective { .. } => {
                panic!("expected orthographic, got {other:?}")
            }
        }
        assert_eq!(asset.nodes[0].camera, Some(0));
        assert_eq!(asset.nodes[0].mesh, None);
        assert_eq!(asset.nodes[1].camera, Some(1));
        assert_eq!(asset.nodes[1].mesh, Some(0));
        assert_eq!(asset.nodes[2].camera, Some(2));
        assert_eq!(asset.nodes[3].camera, None);
        let kind_alias: GltfCameraType = asset.cameras[0].kind.clone();
        assert!(matches!(kind_alias, GltfCameraKind::Perspective { .. }));

        let exported = export_gltf_json(&asset).expect("export cameras");
        assert_eq!(export_gltf_json(&asset).expect("again"), exported);
        let value = json::parse(&exported).expect("exported json");
        let cameras = value
            .get("cameras")
            .and_then(Json::as_array)
            .expect("cameras");
        assert_eq!(cameras.len(), 3);
        assert_eq!(cameras[0].get("name").and_then(Json::as_str), Some("Main"));
        assert_eq!(
            cameras[0].get("type").and_then(Json::as_str),
            Some("perspective")
        );
        let perspective = cameras[0].get("perspective").expect("camera 0 perspective");
        assert!(perspective.get("aspectRatio").is_some());
        assert!(perspective.get("zfar").is_some());
        assert!(matches!(
            perspective.get("znear"),
            Some(Json::Number(number)) if approx(*number as f32, 0.1)
        ));
        assert!(cameras[1].get("name").is_none());
        let perspective1 = cameras[1].get("perspective").expect("camera 1 perspective");
        assert!(perspective1.get("aspectRatio").is_none());
        assert!(perspective1.get("zfar").is_none());
        assert_eq!(
            cameras[2].get("type").and_then(Json::as_str),
            Some("orthographic")
        );
        let orthographic = cameras[2]
            .get("orthographic")
            .expect("camera 2 orthographic");
        assert!(matches!(
            orthographic.get("xmag"),
            Some(Json::Number(number)) if approx(*number as f32, 2.0)
        ));
        assert!(matches!(
            orthographic.get("znear"),
            Some(Json::Number(number)) if *number == 0.0
        ));
        let nodes = value.get("nodes").and_then(Json::as_array).expect("nodes");
        assert_eq!(nodes[0].get("camera").and_then(Json::as_u64), Some(0));
        assert!(nodes[0].get("mesh").is_none());
        assert_eq!(nodes[1].get("camera").and_then(Json::as_u64), Some(1));
        assert_eq!(nodes[1].get("mesh").and_then(Json::as_u64), Some(0));
        assert_eq!(nodes[2].get("camera").and_then(Json::as_u64), Some(2));
        assert!(nodes[3].get("camera").is_none());

        let reparsed = parse_gltf_json(&exported).expect("reparse cameras");
        assert_eq!(reparsed, asset);
        assert_eq!(export_gltf_json(&reparsed).expect("re-export"), exported);
        let glb = export_glb(&asset).expect("export glb cameras");
        assert_eq!(export_glb(&asset).expect("again glb"), glb);
        assert_eq!(
            load_gltf_bytes(&glb, Path::new(".")).expect("load glb cameras"),
            asset
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)] // Large deterministic test scenario preserves ordered setup/rejection checks.
    fn rejects_invalid_cameras() {
        let doc = TestDoc::new();
        let unknown_type =
            doc.finish(r#""cameras":[{"type":"fisheye","perspective":{"yfov":1.0,"znear":0.1}}]"#);
        assert_eq!(
            parse_gltf_json(&unknown_type).expect_err("unknown camera type"),
            GltfError::UnsupportedCameraType("fisheye".into())
        );

        let invalid_cases = [
            (
                r#""cameras":[{"perspective":{"yfov":1.0,"znear":0.1}}]"#,
                "missing type",
            ),
            (
                r#""cameras":[{"type":0,"perspective":{"yfov":1.0,"znear":0.1}}]"#,
                "type not string",
            ),
            (
                r#""cameras":[{"type":"perspective"}]"#,
                "missing perspective",
            ),
            (
                r#""cameras":[{"type":"orthographic"}]"#,
                "missing orthographic",
            ),
            (
                r#""cameras":[{"type":"perspective","perspective":{"yfov":1.0}}]"#,
                "missing znear",
            ),
            (
                r#""cameras":[{"type":"perspective","perspective":{"znear":0.1}}]"#,
                "missing yfov",
            ),
            (
                r#""cameras":[{"type":"orthographic","orthographic":{"xmag":1.0,"ymag":1.0,"znear":0.0,"zfar":1.0},"perspective":{"yfov":1.0,"znear":0.1}}]"#,
                "both projections",
            ),
            (
                r#""cameras":[{"type":"perspective","perspective":{"yfov":0.0,"znear":0.1}}]"#,
                "yfov zero",
            ),
            (
                r#""cameras":[{"type":"perspective","perspective":{"yfov":-0.5,"znear":0.1}}]"#,
                "yfov negative",
            ),
            (
                r#""cameras":[{"type":"perspective","perspective":{"yfov":3.2,"znear":0.1}}]"#,
                "yfov above PI",
            ),
            (
                r#""cameras":[{"type":"perspective","perspective":{"yfov":1.0,"znear":0.0}}]"#,
                "perspective znear zero",
            ),
            (
                r#""cameras":[{"type":"perspective","perspective":{"yfov":1.0,"znear":-0.1}}]"#,
                "perspective znear negative",
            ),
            (
                r#""cameras":[{"type":"perspective","perspective":{"yfov":1.0,"znear":0.1,"aspectRatio":0.0}}]"#,
                "aspect zero",
            ),
            (
                r#""cameras":[{"type":"perspective","perspective":{"yfov":1.0,"znear":0.1,"aspectRatio":-2.0}}]"#,
                "aspect negative",
            ),
            (
                r#""cameras":[{"type":"perspective","perspective":{"yfov":1.0,"znear":0.1,"zfar":0.1}}]"#,
                "zfar equals znear",
            ),
            (
                r#""cameras":[{"type":"perspective","perspective":{"yfov":1.0,"znear":0.1,"zfar":0.05}}]"#,
                "zfar below znear",
            ),
            (
                r#""cameras":[{"type":"perspective","perspective":{"yfov":"wide","znear":0.1}}]"#,
                "yfov not number",
            ),
            (
                r#""cameras":[{"type":"perspective","perspective":[]}]"#,
                "perspective not object",
            ),
            (
                r#""cameras":[{"type":"orthographic","orthographic":{"ymag":1.0,"znear":0.0,"zfar":1.0}}]"#,
                "missing xmag",
            ),
            (
                r#""cameras":[{"type":"orthographic","orthographic":{"xmag":1.0,"znear":0.0,"zfar":1.0}}]"#,
                "missing ymag",
            ),
            (
                r#""cameras":[{"type":"orthographic","orthographic":{"xmag":1.0,"ymag":1.0,"zfar":1.0}}]"#,
                "missing ortho znear",
            ),
            (
                r#""cameras":[{"type":"orthographic","orthographic":{"xmag":1.0,"ymag":1.0,"znear":0.0}}]"#,
                "missing zfar",
            ),
            (
                r#""cameras":[{"type":"orthographic","orthographic":{"xmag":0.0,"ymag":1.0,"znear":0.0,"zfar":1.0}}]"#,
                "xmag zero",
            ),
            (
                r#""cameras":[{"type":"orthographic","orthographic":{"xmag":1.0,"ymag":-1.0,"znear":0.0,"zfar":1.0}}]"#,
                "ymag negative",
            ),
            (
                r#""cameras":[{"type":"orthographic","orthographic":{"xmag":1.0,"ymag":1.0,"znear":-0.1,"zfar":1.0}}]"#,
                "ortho znear negative",
            ),
            (
                r#""cameras":[{"type":"orthographic","orthographic":{"xmag":1.0,"ymag":1.0,"znear":1.0,"zfar":1.0}}]"#,
                "ortho zfar equals znear",
            ),
            (
                r#""cameras":[{"type":"orthographic","orthographic":{"xmag":1.0,"ymag":1.0,"znear":1.0,"zfar":0.5}}]"#,
                "ortho zfar below znear",
            ),
            (
                r#""cameras":[{"name":1,"type":"perspective","perspective":{"yfov":1.0,"znear":0.1}}]"#,
                "name not string",
            ),
        ];
        for (extra, label) in invalid_cases {
            let text = doc.finish(extra);
            assert!(
                matches!(
                    parse_gltf_json(&text).expect_err(label),
                    GltfError::InvalidCamera(_)
                ),
                "case {label}"
            );
        }

        let non_finite_cases = [
            (
                r#""cameras":[{"type":"perspective","perspective":{"yfov":1e39,"znear":0.1}}]"#,
                "yfov overflow",
            ),
            (
                r#""cameras":[{"type":"perspective","perspective":{"yfov":1.0,"znear":1e39}}]"#,
                "znear overflow",
            ),
            (
                r#""cameras":[{"type":"orthographic","orthographic":{"xmag":1e39,"ymag":1.0,"znear":0.0,"zfar":1.0}}]"#,
                "xmag overflow",
            ),
        ];
        for (extra, label) in non_finite_cases {
            let text = doc.finish(extra);
            assert!(
                matches!(
                    parse_gltf_json(&text).expect_err(label),
                    GltfError::NonFinite(_)
                ),
                "case {label}"
            );
        }
        let json_overflow = doc.finish(
            r#""cameras":[{"type":"perspective","perspective":{"yfov":1e400,"znear":0.1}}]"#,
        );
        assert!(matches!(
            parse_gltf_json(&json_overflow).expect_err("json number overflow"),
            GltfError::Json(JsonError::NonFinite)
        ));

        let boundary = doc.finish(
            r#""cameras":[{"type":"perspective","perspective":{"yfov":3.1415927,"znear":1.0,"zfar":2.0}}]"#,
        );
        let boundary_asset = parse_gltf_json(&boundary).expect("yfov PI boundary");
        match &boundary_asset.cameras[0].kind {
            GltfCameraKind::Perspective { yfov, .. } => {
                assert!(approx(*yfov, std::f32::consts::PI));
            }
            other @ GltfCameraKind::Orthographic { .. } => {
                panic!("expected perspective, got {other:?}")
            }
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)] // Large deterministic test scenario preserves ordered setup/rejection checks.
    fn camera_limits_node_refs_and_export_validation() {
        let doc = TestDoc::new();
        let two_cameras = doc.finish(
            r#""cameras":[{"type":"perspective","perspective":{"yfov":1.0,"znear":0.1}},{"type":"orthographic","orthographic":{"xmag":1.0,"ymag":1.0,"znear":0.0,"zfar":1.0}}]"#,
        );
        let limits = GltfLimits {
            max_cameras: 1,
            ..GltfLimits::default()
        };
        assert_eq!(
            parse_gltf_json_with_limits(&two_cameras, &limits, None).expect_err("cameras limit"),
            GltfError::LimitExceeded {
                what: "cameras",
                value: 2,
                limit: 1
            }
        );
        let long_name = "к".repeat(GltfLimits::default().max_string_bytes + 1);
        let too_long_name = doc.finish(&format!(
            r#""cameras":[{{"name":"{long_name}","type":"perspective","perspective":{{"yfov":1.0,"znear":0.1}}}}]"#
        ));
        assert!(matches!(
            parse_gltf_json(&too_long_name).expect_err("camera name limit"),
            GltfError::LimitExceeded {
                what: "camera name",
                ..
            }
        ));
        assert!(matches!(
            parse_gltf_json(&doc.finish(r#""cameras":[1]"#)).expect_err("camera entry type"),
            GltfError::InvalidGltf(_)
        ));

        let valid_camera = r#"{"type":"perspective","perspective":{"yfov":1.0,"znear":0.1}}"#;
        let node_cases = [
            (
                format!(r#""cameras":[{valid_camera}],"nodes":[{{"camera":1}}]"#),
                "camera range",
            ),
            (
                r#""nodes":[{"camera":0}]"#.to_owned(),
                "camera table missing",
            ),
            (
                format!(r#""cameras":[{valid_camera}],"nodes":[{{"camera":-1}}]"#),
                "camera negative",
            ),
            (
                format!(r#""cameras":[{valid_camera}],"nodes":[{{"camera":"0"}}]"#),
                "camera type",
            ),
        ];
        for (extra, label) in node_cases {
            let text = doc.finish(&extra);
            assert!(
                matches!(
                    parse_gltf_json(&text).expect_err(label),
                    GltfError::InvalidGltf(_)
                ),
                "case {label}"
            );
        }

        let base = sample_export_asset();
        let mut one_camera = base.clone();
        one_camera.cameras.push(GltfCamera {
            name: None,
            kind: GltfCameraKind::Perspective {
                yfov: 1.0,
                aspect_ratio: None,
                znear: 0.1,
                zfar: None,
            },
        });
        let limits = GltfLimits {
            max_cameras: 0,
            ..GltfLimits::default()
        };
        assert_eq!(
            export_gltf_json_with_limits(&one_camera, &limits).expect_err("export camera limit"),
            GltfError::LimitExceeded {
                what: "cameras",
                value: 1,
                limit: 0
            }
        );
        let mut long_export_name = one_camera.clone();
        long_export_name.cameras[0].name =
            Some("к".repeat(GltfLimits::default().max_string_bytes + 1));
        expect_export_json_error(&long_export_name, |error| {
            matches!(
                error,
                GltfError::LimitExceeded {
                    what: "camera name",
                    ..
                }
            )
        });
        let mut node_camera_out_of_range = base.clone();
        node_camera_out_of_range.nodes[0].camera = Some(0);
        expect_export_json_error(&node_camera_out_of_range, |error| {
            matches!(error, GltfError::InvalidGltf(_))
        });

        let check_export = |camera: GltfCamera, check: fn(&GltfError) -> bool, label: &str| {
            let mut asset = base.clone();
            asset.cameras.push(camera);
            let error = export_gltf_json(&asset).expect_err(label);
            assert!(check(&error), "case {label}: {error:?}");
        };
        let perspective =
            |yfov: f32, aspect_ratio: Option<f32>, znear: f32, zfar: Option<f32>| GltfCamera {
                name: None,
                kind: GltfCameraKind::Perspective {
                    yfov,
                    aspect_ratio,
                    znear,
                    zfar,
                },
            };
        let orthographic = |xmag: f32, ymag: f32, znear: f32, zfar: f32| GltfCamera {
            name: None,
            kind: GltfCameraKind::Orthographic {
                xmag,
                ymag,
                znear,
                zfar,
            },
        };
        let is_invalid = |error: &GltfError| matches!(error, GltfError::InvalidCamera(_));
        let is_non_finite = |error: &GltfError| matches!(error, GltfError::NonFinite(_));
        check_export(
            perspective(f32::NAN, None, 0.1, None),
            is_non_finite,
            "yfov NaN",
        );
        check_export(
            perspective(f32::INFINITY, None, 0.1, None),
            is_non_finite,
            "yfov Inf",
        );
        check_export(perspective(0.0, None, 0.1, None), is_invalid, "yfov zero");
        check_export(
            perspective(std::f32::consts::PI + 0.1, None, 0.1, None),
            is_invalid,
            "yfov above PI",
        );
        check_export(perspective(1.0, None, 0.0, None), is_invalid, "znear zero");
        check_export(
            perspective(1.0, None, -1.0, None),
            is_invalid,
            "znear negative",
        );
        check_export(
            perspective(1.0, None, f32::NAN, None),
            is_non_finite,
            "znear NaN",
        );
        check_export(
            perspective(1.0, Some(0.0), 0.1, None),
            is_invalid,
            "aspect zero",
        );
        check_export(
            perspective(1.0, Some(-1.0), 0.1, None),
            is_invalid,
            "aspect negative",
        );
        check_export(
            perspective(1.0, Some(f32::NAN), 0.1, None),
            is_non_finite,
            "aspect NaN",
        );
        check_export(
            perspective(1.0, None, 0.1, Some(0.1)),
            is_invalid,
            "zfar equals znear",
        );
        check_export(
            perspective(1.0, None, 0.1, Some(0.05)),
            is_invalid,
            "zfar below znear",
        );
        check_export(
            perspective(1.0, None, 0.1, Some(f32::NAN)),
            is_non_finite,
            "zfar NaN",
        );
        check_export(orthographic(0.0, 1.0, 0.0, 1.0), is_invalid, "xmag zero");
        check_export(
            orthographic(f32::NAN, 1.0, 0.0, 1.0),
            is_non_finite,
            "xmag NaN",
        );
        check_export(
            orthographic(1.0, -1.0, 0.0, 1.0),
            is_invalid,
            "ymag negative",
        );
        check_export(
            orthographic(1.0, f32::INFINITY, 0.0, 1.0),
            is_non_finite,
            "ymag Inf",
        );
        check_export(
            orthographic(1.0, 1.0, -0.01, 1.0),
            is_invalid,
            "ortho znear negative",
        );
        check_export(
            orthographic(1.0, 1.0, f32::NAN, 1.0),
            is_non_finite,
            "ortho znear NaN",
        );
        check_export(
            orthographic(1.0, 1.0, 1.0, 1.0),
            is_invalid,
            "ortho zfar equals znear",
        );
        check_export(
            orthographic(1.0, 1.0, 1.0, f32::NAN),
            is_non_finite,
            "ortho zfar NaN",
        );

        let mut bad_glb = base.clone();
        bad_glb.cameras.push(perspective(f32::NAN, None, 0.1, None));
        assert!(matches!(export_glb(&bad_glb), Err(GltfError::NonFinite(_))));
    }

    #[test]
    fn absence_of_cameras_keeps_prior_document_shape() {
        let original = sample_export_asset();
        assert!(original.cameras.is_empty());
        assert!(original.nodes.iter().all(|node| node.camera.is_none()));
        let text = export_gltf_json(&original).expect("export without cameras");
        let value = json::parse(&text).expect("json");
        assert!(value.get("cameras").is_none());
        let nodes = value.get("nodes").and_then(Json::as_array).expect("nodes");
        assert!(nodes.iter().all(|node| node.get("camera").is_none()));
        assert_eq!(parse_gltf_json(&text).expect("reparse"), original);
    }

    #[test]
    fn imports_skins_with_inverse_bind_matrices_and_identities() {
        let mut doc = TestDoc::new();
        let mut matrices = Vec::new();
        matrices.extend_from_slice(&[
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 10.0, 20.0, 30.0, 1.0,
        ]);
        matrices.extend_from_slice(&[
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ]);
        let ibm = doc.add_f32_accessor("MAT4", &matrices);
        let text = doc.finish(&format!(
            r#""nodes":[{{"name":"root"}},{{"name":"joint"}}],"skins":[{{"name":"Skin","joints":[0,1],"skeleton":0,"inverseBindMatrices":{ibm}}},{{"joints":[1]}}]"#
        ));
        let asset = parse_gltf_json(&text).expect("skins");
        assert_eq!(asset.skins.len(), 2);
        let skin = &asset.skins[0];
        assert_eq!(skin.name, "Skin");
        assert_eq!(skin.joints, vec![0, 1]);
        assert_eq!(skin.skeleton, Some(0));
        assert_eq!(
            skin.joint_names(&asset).expect("joint names"),
            vec!["root", "joint"]
        );
        assert_eq!(skin.inverse_bind_matrices.len(), 2);
        assert_matrix_approx(
            skin.inverse_bind_matrices[0],
            [
                [1.0, 0.0, 0.0, 10.0],
                [0.0, 1.0, 0.0, 20.0],
                [0.0, 0.0, 1.0, 30.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        );
        assert_matrix_approx(skin.inverse_bind_matrices[1], identity_matrix4());
        assert_eq!(
            asset.skins[1].inverse_bind_matrices,
            vec![identity_matrix4()]
        );
        assert_eq!(parse_gltf_json(&text).expect("again"), asset);
    }

    #[test]
    fn rejects_invalid_skins_and_enforces_limits() {
        let mut doc = TestDoc::new();
        let identities = doc.add_f32_accessor("MAT4", &[0.0; 16]);
        let vec3 = doc.add_f32_accessor("VEC3", &[0.0; 3]);
        let nan_matrix = doc.add_f32_accessor("MAT4", &[f32::NAN; 16]);
        let nodes = r#""nodes":[{"name":"a"},{"name":"b"}]"#;
        let cases = [
            (
                doc.finish(&format!(r#"{nodes},"skins":[{{"joints":[2]}}]"#)),
                "joint range",
            ),
            (
                doc.finish(&format!(r#"{nodes},"skins":[{{"joints":[]}}]"#)),
                "empty joints",
            ),
            (
                doc.finish(&format!(r#"{nodes},"skins":[{{"joints":[0,0]}}]"#)),
                "duplicate joints",
            ),
            (
                doc.finish(&format!(r#"{nodes},"skins":[{{}}]"#)),
                "missing joints",
            ),
            (
                doc.finish(&format!(
                    r#"{nodes},"skins":[{{"joints":[0],"skeleton":2}}]"#
                )),
                "skeleton range",
            ),
            (
                doc.finish(&format!(
                    r#"{nodes},"skins":[{{"joints":[0,1],"inverseBindMatrices":{identities}}}]"#
                )),
                "ibm count",
            ),
            (
                doc.finish(&format!(
                    r#"{nodes},"skins":[{{"joints":[0],"inverseBindMatrices":{vec3}}}]"#
                )),
                "ibm shape",
            ),
        ];
        for (text, label) in cases {
            let error = parse_gltf_json(&text).expect_err(label);
            assert!(
                matches!(error, GltfError::InvalidSkin(_)),
                "{label}: unexpected {error:?}"
            );
        }
        let nan_text = doc.finish(&format!(
            r#"{nodes},"skins":[{{"joints":[0],"inverseBindMatrices":{nan_matrix}}}]"#
        ));
        assert!(matches!(
            parse_gltf_json(&nan_text).expect_err("non-finite ibm"),
            GltfError::NonFinite(_)
        ));
        let two_joints = doc.finish(&format!(r#"{nodes},"skins":[{{"joints":[0,1]}}]"#));
        let limits = GltfLimits {
            max_skin_joints: 1,
            ..GltfLimits::default()
        };
        assert!(matches!(
            parse_gltf_json_with_limits(&two_joints, &limits, None).expect_err("skin joints"),
            GltfError::LimitExceeded {
                what: "skin joints",
                value: 2,
                limit: 1
            }
        ));
        let limits = GltfLimits {
            max_skins: 0,
            ..GltfLimits::default()
        };
        assert!(matches!(
            parse_gltf_json_with_limits(&two_joints, &limits, None).expect_err("skins limit"),
            GltfError::LimitExceeded {
                what: "skins",
                value: 1,
                limit: 0
            }
        ));
    }

    #[test]
    fn imports_animation_channels_and_interpolation_modes() {
        let mut doc = TestDoc::new();
        let times = doc.add_f32_accessor("SCALAR", &[0.0, 1.0]);
        let translation = doc.add_f32_accessor("VEC3", &[0.0, 0.0, 0.0, 1.0, 2.0, 3.0]);
        let rotation = doc.add_f32_accessor(
            "VEC4",
            &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.707_106_77, 0.707_106_77],
        );
        let scale = doc.add_f32_accessor("VEC3", &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0]);
        let cubic_times = doc.add_f32_accessor("SCALAR", &[0.0, 2.0]);
        let cubic_rotation = doc.add_f32_accessor("VEC4", &[0.0; 2 * 3 * 4]);
        let text = doc.finish(&format!(
            r#""nodes":[{{"name":"a"}},{{"name":"b"}}],"animations":[{{"name":"Walk","samplers":[{{"input":{times},"output":{translation}}},{{"input":{times},"output":{rotation}}},{{"input":{times},"output":{scale},"interpolation":"STEP"}},{{"input":{cubic_times},"output":{cubic_rotation},"interpolation":"CUBICSPLINE"}}],"channels":[{{"sampler":0,"target":{{"node":0,"path":"translation"}}}},{{"sampler":1,"target":{{"node":0,"path":"rotation"}}}},{{"sampler":2,"target":{{"node":1,"path":"scale"}}}},{{"sampler":3,"target":{{"node":1,"path":"rotation"}}}}]}}]"#
        ));
        let asset = parse_gltf_json(&text).expect("animations");
        assert_eq!(asset.animations.len(), 1);
        let animation = &asset.animations[0];
        assert_eq!(animation.name, "Walk");
        assert_eq!(animation.channels.len(), 4);
        let channel = &animation.channels[0];
        assert_eq!(channel.target_node, 0);
        assert_eq!(channel.path, GltfAnimationPath::Translation);
        assert_eq!(channel.interpolation, GltfInterpolation::Linear);
        assert_eq!(channel.times, vec![0.0, 1.0]);
        approx_slice(&channel.values, &[0.0, 0.0, 0.0, 1.0, 2.0, 3.0]);
        let channel = &animation.channels[1];
        assert_eq!(channel.path, GltfAnimationPath::Rotation);
        assert_eq!(channel.interpolation, GltfInterpolation::Linear);
        assert_eq!(channel.values.len(), 8);
        let channel = &animation.channels[2];
        assert_eq!(channel.target_node, 1);
        assert_eq!(channel.path, GltfAnimationPath::Scale);
        assert_eq!(channel.interpolation, GltfInterpolation::Step);
        let channel = &animation.channels[3];
        assert_eq!(channel.path, GltfAnimationPath::Rotation);
        assert_eq!(channel.interpolation, GltfInterpolation::CubicSpline);
        assert_eq!(channel.times, vec![0.0, 2.0]);
        assert_eq!(channel.values.len(), 24);
        assert_eq!(parse_gltf_json(&text).expect("again"), asset);
    }

    fn test_sampler_json(input: usize, output: usize) -> String {
        format!(r#"{{"input":{input},"output":{output}}}"#)
    }

    fn test_channel_json(sampler_index: usize, node: usize, path: &str) -> String {
        format!(r#"{{"sampler":{sampler_index},"target":{{"node":{node},"path":"{path}"}}}}"#)
    }

    fn test_animation_doc(samplers: &str, channels: &str) -> String {
        format!(
            r#""nodes":[{{"name":"n"}}],"animations":[{{"samplers":[{samplers}],"channels":[{channels}]}}]"#
        )
    }

    #[test]
    fn rejects_invalid_animation_samplers() {
        let mut doc = TestDoc::new();
        let times = doc.add_f32_accessor("SCALAR", &[0.0, 1.0]);
        let equal_times = doc.add_f32_accessor("SCALAR", &[0.0, 0.0]);
        let negative_times = doc.add_f32_accessor("SCALAR", &[-1.0, 0.0]);
        let nan_times = doc.add_f32_accessor("SCALAR", &[f32::NAN, 1.0]);
        let vec3 = doc.add_f32_accessor("VEC3", &[0.0; 6]);
        let vec3_short = doc.add_f32_accessor("VEC3", &[0.0; 3]);
        let valid_channel = test_channel_json(0, 0, "translation");
        let unknown = format!(r#"{{"input":{times},"output":{vec3},"interpolation":"QUADRATIC"}}"#);
        assert_eq!(
            parse_gltf_json(&doc.finish(&test_animation_doc(&unknown, &valid_channel)))
                .expect_err("interpolation"),
            GltfError::UnsupportedAnimationInterpolation("QUADRATIC".into())
        );
        let bad_cases = [
            (
                test_sampler_json(vec3, vec3),
                GltfError::InvalidAnimation(String::new()),
            ),
            (
                test_sampler_json(equal_times, vec3),
                GltfError::InvalidAnimation(String::new()),
            ),
        ];
        for (sampler, expected) in bad_cases {
            let error = parse_gltf_json(&doc.finish(&test_animation_doc(&sampler, &valid_channel)))
                .expect_err("bad input");
            assert_eq!(
                std::mem::discriminant(&error),
                std::mem::discriminant(&expected)
            );
        }
        let negative = test_sampler_json(negative_times, vec3);
        assert!(matches!(
            parse_gltf_json(&doc.finish(&test_animation_doc(&negative, &valid_channel)))
                .expect_err("negative times"),
            GltfError::InvalidAnimation(_)
        ));
        let nan_input = test_sampler_json(nan_times, vec3);
        assert!(matches!(
            parse_gltf_json(&doc.finish(&test_animation_doc(&nan_input, &valid_channel)))
                .expect_err("nan times"),
            GltfError::NonFinite(_)
        ));
        let short_output = test_sampler_json(times, vec3_short);
        assert!(matches!(
            parse_gltf_json(&doc.finish(&test_animation_doc(&short_output, &valid_channel)))
                .expect_err("output count"),
            GltfError::InvalidAnimation(_)
        ));
        let wrong_shape_sampler = test_sampler_json(times, vec3);
        let rotation_channel = test_channel_json(0, 0, "rotation");
        assert!(matches!(
            parse_gltf_json(
                &doc.finish(&test_animation_doc(&wrong_shape_sampler, &rotation_channel))
            )
            .expect_err("shape mismatch"),
            GltfError::InvalidAnimation(_)
        ));
    }

    #[test]
    fn rejects_invalid_animation_channels_and_enforces_limits() {
        let mut doc = TestDoc::new();
        let times = doc.add_f32_accessor("SCALAR", &[0.0, 1.0]);
        let vec3 = doc.add_f32_accessor("VEC3", &[0.0; 6]);
        let valid_sampler = test_sampler_json(times, vec3);
        let valid_channel = test_channel_json(0, 0, "translation");
        let bad_sampler_index = test_channel_json(5, 0, "translation");
        assert!(matches!(
            parse_gltf_json(&doc.finish(&test_animation_doc(&valid_sampler, &bad_sampler_index)))
                .expect_err("sampler index"),
            GltfError::InvalidAnimation(_)
        ));
        let bad_node = test_channel_json(0, 3, "translation");
        assert!(matches!(
            parse_gltf_json(&doc.finish(&test_animation_doc(&valid_sampler, &bad_node)))
                .expect_err("node index"),
            GltfError::InvalidAnimation(_)
        ));
        let bad_path = test_channel_json(0, 0, "weights");
        assert!(matches!(
            parse_gltf_json(&doc.finish(&test_animation_doc(&valid_sampler, &bad_path)))
                .expect_err("path"),
            GltfError::InvalidAnimation(_)
        ));
        let duplicate_channels = format!("{valid_channel},{valid_channel}");
        assert!(matches!(
            parse_gltf_json(&doc.finish(&test_animation_doc(&valid_sampler, &duplicate_channels)))
                .expect_err("duplicate channel"),
            GltfError::InvalidAnimation(_)
        ));
        assert!(matches!(
            parse_gltf_json(&doc.finish(&test_animation_doc(&valid_sampler, "")))
                .expect_err("empty channels"),
            GltfError::InvalidAnimation(_)
        ));
        assert!(matches!(
            parse_gltf_json(&doc.finish(&test_animation_doc("", &valid_channel)))
                .expect_err("empty samplers"),
            GltfError::InvalidAnimation(_)
        ));
        let valid_doc = doc.finish(&test_animation_doc(&valid_sampler, &valid_channel));
        let limits = GltfLimits {
            max_animations: 0,
            ..GltfLimits::default()
        };
        assert!(matches!(
            parse_gltf_json_with_limits(&valid_doc, &limits, None).expect_err("animations limit"),
            GltfError::LimitExceeded {
                what: "animations",
                value: 1,
                limit: 0
            }
        ));
        let limits = GltfLimits {
            max_animation_samplers: 0,
            ..GltfLimits::default()
        };
        assert!(matches!(
            parse_gltf_json_with_limits(&valid_doc, &limits, None).expect_err("samplers limit"),
            GltfError::LimitExceeded {
                what: "animation samplers",
                value: 1,
                limit: 0
            }
        ));
        let limits = GltfLimits {
            max_animation_channels: 0,
            ..GltfLimits::default()
        };
        assert!(matches!(
            parse_gltf_json_with_limits(&valid_doc, &limits, None).expect_err("channels limit"),
            GltfError::LimitExceeded {
                what: "animation channels",
                value: 1,
                limit: 0
            }
        ));
        let limits = GltfLimits {
            max_animation_keyframes: 1,
            ..GltfLimits::default()
        };
        assert!(matches!(
            parse_gltf_json_with_limits(&valid_doc, &limits, None).expect_err("keyframes limit"),
            GltfError::LimitExceeded {
                what: "animation keyframes",
                value: 2,
                limit: 1
            }
        ));
        let limits = GltfLimits {
            max_animation_values: 5,
            ..GltfLimits::default()
        };
        assert!(matches!(
            parse_gltf_json_with_limits(&valid_doc, &limits, None).expect_err("values limit"),
            GltfError::LimitExceeded {
                what: "animation values",
                value: 6,
                limit: 5
            }
        ));
    }

    fn test_skeleton() -> SkeletonAsset {
        use crate::skeleton::{JointLimits, RestJoint};
        SkeletonAsset::from_rest_pose(vec![
            RestJoint {
                name: "root".into(),
                parent: None,
                rest_local: Motor::identity(),
                deform: true,
                socket: false,
                limits: JointLimits::default(),
            },
            RestJoint {
                name: "child".into(),
                parent: Some(0),
                rest_local: Motor::identity(),
                deform: true,
                socket: false,
                limits: JointLimits::default(),
            },
        ])
        .expect("skeleton")
    }

    #[test]
    fn to_clip_converts_translation_rotation_and_step_tracks() {
        let mut doc = TestDoc::new();
        let translation_times = doc.add_f32_accessor("SCALAR", &[0.0, 1.0]);
        let translation_values = doc.add_f32_accessor("VEC3", &[0.0, 0.0, 0.0, 1.0, 2.0, 3.0]);
        let rotation_times = doc.add_f32_accessor("SCALAR", &[0.0, 2.0]);
        let rotation_values = doc.add_f32_accessor(
            "VEC4",
            &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.707_106_77, 0.707_106_77],
        );
        let step_values = doc.add_f32_accessor("VEC3", &[0.0, 0.0, 0.0, 4.0, 5.0, 6.0]);
        let text = doc.finish(&format!(
            r#""nodes":[{{"name":"root"}},{{"name":"child"}}],"animations":[{{"name":"Move","samplers":[{{"input":{translation_times},"output":{translation_values}}},{{"input":{rotation_times},"output":{rotation_values}}},{{"input":{translation_times},"output":{step_values},"interpolation":"STEP"}}],"channels":[{{"sampler":0,"target":{{"node":0,"path":"translation"}}}},{{"sampler":1,"target":{{"node":0,"path":"rotation"}}}},{{"sampler":2,"target":{{"node":1,"path":"translation"}}}}]}}]"#
        ));
        let asset = parse_gltf_json(&text).expect("animation asset");
        let skeleton = test_skeleton();
        let mapping = [Some(0), Some(1)];
        let clip = asset.animations[0]
            .to_clip("MoveClip", &mapping, Some(&skeleton))
            .expect("clip");
        assert_eq!(clip.name(), "MoveClip");
        assert!(approx(clip.duration() as f32, 2.0));
        assert_eq!(clip.tracks().len(), 2);
        let (joint, keys) = match &clip.tracks()[0] {
            Track::Motor { joint, keys } => (*joint, keys),
            Track::Scalar { .. } => panic!("expected motor track, got scalar"),
        };
        assert_eq!(joint, 0);
        assert_eq!(keys.len(), 3);
        assert_eq!(keys[0].time, 0.0);
        assert_eq!(keys[1].time, 1.0);
        assert_eq!(keys[2].time, 2.0);
        for key in keys {
            assert_eq!(key.interpolation, Interpolation::Slerp);
        }
        assert_vec3_approx(keys[0].value.apply_point([0.0; 3]).expect("p0"), [0.0; 3]);
        let quaternion = keys[0].value.to_quaternion().expect("q0");
        assert!(approx(quaternion.w, 1.0));
        assert_vec3_approx(
            keys[1].value.apply_point([0.0; 3]).expect("p1"),
            [1.0, 2.0, 3.0],
        );
        let quaternion = keys[1].value.to_quaternion().expect("q1");
        assert!(approx(quaternion.z, 0.382_683_43));
        assert!(approx(quaternion.w, 0.923_879_5));
        assert_vec3_approx(
            keys[2].value.apply_point([0.0; 3]).expect("p2"),
            [1.0, 2.0, 3.0],
        );
        let quaternion = keys[2].value.to_quaternion().expect("q2");
        assert!(approx(quaternion.z, 0.707_106_77));
        assert!(approx(quaternion.w, 0.707_106_77));
        let (joint, keys) = match &clip.tracks()[1] {
            Track::Motor { joint, keys } => (*joint, keys),
            Track::Scalar { .. } => panic!("expected motor track, got scalar"),
        };
        assert_eq!(joint, 1);
        assert_eq!(keys.len(), 2);
        for key in keys {
            assert_eq!(key.interpolation, Interpolation::Step);
        }
        assert_vec3_approx(keys[0].value.apply_point([0.0; 3]).expect("p0"), [0.0; 3]);
        assert_vec3_approx(
            keys[1].value.apply_point([0.0; 3]).expect("p1"),
            [4.0, 5.0, 6.0],
        );
        assert_eq!(
            clip,
            asset.animations[0]
                .to_clip("MoveClip", &mapping, Some(&skeleton))
                .expect("clip again")
        );
    }

    fn test_clip_channel(
        target_node: usize,
        path: GltfAnimationPath,
        interpolation: GltfInterpolation,
        times: Vec<f32>,
        values: Vec<f32>,
    ) -> GltfAnimationChannel {
        GltfAnimationChannel {
            target_node,
            path,
            interpolation,
            times,
            values,
        }
    }

    #[test]
    fn to_clip_reports_mapping_and_validation_errors() {
        let translation = test_clip_channel(
            0,
            GltfAnimationPath::Translation,
            GltfInterpolation::Linear,
            vec![0.0, 1.0],
            vec![0.0, 0.0, 0.0, 1.0, 2.0, 3.0],
        );
        let animation = GltfAnimation {
            name: "A".into(),
            channels: vec![translation.clone()],
        };
        assert_eq!(
            animation.to_clip("Clip", &[], None).expect_err("map range"),
            GltfError::JointMapOutOfRange { node: 0, len: 0 }
        );
        assert_eq!(
            animation
                .to_clip("Clip", &[None], None)
                .expect_err("missing mapping"),
            GltfError::MissingJointMapping(0)
        );
        let skeleton = test_skeleton();
        assert_eq!(
            animation
                .to_clip("Clip", &[Some(2)], Some(&skeleton))
                .expect_err("joint range"),
            GltfError::InvalidJointMapping {
                node: 0,
                joint: 2,
                joints: 2
            }
        );
        assert!(matches!(
            animation.to_clip("", &[Some(0)], Some(&skeleton)),
            Err(GltfError::AnimationConversion(_))
        ));
        let duplicate_joint = GltfAnimation {
            name: "D".into(),
            channels: vec![
                translation.clone(),
                GltfAnimationChannel {
                    target_node: 1,
                    ..translation.clone()
                },
            ],
        };
        assert!(matches!(
            duplicate_joint.to_clip("Clip", &[Some(0), Some(0)], None),
            Err(GltfError::AnimationConversion(_))
        ));
    }

    #[test]
    fn to_clip_rejects_malformed_channel_data() {
        let zero_duration = GltfAnimation {
            name: "Z".into(),
            channels: vec![test_clip_channel(
                0,
                GltfAnimationPath::Translation,
                GltfInterpolation::Linear,
                vec![0.0],
                vec![0.0, 0.0, 0.0],
            )],
        };
        assert!(matches!(
            zero_duration.to_clip("Clip", &[Some(0)], None),
            Err(GltfError::AnimationConversion(_))
        ));
        let bad_length = GltfAnimation {
            name: "B".into(),
            channels: vec![test_clip_channel(
                0,
                GltfAnimationPath::Translation,
                GltfInterpolation::Linear,
                vec![0.0, 1.0],
                vec![0.0, 0.0, 0.0],
            )],
        };
        assert!(matches!(
            bad_length.to_clip("Clip", &[Some(0)], None),
            Err(GltfError::InvalidAnimation(_))
        ));
        let non_finite = GltfAnimation {
            name: "N".into(),
            channels: vec![test_clip_channel(
                0,
                GltfAnimationPath::Translation,
                GltfInterpolation::Linear,
                vec![0.0, 1.0],
                vec![f32::NAN, 0.0, 0.0, 1.0, 2.0, 3.0],
            )],
        };
        assert!(matches!(
            non_finite.to_clip("Clip", &[Some(0)], None),
            Err(GltfError::NonFinite(_))
        ));
        let non_increasing = GltfAnimation {
            name: "T".into(),
            channels: vec![test_clip_channel(
                0,
                GltfAnimationPath::Translation,
                GltfInterpolation::Linear,
                vec![1.0, 1.0],
                vec![0.0, 0.0, 0.0, 1.0, 2.0, 3.0],
            )],
        };
        assert!(matches!(
            non_increasing.to_clip("Clip", &[Some(0)], None),
            Err(GltfError::InvalidAnimation(_))
        ));
    }

    #[test]
    fn to_clip_rejects_unsupported_channels_and_bad_rotations() {
        let translation = test_clip_channel(
            0,
            GltfAnimationPath::Translation,
            GltfInterpolation::Linear,
            vec![0.0, 1.0],
            vec![0.0, 0.0, 0.0, 1.0, 2.0, 3.0],
        );
        let scale = GltfAnimation {
            name: "S".into(),
            channels: vec![test_clip_channel(
                0,
                GltfAnimationPath::Scale,
                GltfInterpolation::Linear,
                vec![0.0, 1.0],
                vec![1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
            )],
        };
        assert!(matches!(
            scale.to_clip("Clip", &[Some(0)], None),
            Err(GltfError::UnsupportedAnimation(_))
        ));
        let cubic = GltfAnimation {
            name: "C".into(),
            channels: vec![test_clip_channel(
                0,
                GltfAnimationPath::Rotation,
                GltfInterpolation::CubicSpline,
                vec![0.0, 1.0],
                vec![0.0; 24],
            )],
        };
        let clip = cubic
            .to_clip("Clip", &[Some(0)], None)
            .expect("zero-norm cubic rotation falls back to identity");
        let (joint, keys) = match &clip.tracks()[0] {
            Track::Motor { joint, keys } => (*joint, keys),
            Track::Scalar { .. } => panic!("expected motor track, got scalar"),
        };
        assert_eq!(joint, 0);
        assert_eq!(keys.len(), 1 + CUBIC_SPLINE_SUBDIVISIONS);
        for key in keys {
            let quaternion = key.value.to_quaternion().expect("identity quaternion");
            assert!(approx(quaternion.w, 1.0));
            assert!(approx(quaternion.x, 0.0));
            assert!(approx(quaternion.y, 0.0));
            assert!(approx(quaternion.z, 0.0));
            assert_eq!(key.interpolation, Interpolation::Slerp);
        }
        let mixed = GltfAnimation {
            name: "M".into(),
            channels: vec![
                translation,
                test_clip_channel(
                    0,
                    GltfAnimationPath::Rotation,
                    GltfInterpolation::Step,
                    vec![0.0, 1.0],
                    vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                ),
            ],
        };
        assert!(matches!(
            mixed.to_clip("Clip", &[Some(0)], None),
            Err(GltfError::UnsupportedAnimation(_))
        ));
        let degenerate_rotation = GltfAnimation {
            name: "Q".into(),
            channels: vec![test_clip_channel(
                0,
                GltfAnimationPath::Rotation,
                GltfInterpolation::Linear,
                vec![0.0, 1.0],
                vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            )],
        };
        assert!(matches!(
            degenerate_rotation.to_clip("Clip", &[Some(0)], None),
            Err(GltfError::AnimationConversion(_))
        ));
    }

    fn expect_export_json_error(asset: &GltfAsset, check: fn(&GltfError) -> bool) {
        let error = export_gltf_json(asset).expect_err("expected export error");
        assert!(check(&error), "unexpected export error: {error:?}");
    }

    fn animated_export_fixture() -> GltfAsset {
        let mut doc = TestDoc::new();
        let linear_times = doc.add_f32_accessor("SCALAR", &[0.0, 1.0]);
        let linear_translation = doc.add_f32_accessor("VEC3", &[0.0, 0.0, 0.0, 1.0, 2.0, 3.0]);
        let rotation_times = doc.add_f32_accessor("SCALAR", &[0.0, 2.0]);
        let linear_rotation = doc.add_f32_accessor(
            "VEC4",
            &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.707_106_77, 0.707_106_77],
        );
        let step_scale = doc.add_f32_accessor("VEC3", &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0]);
        let cubic_times = doc.add_f32_accessor("SCALAR", &[0.0, 1.0]);
        let cubic_translation = doc.add_f32_accessor(
            "VEC3",
            &[
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 0.0,
                0.0, 0.0,
            ],
        );
        let cubic_rotation = doc.add_f32_accessor(
            "VEC4",
            &[
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.2,
                0.979_795_96,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
        );
        let mut inverse_bind = Vec::new();
        inverse_bind.extend_from_slice(&[
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 5.0, 6.0, 7.0, 1.0,
        ]);
        inverse_bind.extend_from_slice(&[
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ]);
        let inverse_bind = doc.add_f32_accessor("MAT4", &inverse_bind);
        let text = doc.finish(&format!(
            r#""nodes":[{{"name":"root","translation":[1,2,3],"rotation":[0,0,0.70710677,0.70710677],"scale":[1,1,1],"children":[1,2]}},{{"name":"joint","translation":[0,0,1]}},{{"name":"matrix","matrix":[1,0,0,0,0,1,0,0,0,0,1,0,5,6,7,1]}}],"scenes":[{{"nodes":[0]}}],"scene":0,"skins":[{{"name":"Skin","joints":[0,1],"skeleton":0,"inverseBindMatrices":{inverse_bind}}},{{"joints":[2]}}],"animations":[{{"name":"Move","samplers":[{{"input":{linear_times},"output":{linear_translation}}},{{"input":{rotation_times},"output":{linear_rotation}}},{{"input":{linear_times},"output":{step_scale},"interpolation":"STEP"}},{{"input":{cubic_times},"output":{cubic_translation},"interpolation":"CUBICSPLINE"}},{{"input":{cubic_times},"output":{cubic_rotation},"interpolation":"CUBICSPLINE"}}],"channels":[{{"sampler":0,"target":{{"node":1,"path":"translation"}}}},{{"sampler":1,"target":{{"node":1,"path":"rotation"}}}},{{"sampler":2,"target":{{"node":2,"path":"scale"}}}},{{"sampler":3,"target":{{"node":2,"path":"translation"}}}},{{"sampler":4,"target":{{"node":0,"path":"rotation"}}}}]}}]"#
        ));
        let asset = parse_gltf_json(&text).expect("animated asset");
        assert_eq!(asset.nodes.len(), 3);
        assert_eq!(asset.skins.len(), 2);
        assert_eq!(asset.animations.len(), 1);
        asset
    }

    #[test]
    fn export_round_trips_nodes_skins_and_animations() {
        let asset = animated_export_fixture();
        let exported = export_gltf_json(&asset).expect("export animated gltf");
        assert_eq!(
            export_gltf_json(&asset).expect("deterministic export"),
            exported
        );
        let json_value = json::parse(&exported).expect("exported json");
        let nodes = json_value
            .get("nodes")
            .and_then(Json::as_array)
            .expect("nodes");
        assert_eq!(nodes.len(), 3);
        assert_eq!(nodes[0].get("name").and_then(Json::as_str), Some("root"));
        assert_eq!(
            nodes[0]
                .get("children")
                .and_then(Json::as_array)
                .expect("children")
                .len(),
            2
        );
        assert!(nodes[0].get("translation").is_some());
        assert!(nodes[0].get("rotation").is_some());
        assert!(nodes[0].get("scale").is_some());
        let matrix = json_numbers(
            nodes[2]
                .get("matrix")
                .and_then(Json::as_array)
                .expect("matrix"),
        );
        assert_eq!(matrix.len(), 16);
        assert_eq!(&matrix[12..15], &[5.0, 6.0, 7.0]);
        let scenes = json_value
            .get("scenes")
            .and_then(Json::as_array)
            .expect("scenes");
        assert_eq!(scenes.len(), 1);
        let scene_nodes = scenes[0]
            .get("nodes")
            .and_then(Json::as_array)
            .expect("scene nodes");
        assert_eq!(
            scene_nodes
                .iter()
                .map(|value| value.as_u64().expect("node index"))
                .collect::<Vec<_>>(),
            vec![0]
        );
        let skins = json_value
            .get("skins")
            .and_then(Json::as_array)
            .expect("skins");
        assert_eq!(skins.len(), 2);
        assert!(skins[0].get("inverseBindMatrices").is_some());
        assert!(skins[1].get("inverseBindMatrices").is_none());

        let reparsed = parse_gltf_json(&exported).expect("reparse animated gltf");
        assert_eq!(reparsed, asset);
        assert_eq!(
            export_gltf_json(&reparsed).expect("re-export animated"),
            exported
        );
        let glb = export_glb(&asset).expect("export animated glb");
        assert_eq!(export_glb(&asset).expect("deterministic glb"), glb);
        assert_eq!(
            load_gltf_bytes(&glb, Path::new(".")).expect("load animated glb"),
            asset
        );
    }

    #[test]
    fn export_animation_json_describes_samplers_and_accessors() {
        let asset = animated_export_fixture();
        let exported = export_gltf_json(&asset).expect("export animated gltf");
        let json_value = json::parse(&exported).expect("exported json");
        let animations = json_value
            .get("animations")
            .and_then(Json::as_array)
            .expect("animations");
        assert_eq!(animations.len(), 1);
        let samplers = animations[0]
            .get("samplers")
            .and_then(Json::as_array)
            .expect("samplers");
        let channels = animations[0]
            .get("channels")
            .and_then(Json::as_array)
            .expect("channels");
        assert_eq!(samplers.len(), 5);
        assert_eq!(channels.len(), 5);
        assert_eq!(
            samplers[2].get("interpolation").and_then(Json::as_str),
            Some("STEP")
        );
        assert_eq!(
            samplers[3].get("interpolation").and_then(Json::as_str),
            Some("CUBICSPLINE")
        );
        assert_eq!(
            channels[4]
                .get("target")
                .and_then(|target| target.get("path"))
                .and_then(Json::as_str),
            Some("rotation")
        );
        let accessors = json_value
            .get("accessors")
            .and_then(Json::as_array)
            .expect("accessors");
        let input_accessor = &accessors[samplers[0]
            .get("input")
            .and_then(Json::as_u64)
            .expect("input index") as usize];
        assert_eq!(
            input_accessor.get("type").and_then(Json::as_str),
            Some("SCALAR")
        );
        assert_eq!(
            input_accessor
                .get("min")
                .and_then(Json::as_array)
                .map(json_numbers),
            Some(vec![0.0])
        );
        assert_eq!(
            input_accessor
                .get("max")
                .and_then(Json::as_array)
                .map(json_numbers),
            Some(vec![1.0])
        );
    }

    #[test]
    fn export_round_trips_textured_asset_with_skins_and_animations() {
        let mut textured = textured_asset();
        textured.skins.push(GltfSkin {
            name: "TexturedSkin".into(),
            joints: vec![0],
            skeleton: Some(0),
            inverse_bind_matrices: vec![[
                [1.0, 0.0, 0.0, 5.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]],
        });
        textured.animations.push(GltfAnimation {
            name: "TexturedAnim".into(),
            channels: vec![test_clip_channel(
                0,
                GltfAnimationPath::Translation,
                GltfInterpolation::CubicSpline,
                vec![0.0, 2.0],
                vec![
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 3.0, 4.0, 0.0,
                    0.0, 0.0,
                ],
            )],
        });
        let textured_text = export_gltf_json(&textured).expect("export textured animated");
        assert_eq!(
            parse_gltf_json(&textured_text).expect("reparse textured animated"),
            textured
        );
        let textured_glb = export_glb(&textured).expect("glb textured animated");
        assert_eq!(
            load_gltf_bytes(&textured_glb, Path::new(".")).expect("load textured animated"),
            textured
        );
    }

    #[test]
    fn export_rejects_invalid_node_hierarchies() {
        let base = sample_export_asset();
        let mut bad_child = base.clone();
        bad_child.nodes = vec![GltfNode {
            children: vec![4],
            ..GltfNode::default()
        }];
        expect_export_json_error(&bad_child, |error| {
            matches!(error, GltfError::InvalidGltf(_))
        });
        let mut cycle = base.clone();
        cycle.nodes = vec![
            GltfNode {
                children: vec![1],
                parent: Some(1),
                ..GltfNode::default()
            },
            GltfNode {
                children: vec![0],
                parent: Some(0),
                ..GltfNode::default()
            },
        ];
        expect_export_json_error(&cycle, |error| matches!(error, GltfError::InvalidGltf(_)));
        let mut duplicate_parent = base.clone();
        duplicate_parent.nodes = vec![
            GltfNode {
                children: vec![2],
                ..GltfNode::default()
            },
            GltfNode {
                children: vec![2],
                ..GltfNode::default()
            },
            GltfNode {
                parent: Some(0),
                ..GltfNode::default()
            },
        ];
        expect_export_json_error(&duplicate_parent, |error| {
            matches!(error, GltfError::InvalidGltf(_))
        });
        let mut mismatched_parent = base.clone();
        mismatched_parent.nodes = vec![
            GltfNode {
                children: vec![1],
                ..GltfNode::default()
            },
            GltfNode::default(),
        ];
        expect_export_json_error(&mismatched_parent, |error| {
            matches!(error, GltfError::InvalidGltf(_))
        });
        let mut chain = base.clone();
        chain.nodes = vec![
            GltfNode {
                children: vec![1],
                ..GltfNode::default()
            },
            GltfNode {
                children: vec![2],
                parent: Some(0),
                ..GltfNode::default()
            },
            GltfNode {
                parent: Some(1),
                ..GltfNode::default()
            },
        ];
        let limits = GltfLimits {
            max_node_depth: 1,
            ..GltfLimits::default()
        };
        assert_eq!(
            export_gltf_json_with_limits(&chain, &limits).expect_err("node depth"),
            GltfError::LimitExceeded {
                what: "node depth",
                value: 2,
                limit: 1
            }
        );
    }

    #[test]
    fn export_rejects_invalid_node_transforms_and_limits() {
        let base = sample_export_asset();
        let matrix_node = |matrix: [[f32; 4]; 4]| GltfNode {
            transform: Some(GltfNodeTransform::Matrix(matrix)),
            ..GltfNode::default()
        };
        let mut non_affine = base.clone();
        non_affine.nodes = vec![matrix_node([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 1.0],
        ])];
        expect_export_json_error(&non_affine, |error| {
            matches!(error, GltfError::InvalidGltf(_))
        });
        let mut degenerate_rotation = base.clone();
        degenerate_rotation.nodes = vec![GltfNode {
            transform: Some(GltfNodeTransform::Trs {
                translation: [0.0, 0.0, 0.0],
                rotation: [0.0, 0.0, 0.0, 0.0],
                scale: [1.0, 1.0, 1.0],
            }),
            ..GltfNode::default()
        }];
        expect_export_json_error(&degenerate_rotation, |error| {
            matches!(error, GltfError::InvalidGltf(_))
        });
        let mut non_finite = base.clone();
        non_finite.nodes = vec![GltfNode {
            transform: Some(GltfNodeTransform::Trs {
                translation: [f32::NAN, 0.0, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0, 1.0, 1.0],
            }),
            ..GltfNode::default()
        }];
        expect_export_json_error(&non_finite, |error| {
            matches!(error, GltfError::NonFinite(_))
        });
        let limits = GltfLimits {
            max_nodes: 0,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&base, &limits),
            Err(GltfError::LimitExceeded { what: "nodes", .. })
        ));
        let limits = GltfLimits {
            max_scenes: 0,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&base, &limits),
            Err(GltfError::LimitExceeded { what: "scenes", .. })
        ));
    }

    fn valid_export_skin() -> GltfSkin {
        GltfSkin {
            name: "S".into(),
            joints: vec![0],
            skeleton: Some(0),
            inverse_bind_matrices: vec![identity_matrix4()],
        }
    }

    fn valid_export_channel() -> GltfAnimationChannel {
        test_clip_channel(
            0,
            GltfAnimationPath::Translation,
            GltfInterpolation::Linear,
            vec![0.0, 1.0],
            vec![0.0, 0.0, 0.0, 1.0, 2.0, 3.0],
        )
    }

    fn asset_with_skin(skin: GltfSkin) -> GltfAsset {
        let mut asset = sample_export_asset();
        asset.skins.push(skin);
        asset
    }

    fn asset_with_animation(animation: GltfAnimation) -> GltfAsset {
        let mut asset = sample_export_asset();
        asset.animations.push(animation);
        asset
    }

    #[test]
    fn export_round_trips_skin_and_animation() {
        let mut valid = sample_export_asset();
        valid.skins.push(valid_export_skin());
        valid.animations.push(GltfAnimation {
            name: "A".into(),
            channels: vec![valid_export_channel()],
        });
        let text = export_gltf_json(&valid).expect("valid skin and animation");
        assert_eq!(parse_gltf_json(&text).expect("reparse valid"), valid);
        let glb = export_glb(&valid).expect("valid glb");
        assert_eq!(
            load_gltf_bytes(&glb, Path::new(".")).expect("load valid glb"),
            valid
        );

        let mut no_nodes_skin = asset_with_skin(valid_export_skin());
        no_nodes_skin.nodes.clear();
        expect_export_json_error(&no_nodes_skin, |error| {
            matches!(error, GltfError::InvalidSkin(_))
        });
        let mut no_nodes_animation = asset_with_animation(GltfAnimation {
            name: "A".into(),
            channels: vec![valid_export_channel()],
        });
        no_nodes_animation.nodes.clear();
        expect_export_json_error(&no_nodes_animation, |error| {
            matches!(error, GltfError::InvalidAnimation(_))
        });
    }

    #[test]
    fn export_rejects_invalid_skins() {
        let out_of_range = asset_with_skin(GltfSkin {
            joints: vec![3],
            inverse_bind_matrices: vec![identity_matrix4()],
            ..valid_export_skin()
        });
        expect_export_json_error(&out_of_range, |error| {
            matches!(error, GltfError::InvalidSkin(_))
        });
        let empty = asset_with_skin(GltfSkin {
            joints: vec![],
            inverse_bind_matrices: vec![],
            ..valid_export_skin()
        });
        expect_export_json_error(&empty, |error| matches!(error, GltfError::InvalidSkin(_)));
        let duplicate = asset_with_skin(GltfSkin {
            joints: vec![0, 0],
            inverse_bind_matrices: vec![identity_matrix4(); 2],
            ..valid_export_skin()
        });
        expect_export_json_error(&duplicate, |error| {
            matches!(error, GltfError::InvalidSkin(_))
        });
        let bad_skeleton = asset_with_skin(GltfSkin {
            skeleton: Some(4),
            ..valid_export_skin()
        });
        expect_export_json_error(&bad_skeleton, |error| {
            matches!(error, GltfError::InvalidSkin(_))
        });
        let missing_inverse_bind = asset_with_skin(GltfSkin {
            inverse_bind_matrices: vec![],
            ..valid_export_skin()
        });
        expect_export_json_error(&missing_inverse_bind, |error| {
            matches!(error, GltfError::InvalidSkin(_))
        });
        let mut nan_matrix = identity_matrix4();
        nan_matrix[0][3] = f32::NAN;
        let non_finite = asset_with_skin(GltfSkin {
            inverse_bind_matrices: vec![nan_matrix],
            ..valid_export_skin()
        });
        expect_export_json_error(&non_finite, |error| {
            matches!(error, GltfError::NonFinite(_))
        });
    }

    #[test]
    fn export_rejects_invalid_animation_channels() {
        let target_out_of_range = asset_with_animation(GltfAnimation {
            name: "A".into(),
            channels: vec![test_clip_channel(
                4,
                GltfAnimationPath::Translation,
                GltfInterpolation::Linear,
                vec![0.0, 1.0],
                vec![0.0, 0.0, 0.0, 1.0, 2.0, 3.0],
            )],
        });
        expect_export_json_error(&target_out_of_range, |error| {
            matches!(error, GltfError::InvalidAnimation(_))
        });
        let duplicate = asset_with_animation(GltfAnimation {
            name: "A".into(),
            channels: vec![valid_export_channel(), valid_export_channel()],
        });
        expect_export_json_error(&duplicate, |error| {
            matches!(error, GltfError::InvalidAnimation(_))
        });
        let empty = asset_with_animation(GltfAnimation {
            name: "A".into(),
            channels: Vec::new(),
        });
        expect_export_json_error(&empty, |error| {
            matches!(error, GltfError::InvalidAnimation(_))
        });
    }

    #[test]
    fn export_rejects_invalid_animation_values() {
        let channel = |times: Vec<f32>, path, interpolation, values: Vec<f32>| {
            asset_with_animation(GltfAnimation {
                name: "A".into(),
                channels: vec![test_clip_channel(0, path, interpolation, times, values)],
            })
        };
        let equal_times = channel(
            vec![0.0, 0.0],
            GltfAnimationPath::Translation,
            GltfInterpolation::Linear,
            vec![0.0, 0.0, 0.0, 1.0, 2.0, 3.0],
        );
        expect_export_json_error(&equal_times, |error| {
            matches!(error, GltfError::InvalidAnimation(_))
        });
        let negative_time = channel(
            vec![-1.0, 0.0],
            GltfAnimationPath::Translation,
            GltfInterpolation::Linear,
            vec![0.0, 0.0, 0.0, 1.0, 2.0, 3.0],
        );
        expect_export_json_error(&negative_time, |error| {
            matches!(error, GltfError::InvalidAnimation(_))
        });
        let nan_time = channel(
            vec![f32::NAN, 1.0],
            GltfAnimationPath::Translation,
            GltfInterpolation::Linear,
            vec![0.0, 0.0, 0.0, 1.0, 2.0, 3.0],
        );
        expect_export_json_error(&nan_time, |error| matches!(error, GltfError::NonFinite(_)));
        let cubic_count = channel(
            vec![0.0, 1.0],
            GltfAnimationPath::Translation,
            GltfInterpolation::CubicSpline,
            vec![0.0; 6],
        );
        expect_export_json_error(&cubic_count, |error| {
            matches!(error, GltfError::InvalidAnimation(_))
        });
        let nan_value = channel(
            vec![0.0, 1.0],
            GltfAnimationPath::Translation,
            GltfInterpolation::Linear,
            vec![0.0, 0.0, f32::NAN, 1.0, 2.0, 3.0],
        );
        expect_export_json_error(&nan_value, |error| matches!(error, GltfError::NonFinite(_)));
    }

    #[test]
    fn export_enforces_skin_limits() {
        let skin_asset = asset_with_skin(valid_export_skin());
        let limits = GltfLimits {
            max_skins: 0,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&skin_asset, &limits),
            Err(GltfError::LimitExceeded { what: "skins", .. })
        ));
        let limits = GltfLimits {
            max_skin_joints: 0,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&skin_asset, &limits),
            Err(GltfError::LimitExceeded {
                what: "skin joints",
                ..
            })
        ));
        let mut non_identity = sample_export_asset();
        non_identity.skins.push(GltfSkin {
            name: "Moved".into(),
            joints: vec![0],
            skeleton: None,
            inverse_bind_matrices: vec![[
                [1.0, 0.0, 0.0, 2.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]],
        });
        let limits = GltfLimits {
            max_accessors: 4,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&non_identity, &limits),
            Err(GltfError::LimitExceeded {
                what: "accessors",
                ..
            })
        ));
        let limits = GltfLimits {
            max_buffer_views: 4,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&non_identity, &limits),
            Err(GltfError::LimitExceeded {
                what: "bufferViews",
                ..
            })
        ));
        let limits = GltfLimits {
            max_buffer_bytes: 140,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&non_identity, &limits),
            Err(GltfError::TooLarge(_))
        ));
        let long_name = asset_with_skin(GltfSkin {
            name: "LongSkinName".into(),
            ..valid_export_skin()
        });
        let limits = GltfLimits {
            max_string_bytes: 5,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&long_name, &limits),
            Err(GltfError::LimitExceeded { .. })
        ));
    }

    #[test]
    fn export_enforces_animation_limits() {
        let animation_asset = asset_with_animation(GltfAnimation {
            name: "A".into(),
            channels: vec![valid_export_channel()],
        });
        let limits = GltfLimits {
            max_animations: 0,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&animation_asset, &limits),
            Err(GltfError::LimitExceeded {
                what: "animations",
                ..
            })
        ));
        let limits = GltfLimits {
            max_animation_channels: 0,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&animation_asset, &limits),
            Err(GltfError::LimitExceeded {
                what: "animation channels",
                ..
            })
        ));
        let limits = GltfLimits {
            max_animation_samplers: 0,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&animation_asset, &limits),
            Err(GltfError::LimitExceeded {
                what: "animation samplers",
                ..
            })
        ));
        let limits = GltfLimits {
            max_animation_keyframes: 1,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&animation_asset, &limits),
            Err(GltfError::LimitExceeded {
                what: "animation keyframes",
                ..
            })
        ));
        let limits = GltfLimits {
            max_animation_values: 5,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&animation_asset, &limits),
            Err(GltfError::LimitExceeded {
                what: "animation values",
                ..
            })
        ));
        let limits = GltfLimits {
            max_accessors: 5,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&animation_asset, &limits),
            Err(GltfError::LimitExceeded {
                what: "accessors",
                ..
            })
        ));
        let limits = GltfLimits {
            max_buffer_views: 5,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&animation_asset, &limits),
            Err(GltfError::LimitExceeded {
                what: "bufferViews",
                ..
            })
        ));
        let limits = GltfLimits {
            max_buffer_bytes: 120,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&animation_asset, &limits),
            Err(GltfError::TooLarge(_))
        ));
    }

    fn cubic_translation_channel() -> GltfAnimationChannel {
        test_clip_channel(
            0,
            GltfAnimationPath::Translation,
            GltfInterpolation::CubicSpline,
            vec![0.0, 1.0],
            vec![
                5.0, 0.0, 0.0, // in-tangent of key 0 (ignored at the start)
                0.0, 0.0, 0.0, // value of key 0
                2.0, 0.0, 0.0, // out-tangent of key 0
                0.0, 0.0, 0.0, // in-tangent of key 1
                8.0, 0.0, 0.0, // value of key 1
                7.0, 0.0, 0.0, // out-tangent of key 1 (ignored at the end)
            ],
        )
    }

    fn cubic_rotation_channel() -> GltfAnimationChannel {
        test_clip_channel(
            0,
            GltfAnimationPath::Rotation,
            GltfInterpolation::CubicSpline,
            vec![0.0, 1.0],
            vec![
                0.0,
                0.0,
                0.0,
                0.0, // in-tangent of key 0
                0.0,
                0.0,
                0.0,
                1.0, // value of key 0 (identity)
                0.0,
                0.0,
                1.0,
                0.0, // out-tangent of key 0 (z velocity)
                0.0,
                0.0,
                0.0,
                0.0, // in-tangent of key 1
                0.0,
                0.0,
                0.707_106_77,
                0.707_106_77, // value of key 1 (90 degrees)
                0.0,
                0.0,
                0.0,
                0.0, // out-tangent of key 1
            ],
        )
    }

    #[test]
    fn to_clip_converts_cubic_spline_translation_and_rotation() {
        let animation = GltfAnimation {
            name: "Cubic".into(),
            channels: vec![cubic_translation_channel(), cubic_rotation_channel()],
        };
        let clip = animation
            .to_clip("CubicClip", &[Some(0)], None)
            .expect("cubic clip");
        assert!(approx(clip.duration() as f32, 1.0));
        assert_eq!(clip.tracks().len(), 1);
        let (joint, keys) = match &clip.tracks()[0] {
            Track::Motor { joint, keys } => (*joint, keys),
            Track::Scalar { .. } => panic!("expected motor track, got scalar"),
        };
        assert_eq!(joint, 0);
        assert_eq!(keys.len(), 1 + CUBIC_SPLINE_SUBDIVISIONS);
        let expected_times = [0.0, 0.25, 0.5, 0.75, 1.0];
        let expected_translation_x = [0.0, 1.53125, 4.25, 6.84375, 8.0];
        for ((key, expected_time), expected_x) in
            keys.iter().zip(expected_times).zip(expected_translation_x)
        {
            assert!((key.time - expected_time).abs() < 1e-12);
            assert_eq!(key.interpolation, Interpolation::Slerp);
            let point = key.value.apply_point([0.0; 3]).expect("translation");
            assert!(approx(point[0], expected_x));
            assert!(approx(point[1], 0.0));
            assert!(approx(point[2], 0.0));
        }
        let identity = keys[0].value.to_quaternion().expect("identity");
        assert!(approx(identity.w, 1.0));
        assert!(approx(identity.z, 0.0));
        let first_rotation = keys[1].value.to_quaternion().expect("rotated");
        assert!((first_rotation.x).abs() < 1e-5);
        assert!((first_rotation.y).abs() < 1e-5);
        assert!((first_rotation.z - 0.254_49).abs() < 1e-3);
        assert!((first_rotation.w - 0.967_08).abs() < 1e-3);
        assert_eq!(
            clip,
            animation
                .to_clip("CubicClip", &[Some(0)], None)
                .expect("deterministic cubic clip")
        );
    }

    #[test]
    fn to_clip_cubic_rotation_normalizes_and_is_deterministic() {
        let animation = GltfAnimation {
            name: "Rot".into(),
            channels: vec![cubic_rotation_channel()],
        };
        let clip = animation
            .to_clip("RotClip", &[Some(0)], None)
            .expect("cubic rotation clip");
        let (joint, keys) = match &clip.tracks()[0] {
            Track::Motor { joint, keys } => (*joint, keys),
            Track::Scalar { .. } => panic!("expected motor track, got scalar"),
        };
        assert_eq!(joint, 0);
        assert_eq!(keys.len(), 1 + CUBIC_SPLINE_SUBDIVISIONS);
        let start = keys[0].value.to_quaternion().expect("start rotation");
        assert!(approx(start.w, 1.0));
        let quarter = keys[1].value.to_quaternion().expect("quarter rotation");
        assert!((quarter.z - 0.254_49).abs() < 1e-3);
        assert!((quarter.w - 0.967_08).abs() < 1e-3);
        let end = keys[4].value.to_quaternion().expect("end rotation");
        assert!(approx(end.z, 0.707_106_77));
        assert!(approx(end.w, 0.707_106_77));
        for key in keys {
            let quaternion = key.value.to_quaternion().expect("finite rotation");
            let norm = (quaternion.x * quaternion.x
                + quaternion.y * quaternion.y
                + quaternion.z * quaternion.z
                + quaternion.w * quaternion.w)
                .sqrt();
            assert!(approx(norm, 1.0));
        }
        assert_eq!(
            clip,
            animation
                .to_clip("RotClip", &[Some(0)], None)
                .expect("deterministic rotation clip")
        );
    }

    #[test]
    fn to_clip_cubic_spline_rejects_invalid_values_and_unsupported_combinations() {
        let animation_with = |channel: GltfAnimationChannel| GltfAnimation {
            name: "Bad".into(),
            channels: vec![channel],
        };
        let wrong_count = animation_with(test_clip_channel(
            0,
            GltfAnimationPath::Translation,
            GltfInterpolation::CubicSpline,
            vec![0.0, 1.0],
            vec![0.0; 6],
        ));
        assert!(matches!(
            wrong_count.to_clip("Clip", &[Some(0)], None),
            Err(GltfError::InvalidAnimation(_))
        ));
        let mut nan_tangent = vec![0.0; 18];
        nan_tangent[2] = f32::NAN;
        let nan_animation = animation_with(test_clip_channel(
            0,
            GltfAnimationPath::Translation,
            GltfInterpolation::CubicSpline,
            vec![0.0, 1.0],
            nan_tangent,
        ));
        assert!(matches!(
            nan_animation.to_clip("Clip", &[Some(0)], None),
            Err(GltfError::NonFinite(_))
        ));
        let equal_times = animation_with(test_clip_channel(
            0,
            GltfAnimationPath::Translation,
            GltfInterpolation::CubicSpline,
            vec![0.0, 0.0],
            vec![0.0; 18],
        ));
        assert!(matches!(
            equal_times.to_clip("Clip", &[Some(0)], None),
            Err(GltfError::InvalidAnimation(_))
        ));
        let single_key = animation_with(test_clip_channel(
            0,
            GltfAnimationPath::Translation,
            GltfInterpolation::CubicSpline,
            vec![0.0],
            vec![0.0; 9],
        ));
        assert!(matches!(
            single_key.to_clip("Clip", &[Some(0)], None),
            Err(GltfError::AnimationConversion(_))
        ));
        let cubic_scale = animation_with(test_clip_channel(
            0,
            GltfAnimationPath::Scale,
            GltfInterpolation::CubicSpline,
            vec![0.0, 1.0],
            vec![0.0; 18],
        ));
        assert!(matches!(
            cubic_scale.to_clip("Clip", &[Some(0)], None),
            Err(GltfError::UnsupportedAnimation(_))
        ));
        let mixed = GltfAnimation {
            name: "Mixed".into(),
            channels: vec![
                test_clip_channel(
                    0,
                    GltfAnimationPath::Translation,
                    GltfInterpolation::CubicSpline,
                    vec![0.0, 1.0],
                    vec![0.0; 18],
                ),
                test_clip_channel(
                    0,
                    GltfAnimationPath::Rotation,
                    GltfInterpolation::Linear,
                    vec![0.0, 1.0],
                    vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                ),
            ],
        };
        assert!(matches!(
            mixed.to_clip("Clip", &[Some(0)], None),
            Err(GltfError::UnsupportedAnimation(_))
        ));
    }

    fn sparse_position_doc(doc: &mut TestDoc, base_view: Option<usize>, sparse: &str) -> String {
        let accessor = match base_view {
            Some(view) => format!(
                r#"{{"bufferView":{view},"componentType":5126,"count":3,"type":"VEC3","sparse":{sparse}}}"#
            ),
            None => {
                format!(r#"{{"componentType":5126,"count":3,"type":"VEC3","sparse":{sparse}}}"#)
            }
        };
        let accessor_index = doc.add_accessor(accessor);
        doc.finish_with_mesh(
            &format!(
                r#"{{"primitives":[{{"attributes":{{"POSITION":{accessor_index}}},"indices":3}}]}}"#
            ),
            "",
        )
    }

    fn sparse_refs(indices_view: usize, values_view: usize) -> String {
        format!(
            r#""indices":{{"bufferView":{indices_view},"componentType":5121}},"values":{{"bufferView":{values_view}}}"#
        )
    }

    #[test]
    fn sparse_accessor_applies_float_and_index_replacements() {
        let mut doc = TestDoc::new();
        let sparse_index_view = doc.add_view(&[1u8]);
        let mut value_bytes = Vec::new();
        push_f32(&mut value_bytes, &[9.0, 8.0, 7.0]);
        let sparse_value_view = doc.add_view(&value_bytes);
        let sparse_pos = doc.add_accessor(format!(
            r#"{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","sparse":{{"count":1,{}}}}}"#,
            sparse_refs(sparse_index_view, sparse_value_view)
        ));
        let index_patch_view = doc.add_view(&[0u8]);
        let index_value_view = doc.add_view(&2u16.to_le_bytes());
        let sparse_indices = doc.add_accessor(format!(
            r#"{{"bufferView":3,"componentType":5123,"count":3,"type":"SCALAR","sparse":{{"count":1,{}}}}}"#,
            sparse_refs(index_patch_view, index_value_view)
        ));
        let text = doc.finish_with_mesh(
            &format!(
                r#"{{"primitives":[{{"attributes":{{"POSITION":{sparse_pos},"NORMAL":1,"TEXCOORD_0":2}},"indices":{sparse_indices}}}]}}"#
            ),
            "",
        );
        let asset = parse_gltf_json(&text).expect("sparse base+patch");
        let mesh = &asset.meshes[0];
        assert_vec3_approx(mesh.vertices[0].position, [0.0, 0.0, 0.0]);
        assert_vec3_approx(mesh.vertices[1].position, [9.0, 8.0, 7.0]);
        assert_vec3_approx(mesh.vertices[2].position, [0.0, 1.0, 0.0]);
        assert_eq!(mesh.indices, vec![2, 1, 2]);
    }

    #[test]
    fn sparse_accessor_supports_u32_indices_and_scalar_u32_patch() {
        let mut doc = TestDoc::new();
        let mut base_index_bytes = Vec::new();
        push_u32(&mut base_index_bytes, &[0, 0, 2]);
        let base_index_view = doc.add_view(&base_index_bytes);
        let patch_index_view = doc.add_view(&1u32.to_le_bytes());
        let patch_value_view = doc.add_view(&1u32.to_le_bytes());
        let sparse_indices = doc.add_accessor(format!(
            r#"{{"bufferView":{base_index_view},"componentType":5125,"count":3,"type":"SCALAR","sparse":{{"count":1,"indices":{{"bufferView":{patch_index_view},"componentType":5125}},"values":{{"bufferView":{patch_value_view}}}}}}}"#
        ));
        let text = doc.finish_with_mesh(
            &format!(
                r#"{{"primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2}},"indices":{sparse_indices}}}]}}"#
            ),
            "",
        );
        let asset = parse_gltf_json(&text).expect("u32 sparse indices");
        assert_eq!(asset.meshes[0].indices, vec![0, 1, 2]);
    }

    #[test]
    fn sparse_accessor_without_base_starts_from_zeros() {
        let mut doc = TestDoc::new();
        let indices_view = doc.add_view(&[0u8, 2u8]);
        let mut value_bytes = Vec::new();
        push_f32(&mut value_bytes, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let values_view = doc.add_view(&value_bytes);
        let text = sparse_position_doc(
            &mut doc,
            None,
            &format!(
                r#"{{"count":2,{}}}"#,
                sparse_refs(indices_view, values_view)
            ),
        );
        let asset = parse_gltf_json(&text).expect("sparse without base");
        let mesh = &asset.meshes[0];
        assert_vec3_approx(mesh.vertices[0].position, [1.0, 2.0, 3.0]);
        assert_vec3_approx(mesh.vertices[1].position, [0.0, 0.0, 0.0]);
        assert_vec3_approx(mesh.vertices[2].position, [4.0, 5.0, 6.0]);
        assert_eq!(mesh.indices, vec![0, 1, 2]);
    }

    #[test]
    fn sparse_normalized_values_are_rescaled() {
        let mut doc = TestDoc::new();
        let indices_view = doc.add_view(&[0u8, 2u8]);
        let mut value_bytes = Vec::new();
        push_u16(&mut value_bytes, &[65_535, 0, 32_768, 65_535]);
        let values_view = doc.add_view(&value_bytes);
        let sparse_uv = doc.add_accessor(format!(
            r#"{{"componentType":5123,"normalized":true,"count":3,"type":"VEC2","sparse":{{"count":2,{}}}}}"#,
            sparse_refs(indices_view, values_view)
        ));
        let text = doc.finish_with_mesh(
            &format!(
                r#"{{"primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":{sparse_uv}}},"indices":3}}]}}"#
            ),
            "",
        );
        let asset = parse_gltf_json(&text).expect("normalized sparse");
        let mesh = &asset.meshes[0];
        assert_vec2_approx(mesh.vertices[0].uv, [1.0, 0.0]);
        assert_vec2_approx(mesh.vertices[1].uv, [0.0, 0.0]);
        assert_vec2_approx(mesh.vertices[2].uv, [32_768.0 / 65_535.0, 1.0]);
    }

    #[test]
    fn sparse_accessor_works_for_animation_sampler_output() {
        let mut doc = TestDoc::new();
        let times = doc.add_f32_accessor("SCALAR", &[0.0, 1.0]);
        let indices_view = doc.add_view(&[1u8]);
        let mut value_bytes = Vec::new();
        push_f32(&mut value_bytes, &[1.0, 2.0, 3.0]);
        let values_view = doc.add_view(&value_bytes);
        let sparse_output = doc.add_accessor(format!(
            r#"{{"componentType":5126,"count":2,"type":"VEC3","sparse":{{"count":1,{}}}}}"#,
            sparse_refs(indices_view, values_view)
        ));
        let extra = format!(
            r#""nodes":[{{"name":"n"}}],"animations":[{{"samplers":[{{"input":{times},"output":{sparse_output}}}],"channels":[{{"sampler":0,"target":{{"node":0,"path":"translation"}}}}]}}]"#
        );
        let asset = parse_gltf_json(&doc.finish(&extra)).expect("sparse animation");
        assert_eq!(asset.animations.len(), 1);
        let channel = &asset.animations[0].channels[0];
        let expected = [0.0, 0.0, 0.0, 1.0, 2.0, 3.0];
        approx_slice(&channel.values, &expected);
    }

    fn assert_sparse_rejects_invalid_index_ordering() {
        // Duplicate sparse indices.
        let mut doc = TestDoc::new();
        let indices_view = doc.add_view(&[1u8, 1u8]);
        let mut value_bytes = Vec::new();
        push_f32(&mut value_bytes, &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0]);
        let values_view = doc.add_view(&value_bytes);
        let dup = sparse_position_doc(
            &mut doc,
            Some(0),
            &format!(
                r#"{{"count":2,{}}}"#,
                sparse_refs(indices_view, values_view)
            ),
        );
        assert!(matches!(
            parse_gltf_json(&dup).expect_err("duplicate sparse indices"),
            GltfError::InvalidAccessor(_)
        ));

        // Unsorted sparse indices.
        let mut doc = TestDoc::new();
        let indices_view = doc.add_view(&[2u8, 1u8]);
        let mut value_bytes = Vec::new();
        push_f32(&mut value_bytes, &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0]);
        let values_view = doc.add_view(&value_bytes);
        let unsorted = sparse_position_doc(
            &mut doc,
            Some(0),
            &format!(
                r#"{{"count":2,{}}}"#,
                sparse_refs(indices_view, values_view)
            ),
        );
        assert!(matches!(
            parse_gltf_json(&unsorted).expect_err("unsorted sparse indices"),
            GltfError::InvalidAccessor(_)
        ));
    }

    fn assert_sparse_rejects_invalid_counts_and_ranges() {
        // Out-of-range sparse index (accessor count is 3).
        let mut doc = TestDoc::new();
        let indices_view = doc.add_view(&[3u8]);
        let mut value_bytes = Vec::new();
        push_f32(&mut value_bytes, &[1.0, 1.0, 1.0]);
        let values_view = doc.add_view(&value_bytes);
        let out_of_range = sparse_position_doc(
            &mut doc,
            Some(0),
            &format!(
                r#"{{"count":1,{}}}"#,
                sparse_refs(indices_view, values_view)
            ),
        );
        assert!(matches!(
            parse_gltf_json(&out_of_range).expect_err("sparse index out of range"),
            GltfError::AccessorOutOfBounds(_)
        ));

        // Sparse count larger than accessor count.
        let mut doc = TestDoc::new();
        let indices_view = doc.add_view(&[0u8, 1, 2]);
        let mut value_bytes = Vec::new();
        push_f32(
            &mut value_bytes,
            &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0],
        );
        let values_view = doc.add_view(&value_bytes);
        let too_many = sparse_position_doc(
            &mut doc,
            Some(0),
            &format!(
                r#"{{"count":4,{}}}"#,
                sparse_refs(indices_view, values_view)
            ),
        );
        assert!(matches!(
            parse_gltf_json(&too_many).expect_err("sparse count too large"),
            GltfError::InvalidAccessor(_)
        ));

        // Zero sparse count.
        let mut doc = TestDoc::new();
        let indices_view = doc.add_view(&[0u8]);
        let values_view = doc.add_view(&[0u8; 12]);
        let zero_count = sparse_position_doc(
            &mut doc,
            Some(0),
            &format!(
                r#"{{"count":0,{}}}"#,
                sparse_refs(indices_view, values_view)
            ),
        );
        assert!(matches!(
            parse_gltf_json(&zero_count).expect_err("zero sparse count"),
            GltfError::InvalidAccessor(_)
        ));
    }

    fn assert_sparse_rejects_invalid_layout_and_values() {
        // Truncated sparse values view (declared byteLength smaller than VEC3).
        let mut doc = TestDoc::new();
        let indices_view = doc.add_view(&[1u8]);
        while doc.buffer.len() % 4 != 0 {
            doc.buffer.push(0);
        }
        let value_offset = doc.buffer.len();
        let mut value_bytes = Vec::new();
        push_f32(&mut value_bytes, &[1.0, 1.0, 1.0]);
        doc.buffer.extend_from_slice(&value_bytes);
        let truncated_view = doc.views.len();
        doc.views.push(format!(
            r#"{{"buffer":0,"byteOffset":{value_offset},"byteLength":8}}"#
        ));
        let truncated = sparse_position_doc(
            &mut doc,
            Some(0),
            &format!(
                r#"{{"count":1,{}}}"#,
                sparse_refs(indices_view, truncated_view)
            ),
        );
        assert!(matches!(
            parse_gltf_json(&truncated).expect_err("truncated sparse values"),
            GltfError::AccessorOutOfBounds(_)
        ));

        // Overflowing/out-of-bounds sparse byteOffset.
        let mut doc = TestDoc::new();
        let indices_view = doc.add_view(&[1u8]);
        let values_view = doc.add_view(&[0u8; 12]);
        let bad_offset = sparse_position_doc(
            &mut doc,
            Some(0),
            &format!(
                r#"{{"count":1,"indices":{{"bufferView":{indices_view},"componentType":5121}},"values":{{"bufferView":{values_view},"byteOffset":1024}}}}"#
            ),
        );
        assert!(matches!(
            parse_gltf_json(&bad_offset).expect_err("sparse byteOffset"),
            GltfError::AccessorOutOfBounds(_)
        ));

        // Non-finite sparse value.
        let mut doc = TestDoc::new();
        let indices_view = doc.add_view(&[1u8]);
        let mut value_bytes = Vec::new();
        push_f32(&mut value_bytes, &[f32::NAN, 0.0, 0.0]);
        let values_view = doc.add_view(&value_bytes);
        let nan_value = sparse_position_doc(
            &mut doc,
            Some(0),
            &format!(
                r#"{{"count":1,{}}}"#,
                sparse_refs(indices_view, values_view)
            ),
        );
        assert!(matches!(
            parse_gltf_json(&nan_value).expect_err("sparse NaN"),
            GltfError::NonFinite(_)
        ));
    }

    fn assert_sparse_rejects_invalid_component_and_limits() {
        // Sparse indices component type must be unsigned.
        let mut doc = TestDoc::new();
        let indices_view = doc.add_view(&[0u8, 1]);
        let values_view = doc.add_view(&[0u8; 12]);
        let signed_indices = sparse_position_doc(
            &mut doc,
            Some(0),
            &format!(
                r#"{{"count":1,"indices":{{"bufferView":{indices_view},"componentType":5122}},"values":{{"bufferView":{values_view}}}}}"#
            ),
        );
        assert!(matches!(
            parse_gltf_json(&signed_indices).expect_err("signed sparse indices"),
            GltfError::InvalidAccessor(_)
        ));

        // Sparse bufferView must not define byteStride.
        let mut doc = TestDoc::new();
        while doc.buffer.len() % 4 != 0 {
            doc.buffer.push(0);
        }
        let stride_offset = doc.buffer.len();
        doc.buffer.extend_from_slice(&[0u8; 16]);
        let stride_view = doc.views.len();
        doc.views.push(format!(
            r#"{{"buffer":0,"byteOffset":{stride_offset},"byteLength":16,"byteStride":4}}"#
        ));
        let values_view = doc.add_view(&[0u8; 12]);
        let strided = sparse_position_doc(
            &mut doc,
            Some(0),
            &format!(r#"{{"count":1,{}}}"#, sparse_refs(stride_view, values_view)),
        );
        assert!(matches!(
            parse_gltf_json(&strided).expect_err("strided sparse view"),
            GltfError::InvalidAccessor(_)
        ));

        // Limits apply to accessors used by sparse data too.
        let mut doc = TestDoc::new();
        let indices_view = doc.add_view(&[0u8]);
        let values_view = doc.add_view(&[0u8; 12]);
        let limited = sparse_position_doc(
            &mut doc,
            Some(0),
            &format!(
                r#"{{"count":1,{}}}"#,
                sparse_refs(indices_view, values_view)
            ),
        );
        let limits = GltfLimits {
            max_accessor_count: 2,
            ..GltfLimits::default()
        };
        assert!(matches!(
            parse_gltf_json_with_limits(&limited, &limits, None).expect_err("accessor limit"),
            GltfError::LimitExceeded {
                what: "accessor count",
                ..
            }
        ));
    }

    #[test]
    fn sparse_accessor_rejects_invalid_indices_and_bounds() {
        assert_sparse_rejects_invalid_index_ordering();
        assert_sparse_rejects_invalid_counts_and_ranges();
        assert_sparse_rejects_invalid_layout_and_values();
        assert_sparse_rejects_invalid_component_and_limits();
    }

    fn morph_doc() -> String {
        let mut doc = TestDoc::new();
        let t0_pos = doc.add_f32_accessor("VEC3", &[0.1, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.3]);
        let t0_nrm = doc.add_f32_accessor("VEC3", &[0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0]);
        let t0_tan = doc.add_f32_accessor(
            "VEC4",
            &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        );
        let t1_pos =
            doc.add_f32_accessor("VEC3", &[-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0]);
        let mesh = format!(
            r#"{{"name":"Morph","weights":[0.25,0.75],"primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2}},"indices":3,"targets":[{{"POSITION":{t0_pos},"NORMAL":{t0_nrm},"TANGENT":{t0_tan}}},{{"POSITION":{t1_pos}}}]}}]}}"#
        );
        doc.finish_with_mesh(
            &mesh,
            r#""nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}],"scene":0"#,
        )
    }

    #[test]
    fn imports_morph_targets_with_normals_tangents_and_weights() {
        let asset = parse_gltf_json(&morph_doc()).expect("morph asset");
        assert_eq!(asset.morph_targets.len(), 1);
        assert_eq!(asset.morph_weights, vec![vec![0.25, 0.75]]);
        let targets = &asset.morph_targets[0];
        assert_eq!(targets.len(), 2);
        assert_eq!(targets[0].positions.len(), 3);
        assert_vec3_approx(targets[0].positions[0], [0.1, 0.0, 0.0]);
        assert_vec3_approx(targets[0].positions[1], [0.0, 0.2, 0.0]);
        assert_vec3_approx(targets[0].positions[2], [0.0, 0.0, 0.3]);
        let normals = targets[0].normals.as_ref().expect("target normals");
        assert_vec3_approx(normals[2], [0.0, 1.0, 0.0]);
        let tangents = targets[0].tangents.as_ref().expect("target tangents");
        assert_eq!(tangents.len(), 3);
        assert_eq!(tangents[1], [1.0, 0.0, 0.0, 0.0]);
        assert!(targets[1].normals.is_none());
        assert!(targets[1].tangents.is_none());
        assert_vec3_approx(targets[1].positions[0], [-1.0, 0.0, 0.0]);
    }

    #[test]
    fn mesh_weights_default_to_zero_and_multi_primitive_targets_concatenate() {
        let mut doc = TestDoc::new();
        let primitive_target =
            doc.add_f32_accessor("VEC3", &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        let primitive_target_2 =
            doc.add_f32_accessor("VEC3", &[2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0]);
        let mesh = format!(
            r#"{{"primitives":[{{"attributes":{{"POSITION":0}},"targets":[{{"POSITION":{primitive_target}}}]}},{{"attributes":{{"POSITION":0}},"targets":[{{"POSITION":{primitive_target_2}}}]}}]}}"#
        );
        let text = doc.finish_with_mesh(
            &mesh,
            r#""nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}],"scene":0"#,
        );
        let asset = parse_gltf_json(&text).expect("multi primitive morph");
        assert_eq!(asset.morph_weights, vec![vec![0.0]]);
        let targets = &asset.morph_targets[0];
        assert_eq!(targets.len(), 1);
        assert_eq!(targets[0].positions.len(), 6);
        assert_vec3_approx(targets[0].positions[0], [1.0, 0.0, 0.0]);
        assert_vec3_approx(targets[0].positions[3], [2.0, 0.0, 0.0]);
        assert_vec3_approx(targets[0].positions[5], [0.0, 0.0, 2.0]);
        let exported = export_gltf_json(&asset).expect("export multi primitive morph");
        let reparsed = parse_gltf_json(&exported).expect("reparse multi primitive morph");
        assert_eq!(reparsed, asset);
    }

    fn assert_morph_rejects_invalid_target_layout() {
        // Extra attribute in a morph target.
        let mut doc = TestDoc::new();
        let target = doc.add_f32_accessor("VEC3", &[0.0; 9]);
        let mesh = format!(
            r#"{{"primitives":[{{"attributes":{{"POSITION":0}},"targets":[{{"POSITION":{target},"COLOR_0":0}}]}}]}}"#
        );
        let text = doc.finish_with_mesh(&mesh, "");
        assert!(matches!(
            parse_gltf_json(&text).expect_err("extra morph attribute"),
            GltfError::InvalidMorphTarget(_)
        ));

        // Missing POSITION in morph target.
        let mut doc = TestDoc::new();
        let quant = doc.add_f32_accessor("VEC3", &[0.0; 9]);
        let mesh = format!(
            r#"{{"primitives":[{{"attributes":{{"POSITION":0}},"targets":[{{"NORMAL":{quant}}}]}}]}}"#
        );
        let text = doc.finish_with_mesh(&mesh, "");
        assert!(matches!(
            parse_gltf_json(&text).expect_err("missing morph POSITION"),
            GltfError::InvalidMorphTarget(_)
        ));

        // Morph target count mismatch with primitive vertex count.
        let mut doc = TestDoc::new();
        let target = doc.add_f32_accessor("VEC3", &[0.0; 6]);
        let mesh = format!(
            r#"{{"primitives":[{{"attributes":{{"POSITION":0}},"targets":[{{"POSITION":{target}}}]}}]}}"#
        );
        let text = doc.finish_with_mesh(&mesh, "");
        assert!(matches!(
            parse_gltf_json(&text).expect_err("morph count mismatch"),
            GltfError::InvalidMorphTarget(_)
        ));

        // Wrong morph attribute type (TANGENT must be VEC4).
        let mut doc = TestDoc::new();
        let target = doc.add_f32_accessor("VEC3", &[0.0; 9]);
        let mesh = format!(
            r#"{{"primitives":[{{"attributes":{{"POSITION":0}},"targets":[{{"TANGENT":{target},"POSITION":0}}]}}]}}"#
        );
        let text = doc.finish_with_mesh(&mesh, "");
        assert!(matches!(
            parse_gltf_json(&text).expect_err("VEC3 morph tangent"),
            GltfError::InvalidAccessor(_)
        ));
    }

    fn assert_morph_accepts_vec4_tangent_and_rejects_nonfinite() {
        // VEC4 TANGENT morph target is accepted.
        let mut doc = TestDoc::new();
        let target = doc.add_f32_accessor("VEC4", &[0.0; 12]);
        let mesh = format!(
            r#"{{"primitives":[{{"attributes":{{"POSITION":0}},"targets":[{{"TANGENT":{target},"POSITION":0}}]}}]}}"#
        );
        let text = doc.finish_with_mesh(&mesh, "");
        let asset = parse_gltf_json(&text).expect("VEC4 tangent morph is valid");
        assert_eq!(
            asset.morph_targets[0][0].tangents.as_ref().map(Vec::len),
            Some(3)
        );

        // Non-finite morph delta.
        let mut doc = TestDoc::new();
        let target = doc.add_f32_accessor(
            "VEC3",
            &[0.0, f32::INFINITY, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        );
        let mesh = format!(
            r#"{{"primitives":[{{"attributes":{{"POSITION":0}},"targets":[{{"POSITION":{target}}}]}}]}}"#
        );
        let text = doc.finish_with_mesh(&mesh, "");
        assert!(matches!(
            parse_gltf_json(&text).expect_err("non-finite morph delta"),
            GltfError::NonFinite(_)
        ));
    }

    fn assert_morph_rejects_invalid_weights() {
        // Weights count mismatch.
        let mut doc = TestDoc::new();
        let target = doc.add_f32_accessor("VEC3", &[0.0; 9]);
        let mesh = format!(
            r#"{{"weights":[0.1,0.2],"primitives":[{{"attributes":{{"POSITION":0}},"targets":[{{"POSITION":{target}}}]}}]}}"#
        );
        let text = doc.finish_with_mesh(&mesh, "");
        assert!(matches!(
            parse_gltf_json(&text).expect_err("weights count mismatch"),
            GltfError::InvalidMorphTarget(_)
        ));

        // Weight out of range.
        let mut doc = TestDoc::new();
        let target = doc.add_f32_accessor("VEC3", &[0.0; 9]);
        let mesh = format!(
            r#"{{"weights":[1.5],"primitives":[{{"attributes":{{"POSITION":0}},"targets":[{{"POSITION":{target}}}]}}]}}"#
        );
        let text = doc.finish_with_mesh(&mesh, "");
        assert!(matches!(
            parse_gltf_json(&text).expect_err("weight out of range"),
            GltfError::InvalidMorphTarget(_)
        ));

        // Weights without targets.
        let doc = TestDoc::new();
        let mesh = r#"{"weights":[0.5],"primitives":[{"attributes":{"POSITION":0}}]}"#;
        let text = doc.finish_with_mesh(mesh, "");
        assert!(matches!(
            parse_gltf_json(&text).expect_err("weights without targets"),
            GltfError::InvalidMorphTarget(_)
        ));
    }

    fn assert_morph_rejects_inconsistent_primitives_and_limits() {
        // Inconsistent target count across primitives.
        let mut doc = TestDoc::new();
        let target = doc.add_f32_accessor("VEC3", &[0.0; 9]);
        let mesh = format!(
            r#"{{"primitives":[{{"attributes":{{"POSITION":0}},"targets":[{{"POSITION":{target}}}]}},{{"attributes":{{"POSITION":0}}}}]}}"#
        );
        let text = doc.finish_with_mesh(&mesh, "");
        assert!(matches!(
            parse_gltf_json(&text).expect_err("inconsistent target count"),
            GltfError::InvalidMorphTarget(_)
        ));

        // Inconsistent NORMAL presence across primitives.
        let mut doc = TestDoc::new();
        let target = doc.add_f32_accessor("VEC3", &[0.0; 9]);
        let normals = doc.add_f32_accessor("VEC3", &[1.0; 9]);
        let mesh = format!(
            r#"{{"primitives":[{{"attributes":{{"POSITION":0}},"targets":[{{"POSITION":{target},"NORMAL":{normals}}}]}},{{"attributes":{{"POSITION":0}},"targets":[{{"POSITION":{target}}}]}}]}}"#
        );
        let text = doc.finish_with_mesh(&mesh, "");
        assert!(matches!(
            parse_gltf_json(&text).expect_err("inconsistent normals"),
            GltfError::InvalidMorphTarget(_)
        ));

        // Limits: max_morph_targets and max_morph_values.
        let asset_text = morph_doc();
        let limits = GltfLimits {
            max_morph_targets: 1,
            ..GltfLimits::default()
        };
        assert!(matches!(
            parse_gltf_json_with_limits(&asset_text, &limits, None).expect_err("target limit"),
            GltfError::LimitExceeded {
                what: "morph targets",
                ..
            }
        ));
        let limits = GltfLimits {
            max_morph_values: 38,
            ..GltfLimits::default()
        };
        assert!(matches!(
            parse_gltf_json_with_limits(&asset_text, &limits, None).expect_err("value limit"),
            GltfError::LimitExceeded {
                what: "morph values",
                ..
            }
        ));
        let limits = GltfLimits {
            max_morph_values: 39,
            ..GltfLimits::default()
        };
        parse_gltf_json_with_limits(&asset_text, &limits, None).expect("exact morph limit");
    }

    #[test]
    fn rejects_invalid_morph_targets_and_weights() {
        assert_morph_rejects_invalid_target_layout();
        assert_morph_accepts_vec4_tangent_and_rejects_nonfinite();
        assert_morph_rejects_invalid_weights();
        assert_morph_rejects_inconsistent_primitives_and_limits();
    }

    #[test]
    fn export_round_trips_morph_targets_gltf_and_glb() {
        let original = parse_gltf_json(&morph_doc()).expect("morph asset");
        let text = export_gltf_json(&original).expect("export morph gltf");
        let json_value = json::parse(&text).expect("valid exported json");
        let mesh_json = &json_value
            .get("meshes")
            .and_then(Json::as_array)
            .and_then(|meshes| meshes.first())
            .expect("mesh");
        let weights = json_numbers(
            mesh_json
                .get("weights")
                .and_then(Json::as_array)
                .expect("mesh weights"),
        );
        assert_eq!(weights, vec![0.25, 0.75]);
        let primitive = mesh_json
            .get("primitives")
            .and_then(Json::as_array)
            .and_then(|primitives| primitives.first())
            .expect("primitive");
        let targets = primitive
            .get("targets")
            .and_then(Json::as_array)
            .expect("primitive targets");
        assert_eq!(targets.len(), 2);
        assert!(targets[0].get("POSITION").is_some());
        assert!(targets[0].get("NORMAL").is_some());
        assert!(targets[0].get("TANGENT").is_some());
        assert!(targets[1].get("POSITION").is_some());
        assert!(targets[1].get("NORMAL").is_none());
        assert!(targets[1].get("TANGENT").is_none());
        let reparsed = parse_gltf_json(&text).expect("reparse morph gltf");
        assert_eq!(reparsed, original);
        assert_eq!(export_gltf_json(&original).expect("again"), text);

        let glb = export_glb(&original).expect("export morph glb");
        let from_glb = load_gltf_bytes(&glb, Path::new(".")).expect("load morph glb");
        assert_eq!(from_glb, original);
    }

    #[test]
    fn export_rejects_invalid_morph_targets_and_weights() {
        let original = parse_gltf_json(&morph_doc()).expect("morph asset");
        let mut bad = original.clone();
        if let Some(target) = bad.morph_targets[0].get_mut(0) {
            target.positions.pop();
        }
        assert!(matches!(
            export_gltf_json(&bad).expect_err("positions count"),
            GltfError::InvalidMorphTarget(_)
        ));

        let mut bad = original.clone();
        if let Some(target) = bad.morph_targets[0].get_mut(0) {
            target.positions[0][0] = f32::NAN;
        }
        assert!(matches!(
            export_gltf_json(&bad).expect_err("nan delta"),
            GltfError::NonFinite(_)
        ));

        let mut bad = original.clone();
        if let Some(target) = bad.morph_targets[0].get_mut(0) {
            if let Some(normals) = &mut target.normals {
                normals.pop();
            }
        }
        assert!(matches!(
            export_gltf_json(&bad).expect_err("normals count"),
            GltfError::InvalidMorphTarget(_)
        ));

        let mut bad = original.clone();
        if let Some(target) = bad.morph_targets[0].get_mut(0) {
            if let Some(tangents) = &mut target.tangents {
                tangents[0][1] = f32::INFINITY;
            }
        }
        assert!(matches!(
            export_gltf_json(&bad).expect_err("tangent non-finite"),
            GltfError::NonFinite(_)
        ));

        let mut bad = original.clone();
        bad.morph_weights[0][0] = 1.5;
        assert!(matches!(
            export_gltf_json(&bad).expect_err("weight range"),
            GltfError::InvalidMorphTarget(_)
        ));

        let mut bad = original.clone();
        bad.morph_weights[0].pop();
        assert!(matches!(
            export_gltf_json(&bad).expect_err("weights count"),
            GltfError::InvalidMorphTarget(_)
        ));

        let mut bad = original.clone();
        bad.morph_targets.pop();
        assert!(matches!(
            export_gltf_json(&bad).expect_err("morph table mismatch"),
            GltfError::InvalidMorphTarget(_)
        ));

        let limits = GltfLimits {
            max_morph_targets: 1,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&original, &limits).expect_err("target limit"),
            GltfError::LimitExceeded {
                what: "morph targets",
                ..
            }
        ));
        let limits = GltfLimits {
            max_morph_values: 38,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&original, &limits).expect_err("value limit"),
            GltfError::LimitExceeded {
                what: "morph values",
                ..
            }
        ));
        let limits = GltfLimits {
            max_morph_values: 39,
            ..GltfLimits::default()
        };
        export_gltf_json_with_limits(&original, &limits).expect("exact morph limit");
    }

    fn assert_vec4_approx(actual: [f32; 4], expected: [f32; 4]) {
        for (a, e) in actual.into_iter().zip(expected) {
            assert!(approx(a, e), "expected {expected:?}, got {actual:?}");
        }
    }

    fn extra_attribute_doc(attribute_name: &str, accessor_template: &str, raw: &[u8]) -> String {
        let mut doc = TestDoc::new();
        let view = doc.add_view(raw);
        let accessor_json = accessor_template.replace("{VIEW}", &view.to_string());
        let accessor = doc.add_accessor(accessor_json);
        doc.finish_with_mesh(
            &format!(
                r#"{{"primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2,"{attribute_name}":{accessor}}},"indices":3}}]}}"#
            ),
            "",
        )
    }

    #[test]
    fn imports_color0_vec3_vec4_float_and_tangent() {
        let mut doc = TestDoc::new();
        let colors3 =
            doc.add_f32_accessor("VEC3", &[1.0, 0.0, 0.5, 0.25, 0.5, 0.75, 0.0, 0.0, 0.0]);
        let tangents = doc.add_f32_accessor(
            "VEC4",
            &[1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 1.0],
        );
        let text = doc.finish_with_mesh(
            &format!(
                r#"{{"primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2,"COLOR_0":{colors3},"TANGENT":{tangents}}},"indices":3}}]}}"#
            ),
            "",
        );
        let asset = parse_gltf_json(&text).expect("color/tangent vec3");
        let mesh = &asset.meshes[0];
        let colors = mesh.colors().expect("colors");
        assert_eq!(colors.len(), 3);
        assert_vec4_approx(colors[0], [1.0, 0.0, 0.5, 1.0]);
        assert_vec4_approx(colors[1], [0.25, 0.5, 0.75, 1.0]);
        assert_vec4_approx(colors[2], [0.0, 0.0, 0.0, 1.0]);
        let tangent_slice = mesh.tangents().expect("tangents");
        assert_eq!(tangent_slice.len(), 3);
        assert_vec4_approx(tangent_slice[0], [1.0, 0.0, 0.0, 1.0]);
        assert_vec4_approx(tangent_slice[1], [0.0, 1.0, 0.0, -1.0]);
        assert_vec4_approx(tangent_slice[2], [0.0, 0.0, 1.0, 1.0]);

        let mut doc = TestDoc::new();
        let colors4 = doc.add_f32_accessor(
            "VEC4",
            &[0.1, 0.2, 0.3, 0.4, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        );
        let text = doc.finish_with_mesh(
            &format!(
                r#"{{"primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2,"COLOR_0":{colors4}}},"indices":3}}]}}"#
            ),
            "",
        );
        let asset = parse_gltf_json(&text).expect("color vec4");
        let mesh = &asset.meshes[0];
        let colors = mesh.colors().expect("colors");
        assert_vec4_approx(colors[0], [0.1, 0.2, 0.3, 0.4]);
        assert_vec4_approx(colors[1], [1.0, 1.0, 1.0, 1.0]);
        assert_vec4_approx(colors[2], [0.0, 0.0, 0.0, 0.0]);
        assert!(mesh.tangents().is_none());
    }

    #[test]
    fn imports_normalized_ubyte_and_ushort_color0() {
        let ubyte_view = TestDoc::new();
        let mut doc = ubyte_view;
        let raw = [0_u8, 51, 128, 255, 255, 0, 255, 51, 10, 20, 30, 40];
        let view = doc.add_view(&raw);
        let accessor = doc.add_accessor(format!(
            r#"{{"bufferView":{view},"componentType":5121,"normalized":true,"count":3,"type":"VEC4"}}"#
        ));
        let text = doc.finish_with_mesh(
            &format!(
                r#"{{"primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2,"COLOR_0":{accessor}}},"indices":3}}]}}"#
            ),
            "",
        );
        let asset = parse_gltf_json(&text).expect("ubyte colors");
        let colors = asset.meshes[0].colors().expect("colors");
        assert_vec4_approx(colors[0], [0.0, 51.0 / 255.0, 128.0 / 255.0, 1.0]);
        assert_vec4_approx(colors[1], [1.0, 0.0, 1.0, 51.0 / 255.0]);
        assert_vec4_approx(
            colors[2],
            [10.0 / 255.0, 20.0 / 255.0, 30.0 / 255.0, 40.0 / 255.0],
        );

        let mut doc = TestDoc::new();
        let mut raw = Vec::new();
        push_u16(&mut raw, &[0, 32_768, 65_535, 65_535, 0, 16_384, 1, 2, 3]);
        let view = doc.add_view(&raw);
        let accessor = doc.add_accessor(format!(
            r#"{{"bufferView":{view},"componentType":5123,"normalized":true,"count":3,"type":"VEC3"}}"#
        ));
        let text = doc.finish_with_mesh(
            &format!(
                r#"{{"primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2,"COLOR_0":{accessor}}},"indices":3}}]}}"#
            ),
            "",
        );
        let asset = parse_gltf_json(&text).expect("ushort colors");
        let colors = asset.meshes[0].colors().expect("colors");
        assert_vec4_approx(colors[0], [0.0, 32_768.0 / 65_535.0, 1.0, 1.0]);
        assert_vec4_approx(colors[1], [1.0, 0.0, 16_384.0 / 65_535.0, 1.0]);
        assert_vec4_approx(
            colors[2],
            [1.0 / 65_535.0, 2.0 / 65_535.0, 3.0 / 65_535.0, 1.0],
        );
    }

    #[test]
    fn rejects_invalid_color0_and_tangent_attributes() {
        let mut raw_f32 = Vec::new();
        push_f32(&mut raw_f32, &[1.0; 12]);
        let vec4_float = r#"{"bufferView":{VIEW},"componentType":5126,"count":3,"type":"VEC4"}"#;
        let vec3_float = r#"{"bufferView":{VIEW},"componentType":5126,"count":3,"type":"VEC3"}"#;
        let vec2_float = r#"{"bufferView":{VIEW},"componentType":5126,"count":3,"type":"VEC2"}"#;

        // COLOR_0 must be VEC3/VEC4 and FLOAT or normalized UNSIGNED_BYTE/SHORT.
        let mut raw_vec2 = Vec::new();
        push_f32(&mut raw_vec2, &[0.0; 6]);
        assert!(matches!(
            parse_gltf_json(&extra_attribute_doc("COLOR_0", vec2_float, &raw_vec2))
                .expect_err("vec2 color"),
            GltfError::InvalidAccessor(_)
        ));
        let ubyte_raw = [0_u8; 12];
        assert!(matches!(
            parse_gltf_json(&extra_attribute_doc(
                "COLOR_0",
                r#"{"bufferView":{VIEW},"componentType":5121,"count":3,"type":"VEC4"}"#,
                &ubyte_raw
            ))
            .expect_err("unnormalized ubyte"),
            GltfError::InvalidAccessor(_)
        ));
        let uint_raw = [0_u8; 48];
        assert!(matches!(
            parse_gltf_json(&extra_attribute_doc(
                "COLOR_0",
                r#"{"bufferView":{VIEW},"componentType":5125,"normalized":true,"count":3,"type":"VEC4"}"#,
                &uint_raw
            ))
            .expect_err("uint color"),
            GltfError::InvalidAccessor(_)
        ));
        let mut raw_count = Vec::new();
        push_f32(&mut raw_count, &[1.0; 8]);
        assert!(matches!(
            parse_gltf_json(&extra_attribute_doc(
                "COLOR_0",
                r#"{"bufferView":{VIEW},"componentType":5126,"count":2,"type":"VEC4"}"#,
                &raw_count
            ))
            .expect_err("color count"),
            GltfError::InvalidAccessor(_)
        ));

        // Out-of-range and non-finite color values are rejected.
        let mut raw_range = Vec::new();
        push_f32(
            &mut raw_range,
            &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.5, 1.0, 0.0, 0.0, 0.0, 0.0],
        );
        assert!(matches!(
            parse_gltf_json(&extra_attribute_doc("COLOR_0", vec4_float, &raw_range))
                .expect_err("color range"),
            GltfError::InvalidGltf(_)
        ));
        let mut raw_negative = raw_range.clone();
        raw_negative[24..28].copy_from_slice(&(-0.1_f32).to_le_bytes());
        assert!(matches!(
            parse_gltf_json(&extra_attribute_doc("COLOR_0", vec4_float, &raw_negative))
                .expect_err("color negative"),
            GltfError::InvalidGltf(_)
        ));
        let mut raw_nan = raw_f32.clone();
        raw_nan[4..8].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(matches!(
            parse_gltf_json(&extra_attribute_doc("COLOR_0", vec4_float, &raw_nan))
                .expect_err("color nan"),
            GltfError::NonFinite(_)
        ));

        // TANGENT must be VEC4 FLOAT, non-zero xyz, and w == ±1.
        assert!(matches!(
            parse_gltf_json(&extra_attribute_doc("TANGENT", vec3_float, &raw_f32))
                .expect_err("tangent vec3"),
            GltfError::InvalidAccessor(_)
        ));
        let mut raw_tangent = Vec::new();
        push_f32(
            &mut raw_tangent,
            &[1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.5, 0.0, 0.0, 1.0, 1.0],
        );
        assert!(matches!(
            parse_gltf_json(&extra_attribute_doc("TANGENT", vec4_float, &raw_tangent))
                .expect_err("tangent w"),
            GltfError::InvalidGltf(_)
        ));
        let mut raw_zero = raw_f32.clone();
        raw_zero[16..28].copy_from_slice(&[0_u8; 12]);
        assert!(matches!(
            parse_gltf_json(&extra_attribute_doc("TANGENT", vec4_float, &raw_zero))
                .expect_err("tangent zero xyz"),
            GltfError::InvalidGltf(_)
        ));
        let mut raw_count_tangent = Vec::new();
        push_f32(&mut raw_count_tangent, &[1.0; 8]);
        assert!(matches!(
            parse_gltf_json(&extra_attribute_doc(
                "TANGENT",
                r#"{"bufferView":{VIEW},"componentType":5126,"count":2,"type":"VEC4"}"#,
                &raw_count_tangent
            ))
            .expect_err("tangent count"),
            GltfError::InvalidAccessor(_)
        ));
    }

    #[test]
    fn supports_sparse_color0_and_tangent_accessors() {
        let mut doc = TestDoc::new();
        let color_indices_view = doc.add_view(&[1_u8]);
        let mut color_patch = Vec::new();
        push_f32(&mut color_patch, &[0.25, 0.5, 0.75, 1.0]);
        let color_values_view = doc.add_view(&color_patch);
        let sparse_color = doc.add_accessor(format!(
            r#"{{"componentType":5126,"count":3,"type":"VEC4","sparse":{{"count":1,{}}}}}"#,
            sparse_refs(color_indices_view, color_values_view)
        ));
        let tangent_indices_view = doc.add_view(&[0_u8, 1, 2]);
        let mut tangent_patch = Vec::new();
        push_f32(
            &mut tangent_patch,
            &[1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 1.0],
        );
        let tangent_values_view = doc.add_view(&tangent_patch);
        let sparse_tangent = doc.add_accessor(format!(
            r#"{{"componentType":5126,"count":3,"type":"VEC4","sparse":{{"count":3,{}}}}}"#,
            sparse_refs(tangent_indices_view, tangent_values_view)
        ));
        let text = doc.finish_with_mesh(
            &format!(
                r#"{{"primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2,"COLOR_0":{sparse_color},"TANGENT":{sparse_tangent}}},"indices":3}}]}}"#
            ),
            "",
        );
        let asset = parse_gltf_json(&text).expect("sparse color/tangent");
        let mesh = &asset.meshes[0];
        let colors = mesh.colors().expect("colors");
        assert_vec4_approx(colors[0], [0.0, 0.0, 0.0, 0.0]);
        assert_vec4_approx(colors[1], [0.25, 0.5, 0.75, 1.0]);
        assert_vec4_approx(colors[2], [0.0, 0.0, 0.0, 0.0]);
        let tangents = mesh.tangents().expect("tangents");
        assert_vec4_approx(tangents[0], [1.0, 0.0, 0.0, 1.0]);
        assert_vec4_approx(tangents[1], [0.0, 1.0, 0.0, -1.0]);
        assert_vec4_approx(tangents[2], [0.0, 0.0, 1.0, 1.0]);
    }

    #[test]
    fn merges_color0_and_tangent_across_primitives_and_rejects_mixed_presence() {
        let mut doc = TestDoc::new();
        let colors_view = doc.add_view(&{
            let mut raw = Vec::new();
            push_f32(
                &mut raw,
                &[1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0],
            );
            raw
        });
        let color_accessor = doc.add_accessor(format!(
            r#"{{"bufferView":{colors_view},"componentType":5126,"count":3,"type":"VEC4"}}"#
        ));
        let tangents_view = doc.add_view(&{
            let mut raw = Vec::new();
            push_f32(
                &mut raw,
                &[1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 1.0],
            );
            raw
        });
        let tangent_accessor = doc.add_accessor(format!(
            r#"{{"bufferView":{tangents_view},"componentType":5126,"count":3,"type":"VEC4"}}"#
        ));
        let both = doc.finish_with_mesh(
            &format!(
                r#"{{"primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2,"COLOR_0":{color_accessor},"TANGENT":{tangent_accessor}}},"indices":3}},{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2,"COLOR_0":{color_accessor},"TANGENT":{tangent_accessor}}},"indices":3}}]}}"#
            ),
            "",
        );
        let asset = parse_gltf_json(&both).expect("merged attributes");
        let mesh = &asset.meshes[0];
        assert_eq!(mesh.vertices.len(), 6);
        assert_eq!(mesh.colors().expect("colors").len(), 6);
        assert_eq!(mesh.tangents().expect("tangents").len(), 6);
        assert_vec4_approx(mesh.colors().expect("colors")[3], [1.0, 0.0, 0.0, 1.0]);
        assert_vec4_approx(mesh.tangents().expect("tangents")[4], [0.0, 1.0, 0.0, -1.0]);
        assert_eq!(asset.primitive_ranges[0].len(), 2);
        assert_eq!(asset.primitive_ranges[0][1].vertex_start, 3);

        // COLOR_0 present on only one primitive is an explicit inconsistency error.
        let mixed_colors = doc.finish_with_mesh(
            &format!(
                r#"{{"primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2,"COLOR_0":{color_accessor}}},"indices":3}},{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2}},"indices":3}}]}}"#
            ),
            "",
        );
        assert!(matches!(
            parse_gltf_json(&mixed_colors).expect_err("mixed colors"),
            GltfError::InvalidGltf(message) if message.contains("COLOR_0")
        ));
        let mixed_tangents = doc.finish_with_mesh(
            &format!(
                r#"{{"primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2,"TANGENT":{tangent_accessor}}},"indices":3}},{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2}},"indices":3}}]}}"#
            ),
            "",
        );
        assert!(matches!(
            parse_gltf_json(&mixed_tangents).expect_err("mixed tangents"),
            GltfError::InvalidGltf(message) if message.contains("TANGENT")
        ));
    }

    fn colored_triangle_mesh() -> MeshAsset {
        let d = std::f32::consts::FRAC_1_SQRT_2;
        MeshAsset::new(
            vec![
                Vertex3::new([0.0, 0.0, 0.0], [0.0, 0.0]),
                Vertex3::new([1.0, 0.0, 0.0], [1.0, 0.0]),
                Vertex3::new([0.0, 1.0, 0.0], [0.0, 1.0]),
            ],
            vec![0, 1, 2],
        )
        .expect("mesh")
        .with_normals(vec![[0.0, 0.0, 1.0]; 3])
        .expect("normals")
        .with_colors(vec![
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 0.5],
            [0.0, 0.0, 1.0, 0.0],
        ])
        .expect("colors")
        .with_tangents(vec![
            [d, d, 0.0, 1.0],
            [0.0, 1.0, 0.0, -1.0],
            [0.0, 0.0, 1.0, 1.0],
        ])
        .expect("tangents")
    }

    #[test]
    fn export_round_trips_colors_and_tangents_gltf_and_glb() {
        let mesh = colored_triangle_mesh();
        let asset = GltfAsset::from_mesh(&mesh, "Цветной треугольник").expect("from_mesh");
        let text = export_gltf_json(&asset).expect("export gltf");
        let value = json::parse(&text).expect("json");
        let primitives = value
            .get("meshes")
            .and_then(Json::as_array)
            .and_then(|meshes| meshes.first())
            .and_then(|mesh| mesh.get("primitives"))
            .and_then(Json::as_array)
            .expect("primitives");
        let attributes = primitives[0].get("attributes").expect("attributes");
        let accessors = value
            .get("accessors")
            .and_then(Json::as_array)
            .expect("accessors");
        for name in ["COLOR_0", "TANGENT"] {
            let index = attributes
                .get(name)
                .and_then(Json::as_u64)
                .expect("attribute index") as usize;
            let accessor = &accessors[index];
            assert_eq!(accessor.get("type").and_then(Json::as_str), Some("VEC4"));
            assert_eq!(
                accessor.get("componentType").and_then(Json::as_u64),
                Some(u64::from(COMPONENT_FLOAT))
            );
            assert_eq!(accessor.get("count").and_then(Json::as_u64), Some(3));
            assert!(accessor.get("normalized").is_none());
        }
        let reparsed = parse_gltf_json(&text).expect("reparse gltf");
        let out = &reparsed.meshes[0];
        assert_eq!(out.vertices, mesh.vertices);
        assert_eq!(out.normals(), mesh.normals());
        assert_eq!(out.colors(), mesh.colors());
        assert_eq!(out.tangents(), mesh.tangents());

        let glb = export_glb(&asset).expect("export glb");
        let from_glb = load_gltf_bytes(&glb, Path::new(".")).expect("load glb");
        assert_eq!(from_glb, reparsed);
        let glb_mesh = &from_glb.meshes[0];
        assert_eq!(glb_mesh.colors(), mesh.colors());
        assert_eq!(glb_mesh.tangents(), mesh.tangents());
        // Re-export is deterministic and byte-stable.
        assert_eq!(export_gltf_json(&reparsed).expect("re-export"), text);
    }

    #[test]
    fn export_without_colors_and_tangents_keeps_legacy_attributes() {
        let original = sample_export_asset();
        let text = export_gltf_json(&original).expect("export");
        let value = json::parse(&text).expect("json");
        let attributes = value
            .get("meshes")
            .and_then(Json::as_array)
            .and_then(|meshes| meshes.first())
            .and_then(|mesh| mesh.get("primitives"))
            .and_then(Json::as_array)
            .and_then(|primitives| primitives.first())
            .and_then(|primitive| primitive.get("attributes"))
            .expect("attributes");
        assert!(attributes.get("COLOR_0").is_none());
        assert!(attributes.get("TANGENT").is_none());
        assert_eq!(
            value
                .get("accessors")
                .and_then(Json::as_array)
                .map_or(0, <[_]>::len),
            4
        );

        let plain = MeshAsset::new(
            vec![
                Vertex3::new([0.0, 0.0, 0.0], [0.0, 0.0]),
                Vertex3::new([1.0, 0.0, 0.0], [1.0, 0.0]),
                Vertex3::new([0.0, 1.0, 0.0], [0.0, 1.0]),
            ],
            vec![0, 1, 2],
        )
        .expect("plain mesh");
        let asset = GltfAsset::from_mesh(&plain, "plain").expect("from_mesh plain");
        let text = export_gltf_json(&asset).expect("export plain");
        let value = json::parse(&text).expect("plain json");
        let attributes = value
            .get("meshes")
            .and_then(Json::as_array)
            .and_then(|meshes| meshes.first())
            .and_then(|mesh| mesh.get("primitives"))
            .and_then(Json::as_array)
            .and_then(|primitives| primitives.first())
            .and_then(|primitive| primitive.get("attributes"))
            .expect("plain attributes");
        assert!(attributes.get("COLOR_0").is_none());
        assert!(attributes.get("TANGENT").is_none());
        assert!(attributes.get("NORMAL").is_none());
        assert!(attributes.get("POSITION").is_some());
        assert!(attributes.get("TEXCOORD_0").is_some());
    }

    #[test]
    fn export_counts_color_and_tangent_accessors_against_limits() {
        let mesh = colored_triangle_mesh();
        let asset = GltfAsset::from_mesh(&mesh, "attr").expect("from_mesh");
        // POSITION, NORMAL, TEXCOORD_0, COLOR_0, TANGENT, indices = 6 accessors.
        let limits = GltfLimits {
            max_accessors: 5,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&asset, &limits).expect_err("accessor limit"),
            GltfError::LimitExceeded {
                what: "accessors",
                value: 6,
                limit: 5
            }
        ));
        let limits = GltfLimits {
            max_buffer_views: 5,
            ..GltfLimits::default()
        };
        assert!(matches!(
            export_gltf_json_with_limits(&asset, &limits).expect_err("view limit"),
            GltfError::LimitExceeded {
                what: "bufferViews",
                value: 6,
                limit: 5
            }
        ));
        let limits = GltfLimits {
            max_accessors: 6,
            max_buffer_views: 6,
            ..GltfLimits::default()
        };
        export_gltf_json_with_limits(&asset, &limits).expect("exact accessor limit");
    }
}
