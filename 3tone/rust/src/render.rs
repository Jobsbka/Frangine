//! Graphics-independent camera math and renderer API contracts.

use std::collections::BTreeMap;
use std::fmt;

use crate::assets::{MeshAsset, TextureAsset};
use crate::ga::{GaError, Motor};
use crate::material::PbrMaterialParams;
use crate::ogon::{OgonDocument, OgonError, OgonMetadata, OgonNode, OgonValue, OGON_VERSION};
use crate::particles::ParticleInstance;
use crate::resource::ResourceHandle;
use crate::shader::{SKINNED_MAX_INFLUENCES, SKINNED_MAX_JOINTS};
use crate::skinning::{SkinWeights, LEGACY_INFLUENCES, MAX_INFLUENCES};
use crate::ui_core::UiDrawList;

/// Maximum particle instances accepted by a single particle batch.
///
/// This matches the CPU pool ceiling (`particles::MAX_PARTICLES`) but is owned by the
/// render contract so backends can validate without depending on simulation internals.
pub const MAX_PARTICLE_BATCH_CAPACITY: usize = 65_536;

/// Validate a particle batch capacity (`1..=MAX_PARTICLE_BATCH_CAPACITY`).
pub(crate) fn validate_particle_batch_capacity(capacity: usize) -> Result<(), String> {
    if capacity == 0 || capacity > MAX_PARTICLE_BATCH_CAPACITY {
        return Err(format!(
            "particle batch capacity must be in 1..={MAX_PARTICLE_BATCH_CAPACITY}, got {capacity}"
        ));
    }
    Ok(())
}

/// Validate one particle instance and return a normalized copy.
///
/// Position, size, rotation and color must be finite; size must be >= 0.
/// Color components are clamped to `0..=1`.
pub(crate) fn normalize_particle_instance(
    instance: &ParticleInstance,
    index: usize,
) -> Result<ParticleInstance, String> {
    if !instance.position.iter().all(|value| value.is_finite()) {
        return Err(format!("particle {index} has a non-finite position"));
    }
    if !instance.size.is_finite() || instance.size < 0.0 {
        return Err(format!("particle {index} has an invalid size"));
    }
    if !instance.rotation.is_finite() {
        return Err(format!("particle {index} has a non-finite rotation"));
    }
    if !instance.color.iter().all(|value| value.is_finite()) {
        return Err(format!("particle {index} has a non-finite color"));
    }
    let mut color = instance.color;
    for channel in &mut color {
        *channel = channel.clamp(0.0, 1.0);
    }
    Ok(ParticleInstance {
        position: instance.position,
        size: instance.size,
        rotation: instance.rotation,
        color,
    })
}

/// Number of `f32` values per instance in the GPU instancing buffer:
/// center(3) + color(4) + params(size, rotation, reserved=0) = 10.
pub(crate) const PARTICLE_INSTANCE_ATTR_FLOATS: usize = 10;

/// Pack particle instances into a per-instance GPU attribute buffer.
///
/// Layout per instance: `[center.xyz, color.rgba, params(size, rotation, 0.0)]`.
/// This is the buffer consumed by the instanced billboard shader with
/// `glVertexAttribDivisor(..., 1)`. Validation is performed before any write so
/// callers can keep the previous buffer on error. Returns the number of floats
/// written (`particles.len() * PARTICLE_INSTANCE_ATTR_FLOATS`).
pub(crate) fn fill_particle_instance_attributes(
    out: &mut [f32],
    particles: &[ParticleInstance],
) -> Result<usize, String> {
    let required = particles
        .len()
        .checked_mul(PARTICLE_INSTANCE_ATTR_FLOATS)
        .ok_or_else(|| "particle instance buffer size overflow".to_string())?;
    if out.len() < required {
        return Err(format!(
            "particle instance buffer is too small: need {required} floats, got {}",
            out.len()
        ));
    }
    // Validation pass first (transactional).
    for (index, instance) in particles.iter().enumerate() {
        let _ = normalize_particle_instance(instance, index)?;
    }
    let mut cursor = 0usize;
    for (index, instance) in particles.iter().enumerate() {
        let normalized = normalize_particle_instance(instance, index)?;
        out[cursor] = normalized.position[0];
        out[cursor + 1] = normalized.position[1];
        out[cursor + 2] = normalized.position[2];
        out[cursor + 3] = normalized.color[0];
        out[cursor + 4] = normalized.color[1];
        out[cursor + 5] = normalized.color[2];
        out[cursor + 6] = normalized.color[3];
        out[cursor + 7] = normalized.size;
        out[cursor + 8] = normalized.rotation;
        out[cursor + 9] = 0.0;
        cursor += PARTICLE_INSTANCE_ATTR_FLOATS;
    }
    Ok(required)
}

/// Column-major 4x4 matrix with 16 elements.
pub type Mat4 = [f32; 16];
/// 3D vector or point in mesh/world space.
pub type Vec3 = [f32; 3];

/// Optional glTF-compatible PBR texture maps attached to a [`Material`].
///
/// Channel conventions follow glTF 2.0: `metallic_roughness` samples roughness from the
/// green channel and metallic from the blue channel, `emissive` samples RGB radiance, and
/// `occlusion` samples ambient occlusion from the red channel. A non-empty slot set is only
/// valid together with [`Material::pbr`]; backends reject maps on a material without
/// validated PBR parameters and reject handles that were not uploaded beforehand. Normal
/// maps are not part of this contract because tangent generation is not available.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PbrTextureSlots {
    /// glTF metallic-roughness map (`G = roughness`, `B = metallic`).
    pub metallic_roughness: Option<ResourceHandle>,
    /// glTF emissive map (`RGB` emissive radiance).
    pub emissive: Option<ResourceHandle>,
    /// glTF occlusion map (`R` ambient occlusion).
    pub occlusion: Option<ResourceHandle>,
}

impl PbrTextureSlots {
    /// Whether no PBR texture map is bound.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.metallic_roughness.is_none() && self.emissive.is_none() && self.occlusion.is_none()
    }

    /// All configured handles in deterministic `(metallic_roughness, emissive, occlusion)`
    /// order.
    #[must_use]
    pub fn handles(self) -> [Option<ResourceHandle>; 3] {
        [self.metallic_roughness, self.emissive, self.occlusion]
    }
}

/// CPU-side material description uploaded to a renderer backend by handle. Backends own
/// the corresponding device objects and must reject stale handles on draw. When a texture
/// handle is present the backend validates that it was uploaded before the material.
///
/// When [`Material::pbr`] is `Some`, backends select the metallic-roughness PBR lit
/// shader and upload `base_color` (as `u_albedo`), `metallic`, `roughness` and
/// `emissive` from the validated [`PbrMaterialParams`]. Non-skinned
/// [`DrawCommand::DrawIndexed`] uses the PBR material programs; skinned
/// [`DrawCommand::DrawSkinned`] uses the PBR skinned LBS/DQ programs selected by the
/// backend skinning path. If the required PBR program is unavailable the backend
/// returns an explicit typed error instead of silently shading as Lambert. `albedo`
/// mirrors `params.base_color` for the legacy fields and fallback command paths
/// (`DrawPlanarReflection`, `DrawParticles`).
///
/// [`Material::pbr_textures`] optionally binds glTF-style metallic-roughness, emissive
/// and occlusion maps on top of the PBR parameters. Non-empty maps require `pbr` to be
/// present; the per-channel formulas are documented on the PBR shader constructors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Material {
    /// Linear RGBA albedo colour.
    pub albedo: [f32; 4],
    /// Optional texture handle uploaded before the material.
    pub texture: Option<ResourceHandle>,
    /// Optional validated metallic-roughness PBR parameters.
    pub pbr: Option<PbrMaterialParams>,
    /// Optional glTF-compatible PBR texture maps (requires `pbr` when non-empty).
    pub pbr_textures: PbrTextureSlots,
}

impl Material {
    /// Create a material with finite albedo and no texture.
    pub fn new(albedo: [f32; 4]) -> Result<Self, String> {
        if !albedo.iter().all(|component| component.is_finite()) {
            return Err("material albedo must be finite".into());
        }
        Ok(Self {
            albedo,
            texture: None,
            pbr: None,
            pbr_textures: PbrTextureSlots::default(),
        })
    }

    /// Create a material with finite albedo and an optional texture handle.
    pub fn with_texture(albedo: [f32; 4], texture: ResourceHandle) -> Result<Self, String> {
        let mut material = Self::new(albedo)?;
        material.texture = Some(texture);
        Ok(material)
    }

    /// Create a validated PBR material with no texture.
    ///
    /// `albedo` is set to `params.base_color`. Every field of `params` is validated
    /// (`base_color` in `[0, 1]`, `metallic` in `[0, 1]`, `roughness` in
    /// `[0.04, 1]`, non-negative finite `emissive`, optional finite non-negative
    /// `normal_scale`, optional `occlusion_strength` in `[0, 1]`).
    pub fn pbr(params: PbrMaterialParams) -> Result<Self, String> {
        validate_material_pbr(&params)?;
        Ok(Self {
            albedo: params.base_color,
            texture: None,
            pbr: Some(params),
            pbr_textures: PbrTextureSlots::default(),
        })
    }

    /// Create a validated PBR material bound to a texture handle uploaded beforehand.
    pub fn with_pbr_texture(
        params: PbrMaterialParams,
        texture: ResourceHandle,
    ) -> Result<Self, String> {
        let mut material = Self::pbr(params)?;
        material.texture = Some(texture);
        Ok(material)
    }

    /// Attach validated PBR parameters to an existing material (for example after
    /// [`Material::with_texture`]). `albedo` is synchronised with `params.base_color`
    /// so the legacy albedo field and the PBR base colour cannot diverge.
    pub fn with_pbr(mut self, params: PbrMaterialParams) -> Result<Self, String> {
        validate_material_pbr(&params)?;
        self.albedo = params.base_color;
        self.pbr = Some(params);
        Ok(self)
    }

    /// Attach glTF-compatible PBR texture maps to an existing PBR material.
    ///
    /// Empty slots are accepted on any material (matching the default state); a non-empty
    /// slot set requires [`Material::pbr`] to be present and otherwise returns an error
    /// without mutating the material. The backend validates that every handle was uploaded
    /// before the material.
    pub fn with_pbr_textures(mut self, textures: PbrTextureSlots) -> Result<Self, String> {
        if !textures.is_empty() && self.pbr.is_none() {
            return Err("PBR texture maps require material pbr parameters".into());
        }
        self.pbr_textures = textures;
        Ok(self)
    }

    /// Attach a glTF metallic-roughness map (`G = roughness`, `B = metallic`).
    ///
    /// Requires [`Material::pbr`] to be present.
    pub fn with_pbr_metallic_roughness_texture(
        mut self,
        texture: ResourceHandle,
    ) -> Result<Self, String> {
        self.require_pbr_for_texture_map()?;
        self.pbr_textures.metallic_roughness = Some(texture);
        Ok(self)
    }

    /// Attach a glTF emissive map (`RGB` emissive factor multiplier).
    ///
    /// Requires [`Material::pbr`] to be present.
    pub fn with_pbr_emissive_texture(mut self, texture: ResourceHandle) -> Result<Self, String> {
        self.require_pbr_for_texture_map()?;
        self.pbr_textures.emissive = Some(texture);
        Ok(self)
    }

    /// Attach a glTF occlusion map (`R` ambient occlusion multiplier).
    ///
    /// Requires [`Material::pbr`] to be present.
    pub fn with_pbr_occlusion_texture(mut self, texture: ResourceHandle) -> Result<Self, String> {
        self.require_pbr_for_texture_map()?;
        self.pbr_textures.occlusion = Some(texture);
        Ok(self)
    }

    fn require_pbr_for_texture_map(&self) -> Result<(), String> {
        if self.pbr.is_none() {
            return Err("PBR texture maps require material pbr parameters".into());
        }
        Ok(())
    }
}

fn validate_material_pbr(params: &PbrMaterialParams) -> Result<(), String> {
    params
        .validate()
        .map_err(|error| format!("invalid material pbr parameters: {error}"))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
/// Errors produced by camera pose and projection updates.
pub enum CameraError {
    /// Projection parameters are invalid or degenerate.
    InvalidProjection,
    /// View pose is non-finite, degenerate, or not a rigid transform.
    DegenerateView,
}
impl fmt::Display for CameraError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "camera error: {self:?}")
    }
}
impl std::error::Error for CameraError {}

/// Error converting a renderable's GA motor pose into the GPU-boundary model matrix.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TransformError {
    /// The stored motor is not a usable rigid pose for matrix conversion.
    InvalidPose(GaError),
    /// Pose conversion overflowed `f32` range or produced a non-finite matrix entry.
    NonFiniteMatrix,
}
impl fmt::Display for TransformError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPose(error) => write!(f, "invalid motor pose: {error}"),
            Self::NonFiniteMatrix => f.write_str("motor pose produces a non-finite model matrix"),
        }
    }
}
impl std::error::Error for TransformError {}

/// Camera with a `PGA3D` motor pose mapping camera-local coordinates to world space.
///
/// The local frame follows the OpenGL convention: right `+X`, up `+Y`, forward `-Z`.
/// The cached `view` matrix is the GPU-boundary inverse of the pose and the projection
/// remains a matrix; the motor is the single source of truth for camera placement.
#[derive(Clone, Debug, PartialEq)]
pub struct Camera {
    pose: Motor,
    view: Mat4,
    projection: Mat4,
}
impl Default for Camera {
    fn default() -> Self {
        Self {
            pose: Motor::identity(),
            view: identity(),
            projection: identity(),
        }
    }
}
impl Camera {
    /// Camera-to-world pose motor. Local forward is `-Z`, up is `+Y`, right is `+X`.
    #[must_use]
    pub fn pose(&self) -> Motor {
        self.pose
    }

    /// Replace the camera pose atomically after validating that it produces a finite
    /// rigid view transform. On error the previous pose and view remain unchanged.
    pub fn set_pose(&mut self, pose: Motor) -> Result<(), CameraError> {
        let view = view_from_pose(&pose)?;
        self.pose = pose;
        self.view = view;
        Ok(())
    }

    #[must_use]
    /// Return the cached column-major view matrix.
    pub fn view(&self) -> &Mat4 {
        &self.view
    }
    #[must_use]
    /// Return the cached column-major projection matrix.
    pub fn projection(&self) -> &Mat4 {
        &self.projection
    }

    /// Set a perspective projection with vertical field of view in radians (0..pi), positive aspect, and `0 < near < far`.
    pub fn set_perspective(
        &mut self,
        fov_y_radians: f32,
        aspect: f32,
        near: f32,
        far: f32,
    ) -> Result<(), CameraError> {
        if !fov_y_radians.is_finite()
            || !aspect.is_finite()
            || !near.is_finite()
            || !far.is_finite()
            || fov_y_radians <= 0.0
            || fov_y_radians >= std::f32::consts::PI
            || aspect <= 0.0
            || near <= 0.0
            || far <= near
        {
            return Err(CameraError::InvalidProjection);
        }
        let tangent = (fov_y_radians * 0.5).tan();
        if !tangent.is_finite() || tangent == 0.0 {
            return Err(CameraError::InvalidProjection);
        }
        let mut matrix = [0.0; 16];
        matrix[0] = 1.0 / (aspect * tangent);
        matrix[5] = 1.0 / tangent;
        matrix[10] = -(far + near) / (far - near);
        matrix[11] = -1.0;
        matrix[14] = -(2.0 * far * near) / (far - near);
        self.projection = matrix;
        Ok(())
    }

    /// Point the camera at `center` from `eye` with the given up direction, updating pose and view atomically.
    pub fn look_at(&mut self, eye: Vec3, center: Vec3, up: Vec3) -> Result<(), CameraError> {
        if !eye
            .iter()
            .chain(center.iter())
            .chain(up.iter())
            .all(|v| v.is_finite())
        {
            return Err(CameraError::DegenerateView);
        }
        let forward = normalize(sub(center, eye)).ok_or(CameraError::DegenerateView)?;
        let side = normalize(cross(forward, up)).ok_or(CameraError::DegenerateView)?;
        let corrected_up = cross(side, forward);
        // Column-major camera-to-world frame: local +X right, +Y up, +Z backward.
        let pose_matrix = [
            side[0],
            side[1],
            side[2],
            0.0,
            corrected_up[0],
            corrected_up[1],
            corrected_up[2],
            0.0,
            -forward[0],
            -forward[1],
            -forward[2],
            0.0,
            eye[0],
            eye[1],
            eye[2],
            1.0,
        ];
        let pose = Motor::from_matrix(pose_matrix).map_err(|_| CameraError::DegenerateView)?;
        let view = view_from_pose(&pose)?;
        self.pose = pose;
        self.view = view;
        Ok(())
    }
}

fn view_from_pose(pose: &Motor) -> Result<Mat4, CameraError> {
    if !pose.multivector().is_finite() {
        return Err(CameraError::DegenerateView);
    }
    let inverse = pose.inverse().map_err(|_| CameraError::DegenerateView)?;
    let view = inverse
        .to_matrix()
        .map_err(|_| CameraError::DegenerateView)?;
    if !view.iter().all(|value| value.is_finite()) {
        return Err(CameraError::DegenerateView);
    }
    Ok(view)
}

#[must_use]
/// Return the 4x4 identity matrix.
pub const fn identity() -> Mat4 {
    [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]
}
fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn normalize(v: Vec3) -> Option<Vec3> {
    let length = dot(v, v).sqrt();
    if !length.is_finite() || length <= f32::EPSILON {
        None
    } else {
        Some([v[0] / length, v[1] / length, v[2] / length])
    }
}

/// Floats in one legacy GPU skinning attribute block (`vec4`: four joints or four weights).
pub(crate) const SKIN_ATTRIBUTE_BLOCK_FLOATS: usize = LEGACY_INFLUENCES;

/// Number of `vec4` skinning attribute blocks uploaded per vertex.
///
/// Two blocks cover [`MAX_INFLUENCES`] = 8 influences: block 0 maps to
/// `a_joints`/`a_weights` and block 1 to `a_joints2`/`a_weights2`. Legacy
/// four-influence vertices keep zero weights in block 1.
pub(crate) const SKIN_ATTRIBUTE_BLOCKS: usize = MAX_INFLUENCES / SKIN_ATTRIBUTE_BLOCK_FLOATS;

/// Total floats per vertex across both joint and weight skinning streams (16).
pub(crate) const SKIN_VERTEX_ATTRIBUTE_FLOATS: usize = MAX_INFLUENCES * 2;

const _: () = assert!(MAX_INFLUENCES == SKINNED_MAX_INFLUENCES);
const _: () = assert!(SKIN_ATTRIBUTE_BLOCKS == 2);
const _: () = assert!(MAX_INFLUENCES == SKIN_ATTRIBUTE_BLOCK_FLOATS * SKIN_ATTRIBUTE_BLOCKS);

/// Flat per-vertex skinning attributes split into the two legacy `vec4` blocks.
///
/// Each stream is tightly packed (`vertex_count * 4` `f32` values) for
/// `glVertexAttribPointer(..., 4, GL_FLOAT, 0, 0, stream)`. Unused influence
/// slots carry joint `0.0` and weight `0.0`, so legacy four-influence data
/// uploads a zero-filled second block that contributes nothing in the shader.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct PackedSkinAttributes {
    pub joints0: Vec<f32>,
    pub weights0: Vec<f32>,
    pub joints1: Vec<f32>,
    pub weights1: Vec<f32>,
}

/// Pack canonical [`SkinWeights`] into the four GPU attribute streams.
///
/// Deterministic and bounded to `weights.len() * 4` floats per stream. This
/// runs only on upload/update paths, never in the draw hot path.
pub(crate) fn pack_skin_attributes(weights: &[SkinWeights]) -> PackedSkinAttributes {
    let capacity = weights.len().saturating_mul(SKIN_ATTRIBUTE_BLOCK_FLOATS);
    let mut packed = PackedSkinAttributes {
        joints0: Vec::with_capacity(capacity),
        weights0: Vec::with_capacity(capacity),
        joints1: Vec::with_capacity(capacity),
        weights1: Vec::with_capacity(capacity),
    };
    for entry in weights {
        for (&joint, &weight) in entry
            .joints
            .iter()
            .take(LEGACY_INFLUENCES)
            .zip(entry.weights.iter().take(LEGACY_INFLUENCES))
        {
            packed
                .joints0
                .push(if weight > 0.0 { f32::from(joint) } else { 0.0 });
            packed.weights0.push(weight);
        }
        for (&joint, &weight) in entry
            .joints
            .iter()
            .skip(LEGACY_INFLUENCES)
            .zip(entry.weights.iter().skip(LEGACY_INFLUENCES))
        {
            packed
                .joints1
                .push(if weight > 0.0 { f32::from(joint) } else { 0.0 });
            packed.weights1.push(weight);
        }
    }
    packed
}

/// Validate the inputs of [`Renderer::upload_skinned_mesh`] before any backend state changes.
///
/// The mesh must be non-empty with in-range indices, carry one finite normal per vertex
/// (required by the lit skinned standard material), and have one canonical
/// [`SkinWeights`] entry per vertex that passes [`SkinWeights::validate`] against
/// [`SKINNED_MAX_JOINTS`] (up to [`MAX_INFLUENCES`] = 8 influences per vertex).
/// Positions and UVs must be finite. Palette compatibility (joint count and
/// maximum used joint across both influence blocks) is checked at draw time
/// because it depends on the palette resource bound to [`DrawCommand::DrawSkinned`].
pub(crate) fn validate_skinned_mesh(
    mesh: &MeshAsset,
    weights: &[SkinWeights],
) -> Result<(), String> {
    if mesh.vertices.is_empty() || mesh.indices.is_empty() {
        return Err("cannot upload an empty skinned mesh".into());
    }
    if mesh
        .indices
        .iter()
        .any(|&index| index as usize >= mesh.vertices.len())
    {
        return Err("skinned mesh index is out of range".into());
    }
    if weights.len() != mesh.vertices.len() {
        return Err(format!(
            "skinned mesh has {} vertices but {} weight entries",
            mesh.vertices.len(),
            weights.len()
        ));
    }
    for (index, vertex) in mesh.vertices.iter().enumerate() {
        if !vertex.position.iter().all(|value| value.is_finite())
            || !vertex.uv.iter().all(|value| value.is_finite())
        {
            return Err(format!(
                "skinned mesh vertex {index} has a non-finite position or uv"
            ));
        }
    }
    let normals = mesh
        .normals()
        .filter(|normals| normals.len() == mesh.vertices.len());
    let Some(normals) = normals else {
        return Err(
            "skinned mesh requires one normal per vertex for the lit skinned shader".into(),
        );
    };
    for (index, normal) in normals.iter().enumerate() {
        if !normal.iter().all(|value| value.is_finite()) {
            return Err(format!("skinned mesh normal {index} is non-finite"));
        }
    }
    for (index, entry) in weights.iter().enumerate() {
        entry
            .validate(SKINNED_MAX_JOINTS)
            .map_err(|error| format!("invalid skin weights at vertex {index}: {error}"))?;
    }
    Ok(())
}

/// Validate a morphed skinned-mesh vertex update (positions/normals).
///
/// Used by both headless and GL backends before mutating any cached/uploaded state.
pub(crate) fn validate_skinned_mesh_vertex_update(
    expected_vertices: usize,
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
) -> Result<(), String> {
    if expected_vertices == 0 {
        return Err("cannot update vertices for an empty skinned mesh".into());
    }
    if positions.len() != expected_vertices {
        return Err(format!(
            "skinned mesh vertex update has {} positions but mesh expects {expected_vertices}",
            positions.len()
        ));
    }
    if normals.len() != expected_vertices {
        return Err(format!(
            "skinned mesh vertex update has {} normals but mesh expects {expected_vertices}",
            normals.len()
        ));
    }
    for (index, p) in positions.iter().enumerate() {
        if !p.iter().all(|v| v.is_finite()) {
            return Err(format!(
                "skinned mesh morphed position {index} is non-finite"
            ));
        }
    }
    for (index, n) in normals.iter().enumerate() {
        if !n.iter().all(|v| v.is_finite()) {
            return Err(format!("skinned mesh morphed normal {index} is non-finite"));
        }
        let len = (f64::from(n[0]) * f64::from(n[0])
            + f64::from(n[1]) * f64::from(n[1])
            + f64::from(n[2]) * f64::from(n[2]))
        .sqrt();
        if len <= 1.0e-6 {
            return Err(format!("skinned mesh morphed normal {index} is degenerate"));
        }
    }
    Ok(())
}

/// Apply a validated skinned-mesh vertex update to flat `xyz` buffers transactionally.
///
/// `positions` and `normals` are interleaved flat buffers (`vertex_count * 3` floats) owned
/// by a backend. New vertex data is validated and normalized into temporary buffers before
/// swapping, so any error leaves both destination buffers byte-for-byte unchanged.
pub(crate) fn update_skinned_mesh_vertex_buffers(
    vertex_count: usize,
    positions: &mut Vec<f32>,
    normals: &mut Vec<f32>,
    new_positions: &[[f32; 3]],
    new_normals: &[[f32; 3]],
) -> Result<(), String> {
    validate_skinned_mesh_vertex_update(vertex_count, new_positions, new_normals)?;
    let capacity = vertex_count
        .checked_mul(3)
        .ok_or_else(|| "skinned mesh vertex buffer size overflows usize".to_string())?;
    if positions.len() != capacity || normals.len() != capacity {
        return Err(format!(
            "skinned mesh buffers have lengths {}/{} but expected {capacity}",
            positions.len(),
            normals.len()
        ));
    }
    let mut flat_positions = Vec::with_capacity(capacity);
    let mut flat_normals = Vec::with_capacity(capacity);
    for position in new_positions {
        flat_positions.extend_from_slice(position);
    }
    for normal in new_normals {
        let nx = f64::from(normal[0]);
        let ny = f64::from(normal[1]);
        let nz = f64::from(normal[2]);
        let length = (nx * nx + ny * ny + nz * nz).sqrt();
        // Validation above guarantees finite components and a non-degenerate length.
        let inverse = 1.0 / length;
        flat_normals.push((nx * inverse) as f32);
        flat_normals.push((ny * inverse) as f32);
        flat_normals.push((nz * inverse) as f32);
    }
    *positions = flat_positions;
    *normals = flat_normals;
    Ok(())
}

/// Highest joint index with a positive weight in canonical per-vertex skin weights.
pub(crate) fn skinned_max_joint_used(weights: &[SkinWeights]) -> u16 {
    let mut max_joint = 0_u16;
    for entry in weights {
        for (&joint, &weight) in entry.joints.iter().zip(entry.weights.iter()) {
            if weight > 0.0 && joint > max_joint {
                max_joint = joint;
            }
        }
    }
    max_joint
}

/// Convert one palette motor to the column-major GPU-boundary matrix with validation.
///
/// Rejects non-finite motors and conversions that overflow `f32` with a typed message
/// naming the palette slot.
pub(crate) fn motor_to_palette_matrix(motor: &Motor, index: usize) -> Result<Mat4, String> {
    if !motor.multivector().is_finite() {
        return Err(format!("skinned palette joint {index} is non-finite"));
    }
    let matrix = motor.to_matrix().map_err(|error| {
        format!("skinned palette joint {index} cannot become a matrix: {error}")
    })?;
    if !matrix.iter().all(|value| value.is_finite()) {
        return Err(format!(
            "skinned palette joint {index} produced a non-finite matrix"
        ));
    }
    Ok(matrix)
}

/// Validate a palette slice for [`Renderer::upload_skinned_palette`] and
/// [`Renderer::update_skinned_palette`].
///
/// The palette must contain between 1 and [`SKINNED_MAX_JOINTS`] (64) finite unit motors
/// whose GPU-boundary `Motor::to_matrix` conversion stays finite. The 64-joint bound is
/// the GLSL 120/330 uniform-array limit with typed rejection while the CPU skeleton keeps
/// `skeleton::MAX_JOINTS` = 256; larger rigs require the UBO/texture palette extension.
/// Influence count ([`MAX_INFLUENCES`] = 8, two `vec4` blocks) is independent of the
/// joint palette size.
pub(crate) fn validate_skinned_palette(palette: &[Motor]) -> Result<(), String> {
    if palette.is_empty() || palette.len() > SKINNED_MAX_JOINTS {
        return Err(format!(
            "skinned palette joint count {} must be in 1..={SKINNED_MAX_JOINTS}",
            palette.len()
        ));
    }
    for (index, motor) in palette.iter().enumerate() {
        motor_to_palette_matrix(motor, index)?;
    }
    Ok(())
}

/// Backend boundary for API integrations such as OpenGL, Vulkan, or a headless test renderer.
///
/// Resource uploads are explicit so a backend can create device objects on its owning
/// thread and validate stale generational handles before every draw. Backends that only
/// need to replay command streams can keep the default error responses.
pub trait Renderer: Send {
    /// Human-readable graphics backend diagnostics (GL vendor/renderer/version,
    /// shader pipeline availability and fallback reason). Backends without a native
    /// graphics context return `None`; callers may log or overlay the value.
    fn backend_info(&self) -> Option<String> {
        None
    }

    /// Physical framebuffer size of the current native target, when known.
    /// Backends without a window/context return `[0, 0]` so callers can fall
    /// back to a fixed logical viewport.
    fn framebuffer_size(&self) -> [u32; 2] {
        [0, 0]
    }

    /// Begin a frame targeting the given pixel viewport.
    fn begin_frame(&mut self, viewport: [u32; 2]) -> Result<(), String>;
    /// Submit recorded draw commands for the current frame.
    fn submit(&mut self, commands: &[DrawCommand]) -> Result<(), String>;
    /// Finish the current frame and present it.
    fn end_frame(&mut self) -> Result<(), String>;

    /// Submit a UI draw list over the current frame's framebuffer.
    ///
    /// Call after scene commands within a frame and before [`Renderer::end_frame`].
    /// `viewport` is the logical UI coordinate space in pixels used to map top-left UI
    /// coordinates and clip rectangles; it must be non-zero. Backends with a native
    /// target map it onto the physical framebuffer reported by
    /// [`Renderer::framebuffer_size`] (scaling clip rectangles to physical pixels);
    /// other backends draw in `viewport` pixels directly. Batches are drawn strictly
    /// in `list.batches` order with premultiplied alpha blending (source `ONE`,
    /// destination `ONE_MINUS_SRC_ALPHA`), per-batch scissor clipping, and temporary
    /// atlas textures from `atlases` for `Text`/`Sdf` batches. The backend must restore
    /// any pipeline state it borrows and release temporary resources on both success
    /// and failure.
    ///
    /// The default implementation returns an explicit error instead of silently
    /// dropping UI so unsupported backends are visible to the caller. Callers may fall
    /// back to the software reference renderer in [`crate::ui_render`]; headless
    /// software rendering is a separate path and does not use this method.
    fn submit_ui(
        &mut self,
        list: &UiDrawList,
        atlases: &BTreeMap<u32, TextureAsset>,
        viewport: [u32; 2],
    ) -> Result<(), String> {
        let _ = (list, atlases, viewport);
        Err("UI submit is not supported by this renderer".into())
    }

    /// Upload a bind-pose mesh by handle; the default reports unsupported.
    fn upload_mesh(&mut self, _handle: ResourceHandle, _mesh: &MeshAsset) -> Result<(), String> {
        Err("renderer does not support mesh uploads".into())
    }

    /// Upload a bind-pose mesh with per-vertex skin weights for
    /// [`DrawCommand::DrawSkinned`].
    ///
    /// The backend caches precomputed flat vertex/index arrays so the draw path does not
    /// allocate. Implementations must reject empty meshes, out-of-range indices, weight
    /// arrays whose length differs from the vertex count, invalid weights (including joint
    /// indices at or above `MAX_JOINTS`), and meshes without finite per-vertex normals
    /// required by the lit skinned shader. Errors must not leave partial resources.
    fn upload_skinned_mesh(
        &mut self,
        _handle: ResourceHandle,
        _mesh: &MeshAsset,
        _weights: &[SkinWeights],
    ) -> Result<(), String> {
        Err("renderer does not support skinned mesh uploads".into())
    }

    /// Upload a skinning joint palette (`palette[j] = W_j * inv_bind_j` motors) for
    /// [`DrawCommand::DrawSkinned`].
    ///
    /// The palette must contain 1..=`SKINNED_MAX_JOINTS` finite unit motors; backends
    /// convert them once to column-major matrices at the GPU boundary. Validation applies
    /// to the whole slice before any state changes.
    fn upload_skinned_palette(
        &mut self,
        _handle: ResourceHandle,
        _palette: &[Motor],
    ) -> Result<(), String> {
        Err("renderer does not support skinned palette uploads".into())
    }

    /// Update a previously uploaded skinning palette in place.
    ///
    /// The joint count must equal the uploaded palette's joint count; backends overwrite the
    /// existing matrix buffer without reallocating. Validation (length, finite motors,
    /// finite matrix conversion) is transactional: any error leaves the previous palette
    /// unchanged.
    fn update_skinned_palette(
        &mut self,
        _handle: ResourceHandle,
        _palette: &[Motor],
    ) -> Result<(), String> {
        Err("renderer does not support skinned palette updates".into())
    }

    /// Update bind-pose positions/normals of a previously uploaded skinned mesh.
    ///
    /// This is the GPU upload path for CPU-applied morph targets: morph deltas are
    /// applied on CPU to produce new bind-space positions/normals, then this method
    /// updates the mesh vertex buffer before skinned draw. Lengths must match the
    /// uploaded mesh vertex count and all values must be finite. Validation is
    /// transactional: on error previous mesh data remains unchanged.
    fn update_skinned_mesh_vertices(
        &mut self,
        _handle: ResourceHandle,
        _positions: &[[f32; 3]],
        _normals: &[[f32; 3]],
    ) -> Result<(), String> {
        Err("renderer does not support skinned mesh vertex updates".into())
    }

    /// Upload a texture by handle; the default reports unsupported.
    fn upload_texture(
        &mut self,
        _handle: ResourceHandle,
        _texture: &TextureAsset,
    ) -> Result<(), String> {
        Err("renderer does not support texture uploads".into())
    }

    /// Upload a CPU material description by handle; the default reports unsupported.
    fn upload_material(
        &mut self,
        _handle: ResourceHandle,
        _material: &Material,
    ) -> Result<(), String> {
        Err("renderer does not support material uploads".into())
    }

    /// Allocate an offscreen render target (color + depth) addressable through
    /// [`DrawCommand::SetRenderTarget`]. Backends without offscreen support keep the
    /// default error response.
    fn upload_render_target(
        &mut self,
        _handle: ResourceHandle,
        _width: u32,
        _height: u32,
    ) -> Result<(), String> {
        Err("renderer does not support offscreen render targets".into())
    }

    /// Allocate a fixed-capacity particle batch for [`DrawCommand::DrawParticles`].
    ///
    /// `capacity` must be in `1..=MAX_PARTICLE_BATCH_CAPACITY`. Implementations allocate
    /// CPU/GPU storage here (never in draw/update hot paths), reject duplicate handles,
    /// and leave no partial state on failure.
    fn upload_particle_batch(
        &mut self,
        _handle: ResourceHandle,
        _capacity: usize,
    ) -> Result<(), String> {
        Err("renderer does not support particle batches".into())
    }

    /// Update the active particles in a previously uploaded particle batch.
    ///
    /// `particles.len()` must be <= the batch capacity. Each instance is validated:
    /// position/size/rotation/color must be finite, size must be >= 0, and color
    /// components are clamped to `0..=1` before upload. Validation is transactional:
    /// an error leaves the previous batch contents/count unchanged. Implementations must
    /// not allocate.
    fn update_particle_batch(
        &mut self,
        _handle: ResourceHandle,
        _particles: &[ParticleInstance],
    ) -> Result<(), String> {
        Err("renderer does not support particle batches".into())
    }

    /// Release a previously uploaded resource; the default reports unsupported.
    fn release_resource(&mut self, _handle: ResourceHandle) -> Result<(), String> {
        Err("renderer does not support resource release".into())
    }

    /// Release all backend-owned resources on the renderer's owning thread. The native
    /// host calls this after the game loop, including after a loop error.
    fn release_all(&mut self) -> Result<(), String> {
        Ok(())
    }
}

/// A boxed backend is itself a renderer, so hosts can own trait-object contexts while
/// using the same generic `GameLoop` as statically typed test renderers. Every method
/// must forward explicitly; the trait defaults would otherwise hide the inner backend.
impl<T: Renderer + ?Sized> Renderer for Box<T> {
    fn backend_info(&self) -> Option<String> {
        (**self).backend_info()
    }

    fn framebuffer_size(&self) -> [u32; 2] {
        (**self).framebuffer_size()
    }

    fn begin_frame(&mut self, viewport: [u32; 2]) -> Result<(), String> {
        (**self).begin_frame(viewport)
    }

    fn submit(&mut self, commands: &[DrawCommand]) -> Result<(), String> {
        (**self).submit(commands)
    }

    fn end_frame(&mut self) -> Result<(), String> {
        (**self).end_frame()
    }

    fn submit_ui(
        &mut self,
        list: &UiDrawList,
        atlases: &BTreeMap<u32, TextureAsset>,
        viewport: [u32; 2],
    ) -> Result<(), String> {
        (**self).submit_ui(list, atlases, viewport)
    }

    fn upload_mesh(&mut self, handle: ResourceHandle, mesh: &MeshAsset) -> Result<(), String> {
        (**self).upload_mesh(handle, mesh)
    }

    fn upload_skinned_mesh(
        &mut self,
        handle: ResourceHandle,
        mesh: &MeshAsset,
        weights: &[SkinWeights],
    ) -> Result<(), String> {
        (**self).upload_skinned_mesh(handle, mesh, weights)
    }

    fn upload_skinned_palette(
        &mut self,
        handle: ResourceHandle,
        palette: &[Motor],
    ) -> Result<(), String> {
        (**self).upload_skinned_palette(handle, palette)
    }

    fn update_skinned_palette(
        &mut self,
        handle: ResourceHandle,
        palette: &[Motor],
    ) -> Result<(), String> {
        (**self).update_skinned_palette(handle, palette)
    }

    fn update_skinned_mesh_vertices(
        &mut self,
        handle: ResourceHandle,
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
    ) -> Result<(), String> {
        (**self).update_skinned_mesh_vertices(handle, positions, normals)
    }

    fn upload_texture(
        &mut self,
        handle: ResourceHandle,
        texture: &TextureAsset,
    ) -> Result<(), String> {
        (**self).upload_texture(handle, texture)
    }

    fn upload_material(
        &mut self,
        handle: ResourceHandle,
        material: &Material,
    ) -> Result<(), String> {
        (**self).upload_material(handle, material)
    }

    fn upload_render_target(
        &mut self,
        handle: ResourceHandle,
        width: u32,
        height: u32,
    ) -> Result<(), String> {
        (**self).upload_render_target(handle, width, height)
    }

    fn upload_particle_batch(
        &mut self,
        handle: ResourceHandle,
        capacity: usize,
    ) -> Result<(), String> {
        (**self).upload_particle_batch(handle, capacity)
    }

    fn update_particle_batch(
        &mut self,
        handle: ResourceHandle,
        particles: &[ParticleInstance],
    ) -> Result<(), String> {
        (**self).update_particle_batch(handle, particles)
    }

    fn release_resource(&mut self, handle: ResourceHandle) -> Result<(), String> {
        (**self).release_resource(handle)
    }

    fn release_all(&mut self) -> Result<(), String> {
        (**self).release_all()
    }
}

/// Scene object whose rigid object-to-world pose is stored as a `PGA3D` motor.
///
/// `transform` is the single source of truth. The column-major `Mat4` model matrix is
/// derived only at the GPU boundary through [`Self::model_matrix`], for example while
/// recording [`DrawCommand::DrawIndexed`].
#[derive(Clone, Debug, PartialEq)]
pub struct Renderable {
    /// Mesh resource handle.
    pub mesh: ResourceHandle,
    /// Material resource handle.
    pub material: ResourceHandle,
    /// Object-to-world rigid pose motor.
    pub transform: Motor,
}
impl Renderable {
    #[must_use]
    /// Create a renderable with the given resource handles and rigid pose motor.
    pub fn new(mesh: ResourceHandle, material: ResourceHandle, transform: Motor) -> Self {
        Self {
            mesh,
            material,
            transform,
        }
    }

    /// Renderable placed with the identity motor pose.
    #[must_use]
    pub fn identity(mesh: ResourceHandle, material: ResourceHandle) -> Self {
        Self::new(mesh, material, Motor::identity())
    }

    /// Derive the column-major GPU model matrix from the motor pose.
    ///
    /// Rejects invalid poses and `f32` overflow with a typed [`TransformError`] and
    /// leaves the renderable unchanged.
    pub fn model_matrix(&self) -> Result<Mat4, TransformError> {
        if !self.transform.multivector().is_finite() {
            return Err(TransformError::InvalidPose(GaError::NonFinite));
        }
        let matrix = self.transform.to_matrix().map_err(|error| match error {
            GaError::NonFinite => TransformError::NonFiniteMatrix,
            other => TransformError::InvalidPose(other),
        })?;
        if !matrix.iter().all(|value| value.is_finite()) {
            return Err(TransformError::NonFiniteMatrix);
        }
        Ok(matrix)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
/// Ordered collection of renderable scene objects with motor poses.
pub struct RenderScene {
    renderables: Vec<Renderable>,
}

#[derive(Clone, Debug, PartialEq)]
/// Errors produced when validating or recording a render scene.
pub enum RenderSceneError {
    /// Renderable at the given index produces a non-finite model matrix.
    NonFiniteTransform(usize),
    /// Renderable at the given index has an invalid pose motor.
    InvalidTransform(usize, GaError),
    /// Renderable references a mesh handle with no known index count.
    UnknownMesh(ResourceHandle),
    /// Clear colour contains non-finite components.
    InvalidClearColor,
    /// Clear depth is non-finite or outside 0..=1.
    InvalidDepth,
    /// Command buffer rejection while recording the scene.
    CommandBuffer(CommandBufferError),
}
impl RenderSceneError {
    fn from_transform(index: usize, error: TransformError) -> Self {
        match error {
            TransformError::NonFiniteMatrix => Self::NonFiniteTransform(index),
            TransformError::InvalidPose(source) => Self::InvalidTransform(index, source),
        }
    }
}
impl fmt::Display for RenderSceneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteTransform(index) => {
                write!(f, "объект рендера {index} имеет нечисловое преобразование")
            }
            Self::InvalidTransform(index, error) => {
                write!(
                    f,
                    "объект рендера {index} имеет недопустимое преобразование: {error}"
                )
            }
            Self::UnknownMesh(handle) => {
                write!(f, "объект рендера ссылается на неизвестный меш {handle:?}")
            }
            Self::InvalidClearColor => f.write_str("цвет очистки должен быть конечным"),
            Self::InvalidDepth => {
                f.write_str("глубина очистки должна быть конечной и находиться в диапазоне 0..=1")
            }
            Self::CommandBuffer(error) => write!(f, "ошибка буфера команд: {error}"),
        }
    }
}
impl std::error::Error for RenderSceneError {}
impl From<CommandBufferError> for RenderSceneError {
    fn from(value: CommandBufferError) -> Self {
        Self::CommandBuffer(value)
    }
}

impl RenderScene {
    /// Append a renderable to the scene.
    pub fn add(&mut self, renderable: Renderable) {
        self.renderables.push(renderable);
    }
    #[must_use]
    /// Return the renderables in insertion order.
    pub fn renderables(&self) -> &[Renderable] {
        &self.renderables
    }
    /// Remove all renderables from the scene.
    pub fn clear(&mut self) {
        self.renderables.clear();
    }

    /// Validate every renderable pose can produce a finite model matrix before any
    /// command is recorded.
    pub fn validate(&self) -> Result<(), RenderSceneError> {
        for (index, renderable) in self.renderables.iter().enumerate() {
            renderable
                .model_matrix()
                .map_err(|error| RenderSceneError::from_transform(index, error))?;
        }
        Ok(())
    }

    /// Record a complete frame (camera, clear, indexed draws) into the command buffer.
    ///
    /// Each motor pose is converted to its GPU-boundary model matrix before recording
    /// starts, so any pose or `index_count` error leaves the buffer untouched.
    /// `index_count` resolves the triangle index count for each mesh handle; returning
    /// `None` rejects the scene before buffer recording starts.
    pub fn record(
        &self,
        buffer: &mut CommandBuffer,
        camera: &Camera,
        clear_color: [f32; 4],
        depth: f32,
        index_count: impl Fn(ResourceHandle) -> Option<u32>,
    ) -> Result<usize, RenderSceneError> {
        if !clear_color.iter().all(|value| value.is_finite()) {
            return Err(RenderSceneError::InvalidClearColor);
        }
        if !depth.is_finite() || !(0.0..=1.0).contains(&depth) {
            return Err(RenderSceneError::InvalidDepth);
        }
        self.validate()?;
        let mut draws = Vec::with_capacity(self.renderables.len());
        for (index, renderable) in self.renderables.iter().enumerate() {
            let count = index_count(renderable.mesh)
                .ok_or(RenderSceneError::UnknownMesh(renderable.mesh))?;
            let model = renderable
                .model_matrix()
                .map_err(|error| RenderSceneError::from_transform(index, error))?;
            draws.push(DrawCommand::DrawIndexed {
                mesh: renderable.mesh,
                material: renderable.material,
                model,
                index_count: count,
            });
        }
        buffer.begin()?;
        buffer.push(DrawCommand::SetCamera {
            view: *camera.view(),
            projection: *camera.projection(),
        })?;
        buffer.push(DrawCommand::Clear {
            color: clear_color,
            depth,
        })?;
        for command in draws {
            buffer.push(command)?;
        }
        buffer.end()?;
        Ok(self.renderables.len())
    }
}

/// Maximum number of point lights supported by [`RenderLighting`].
///
/// This is the bounded limit for the GLSL 120 point-light uniform arrays;
/// increasing it requires updating the shader uniform arrays and renderer packing.
pub const MAX_RENDER_POINT_LIGHTS: usize = 16;

/// Default ambient term so unlit sides remain visible.
pub const DEFAULT_AMBIENT: [f32; 3] = [0.15, 0.15, 0.15];

/// Default directional light direction: the unit vector along `[1.0, 1.0, 1.0]`.
pub const DEFAULT_LIGHT_DIRECTION: [f32; 3] = [0.577_350_3, 0.577_350_3, 0.577_350_3];

/// Default directional light colour (white).
pub const DEFAULT_DIRECTION_COLOR: [f32; 3] = [1.0, 1.0, 1.0];

/// A point light source in world space.
///
/// `position` is the light position, `color` is the linear RGB contribution
/// (`0..=1`; the intensity is folded into the colour by the caller), and
/// `range` is the distance at which the smooth quadratic falloff
/// `max(0, 1 - dist / range)^2` reaches zero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointLight {
    /// World-space light position.
    pub position: [f32; 3],
    /// Linear RGB contribution of the light (finite, each component `>= 0`).
    pub color: [f32; 3],
    /// Finite range `> 0` in world units.
    pub range: f32,
}

impl Default for PointLight {
    /// A disabled point light: black colour and unit range.
    fn default() -> Self {
        Self {
            position: [0.0; 3],
            color: [0.0; 3],
            range: 1.0,
        }
    }
}

/// Complete dynamic lighting state: ambient, one directional light, and up to
/// [`MAX_RENDER_POINT_LIGHTS`] point lights.
///
/// The default matches the previous fixed-function lighting (no point lights).
/// `direction` follows the shader Lambert semantics: it is normalized and
/// dotted with the surface normal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RenderLighting {
    /// Ambient term added to every lit fragment.
    pub ambient: [f32; 3],
    /// Directional light direction (normalized at upload).
    pub direction: [f32; 3],
    /// Directional light colour.
    pub direction_color: [f32; 3],
    /// Point light slots; only the first `point_light_count` are active.
    pub point_lights: [PointLight; MAX_RENDER_POINT_LIGHTS],
    /// Number of active point lights (`<= MAX_RENDER_POINT_LIGHTS`).
    pub point_light_count: u8,
}

impl Default for RenderLighting {
    /// Default matches the previous fixed-function lighting (0 point lights).
    fn default() -> Self {
        Self {
            ambient: DEFAULT_AMBIENT,
            direction: DEFAULT_LIGHT_DIRECTION,
            direction_color: DEFAULT_DIRECTION_COLOR,
            point_lights: [PointLight::default(); MAX_RENDER_POINT_LIGHTS],
            point_light_count: 0,
        }
    }
}

impl RenderLighting {
    /// Create the default lighting state (previous directional/ambient, no point lights).
    #[must_use]
    pub fn new_default() -> Self {
        Self::default()
    }

    /// Validate the ambient, direction, direction colour, point light count, and
    /// every active point light.
    ///
    /// Ambient and direction colour must be finite and `>= 0`; the direction must
    /// be finite and non-zero (it is normalized by [`Self::normalized_direction`]);
    /// every active point light needs a finite position, a finite `color >= 0`,
    /// and a finite `range > 0`. Inactive point light slots are not validated.
    pub fn validate(&self) -> Result<(), String> {
        for value in &self.ambient {
            if !value.is_finite() || *value < 0.0 {
                return Err("ambient must be finite and >= 0".into());
            }
        }
        if normalize_direction(self.direction).is_none() {
            return Err("direction must be finite and non-zero".into());
        }
        for value in &self.direction_color {
            if !value.is_finite() || *value < 0.0 {
                return Err("direction_color must be finite and >= 0".into());
            }
        }
        if usize::from(self.point_light_count) > MAX_RENDER_POINT_LIGHTS {
            return Err(format!(
                "point light count {} exceeds the limit {MAX_RENDER_POINT_LIGHTS}",
                self.point_light_count
            ));
        }
        for index in 0..usize::from(self.point_light_count) {
            validate_point_light(&self.point_lights[index])?;
        }
        Ok(())
    }

    /// The normalized `direction`, or `None` when it is zero or non-finite.
    #[must_use]
    pub fn normalized_direction(&self) -> Option<[f32; 3]> {
        normalize_direction(self.direction)
    }

    /// Add a point light in the first free slot, making it active.
    ///
    /// The light must pass `validate_point_light`; once added it is active
    /// because `point_light_count` is advanced.
    pub fn with_point_light(&mut self, light: PointLight) -> Result<(), String> {
        if self.point_light_count >= MAX_RENDER_POINT_LIGHTS as u8 {
            return Err(format!(
                "point light count {} exceeds the limit {MAX_RENDER_POINT_LIGHTS}",
                self.point_light_count
            ));
        }
        validate_point_light(&light)?;
        self.point_lights[self.point_light_count as usize] = light;
        self.point_light_count += 1;
        Ok(())
    }
}

/// Validate one point light: finite position, finite `color >= 0`, finite `range > 0`.
fn validate_point_light(light: &PointLight) -> Result<(), String> {
    for value in &light.position {
        if !value.is_finite() {
            return Err("point light position must be finite".into());
        }
    }
    for value in &light.color {
        if !value.is_finite() || *value < 0.0 {
            return Err("point light color must be finite and >= 0".into());
        }
    }
    if !light.range.is_finite() || light.range <= 0.0 {
        return Err("point light range must be finite and > 0".into());
    }
    Ok(())
}

/// Normalize a direction vector; `None` when the vector is zero or non-finite.
#[must_use]
pub fn normalize_direction(direction: Vec3) -> Option<Vec3> {
    normalize(direction)
}

/// World-space reflection plane in the form `dot(normal, p) + distance == 0`.
///
/// `normal` must be finite and unit-length. `distance` must be finite.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReflectionPlane {
    /// Unit plane normal in world space.
    pub normal: [f32; 3],
    /// Signed distance term: `dot(normal, p) + distance == 0` for points on the plane.
    pub distance: f32,
}

impl ReflectionPlane {
    /// Create a plane from a finite unit normal and a point on the plane.
    pub fn from_normal_point(normal: [f32; 3], point: [f32; 3]) -> Result<Self, String> {
        let normal = normalize_plane_normal(normal)?;
        if !point.iter().all(|value| value.is_finite()) {
            return Err("reflection plane point must be finite".into());
        }
        let distance = -(normal[0] * point[0] + normal[1] * point[1] + normal[2] * point[2]);
        if !distance.is_finite() {
            return Err("reflection plane distance is not finite".into());
        }
        Ok(Self { normal, distance })
    }

    /// Create a plane from a finite unit normal and signed distance term.
    pub fn new(normal: [f32; 3], distance: f32) -> Result<Self, String> {
        let normal = normalize_plane_normal(normal)?;
        if !distance.is_finite() {
            return Err("reflection plane distance must be finite".into());
        }
        Ok(Self { normal, distance })
    }

    /// Signed distance of a point from the plane.
    #[must_use]
    pub fn signed_distance(&self, point: [f32; 3]) -> f32 {
        self.normal[0] * point[0]
            + self.normal[1] * point[1]
            + self.normal[2] * point[2]
            + self.distance
    }

    /// Reflect a world-space point across this plane.
    #[must_use]
    pub fn reflect_point(&self, point: [f32; 3]) -> [f32; 3] {
        let d = self.signed_distance(point);
        [
            point[0] - 2.0 * d * self.normal[0],
            point[1] - 2.0 * d * self.normal[1],
            point[2] - 2.0 * d * self.normal[2],
        ]
    }

    /// Reflect a world-space direction across this plane (no translation).
    #[must_use]
    pub fn reflect_direction(&self, direction: [f32; 3]) -> [f32; 3] {
        let d = self.normal[0] * direction[0]
            + self.normal[1] * direction[1]
            + self.normal[2] * direction[2];
        [
            direction[0] - 2.0 * d * self.normal[0],
            direction[1] - 2.0 * d * self.normal[1],
            direction[2] - 2.0 * d * self.normal[2],
        ]
    }

    /// Column-major 4x4 matrix reflecting world-space points across this plane.
    #[must_use]
    pub fn reflection_matrix(&self) -> Mat4 {
        let [nx, ny, nz] = self.normal;
        let d = self.distance;
        [
            1.0 - 2.0 * nx * nx,
            -2.0 * nx * ny,
            -2.0 * nx * nz,
            0.0,
            -2.0 * nx * ny,
            1.0 - 2.0 * ny * ny,
            -2.0 * ny * nz,
            0.0,
            -2.0 * nx * nz,
            -2.0 * ny * nz,
            1.0 - 2.0 * nz * nz,
            0.0,
            -2.0 * d * nx,
            -2.0 * d * ny,
            -2.0 * d * nz,
            1.0,
        ]
    }

    /// Plane coefficients as `[nx, ny, nz, distance]` for shader clip/discard.
    #[must_use]
    pub fn as_vec4(&self) -> [f32; 4] {
        [
            self.normal[0],
            self.normal[1],
            self.normal[2],
            self.distance,
        ]
    }
}

fn normalize_plane_normal(normal: [f32; 3]) -> Result<[f32; 3], String> {
    if !normal.iter().all(|value| value.is_finite()) {
        return Err("reflection plane normal must be finite".into());
    }
    let normalized =
        normalize(normal).ok_or_else(|| "reflection plane normal must be non-zero".to_string())?;
    if !normalized.iter().all(|value| value.is_finite()) {
        return Err("reflection plane normal is not finite after normalization".into());
    }
    Ok(normalized)
}

/// Multiply two column-major 4x4 matrices (`a * b`).
#[must_use]
pub fn mul_mat4(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut out = [0.0_f32; 16];
    for col in 0..4 {
        for row in 0..4 {
            let mut sum = 0.0_f32;
            for k in 0..4 {
                sum += a[k * 4 + row] * b[col * 4 + k];
            }
            out[col * 4 + row] = sum;
        }
    }
    out
}

/// Transform a point by a column-major 4x4 matrix (assumes w=1, returns xyz/w).
pub fn transform_point_mat4(m: &Mat4, p: [f32; 3]) -> Result<[f32; 3], String> {
    if !m.iter().all(|v| v.is_finite()) || !p.iter().all(|v| v.is_finite()) {
        return Err("transform_point_mat4 requires finite inputs".into());
    }
    let x = m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12];
    let y = m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13];
    let z = m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14];
    let w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
    if !x.is_finite()
        || !y.is_finite()
        || !z.is_finite()
        || !w.is_finite()
        || w.abs() <= f32::EPSILON
    {
        return Err("transform_point_mat4 produced non-finite or non-projectable point".into());
    }
    Ok([x / w, y / w, z / w])
}

/// Build a reflected view matrix from a source view matrix and a reflection plane.
///
/// The returned matrix is `view * reflection_matrix(plane)` and can be used as
/// `SetCamera.view` for a reflection pass.
pub fn reflected_view_matrix(view: &Mat4, plane: &ReflectionPlane) -> Result<Mat4, String> {
    if !view.iter().all(|value| value.is_finite()) {
        return Err("reflection source view matrix must be finite".into());
    }
    let reflection = plane.reflection_matrix();
    let result = mul_mat4(view, &reflection);
    if !result.iter().all(|value| value.is_finite()) {
        return Err("reflected view matrix is not finite".into());
    }
    Ok(result)
}

/// Build a reflected view-projection matrix for projective texture sampling.
///
/// Returns `projection * view * reflection_matrix(plane)`.
pub fn reflected_view_projection(
    view: &Mat4,
    projection: &Mat4,
    plane: &ReflectionPlane,
) -> Result<Mat4, String> {
    if !projection.iter().all(|value| value.is_finite()) {
        return Err("reflection source projection matrix must be finite".into());
    }
    let reflected_view = reflected_view_matrix(view, plane)?;
    let vp = mul_mat4(projection, &reflected_view);
    if !vp.iter().all(|value| value.is_finite()) {
        return Err("reflected view-projection matrix is not finite".into());
    }
    Ok(vp)
}

/// Parameters for a planar reflection surface draw.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReflectionSurfaceParams {
    /// RGBA tint/fade applied to the sampled reflection.
    pub tint: [f32; 4],
    /// UV distortion amplitude (0.0 disables). Must be finite and >= 0.
    pub distortion: f32,
    /// Distortion animation phase/time. Must be finite.
    pub distortion_phase: f32,
    /// Simple Fresnel strength in [0, 1].
    pub fresnel: f32,
}

impl Default for ReflectionSurfaceParams {
    fn default() -> Self {
        Self {
            tint: [1.0, 1.0, 1.0, 1.0],
            distortion: 0.0,
            distortion_phase: 0.0,
            fresnel: 0.0,
        }
    }
}

impl ReflectionSurfaceParams {
    /// Validate tint, distortion, phase, and Fresnel parameters.
    pub fn validate(&self) -> Result<(), String> {
        if !self.tint.iter().all(|value| value.is_finite()) {
            return Err("reflection tint must be finite".into());
        }
        if self.tint.iter().any(|value| *value < 0.0) {
            return Err("reflection tint must be >= 0".into());
        }
        if !self.distortion.is_finite() || self.distortion < 0.0 {
            return Err("reflection distortion must be finite and >= 0".into());
        }
        if !self.distortion_phase.is_finite() {
            return Err("reflection distortion phase must be finite".into());
        }
        if !self.fresnel.is_finite() || !(0.0..=1.0).contains(&self.fresnel) {
            return Err("reflection fresnel must be finite and in 0..=1".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
/// A single renderer draw command; resource handles are validated by the command buffer.
///
/// Commands are cloneable but not `Copy` because [`DrawCommand::SetLighting`] stores its
/// payload behind an indirection to keep the enum compact; cloning that variant
/// allocates, while renderer backends only read the boxed lighting state.
pub enum DrawCommand {
    /// Bind an offscreen render target, or the default target when `None`.
    SetRenderTarget(Option<ResourceHandle>),
    /// Set view and projection matrices for subsequent draws.
    SetCamera {
        /// Column-major view matrix.
        view: Mat4,
        /// Column-major projection matrix.
        projection: Mat4,
    },
    /// Set the pixel viewport.
    SetViewport {
        /// Left viewport coordinate in pixels.
        x: i32,
        /// Top viewport coordinate in pixels.
        y: i32,
        /// Viewport width in pixels (nonzero).
        width: u32,
        /// Viewport height in pixels (nonzero).
        height: u32,
    },
    /// Clear the current colour and depth buffers.
    Clear {
        /// Linear RGBA clear colour.
        color: [f32; 4],
        /// Depth clear value in 0..=1.
        depth: f32,
    },
    /// Draw an indexed mesh instance.
    DrawIndexed {
        /// Mesh resource handle.
        mesh: ResourceHandle,
        /// Material resource handle.
        material: ResourceHandle,
        /// Column-major model matrix.
        model: Mat4,
        /// Number of indices to draw.
        index_count: u32,
    },
    /// Set the dynamic lighting state for subsequent lit draws.
    ///
    /// The state persists until the next `SetLighting` command; renderers keep the
    /// default lighting on creation and do not reset it on `begin_frame`.
    ///
    /// The payload is boxed to keep `DrawCommand` compact. Allocation happens only
    /// when the command is constructed (`Box::new`); command validation, recording,
    /// and renderer submission only read the lighting state without allocating.
    SetLighting(Box<RenderLighting>),
    /// Enable PBR color grading and tone mapping for subsequent PBR draws.
    ///
    /// `settings` are validated with [`ColorGradeSettings::validate`]; an invalid
    /// command is rejected without changing the active grade state. Backends apply
    /// the grade in the PBR fragment programs (non-skinned and skinned LBS/DQ);
    /// legacy Lambert/unlit materials ignore it. The default state is disabled so
    /// output remains byte-identical until this command is submitted.
    SetColorGrade(ColorGradeSettings),
    /// Disable PBR color grading and tone mapping.
    ///
    /// Restores the previous ungraded PBR fragment output exactly. Backends keep
    /// the grade state until the next `SetColorGrade`/`ClearColorGrade` command and
    /// do not reset it on `begin_frame`.
    ClearColorGrade,
    /// Draw a GPU-skinned mesh with a joint palette handle.
    ///
    /// `mesh` and `palette` must have been uploaded with the skinned resource methods;
    /// skinning runs in model space and `model` is applied exactly once. `index_count`
    /// must be nonzero and no larger than the uploaded skinned mesh's index count.
    /// When the referenced material has [`Material::pbr`] set, backends must use the
    /// PBR skinned LBS/DQ shader variants and reject unavailable programs explicitly;
    /// materials with `pbr: None` keep the existing Lambert skinned path.
    DrawSkinned {
        /// Skinned mesh resource handle.
        mesh: ResourceHandle,
        /// Material resource handle.
        material: ResourceHandle,
        /// Column-major model matrix.
        model: Mat4,
        /// Number of indices to draw (nonzero).
        index_count: u32,
        /// Joint palette resource handle.
        palette: ResourceHandle,
    },
    /// Draw a planar reflective surface by projectively sampling a reflection texture.
    ///
    /// `reflection_texture` must be an uploaded texture or render-target handle. The
    /// reflection is sampled using `reflection_view_projection` (typically
    /// `projection * reflected_view_matrix(...)`) with perspective divide:
    /// `uv = clip.xy / clip.w * 0.5 + 0.5`. `clip_plane` is world-space
    /// `[nx, ny, nz, distance]` and fragments below it (`dot(n, world_pos) + d < 0`)
    /// are discarded. `index_count` must be > 0 and <= mesh index count.
    DrawPlanarReflection {
        /// Mesh resource handle.
        mesh: ResourceHandle,
        /// Material resource handle.
        material: ResourceHandle,
        /// Column-major model matrix.
        model: Mat4,
        /// Number of indices to draw (nonzero).
        index_count: u32,
        /// Uploaded reflection texture or render-target handle.
        reflection_texture: ResourceHandle,
        /// Projection-view matrix used to sample the reflection.
        reflection_view_projection: Mat4,
        /// World-space clip plane `[nx, ny, nz, d]`.
        clip_plane: [f32; 4],
        /// Surface tint, distortion, and Fresnel parameters.
        params: ReflectionSurfaceParams,
    },
    /// Draw instanced billboard particles from a preallocated particle batch.
    ///
    /// `buffer` is a particle batch uploaded with [`Renderer::upload_particle_batch`]
    /// and updated with [`Renderer::update_particle_batch`]. `material` supplies albedo
    /// and an optional texture. `model` is applied once to particle centers (emitter
    /// transform) before view-space billboarding. `count` is the number of particles to
    /// draw from the start of the batch and must be <= the batch's current count;
    /// `count == 0` is accepted as an explicit no-op draw for ergonomic command
    /// recording (the renderer must also treat it as a no-op). `additive` selects
    /// blending: `true` uses `SRC_ALPHA, ONE`, `false` uses standard alpha blending.
    DrawParticles {
        /// Particle batch resource handle.
        buffer: ResourceHandle,
        /// Material resource handle.
        material: ResourceHandle,
        /// Column-major emitter model matrix.
        model: Mat4,
        /// Number of particles to draw from the batch.
        count: u32,
        /// Whether additive blending is used.
        additive: bool,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
/// Errors produced when pushing invalid commands into a command buffer.
pub enum CommandBufferError {
    /// Command buffer is already recording.
    AlreadyRecording,
    /// Command buffer is not recording.
    NotRecording,
    /// Viewport width or height is zero.
    InvalidViewport,
    /// A matrix command field contains non-finite values.
    NonFiniteMatrix,
    /// Clear colour contains non-finite values.
    NonFiniteColor,
    /// Clear depth is non-finite or outside 0..=1.
    InvalidDepth,
    /// Index count is zero where a positive count is required.
    InvalidIndexCount,
    /// Lighting parameters failed validation.
    InvalidLighting,
    /// Color grade settings failed validation.
    InvalidColorGrade,
    /// Reflection surface parameters failed validation.
    InvalidReflectionParams,
    /// Reflection clip plane is non-finite or has a zero normal.
    InvalidClipPlane,
}
impl fmt::Display for CommandBufferError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AlreadyRecording => f.write_str("буфер команд уже находится в режиме записи"),
            Self::NotRecording => f.write_str("буфер команд не находится в режиме записи"),
            Self::InvalidViewport => f.write_str("недопустимая область вывода (viewport)"),
            Self::NonFiniteMatrix => f.write_str("матрица содержит нечисловое значение"),
            Self::NonFiniteColor => f.write_str("цвет содержит нечисловое значение"),
            Self::InvalidDepth => {
                f.write_str("глубина должна быть конечной и находиться в диапазоне 0..=1")
            }
            Self::InvalidIndexCount => f.write_str("недопустимое число индексов"),
            Self::InvalidLighting => f.write_str("недопустимые параметры освещения"),
            Self::InvalidColorGrade => f.write_str("недопустимые параметры цветокоррекции"),
            Self::InvalidReflectionParams => f.write_str("invalid reflection parameters"),
            Self::InvalidClipPlane => f.write_str("invalid reflection clip plane"),
        }
    }
}
impl std::error::Error for CommandBufferError {}

/// Owned draw command list. Commands carry resource handles rather than borrowed C++
/// pointers, so recording is independent of GPU object lifetimes and API thread rules.
#[derive(Clone, Debug, Default)]
pub struct CommandBuffer {
    recording: bool,
    commands: Vec<DrawCommand>,
}
impl CommandBuffer {
    /// Begin recording a fresh command list.
    pub fn begin(&mut self) -> Result<(), CommandBufferError> {
        if self.recording {
            return Err(CommandBufferError::AlreadyRecording);
        }
        self.commands.clear();
        self.recording = true;
        Ok(())
    }
    /// Stop recording the command list.
    pub fn end(&mut self) -> Result<(), CommandBufferError> {
        if !self.recording {
            return Err(CommandBufferError::NotRecording);
        }
        self.recording = false;
        Ok(())
    }
    /// Validate and append one command while recording.
    pub fn push(&mut self, command: DrawCommand) -> Result<(), CommandBufferError> {
        if !self.recording {
            return Err(CommandBufferError::NotRecording);
        }
        match &command {
            DrawCommand::SetViewport { width, height, .. } => {
                if *width == 0 || *height == 0 {
                    return Err(CommandBufferError::InvalidViewport);
                }
            }
            DrawCommand::SetCamera { view, projection } => {
                if !view.iter().all(|value| value.is_finite())
                    || !projection.iter().all(|value| value.is_finite())
                {
                    return Err(CommandBufferError::NonFiniteMatrix);
                }
            }
            DrawCommand::DrawIndexed { model, .. } => {
                if !model.iter().all(|value| value.is_finite()) {
                    return Err(CommandBufferError::NonFiniteMatrix);
                }
            }
            DrawCommand::DrawSkinned {
                model, index_count, ..
            } => {
                if !model.iter().all(|value| value.is_finite()) {
                    return Err(CommandBufferError::NonFiniteMatrix);
                }
                if *index_count == 0 {
                    return Err(CommandBufferError::InvalidIndexCount);
                }
            }
            DrawCommand::DrawPlanarReflection {
                model,
                index_count,
                reflection_view_projection,
                clip_plane,
                params,
                ..
            } => {
                if !model.iter().all(|value| value.is_finite())
                    || !reflection_view_projection
                        .iter()
                        .all(|value| value.is_finite())
                {
                    return Err(CommandBufferError::NonFiniteMatrix);
                }
                if !clip_plane.iter().all(|value| value.is_finite()) {
                    return Err(CommandBufferError::InvalidClipPlane);
                }
                let normal = [clip_plane[0], clip_plane[1], clip_plane[2]];
                let len =
                    (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
                if !len.is_finite() || len <= f32::EPSILON {
                    return Err(CommandBufferError::InvalidClipPlane);
                }
                if *index_count == 0 {
                    return Err(CommandBufferError::InvalidIndexCount);
                }
                params
                    .validate()
                    .map_err(|_| CommandBufferError::InvalidReflectionParams)?;
            }
            DrawCommand::DrawParticles { model, .. } => {
                if !model.iter().all(|value| value.is_finite()) {
                    return Err(CommandBufferError::NonFiniteMatrix);
                }
                // `count == 0` is intentionally accepted and recorded as a no-op draw.
                // Backends must also treat it as a no-op so callers can emit fixed
                // command streams without special-casing empty frames.
            }
            DrawCommand::Clear { color, depth } => {
                if !color.iter().all(|value| value.is_finite()) {
                    return Err(CommandBufferError::NonFiniteColor);
                }
                if !depth.is_finite() || !(0.0..=1.0).contains(depth) {
                    return Err(CommandBufferError::InvalidDepth);
                }
            }
            DrawCommand::SetRenderTarget(_) | DrawCommand::ClearColorGrade => {}
            DrawCommand::SetLighting(lighting) => {
                if lighting.validate().is_err() {
                    return Err(CommandBufferError::InvalidLighting);
                }
            }
            DrawCommand::SetColorGrade(settings) => {
                if settings.validate().is_err() {
                    return Err(CommandBufferError::InvalidColorGrade);
                }
            }
        }
        self.commands.push(command);
        Ok(())
    }
    #[must_use]
    /// Return the recorded commands in order.
    pub fn commands(&self) -> &[DrawCommand] {
        &self.commands
    }
    /// Record begin/submit/end around a renderer for the given viewport.
    pub fn execute<R: Renderer>(&self, renderer: &mut R, viewport: [u32; 2]) -> Result<(), String> {
        if self.recording {
            return Err("cannot execute an open command buffer".into());
        }
        renderer.begin_frame(viewport)?;
        let submitted = renderer.submit(&self.commands);
        let ended = renderer.end_frame();
        submitted.and(ended)
    }
}

// ---------------------------------------------------------------------------
// Color grading / tone mapping (LIGHT-001a, T-322a)
// ---------------------------------------------------------------------------

/// Maximum image dimension (width or height) accepted by CPU color grading.
pub const MAX_COLOR_GRADE_DIMENSION: u32 = 16_384;
/// Maximum pixel count (`width * height`) accepted by CPU color grading.
pub const MAX_COLOR_GRADE_PIXELS: usize = 16 * 1024 * 1024;
/// Maximum OGON source size accepted by [`ColorGradeSettings`] codec.
pub const MAX_COLOR_GRADE_OGON_BYTES: usize = 16 * 1024;

/// OGON node type for a serialized [`ColorGradeSettings`] document.
pub const COLOR_GRADE_OGON_NODE_TYPE: &str = "ColorGradeSettings";
/// OGON node id for a serialized [`ColorGradeSettings`] document.
pub const COLOR_GRADE_OGON_NODE_ID: &str = "color_grade";
/// OGON metadata `format` for a [`ColorGradeSettings`] document.
pub const COLOR_GRADE_OGON_FORMAT: &str = "3tone.render.color_grade";
/// OGON metadata `schema` version for a [`ColorGradeSettings`] document.
pub const COLOR_GRADE_OGON_SCHEMA: &str = "1";

const COLOR_GRADE_SCHEMA_U64: u64 = 1;

/// Typed error for color grading settings and CPU color-grading operations.
#[derive(Debug, Clone, PartialEq)]
pub enum ColorGradeError {
    /// Width or height is zero.
    InvalidDimensions {
        /// Provided width.
        width: u32,
        /// Provided height.
        height: u32,
    },
    /// Pixel buffer length does not match `width * height`.
    PixelCountMismatch {
        /// Expected pixel count.
        expected: usize,
        /// Actual pixel count.
        actual: usize,
    },
    /// `width * height` overflows `usize`.
    PixelCountOverflow,
    /// Pixel count exceeds [`MAX_COLOR_GRADE_PIXELS`] or a dimension exceeds
    /// [`MAX_COLOR_GRADE_DIMENSION`].
    LimitExceeded {
        /// Provided width.
        width: u32,
        /// Provided height.
        height: u32,
        /// Computed pixel count (or 0 when overflow happened before counting).
        pixels: usize,
        /// Configured maximum pixel count.
        max_pixels: usize,
    },
    /// An input pixel component is non-finite (NaN or infinity).
    NonFiniteInput {
        /// Pixel index.
        index: usize,
        /// Channel name (`r`, `g`, `b`, or `a`).
        channel: &'static str,
    },
    /// A setting value is non-finite or outside its documented range.
    InvalidSetting {
        /// Setting field name.
        field: &'static str,
        /// Provided value.
        value: f32,
        /// Minimum inclusive bound.
        min: f32,
        /// Maximum inclusive bound.
        max: f32,
    },
    /// OGON source is larger than [`MAX_COLOR_GRADE_OGON_BYTES`].
    OgonTooLarge {
        /// Actual UTF-8 byte size.
        size: usize,
        /// Configured limit.
        limit: usize,
    },
    /// JSON input is not accepted by the OGON codec.
    JsonNotAllowed,
    /// OGON parser/serializer error.
    Ogon(OgonError),
    /// OGON document shape/content is invalid for a color grade.
    InvalidOgon(String),
    /// OGON metadata `format` is unsupported.
    UnsupportedFormat(String),
    /// OGON metadata `schema` is unsupported.
    UnsupportedSchema(String),
}

impl fmt::Display for ColorGradeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions { width, height } => {
                write!(
                    f,
                    "color grade image dimensions must be non-zero, got {width}x{height}"
                )
            }
            Self::PixelCountMismatch { expected, actual } => write!(
                f,
                "color grade pixel buffer length mismatch: expected {expected}, got {actual}"
            ),
            Self::PixelCountOverflow => f.write_str("color grade pixel count overflow"),
            Self::LimitExceeded {
                width,
                height,
                pixels,
                max_pixels,
            } => write!(
                f,
                "color grade image {width}x{height} ({pixels} pixels) exceeds limit {max_pixels}"
            ),
            Self::NonFiniteInput { index, channel } => write!(
                f,
                "color grade input pixel {index} channel {channel} is not finite"
            ),
            Self::InvalidSetting {
                field,
                value,
                min,
                max,
            } => write!(
                f,
                "color grade setting {field}={value} is out of range [{min}, {max}] or not finite"
            ),
            Self::OgonTooLarge { size, limit } => write!(
                f,
                "color grade OGON payload is too large: {size} bytes (limit {limit})"
            ),
            Self::JsonNotAllowed => f.write_str("color grade JSON input is not allowed; use OGON"),
            Self::Ogon(error) => write!(f, "color grade OGON error: {error}"),
            Self::InvalidOgon(message) => write!(f, "invalid color grade OGON: {message}"),
            Self::UnsupportedFormat(format) => {
                write!(f, "unsupported color grade OGON format: {format}")
            }
            Self::UnsupportedSchema(schema) => {
                write!(f, "unsupported color grade OGON schema: {schema}")
            }
        }
    }
}

impl std::error::Error for ColorGradeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Ogon(error) => Some(error),
            _ => None,
        }
    }
}

impl From<OgonError> for ColorGradeError {
    fn from(value: OgonError) -> Self {
        Self::Ogon(value)
    }
}

fn color_grade_invalid_ogon(message: impl Into<String>) -> ColorGradeError {
    ColorGradeError::InvalidOgon(message.into())
}

fn validate_color_grade_dimensions(width: u32, height: u32) -> Result<usize, ColorGradeError> {
    if width == 0 || height == 0 {
        return Err(ColorGradeError::InvalidDimensions { width, height });
    }
    if width > MAX_COLOR_GRADE_DIMENSION || height > MAX_COLOR_GRADE_DIMENSION {
        return Err(ColorGradeError::LimitExceeded {
            width,
            height,
            pixels: 0,
            max_pixels: MAX_COLOR_GRADE_PIXELS,
        });
    }
    let pixels = usize::try_from(width)
        .ok()
        .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
        .ok_or(ColorGradeError::PixelCountOverflow)?;
    if pixels > MAX_COLOR_GRADE_PIXELS {
        return Err(ColorGradeError::LimitExceeded {
            width,
            height,
            pixels,
            max_pixels: MAX_COLOR_GRADE_PIXELS,
        });
    }
    Ok(pixels)
}

fn validate_color_grade_setting(
    field: &'static str,
    value: f32,
    min: f32,
    max: f32,
) -> Result<(), ColorGradeError> {
    if !value.is_finite() || value < min || value > max {
        return Err(ColorGradeError::InvalidSetting {
            field,
            value,
            min,
            max,
        });
    }
    Ok(())
}

fn srgb_u8_to_linear_f32(value: u8) -> f32 {
    let c = f32::from(value) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn clamp01(value: f32) -> f32 {
    if value <= 0.0 {
        0.0
    } else if value >= 1.0 {
        1.0
    } else if value.is_nan() {
        0.0
    } else {
        value
    }
}

fn luminance_rec709(rgb: [f32; 3]) -> f32 {
    rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722
}

/// Tone mapping operator applied after linear color grading.
///
/// Operators take linear HDR radiance (after exposure/grade) and map it to
/// display-referred linear values. The final display encoding (gamma/OETF) is
/// controlled separately by [`ColorGradeSettings::gamma`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToneMapOperator {
    /// No tone curve: clamp linear HDR to `[0, 1]`.
    None,
    /// Reinhard curve: `x / (1 + x)`.
    Reinhard,
    /// ACES fitted curve (Narkowicz 2015 fit), a common cinematic contract.
    AcesFitted,
    /// Neutral/sigmoid shoulder curve with gentle highlight rolloff.
    Neutral,
    /// Filmic S-curve (Hable/Uncharted2-style reduced fit).
    Filmic,
}

impl ToneMapOperator {
    /// Canonical OGON/string name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Reinhard => "reinhard",
            Self::AcesFitted => "aces_fitted",
            Self::Neutral => "neutral",
            Self::Filmic => "filmic",
        }
    }

    fn from_name(name: &str) -> Result<Self, ColorGradeError> {
        match name {
            "none" | "linear" => Ok(Self::None),
            "reinhard" => Ok(Self::Reinhard),
            "aces_fitted" | "aces" => Ok(Self::AcesFitted),
            "neutral" => Ok(Self::Neutral),
            "filmic" => Ok(Self::Filmic),
            _ => Err(ColorGradeError::InvalidOgon(format!(
                "unknown tone map operator {name:?}"
            ))),
        }
    }
}

/// Color grading and tone-mapping settings (LIGHT-001a core).
///
/// # Contract
///
/// * All numeric fields must be finite and inside their documented ranges.
/// * `Default` is neutral: no exposure shift, ACES-fitted tonemap, gamma 2.2,
///   identity contrast/saturation, no temperature/tint, no vignette.
/// * Processing order for [`Self::apply_linear_rgb`]:
///   1. validate input RGB is finite,
///   2. exposure (`rgb * 2^exposure_ev`) in linear HDR,
///   3. temperature/tint white-balance gains in linear HDR,
///   4. contrast around Rec.709 mid-gray (0.18) in linear HDR,
///   5. saturation against Rec.709 luma in linear HDR,
///   6. vignette darkening in linear HDR when `uv` is provided,
///   7. tone mapping to display-referred linear `[0, 1]`,
///   8. gamma encoding as `pow(clamp(x,0,1), 1/gamma)` (power-law, not the
///      piecewise sRGB OETF), clamp to `[0, 1]`.
/// * [`Self::grade_linear_rgb`] performs steps 1-6 and returns linear HDR.
/// * [`Self::tonemap_linear_rgb`] performs step 7 and returns linear display `[0, 1]`.
/// * [`Self::encode_display_rgb`] performs step 8 and returns gamma-encoded `[0, 1]`.
/// * Alpha is never color-graded; buffer helpers preserve/clamp alpha separately.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorGradeSettings {
    /// Exposure in EV stops, applied as `2^exposure_ev`. Range `[-10.0, 10.0]`.
    pub exposure_ev: f32,
    /// Tone mapping operator.
    pub tone_map: ToneMapOperator,
    /// Output display gamma exponent. Range `[0.1, 4.0]`, default `2.2`.
    /// The value is used as `pow(linear, 1.0 / gamma)`.
    pub gamma: f32,
    /// Contrast multiplier around mid-gray (0.18). Range `[0.0, 2.0]`, default `1.0`.
    pub contrast: f32,
    /// Saturation multiplier. Range `[0.0, 2.0]`, default `1.0`.
    pub saturation: f32,
    /// Temperature shift. Range `[-1.0, 1.0]`, default `0.0`.
    /// Positive warms (more red, less blue), negative cools.
    pub temperature: f32,
    /// Tint shift. Range `[-1.0, 1.0]`, default `0.0`.
    /// Positive adds green, negative adds magenta.
    pub tint: f32,
    /// Vignette intensity. Range `[0.0, 1.0]`, default `0.0`.
    pub vignette_intensity: f32,
}

impl Default for ColorGradeSettings {
    fn default() -> Self {
        Self {
            exposure_ev: 0.0,
            tone_map: ToneMapOperator::AcesFitted,
            gamma: 2.2,
            contrast: 1.0,
            saturation: 1.0,
            temperature: 0.0,
            tint: 0.0,
            vignette_intensity: 0.0,
        }
    }
}

impl ColorGradeSettings {
    /// Validate all settings. Returns a typed error for non-finite or out-of-range values.
    pub fn validate(&self) -> Result<(), ColorGradeError> {
        validate_color_grade_setting("exposure_ev", self.exposure_ev, -10.0, 10.0)?;
        validate_color_grade_setting("gamma", self.gamma, 0.1, 4.0)?;
        validate_color_grade_setting("contrast", self.contrast, 0.0, 2.0)?;
        validate_color_grade_setting("saturation", self.saturation, 0.0, 2.0)?;
        validate_color_grade_setting("temperature", self.temperature, -1.0, 1.0)?;
        validate_color_grade_setting("tint", self.tint, -1.0, 1.0)?;
        validate_color_grade_setting("vignette_intensity", self.vignette_intensity, 0.0, 1.0)?;
        Ok(())
    }

    /// Apply exposure, white balance, contrast, saturation and optional vignette
    /// in linear HDR space. Does not tonemap or gamma-encode.
    ///
    /// `uv` is a normalized `[u, v]` coordinate in `[0, 1]` used for vignette.
    /// When `uv` is `None`, vignette is not applied. Non-finite `rgb` or `uv`
    /// components are rejected.
    pub fn grade_linear_rgb(
        &self,
        rgb: [f32; 3],
        uv: Option<[f32; 2]>,
    ) -> Result<[f32; 3], ColorGradeError> {
        self.validate()?;
        for (channel, name) in rgb.iter().zip(["r", "g", "b"]) {
            if !channel.is_finite() {
                return Err(ColorGradeError::NonFiniteInput {
                    index: 0,
                    channel: name,
                });
            }
        }
        let uv = match uv {
            Some([u, v]) => {
                if !u.is_finite() || !v.is_finite() {
                    return Err(ColorGradeError::InvalidSetting {
                        field: "uv",
                        value: if u.is_finite() { v } else { u },
                        min: 0.0,
                        max: 1.0,
                    });
                }
                Some([u, v])
            }
            None => None,
        };

        let exposure_scale = 2.0_f32.powf(self.exposure_ev);
        let mut r = rgb[0] * exposure_scale;
        let mut g = rgb[1] * exposure_scale;
        let mut b = rgb[2] * exposure_scale;

        // Temperature/tint: simple linear white-balance gains.
        // temperature: + warms (more red, less blue), - cools.
        // tint: + greener, - magenta (more red/blue, less green).
        let temp = self.temperature;
        let tint = self.tint;
        let r_gain = 1.0 + temp * 0.25 - tint * 0.1;
        let g_gain = 1.0 + tint * 0.25;
        let b_gain = 1.0 - temp * 0.25 - tint * 0.1;
        r *= r_gain.max(0.0);
        g *= g_gain.max(0.0);
        b *= b_gain.max(0.0);

        // Contrast around 0.18 mid-gray.
        let contrast = self.contrast;
        r = (r - 0.18) * contrast + 0.18;
        g = (g - 0.18) * contrast + 0.18;
        b = (b - 0.18) * contrast + 0.18;

        // Saturation (Rec.709 luma).
        let luma = luminance_rec709([r, g, b]);
        r = luma + (r - luma) * self.saturation;
        g = luma + (g - luma) * self.saturation;
        b = luma + (b - luma) * self.saturation;

        // Vignette in linear space.
        if let Some([u, v]) = uv {
            if self.vignette_intensity > 0.0 {
                let dx = u - 0.5;
                let dy = v - 0.5;
                let dist = (dx * dx + dy * dy).sqrt() * std::f32::consts::SQRT_2;
                let factor = (1.0 - self.vignette_intensity * dist * dist).clamp(0.0, 1.0);
                r *= factor;
                g *= factor;
                b *= factor;
            }
        }

        // Keep finite; negative values are allowed in linear HDR pre-tonemap but
        // clamp NaN/inf defensively (should not happen after validated inputs).
        if !r.is_finite() || !g.is_finite() || !b.is_finite() {
            return Err(ColorGradeError::InvalidSetting {
                field: "result",
                value: f32::NAN,
                min: f32::NEG_INFINITY,
                max: f32::INFINITY,
            });
        }
        Ok([r.max(0.0), g.max(0.0), b.max(0.0)])
    }

    /// Apply the configured tone map operator to linear HDR RGB and return
    /// display-referred linear RGB in `[0, 1]`.
    pub fn tonemap_linear_rgb(&self, linear_hdr: [f32; 3]) -> Result<[f32; 3], ColorGradeError> {
        self.validate()?;
        for (channel, name) in linear_hdr.iter().zip(["r", "g", "b"]) {
            if !channel.is_finite() {
                return Err(ColorGradeError::NonFiniteInput {
                    index: 0,
                    channel: name,
                });
            }
        }
        let mut out = [0.0_f32; 3];
        for (i, &c) in linear_hdr.iter().enumerate() {
            let x = c.max(0.0);
            let mapped = match self.tone_map {
                ToneMapOperator::None => x.clamp(0.0, 1.0),
                ToneMapOperator::Reinhard => {
                    if x.is_infinite() {
                        1.0
                    } else {
                        x / (1.0 + x)
                    }
                }
                ToneMapOperator::AcesFitted => tonemap_aces_fitted(x),
                ToneMapOperator::Neutral => tonemap_neutral(x),
                ToneMapOperator::Filmic => tonemap_filmic(x),
            };
            out[i] = clamp01(mapped);
        }
        Ok(out)
    }

    /// Encode linear display RGB (`[0, 1]`) to gamma-encoded RGB (`[0, 1]`)
    /// using the configured power-law gamma (`pow(x, 1/gamma)`).
    pub fn encode_display_rgb(
        &self,
        linear_display: [f32; 3],
    ) -> Result<[f32; 3], ColorGradeError> {
        self.validate()?;
        let inv_gamma = 1.0 / self.gamma;
        let mut out = [0.0_f32; 3];
        for (i, &c) in linear_display.iter().enumerate() {
            if !c.is_finite() {
                return Err(ColorGradeError::NonFiniteInput {
                    index: 0,
                    channel: match i {
                        0 => "r",
                        1 => "g",
                        _ => "b",
                    },
                });
            }
            out[i] = clamp01(c.max(0.0).powf(inv_gamma));
        }
        Ok(out)
    }

    /// Convenience pipeline: grade linear HDR input, tonemap, then gamma-encode.
    ///
    /// Returns gamma-encoded RGB in `[0, 1]`. This is the single-sample
    /// equivalent of the buffer helpers.
    pub fn apply_linear_rgb(
        &self,
        rgb: [f32; 3],
        uv: Option<[f32; 2]>,
    ) -> Result<[f32; 3], ColorGradeError> {
        let graded = self.grade_linear_rgb(rgb, uv)?;
        let mapped = self.tonemap_linear_rgb(graded)?;
        self.encode_display_rgb(mapped)
    }

    /// Apply the color grade to an HDR linear RGBA buffer and return sRGB-encoded RGBA8.
    ///
    /// Contract:
    /// - `pixels` is row-major, length must equal `width * height`.
    /// - Input RGB is linear HDR and must be finite (non-finite returns
    ///   [`ColorGradeError::NonFiniteInput`]); alpha must also be finite.
    /// - Order: grade (exposure/WB/contrast/saturation/vignette) -> tonemap -> gamma encode.
    /// - Output RGB is gamma-encoded (power-law, `1/gamma`) and clamped to `[0,255]`.
    /// - Alpha is preserved by clamping the source alpha to `[0, 1]` then scaling to `[0,255]`.
    /// - Dimensions/limits are validated before processing; no partial output is returned on error.
    pub fn apply_to_hdr_rgba(
        &self,
        pixels: &[[f32; 4]],
        width: u32,
        height: u32,
    ) -> Result<Vec<[u8; 4]>, ColorGradeError> {
        self.validate()?;
        let expected = validate_color_grade_dimensions(width, height)?;
        if pixels.len() != expected {
            return Err(ColorGradeError::PixelCountMismatch {
                expected,
                actual: pixels.len(),
            });
        }
        // Validate inputs first (transactional).
        for (index, px) in pixels.iter().enumerate() {
            for (channel, name) in px.iter().zip(["r", "g", "b", "a"]) {
                if !channel.is_finite() {
                    return Err(ColorGradeError::NonFiniteInput {
                        index,
                        channel: name,
                    });
                }
            }
        }

        let mut out = Vec::with_capacity(expected);
        let w = width as usize;
        let h = height as usize;
        for (index, px) in pixels.iter().enumerate() {
            let x = index % w;
            let y = index / w;
            let u = if w <= 1 {
                0.5
            } else {
                (x as f32 + 0.5) / w as f32
            };
            let v = if h <= 1 {
                0.5
            } else {
                (y as f32 + 0.5) / h as f32
            };
            let graded = self.grade_linear_rgb([px[0], px[1], px[2]], Some([u, v]))?;
            let mapped = self.tonemap_linear_rgb(graded)?;
            let encoded = self.encode_display_rgb(mapped)?;
            let alpha_u8 = float_to_u8(px[3]);
            out.push([
                float_to_u8(encoded[0]),
                float_to_u8(encoded[1]),
                float_to_u8(encoded[2]),
                alpha_u8,
            ]);
        }
        Ok(out)
    }

    /// Apply the color grade to an LDR sRGB RGBA8 buffer and return sRGB-encoded RGBA8.
    ///
    /// Contract:
    /// - `pixels` is row-major, length must equal `width * height`.
    /// - Input RGB is decoded from sRGB to linear, then graded/tonemapped/gamma-encoded.
    /// - Alpha is preserved as the original byte (not color-graded).
    /// - Dimensions/limits are validated before processing; no partial output is returned on error.
    pub fn apply_to_rgba8(
        &self,
        pixels: &[[u8; 4]],
        width: u32,
        height: u32,
    ) -> Result<Vec<[u8; 4]>, ColorGradeError> {
        self.validate()?;
        let expected = validate_color_grade_dimensions(width, height)?;
        if pixels.len() != expected {
            return Err(ColorGradeError::PixelCountMismatch {
                expected,
                actual: pixels.len(),
            });
        }
        let mut out = Vec::with_capacity(expected);
        let w = width as usize;
        let h = height as usize;
        for (index, px) in pixels.iter().enumerate() {
            let x = index % w;
            let y = index / w;
            let u = if w <= 1 {
                0.5
            } else {
                (x as f32 + 0.5) / w as f32
            };
            let v = if h <= 1 {
                0.5
            } else {
                (y as f32 + 0.5) / h as f32
            };
            let linear = [
                srgb_u8_to_linear_f32(px[0]),
                srgb_u8_to_linear_f32(px[1]),
                srgb_u8_to_linear_f32(px[2]),
            ];
            let graded = self.grade_linear_rgb(linear, Some([u, v]))?;
            let mapped = self.tonemap_linear_rgb(graded)?;
            let encoded = self.encode_display_rgb(mapped)?;
            out.push([
                float_to_u8(encoded[0]),
                float_to_u8(encoded[1]),
                float_to_u8(encoded[2]),
                px[3],
            ]);
        }
        Ok(out)
    }

    /// Apply the color grade to an RGBA8 [`TextureAsset`], returning a new asset.
    pub fn apply_to_image_asset(
        &self,
        texture: &TextureAsset,
    ) -> Result<TextureAsset, ColorGradeError> {
        let pixels = rgba8_flat_to_pixels(&texture.rgba8)?;
        let graded = self.apply_to_rgba8(&pixels, texture.width, texture.height)?;
        let mut rgba8 = Vec::with_capacity(graded.len() * 4);
        for px in graded {
            rgba8.extend_from_slice(&px);
        }
        TextureAsset::new(texture.width, texture.height, rgba8).map_err(|_| {
            ColorGradeError::InvalidOgon("graded texture could not be constructed".into())
        })
    }

    /// Serialize to a canonical deterministic schema-1 OGON string.
    pub fn to_ogon_string(&self) -> Result<String, ColorGradeError> {
        let document = self.to_ogon_document()?;
        let text = document.to_ogon().map_err(ColorGradeError::Ogon)?;
        if text.len() > MAX_COLOR_GRADE_OGON_BYTES {
            return Err(ColorGradeError::OgonTooLarge {
                size: text.len(),
                limit: MAX_COLOR_GRADE_OGON_BYTES,
            });
        }
        Ok(text)
    }

    /// Parse a strict schema-1 OGON string.
    pub fn from_ogon_string(text: &str) -> Result<Self, ColorGradeError> {
        if text.len() > MAX_COLOR_GRADE_OGON_BYTES {
            return Err(ColorGradeError::OgonTooLarge {
                size: text.len(),
                limit: MAX_COLOR_GRADE_OGON_BYTES,
            });
        }
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err(color_grade_invalid_ogon("color grade OGON is empty"));
        }
        if trimmed.starts_with('{') || trimmed.starts_with('[') {
            return Err(ColorGradeError::JsonNotAllowed);
        }
        let document = OgonDocument::parse(text).map_err(ColorGradeError::Ogon)?;
        Self::from_ogon_document(&document)
    }

    fn to_ogon_document(self) -> Result<OgonDocument, ColorGradeError> {
        self.validate()?;
        let mut custom = BTreeMap::new();
        custom.insert("format".to_owned(), COLOR_GRADE_OGON_FORMAT.to_owned());
        custom.insert("schema".to_owned(), COLOR_GRADE_OGON_SCHEMA.to_owned());
        let metadata = OgonMetadata {
            version: Some(OGON_VERSION.to_owned()),
            author: None,
            description: None,
            custom,
        };

        let mut node = OgonNode::new(COLOR_GRADE_OGON_NODE_TYPE, COLOR_GRADE_OGON_NODE_ID);
        node.attributes.insert(
            "schema".to_owned(),
            OgonValue::Int(COLOR_GRADE_SCHEMA_U64 as i64),
        );
        node.attributes.insert(
            "exposure_ev".to_owned(),
            OgonValue::Float(f64::from(self.exposure_ev)),
        );
        node.attributes.insert(
            "tone_map".to_owned(),
            OgonValue::String(self.tone_map.as_str().to_owned()),
        );
        node.attributes
            .insert("gamma".to_owned(), OgonValue::Float(f64::from(self.gamma)));
        node.attributes.insert(
            "contrast".to_owned(),
            OgonValue::Float(f64::from(self.contrast)),
        );
        node.attributes.insert(
            "saturation".to_owned(),
            OgonValue::Float(f64::from(self.saturation)),
        );
        node.attributes.insert(
            "temperature".to_owned(),
            OgonValue::Float(f64::from(self.temperature)),
        );
        node.attributes
            .insert("tint".to_owned(), OgonValue::Float(f64::from(self.tint)));
        node.attributes.insert(
            "vignette_intensity".to_owned(),
            OgonValue::Float(f64::from(self.vignette_intensity)),
        );

        let mut document = OgonDocument::new();
        document.metadata = metadata;
        document
            .graph
            .add_node(node)
            .map_err(ColorGradeError::Ogon)?;
        Ok(document)
    }

    fn from_ogon_document(document: &OgonDocument) -> Result<Self, ColorGradeError> {
        Self::validate_color_grade_ogon_envelope(document)?;
        let node = document
            .graph
            .nodes
            .first()
            .ok_or_else(|| color_grade_invalid_ogon("missing color grade node"))?;
        Self::validate_color_grade_ogon_node(node)?;

        let schema_value = node
            .attributes
            .get("schema")
            .and_then(OgonValue::as_int)
            .ok_or_else(|| color_grade_invalid_ogon("schema must be an integer"))?;
        if schema_value < 0 || (schema_value as u64) != COLOR_GRADE_SCHEMA_U64 {
            return Err(ColorGradeError::UnsupportedSchema(schema_value.to_string()));
        }

        let tone_map = node
            .attributes
            .get("tone_map")
            .and_then(OgonValue::as_str)
            .ok_or_else(|| color_grade_invalid_ogon("tone_map must be a string"))?;
        let tone_map = ToneMapOperator::from_name(tone_map)?;

        let settings = Self {
            exposure_ev: ogon_float_attr(node, "exposure_ev")?,
            tone_map,
            gamma: ogon_float_attr(node, "gamma")?,
            contrast: ogon_float_attr(node, "contrast")?,
            saturation: ogon_float_attr(node, "saturation")?,
            temperature: ogon_float_attr(node, "temperature")?,
            tint: ogon_float_attr(node, "tint")?,
            vignette_intensity: ogon_float_attr(node, "vignette_intensity")?,
        };
        settings.validate()?;
        Ok(settings)
    }

    fn validate_color_grade_ogon_envelope(document: &OgonDocument) -> Result<(), ColorGradeError> {
        let format = document
            .metadata
            .custom
            .get("format")
            .ok_or_else(|| color_grade_invalid_ogon("missing metadata.custom.format"))?;
        if format != COLOR_GRADE_OGON_FORMAT {
            return Err(ColorGradeError::UnsupportedFormat(format.clone()));
        }
        let schema = document
            .metadata
            .custom
            .get("schema")
            .ok_or_else(|| color_grade_invalid_ogon("missing metadata.custom.schema"))?;
        if schema != COLOR_GRADE_OGON_SCHEMA {
            return Err(ColorGradeError::UnsupportedSchema(schema.clone()));
        }
        if !document.schemas.is_empty() {
            return Err(color_grade_invalid_ogon(
                "color grade OGON document must not contain schemas",
            ));
        }
        if !document.graph.edges.is_empty() {
            return Err(color_grade_invalid_ogon(
                "color grade OGON document must not contain edges",
            ));
        }
        if !document.graph.data_blocks.is_empty()
            || !document.graph.tables.is_empty()
            || !document.graph.templates.is_empty()
        {
            return Err(color_grade_invalid_ogon(
                "color grade OGON document must not contain data/table/template blocks",
            ));
        }
        if document.graph.nodes.len() != 1 {
            return Err(color_grade_invalid_ogon(format!(
                "color grade OGON document must contain exactly one node, got {}",
                document.graph.nodes.len()
            )));
        }
        Ok(())
    }

    fn validate_color_grade_ogon_node(node: &OgonNode) -> Result<(), ColorGradeError> {
        if node.type_name != COLOR_GRADE_OGON_NODE_TYPE {
            return Err(color_grade_invalid_ogon(format!(
                "node type must be {:?}, got {:?}",
                COLOR_GRADE_OGON_NODE_TYPE, node.type_name
            )));
        }
        if node.id != COLOR_GRADE_OGON_NODE_ID {
            return Err(color_grade_invalid_ogon(format!(
                "node id must be {:?}, got {:?}",
                COLOR_GRADE_OGON_NODE_ID, node.id
            )));
        }
        if !node.tags.is_empty() {
            return Err(color_grade_invalid_ogon(
                "color grade node must not have tags",
            ));
        }

        let expected_keys = [
            "contrast",
            "exposure_ev",
            "gamma",
            "saturation",
            "schema",
            "temperature",
            "tint",
            "tone_map",
            "vignette_intensity",
        ];
        for key in node.attributes.keys() {
            if !expected_keys
                .iter()
                .any(|expected| expected == &key.as_str())
            {
                return Err(color_grade_invalid_ogon(format!(
                    "unknown color grade attribute {key:?}"
                )));
            }
        }
        for key in expected_keys {
            if !node.attributes.contains_key(key) {
                return Err(color_grade_invalid_ogon(format!(
                    "missing color grade attribute {key:?}"
                )));
            }
        }
        Ok(())
    }
}

fn ogon_float_attr(node: &OgonNode, key: &str) -> Result<f32, ColorGradeError> {
    let value = node.attributes.get(key).ok_or_else(|| {
        color_grade_invalid_ogon(format!("missing color grade attribute {key:?}"))
    })?;
    let number = match value {
        OgonValue::Float(number) => *number,
        OgonValue::Int(number) => *number as f64,
        _ => {
            return Err(color_grade_invalid_ogon(format!(
                "color grade attribute {key:?} must be a number"
            )))
        }
    };
    if !number.is_finite() {
        return Err(color_grade_invalid_ogon(format!(
            "color grade attribute {key:?} must be finite"
        )));
    }
    let as_f32 = number as f32;
    if !as_f32.is_finite() {
        return Err(color_grade_invalid_ogon(format!(
            "color grade attribute {key:?} is out of f32 range"
        )));
    }
    // Reject values that cannot round-trip through f32 without becoming infinity/NaN.
    // Also reject obvious overflow magnitude outside plausible setting ranges by later validate().
    Ok(as_f32)
}

fn float_to_u8(value: f32) -> u8 {
    let clamped = clamp01(value);
    let scaled = (clamped * 255.0 + 0.5).floor();
    if scaled >= 255.0 {
        return 255;
    }
    if scaled <= 0.0 {
        return 0;
    }
    let mut n: u8 = 0;
    let mut rem = scaled;
    if rem >= 128.0 {
        n += 128;
        rem -= 128.0;
    }
    if rem >= 64.0 {
        n += 64;
        rem -= 64.0;
    }
    if rem >= 32.0 {
        n += 32;
        rem -= 32.0;
    }
    if rem >= 16.0 {
        n += 16;
        rem -= 16.0;
    }
    if rem >= 8.0 {
        n += 8;
        rem -= 8.0;
    }
    if rem >= 4.0 {
        n += 4;
        rem -= 4.0;
    }
    if rem >= 2.0 {
        n += 2;
        rem -= 2.0;
    }
    if rem >= 1.0 {
        n += 1;
    }
    n
}

fn tonemap_aces_fitted(x: f32) -> f32 {
    // ACES fitted curve (Krzysztof Narkowicz approximation).
    let a = 2.51_f32;
    let b = 0.03_f32;
    let c = 2.43_f32;
    let d = 0.59_f32;
    let e = 0.14_f32;
    let numerator = x * (a * x + b);
    let denominator = x * (c * x + d) + e;
    if denominator.abs() <= f32::EPSILON {
        0.0
    } else {
        (numerator / denominator).clamp(0.0, 1.0)
    }
}

fn tonemap_neutral(x: f32) -> f32 {
    // Gentle shoulder curve: x*(1 + x/k) / (1 + x), k controls shoulder.
    // Monotonic, maps 0->0, approaches 1 as x->inf.
    let k = 4.0_f32;
    let numerator = x * (1.0 + x / k);
    let denominator = 1.0 + x;
    if denominator <= 0.0 {
        0.0
    } else {
        (numerator / denominator).clamp(0.0, 1.0)
    }
}

fn tonemap_filmic(x: f32) -> f32 {
    // Hable/Uncharted2-style curve fit (reduced), then normalized.
    fn uncharted2(x: f32) -> f32 {
        let a = 0.15_f32;
        let b = 0.50_f32;
        let c = 0.10_f32;
        let d = 0.20_f32;
        let e = 0.02_f32;
        let f = 0.30_f32;
        ((x * (a * x + c * b) + d * e) / (x * (a * x + b) + d * f)) - e / f
    }
    let exposure_bias = 2.0_f32;
    let curr = uncharted2(exposure_bias * x);
    let white_scale = 1.0 / uncharted2(11.2_f32);
    (curr * white_scale).clamp(0.0, 1.0)
}

fn rgba8_flat_to_pixels(rgba8: &[u8]) -> Result<Vec<[u8; 4]>, ColorGradeError> {
    if rgba8.len() % 4 != 0 {
        return Err(ColorGradeError::PixelCountMismatch {
            expected: rgba8.len() / 4 * 4,
            actual: rgba8.len(),
        });
    }
    let mut out = Vec::with_capacity(rgba8.len() / 4);
    for chunk in rgba8.chunks_exact(4) {
        out.push([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resource::ResourceArena;
    struct MinimalRenderer;

    impl Renderer for MinimalRenderer {
        fn begin_frame(&mut self, _viewport: [u32; 2]) -> Result<(), String> {
            Ok(())
        }

        fn submit(&mut self, _commands: &[DrawCommand]) -> Result<(), String> {
            Ok(())
        }

        fn end_frame(&mut self) -> Result<(), String> {
            Ok(())
        }
    }

    #[derive(Clone, Default)]
    struct ForwardingMock {
        calls: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    }

    impl ForwardingMock {
        fn record(&self, entry: String) {
            self.calls.lock().unwrap().push(entry);
        }
    }

    impl Renderer for ForwardingMock {
        fn backend_info(&self) -> Option<String> {
            self.record("backend_info".to_owned());
            Some("mock backend".to_owned())
        }

        fn framebuffer_size(&self) -> [u32; 2] {
            self.record("framebuffer_size".to_owned());
            [2560, 1440]
        }

        fn begin_frame(&mut self, _viewport: [u32; 2]) -> Result<(), String> {
            Ok(())
        }

        fn submit(&mut self, _commands: &[DrawCommand]) -> Result<(), String> {
            Ok(())
        }

        fn end_frame(&mut self) -> Result<(), String> {
            Ok(())
        }

        fn upload_skinned_mesh(
            &mut self,
            handle: ResourceHandle,
            mesh: &MeshAsset,
            weights: &[SkinWeights],
        ) -> Result<(), String> {
            validate_skinned_mesh(mesh, weights)?;
            self.record(format!("upload_skinned_mesh:{handle:?}"));
            Ok(())
        }

        fn upload_skinned_palette(
            &mut self,
            handle: ResourceHandle,
            palette: &[Motor],
        ) -> Result<(), String> {
            validate_skinned_palette(palette)?;
            self.record(format!("upload_skinned_palette:{handle:?}"));
            Ok(())
        }

        fn update_skinned_palette(
            &mut self,
            handle: ResourceHandle,
            palette: &[Motor],
        ) -> Result<(), String> {
            validate_skinned_palette(palette)?;
            self.record(format!("update_skinned_palette:{handle:?}"));
            Ok(())
        }

        fn update_skinned_mesh_vertices(
            &mut self,
            handle: ResourceHandle,
            positions: &[[f32; 3]],
            normals: &[[f32; 3]],
        ) -> Result<(), String> {
            if positions.len() != normals.len() {
                return Err("mismatched vertex update".into());
            }
            self.record(format!(
                "update_skinned_mesh_vertices:{handle:?}:{}",
                positions.len()
            ));
            Ok(())
        }

        fn release_resource(&mut self, handle: ResourceHandle) -> Result<(), String> {
            self.record(format!("release_resource:{handle:?}"));
            Ok(())
        }

        fn release_all(&mut self) -> Result<(), String> {
            self.record("release_all".to_owned());
            Ok(())
        }
    }

    #[test]
    fn default_submit_ui_returns_explicit_error() {
        let mut renderer = MinimalRenderer;
        let error = renderer
            .submit_ui(&UiDrawList::new(), &BTreeMap::new(), [16, 16])
            .unwrap_err();
        assert!(error.contains("not supported"), "unexpected error: {error}");

        let mut boxed: Box<dyn Renderer> = Box::new(MinimalRenderer);
        let error = boxed
            .submit_ui(&UiDrawList::new(), &BTreeMap::new(), [16, 16])
            .unwrap_err();
        assert!(error.contains("not supported"), "unexpected error: {error}");
    }

    #[test]
    fn creates_projection_and_view_matrices() {
        let mut camera = Camera::default();
        camera.set_perspective(1.0, 16.0 / 9.0, 0.1, 100.0).unwrap();
        camera
            .look_at([0.0, 0.0, 3.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
            .unwrap();
        assert!(camera.projection()[0].is_finite());
        assert!((camera.view()[14] - -3.0).abs() < 0.0001);
    }
    #[test]
    fn command_buffer_enforces_recording_lifecycle_and_owns_commands() {
        let mut arena = ResourceArena::new();
        let mesh = arena.insert(()).unwrap();
        let material = arena.insert(()).unwrap();
        let mut commands = CommandBuffer::default();
        assert_eq!(commands.end(), Err(CommandBufferError::NotRecording));
        commands.begin().unwrap();
        assert_eq!(
            commands.push(DrawCommand::SetViewport {
                x: 0,
                y: 0,
                width: 0,
                height: 10
            }),
            Err(CommandBufferError::InvalidViewport)
        );
        commands
            .push(DrawCommand::Clear {
                color: [0.0, 0.0, 0.0, 1.0],
                depth: 1.0,
            })
            .unwrap();
        commands.end().unwrap();
        assert_eq!(commands.commands().len(), 1);

        commands.begin().unwrap();
        let mut nan_matrix = identity();
        nan_matrix[5] = f32::NAN;
        assert_eq!(
            commands.push(DrawCommand::SetCamera {
                view: nan_matrix,
                projection: identity(),
            }),
            Err(CommandBufferError::NonFiniteMatrix)
        );
        assert_eq!(
            commands.push(DrawCommand::DrawIndexed {
                mesh,
                material,
                model: nan_matrix,
                index_count: 3,
            }),
            Err(CommandBufferError::NonFiniteMatrix)
        );
        assert_eq!(
            commands.push(DrawCommand::Clear {
                color: [f32::NAN, 0.0, 0.0, 1.0],
                depth: 1.0,
            }),
            Err(CommandBufferError::NonFiniteColor)
        );
        assert_eq!(
            commands.push(DrawCommand::Clear {
                color: [0.0; 4],
                depth: 1.5,
            }),
            Err(CommandBufferError::InvalidDepth)
        );
        assert!(commands.commands().is_empty());
    }

    fn skinned_test_mesh(with_normals: bool) -> MeshAsset {
        let mesh = MeshAsset::new(
            vec![
                crate::assets::Vertex3::new([0.0, 0.0, 0.0], [0.0, 0.0]),
                crate::assets::Vertex3::new([1.0, 0.0, 0.0], [1.0, 0.0]),
                crate::assets::Vertex3::new([0.0, 1.0, 0.0], [0.0, 1.0]),
            ],
            vec![0, 1, 2],
        )
        .unwrap();
        if with_normals {
            mesh.with_normals(vec![[0.0, 0.0, 1.0]; 3]).unwrap()
        } else {
            mesh
        }
    }

    #[test]
    fn command_buffer_accepts_draw_skinned_and_validates_model_and_index_count() {
        let mut arena = ResourceArena::<()>::new();
        let mesh = arena.insert(()).unwrap();
        let material = arena.insert(()).unwrap();
        let palette = arena.insert(()).unwrap();
        let mut commands = CommandBuffer::default();
        commands.begin().unwrap();
        commands
            .push(DrawCommand::DrawSkinned {
                mesh,
                material,
                model: identity(),
                index_count: 3,
                palette,
            })
            .unwrap();
        assert_eq!(commands.commands().len(), 1);
        assert!(matches!(
            commands.commands()[0],
            DrawCommand::DrawSkinned {
                mesh: command_mesh,
                material: command_material,
                index_count: 3,
                palette: command_palette,
                ..
            } if command_mesh == mesh
                && command_material == material
                && command_palette == palette
        ));

        let mut nan_matrix = identity();
        nan_matrix[10] = f32::NAN;
        assert_eq!(
            commands.push(DrawCommand::DrawSkinned {
                mesh,
                material,
                model: nan_matrix,
                index_count: 3,
                palette,
            }),
            Err(CommandBufferError::NonFiniteMatrix)
        );
        assert_eq!(
            commands.push(DrawCommand::DrawSkinned {
                mesh,
                material,
                model: identity(),
                index_count: 0,
                palette,
            }),
            Err(CommandBufferError::InvalidIndexCount)
        );
        assert_eq!(commands.commands().len(), 1);
        commands.end().unwrap();
    }

    #[test]
    fn default_and_boxed_skinned_renderer_methods_forward_explicitly() {
        let mesh = skinned_test_mesh(true);
        let weights = vec![SkinWeights::rigid(0); 3];
        let palette = [Motor::identity()];
        let mut arena = ResourceArena::<()>::new();
        let handle = arena.insert(()).unwrap();

        let mut minimal = MinimalRenderer;
        assert!(minimal
            .upload_skinned_mesh(handle, &mesh, &weights)
            .unwrap_err()
            .contains("does not support"));
        assert!(minimal
            .upload_skinned_palette(handle, &palette)
            .unwrap_err()
            .contains("does not support"));
        assert!(minimal
            .update_skinned_palette(handle, &palette)
            .unwrap_err()
            .contains("does not support"));

        let mock = ForwardingMock::default();
        let calls = std::sync::Arc::clone(&mock.calls);
        let mut boxed: Box<dyn Renderer> = Box::new(mock);
        boxed.upload_skinned_mesh(handle, &mesh, &weights).unwrap();
        boxed.upload_skinned_palette(handle, &palette).unwrap();
        boxed
            .update_skinned_palette(handle, &[Motor::translation(1.0, 2.0, 3.0).unwrap()])
            .unwrap();
        boxed.release_resource(handle).unwrap();
        boxed.release_all().unwrap();
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 5);
        assert!(calls[0].starts_with("upload_skinned_mesh:"));
        assert!(calls[1].starts_with("upload_skinned_palette:"));
        assert!(calls[2].starts_with("update_skinned_palette:"));
        assert!(calls[3].starts_with("release_resource:"));
        assert_eq!(calls[4], "release_all");
    }

    #[test]
    fn framebuffer_size_defaults_and_box_forwards_backend_info_and_vertex_updates() {
        let mut minimal = MinimalRenderer;
        assert_eq!(minimal.framebuffer_size(), [0, 0]);
        assert_eq!(minimal.backend_info(), None);
        let handle = ResourceArena::<()>::new().insert(()).unwrap();
        let error = minimal
            .update_skinned_mesh_vertices(handle, &[[0.0; 3]], &[[0.0, 0.0, 1.0]])
            .unwrap_err();
        assert!(
            error.contains("does not support"),
            "unexpected error: {error}"
        );

        let mock = ForwardingMock::default();
        let calls = std::sync::Arc::clone(&mock.calls);
        let mut boxed: Box<dyn Renderer> = Box::new(mock);
        assert_eq!(boxed.framebuffer_size(), [2560, 1440]);
        assert_eq!(boxed.backend_info().as_deref(), Some("mock backend"));
        boxed
            .update_skinned_mesh_vertices(handle, &[[1.0, 2.0, 3.0]], &[[0.0, 0.0, 1.0]])
            .unwrap();
        let error = boxed
            .update_skinned_mesh_vertices(handle, &[[1.0, 2.0, 3.0]], &[])
            .unwrap_err();
        assert!(error.contains("mismatched"), "unexpected error: {error}");
        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 3);
        assert_eq!(calls[0], "framebuffer_size");
        assert_eq!(calls[1], "backend_info");
        assert!(calls[2].starts_with("update_skinned_mesh_vertices:"));
    }

    #[test]
    fn skinned_vertex_update_helper_is_transactional_and_normalizes_normals() {
        let mut positions = vec![0.0_f32, 0.0, 0.0, 1.0, 1.0, 1.0];
        let mut normals = vec![0.0_f32, 0.0, 1.0, 0.0, 1.0, 0.0];
        let original_positions = positions.clone();
        let original_normals = normals.clone();

        let assert_unchanged = |positions: &[f32], normals: &[f32]| {
            assert_eq!(positions, original_positions.as_slice());
            assert_eq!(normals, original_normals.as_slice());
        };

        let error = update_skinned_mesh_vertex_buffers(
            2,
            &mut positions,
            &mut normals,
            &[[0.0; 3]],
            &[[0.0, 0.0, 1.0]; 2],
        )
        .unwrap_err();
        assert!(error.contains("positions"), "unexpected error: {error}");
        assert_unchanged(&positions, &normals);

        let nan_positions = [[0.0, f32::NAN, 0.0], [1.0, 1.0, 1.0]];
        let error = update_skinned_mesh_vertex_buffers(
            2,
            &mut positions,
            &mut normals,
            &nan_positions,
            &[[0.0, 0.0, 1.0]; 2],
        )
        .unwrap_err();
        assert!(error.contains("non-finite"), "unexpected error: {error}");
        assert_unchanged(&positions, &normals);

        let inf_normals = [[0.0, 0.0, f32::INFINITY], [0.0, 0.0, 1.0]];
        let error = update_skinned_mesh_vertex_buffers(
            2,
            &mut positions,
            &mut normals,
            &[[0.0; 3]; 2],
            &inf_normals,
        )
        .unwrap_err();
        assert!(error.contains("non-finite"), "unexpected error: {error}");
        assert_unchanged(&positions, &normals);

        let degenerate_normals = [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]];
        let error = update_skinned_mesh_vertex_buffers(
            2,
            &mut positions,
            &mut normals,
            &[[0.0; 3]; 2],
            &degenerate_normals,
        )
        .unwrap_err();
        assert!(error.contains("degenerate"), "unexpected error: {error}");
        assert_unchanged(&positions, &normals);

        assert!(
            update_skinned_mesh_vertex_buffers(0, &mut Vec::new(), &mut Vec::new(), &[], &[])
                .is_err()
        );

        // Inconsistent pre-existing flat buffers are rejected without mutation.
        let mut short_positions = vec![1.0_f32; 3];
        let mut matching_normals = vec![0.0_f32, 0.0, 1.0, 0.0, 0.0, 1.0];
        let error = update_skinned_mesh_vertex_buffers(
            2,
            &mut short_positions,
            &mut matching_normals,
            &[[2.0, 3.0, 4.0], [5.0, 6.0, 7.0]],
            &[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        )
        .unwrap_err();
        assert!(
            error.contains("buffers have lengths"),
            "unexpected error: {error}"
        );
        assert_eq!(short_positions, vec![1.0; 3]);

        update_skinned_mesh_vertex_buffers(
            2,
            &mut positions,
            &mut normals,
            &[[2.0, 3.0, 4.0], [5.0, 6.0, 7.0]],
            &[[0.0, 0.0, 2.0], [3.0, 4.0, 0.0]],
        )
        .unwrap();
        assert_eq!(positions, vec![2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        assert_eq!(normals.len(), 6);
        assert!(normals[0].abs() < 1e-6 && normals[1].abs() < 1e-6);
        assert!((normals[2] - 1.0).abs() < 1e-6);
        assert!((normals[3] - 0.6).abs() < 1e-6);
        assert!((normals[4] - 0.8).abs() < 1e-6);
        assert!(normals[5].abs() < 1e-6);

        let updated_positions = positions.clone();
        let updated_normals = normals.clone();
        assert!(update_skinned_mesh_vertex_buffers(
            2,
            &mut positions,
            &mut normals,
            &[[0.0, f32::NAN, 0.0], [1.0, 1.0, 1.0]],
            &[[0.0, 0.0, 1.0]; 2],
        )
        .is_err());
        assert_eq!(positions, updated_positions);
        assert_eq!(normals, updated_normals);
    }

    #[test]
    fn skinned_mesh_and_palette_validation_helpers_reject_bad_inputs() {
        let mesh = skinned_test_mesh(true);
        let weights = vec![SkinWeights::rigid(2); 3];
        validate_skinned_mesh(&mesh, &weights).unwrap();
        assert_eq!(skinned_max_joint_used(&weights), 2);
        assert_eq!(skinned_max_joint_used(&[SkinWeights::rigid(0)]), 0);

        let mut empty = skinned_test_mesh(true);
        empty.vertices.clear();
        empty.indices.clear();
        assert!(validate_skinned_mesh(&empty, &[])
            .unwrap_err()
            .contains("empty"));
        let mut bad_index = skinned_test_mesh(true);
        bad_index.indices = vec![0, 1, 7];
        assert!(validate_skinned_mesh(&bad_index, &weights)
            .unwrap_err()
            .contains("index"));
        assert!(validate_skinned_mesh(&mesh, &weights[..2])
            .unwrap_err()
            .contains("weight entries"));

        let mut bad_weight = weights.clone();
        bad_weight[1] = SkinWeights::rigid(64);
        let error = validate_skinned_mesh(&mesh, &bad_weight).unwrap_err();
        assert!(error.contains("invalid skin weights at vertex 1"));

        let mut bad_weights_sum = weights.clone();
        bad_weights_sum[0] = SkinWeights {
            joints: [0; 8],
            weights: [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        };
        assert!(validate_skinned_mesh(&mesh, &bad_weights_sum)
            .unwrap_err()
            .contains("vertex 0"));

        let no_normals = skinned_test_mesh(false);
        assert!(validate_skinned_mesh(&no_normals, &weights)
            .unwrap_err()
            .contains("normal"));

        validate_skinned_palette(&[Motor::identity()]).unwrap();
        assert!(validate_skinned_palette(&[])
            .unwrap_err()
            .contains("joint count"));
        let too_many = vec![Motor::identity(); crate::shader::SKINNED_MAX_JOINTS + 1];
        assert!(validate_skinned_palette(&too_many)
            .unwrap_err()
            .contains("joint count"));
        assert!(validate_skinned_palette(&[Motor::identity(), huge_translation_motor()]).is_err());

        let translated = Motor::translation(1.0, -2.0, 3.5).unwrap();
        let matrix = motor_to_palette_matrix(&translated, 0).unwrap();
        for index in 0..16 {
            assert_eq!(matrix[index], translated.to_matrix().unwrap()[index]);
        }
        assert_eq!([matrix[12], matrix[13], matrix[14]], [1.0, -2.0, 3.5]);
    }

    #[test]
    fn skin_attribute_packing_splits_eight_influences_and_zeroes_legacy_block() {
        assert_eq!(SKIN_ATTRIBUTE_BLOCKS, 2);
        assert_eq!(SKIN_VERTEX_ATTRIBUTE_FLOATS, 16);
        let eight = SkinWeights::canonicalize(&[
            (0, 1.0),
            (1, 2.0),
            (2, 3.0),
            (3, 4.0),
            (4, 5.0),
            (5, 6.0),
            (6, 7.0),
            (7, 8.0),
        ])
        .unwrap();
        let legacy = SkinWeights::canonicalize(&[(2, 0.5), (5, 0.5)]).unwrap();
        let packed = pack_skin_attributes(&[eight, legacy]);
        assert_eq!(packed.joints0.len(), 8);
        assert_eq!(packed.weights0.len(), 8);
        assert_eq!(packed.joints1.len(), 8);
        assert_eq!(packed.weights1.len(), 8);
        // Eight-influence vertex: joints sorted by descending weight 7..0.
        assert_eq!(
            &packed.joints0[0..4],
            &[7.0, 6.0, 5.0, 4.0],
            "first block joints"
        );
        assert_eq!(
            &packed.joints1[0..4],
            &[3.0, 2.0, 1.0, 0.0],
            "second block joints"
        );
        assert_eq!(&packed.weights0[0..4], &eight.weights[0..4]);
        assert_eq!(&packed.weights1[0..4], &eight.weights[4..8]);
        // Legacy four-influence vertex keeps the first block and zeroes the second.
        assert_eq!(&packed.joints0[4..8], &[2.0, 5.0, 0.0, 0.0]);
        assert_eq!(&packed.weights0[4..8], &[0.5, 0.5, 0.0, 0.0]);
        assert_eq!(&packed.joints1[4..8], &[0.0; 4]);
        assert_eq!(&packed.weights1[4..8], &[0.0; 4]);
    }

    #[test]
    fn skinned_validation_covers_second_influence_block_and_palette_boundary() {
        let mesh = skinned_test_mesh(true);
        let eight = SkinWeights::canonicalize(&[
            (0, 1.0),
            (1, 2.0),
            (2, 3.0),
            (3, 4.0),
            (4, 5.0),
            (5, 6.0),
            (6, 7.0),
            (7, 8.0),
        ])
        .unwrap();
        let weights = vec![eight; 3];
        validate_skinned_mesh(&mesh, &weights).unwrap();
        assert_eq!(skinned_max_joint_used(&weights), 7);
        // Joint 63 is the largest index accepted by the 64-joint GPU palette;
        // joint 64 is rejected with a typed validation message.
        let mut edge = weights.clone();
        edge[1] = SkinWeights::rigid(63);
        validate_skinned_mesh(&mesh, &edge).unwrap();
        assert_eq!(skinned_max_joint_used(&edge), 63);
        let mut over = weights;
        over[2] = SkinWeights::rigid(64);
        assert!(validate_skinned_mesh(&mesh, &over)
            .unwrap_err()
            .contains("vertex 2"));
    }

    #[test]
    fn render_scene_records_camera_clear_and_draws_transactionally() {
        let mut arena = ResourceArena::new();
        let handle_a = arena.insert(()).unwrap();
        let handle_b = arena.insert(()).unwrap();
        let material = arena.insert(()).unwrap();
        let mut scene = RenderScene::default();
        scene.add(Renderable::identity(handle_a, material));
        scene.add(Renderable::identity(handle_b, material));
        let camera = Camera::default();
        let mut buffer = CommandBuffer::default();
        let recorded = scene
            .record(&mut buffer, &camera, [0.1, 0.2, 0.3, 1.0], 1.0, |handle| {
                if handle == handle_a {
                    Some(3)
                } else if handle == handle_b {
                    Some(6)
                } else {
                    None
                }
            })
            .unwrap();
        assert_eq!(recorded, 2);
        assert_eq!(buffer.commands().len(), 4);
        assert!(matches!(
            buffer.commands()[0],
            DrawCommand::SetCamera { .. }
        ));
        assert!(matches!(buffer.commands()[1], DrawCommand::Clear { .. }));

        let mut bad = RenderScene::default();
        bad.add(Renderable::new(
            handle_a,
            material,
            huge_translation_motor(),
        ));
        let mut untouched = CommandBuffer::default();
        assert!(matches!(
            bad.record(&mut untouched, &camera, [0.0; 4], 1.0, |_| Some(3)),
            Err(RenderSceneError::NonFiniteTransform(0))
        ));
        assert!(untouched.commands().is_empty());
        assert!(matches!(
            scene.record(&mut untouched, &camera, [0.0; 4], 1.0, |_| None),
            Err(RenderSceneError::UnknownMesh(_))
        ));
        assert!(matches!(
            scene.record(&mut untouched, &camera, [0.0; 4], 2.0, |_| Some(3)),
            Err(RenderSceneError::InvalidDepth)
        ));
        assert!(matches!(
            scene.record(&mut untouched, &camera, [f32::NAN; 4], 1.0, |_| Some(3)),
            Err(RenderSceneError::InvalidClearColor)
        ));
    }

    #[test]
    fn rejects_degenerate_camera_without_mutating_previous_view() {
        let mut camera = Camera::default();
        let initial = camera.view;
        assert_eq!(
            camera.look_at([0.0; 3], [0.0; 3], [0.0, 1.0, 0.0]),
            Err(CameraError::DegenerateView)
        );
        assert_eq!(camera.view, initial);
    }

    fn assert_close(actual: f32, expected: f32, tolerance: f32) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected}, got {actual}, tolerance {tolerance}"
        );
    }

    fn assert_point_close(actual: [f32; 3], expected: [f32; 3], tolerance: f32) {
        for index in 0..3 {
            assert_close(actual[index], expected[index], tolerance);
        }
    }

    fn assert_matrix_close(actual: &Mat4, expected: &Mat4, tolerance: f32) {
        for index in 0..16 {
            assert_close(actual[index], expected[index], tolerance);
        }
    }

    fn transform_point(matrix: &Mat4, point: [f32; 3]) -> [f32; 3] {
        [
            matrix[0] * point[0] + matrix[4] * point[1] + matrix[8] * point[2] + matrix[12],
            matrix[1] * point[0] + matrix[5] * point[1] + matrix[9] * point[2] + matrix[13],
            matrix[2] * point[0] + matrix[6] * point[1] + matrix[10] * point[2] + matrix[14],
        ]
    }

    fn huge_translation_motor() -> Motor {
        let mut coeffs = [0.0f32; 16];
        coeffs[0] = 1.0;
        coeffs[9] = 2.0e38;
        Motor::from_multivector(crate::ga::Pga3d::from_coefficients(coeffs).unwrap()).unwrap()
    }

    fn reference_look_at(eye: Vec3, center: Vec3, up: Vec3) -> Mat4 {
        let forward = normalize(sub(center, eye)).unwrap();
        let side = normalize(cross(forward, up)).unwrap();
        let corrected_up = cross(side, forward);
        let mut view = identity();
        view[0] = side[0];
        view[1] = corrected_up[0];
        view[2] = -forward[0];
        view[4] = side[1];
        view[5] = corrected_up[1];
        view[6] = -forward[1];
        view[8] = side[2];
        view[9] = corrected_up[2];
        view[10] = -forward[2];
        view[12] = -dot(side, eye);
        view[13] = -dot(corrected_up, eye);
        view[14] = dot(forward, eye);
        view
    }

    #[test]
    fn default_camera_uses_identity_motor_pose() {
        let camera = Camera::default();
        assert_eq!(camera.pose(), Motor::identity());
        assert_eq!(camera.view(), &identity());
        assert_eq!(camera.projection(), &identity());
        let derived_view = camera.pose().inverse().unwrap().to_matrix().unwrap();
        assert_matrix_close(camera.view(), &derived_view, 1e-6);
    }

    #[test]
    fn look_at_builds_rigid_motor_equivalent_to_reference_view() {
        let cases = [
            ([0.0, 0.0, 3.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            ([1.0, 2.0, 3.0], [-4.0, 0.5, 2.0], [0.2, 1.0, 0.1]),
            ([-3.0, 5.0, 2.0], [7.0, -1.0, 4.0], [0.0, 1.0, 0.0]),
            ([0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]),
            ([2.0, -1.0, 0.5], [2.0, 4.0, -2.5], [1.0, 0.0, 0.25]),
        ];
        for (eye, center, up) in cases {
            let mut camera = Camera::default();
            camera.look_at(eye, center, up).unwrap();
            let reference = reference_look_at(eye, center, up);
            assert_matrix_close(camera.view(), &reference, 2e-4);
            let derived_view = camera.pose().inverse().unwrap().to_matrix().unwrap();
            assert_matrix_close(camera.view(), &derived_view, 2e-5);

            let pose = camera.pose();
            assert_point_close(pose.apply_point([0.0, 0.0, 0.0]).unwrap(), eye, 2e-4);
            let forward = normalize(sub(center, eye)).unwrap();
            let side = normalize(cross(forward, up)).unwrap();
            let corrected_up = cross(side, forward);
            assert_point_close(
                pose.transform_direction([0.0, 0.0, -1.0]).unwrap(),
                forward,
                2e-4,
            );
            assert_point_close(
                pose.transform_direction([1.0, 0.0, 0.0]).unwrap(),
                side,
                2e-4,
            );
            assert_point_close(
                pose.transform_direction([0.0, 1.0, 0.0]).unwrap(),
                corrected_up,
                2e-4,
            );
        }
    }

    #[test]
    fn set_pose_with_axis_angle_motor_produces_expected_view_and_points() {
        let mut camera = Camera::default();
        camera.set_perspective(1.0, 4.0 / 3.0, 0.1, 100.0).unwrap();
        let pose = Motor::from_axis_angle(
            [0.0, 1.0, 0.0],
            std::f32::consts::FRAC_PI_2,
            [0.0, 0.0, 3.0],
        )
        .unwrap();
        camera.set_pose(pose).unwrap();
        assert_eq!(camera.pose(), pose);
        let expected_view = pose.inverse().unwrap().to_matrix().unwrap();
        assert_matrix_close(camera.view(), &expected_view, 1e-5);

        let local_ahead = [0.0, 0.0, -1.0];
        let world = pose.apply_point(local_ahead).unwrap();
        assert_point_close(world, [-1.0, 0.0, 3.0], 1e-4);
        assert_point_close(transform_point(camera.view(), world), local_ahead, 1e-4);

        let mut look_at_camera = Camera::default();
        look_at_camera
            .look_at([0.0, 0.0, 3.0], [-1.0, 0.0, 3.0], [0.0, 1.0, 0.0])
            .unwrap();
        assert_matrix_close(camera.view(), look_at_camera.view(), 2e-4);
    }

    #[test]
    fn composed_camera_poses_match_sequential_motor_application() {
        let parent = Motor::from_axis_angle([0.0, 1.0, 0.0], 0.75, [2.0, -1.0, 4.0]).unwrap();
        let local = Motor::translation(0.5, 1.5, -2.0)
            .unwrap()
            .compose(&Motor::rotation([1.0, 0.0, 0.0], -0.4).unwrap())
            .unwrap();
        let composed = parent.compose(&local).unwrap();
        let mut camera = Camera::default();
        camera.set_pose(composed).unwrap();
        assert_eq!(camera.pose(), composed);
        assert_matrix_close(
            camera.view(),
            &composed.inverse().unwrap().to_matrix().unwrap(),
            1e-5,
        );

        let probe = [0.5, -1.25, 2.0];
        let expected_world = parent
            .apply_point(local.apply_point(probe).unwrap())
            .unwrap();
        assert_point_close(composed.apply_point(probe).unwrap(), expected_world, 1e-4);
        assert_point_close(transform_point(camera.view(), expected_world), probe, 2e-4);
    }

    #[test]
    fn invalid_camera_updates_are_transactional() {
        let mut camera = Camera::default();
        camera.set_perspective(1.0, 16.0 / 9.0, 0.1, 100.0).unwrap();
        camera
            .look_at([1.0, 2.0, 8.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
            .unwrap();
        let initial_pose = camera.pose();
        let initial_view = *camera.view();
        let initial_projection = *camera.projection();

        assert_eq!(
            camera.look_at([1.0; 3], [1.0; 3], [0.0, 1.0, 0.0]),
            Err(CameraError::DegenerateView)
        );
        assert_eq!(camera.pose(), initial_pose);
        assert_eq!(camera.view(), &initial_view);
        assert_eq!(camera.projection(), &initial_projection);

        assert_eq!(
            camera.look_at([0.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 1.0, 0.0]),
            Err(CameraError::DegenerateView)
        );
        assert_eq!(camera.pose(), initial_pose);
        assert_eq!(camera.view(), &initial_view);

        let nan_cases = [
            ([f32::NAN, 0.0, 3.0], [0.0; 3], [0.0, 1.0, 0.0]),
            ([0.0, 0.0, 3.0], [f32::INFINITY, 0.0, 0.0], [0.0, 1.0, 0.0]),
            ([0.0, 0.0, 3.0], [0.0; 3], [0.0, f32::NAN, 1.0]),
        ];
        for (eye, center, up) in nan_cases {
            assert_eq!(
                camera.look_at(eye, center, up),
                Err(CameraError::DegenerateView)
            );
            assert_eq!(camera.pose(), initial_pose);
            assert_eq!(camera.view(), &initial_view);
        }

        // A finite even motor whose translation scales outside representable f32
        // view coefficients must be rejected without mutating the camera.
        let mut coeffs = [0.0f32; 16];
        coeffs[0] = 1.0;
        coeffs[9] = 2.0e38;
        let huge_translation =
            Motor::from_multivector(crate::ga::Pga3d::from_coefficients(coeffs).unwrap()).unwrap();
        assert_eq!(
            camera.set_pose(huge_translation),
            Err(CameraError::DegenerateView)
        );
        assert_eq!(camera.pose(), initial_pose);
        assert_eq!(camera.view(), &initial_view);
        assert_eq!(camera.projection(), &initial_projection);

        // Invalid multivectors cannot become motor poses at all.
        let mut odd = [0.0f32; 16];
        odd[1] = 1.0;
        assert!(
            Motor::from_multivector(crate::ga::Pga3d::from_coefficients(odd).unwrap()).is_err()
        );
        let mut non_finite = [0.0f32; 16];
        non_finite[0] = f32::NAN;
        assert!(crate::ga::Pga3d::from_coefficients(non_finite).is_err());
        assert_eq!(camera.pose(), initial_pose);
        assert_eq!(camera.view(), &initial_view);
    }

    #[test]
    fn render_scene_records_camera_view_and_projection_from_motor_pose() {
        let mut camera = Camera::default();
        camera.set_perspective(1.0, 3.0 / 2.0, 0.25, 50.0).unwrap();
        let pose = Motor::from_axis_angle([0.0, 1.0, 0.0], 0.5, [1.0, 2.0, 3.0]).unwrap();
        camera.set_pose(pose).unwrap();
        let scene = RenderScene::default();
        let mut buffer = CommandBuffer::default();
        let recorded = scene
            .record(&mut buffer, &camera, [0.05, 0.1, 0.15, 1.0], 1.0, |_| {
                Some(3)
            })
            .unwrap();
        assert_eq!(recorded, 0);
        assert_eq!(buffer.commands().len(), 2);
        match buffer.commands()[0] {
            DrawCommand::SetCamera { view, projection } => {
                assert_eq!(view, *camera.view());
                assert_eq!(projection, *camera.projection());
                assert_matrix_close(&view, &pose.inverse().unwrap().to_matrix().unwrap(), 1e-5);
            }
            _ => panic!("expected SetCamera command"),
        }
        assert!(matches!(buffer.commands()[1], DrawCommand::Clear { .. }));
    }

    #[test]
    fn renderable_model_matrix_matches_motor_pose_and_point_application() {
        let mut arena = ResourceArena::new();
        let mesh = arena.insert(()).unwrap();
        let material = arena.insert(()).unwrap();
        let parent = Motor::from_axis_angle([0.0, 1.0, 0.0], 0.75, [2.0, -1.0, 4.0]).unwrap();
        let local = Motor::translation(0.5, 1.5, -2.0)
            .unwrap()
            .compose(&Motor::rotation([1.0, 0.0, 0.0], -0.4).unwrap())
            .unwrap();
        let composed = parent.compose(&local).unwrap();
        let probes = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.5, -2.0, 3.25],
        ];
        for motor in [
            Motor::identity(),
            Motor::translation(1.5, -2.0, 3.25).unwrap(),
            Motor::rotation([0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_2).unwrap(),
            composed,
        ] {
            let renderable = Renderable::new(mesh, material, motor);
            assert_eq!(renderable.mesh, mesh);
            assert_eq!(renderable.material, material);
            assert_eq!(renderable.transform, motor);

            let matrix = renderable.model_matrix().unwrap();
            let expected = motor.to_matrix().unwrap();
            assert_matrix_close(&matrix, &expected, 1e-6);
            for probe in probes {
                assert_point_close(
                    transform_point(&matrix, probe),
                    motor.apply_point(probe).unwrap(),
                    2e-4,
                );
            }
        }

        let identity_renderable = Renderable::identity(mesh, material);
        assert_eq!(identity_renderable.transform, Motor::identity());
        assert_matrix_close(
            &identity_renderable.model_matrix().unwrap(),
            &identity(),
            1e-6,
        );
    }

    #[test]
    fn render_scene_record_uses_motor_model_matrices_in_order() {
        let mut arena = ResourceArena::new();
        let mesh_a = arena.insert(()).unwrap();
        let mesh_b = arena.insert(()).unwrap();
        let material = arena.insert(()).unwrap();
        let translation = Motor::translation(2.0, -3.0, 4.5).unwrap();
        let rotation = Motor::rotation([0.0, 1.0, 0.0], 0.9).unwrap();
        let composed = translation.compose(&rotation).unwrap();
        let mut scene = RenderScene::default();
        scene.add(Renderable::new(mesh_a, material, translation));
        scene.add(Renderable::new(mesh_b, material, composed));
        scene.validate().unwrap();

        let camera = Camera::default();
        let mut buffer = CommandBuffer::default();
        let recorded = scene
            .record(&mut buffer, &camera, [0.0, 0.0, 0.0, 1.0], 1.0, |handle| {
                if handle == mesh_a {
                    Some(3)
                } else {
                    Some(6)
                }
            })
            .unwrap();
        assert_eq!(recorded, 2);
        assert_eq!(buffer.commands().len(), 4);
        match &buffer.commands()[2] {
            DrawCommand::DrawIndexed {
                mesh,
                material: command_material,
                model,
                index_count,
            } => {
                assert_eq!(*mesh, mesh_a);
                assert_eq!(*command_material, material);
                assert_eq!(*index_count, 3);
                assert_matrix_close(model, &translation.to_matrix().unwrap(), 1e-6);
                let probe = [0.25, -1.5, 2.0];
                assert_point_close(
                    transform_point(model, probe),
                    translation.apply_point(probe).unwrap(),
                    2e-4,
                );
            }
            _ => panic!("expected DrawIndexed command"),
        }
        match &buffer.commands()[3] {
            DrawCommand::DrawIndexed {
                mesh,
                model,
                index_count,
                ..
            } => {
                assert_eq!(*mesh, mesh_b);
                assert_eq!(*index_count, 6);
                assert_matrix_close(model, &composed.to_matrix().unwrap(), 1e-6);
                let probe = [-0.75, 2.25, 0.5];
                assert_point_close(
                    transform_point(model, probe),
                    composed.apply_point(probe).unwrap(),
                    2e-4,
                );
            }
            _ => panic!("expected DrawIndexed command"),
        }
    }

    #[test]
    fn renderable_rejects_overflowing_pose_without_mutating_command_buffer() {
        let mut arena = ResourceArena::new();
        let mesh = arena.insert(()).unwrap();
        let material = arena.insert(()).unwrap();
        let renderable = Renderable::new(mesh, material, huge_translation_motor());
        assert_eq!(
            renderable.model_matrix(),
            Err(TransformError::NonFiniteMatrix)
        );

        let mut scene = RenderScene::default();
        scene.add(Renderable::identity(mesh, material));
        scene.add(renderable);
        assert_eq!(
            scene.validate(),
            Err(RenderSceneError::NonFiniteTransform(1))
        );

        let invalid = RenderSceneError::InvalidTransform(0, GaError::InvalidMotor);
        let invalid_text = invalid.to_string();
        assert!(invalid_text.contains("недопустимое преобразование"));
        assert!(invalid_text
            .chars()
            .any(|ch| ('\u{0410}'..='\u{044f}').contains(&ch) || ch == 'ё' || ch == 'Ё'));

        let mut buffer = CommandBuffer::default();
        buffer.begin().unwrap();
        buffer
            .push(DrawCommand::Clear {
                color: [0.25, 0.5, 0.75, 1.0],
                depth: 1.0,
            })
            .unwrap();
        buffer.end().unwrap();
        let before = buffer.commands().to_vec();
        let camera = Camera::default();
        assert_eq!(
            scene.record(&mut buffer, &camera, [0.0; 4], 1.0, |_| Some(3)),
            Err(RenderSceneError::NonFiniteTransform(1))
        );
        assert_eq!(buffer.commands(), before.as_slice());
        assert_eq!(
            TransformError::NonFiniteMatrix.to_string(),
            "motor pose produces a non-finite model matrix"
        );
    }

    fn lighting_point_light(position: [f32; 3], color: [f32; 3], range: f32) -> PointLight {
        PointLight {
            position,
            color,
            range,
        }
    }

    fn lighting_with_point_light(light: PointLight, count: u8) -> RenderLighting {
        let mut lighting = RenderLighting::default();
        lighting.point_lights[0] = light;
        lighting.point_light_count = count;
        lighting
    }

    #[test]
    fn render_lighting_default_matches_previous_fixed_function_lighting() {
        let lighting = RenderLighting::default();
        assert_eq!(lighting, RenderLighting::new_default());
        assert_eq!(lighting.ambient, DEFAULT_AMBIENT);
        assert_eq!(lighting.direction, DEFAULT_LIGHT_DIRECTION);
        assert_eq!(lighting.direction_color, DEFAULT_DIRECTION_COLOR);
        assert_eq!(lighting.point_light_count, 0);
        assert!(lighting
            .point_lights
            .iter()
            .all(|light| light == &PointLight::default()));
        assert!(lighting.validate().is_ok());
        assert!(lighting.normalized_direction().is_some());
    }

    #[test]
    fn normalize_direction_rejects_zero_and_non_finite_and_normalizes() {
        assert_eq!(normalize_direction([0.0; 3]), None);
        assert_eq!(normalize_direction([f32::NAN, 0.0, 1.0]), None);
        assert_eq!(normalize_direction([f32::INFINITY, 0.0, 1.0]), None);
        let normalized = normalize_direction([1.0, 2.0, 2.0]).unwrap();
        let length = (normalized[0] * normalized[0]
            + normalized[1] * normalized[1]
            + normalized[2] * normalized[2])
            .sqrt();
        assert!((length - 1.0).abs() < 1e-6, "length {length} is not unit");
    }

    #[test]
    fn render_lighting_validate_accepts_valid_state_and_rejects_bad_inputs() {
        assert!(RenderLighting::default().validate().is_ok());

        let zero_direction = RenderLighting {
            direction: [0.0; 3],
            ..RenderLighting::default()
        };
        assert!(zero_direction.validate().is_err());

        let non_finite_direction = RenderLighting {
            direction: [f32::NAN, 0.0, 1.0],
            ..RenderLighting::default()
        };
        assert!(non_finite_direction.validate().is_err());

        let negative_ambient = RenderLighting {
            ambient: [-0.1, 0.0, 0.0],
            ..RenderLighting::default()
        };
        assert!(negative_ambient.validate().is_err());

        let nan_ambient = RenderLighting {
            ambient: [f32::NAN, 0.0, 0.0],
            ..RenderLighting::default()
        };
        assert!(nan_ambient.validate().is_err());

        let negative_direction_color = RenderLighting {
            direction_color: [1.0, -1.0, 0.0],
            ..RenderLighting::default()
        };
        assert!(negative_direction_color.validate().is_err());

        let too_many = RenderLighting {
            point_light_count: MAX_RENDER_POINT_LIGHTS as u8 + 1,
            ..RenderLighting::default()
        };
        assert!(too_many.validate().is_err());

        assert!(
            lighting_with_point_light(lighting_point_light([0.0; 3], [1.0; 3], 0.0), 1)
                .validate()
                .is_err()
        );
        assert!(lighting_with_point_light(
            lighting_point_light([0.0; 3], [-1.0, 0.0, 0.0], 1.0),
            1
        )
        .validate()
        .is_err());
        assert!(lighting_with_point_light(
            lighting_point_light([f32::NAN, 0.0, 0.0], [1.0; 3], 1.0),
            1
        )
        .validate()
        .is_err());

        // Inactive point light slots are not validated.
        let inactive = lighting_with_point_light(lighting_point_light([0.0; 3], [0.0; 3], 0.0), 0);
        assert!(inactive.validate().is_ok());
    }

    #[test]
    fn render_lighting_with_point_light_adds_active_light() {
        let mut lighting = RenderLighting::default();
        let light = lighting_point_light([1.0, 2.0, 3.0], [1.0, 0.5, 0.25], 10.0);
        lighting.with_point_light(light).unwrap();
        assert_eq!(lighting.point_light_count, 1);
        assert_eq!(lighting.point_lights[0], light);
        assert!(lighting.validate().is_ok());

        let before = lighting;
        assert!(lighting
            .with_point_light(lighting_point_light([0.0; 3], [0.0; 3], 0.0))
            .is_err());
        assert_eq!(lighting, before);

        for index in 1..MAX_RENDER_POINT_LIGHTS {
            let light = lighting_point_light([index as f32, 0.0, 0.0], [1.0, 1.0, 1.0], 5.0);
            lighting.with_point_light(light).unwrap();
        }
        assert_eq!(lighting.point_light_count, MAX_RENDER_POINT_LIGHTS as u8);
        assert!(lighting.validate().is_ok());
        assert!(lighting
            .with_point_light(lighting_point_light([0.0; 3], [1.0; 3], 1.0))
            .is_err());
    }

    #[test]
    fn command_buffer_validates_set_lighting_without_recording_it() {
        let mut buffer = CommandBuffer::default();
        buffer.begin().unwrap();
        let zero_direction = RenderLighting {
            direction: [0.0; 3],
            ..RenderLighting::default()
        };
        assert_eq!(
            buffer.push(DrawCommand::SetLighting(Box::new(zero_direction))),
            Err(CommandBufferError::InvalidLighting)
        );
        assert!(buffer.commands().is_empty());

        let invalid_count = RenderLighting {
            point_light_count: MAX_RENDER_POINT_LIGHTS as u8 + 1,
            ..RenderLighting::default()
        };
        assert_eq!(
            buffer.push(DrawCommand::SetLighting(Box::new(invalid_count))),
            Err(CommandBufferError::InvalidLighting)
        );
        assert!(buffer.commands().is_empty());

        let valid = DrawCommand::SetLighting(Box::<RenderLighting>::default());
        assert!(buffer.push(valid).is_ok());
        assert_eq!(buffer.commands().len(), 1);
        assert!(matches!(buffer.commands()[0], DrawCommand::SetLighting(_)));
    }

    #[test]
    fn command_buffer_validates_color_grade_and_clear_commands() {
        let mut buffer = CommandBuffer::default();
        assert_eq!(buffer.begin(), Ok(()));
        let invalid_gamma = ColorGradeSettings {
            gamma: 0.0,
            ..ColorGradeSettings::default()
        };
        assert_eq!(
            buffer.push(DrawCommand::SetColorGrade(invalid_gamma)),
            Err(CommandBufferError::InvalidColorGrade)
        );
        assert!(buffer.commands().is_empty());
        let non_finite = ColorGradeSettings {
            exposure_ev: f32::NAN,
            ..ColorGradeSettings::default()
        };
        assert_eq!(
            buffer.push(DrawCommand::SetColorGrade(non_finite)),
            Err(CommandBufferError::InvalidColorGrade)
        );
        assert!(buffer.commands().is_empty());

        let valid = ColorGradeSettings {
            exposure_ev: 1.0,
            tone_map: ToneMapOperator::Reinhard,
            ..ColorGradeSettings::default()
        };
        assert!(buffer.push(DrawCommand::SetColorGrade(valid)).is_ok());
        assert!(buffer.push(DrawCommand::ClearColorGrade).is_ok());
        assert_eq!(buffer.commands().len(), 2);
        assert!(matches!(
            buffer.commands()[0],
            DrawCommand::SetColorGrade(settings) if settings == valid
        ));
        assert!(matches!(buffer.commands()[1], DrawCommand::ClearColorGrade));
    }

    #[test]
    fn command_buffer_accepts_draw_particles_and_rejects_invalid_model() {
        let mut arena = ResourceArena::<()>::new();
        let buffer_handle = arena.insert(()).unwrap();
        let material = arena.insert(()).unwrap();
        let mut buffer = CommandBuffer::default();
        buffer.begin().unwrap();
        buffer
            .push(DrawCommand::DrawParticles {
                buffer: buffer_handle,
                material,
                model: identity(),
                count: 4,
                additive: false,
            })
            .unwrap();
        // count == 0 is an explicit no-op draw and must be recordable.
        buffer
            .push(DrawCommand::DrawParticles {
                buffer: buffer_handle,
                material,
                model: identity(),
                count: 0,
                additive: true,
            })
            .unwrap();
        assert_eq!(buffer.commands().len(), 2);

        let mut bad = identity();
        bad[5] = f32::NAN;
        let err = buffer
            .push(DrawCommand::DrawParticles {
                buffer: buffer_handle,
                material,
                model: bad,
                count: 1,
                additive: false,
            })
            .unwrap_err();
        assert_eq!(err, CommandBufferError::NonFiniteMatrix);
        assert_eq!(buffer.commands().len(), 2);
    }

    #[test]
    fn renderer_trait_default_particle_methods_return_explicit_errors() {
        struct Minimal;
        impl Renderer for Minimal {
            fn begin_frame(&mut self, _viewport: [u32; 2]) -> Result<(), String> {
                Ok(())
            }
            fn submit(&mut self, _commands: &[DrawCommand]) -> Result<(), String> {
                Ok(())
            }
            fn end_frame(&mut self) -> Result<(), String> {
                Ok(())
            }
        }
        let mut renderer = Minimal;
        let mut arena = ResourceArena::<()>::new();
        let handle = arena.insert(()).unwrap();
        assert_eq!(
            renderer.upload_particle_batch(handle, 16).unwrap_err(),
            "renderer does not support particle batches"
        );
        assert_eq!(
            renderer.update_particle_batch(handle, &[]).unwrap_err(),
            "renderer does not support particle batches"
        );
    }

    #[test]
    fn boxed_renderer_forwards_particle_methods() {
        struct Recording {
            uploaded: Option<(ResourceHandle, usize)>,
            updated: Option<(ResourceHandle, usize)>,
            released: Option<ResourceHandle>,
            released_all: bool,
        }
        impl Renderer for Recording {
            fn begin_frame(&mut self, _viewport: [u32; 2]) -> Result<(), String> {
                Ok(())
            }
            fn submit(&mut self, _commands: &[DrawCommand]) -> Result<(), String> {
                Ok(())
            }
            fn end_frame(&mut self) -> Result<(), String> {
                Ok(())
            }
            fn upload_particle_batch(
                &mut self,
                handle: ResourceHandle,
                capacity: usize,
            ) -> Result<(), String> {
                self.uploaded = Some((handle, capacity));
                Ok(())
            }
            fn update_particle_batch(
                &mut self,
                handle: ResourceHandle,
                particles: &[ParticleInstance],
            ) -> Result<(), String> {
                self.updated = Some((handle, particles.len()));
                Ok(())
            }
            fn release_resource(&mut self, handle: ResourceHandle) -> Result<(), String> {
                self.released = Some(handle);
                Ok(())
            }
            fn release_all(&mut self) -> Result<(), String> {
                self.released_all = true;
                Ok(())
            }
        }
        let mut arena = ResourceArena::<()>::new();
        let handle = arena.insert(()).unwrap();
        let mut boxed: Box<dyn Renderer> = Box::new(Recording {
            uploaded: None,
            updated: None,
            released: None,
            released_all: false,
        });
        boxed.upload_particle_batch(handle, 8).unwrap();
        let particle = ParticleInstance {
            position: [1.0, 2.0, 3.0],
            size: 0.5,
            rotation: 0.25,
            color: [1.0, 0.5, 0.25, 0.75],
        };
        boxed.update_particle_batch(handle, &[particle]).unwrap();
        boxed.release_resource(handle).unwrap();
        boxed.release_all().unwrap();
    }

    #[test]
    fn particle_helpers_validate_capacity_and_normalize_instances() {
        assert!(validate_particle_batch_capacity(0).is_err());
        assert!(validate_particle_batch_capacity(MAX_PARTICLE_BATCH_CAPACITY + 1).is_err());
        validate_particle_batch_capacity(1).unwrap();
        validate_particle_batch_capacity(MAX_PARTICLE_BATCH_CAPACITY).unwrap();

        let ok = ParticleInstance {
            position: [1.0, -2.0, 3.0],
            size: 0.25,
            rotation: 1.5,
            color: [2.0, -1.0, 0.5, 1.2],
        };
        let normalized = normalize_particle_instance(&ok, 0).unwrap();
        assert_eq!(normalized.position, ok.position);
        assert_eq!(normalized.size, 0.25);
        assert_eq!(normalized.rotation, 1.5);
        assert_eq!(normalized.color, [1.0, 0.0, 0.5, 1.0]);

        let bads = [
            ParticleInstance {
                position: [f32::NAN, 0.0, 0.0],
                size: 1.0,
                rotation: 0.0,
                color: [1.0; 4],
            },
            ParticleInstance {
                position: [0.0; 3],
                size: -0.1,
                rotation: 0.0,
                color: [1.0; 4],
            },
            ParticleInstance {
                position: [0.0; 3],
                size: f32::INFINITY,
                rotation: 0.0,
                color: [1.0; 4],
            },
            ParticleInstance {
                position: [0.0; 3],
                size: 1.0,
                rotation: f32::NAN,
                color: [1.0; 4],
            },
            ParticleInstance {
                position: [0.0; 3],
                size: 1.0,
                rotation: 0.0,
                color: [1.0, f32::NAN, 0.0, 1.0],
            },
        ];
        for (index, bad) in bads.iter().enumerate() {
            assert!(
                normalize_particle_instance(bad, index).is_err(),
                "bad case {index}"
            );
        }
    }

    #[test]
    fn fill_particle_instance_attributes_writes_layout_and_is_transactional() {
        let p0 = ParticleInstance {
            position: [10.0, 20.0, 30.0],
            size: 2.0,
            rotation: 0.5,
            color: [0.1, 0.2, 0.3, 0.4],
        };
        let p1 = ParticleInstance {
            position: [1.0, 2.0, 3.0],
            size: 0.0,
            rotation: -1.0,
            color: [2.0, -1.0, 0.5, 1.0], // clamped to [1,0,0.5,1]
        };
        let mut out = vec![f32::NAN; PARTICLE_INSTANCE_ATTR_FLOATS * 2];
        let written = fill_particle_instance_attributes(&mut out, &[p0, p1]).unwrap();
        assert_eq!(written, PARTICLE_INSTANCE_ATTR_FLOATS * 2);
        // Instance 0: center.xyz, color.rgba, params(size, rotation, 0)
        assert_eq!(&out[0..3], &[10.0, 20.0, 30.0]);
        assert_eq!(&out[3..7], &[0.1, 0.2, 0.3, 0.4]);
        assert_eq!(&out[7..10], &[2.0, 0.5, 0.0]);
        // Instance 1: color clamped.
        let base = PARTICLE_INSTANCE_ATTR_FLOATS;
        assert_eq!(&out[base..base + 3], &[1.0, 2.0, 3.0]);
        assert_eq!(&out[base + 3..base + 7], &[1.0, 0.0, 0.5, 1.0]);
        assert_eq!(&out[base + 7..base + 10], &[0.0, -1.0, 0.0]);

        // Buffer too small is rejected.
        let mut small = vec![0.0f32; PARTICLE_INSTANCE_ATTR_FLOATS - 1];
        assert!(fill_particle_instance_attributes(&mut small, &[p0]).is_err());

        // Invalid particle does not partially write (transactional).
        let mut untouched = vec![9.0f32; PARTICLE_INSTANCE_ATTR_FLOATS * 2];
        let bad = ParticleInstance {
            position: [f32::NAN, 0.0, 0.0],
            size: 1.0,
            rotation: 0.0,
            color: [1.0; 4],
        };
        assert!(fill_particle_instance_attributes(&mut untouched, &[p0, bad]).is_err());
        assert!(untouched.iter().all(|v| *v == 9.0));

        // Empty is ok.
        let mut empty: [f32; 0] = [];
        assert_eq!(
            fill_particle_instance_attributes(&mut empty, &[]).unwrap(),
            0
        );
    }

    #[test]
    fn reflection_plane_reflects_point_and_normal() {
        let plane = ReflectionPlane::new([0.0, 1.0, 0.0], 0.0).unwrap();
        let p = [3.0, 4.0, -2.0];
        let reflected = plane.reflect_point(p);
        assert!((reflected[0] - 3.0).abs() < 1e-6);
        assert!((reflected[1] + 4.0).abs() < 1e-6);
        assert!((reflected[2] + 2.0).abs() < 1e-6);

        let n = [0.0, -1.0, 0.0];
        let rn = plane.reflect_direction(n);
        assert!((rn[1] - 1.0).abs() < 1e-6);

        // Point on plane stays on plane.
        let on_plane = [5.0, 0.0, -1.0];
        let same = plane.reflect_point(on_plane);
        assert!((same[0] - on_plane[0]).abs() < 1e-6);
        assert!((same[1] - on_plane[1]).abs() < 1e-6);
        assert!((same[2] - on_plane[2]).abs() < 1e-6);
    }

    #[test]
    fn reflected_view_projection_is_finite_and_deterministic() {
        let mut camera = Camera::default();
        camera
            .look_at([0.0, 2.0, 5.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
            .unwrap();
        camera.set_perspective(1.0, 1.0, 0.1, 100.0).unwrap();
        let plane = ReflectionPlane::from_normal_point([0.0, 1.0, 0.0], [0.0, 0.0, 0.0]).unwrap();
        let rv = reflected_view_matrix(camera.view(), &plane).unwrap();
        let rvp = reflected_view_projection(camera.view(), camera.projection(), &plane).unwrap();
        assert!(rv.iter().all(|v| v.is_finite()));
        assert!(rvp.iter().all(|v| v.is_finite()));
        let rvp2 = reflected_view_projection(camera.view(), camera.projection(), &plane).unwrap();
        assert_eq!(rvp, rvp2);

        // Reflected camera should map a point above plane to mirrored clip position.
        let p = [0.0, 1.0, 0.0];
        let reflected_p = plane.reflect_point(p);
        assert!((reflected_p[1] + 1.0).abs() < 1e-6);
    }

    #[test]
    fn reflection_plane_rejects_invalid_inputs() {
        assert!(ReflectionPlane::new([0.0, 0.0, 0.0], 0.0).is_err());
        assert!(ReflectionPlane::new([f32::NAN, 1.0, 0.0], 0.0).is_err());
        assert!(ReflectionPlane::new([0.0, 1.0, 0.0], f32::INFINITY).is_err());
        assert!(ReflectionPlane::from_normal_point([0.0, 1.0, 0.0], [f32::NAN, 0.0, 0.0]).is_err());

        let mut bad_view = identity();
        bad_view[0] = f32::NAN;
        let plane = ReflectionPlane::new([0.0, 1.0, 0.0], 0.0).unwrap();
        assert!(reflected_view_matrix(&bad_view, &plane).is_err());
        assert!(reflected_view_projection(&identity(), &bad_view, &plane).is_err());
    }

    #[test]
    fn command_buffer_validates_planar_reflection() {
        let mut arena = ResourceArena::new();
        let mesh = arena.insert(()).unwrap();
        let material = arena.insert(()).unwrap();
        let reflection = arena.insert(()).unwrap();
        let mut commands = CommandBuffer::default();
        commands.begin().unwrap();
        let bad_matrix = {
            let mut m = identity();
            m[0] = f32::NAN;
            m
        };
        assert_eq!(
            commands.push(DrawCommand::DrawPlanarReflection {
                mesh,
                material,
                model: bad_matrix,
                index_count: 3,
                reflection_texture: reflection,
                reflection_view_projection: identity(),
                clip_plane: [0.0, 1.0, 0.0, 0.0],
                params: ReflectionSurfaceParams::default(),
            }),
            Err(CommandBufferError::NonFiniteMatrix)
        );
        assert_eq!(
            commands.push(DrawCommand::DrawPlanarReflection {
                mesh,
                material,
                model: identity(),
                index_count: 0,
                reflection_texture: reflection,
                reflection_view_projection: identity(),
                clip_plane: [0.0, 1.0, 0.0, 0.0],
                params: ReflectionSurfaceParams::default(),
            }),
            Err(CommandBufferError::InvalidIndexCount)
        );
        assert_eq!(
            commands.push(DrawCommand::DrawPlanarReflection {
                mesh,
                material,
                model: identity(),
                index_count: 3,
                reflection_texture: reflection,
                reflection_view_projection: identity(),
                clip_plane: [0.0, 0.0, 0.0, 0.0],
                params: ReflectionSurfaceParams::default(),
            }),
            Err(CommandBufferError::InvalidClipPlane)
        );
        commands
            .push(DrawCommand::DrawPlanarReflection {
                mesh,
                material,
                model: identity(),
                index_count: 3,
                reflection_texture: reflection,
                reflection_view_projection: identity(),
                clip_plane: [0.0, 1.0, 0.0, 0.0],
                params: ReflectionSurfaceParams {
                    tint: [1.0, 1.0, 1.0, 0.8],
                    distortion: 0.01,
                    distortion_phase: 1.5,
                    fresnel: 0.2,
                },
            })
            .unwrap();
        commands.end().unwrap();
        assert_eq!(commands.commands().len(), 1);
    }

    #[test]
    fn material_constructors_keep_pbr_absent_and_material_stays_copy() {
        let material = Material::new([0.25, 0.5, 0.75, 1.0]).unwrap();
        assert_eq!(material.pbr, None);
        assert_eq!(material.texture, None);

        let mut arena = ResourceArena::new();
        let texture = arena.insert(()).unwrap();
        let material = Material::with_texture([0.1, 0.2, 0.3, 0.4], texture).unwrap();
        assert_eq!(material.pbr, None);
        assert_eq!(material.texture, Some(texture));
        // `Material` remains `Copy`: both bindings stay usable and equal.
        let copy = material;
        assert_eq!(copy, material);
        assert_eq!(copy.texture, Some(texture));
    }

    #[test]
    fn material_pbr_constructors_populate_and_validate_parameters() {
        let params = PbrMaterialParams {
            base_color: [0.2, 0.4, 0.6, 0.8],
            metallic: 0.9,
            roughness: 0.25,
            emissive: [0.1, 0.2, 0.3],
            normal_scale: Some(1.5),
            occlusion_strength: Some(0.75),
        };
        let material = Material::pbr(params).unwrap();
        assert_eq!(material.albedo, params.base_color);
        assert_eq!(material.pbr, Some(params));
        assert_eq!(material.texture, None);

        let mut arena = ResourceArena::new();
        let texture = arena.insert(()).unwrap();
        let textured = Material::with_pbr_texture(params, texture).unwrap();
        assert_eq!(textured.albedo, params.base_color);
        assert_eq!(textured.pbr, Some(params));
        assert_eq!(textured.texture, Some(texture));

        let chained = Material::with_texture([0.0, 0.0, 0.0, 1.0], texture)
            .unwrap()
            .with_pbr(params)
            .unwrap();
        assert_eq!(chained.albedo, params.base_color);
        assert_eq!(chained.pbr, Some(params));
        assert_eq!(chained.texture, Some(texture));
    }

    #[test]
    fn material_pbr_constructors_reject_invalid_parameters() {
        let invalid = [
            PbrMaterialParams {
                base_color: [f32::NAN, 0.0, 0.0, 1.0],
                ..PbrMaterialParams::default()
            },
            PbrMaterialParams {
                base_color: [1.5, 0.0, 0.0, 1.0],
                ..PbrMaterialParams::default()
            },
            PbrMaterialParams {
                metallic: 1.1,
                ..PbrMaterialParams::default()
            },
            PbrMaterialParams {
                roughness: 0.03,
                ..PbrMaterialParams::default()
            },
            PbrMaterialParams {
                roughness: f32::INFINITY,
                ..PbrMaterialParams::default()
            },
            PbrMaterialParams {
                emissive: [0.0, -0.1, 0.0],
                ..PbrMaterialParams::default()
            },
        ];
        for (index, params) in invalid.iter().copied().enumerate() {
            let direct = Material::pbr(params).unwrap_err();
            assert!(
                direct.contains("invalid material pbr parameters"),
                "case {index}: {direct}"
            );
            let mut arena = ResourceArena::new();
            let texture = arena.insert(()).unwrap();
            assert!(Material::with_pbr_texture(params, texture).is_err());
            assert!(Material::new([1.0; 4]).unwrap().with_pbr(params).is_err());
        }
    }

    #[test]
    fn material_pbr_texture_slots_default_empty_and_builders_require_pbr() {
        let legacy = Material::new([0.2, 0.3, 0.4, 1.0]).unwrap();
        assert_eq!(legacy.pbr_textures, PbrTextureSlots::default());
        assert!(legacy.pbr_textures.is_empty());

        let mut arena = ResourceArena::new();
        let base = arena.insert(()).unwrap();
        let mr = arena.insert(()).unwrap();
        let emissive = arena.insert(()).unwrap();
        let occlusion = arena.insert(()).unwrap();

        let params = PbrMaterialParams {
            base_color: [0.25, 0.5, 0.75, 1.0],
            metallic: 0.6,
            roughness: 0.4,
            emissive: [0.1, 0.0, 0.0],
            normal_scale: None,
            occlusion_strength: Some(0.75),
        };
        let base_material = Material::with_pbr_texture(params, base).unwrap();
        assert!(base_material.pbr_textures.is_empty());

        let slots = PbrTextureSlots {
            metallic_roughness: Some(mr),
            emissive: Some(emissive),
            occlusion: Some(occlusion),
        };
        assert_eq!(slots.handles(), [Some(mr), Some(emissive), Some(occlusion)]);
        assert!(!slots.is_empty());

        let configured = base_material.with_pbr_textures(slots).unwrap();
        assert_eq!(configured.pbr_textures, slots);
        assert_eq!(configured.texture, Some(base));
        assert_eq!(configured.pbr, Some(params));
        // `Material` and `PbrTextureSlots` remain `Copy`.
        let copied = configured;
        assert_eq!(copied, configured);
        assert_eq!(copied.pbr_textures, slots);

        let built = Material::pbr(params)
            .unwrap()
            .with_pbr_metallic_roughness_texture(mr)
            .unwrap()
            .with_pbr_emissive_texture(emissive)
            .unwrap()
            .with_pbr_occlusion_texture(occlusion)
            .unwrap();
        assert_eq!(built.pbr_textures, slots);

        // Empty slots on a non-PBR material are accepted as a no-op default.
        let empty_on_legacy = Material::new([0.5; 4])
            .unwrap()
            .with_pbr_textures(PbrTextureSlots::default())
            .unwrap();
        assert!(empty_on_legacy.pbr_textures.is_empty());

        // Non-empty slots on a non-PBR material are rejected without partial state.
        for slots_case in [
            PbrTextureSlots {
                metallic_roughness: Some(mr),
                ..PbrTextureSlots::default()
            },
            PbrTextureSlots {
                emissive: Some(emissive),
                ..PbrTextureSlots::default()
            },
            PbrTextureSlots {
                occlusion: Some(occlusion),
                ..PbrTextureSlots::default()
            },
        ] {
            let error = Material::new([0.5; 4])
                .unwrap()
                .with_pbr_textures(slots_case)
                .unwrap_err();
            assert!(error.contains("pbr"), "{error}");
            assert!(Material::new([0.5; 4])
                .unwrap()
                .with_pbr_metallic_roughness_texture(mr)
                .is_err());
            assert!(Material::new([0.5; 4])
                .unwrap()
                .with_pbr_emissive_texture(emissive)
                .is_err());
            assert!(Material::new([0.5; 4])
                .unwrap()
                .with_pbr_occlusion_texture(occlusion)
                .is_err());
        }
    }

    mod color_grade_tests {
        use super::super::*;

        fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
            (a - b).abs() <= eps
        }

        fn assert_rgb_close(actual: [f32; 3], expected: [f32; 3], eps: f32) {
            for i in 0..3 {
                assert!(
                    approx_eq(actual[i], expected[i], eps),
                    "rgb[{i}] actual={} expected={} (eps={eps})",
                    actual[i],
                    expected[i]
                );
            }
        }

        #[test]
        fn color_grade_default_is_neutral_and_valid() {
            let settings = ColorGradeSettings::default();
            assert_eq!(settings.exposure_ev, 0.0);
            assert_eq!(settings.tone_map, ToneMapOperator::AcesFitted);
            assert_eq!(settings.gamma, 2.2);
            assert_eq!(settings.contrast, 1.0);
            assert_eq!(settings.saturation, 1.0);
            assert_eq!(settings.temperature, 0.0);
            assert_eq!(settings.tint, 0.0);
            assert_eq!(settings.vignette_intensity, 0.0);
            settings.validate().unwrap();
        }

        #[test]
        fn color_grade_validate_rejects_out_of_range_and_non_finite() {
            let s = ColorGradeSettings {
                exposure_ev: 10.1,
                ..ColorGradeSettings::default()
            };
            assert!(matches!(
                s.validate(),
                Err(ColorGradeError::InvalidSetting {
                    field: "exposure_ev",
                    ..
                })
            ));
            let s = ColorGradeSettings {
                exposure_ev: -10.1,
                ..ColorGradeSettings::default()
            };
            assert!(s.validate().is_err());
            let s = ColorGradeSettings {
                exposure_ev: f32::NAN,
                ..ColorGradeSettings::default()
            };
            assert!(s.validate().is_err());

            let s = ColorGradeSettings {
                gamma: 0.09,
                ..ColorGradeSettings::default()
            };
            assert!(s.validate().is_err());
            let s = ColorGradeSettings {
                gamma: 4.01,
                ..ColorGradeSettings::default()
            };
            assert!(s.validate().is_err());
            let s = ColorGradeSettings {
                gamma: f32::INFINITY,
                ..ColorGradeSettings::default()
            };
            assert!(s.validate().is_err());

            for (field, bad) in [
                ("contrast", -0.1_f32),
                ("contrast", 2.1),
                ("saturation", -0.01),
                ("saturation", 2.01),
                ("temperature", -1.01),
                ("temperature", 1.01),
                ("tint", -1.01),
                ("tint", 1.01),
                ("vignette_intensity", -0.01),
                ("vignette_intensity", 1.01),
            ] {
                let s = match field {
                    "contrast" => ColorGradeSettings {
                        contrast: bad,
                        ..ColorGradeSettings::default()
                    },
                    "saturation" => ColorGradeSettings {
                        saturation: bad,
                        ..ColorGradeSettings::default()
                    },
                    "temperature" => ColorGradeSettings {
                        temperature: bad,
                        ..ColorGradeSettings::default()
                    },
                    "tint" => ColorGradeSettings {
                        tint: bad,
                        ..ColorGradeSettings::default()
                    },
                    "vignette_intensity" => ColorGradeSettings {
                        vignette_intensity: bad,
                        ..ColorGradeSettings::default()
                    },
                    _ => unreachable!("{field}"),
                };
                assert!(s.validate().is_err(), "{field}={bad} should fail");
            }

            // Boundaries are accepted.
            let s = ColorGradeSettings {
                exposure_ev: -10.0,
                gamma: 0.1,
                contrast: 0.0,
                saturation: 2.0,
                temperature: -1.0,
                tint: 1.0,
                vignette_intensity: 1.0,
                ..ColorGradeSettings::default()
            };
            s.validate().unwrap();
            let s = ColorGradeSettings {
                exposure_ev: 10.0,
                gamma: 4.0,
                contrast: 2.0,
                ..s
            };
            s.validate().unwrap();
        }

        fn tonemap_case(op: ToneMapOperator) -> ColorGradeSettings {
            ColorGradeSettings {
                tone_map: op,
                gamma: 1.0, // keep linear for easier assertions
                ..ColorGradeSettings::default()
            }
        }

        #[test]
        fn tone_map_operators_zero_maps_to_zero_and_finite() {
            for op in [
                ToneMapOperator::None,
                ToneMapOperator::Reinhard,
                ToneMapOperator::AcesFitted,
                ToneMapOperator::Neutral,
                ToneMapOperator::Filmic,
            ] {
                let s = tonemap_case(op);
                let out = s.tonemap_linear_rgb([0.0, 0.0, 0.0]).unwrap();
                assert_rgb_close(out, [0.0, 0.0, 0.0], 1e-6);
                let hi = s.tonemap_linear_rgb([10.0, 10.0, 10.0]).unwrap();
                assert!(
                    hi.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0),
                    "{op:?} {hi:?}"
                );
            }
        }

        #[test]
        fn tone_map_operators_monotonic_and_compress_hdr() {
            let samples = [0.0_f32, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0];
            for op in [
                ToneMapOperator::None,
                ToneMapOperator::Reinhard,
                ToneMapOperator::AcesFitted,
                ToneMapOperator::Neutral,
                ToneMapOperator::Filmic,
            ] {
                let s = tonemap_case(op);
                let mut prev = -1.0_f32;
                for x in samples {
                    let out = s.tonemap_linear_rgb([x, x, x]).unwrap()[0];
                    assert!(out.is_finite());
                    assert!(out >= -1e-6, "{op:?} x={x} out={out}");
                    assert!(out <= 1.0 + 1e-6, "{op:?} x={x} out={out}");
                    assert!(
                        out + 1e-5 >= prev,
                        "{op:?} not monotonic at {x}: {prev} -> {out}"
                    );
                    prev = out;
                }
                // >1 compresses to <= 1
                let out = s.tonemap_linear_rgb([2.0, 5.0, 100.0]).unwrap();
                assert!(out[0] <= 1.0 + 1e-6);
                assert!(out[1] <= 1.0 + 1e-6);
                assert!(out[2] <= 1.0 + 1e-6);
                // for non-None operators, strong HDR should be compressed below/near 1 but <=1
                if op != ToneMapOperator::None {
                    assert!(out[0] < 1.0 + 1e-6);
                }
            }
        }

        #[test]
        fn tone_map_linear_none_clamps() {
            let s = tonemap_case(ToneMapOperator::None);
            assert_rgb_close(
                s.tonemap_linear_rgb([1.5, -0.2, 0.5]).unwrap(),
                [1.0, 0.0, 0.5],
                1e-6,
            );
        }

        #[test]
        fn exposure_ev_changes_brightness() {
            let base = ColorGradeSettings {
                tone_map: ToneMapOperator::None,
                gamma: 1.0,
                ..ColorGradeSettings::default()
            };
            let mut up = base;
            up.exposure_ev = 1.0;
            let mut down = base;
            down.exposure_ev = -1.0;
            let v = [0.2_f32, 0.2, 0.2];
            let b = base.apply_linear_rgb(v, None).unwrap();
            let bu = up.apply_linear_rgb(v, None).unwrap();
            let bd = down.apply_linear_rgb(v, None).unwrap();
            assert!(bu[0] > b[0]);
            assert!(bd[0] < b[0]);
        }

        #[test]
        fn contrast_saturation_temperature_tint_and_vignette_behave() {
            let neutral = ColorGradeSettings {
                tone_map: ToneMapOperator::None,
                gamma: 1.0,
                ..ColorGradeSettings::default()
            };

            // Contrast: darker below mid-gray, brighter above mid-gray.
            let mut hi_contrast = neutral;
            hi_contrast.contrast = 2.0;
            let dark = [0.05, 0.05, 0.05];
            let bright = [0.5, 0.5, 0.5];
            let dark_c = hi_contrast.apply_linear_rgb(dark, None).unwrap();
            let bright_c = hi_contrast.apply_linear_rgb(bright, None).unwrap();
            let dark_n = neutral.apply_linear_rgb(dark, None).unwrap();
            let bright_n = neutral.apply_linear_rgb(bright, None).unwrap();
            assert!(dark_c[0] < dark_n[0]);
            assert!(bright_c[0] > bright_n[0]);

            // Saturation 0 makes color gray (R==G==B).
            let mut desat = neutral;
            desat.saturation = 0.0;
            let color = [0.8_f32, 0.2, 0.1];
            let gray = desat.grade_linear_rgb(color, None).unwrap();
            assert!(approx_eq(gray[0], gray[1], 1e-5) && approx_eq(gray[1], gray[2], 1e-5));

            // Saturation 2 increases distance from luma.
            let mut sat2 = neutral;
            sat2.saturation = 2.0;
            let more = sat2.grade_linear_rgb(color, None).unwrap();
            let base = neutral.grade_linear_rgb(color, None).unwrap();
            let luma = 0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2];
            let dist_base =
                (base[0] - luma).abs() + (base[1] - luma).abs() + (base[2] - luma).abs();
            let dist_more =
                (more[0] - luma).abs() + (more[1] - luma).abs() + (more[2] - luma).abs();
            assert!(dist_more > dist_base);

            // Temperature warms/cools.
            let mut warm = neutral;
            warm.temperature = 1.0;
            let mut cool = neutral;
            cool.temperature = -1.0;
            let mid = [0.5, 0.5, 0.5];
            let w = warm.grade_linear_rgb(mid, None).unwrap();
            let c = cool.grade_linear_rgb(mid, None).unwrap();
            assert!(w[0] > w[2]);
            assert!(c[2] > c[0]);

            // Tint green/magenta.
            let mut green = neutral;
            green.tint = 1.0;
            let mut magenta = neutral;
            magenta.tint = -1.0;
            let g = green.grade_linear_rgb(mid, None).unwrap();
            let m = magenta.grade_linear_rgb(mid, None).unwrap();
            assert!(g[1] > g[0] && g[1] > g[2]);
            assert!(m[1] < m[0] && m[1] < m[2]);

            // Vignette: center brighter than corner.
            let mut vig = neutral;
            vig.vignette_intensity = 1.0;
            let center = vig
                .grade_linear_rgb([0.5, 0.5, 0.5], Some([0.5, 0.5]))
                .unwrap();
            let corner = vig
                .grade_linear_rgb([0.5, 0.5, 0.5], Some([0.0, 0.0]))
                .unwrap();
            assert!(center[0] > corner[0]);
            assert!((center[0] - 0.5).abs() < 1e-4);
            assert!(corner[0] < 0.5);
        }

        #[test]
        fn apply_to_hdr_rgba_basic_black_white_gray_and_alpha() {
            let settings = ColorGradeSettings {
                tone_map: ToneMapOperator::None,
                gamma: 1.0,
                ..ColorGradeSettings::default()
            };
            let pixels = vec![
                [0.0, 0.0, 0.0, 1.0],
                [1.0, 1.0, 1.0, 0.5],
                [0.5, 0.5, 0.5, 0.0],
                [2.0, 0.0, 0.0, 1.0],
            ];
            let out = settings.apply_to_hdr_rgba(&pixels, 2, 2).unwrap();
            assert_eq!(out[0], [0, 0, 0, 255]);
            assert_eq!(out[1], [255, 255, 255, 128]);
            assert_eq!(out[2][0], out[2][1]);
            assert_eq!(out[2][1], out[2][2]);
            assert_eq!(out[2][3], 0);
            assert_eq!(out[3], [255, 0, 0, 255]); // clamped by None
        }

        #[test]
        fn apply_to_hdr_rgba_rejects_bad_size_limits_and_non_finite() {
            let settings = ColorGradeSettings::default();
            let one = vec![[0.0, 0.0, 0.0, 1.0]];
            assert!(matches!(
                settings.apply_to_hdr_rgba(&one, 0, 1),
                Err(ColorGradeError::InvalidDimensions { .. })
            ));
            assert!(matches!(
                settings.apply_to_hdr_rgba(&one, 2, 1),
                Err(ColorGradeError::PixelCountMismatch { .. })
            ));
            assert!(matches!(
                settings.apply_to_hdr_rgba(&[], MAX_COLOR_GRADE_DIMENSION + 1, 1),
                Err(ColorGradeError::LimitExceeded { .. })
            ));
            let nan = vec![[f32::NAN, 0.0, 0.0, 1.0]];
            assert!(matches!(
                settings.apply_to_hdr_rgba(&nan, 1, 1),
                Err(ColorGradeError::NonFiniteInput { channel: "r", .. })
            ));
            let inf = vec![[0.0, f32::INFINITY, 0.0, 1.0]];
            assert!(matches!(
                settings.apply_to_hdr_rgba(&inf, 1, 1),
                Err(ColorGradeError::NonFiniteInput { channel: "g", .. })
            ));
            let bad_alpha = vec![[0.0, 0.0, 0.0, f32::NAN]];
            assert!(matches!(
                settings.apply_to_hdr_rgba(&bad_alpha, 1, 1),
                Err(ColorGradeError::NonFiniteInput { channel: "a", .. })
            ));
        }

        #[test]
        fn apply_to_rgba8_roundtrip_neutral_like_and_deterministic() {
            let settings = ColorGradeSettings {
                tone_map: ToneMapOperator::None,
                gamma: 2.2, // matches sRGB-ish gamma encoding we use
                exposure_ev: 0.0,
                contrast: 1.0,
                saturation: 1.0,
                temperature: 0.0,
                tint: 0.0,
                vignette_intensity: 0.0,
            };
            let pixels = vec![
                [0, 0, 0, 255],
                [255, 255, 255, 255],
                [128, 128, 128, 128],
                [200, 100, 50, 10],
            ];
            let a = settings.apply_to_rgba8(&pixels, 2, 2).unwrap();
            let b = settings.apply_to_rgba8(&pixels, 2, 2).unwrap();
            assert_eq!(a, b, "deterministic");
            // black/white/alpha preserved
            assert_eq!(a[0], [0, 0, 0, 255]);
            assert_eq!(a[1], [255, 255, 255, 255]);
            assert_eq!(a[2][3], 128);
            assert_eq!(a[3][3], 10);
            // gray stays gray
            assert_eq!(a[2][0], a[2][1]);
            assert_eq!(a[2][1], a[2][2]);
        }

        #[test]
        fn apply_to_rgba8_rejects_bad_sizes() {
            let settings = ColorGradeSettings::default();
            let one = vec![[0_u8, 0, 0, 255]];
            assert!(matches!(
                settings.apply_to_rgba8(&one, 2, 1),
                Err(ColorGradeError::PixelCountMismatch { .. })
            ));
            assert!(matches!(
                settings.apply_to_rgba8(&[], 0, 1),
                Err(ColorGradeError::InvalidDimensions { .. })
            ));
        }

        #[test]
        fn apply_to_image_asset_works() {
            let tex = crate::assets::TextureAsset::new(1, 2, vec![255, 0, 0, 255, 0, 255, 0, 128])
                .unwrap();
            let settings = ColorGradeSettings {
                tone_map: ToneMapOperator::None,
                gamma: 2.2,
                ..ColorGradeSettings::default()
            };
            let out = settings.apply_to_image_asset(&tex).unwrap();
            assert_eq!(out.width, 1);
            assert_eq!(out.height, 2);
            assert_eq!(out.rgba8.len(), 8);
            assert_eq!(out.rgba8[3], 255);
            assert_eq!(out.rgba8[7], 128);
        }

        #[test]
        fn ogon_round_trip_and_canonical() {
            let settings = ColorGradeSettings {
                exposure_ev: -1.5,
                tone_map: ToneMapOperator::Filmic,
                gamma: 2.4,
                contrast: 1.1,
                saturation: 0.9,
                temperature: 0.25,
                tint: -0.1,
                vignette_intensity: 0.3,
            };
            let a = settings.to_ogon_string().unwrap();
            let b = settings.to_ogon_string().unwrap();
            assert_eq!(a, b, "canonical");
            assert!(a.contains("3tone.render.color_grade"));
            let parsed = ColorGradeSettings::from_ogon_string(&a).unwrap();
            assert_eq!(parsed, settings);
        }

        #[test]
        fn ogon_rejects_json_empty_and_bad_shapes() {
            assert!(matches!(
                ColorGradeSettings::from_ogon_string(""),
                Err(ColorGradeError::InvalidOgon(_))
            ));
            assert!(matches!(
                ColorGradeSettings::from_ogon_string("{\"a\":1}"),
                Err(ColorGradeError::JsonNotAllowed)
            ));
            assert!(matches!(
                ColorGradeSettings::from_ogon_string("[1]"),
                Err(ColorGradeError::JsonNotAllowed)
            ));
        }

        #[test]
        fn ogon_rejects_broken_values_and_limits() {
            let ok = ColorGradeSettings::default().to_ogon_string().unwrap();
            // Unknown attribute
            let bad = ok.replace("vignette_intensity=0.0", "vignette_intensity=0.0, extra=1");
            assert_ne!(bad, ok, "unknown-attribute replacement must mutate OGON");
            assert!(ColorGradeSettings::from_ogon_string(&bad).is_err());

            // Missing field
            let missing = ok.replace(", vignette_intensity=0.0", "");
            assert_ne!(missing, ok, "missing-field replacement must mutate OGON");
            assert!(ColorGradeSettings::from_ogon_string(&missing).is_err());

            // Bad tone map
            let bad_tm = ok.replace("tone_map=\"aces_fitted\"", "tone_map=\"wat\"");
            assert_ne!(bad_tm, ok, "tone-map replacement must mutate OGON");
            assert!(ColorGradeSettings::from_ogon_string(&bad_tm).is_err());

            // Invalid number
            let bad_num = ok.replace("exposure_ev=0.0", "exposure_ev=999.0");
            assert_ne!(bad_num, ok, "invalid-number replacement must mutate OGON");
            assert!(matches!(
                ColorGradeSettings::from_ogon_string(&bad_num),
                Err(ColorGradeError::InvalidSetting {
                    field: "exposure_ev",
                    ..
                })
            ));

            // NaN/Inf rejected by parser/value path
            let bad_nan = ok.replace("gamma=2.2", "gamma=NaN");
            assert_ne!(bad_nan, ok, "NaN replacement must mutate OGON");
            assert!(ColorGradeSettings::from_ogon_string(&bad_nan).is_err());

            // Size limit
            let huge = "x".repeat(MAX_COLOR_GRADE_OGON_BYTES + 1);
            assert!(matches!(
                ColorGradeSettings::from_ogon_string(&huge),
                Err(ColorGradeError::OgonTooLarge { .. })
            ));

            // Wrong format/schema
            let wrong_format = ok.replace("3tone.render.color_grade", "3tone.other");
            assert_ne!(wrong_format, ok, "format replacement must mutate OGON");
            assert!(matches!(
                ColorGradeSettings::from_ogon_string(&wrong_format),
                Err(ColorGradeError::UnsupportedFormat(_))
            ));
            let wrong_schema = ok.replace("#!schema \"1\"", "#!schema \"2\"");
            assert_ne!(wrong_schema, ok, "schema replacement must mutate OGON");
            assert!(matches!(
                ColorGradeSettings::from_ogon_string(&wrong_schema),
                Err(ColorGradeError::UnsupportedSchema(_))
            ));
        }

        #[test]
        fn ogon_rejects_duplicate_and_wrong_shape() {
            // Duplicate attribute (OGON parser should catch or our shape checks)
            let dup = r#"#!ogon { version = "1.0" format = "3tone.render.color_grade" schema = "1" }
@ColorGradeSettings color_grade (
  schema = 1
  exposure_ev = 0
  exposure_ev = 1
  tone_map = "none"
  gamma = 2.2
  contrast = 1
  saturation = 1
  temperature = 0
  tint = 0
  vignette_intensity = 0
)
"#;
            assert!(ColorGradeSettings::from_ogon_string(dup).is_err());

            // Extra node
            let two_nodes = r#"#!ogon { version = "1.0" format = "3tone.render.color_grade" schema = "1" }
@ColorGradeSettings color_grade (
  schema = 1
  exposure_ev = 0
  tone_map = "none"
  gamma = 2.2
  contrast = 1
  saturation = 1
  temperature = 0
  tint = 0
  vignette_intensity = 0
)
@ColorGradeSettings other (
  schema = 1
  exposure_ev = 0
  tone_map = "none"
  gamma = 2.2
  contrast = 1
  saturation = 1
  temperature = 0
  tint = 0
  vignette_intensity = 0
)
"#;
            assert!(ColorGradeSettings::from_ogon_string(two_nodes).is_err());
        }
    }
}
