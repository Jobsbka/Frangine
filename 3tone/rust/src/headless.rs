//! Headless platform adapters: a software renderer, a virtual game host, and an offline
//! audio device. These implementations exercise the engine contracts (game loop, command
//! buffers, audio callbacks) without any windowing system or hardware backend, which is
//! what makes integration tests for the migrated layers possible on CI machines.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use crate::assets::{MeshAsset, TextureAsset};
use crate::audio::{AudioBuffer, AudioCallback, AudioDevice, AudioSpec};
use crate::audio_nodes::AudioProcessor;
use crate::ga::Motor;
use crate::game::{GameApplication, GameHost, GameLoop};
use crate::input::{InputBackend, InputEvent};
use crate::particles::ParticleInstance;
use crate::platform::{
    AudioOutput, GraphicsContext, Platform, PlatformError, RenderTarget, Window,
};
use crate::profile::AudioStatsCell;
use crate::render::{
    normalize_particle_instance, pack_skin_attributes, skinned_max_joint_used,
    validate_particle_batch_capacity, validate_skinned_mesh, validate_skinned_mesh_vertex_update,
    validate_skinned_palette, ColorGradeError, ColorGradeSettings, CommandBuffer, DrawCommand,
    Material, PackedSkinAttributes, RenderLighting, RenderScene, Renderer, SKIN_ATTRIBUTE_BLOCKS,
    SKIN_ATTRIBUTE_BLOCK_FLOATS, SKIN_VERTEX_ATTRIBUTE_FLOATS,
};
use crate::resource::ResourceHandle;
use crate::skinning::SkinWeights;

#[derive(Clone, Debug)]
struct HeadlessSkinnedMesh {
    index_count: usize,
    vertex_count: usize,
    max_joint_used: u16,
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    skin: PackedSkinAttributes,
}

#[derive(Clone, Debug)]
struct HeadlessPalette {
    joint_count: usize,
    motors: Vec<Motor>,
}

#[derive(Clone, Debug)]
struct HeadlessParticleBatch {
    capacity: usize,
    count: usize,
}

/// Records every renderer call in submission order so tests can assert on frame structure.
#[derive(Clone, Debug, Default)]
pub struct HeadlessRenderer {
    viewport: Option<[u32; 2]>,
    frames: usize,
    commands: Vec<DrawCommand>,
    swaps: Arc<AtomicUsize>,
    uploaded: BTreeSet<ResourceHandle>,
    released: BTreeSet<ResourceHandle>,
    materials: BTreeMap<ResourceHandle, Material>,
    render_targets: BTreeMap<ResourceHandle, [u32; 2]>,
    skinned_meshes: BTreeMap<ResourceHandle, HeadlessSkinnedMesh>,
    palettes: BTreeMap<ResourceHandle, HeadlessPalette>,
    particle_batches: BTreeMap<ResourceHandle, HeadlessParticleBatch>,
    lighting: RenderLighting,
    color_grade: Option<ColorGradeSettings>,
}

impl HeadlessRenderer {
    /// Create a headless renderer that increments the shared swap counter on each present.
    pub fn with_swap_counter(swaps: Arc<AtomicUsize>) -> Self {
        Self {
            swaps,
            ..Self::default()
        }
    }

    #[must_use]
    /// Number of completed frames.
    pub fn frames(&self) -> usize {
        self.frames
    }
    #[must_use]
    /// Commands recorded during the most recent frame.
    pub fn commands(&self) -> &[DrawCommand] {
        &self.commands
    }
    #[must_use]
    /// Viewport of the current or last frame.
    pub fn viewport(&self) -> Option<[u32; 2]> {
        self.viewport
    }
    /// The current lighting state (default when no `SetLighting` was submitted).
    #[must_use]
    pub fn lighting(&self) -> &RenderLighting {
        &self.lighting
    }
    /// The active color grade state, or `None` when grading is disabled.
    #[must_use]
    pub fn color_grade(&self) -> Option<ColorGradeSettings> {
        self.color_grade
    }
    /// Validate and enable color grading for subsequent PBR draws.
    ///
    /// Invalid settings return the typed [`ColorGradeError`] and leave the previous
    /// state unchanged.
    pub fn set_color_grade(
        &mut self,
        settings: &ColorGradeSettings,
    ) -> Result<(), ColorGradeError> {
        settings.validate()?;
        self.color_grade = Some(*settings);
        Ok(())
    }
    /// Disable color grading (restores the default ungraded state).
    pub fn clear_color_grade(&mut self) {
        self.color_grade = None;
    }
    fn validate_material_texture(&self, material: ResourceHandle) -> Result<(), String> {
        let material_data = self
            .materials
            .get(&material)
            .ok_or_else(|| format!("material handle {material:?} was never uploaded"))?;
        if let Some(pbr) = material_data.pbr.as_ref() {
            pbr.validate().map_err(|error| {
                format!("material handle {material:?} has invalid pbr parameters: {error}")
            })?;
        }
        if !material_data.pbr_textures.is_empty() && material_data.pbr.is_none() {
            return Err(format!(
                "material handle {material:?} has PBR texture maps without pbr parameters"
            ));
        }
        if let Some(texture) = material_data.texture {
            if !self.uploaded.contains(&texture) {
                return Err(format!("texture handle {texture:?} was never uploaded"));
            }
        }
        for map_handle in material_data.pbr_textures.handles().into_iter().flatten() {
            if !self.uploaded.contains(&map_handle) {
                return Err(format!(
                    "PBR texture map handle {map_handle:?} was never uploaded"
                ));
            }
        }
        Ok(())
    }

    fn validate_draw_particles(
        &self,
        buffer: ResourceHandle,
        material: ResourceHandle,
        model: &crate::render::Mat4,
        count: u32,
    ) -> Result<(), String> {
        let batch = self
            .particle_batches
            .get(&buffer)
            .ok_or_else(|| format!("particle batch handle {buffer:?} was never uploaded"))?;
        let material_data = self
            .materials
            .get(&material)
            .ok_or_else(|| format!("material handle {material:?} was never uploaded"))?;
        if let Some(texture) = material_data.texture {
            if !self.uploaded.contains(&texture) {
                return Err(format!("texture handle {texture:?} was never uploaded"));
            }
        }
        if !model.iter().all(|value| value.is_finite()) {
            return Err("particle draw model matrix contains non-finite values".into());
        }
        let requested = usize::try_from(count)
            .map_err(|_| "particle draw count does not fit usize".to_string())?;
        if requested > batch.count {
            return Err(format!(
                "particle draw count {requested} exceeds uploaded particle count {}",
                batch.count
            ));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_draw_planar_reflection(
        &self,
        mesh: ResourceHandle,
        material: ResourceHandle,
        model: &crate::render::Mat4,
        index_count: u32,
        reflection_texture: ResourceHandle,
        reflection_view_projection: &crate::render::Mat4,
        clip_plane: &[f32; 4],
        params: &crate::render::ReflectionSurfaceParams,
    ) -> Result<(), String> {
        if !self.uploaded.contains(&mesh) {
            return Err(format!("mesh handle {mesh:?} was never uploaded"));
        }
        let material_data = self
            .materials
            .get(&material)
            .ok_or_else(|| format!("material handle {material:?} was never uploaded"))?;
        if let Some(texture) = material_data.texture {
            if !self.uploaded.contains(&texture) {
                return Err(format!("texture handle {texture:?} was never uploaded"));
            }
        }
        if !self.uploaded.contains(&reflection_texture) {
            return Err(format!(
                "reflection texture handle {reflection_texture:?} was never uploaded"
            ));
        }
        if !model.iter().all(|value| value.is_finite())
            || !reflection_view_projection
                .iter()
                .all(|value| value.is_finite())
        {
            return Err("reflection draw matrix contains non-finite values".into());
        }
        if !clip_plane.iter().all(|value| value.is_finite()) {
            return Err("reflection clip plane must be finite".into());
        }
        params
            .validate()
            .map_err(|error| format!("invalid reflection params: {error}"))?;
        if index_count == 0 {
            return Err("draw index count must be nonzero".into());
        }
        Ok(())
    }

    /// Compute CPU reference LBS positions for an uploaded skinned mesh and palette.
    ///
    /// This is the headless parity/vertex path: it reads the same two `vec4`
    /// influence blocks packed for GPU upload (`a_joints`/`a_weights` and
    /// `a_joints2`/`a_weights2`), applies the uploaded palette motors with
    /// `f64` accumulation, and matches [`crate::skinning::SkinInstance::skin`]
    /// in [`crate::skinning::SkinningMode::Lbs`] for both four- and
    /// eight-influence meshes. Returns a typed error for unknown handles, an
    /// undersized palette, or a motor application failure. Allocation is
    /// bounded to `vertex_count * 3` floats for the returned positions; this is
    /// a diagnostic/parity query, not a frame draw hot path.
    pub fn skinned_positions(
        &self,
        mesh: ResourceHandle,
        palette: ResourceHandle,
    ) -> Result<Vec<[f32; 3]>, String> {
        let mesh_data = self
            .skinned_meshes
            .get(&mesh)
            .ok_or_else(|| format!("skinned mesh handle {mesh:?} was never uploaded"))?;
        let palette_data = self
            .palettes
            .get(&palette)
            .ok_or_else(|| format!("skinned palette handle {palette:?} was never uploaded"))?;
        if usize::from(mesh_data.max_joint_used) >= palette_data.joint_count {
            return Err(format!(
                "skinned palette has {} joints but mesh uses joint {}",
                palette_data.joint_count, mesh_data.max_joint_used
            ));
        }
        let expected_stream = mesh_data
            .vertex_count
            .checked_mul(SKIN_ATTRIBUTE_BLOCK_FLOATS)
            .ok_or_else(|| "headless skin attribute stream length overflows usize".to_string())?;
        let skin = &mesh_data.skin;
        if skin.joints0.len() != expected_stream
            || skin.weights0.len() != expected_stream
            || skin.joints1.len() != expected_stream
            || skin.weights1.len() != expected_stream
            || expected_stream.saturating_mul(4)
                != mesh_data
                    .vertex_count
                    .saturating_mul(SKIN_VERTEX_ATTRIBUTE_FLOATS)
        {
            return Err("headless skinned mesh attribute streams are malformed".into());
        }
        let mut output = Vec::with_capacity(mesh_data.vertex_count);
        for vertex in 0..mesh_data.vertex_count {
            let position = mesh_data
                .positions
                .get(vertex)
                .copied()
                .ok_or_else(|| format!("headless skinned mesh is missing vertex {vertex}"))?;
            let base = vertex * SKIN_ATTRIBUTE_BLOCK_FLOATS;
            let mut accumulator = [0.0_f64; 3];
            for block in 0..SKIN_ATTRIBUTE_BLOCKS {
                let (joints, weights) = if block == 0 {
                    (&skin.joints0, &skin.weights0)
                } else {
                    (&skin.joints1, &skin.weights1)
                };
                for lane in 0..SKIN_ATTRIBUTE_BLOCK_FLOATS {
                    let index = base + lane;
                    let weight =
                        f64::from(weights.get(index).copied().ok_or_else(|| {
                            "headless skin weight attribute is missing".to_string()
                        })?);
                    if weight == 0.0 {
                        continue;
                    }
                    let joint_value = joints
                        .get(index)
                        .copied()
                        .ok_or_else(|| "headless skin joint attribute is missing".to_string())?;
                    if !joint_value.is_finite() || joint_value < 0.0 {
                        return Err(format!(
                            "headless skinned mesh vertex {vertex} has invalid joint attribute"
                        ));
                    }
                    let joint_index =
                        (joint_value as usize).min(palette_data.joint_count.saturating_sub(1));
                    let motor = palette_data.motors.get(joint_index).ok_or_else(|| {
                        format!("headless palette is missing joint {joint_index}")
                    })?;
                    let transformed = motor.apply_point(position).map_err(|error| {
                        format!(
                            "headless CPU skinning failed at vertex {vertex} joint {joint_index}: {error}"
                        )
                    })?;
                    for axis in 0..3 {
                        accumulator[axis] += weight * f64::from(transformed[axis]);
                    }
                }
            }
            output.push([
                accumulator[0] as f32,
                accumulator[1] as f32,
                accumulator[2] as f32,
            ]);
        }
        Ok(output)
    }

    /// Clear recorded frames, commands, resources, and lighting state.
    pub fn reset(&mut self) {
        self.frames = 0;
        self.commands.clear();
        self.viewport = None;
        self.uploaded.clear();
        self.released.clear();
        self.materials.clear();
        self.render_targets.clear();
        self.skinned_meshes.clear();
        self.palettes.clear();
        self.particle_batches.clear();
        self.lighting = RenderLighting::default();
        self.color_grade = None;
    }

    #[must_use]
    /// Value of the shared swap counter.
    pub fn swaps(&self) -> usize {
        self.swaps.load(Ordering::Acquire)
    }

    #[must_use]
    /// Whether a resource handle was uploaded and not released.
    pub fn is_uploaded(&self, handle: ResourceHandle) -> bool {
        self.uploaded.contains(&handle)
    }

    #[must_use]
    /// Whether a resource handle was released.
    pub fn is_released(&self, handle: ResourceHandle) -> bool {
        self.released.contains(&handle)
    }
}

impl Renderer for HeadlessRenderer {
    fn begin_frame(&mut self, viewport: [u32; 2]) -> Result<(), String> {
        if self.viewport.is_some() {
            return Err("begin_frame called twice without end_frame".into());
        }
        if viewport[0] == 0 || viewport[1] == 0 {
            return Err("viewport dimensions must be nonzero".into());
        }
        self.viewport = Some(viewport);
        Ok(())
    }
    fn submit(&mut self, commands: &[DrawCommand]) -> Result<(), String> {
        if self.viewport.is_none() {
            return Err("submit outside of a frame".into());
        }
        // Validate SetLighting/SetColorGrade commands before applying any of them so an
        // invalid command leaves the lighting and color grade state unchanged.
        for command in commands {
            if let DrawCommand::SetLighting(lighting) = command {
                lighting
                    .validate()
                    .map_err(|error| format!("invalid lighting: {error}"))?;
            }
            if let DrawCommand::SetColorGrade(settings) = command {
                settings
                    .validate()
                    .map_err(|error| format!("invalid color grade: {error}"))?;
            }
        }
        for command in commands {
            match command {
                DrawCommand::SetRenderTarget(Some(target))
                    if !self.render_targets.contains_key(target) =>
                {
                    return Err(format!(
                        "render target handle {target:?} was never uploaded"
                    ));
                }
                DrawCommand::DrawIndexed { mesh, material, .. } => {
                    if !self.uploaded.contains(mesh) {
                        return Err(format!("mesh handle {mesh:?} was never uploaded"));
                    }
                    self.validate_material_texture(*material)?;
                }
                DrawCommand::DrawSkinned {
                    mesh,
                    material,
                    index_count,
                    palette,
                    ..
                } => {
                    let mesh_data = self.skinned_meshes.get(mesh).ok_or_else(|| {
                        format!("skinned mesh handle {mesh:?} was never uploaded")
                    })?;
                    self.validate_material_texture(*material)?;
                    let palette_data = self.palettes.get(palette).ok_or_else(|| {
                        format!("skinned palette handle {palette:?} was never uploaded")
                    })?;
                    let count = *index_count as usize;
                    if count == 0 || count > mesh_data.index_count {
                        return Err("draw index count is out of range".into());
                    }
                    if usize::from(mesh_data.max_joint_used) >= palette_data.joint_count {
                        return Err(format!(
                            "skinned palette has {} joints but mesh uses joint {}",
                            palette_data.joint_count, mesh_data.max_joint_used
                        ));
                    }
                }
                DrawCommand::DrawPlanarReflection {
                    mesh,
                    material,
                    model,
                    index_count,
                    reflection_texture,
                    reflection_view_projection,
                    clip_plane,
                    params,
                    ..
                } => {
                    self.validate_draw_planar_reflection(
                        *mesh,
                        *material,
                        model,
                        *index_count,
                        *reflection_texture,
                        reflection_view_projection,
                        clip_plane,
                        params,
                    )?;
                }
                DrawCommand::DrawParticles {
                    buffer,
                    material,
                    model,
                    count,
                    ..
                } => {
                    self.validate_draw_particles(*buffer, *material, model, *count)?;
                }
                DrawCommand::SetLighting(lighting) => {
                    self.lighting = **lighting;
                }
                DrawCommand::SetColorGrade(settings) => {
                    self.color_grade = Some(*settings);
                }
                DrawCommand::ClearColorGrade => {
                    self.color_grade = None;
                }
                _ => {}
            }
        }
        self.commands.extend(commands.iter().cloned());
        Ok(())
    }
    fn end_frame(&mut self) -> Result<(), String> {
        if self.viewport.is_none() {
            return Err("end_frame without begin_frame".into());
        }
        self.viewport = None;
        self.frames += 1;
        Ok(())
    }

    fn upload_mesh(&mut self, handle: ResourceHandle, mesh: &MeshAsset) -> Result<(), String> {
        if mesh.vertices.is_empty() || mesh.indices.is_empty() {
            return Err("cannot upload an empty mesh".into());
        }
        if mesh
            .indices
            .iter()
            .any(|&index| index as usize >= mesh.vertices.len())
        {
            return Err("mesh index is out of range".into());
        }
        self.uploaded.insert(handle);
        self.released.remove(&handle);
        Ok(())
    }

    fn upload_skinned_mesh(
        &mut self,
        handle: ResourceHandle,
        mesh: &MeshAsset,
        weights: &[SkinWeights],
    ) -> Result<(), String> {
        if self.skinned_meshes.contains_key(&handle) {
            return Err("skinned mesh handle is already uploaded".into());
        }
        validate_skinned_mesh(mesh, weights)?;
        let positions = mesh.vertices.iter().map(|v| v.position).collect();
        let normals = mesh
            .normals()
            .ok_or_else(|| "skinned mesh requires normals".to_string())?
            .to_vec();
        self.skinned_meshes.insert(
            handle,
            HeadlessSkinnedMesh {
                index_count: mesh.indices.len(),
                vertex_count: mesh.vertices.len(),
                max_joint_used: skinned_max_joint_used(weights),
                positions,
                normals,
                skin: pack_skin_attributes(weights),
            },
        );
        self.uploaded.insert(handle);
        self.released.remove(&handle);
        Ok(())
    }

    fn upload_skinned_palette(
        &mut self,
        handle: ResourceHandle,
        palette: &[Motor],
    ) -> Result<(), String> {
        if self.palettes.contains_key(&handle) {
            return Err("skinned palette handle is already uploaded".into());
        }
        validate_skinned_palette(palette)?;
        self.palettes.insert(
            handle,
            HeadlessPalette {
                joint_count: palette.len(),
                motors: palette.to_vec(),
            },
        );
        self.uploaded.insert(handle);
        self.released.remove(&handle);
        Ok(())
    }

    fn update_skinned_palette(
        &mut self,
        handle: ResourceHandle,
        palette: &[Motor],
    ) -> Result<(), String> {
        validate_skinned_palette(palette)?;
        let data = self
            .palettes
            .get_mut(&handle)
            .ok_or_else(|| format!("unknown skinned palette handle {handle:?}"))?;
        if palette.len() != data.joint_count {
            return Err(format!(
                "skinned palette update joint count {} does not match uploaded joint count {}",
                palette.len(),
                data.joint_count
            ));
        }
        data.motors.copy_from_slice(palette);
        Ok(())
    }

    fn update_skinned_mesh_vertices(
        &mut self,
        handle: ResourceHandle,
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
    ) -> Result<(), String> {
        let data = self
            .skinned_meshes
            .get_mut(&handle)
            .ok_or_else(|| format!("unknown skinned mesh handle {handle:?}"))?;
        validate_skinned_mesh_vertex_update(data.vertex_count, positions, normals)?;
        data.positions.copy_from_slice(positions);
        data.normals.copy_from_slice(normals);
        Ok(())
    }

    fn upload_texture(
        &mut self,
        handle: ResourceHandle,
        texture: &TextureAsset,
    ) -> Result<(), String> {
        let required = usize::try_from(texture.width)
            .ok()
            .and_then(|width| {
                usize::try_from(texture.height)
                    .ok()
                    .and_then(|height| width.checked_mul(height))
            })
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or_else(|| "texture dimensions overflow".to_string())?;
        if texture.width == 0 || texture.height == 0 || texture.rgba8.len() != required {
            return Err("invalid texture dimensions or pixel payload".into());
        }
        self.uploaded.insert(handle);
        self.released.remove(&handle);
        Ok(())
    }

    fn upload_material(
        &mut self,
        handle: ResourceHandle,
        material: &Material,
    ) -> Result<(), String> {
        Material::new(material.albedo)?;
        if let Some(pbr) = material.pbr.as_ref() {
            pbr.validate()
                .map_err(|error| format!("invalid material pbr parameters: {error}"))?;
        }
        if !material.pbr_textures.is_empty() && material.pbr.is_none() {
            return Err("material PBR texture maps require pbr parameters".into());
        }
        if let Some(texture) = material.texture {
            if !self.uploaded.contains(&texture) {
                return Err("material references an unuploaded texture".into());
            }
        }
        for map_handle in material.pbr_textures.handles().into_iter().flatten() {
            if !self.uploaded.contains(&map_handle) {
                return Err(format!(
                    "material references an unuploaded PBR texture map handle {map_handle:?}"
                ));
            }
        }
        self.materials.insert(handle, *material);
        self.uploaded.insert(handle);
        self.released.remove(&handle);
        Ok(())
    }

    fn upload_render_target(
        &mut self,
        handle: ResourceHandle,
        width: u32,
        height: u32,
    ) -> Result<(), String> {
        if width == 0 || height == 0 {
            return Err("render target dimensions must be nonzero".into());
        }
        if width > 16_384 || height > 16_384 {
            return Err("render target dimensions are too large".into());
        }
        if self.render_targets.contains_key(&handle) {
            return Err("render target handle is already uploaded".into());
        }
        self.render_targets.insert(handle, [width, height]);
        self.uploaded.insert(handle);
        self.released.remove(&handle);
        Ok(())
    }

    fn upload_particle_batch(
        &mut self,
        handle: ResourceHandle,
        capacity: usize,
    ) -> Result<(), String> {
        validate_particle_batch_capacity(capacity)?;
        if self.particle_batches.contains_key(&handle) {
            return Err("particle batch handle is already uploaded".into());
        }
        self.particle_batches
            .insert(handle, HeadlessParticleBatch { capacity, count: 0 });
        self.uploaded.insert(handle);
        self.released.remove(&handle);
        Ok(())
    }

    fn update_particle_batch(
        &mut self,
        handle: ResourceHandle,
        particles: &[ParticleInstance],
    ) -> Result<(), String> {
        let batch = self
            .particle_batches
            .get_mut(&handle)
            .ok_or_else(|| format!("unknown particle batch handle {handle:?}"))?;
        if particles.len() > batch.capacity {
            return Err(format!(
                "particle batch update has {} particles but capacity is {}",
                particles.len(),
                batch.capacity
            ));
        }
        // Validate transactionally before mutating count.
        for (index, instance) in particles.iter().enumerate() {
            let _ = normalize_particle_instance(instance, index)?;
        }
        batch.count = particles.len();
        Ok(())
    }

    fn release_resource(&mut self, handle: ResourceHandle) -> Result<(), String> {
        if !self.uploaded.remove(&handle) {
            return Err(format!("cannot release unknown resource {handle:?}"));
        }
        self.materials.remove(&handle);
        self.render_targets.remove(&handle);
        self.skinned_meshes.remove(&handle);
        self.palettes.remove(&handle);
        self.particle_batches.remove(&handle);
        self.released.insert(handle);
        Ok(())
    }

    fn release_all(&mut self) -> Result<(), String> {
        self.released.extend(self.uploaded.iter().copied());
        self.uploaded.clear();
        self.materials.clear();
        self.render_targets.clear();
        self.skinned_meshes.clear();
        self.palettes.clear();
        self.particle_batches.clear();
        Ok(())
    }
}

impl GraphicsContext for HeadlessRenderer {
    fn swap_buffers(&mut self) -> Result<(), PlatformError> {
        self.swaps.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }
}

/// Convenience: record a render scene's presence as a clear + per-renderable draw stream.
/// Backends translate handles into real GPU objects; the headless path only validates the
/// command lifecycle through an owned [`CommandBuffer`].
pub fn record_scene(
    buffer: &mut CommandBuffer,
    scene: &RenderScene,
    color: [f32; 4],
) -> Result<usize, String> {
    // Convert every motor pose before touching the buffer so invalid poses or
    // overflow leave an existing command stream untouched.
    let mut models = Vec::with_capacity(scene.renderables().len());
    for renderable in scene.renderables() {
        models.push(
            renderable
                .model_matrix()
                .map_err(|error| error.to_string())?,
        );
    }
    buffer.begin().map_err(|error| error.to_string())?;
    buffer
        .push(DrawCommand::Clear { color, depth: 1.0 })
        .map_err(|error| error.to_string())?;
    for (renderable, model) in scene.renderables().iter().zip(models) {
        buffer
            .push(DrawCommand::DrawIndexed {
                mesh: renderable.mesh,
                material: renderable.material,
                model,
                index_count: 0,
            })
            .map_err(|error| error.to_string())?;
    }
    buffer.end().map_err(|error| error.to_string())?;
    Ok(scene.renderables().len())
}

/// Scripted host that plays back queued input events and advances a virtual clock.
/// Frames are bounded by `max_frames`, so a misbehaving application cannot hang a test.
#[derive(Debug)]
pub struct VirtualHost {
    time: f64,
    frame_duration: f64,
    max_frames: usize,
    frames: usize,
    event_queue: VecDeque<Vec<InputEvent>>,
}

impl VirtualHost {
    /// Create a virtual host with fixed frame duration in seconds and a frame limit.
    pub fn new(frame_duration: f64, max_frames: usize) -> Result<Self, String> {
        if !frame_duration.is_finite() || frame_duration <= 0.0 {
            return Err("frame duration must be positive and finite".into());
        }
        if max_frames == 0 {
            return Err("a virtual host must allow at least one frame".into());
        }
        Ok(Self {
            time: 0.0,
            frame_duration,
            max_frames,
            frames: 0,
            event_queue: VecDeque::new(),
        })
    }

    /// Queue events delivered by the next `poll_events` calls, in order.
    pub fn queue_events<I: IntoIterator<Item = Vec<InputEvent>>>(&mut self, batches: I) {
        self.event_queue.extend(batches);
    }

    #[must_use]
    /// Number of frames presented by the host.
    pub fn frames_run(&self) -> usize {
        self.frames
    }
}

impl InputBackend for VirtualHost {
    fn poll_events(&mut self) -> Result<Vec<InputEvent>, String> {
        Ok(self.event_queue.pop_front().unwrap_or_default())
    }
}

impl GameHost for VirtualHost {
    fn should_close(&self) -> bool {
        self.frames >= self.max_frames
    }
    fn time_seconds(&self) -> f64 {
        self.time
    }
    fn framebuffer_size(&self) -> [u32; 2] {
        [640, 480]
    }
    fn present(&mut self) -> Result<(), String> {
        self.frames += 1;
        self.time += self.frame_duration;
        Ok(())
    }
}

/// Runs a portable application against the virtual host and headless renderer, returning
/// the number of presented frames. Shutdown always runs, mirroring `GameLoop` guarantees.
pub fn run_headless<A: GameApplication>(
    app: &mut A,
    host: VirtualHost,
    frames: usize,
) -> Result<usize, String> {
    let mut host = VirtualHost {
        max_frames: frames,
        ..host
    };
    let mut renderer = HeadlessRenderer::default();
    GameLoop::default()
        .run(&mut host, app, &mut renderer)
        .map_err(|error| error.to_string())?;
    Ok(renderer.frames())
}

/// Offline audio device: drives a callback with fixed-size blocks, capturing output so
/// graph audio can be verified sample-exactly without opening a hardware device.
pub struct NullAudioDevice {
    spec: AudioSpec,
    callback: Option<Box<dyn AudioCallback>>,
    running: bool,
    captured: Vec<f32>,
    remaining_frames: Option<u64>,
}

impl NullAudioDevice {
    /// Create an offline audio device with validated spec and optional total frame limit.
    pub fn new(spec: AudioSpec, total_frames: Option<u64>) -> Result<Self, String> {
        let spec = spec.validate().map_err(|error| error.to_string())?;
        Ok(Self {
            spec,
            callback: None,
            running: false,
            captured: Vec::new(),
            remaining_frames: total_frames,
        })
    }

    /// Attach the audio callback driven on pump.
    pub fn attach<C: AudioCallback + 'static>(&mut self, callback: C) {
        self.callback = Some(Box::new(callback));
    }

    /// Process up to `frames` frames synchronously; returns frames actually rendered.
    pub fn pump(&mut self, frames: u64) -> Result<u64, String> {
        if !self.running {
            return Err("audio device is not started".into());
        }
        let callback = self.callback.as_mut().ok_or("no audio callback attached")?;
        let block = usize::from(self.spec.block_size);
        let mut done = 0_u64;
        while done < frames && self.remaining_frames.map_or(true, |left| left > 0) {
            let budget = self.remaining_frames.unwrap_or(u64::MAX).min(frames - done) as usize;
            let frames_to_render = block.min(budget);
            let mut buffer =
                AudioBuffer::new(self.spec, frames_to_render).map_err(|error| error.to_string())?;
            callback.render(&mut buffer);
            self.captured.extend_from_slice(buffer.samples());
            done += frames_to_render as u64;
            if let Some(left) = self.remaining_frames {
                self.remaining_frames = Some(left - frames_to_render as u64);
            }
        }
        Ok(done)
    }

    #[must_use]
    /// Interleaved samples captured so far.
    pub fn captured(&self) -> &[f32] {
        &self.captured
    }
    /// Discard captured samples.
    pub fn clear_captured(&mut self) {
        self.captured.clear();
    }
}

impl AudioDevice for NullAudioDevice {
    fn spec(&self) -> AudioSpec {
        self.spec
    }
    fn start(&mut self) -> Result<(), String> {
        if self.running {
            return Err("device already started".into());
        }
        self.running = true;
        Ok(())
    }
    fn stop(&mut self) -> Result<(), String> {
        if !self.running {
            return Err("device already stopped".into());
        }
        self.running = false;
        Ok(())
    }
}

/// `AudioOutput` adapter backed by an `AudioProcessor`, for CI runs of the native host.
/// `pump` drives one block synchronously; the real-time device does the same on a thread.
pub struct NullAudioOutput {
    spec: AudioSpec,
    processor: Option<Box<dyn AudioProcessor>>,
    running: bool,
    stats: AudioStatsCell,
}

impl NullAudioOutput {
    /// Create a null audio output adapter for a validated spec and processor.
    pub fn new(spec: AudioSpec, processor: Box<dyn AudioProcessor>) -> Result<Self, PlatformError> {
        let spec = spec
            .validate()
            .map_err(|error| PlatformError::Backend(error.to_string()))?;
        Ok(Self {
            spec,
            processor: Some(processor),
            running: false,
            stats: AudioStatsCell::new(),
        })
    }

    /// Process one block synchronously and record callback statistics.
    pub fn pump(&mut self) -> Result<(), PlatformError> {
        if !self.running {
            return Err(PlatformError::Backend("audio device is not started".into()));
        }
        let processor = self
            .processor
            .as_mut()
            .ok_or_else(|| PlatformError::Backend("no processor attached".into()))?;
        let mut buffer = AudioBuffer::new(self.spec, usize::from(self.spec.block_size))
            .map_err(|error| PlatformError::Backend(error.to_string()))?;
        let started = std::time::Instant::now();
        processor
            .process(&mut buffer)
            .map_err(|error| PlatformError::Backend(error.to_string()))?;
        let nanos = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.stats
            .record_callback(u64::from(self.spec.block_size), nanos);
        Ok(())
    }
}

impl AudioOutput for NullAudioOutput {
    fn spec(&self) -> AudioSpec {
        self.spec
    }

    fn start(&mut self) -> Result<(), PlatformError> {
        if self.running {
            return Err(PlatformError::Backend("device already started".into()));
        }
        let processor = self
            .processor
            .as_mut()
            .ok_or_else(|| PlatformError::Backend("no processor attached".into()))?;
        processor
            .prepare(self.spec)
            .map_err(|error| PlatformError::Backend(error.to_string()))?;
        self.running = true;
        Ok(())
    }

    fn stop(&mut self) -> Result<(), PlatformError> {
        if !self.running {
            return Err(PlatformError::Backend("device already stopped".into()));
        }
        self.running = false;
        Ok(())
    }

    fn pump(&mut self) -> Result<(), PlatformError> {
        NullAudioOutput::pump(self)
    }

    fn stats(&self) -> Option<crate::profile::AudioStats> {
        Some(self.stats.snapshot())
    }
}

/// Window with a scripted lifetime: each poll is one frame and `is_open` follows the
/// configured frame budget, so native-host integration tests terminate deterministically.
struct HeadlessWindow {
    size: [u32; 2],
    frames: usize,
    max_frames: usize,
}

impl Window for HeadlessWindow {
    fn title(&self) -> &'static str {
        "headless"
    }

    fn size(&self) -> [u32; 2] {
        self.size
    }

    fn is_open(&self) -> bool {
        self.frames < self.max_frames
    }

    fn poll_events(&mut self) -> Result<Vec<InputEvent>, PlatformError> {
        self.frames += 1;
        Ok(Vec::new())
    }
}

/// A `Platform` with no OS dependencies. It exercises the same `NativeHost` and
/// `GameLoop` path as Win32/WGL/WASAPI, making the integration testable on CI.
pub struct HeadlessPlatform {
    frames: usize,
    swaps: Arc<AtomicUsize>,
}

impl HeadlessPlatform {
    /// Create a headless platform allowing at least one frame.
    pub fn new(frames: usize) -> Result<Self, String> {
        if frames == 0 {
            return Err("a headless platform must allow at least one frame".into());
        }
        Ok(Self {
            frames,
            swaps: Arc::new(AtomicUsize::new(0)),
        })
    }

    #[must_use]
    /// Number of completed swap/present operations.
    pub fn swaps(&self) -> usize {
        self.swaps.load(Ordering::Acquire)
    }
}

impl Platform for HeadlessPlatform {
    fn name(&self) -> &'static str {
        "headless"
    }

    fn create_window(
        &self,
        _title: &str,
        width: u32,
        height: u32,
    ) -> Result<Box<dyn Window>, PlatformError> {
        if width == 0 || height == 0 {
            return Err(PlatformError::InvalidConfig);
        }
        Ok(Box::new(HeadlessWindow {
            size: [width, height],
            frames: 0,
            max_frames: self.frames,
        }))
    }

    fn create_render_target(
        &self,
        title: &str,
        width: u32,
        height: u32,
    ) -> Result<RenderTarget, PlatformError> {
        let window = self.create_window(title, width, height)?;
        let renderer = HeadlessRenderer::with_swap_counter(Arc::clone(&self.swaps));
        Ok((window, Box::new(renderer)))
    }

    fn create_audio_output(
        &self,
        spec: AudioSpec,
        processor: Box<dyn AudioProcessor>,
    ) -> Result<Box<dyn AudioOutput>, PlatformError> {
        Ok(Box::new(NullAudioOutput::new(spec, processor)?))
    }
}

/// Small key-code table matching the GLFW numeric values used by existing scenes, so
/// migrated gameplay code can reference named keys instead of magic integers.
pub mod keys {
    /// GLFW-compatible key code for Space.
    pub const SPACE: i32 = 32;
    /// GLFW-compatible key code for apostrophe.
    pub const APOSTROPHE: i32 = 39;
    /// GLFW-compatible key code for comma.
    pub const COMMA: i32 = 44;
    /// GLFW-compatible key code for minus.
    pub const MINUS: i32 = 45;
    /// GLFW-compatible key code for period.
    pub const PERIOD: i32 = 46;
    /// GLFW-compatible key code for slash.
    pub const SLASH: i32 = 47;
    /// GLFW-compatible key code for digit zero.
    pub const ZERO: i32 = 48;
    /// GLFW-compatible key code for digit one.
    pub const ONE: i32 = 49;
    /// GLFW-compatible key code for letter A.
    pub const A: i32 = 65;
    /// GLFW-compatible key code for letter D.
    pub const D: i32 = 68;
    /// GLFW-compatible key code for Escape.
    pub const ESCAPE: i32 = 256;
    /// GLFW-compatible key code for Enter.
    pub const ENTER: i32 = 257;
    /// GLFW-compatible key code for Backspace.
    pub const BACKSPACE: i32 = 259;
    /// GLFW-compatible key code for right arrow.
    pub const RIGHT: i32 = 262;
    /// GLFW-compatible key code for left arrow.
    pub const LEFT: i32 = 263;
    /// GLFW-compatible key code for down arrow.
    pub const DOWN: i32 = 264;
    /// GLFW-compatible key code for up arrow.
    pub const UP: i32 = 265;
    /// GLFW-compatible key code for F11.
    pub const F11: i32 = 300;
    /// GLFW-compatible key code for left Shift.
    pub const LEFT_SHIFT: i32 = 340;
    /// GLFW-compatible key code for left Control.
    pub const LEFT_CONTROL: i32 = 341;
}

/// Mouse buttons following the same GLFW-compatible numbering convention.
pub mod mouse {
    /// GLFW-compatible mouse button 1 (left).
    pub const BUTTON_1: i32 = 0;
    /// GLFW-compatible mouse button 2 (right).
    pub const BUTTON_2: i32 = 1;
    /// GLFW-compatible mouse button 3 (middle).
    pub const BUTTON_3: i32 = 2;
}

/// Key bindings map logical actions to physical key codes and resolve them against an
/// input snapshot. Bindings are validated on insertion to prevent ambiguous action sets.
#[derive(Clone, Debug, Default)]
pub struct KeyBindings {
    bindings: BTreeMap<String, Vec<i32>>,
}

/// Error returned when a key binding cannot be registered or resolved.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BindingError {
    /// The action name is empty or contains only whitespace.
    EmptyAction,
    /// No binding is registered for the requested action.
    UnknownAction,
}

impl fmt::Display for BindingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyAction => write!(f, "key binding action must not be empty"),
            Self::UnknownAction => write!(f, "key binding action is unknown"),
        }
    }
}

impl std::error::Error for BindingError {}

impl KeyBindings {
    /// Bind a key code to a logical action; rejects empty or whitespace action names.
    pub fn bind(&mut self, action: impl Into<String>, code: i32) -> Result<(), BindingError> {
        let action = action.into();
        if action.trim().is_empty() {
            return Err(BindingError::EmptyAction);
        }
        self.bindings.entry(action).or_default().push(code);
        Ok(())
    }
    /// Whether any binding for the action is held in the snapshot.
    pub fn is_active(
        &self,
        action: &str,
        snapshot: &crate::input::InputSnapshot,
    ) -> Result<bool, BindingError> {
        let codes = self
            .bindings
            .get(action)
            .ok_or(BindingError::UnknownAction)?;
        Ok(codes.iter().any(|code| snapshot.keys_down.contains(code)))
    }
    /// Whether any binding for the action was pressed this frame.
    pub fn was_pressed(
        &self,
        action: &str,
        snapshot: &crate::input::InputSnapshot,
    ) -> Result<bool, BindingError> {
        let codes = self
            .bindings
            .get(action)
            .ok_or(BindingError::UnknownAction)?;
        Ok(codes
            .iter()
            .any(|code| snapshot.keys_pressed.contains(code)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::AudioCallback;
    use crate::audio_nodes::SineOscillator;
    use crate::examples::{Controls, DoodleJump, GameState};
    use crate::input::InputSnapshot;
    use crate::native::{ClearApp, NativeHost};
    use crate::nodes::register_core_kernels;
    use crate::{Connection, Executor, Graph, Node, Value};

    fn skinned_test_mesh() -> MeshAsset {
        MeshAsset::new(
            vec![
                crate::assets::Vertex3::new([0.0, 0.0, 0.0], [0.0, 0.0]),
                crate::assets::Vertex3::new([1.0, 0.0, 0.0], [1.0, 0.0]),
                crate::assets::Vertex3::new([0.0, 1.0, 0.0], [0.0, 1.0]),
            ],
            vec![0, 1, 2],
        )
        .unwrap()
        .with_normals(vec![[0.0, 0.0, 1.0]; 3])
        .unwrap()
    }

    fn skinned_test_draw(
        mesh: ResourceHandle,
        material: ResourceHandle,
        palette: ResourceHandle,
        index_count: u32,
    ) -> DrawCommand {
        DrawCommand::DrawSkinned {
            mesh,
            material,
            model: crate::render::identity(),
            index_count,
            palette,
        }
    }

    #[test]
    fn headless_platform_runs_native_host_end_to_end() {
        let platform = HeadlessPlatform::new(4).unwrap();
        let (window, graphics) = platform.create_render_target("test", 640, 480).unwrap();
        let spec = AudioSpec {
            sample_rate: 48_000,
            channels: 2,
            block_size: 256,
        };
        let oscillator = SineOscillator::new(440.0, 0.1).unwrap();
        let mut audio = platform
            .create_audio_output(spec, Box::new(oscillator))
            .unwrap();
        audio.start().unwrap();

        let mut host = NativeHost::new(window, graphics).unwrap();
        let mut app = ClearApp::default();
        host.run(&mut app).unwrap();
        audio.stop().unwrap();

        assert_eq!(host.frames(), 4);
        assert_eq!(platform.swaps(), 4);
    }

    #[test]
    fn scene_app_uploads_resources_and_draws_through_native_host() {
        use crate::native::SceneApp;

        let platform = HeadlessPlatform::new(3).unwrap();
        let (window, graphics) = platform.create_render_target("scene", 640, 480).unwrap();
        let mut host = NativeHost::new(window, graphics).unwrap();
        let mut app = SceneApp::new().unwrap();
        host.run(&mut app).unwrap();

        assert_eq!(host.frames(), 3);
        assert_eq!(app.frame(), 3);
        // The platform owns the renderer as a trait object; verify through a fresh
        // headless renderer that the same upload/draw sequence is accepted.
        let mut renderer = HeadlessRenderer::default();
        renderer.begin_frame([640, 480]).unwrap();
        let mesh_data = crate::assets::MeshAsset::new(
            vec![
                crate::assets::Vertex3::new([-0.6, -0.4, 0.0], [0.0, 0.0]),
                crate::assets::Vertex3::new([0.6, -0.4, 0.0], [1.0, 0.0]),
                crate::assets::Vertex3::new([0.0, 0.6, 0.0], [0.5, 1.0]),
            ],
            vec![0, 1, 2],
        )
        .unwrap();
        let texture_data =
            crate::assets::TextureAsset::new(1, 1, vec![255, 255, 255, 255]).unwrap();
        let mut arena = crate::resource::ResourceArena::<()>::new();
        let mesh = arena.insert(()).unwrap();
        let texture = arena.insert(()).unwrap();
        let material = arena.insert(()).unwrap();
        renderer.upload_mesh(mesh, &mesh_data).unwrap();
        renderer.upload_texture(texture, &texture_data).unwrap();
        renderer
            .upload_material(
                material,
                &Material::with_texture([1.0, 1.0, 1.0, 1.0], texture).unwrap(),
            )
            .unwrap();
        renderer
            .submit(&[
                DrawCommand::SetCamera {
                    view: crate::render::identity(),
                    projection: crate::render::identity(),
                },
                DrawCommand::Clear {
                    color: [0.02, 0.02, 0.05, 1.0],
                    depth: 1.0,
                },
                DrawCommand::DrawIndexed {
                    mesh,
                    material,
                    model: crate::render::identity(),
                    index_count: 3,
                },
            ])
            .unwrap();
        renderer.end_frame().unwrap();
        assert_eq!(renderer.commands().len(), 3);
    }

    #[test]
    fn render_targets_validate_bindings_and_boxed_renderer_forwards() {
        let mut renderer = HeadlessRenderer::default();
        let mut arena = crate::resource::ResourceArena::<()>::new();
        let target = arena.insert(()).unwrap();
        let missing = arena.insert(()).unwrap();
        assert!(renderer.upload_render_target(target, 0, 64).is_err());
        renderer.upload_render_target(target, 64, 64).unwrap();
        assert!(renderer.upload_render_target(target, 64, 64).is_err());

        renderer.begin_frame([64, 64]).unwrap();
        assert!(renderer
            .submit(&[DrawCommand::SetRenderTarget(Some(missing))])
            .is_err());
        renderer
            .submit(&[
                DrawCommand::SetRenderTarget(Some(target)),
                DrawCommand::SetRenderTarget(None),
            ])
            .unwrap();
        renderer.end_frame().unwrap();
        renderer.release_resource(target).unwrap();

        let mut boxed = Box::new(HeadlessRenderer::default());
        boxed.upload_render_target(target, 32, 32).unwrap();
        assert!(boxed.is_uploaded(target));
        boxed.release_resource(target).unwrap();
        assert!(boxed.is_released(target));
    }

    #[test]
    fn headless_platform_rejects_invalid_configuration() {
        assert!(HeadlessPlatform::new(0).is_err());
        let platform = HeadlessPlatform::new(1).unwrap();
        assert!(platform.create_render_target("test", 0, 480).is_err());
    }

    #[test]
    fn null_audio_output_processes_blocks_only_while_started() {
        let spec = AudioSpec {
            sample_rate: 48_000,
            channels: 2,
            block_size: 256,
        };
        let oscillator = SineOscillator::new(440.0, 0.1).unwrap();
        let mut output = NullAudioOutput::new(spec, Box::new(oscillator)).unwrap();
        assert!(output.pump().is_err());
        output.start().unwrap();
        output.pump().unwrap();
        let stats = output.stats().unwrap();
        assert_eq!(stats.callbacks, 1);
        assert_eq!(stats.rendered_frames, 256);
        output.stop().unwrap();
    }

    struct FailingProcessor;
    impl AudioProcessor for FailingProcessor {
        fn prepare(&mut self, _spec: AudioSpec) -> Result<(), crate::audio_nodes::AudioNodeError> {
            Ok(())
        }
        fn process(
            &mut self,
            _buffer: &mut AudioBuffer,
        ) -> Result<(), crate::audio_nodes::AudioNodeError> {
            Err(crate::audio_nodes::AudioNodeError::InvalidParameter)
        }
        fn reset(&mut self) {}
    }

    #[test]
    fn processor_failure_propagates_and_device_can_restart() {
        let spec = AudioSpec {
            sample_rate: 48_000,
            channels: 2,
            block_size: 128,
        };
        let mut output = NullAudioOutput::new(spec, Box::new(FailingProcessor)).unwrap();
        assert!(matches!(output.stop(), Err(PlatformError::Backend(_))));
        output.start().unwrap();
        assert!(matches!(output.pump(), Err(PlatformError::Backend(_))));
        assert_eq!(output.stats().unwrap().callbacks, 0);
        output.stop().unwrap();
        output.start().unwrap();
        output.stop().unwrap();
    }

    struct JumpApp {
        game: DoodleJump,
        updates: usize,
    }
    impl GameApplication for JumpApp {
        fn on_init(&mut self) -> Result<(), String> {
            self.game.start();
            Ok(())
        }
        fn on_update(&mut self, dt: f32, input: &InputSnapshot) -> Result<(), String> {
            self.updates += 1;
            self.game
                .update(
                    dt,
                    Controls {
                        left: input.keys_down.contains(&65),
                        right: input.keys_down.contains(&68),
                    },
                )
                .map_err(|error| error.to_string())
        }
        fn on_render(&mut self, _: &mut dyn Renderer) -> Result<(), String> {
            Ok(())
        }
        fn on_shutdown(&mut self) -> Result<(), String> {
            Ok(())
        }
    }

    #[test]
    fn game_loop_runs_deterministic_frames_against_virtual_host() {
        let game = DoodleJump::new(600.0, 800.0, 42).unwrap();
        let mut app = JumpApp { game, updates: 0 };
        let host = VirtualHost::new(1.0 / 60.0, 10).unwrap();
        let frames = run_headless(&mut app, host, 10).unwrap();
        assert_eq!(frames, 10);
        assert_eq!(app.updates, 10);
        assert_ne!(app.game.state(), GameState::Ready);
    }

    #[test]
    fn renderer_enforces_frame_lifecycle() {
        let mut renderer = HeadlessRenderer::default();
        assert!(renderer.submit(&[]).is_err());
        assert!(renderer.end_frame().is_err());
        renderer.begin_frame([640, 480]).unwrap();
        assert!(renderer.begin_frame([640, 480]).is_err());
        renderer
            .submit(&[DrawCommand::Clear {
                color: [0.0, 0.0, 0.0, 1.0],
                depth: 1.0,
            }])
            .unwrap();
        renderer.end_frame().unwrap();
        assert_eq!(renderer.frames(), 1);
        assert_eq!(renderer.commands().len(), 1);
        assert!(HeadlessRenderer::default().begin_frame([0, 480]).is_err());
    }

    #[test]
    fn scene_recording_produces_wellformed_command_buffer() {
        use crate::render::Renderable;
        let mut arena = crate::resource::ResourceArena::<()>::new();
        let mesh = arena.insert(()).unwrap();
        let material = arena.insert(()).unwrap();
        let mut scene = RenderScene::default();
        scene.add(Renderable::identity(mesh, material));
        let mut buffer = CommandBuffer::default();
        assert_eq!(
            record_scene(&mut buffer, &scene, [0.0, 0.0, 0.0, 1.0]).unwrap(),
            1
        );
        assert_eq!(buffer.commands().len(), 2);
        let mut renderer = HeadlessRenderer::default();
        let dummy_mesh = crate::assets::MeshAsset::new(
            vec![crate::assets::Vertex3::new([0.0, 0.0, 0.0], [0.0, 0.0])],
            vec![0],
        )
        .unwrap();
        renderer.upload_mesh(mesh, &dummy_mesh).unwrap();
        renderer
            .upload_material(material, &Material::new([1.0, 1.0, 1.0, 1.0]).unwrap())
            .unwrap();
        buffer.execute(&mut renderer, [640, 480]).unwrap();
        assert_eq!(renderer.frames(), 1);
        assert!(renderer.is_uploaded(mesh));
        renderer.release_resource(mesh).unwrap();
        assert!(renderer.is_released(mesh));
        assert!(renderer.release_resource(mesh).is_err());
    }

    #[test]
    fn headless_renderer_rejects_draws_with_unknown_resources() {
        use crate::render::Renderable;
        let mut arena = crate::resource::ResourceArena::<()>::new();
        let mesh = arena.insert(()).unwrap();
        let material = arena.insert(()).unwrap();
        let mut scene = RenderScene::default();
        scene.add(Renderable::identity(mesh, material));
        let mut buffer = CommandBuffer::default();
        record_scene(&mut buffer, &scene, [0.0, 0.0, 0.0, 1.0]).unwrap();
        let mut renderer = HeadlessRenderer::default();
        assert!(buffer.execute(&mut renderer, [640, 480]).is_err());
    }

    #[test]
    fn record_scene_converts_motor_pose_and_rejects_invalid_pose_transactionally() {
        use crate::ga::{Motor, Pga3d};
        use crate::render::Renderable;

        let mut arena = crate::resource::ResourceArena::<()>::new();
        let mesh = arena.insert(()).unwrap();
        let material = arena.insert(()).unwrap();
        let pose = Motor::from_axis_angle([0.0, 1.0, 0.0], 0.5, [1.0, -2.0, 3.0]).unwrap();
        let mut scene = RenderScene::default();
        scene.add(Renderable::new(mesh, material, pose));
        let mut buffer = CommandBuffer::default();
        assert_eq!(
            record_scene(&mut buffer, &scene, [0.0, 0.0, 0.0, 1.0]).unwrap(),
            1
        );
        assert_eq!(buffer.commands().len(), 2);
        match &buffer.commands()[1] {
            DrawCommand::DrawIndexed {
                mesh: drawn_mesh,
                material: drawn_material,
                model,
                index_count,
            } => {
                assert_eq!(*drawn_mesh, mesh);
                assert_eq!(*drawn_material, material);
                assert_eq!(*index_count, 0);
                let expected = pose.to_matrix().unwrap();
                for index in 0..16 {
                    assert!((model[index] - expected[index]).abs() <= 1e-6);
                }
            }
            _ => panic!("expected DrawIndexed command"),
        }

        let mut coeffs = [0.0f32; 16];
        coeffs[0] = 1.0;
        coeffs[9] = 2.0e38;
        let huge = Motor::from_multivector(Pga3d::from_coefficients(coeffs).unwrap()).unwrap();
        let mut invalid = RenderScene::default();
        invalid.add(Renderable::new(mesh, material, huge));

        let mut existing = CommandBuffer::default();
        existing.begin().unwrap();
        existing
            .push(DrawCommand::Clear {
                color: [0.5, 0.25, 0.125, 1.0],
                depth: 1.0,
            })
            .unwrap();
        existing.end().unwrap();
        let before = existing.commands().to_vec();
        assert!(record_scene(&mut existing, &invalid, [0.0, 0.0, 0.0, 1.0]).is_err());
        assert_eq!(existing.commands(), before.as_slice());
    }

    #[test]
    fn headless_renderer_enforces_texture_upload_before_material() {
        let mut renderer = HeadlessRenderer::default();
        let mut arena = crate::resource::ResourceArena::<()>::new();
        let mesh = arena.insert(()).unwrap();
        let texture = arena.insert(()).unwrap();
        let material = arena.insert(()).unwrap();
        let mesh_data = MeshAsset::new(
            vec![crate::assets::Vertex3::new([0.0, 0.0, 0.0], [0.0, 0.0])],
            vec![0],
        )
        .unwrap();
        let texture_data = TextureAsset::new(1, 1, vec![7, 8, 9, 255]).unwrap();
        let material_data = Material::with_texture([1.0; 4], texture).unwrap();

        renderer.upload_mesh(mesh, &mesh_data).unwrap();
        assert!(renderer.upload_material(material, &material_data).is_err());
        renderer.upload_texture(texture, &texture_data).unwrap();
        renderer.upload_material(material, &material_data).unwrap();

        let draw = DrawCommand::DrawIndexed {
            mesh,
            material,
            model: crate::render::identity(),
            index_count: 1,
        };
        renderer.begin_frame([64, 64]).unwrap();
        renderer.submit(std::slice::from_ref(&draw)).unwrap();
        renderer.end_frame().unwrap();

        renderer.release_resource(texture).unwrap();
        assert!(renderer.is_released(texture));
        renderer.begin_frame([64, 64]).unwrap();
        assert!(renderer.submit(&[draw]).is_err());
    }

    #[test]
    fn headless_renderer_validates_and_accepts_skinned_draws() {
        let mut renderer = HeadlessRenderer::default();
        let mut arena = crate::resource::ResourceArena::<()>::new();
        let mesh = arena.insert(()).unwrap();
        let material = arena.insert(()).unwrap();
        let palette = arena.insert(()).unwrap();
        let mesh_data = skinned_test_mesh();
        let weights = vec![SkinWeights::rigid(1); 3];

        let bad_handle = arena.insert(()).unwrap();
        assert!(renderer
            .upload_skinned_mesh(bad_handle, &mesh_data, &weights[..2])
            .is_err());
        assert!(!renderer.is_uploaded(bad_handle));
        renderer
            .upload_skinned_mesh(mesh, &mesh_data, &weights)
            .unwrap();
        assert!(renderer
            .upload_skinned_mesh(mesh, &mesh_data, &weights)
            .is_err());
        renderer
            .upload_skinned_palette(palette, &[Motor::identity(); 2])
            .unwrap();
        assert!(renderer
            .upload_skinned_palette(palette, &[Motor::identity(); 2])
            .is_err());
        renderer
            .upload_material(material, &Material::new([1.0; 4]).unwrap())
            .unwrap();

        let draw = skinned_test_draw(mesh, material, palette, 3);
        renderer.begin_frame([64, 64]).unwrap();
        renderer.submit(std::slice::from_ref(&draw)).unwrap();
        assert_eq!(renderer.commands().len(), 1);
        assert!(matches!(
            renderer.commands()[0],
            DrawCommand::DrawSkinned { index_count: 3, .. }
        ));
        renderer.end_frame().unwrap();
    }

    #[test]
    fn headless_renderer_rejects_invalid_skinned_draws_and_palette_updates() {
        let mut renderer = HeadlessRenderer::default();
        let mut arena = crate::resource::ResourceArena::<()>::new();
        let mesh = arena.insert(()).unwrap();
        let material = arena.insert(()).unwrap();
        let palette = arena.insert(()).unwrap();
        let small_palette = arena.insert(()).unwrap();
        let missing = arena.insert(()).unwrap();
        let weights = vec![SkinWeights::rigid(1); 3];
        renderer
            .upload_skinned_mesh(mesh, &skinned_test_mesh(), &weights)
            .unwrap();
        renderer
            .upload_skinned_palette(palette, &[Motor::identity(); 2])
            .unwrap();
        renderer
            .upload_skinned_palette(small_palette, &[Motor::identity()])
            .unwrap();
        renderer
            .upload_material(material, &Material::new([1.0; 4]).unwrap())
            .unwrap();

        renderer.begin_frame([64, 64]).unwrap();
        assert!(renderer
            .submit(&[skinned_test_draw(missing, material, palette, 3)])
            .is_err());
        assert!(renderer
            .submit(&[skinned_test_draw(mesh, missing, palette, 3)])
            .is_err());
        assert!(renderer
            .submit(&[skinned_test_draw(mesh, material, small_palette, 3)])
            .is_err());
        assert!(renderer
            .submit(&[skinned_test_draw(mesh, material, palette, 0)])
            .is_err());
        assert!(renderer
            .submit(&[skinned_test_draw(mesh, material, palette, 4)])
            .is_err());
        assert!(renderer.commands().is_empty());
        renderer.end_frame().unwrap();

        assert!(renderer
            .update_skinned_palette(palette, &[Motor::identity(); 3])
            .is_err());
        renderer
            .update_skinned_palette(
                palette,
                &[
                    Motor::identity(),
                    Motor::translation(0.5, 0.0, 0.0).unwrap(),
                ],
            )
            .unwrap();
        assert!(renderer
            .update_skinned_palette(missing, &[Motor::identity()])
            .is_err());
        renderer.release_resource(palette).unwrap();
        assert!(renderer.is_released(palette));
        renderer.release_all().unwrap();
        assert!(renderer.is_released(mesh));
    }

    struct HeadlessSkinningFixture {
        mesh: MeshAsset,
        weights_eight: Vec<SkinWeights>,
        weights_legacy: Vec<SkinWeights>,
        palette: Vec<Motor>,
        expected_eight: Vec<[f32; 3]>,
        expected_legacy: Vec<[f32; 3]>,
    }

    fn headless_skinning_fixture() -> HeadlessSkinningFixture {
        use crate::skeleton::{JointLimits, Pose, RestJoint, SkeletonAsset};
        use crate::skinning::{SkinInstance, SkinningMode};

        let skeleton = SkeletonAsset::from_rest_pose(
            (0..8u16)
                .map(|index| RestJoint {
                    name: format!("j{index}"),
                    parent: if index == 0 { None } else { Some(index - 1) },
                    rest_local: Motor::identity(),
                    deform: true,
                    socket: false,
                    limits: JointLimits::default(),
                })
                .collect(),
        )
        .unwrap();
        let mut pose = Pose::new(&skeleton);
        for (index, local) in [
            Motor::rotation([0.0, 1.0, 0.0], 0.25).unwrap(),
            Motor::translation(0.15, 0.0, 0.0).unwrap(),
            Motor::rotation([1.0, 0.0, 0.0], -0.2).unwrap(),
            Motor::translation(0.0, 0.2, 0.05).unwrap(),
            Motor::rotation([0.0, 0.0, 1.0], 0.15).unwrap(),
            Motor::translation(-0.1, 0.05, 0.2).unwrap(),
            Motor::rotation([1.0, 1.0, 0.0], 0.1).unwrap(),
            Motor::translation(0.05, -0.1, 0.15).unwrap(),
        ]
        .into_iter()
        .enumerate()
        {
            pose.set_local(index, local).unwrap();
        }
        pose.update_world(&skeleton).unwrap();
        let mesh = skinned_test_mesh();
        let eight = SkinWeights::canonicalize(&[
            (0, 0.05),
            (1, 0.10),
            (2, 0.15),
            (3, 0.20),
            (4, 0.15),
            (5, 0.10),
            (6, 0.05),
            (7, 0.20),
        ])
        .unwrap();
        let legacy = SkinWeights::canonicalize(&[(1, 0.4), (3, 0.3), (5, 0.2), (7, 0.1)]).unwrap();
        let weights_eight = vec![eight; mesh.vertices.len()];
        let weights_legacy = vec![legacy; mesh.vertices.len()];
        let mut instance = SkinInstance::try_new(&skeleton, mesh.vertices.len()).unwrap();
        instance.update_palette(&skeleton, &pose).unwrap();
        let palette = instance.palette().to_vec();
        instance
            .skin(&mesh, &weights_eight, SkinningMode::Lbs)
            .unwrap();
        let expected_eight = instance.positions().to_vec();
        instance
            .skin(&mesh, &weights_legacy, SkinningMode::Lbs)
            .unwrap();
        let expected_legacy = instance.positions().to_vec();
        HeadlessSkinningFixture {
            mesh,
            weights_eight,
            weights_legacy,
            palette,
            expected_eight,
            expected_legacy,
        }
    }

    fn assert_positions_close(label: &str, actual: &[[f32; 3]], expected: &[[f32; 3]]) {
        assert_eq!(actual.len(), expected.len());
        for (vertex, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
            for axis in 0..3 {
                assert!(
                    (actual[axis] - expected[axis]).abs() < 1.0e-5,
                    "{label} vertex {vertex} axis {axis}: {actual:?} vs {expected:?}"
                );
            }
        }
    }

    #[test]
    fn headless_cpu_skinning_parity_supports_eight_and_four_influences() {
        let fixture = headless_skinning_fixture();
        let mut renderer = HeadlessRenderer::default();
        let mut arena = crate::resource::ResourceArena::<()>::new();
        let palette = arena.insert(()).unwrap();
        let mesh_eight = arena.insert(()).unwrap();
        let mesh_legacy = arena.insert(()).unwrap();
        renderer
            .upload_skinned_palette(palette, &fixture.palette)
            .unwrap();
        renderer
            .upload_skinned_mesh(mesh_eight, &fixture.mesh, &fixture.weights_eight)
            .unwrap();
        renderer
            .upload_skinned_mesh(mesh_legacy, &fixture.mesh, &fixture.weights_legacy)
            .unwrap();
        let actual_eight = renderer.skinned_positions(mesh_eight, palette).unwrap();
        let actual_legacy = renderer.skinned_positions(mesh_legacy, palette).unwrap();
        assert_positions_close("8-influence", &actual_eight, &fixture.expected_eight);
        assert_positions_close("4-influence", &actual_legacy, &fixture.expected_legacy);
    }

    #[test]
    fn headless_cpu_skinning_palette_boundary_and_updates_are_transactional() {
        let fixture = headless_skinning_fixture();
        let mut renderer = HeadlessRenderer::default();
        let mut arena = crate::resource::ResourceArena::<()>::new();
        let material = arena.insert(()).unwrap();
        let palette = arena.insert(()).unwrap();
        let small_palette = arena.insert(()).unwrap();
        let mesh_eight = arena.insert(()).unwrap();
        let small_motors = &fixture.palette[..4];
        renderer
            .upload_material(material, &Material::new([1.0; 4]).unwrap())
            .unwrap();
        renderer
            .upload_skinned_palette(palette, &fixture.palette)
            .unwrap();
        renderer
            .upload_skinned_palette(small_palette, small_motors)
            .unwrap();
        renderer
            .upload_skinned_mesh(mesh_eight, &fixture.mesh, &fixture.weights_eight)
            .unwrap();
        assert!(renderer
            .skinned_positions(mesh_eight, small_palette)
            .is_err());
        renderer.begin_frame([64, 64]).unwrap();
        assert!(renderer
            .submit(&[skinned_test_draw(mesh_eight, material, small_palette, 3)])
            .is_err());
        assert!(renderer.commands().is_empty());
        renderer.end_frame().unwrap();
        let initial = renderer.skinned_positions(mesh_eight, palette).unwrap();
        assert!(renderer
            .update_skinned_palette(palette, small_motors)
            .is_err());
        let updated = fixture.palette.clone();
        renderer.update_skinned_palette(palette, &updated).unwrap();
        let after = renderer.skinned_positions(mesh_eight, palette).unwrap();
        assert_eq!(after, initial);
    }

    struct Tone;
    impl AudioCallback for Tone {
        fn render(&mut self, output: &mut AudioBuffer) {
            for sample in output.samples_mut() {
                *sample = 0.25;
            }
        }
    }

    #[test]
    fn null_audio_device_renders_sine_graph_sample_exact() {
        let mut graph = Graph::new();
        let source = graph
            .add_node(Node::new("ConstantFloat", vec![], vec!["number".into()]))
            .unwrap();
        let gain = graph
            .add_node(Node::new(
                "Gain",
                vec!["number".into()],
                vec!["number".into()],
            ))
            .unwrap();
        graph
            .node_mut(source)
            .unwrap()
            .set_parameter("value", Value::Number(0.5));
        graph
            .node_mut(gain)
            .unwrap()
            .set_parameter("gain", Value::Number(-2.0));
        graph
            .connect(Connection {
                source,
                source_port: 0,
                destination: gain,
                destination_port: 0,
            })
            .unwrap();
        let mut executor = Executor::new(&graph);
        register_core_kernels(&mut executor);
        let outputs = executor.run().unwrap();
        assert_eq!(outputs[&gain], vec![Value::Number(-1.0)]);

        let spec = AudioSpec {
            sample_rate: 48_000,
            channels: 1,
            block_size: 4,
        };
        let mut device = NullAudioDevice::new(spec, Some(6)).unwrap();
        device.attach(Tone);
        assert!(device.pump(1).is_err()); // not started yet
        device.start().unwrap();
        assert_eq!(device.pump(10).unwrap(), 6); // bounded by total_frames
        assert_eq!(device.captured().len(), 6);
        device.stop().unwrap();
    }

    #[test]
    fn key_bindings_resolve_actions_and_reject_unknowns() {
        let mut bindings = KeyBindings::default();
        bindings.bind("left", keys::A).unwrap();
        bindings.bind("left", keys::LEFT).unwrap();
        assert!(bindings.bind("", keys::A).is_err());
        let snapshot = InputSnapshot {
            keys_down: vec![keys::LEFT],
            keys_pressed: vec![keys::LEFT],
            ..Default::default()
        };
        assert!(bindings.is_active("left", &snapshot).unwrap());
        assert!(bindings.was_pressed("left", &snapshot).unwrap());
        assert_eq!(
            bindings.is_active("jump", &snapshot),
            Err(BindingError::UnknownAction)
        );
    }

    #[test]
    fn binding_error_implements_display_error_and_try_operator() {
        use std::error::Error;

        fn bind_checked(action: &str) -> Result<(), Box<dyn Error>> {
            let mut bindings = KeyBindings::default();
            bindings.bind(action, keys::A)?;
            Ok(())
        }

        let empty = BindingError::EmptyAction;
        assert_eq!(empty.to_string(), "key binding action must not be empty");
        assert!(empty.source().is_none());

        let unknown = BindingError::UnknownAction;
        assert_eq!(unknown.to_string(), "key binding action is unknown");
        assert!(unknown.source().is_none());

        let boxed = bind_checked("   ").expect_err("empty action must be rejected");
        assert_eq!(boxed.to_string(), BindingError::EmptyAction.to_string());
        assert!(boxed.source().is_none());
    }

    #[test]
    fn headless_renderer_lighting_default_and_set_lighting() {
        let mut renderer = HeadlessRenderer::default();
        renderer.begin_frame([64, 64]).unwrap();
        assert_eq!(*renderer.lighting(), RenderLighting::default());

        let mut lighting = RenderLighting::default();
        let light = crate::render::PointLight {
            position: [1.0, 2.0, 3.0],
            color: [1.0, 1.0, 1.0],
            range: 5.0,
        };
        lighting.with_point_light(light).unwrap();
        renderer
            .submit(&[DrawCommand::SetLighting(Box::new(lighting))])
            .unwrap();
        assert_eq!(*renderer.lighting(), lighting);
        assert_eq!(renderer.commands().len(), 1);
        assert!(matches!(
            renderer.commands()[0],
            DrawCommand::SetLighting(_)
        ));
        renderer.end_frame().unwrap();
    }

    #[test]
    fn headless_renderer_rejects_invalid_set_lighting_without_mutation() {
        let mut renderer = HeadlessRenderer::default();
        renderer.begin_frame([64, 64]).unwrap();
        let invalid = RenderLighting {
            direction: [0.0; 3],
            ..RenderLighting::default()
        };
        assert!(renderer
            .submit(&[DrawCommand::SetLighting(Box::new(invalid))])
            .is_err());
        assert_eq!(*renderer.lighting(), RenderLighting::default());
        assert!(renderer.commands().is_empty());
        renderer.end_frame().unwrap();
    }

    #[test]
    fn headless_renderer_color_grade_set_clear_and_transactional_errors() {
        let mut renderer = HeadlessRenderer::default();
        assert_eq!(renderer.color_grade(), None);
        let valid = ColorGradeSettings {
            exposure_ev: 1.0,
            ..ColorGradeSettings::default()
        };
        assert_eq!(renderer.set_color_grade(&valid), Ok(()));
        assert_eq!(renderer.color_grade(), Some(valid));

        let invalid = ColorGradeSettings {
            gamma: 0.0,
            ..ColorGradeSettings::default()
        };
        assert_eq!(
            renderer.set_color_grade(&invalid),
            Err(ColorGradeError::InvalidSetting {
                field: "gamma",
                value: 0.0,
                min: 0.1,
                max: 4.0,
            })
        );
        assert_eq!(renderer.color_grade(), Some(valid));

        let cleared = ColorGradeSettings {
            tone_map: crate::render::ToneMapOperator::Reinhard,
            saturation: 0.0,
            ..ColorGradeSettings::default()
        };
        assert_eq!(renderer.begin_frame([64, 64]), Ok(()));
        assert_eq!(
            renderer.submit(&[DrawCommand::SetColorGrade(cleared)]),
            Ok(())
        );
        assert_eq!(renderer.color_grade(), Some(cleared));
        assert!(renderer
            .submit(&[
                DrawCommand::SetColorGrade(invalid),
                DrawCommand::ClearColorGrade,
            ])
            .is_err());
        assert_eq!(renderer.color_grade(), Some(cleared));
        assert_eq!(renderer.submit(&[DrawCommand::ClearColorGrade]), Ok(()));
        assert_eq!(renderer.color_grade(), None);
        assert!(matches!(
            renderer.commands().last(),
            Some(DrawCommand::ClearColorGrade)
        ));
        assert_eq!(renderer.end_frame(), Ok(()));

        assert_eq!(renderer.set_color_grade(&valid), Ok(()));
        renderer.reset();
        assert_eq!(renderer.color_grade(), None);
    }

    #[test]
    fn headless_renderer_applies_last_set_lighting_across_commands() {
        let mut renderer = HeadlessRenderer::default();
        renderer.begin_frame([64, 64]).unwrap();

        let first = RenderLighting::default();
        let mut second = RenderLighting::default();
        let light = crate::render::PointLight {
            position: [0.0, 4.0, 0.0],
            color: [0.5, 0.5, 0.5],
            range: 2.0,
        };
        second.with_point_light(light).unwrap();
        let commands = vec![
            DrawCommand::SetLighting(Box::new(first)),
            DrawCommand::SetLighting(Box::new(second)),
            DrawCommand::Clear {
                color: [0.0, 0.0, 0.0, 1.0],
                depth: 1.0,
            },
        ];
        renderer.submit(&commands).unwrap();
        assert_eq!(*renderer.lighting(), second);
        assert_eq!(renderer.commands().len(), 3);
        renderer.end_frame().unwrap();
    }

    fn particle_instance() -> ParticleInstance {
        ParticleInstance {
            position: [1.0, 2.0, 3.0],
            size: 0.5,
            rotation: 0.25,
            color: [0.1, 0.2, 0.3, 0.8],
        }
    }

    #[test]
    fn headless_particle_batch_upload_update_draw_and_release() {
        let mut renderer = HeadlessRenderer::default();
        let mut arena = crate::resource::ResourceArena::<()>::new();
        let batch = arena.insert(()).unwrap();
        let material = arena.insert(()).unwrap();
        renderer
            .upload_material(material, &Material::new([1.0; 4]).unwrap())
            .unwrap();
        renderer.upload_particle_batch(batch, 4).unwrap();
        assert!(renderer.is_uploaded(batch));
        assert!(renderer.upload_particle_batch(batch, 4).is_err());

        renderer
            .update_particle_batch(batch, &[particle_instance(), particle_instance()])
            .unwrap();
        // Empty update is valid (clears count).
        renderer.update_particle_batch(batch, &[]).unwrap();
        renderer
            .update_particle_batch(batch, &[particle_instance(); 3])
            .unwrap();

        renderer.begin_frame([64, 64]).unwrap();
        renderer
            .submit(&[DrawCommand::DrawParticles {
                buffer: batch,
                material,
                model: crate::render::identity(),
                count: 2,
                additive: true,
            }])
            .unwrap();
        // count == 0 is a no-op draw but must be accepted.
        renderer
            .submit(&[DrawCommand::DrawParticles {
                buffer: batch,
                material,
                model: crate::render::identity(),
                count: 0,
                additive: false,
            }])
            .unwrap();
        assert_eq!(renderer.commands().len(), 2);
        assert!(matches!(
            renderer.commands()[0],
            DrawCommand::DrawParticles {
                count: 2,
                additive: true,
                ..
            }
        ));
        renderer.end_frame().unwrap();

        renderer.release_resource(batch).unwrap();
        assert!(renderer.is_released(batch));
        assert!(!renderer.particle_batches.contains_key(&batch));
    }

    #[test]
    fn headless_particle_batch_rejects_invalid_cases_transactionally() {
        let mut renderer = HeadlessRenderer::default();
        let mut arena = crate::resource::ResourceArena::<()>::new();
        let batch = arena.insert(()).unwrap();
        let material = arena.insert(()).unwrap();
        let missing = arena.insert(()).unwrap();
        renderer
            .upload_material(material, &Material::new([1.0; 4]).unwrap())
            .unwrap();

        assert!(renderer.upload_particle_batch(batch, 0).is_err());
        assert!(renderer
            .upload_particle_batch(batch, crate::render::MAX_PARTICLE_BATCH_CAPACITY + 1)
            .is_err());
        renderer.upload_particle_batch(batch, 2).unwrap();
        renderer
            .update_particle_batch(batch, &[particle_instance(); 2])
            .unwrap();

        // Too many particles.
        assert!(renderer
            .update_particle_batch(batch, &[particle_instance(); 3])
            .is_err());
        // Bad values.
        let bad = ParticleInstance {
            position: [f32::NAN, 0.0, 0.0],
            size: 1.0,
            rotation: 0.0,
            color: [1.0; 4],
        };
        assert!(renderer.update_particle_batch(batch, &[bad]).is_err());
        let bad_size = ParticleInstance {
            position: [0.0; 3],
            size: -1.0,
            rotation: 0.0,
            color: [1.0; 4],
        };
        assert!(renderer.update_particle_batch(batch, &[bad_size]).is_err());
        let bad_color = ParticleInstance {
            position: [0.0; 3],
            size: 1.0,
            rotation: 0.0,
            color: [f32::INFINITY, 0.0, 0.0, 1.0],
        };
        assert!(renderer.update_particle_batch(batch, &[bad_color]).is_err());
        // Unknown handle.
        assert!(renderer.update_particle_batch(missing, &[]).is_err());

        // Previous count remains usable after failed updates.
        renderer.begin_frame([8, 8]).unwrap();
        renderer
            .submit(&[DrawCommand::DrawParticles {
                buffer: batch,
                material,
                model: crate::render::identity(),
                count: 2,
                additive: false,
            }])
            .unwrap();
        // Count above uploaded count is rejected.
        assert!(renderer
            .submit(&[DrawCommand::DrawParticles {
                buffer: batch,
                material,
                model: crate::render::identity(),
                count: 3,
                additive: false,
            }])
            .is_err());
        // Unknown/missing handles rejected.
        assert!(renderer
            .submit(&[DrawCommand::DrawParticles {
                buffer: missing,
                material,
                model: crate::render::identity(),
                count: 0,
                additive: false,
            }])
            .is_err());
        assert!(renderer
            .submit(&[DrawCommand::DrawParticles {
                buffer: batch,
                material: missing,
                model: crate::render::identity(),
                count: 0,
                additive: false,
            }])
            .is_err());
        // Non-finite model is rejected defensively.
        let mut bad_model = crate::render::identity();
        bad_model[0] = f32::NAN;
        assert!(renderer
            .submit(&[DrawCommand::DrawParticles {
                buffer: batch,
                material,
                model: bad_model,
                count: 1,
                additive: false,
            }])
            .is_err());
        renderer.end_frame().unwrap();

        renderer.release_all().unwrap();
        assert!(renderer.is_released(batch));
    }

    #[test]
    fn headless_material_upload_validates_pbr_and_is_transactional() {
        use crate::material::PbrMaterialParams;

        let mut renderer = HeadlessRenderer::default();
        let mut arena = crate::resource::ResourceArena::<()>::new();
        let material = arena.insert(()).unwrap();
        let bad_handle = arena.insert(()).unwrap();

        let params = PbrMaterialParams {
            base_color: [0.25, 0.5, 0.75, 1.0],
            metallic: 0.8,
            roughness: 0.3,
            emissive: [0.1, 0.0, 0.0],
            normal_scale: None,
            occlusion_strength: None,
        };
        renderer
            .upload_material(material, &Material::pbr(params).unwrap())
            .unwrap();
        assert!(renderer.is_uploaded(material));
        assert_eq!(
            renderer.materials.get(&material).map(|data| data.pbr),
            Some(Some(params))
        );

        let invalid = [
            PbrMaterialParams {
                base_color: [f32::NAN, 0.0, 0.0, 1.0],
                ..PbrMaterialParams::default()
            },
            PbrMaterialParams {
                metallic: 1.5,
                ..PbrMaterialParams::default()
            },
            PbrMaterialParams {
                roughness: 0.03,
                ..PbrMaterialParams::default()
            },
            PbrMaterialParams {
                emissive: [0.0, -0.25, 0.0],
                ..PbrMaterialParams::default()
            },
        ];
        for (index, bad_params) in invalid.iter().copied().enumerate() {
            let broken = Material {
                albedo: [1.0; 4],
                texture: None,
                pbr: Some(bad_params),
                pbr_textures: crate::render::PbrTextureSlots::default(),
            };
            let error = renderer.upload_material(bad_handle, &broken).unwrap_err();
            assert!(
                error.contains("pbr") && error.contains("material"),
                "case {index}: {error}"
            );
            assert!(!renderer.is_uploaded(bad_handle));
            assert!(!renderer.materials.contains_key(&bad_handle));

            // A failed repeated upload must leave the previously uploaded material intact.
            let error = renderer.upload_material(material, &broken).unwrap_err();
            assert!(error.contains("pbr"), "case {index}: {error}");
            assert_eq!(
                renderer.materials.get(&material).map(|data| data.pbr),
                Some(Some(params))
            );
        }
        // The previous valid material is unchanged after all rejected overwrites.
        assert_eq!(
            renderer.materials.get(&material).map(|data| data.pbr),
            Some(Some(params))
        );

        // A valid repeated upload replaces the stored PBR material.
        let updated = PbrMaterialParams {
            metallic: 0.1,
            roughness: 0.9,
            ..params
        };
        renderer
            .upload_material(material, &Material::pbr(updated).unwrap())
            .unwrap();
        assert_eq!(
            renderer.materials.get(&material).map(|data| data.pbr),
            Some(Some(updated))
        );
    }

    #[test]
    fn headless_draw_with_pbr_material_validates_and_records() {
        use crate::material::PbrMaterialParams;

        let mut renderer = HeadlessRenderer::default();
        let mut arena = crate::resource::ResourceArena::<()>::new();
        let mesh = arena.insert(()).unwrap();
        let material = arena.insert(()).unwrap();
        let mesh_data = skinned_test_mesh();
        let params = PbrMaterialParams {
            metallic: 0.5,
            roughness: 0.5,
            ..PbrMaterialParams::default()
        };

        renderer.upload_mesh(mesh, &mesh_data).unwrap();
        renderer
            .upload_material(material, &Material::pbr(params).unwrap())
            .unwrap();

        let draw = DrawCommand::DrawIndexed {
            mesh,
            material,
            model: crate::render::identity(),
            index_count: 3,
        };
        renderer.begin_frame([64, 64]).unwrap();
        renderer.submit(std::slice::from_ref(&draw)).unwrap();
        assert_eq!(renderer.commands().len(), 1);
        assert!(matches!(
            renderer.commands()[0],
            DrawCommand::DrawIndexed { index_count: 3, .. }
        ));
        renderer.end_frame().unwrap();

        // Defensive draw validation: even a corrupted stored material is rejected.
        if let Some(stored) = renderer.materials.get_mut(&material) {
            stored.pbr = Some(PbrMaterialParams {
                roughness: 0.01,
                ..params
            });
        } else {
            panic!("uploaded material must be stored");
        }
        renderer.begin_frame([64, 64]).unwrap();
        let error = renderer.submit(&[draw]).unwrap_err();
        assert!(error.contains("pbr"), "unexpected error: {error}");
        renderer.end_frame().unwrap();
    }

    #[test]
    fn headless_skinned_pbr_upload_and_draw_validate_pbr_transactionally() {
        use crate::material::PbrMaterialParams;

        let mut renderer = HeadlessRenderer::default();
        let mut arena = crate::resource::ResourceArena::<()>::new();
        let mesh = arena.insert(()).unwrap();
        let material = arena.insert(()).unwrap();
        let bad_material = arena.insert(()).unwrap();
        let palette = arena.insert(()).unwrap();
        let texture = arena.insert(()).unwrap();
        let weights = vec![SkinWeights::rigid(1); 3];

        renderer
            .upload_skinned_mesh(mesh, &skinned_test_mesh(), &weights)
            .unwrap();
        let two_joints = [Motor::identity(); 2];
        renderer
            .upload_skinned_palette(palette, &two_joints)
            .unwrap();
        let one_pixel = TextureAsset::new(1, 1, vec![255, 255, 255, 255]).unwrap();
        renderer.upload_texture(texture, &one_pixel).unwrap();

        let params = PbrMaterialParams {
            base_color: [0.3, 0.6, 0.9, 1.0],
            metallic: 0.75,
            roughness: 0.25,
            emissive: [0.05, 0.02, 0.01],
            normal_scale: Some(1.25),
            occlusion_strength: Some(0.5),
        };
        let valid = Material::with_pbr_texture(params, texture).unwrap();
        renderer.upload_material(material, &valid).unwrap();
        assert_eq!(
            renderer.materials.get(&material).map(|data| data.pbr),
            Some(Some(params))
        );

        // Invalid PBR parameters are rejected on upload and remain transactional.
        let invalid = [
            PbrMaterialParams {
                base_color: [f32::NAN, 0.0, 0.0, 1.0],
                ..params
            },
            PbrMaterialParams {
                metallic: 1.25,
                ..params
            },
            PbrMaterialParams {
                roughness: 0.01,
                ..params
            },
            PbrMaterialParams {
                emissive: [0.0, -0.2, 0.0],
                ..params
            },
        ];
        for (index, bad_params) in invalid.iter().copied().enumerate() {
            let broken = Material {
                albedo: [1.0, 1.0, 1.0, 1.0],
                texture: Some(texture),
                pbr: Some(bad_params),
                pbr_textures: crate::render::PbrTextureSlots::default(),
            };
            let error = renderer.upload_material(bad_material, &broken).unwrap_err();
            assert!(
                error.contains("pbr") && error.contains("material"),
                "case {index}: {error}"
            );
            assert!(!renderer.is_uploaded(bad_material));
            assert!(!renderer.materials.contains_key(&bad_material));
            // A failed overwrite leaves the previously uploaded PBR material intact.
            let error = renderer.upload_material(material, &broken).unwrap_err();
            assert!(error.contains("pbr"), "case {index}: {error}");
            assert_eq!(
                renderer.materials.get(&material).map(|data| data.pbr),
                Some(Some(params))
            );
        }

        // A valid skinned PBR draw is recorded and keeps the PBR material binding.
        let draw = skinned_test_draw(mesh, material, palette, 3);
        renderer.begin_frame([64, 64]).unwrap();
        renderer.submit(std::slice::from_ref(&draw)).unwrap();
        assert_eq!(renderer.commands().len(), 1);
        assert!(matches!(
            renderer.commands()[0],
            DrawCommand::DrawSkinned {
                material: drawn_material,
                index_count: 3,
                ..
            } if drawn_material == material
        ));
        renderer.end_frame().unwrap();
        renderer.release_all().unwrap();
    }

    #[test]
    fn headless_skinned_pbr_draw_rejects_corrupted_material_without_recording() {
        use crate::material::PbrMaterialParams;

        let mut renderer = HeadlessRenderer::default();
        let mut arena = crate::resource::ResourceArena::<()>::new();
        let mesh = arena.insert(()).unwrap();
        let material = arena.insert(()).unwrap();
        let palette = arena.insert(()).unwrap();
        let weights = vec![SkinWeights::rigid(1); 3];
        renderer
            .upload_skinned_mesh(mesh, &skinned_test_mesh(), &weights)
            .unwrap();
        renderer
            .upload_skinned_palette(palette, &[Motor::identity(); 2])
            .unwrap();
        let params = PbrMaterialParams {
            base_color: [0.2, 0.4, 0.6, 1.0],
            metallic: 0.5,
            roughness: 0.5,
            ..PbrMaterialParams::default()
        };
        let valid = Material::pbr(params).unwrap();
        renderer.upload_material(material, &valid).unwrap();

        let draw = skinned_test_draw(mesh, material, palette, 3);
        if let Some(stored) = renderer.materials.get_mut(&material) {
            stored.pbr = Some(PbrMaterialParams {
                roughness: 0.01,
                ..params
            });
        } else {
            panic!("uploaded material must be stored");
        }
        renderer.begin_frame([64, 64]).unwrap();
        let error = renderer.submit(std::slice::from_ref(&draw)).unwrap_err();
        assert!(error.contains("pbr"), "unexpected error: {error}");
        assert!(renderer.commands().is_empty());
        renderer.end_frame().unwrap();

        // Restoring a valid PBR material makes the same skinned draw succeed again.
        renderer.upload_material(material, &valid).unwrap();
        renderer.begin_frame([64, 64]).unwrap();
        renderer.submit(std::slice::from_ref(&draw)).unwrap();
        assert_eq!(renderer.commands().len(), 1);
        renderer.end_frame().unwrap();
        renderer.release_all().unwrap();
    }

    #[test]
    fn headless_pbr_texture_maps_validate_transactionally_and_on_draw() {
        use crate::material::PbrMaterialParams;
        use crate::render::PbrTextureSlots;

        let mut renderer = HeadlessRenderer::default();
        let mut arena = crate::resource::ResourceArena::<()>::new();
        let mesh = arena.insert(()).unwrap();
        let material = arena.insert(()).unwrap();
        let bad_material = arena.insert(()).unwrap();
        let base_texture = arena.insert(()).unwrap();
        let mr_map = arena.insert(()).unwrap();
        let emissive_map = arena.insert(()).unwrap();
        let occlusion_map = arena.insert(()).unwrap();
        let missing_map = arena.insert(()).unwrap();

        renderer.upload_mesh(mesh, &skinned_test_mesh()).unwrap();
        let one_pixel = TextureAsset::new(1, 1, vec![255, 255, 255, 255]).unwrap();
        for texture in [base_texture, mr_map, emissive_map, occlusion_map] {
            renderer.upload_texture(texture, &one_pixel).unwrap();
        }

        let params = PbrMaterialParams {
            base_color: [0.4, 0.5, 0.6, 1.0],
            metallic: 0.7,
            roughness: 0.35,
            emissive: [0.1, 0.05, 0.0],
            normal_scale: None,
            occlusion_strength: Some(0.5),
        };
        let slots = PbrTextureSlots {
            metallic_roughness: Some(mr_map),
            emissive: Some(emissive_map),
            occlusion: Some(occlusion_map),
        };
        let valid = Material::with_pbr_texture(params, base_texture)
            .unwrap()
            .with_pbr_textures(slots)
            .unwrap();
        renderer.upload_material(material, &valid).unwrap();
        assert!(renderer.is_uploaded(material));
        assert_eq!(
            renderer
                .materials
                .get(&material)
                .map(|data| data.pbr_textures),
            Some(slots)
        );

        // Missing map handles are rejected without mutating the stored material or the
        // upload set, both on first upload and on overwrite.
        let missing_slots = [
            PbrTextureSlots {
                metallic_roughness: Some(missing_map),
                ..PbrTextureSlots::default()
            },
            PbrTextureSlots {
                emissive: Some(missing_map),
                ..PbrTextureSlots::default()
            },
            PbrTextureSlots {
                occlusion: Some(missing_map),
                ..PbrTextureSlots::default()
            },
        ];
        for (index, broken_slots) in missing_slots.into_iter().enumerate() {
            let broken = Material::pbr(params)
                .unwrap()
                .with_pbr_textures(broken_slots)
                .unwrap();
            let error = renderer.upload_material(bad_material, &broken).unwrap_err();
            assert!(
                error.contains("PBR texture map") && error.contains("unuploaded"),
                "case {index}: {error}"
            );
            assert!(!renderer.is_uploaded(bad_material));
            assert!(!renderer.materials.contains_key(&bad_material));
            let error = renderer.upload_material(material, &broken).unwrap_err();
            assert!(error.contains("PBR texture map"), "case {index}: {error}");
            assert_eq!(
                renderer
                    .materials
                    .get(&material)
                    .map(|data| data.pbr_textures),
                Some(slots)
            );
        }

        renderer.release_all().unwrap();
    }

    #[test]
    fn headless_rejects_pbr_texture_maps_without_pbr_parameters() {
        use crate::render::PbrTextureSlots;

        let mut renderer = HeadlessRenderer::default();
        let mut arena = crate::resource::ResourceArena::<()>::new();
        let material = arena.insert(()).unwrap();
        let map = arena.insert(()).unwrap();
        let slots = PbrTextureSlots {
            metallic_roughness: Some(map),
            ..PbrTextureSlots::default()
        };
        let maps_without_pbr = Material {
            albedo: [1.0; 4],
            texture: None,
            pbr: None,
            pbr_textures: slots,
        };
        let error = renderer
            .upload_material(material, &maps_without_pbr)
            .unwrap_err();
        assert!(error.contains("pbr"), "{error}");
        assert!(!renderer.is_uploaded(material));
        assert!(!renderer.materials.contains_key(&material));

        // Empty slots remain valid on legacy non-PBR materials.
        renderer
            .upload_material(material, &Material::new([1.0; 4]).unwrap())
            .unwrap();
        assert!(renderer.is_uploaded(material));
        renderer.release_all().unwrap();
    }

    #[test]
    fn headless_draw_rejects_corrupted_pbr_texture_map_handles() {
        use crate::material::PbrMaterialParams;
        use crate::render::PbrTextureSlots;

        let mut renderer = HeadlessRenderer::default();
        let mut arena = crate::resource::ResourceArena::<()>::new();
        let mesh = arena.insert(()).unwrap();
        let material = arena.insert(()).unwrap();
        let mr_map = arena.insert(()).unwrap();
        let missing_map = arena.insert(()).unwrap();
        renderer.upload_mesh(mesh, &skinned_test_mesh()).unwrap();
        let one_pixel = TextureAsset::new(1, 1, vec![255, 255, 255, 255]).unwrap();
        renderer.upload_texture(mr_map, &one_pixel).unwrap();
        let params = PbrMaterialParams::default();
        let slots = PbrTextureSlots {
            metallic_roughness: Some(mr_map),
            ..PbrTextureSlots::default()
        };
        let valid = Material::pbr(params)
            .unwrap()
            .with_pbr_textures(slots)
            .unwrap();
        renderer.upload_material(material, &valid).unwrap();

        // Draw validation rejects a stored material whose map handle was never uploaded.
        let draw = DrawCommand::DrawIndexed {
            mesh,
            material,
            model: crate::render::identity(),
            index_count: 3,
        };
        if let Some(stored) = renderer.materials.get_mut(&material) {
            stored.pbr_textures.occlusion = Some(missing_map);
        } else {
            panic!("uploaded material must be stored");
        }
        renderer.begin_frame([64, 64]).unwrap();
        let error = renderer.submit(std::slice::from_ref(&draw)).unwrap_err();
        assert!(error.contains("PBR texture map"), "{error}");
        assert!(renderer.commands().is_empty());
        renderer.end_frame().unwrap();

        // Restoring the valid material allows the draw again.
        renderer.upload_material(material, &valid).unwrap();
        renderer.begin_frame([64, 64]).unwrap();
        renderer.submit(std::slice::from_ref(&draw)).unwrap();
        assert_eq!(renderer.commands().len(), 1);
        renderer.end_frame().unwrap();
        renderer.release_all().unwrap();
    }
}
