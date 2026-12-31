//! Canonical skinned characters (Knight and Kitten) loaded from native assets.
//!
//! FBX is an offline import boundary only: the CLI converts FBX into the
//! internal native asset (`.native.json` or `.native.3pak` with a `native.json`
//! blob). The runtime demo never parses FBX; it reads the native asset through
//! [`NativeAsset`], converts mesh/skeleton/skin with
//! `to_mesh`/`to_skeleton`/`to_skin_instance_for_mesh` and samples the native
//! animation clips `Idle`/`Walk` directly.
//!
//! The native files under `examples/3d/` are optional (untracked in the
//! repository). Each character is loaded independently at startup into the
//! existing [`ResourceArena`]: missing/corrupt assets fall back to the
//! procedural placeholder meshes without failing the scene. No heap
//! allocations happen in the per-frame animation path.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use threetone::animation::{AnimationClip, LoopMode, Track};
use threetone::assets::{MeshAsset, TextureAsset, Vertex3};
use threetone::ga::Motor;
use threetone::image::load_image;
use threetone::native_asset::NativeAsset;
use threetone::pack::PackReader;
use threetone::render::{Mat4, Material, Renderer};
use threetone::resource::{ResourceArena, ResourceHandle};
use threetone::skeleton::{Pose, SkeletonAsset};
use threetone::skinning::{SkinInstance, SkinWeights};

/// Slot index of the Knight (host).
pub const CHARACTER_KNIGHT: usize = 0;
/// Slot index of the Kitten (guest).
pub const CHARACTER_KITTEN: usize = 1;
/// Number of playable characters rendered from the shared character set.
pub const CHARACTER_COUNT: usize = 2;

/// Canonical native height of the Knight model in metres (used for validation/tests).
pub const KNIGHT_HEIGHT_METERS: f32 = 2.0;
/// Canonical native height of the Kitten model in metres (knee-high to the Knight).
pub const KITTEN_HEIGHT_METERS: f32 = 0.50;

/// Lower bound that protects against corrupt native transforms producing empty rigs.
const MIN_HEIGHT_METERS: f32 = 0.05;
/// Upper bound that protects against corrupt native transforms producing huge rigs.
const MAX_HEIGHT_METERS: f32 = 5.0;

/// Horizontal speed (m/s) above which a remote snapshot is considered walking.
pub const WALK_SPEED_THRESHOLD: f32 = 0.35;
/// How long the walk clip keeps playing after the last detected movement (seconds).
pub const WALK_HOLD_SECONDS: f32 = 0.18;
/// Maximum plausible player speed used to ignore snapshot teleports (m/s).
const MAX_PLAUSIBLE_SPEED: f32 = 20.0;

/// Preferred asset pairs for the Knight: (native asset, albedo) relative to the crate root.
/// The packed `.native.3pak` is preferred; `.native.json` is the readable equivalent.
pub const KNIGHT_ASSET_PAIRS: [(&str, &str); 4] = [
    (
        "examples/3d/knight_rigged.native.3pak",
        "examples/3d/knight_albedo.png",
    ),
    (
        "examples/3d/knight_rigged.native.json",
        "examples/3d/knight_albedo.png",
    ),
    (
        "3tone/examples/3d/knight_rigged.native.3pak",
        "3tone/examples/3d/knight_albedo.png",
    ),
    (
        "3tone/examples/3d/knight_rigged.native.json",
        "3tone/examples/3d/knight_albedo.png",
    ),
];

/// Preferred asset pairs for the Kitten. The fur-textured albedo matching the
/// `KittenMesh` UV atlas is preferred; the non-fur atlas is only a fallback.
pub const KITTEN_ASSET_PAIRS: [(&str, &str); 8] = [
    (
        "examples/3d/kitten_rigged.native.3pak",
        "examples/3d/kitten_albedo_fur.png",
    ),
    (
        "examples/3d/kitten_rigged.native.json",
        "examples/3d/kitten_albedo_fur.png",
    ),
    (
        "3tone/examples/3d/kitten_rigged.native.3pak",
        "3tone/examples/3d/kitten_albedo_fur.png",
    ),
    (
        "3tone/examples/3d/kitten_rigged.native.json",
        "3tone/examples/3d/kitten_albedo_fur.png",
    ),
    (
        "examples/3d/kitten_rigged.native.3pak",
        "examples/3d/kitten_albedo.png",
    ),
    (
        "examples/3d/kitten_rigged.native.json",
        "examples/3d/kitten_albedo.png",
    ),
    (
        "3tone/examples/3d/kitten_rigged.native.3pak",
        "3tone/examples/3d/kitten_albedo.png",
    ),
    (
        "3tone/examples/3d/kitten_rigged.native.json",
        "3tone/examples/3d/kitten_albedo.png",
    ),
];

struct CharacterSpec {
    label: &'static str,
    pairs: &'static [(&'static str, &'static str)],
    /// Expected canonical height in metres (validation/logs/tests; never rescales).
    expected_height: f32,
    /// Whether the main first-person pass draws a headless body-only subset.
    fp_body: bool,
}

const KNIGHT_SPEC: CharacterSpec = CharacterSpec {
    label: "рыцарь",
    pairs: &KNIGHT_ASSET_PAIRS,
    expected_height: KNIGHT_HEIGHT_METERS,
    fp_body: true,
};

const KITTEN_SPEC: CharacterSpec = CharacterSpec {
    label: "котёнок",
    pairs: &KITTEN_ASSET_PAIRS,
    expected_height: KITTEN_HEIGHT_METERS,
    fp_body: false,
};

/// Triangles whose average skin weight on head/helmet/visor joints exceeds this
/// threshold belong to the removed first-person head/helmet subset.
const FP_BODY_HEAD_WEIGHT_THRESHOLD: f32 = 0.5;
/// Number of segments around the generated first-person collar cap.
const FP_COLLAR_CAP_SEGMENTS: usize = 16;
/// Fixed UV sample in a uniform steel patch of the Knight albedo atlas
/// (variance verified 0 across a 7x7 px neighbourhood; no emblem/pattern).
const FP_COLLAR_CAP_UV: [f32; 2] = [0.1641, 0.0547];

/// Animation clip selected for a character.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TakeKind {
    Idle,
    Walk,
}

/// One validated native animation clip mapped onto the rig skeleton.
struct CharacterClip {
    clip: AnimationClip,
    loop_mode: LoopMode,
    /// Whether every skeleton joint has a motor track (no rest reset needed).
    full_pose: bool,
}

impl CharacterClip {
    fn name(&self) -> &str {
        self.clip.name()
    }

    fn duration_seconds(&self) -> f64 {
        self.clip.duration()
    }
}

struct CharacterTakes {
    idle: CharacterClip,
    walk: CharacterClip,
}

impl CharacterTakes {
    fn get(&self, kind: TakeKind) -> &CharacterClip {
        match kind {
            TakeKind::Idle => &self.idle,
            TakeKind::Walk => &self.walk,
        }
    }
}

/// GPU resource handles for one loaded character.
#[derive(Clone, Copy)]
pub struct CharacterHandles {
    pub mesh: ResourceHandle,
    pub texture: ResourceHandle,
    pub material: ResourceHandle,
    pub palette: ResourceHandle,
}

/// Mutable pose and skinning state for one character.
pub struct CharacterRig {
    pose: Pose,
    skin: SkinInstance,
}

impl CharacterRig {
    fn new(pose: Pose, skin: SkinInstance) -> Self {
        Self { pose, skin }
    }

    /// Borrow the current joint palette.
    #[must_use]
    pub fn palette(&self) -> &[Motor] {
        self.skin.palette()
    }
}

/// One loaded, validated skinned character asset.
pub struct CharacterAsset {
    pub mesh: MeshAsset,
    pub weights: Vec<SkinWeights>,
    pub skeleton: SkeletonAsset,
    pub albedo: TextureAsset,
    pub handles: CharacterHandles,
    pub material: Material,
    pub rig: CharacterRig,
    takes: CharacterTakes,
    /// `mesh_bind_motor` matrix (mesh-local skinned -> character local, Y-up).
    bind_matrix: Mat4,
    /// Vertical shift applied to the actor origin so bind feet rest on `y = 0`.
    ground_offset: f32,
    /// Native bind height in metres (native asset is used as-is, no rescale).
    height: f32,
    /// Number of body-only indices placed at the front of `mesh.indices` for
    /// the local Knight's first-person main pass (head/helmet/visor omitted,
    /// neck/torso/arms/legs plus collar cap kept).
    fp_index_count: u32,
    /// Joints covered by both Idle and Walk clips (diagnostics/tests).
    animated_joints: usize,
}

impl CharacterAsset {
    /// Sample `kind` at `time` seconds (looped by the clip's native loop mode)
    /// and refresh the joint palette.
    pub fn animate(&mut self, kind: TakeKind, time: f32) -> Result<(), String> {
        if !time.is_finite() {
            return Err("некорректное время анимации персонажа".to_string());
        }
        let take = self.takes.get(kind);
        if !take.full_pose {
            self.rig
                .pose
                .reset_to_rest(&self.skeleton)
                .map_err(|error| format!("сброс позы персонажа: {error}"))?;
        }
        take.clip
            .sample_pose_stateless(
                f64::from(time.max(0.0)),
                take.loop_mode,
                &mut self.rig.pose,
                &self.skeleton,
            )
            .map_err(|error| format!("сэмплирование клипа «{}»: {error}", take.name()))?;
        self.rig
            .pose
            .update_world(&self.skeleton)
            .map_err(|error| format!("мировые позы персонажа: {error}"))?;
        self.rig
            .skin
            .update_palette(&self.skeleton, &self.rig.pose)
            .map_err(|error| format!("палитра скиннинга персонажа: {error}"))?;
        Ok(())
    }

    /// Model matrix: actor translation/yaw/pitch * native mesh bind motor.
    ///
    /// `position` is the player's feet position (`y` is the floor height); the
    /// bind-pose ground offset keeps the feet on that plane. The native model
    /// is rendered at its imported scale (Knight ≈ 2.0 m, Kitten ≈ 0.50 m).
    pub fn model_matrix(&self, position: [f32; 3], yaw: f32, pitch: f32) -> Result<Mat4, String> {
        if !position.iter().all(|value| value.is_finite()) || !yaw.is_finite() || !pitch.is_finite()
        {
            return Err("некорректная поза модели персонажа".to_string());
        }
        let actor = crate::gfx::motor_pose(
            [position[0], position[1] + self.ground_offset, position[2]],
            yaw,
            pitch,
        )?;
        let actor_matrix = actor.to_matrix().map_err(|error| error.to_string())?;
        Ok(mat4_mul(&actor_matrix, &self.bind_matrix))
    }

    /// Native bind height in metres.
    #[must_use]
    pub const fn height(&self) -> f32 {
        self.height
    }

    /// Number of skeleton joints driven by both native clips.
    #[must_use]
    pub const fn animated_joints(&self) -> usize {
        self.animated_joints
    }

    /// Display name of a clip (for logs/tests).
    #[must_use]
    pub fn take_name(&self, kind: TakeKind) -> &str {
        self.takes.get(kind).name()
    }

    /// Duration of a clip in seconds (for logs/tests).
    #[must_use]
    pub fn take_duration(&self, kind: TakeKind) -> f64 {
        self.takes.get(kind).duration_seconds()
    }

    /// Index count for the headless first-person body subset (body triangles first).
    #[must_use]
    pub const fn fp_index_count(&self) -> u32 {
        self.fp_index_count
    }

    /// Full index count (reflection pass, third-person and remote characters).
    pub fn full_index_count(&self) -> Result<u32, String> {
        u32::try_from(self.mesh.indices.len())
            .map_err(|_| "число индексов меша персонажа превышает u32".to_string())
    }
}

/// Column-major 4x4 multiplication: `a * b`.
fn mat4_mul(a: &Mat4, b: &Mat4) -> Mat4 {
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

fn insert_handle(arena: &mut ResourceArena<()>) -> Result<ResourceHandle, String> {
    arena.insert(()).map_err(|error| error.to_string())
}

fn flip_texture_vertical(texture: &TextureAsset, context: &str) -> Result<TextureAsset, String> {
    let width = texture.width as usize;
    let height = texture.height as usize;
    let row_bytes = width
        .checked_mul(4)
        .ok_or_else(|| format!("{context}: переполнение ширины текстуры"))?;
    let expected = row_bytes
        .checked_mul(height)
        .ok_or_else(|| format!("{context}: переполнение размера текстуры"))?;
    if texture.rgba8.len() != expected {
        return Err(format!("{context}: некорректный размер пикселей текстуры"));
    }
    let mut flipped = vec![0_u8; expected];
    for y in 0..height {
        let source_start = y * row_bytes;
        let target_start = (height - 1 - y) * row_bytes;
        flipped[target_start..target_start + row_bytes]
            .copy_from_slice(&texture.rgba8[source_start..source_start + row_bytes]);
    }
    TextureAsset::new(texture.width, texture.height, flipped)
        .map_err(|error| format!("{context}: {error}"))
}

fn find_asset_pair(spec: &CharacterSpec) -> Option<(PathBuf, PathBuf)> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    for (asset_relative, albedo_relative) in spec.pairs {
        let asset = manifest.join(asset_relative);
        let albedo = manifest.join(albedo_relative);
        if asset.is_file() && albedo.is_file() {
            return Some((asset, albedo));
        }
    }
    None
}

/// Parse native JSON text through the engine's strict validator.
///
/// Unit tests construct `SceneResources` several times in one process; the
/// debug-build strict JSON parser takes tens of seconds for the multi-megabyte
/// character assets, so tests parse each file once and clone the validated
/// native asset. Production loads each character exactly once.
#[cfg(test)]
fn parse_native_text(path: &Path, text: &str) -> Result<NativeAsset, String> {
    use std::collections::BTreeMap;
    use std::sync::{Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<BTreeMap<PathBuf, NativeAsset>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(BTreeMap::new()));
    let mut guard = cache
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(asset) = guard.get(path) {
        return Ok(asset.clone());
    }
    let asset =
        NativeAsset::from_json_str(text).map_err(|error| format!("native-ассет: {error}"))?;
    guard.insert(path.to_path_buf(), asset.clone());
    Ok(asset)
}

#[cfg(not(test))]
fn parse_native_text(_path: &Path, text: &str) -> Result<NativeAsset, String> {
    NativeAsset::from_json_str(text).map_err(|error| format!("native-ассет: {error}"))
}

/// Load and validate a native asset from `.native.json` or `.native.3pak`.
///
/// `.3pak` packs must contain the UTF-8 `native.json` blob written by the
/// offline `import-fbx` CLI. FBX is never parsed at runtime.
fn load_native_asset(path: &Path) -> Result<NativeAsset, String> {
    let extension = path
        .extension()
        .and_then(|value| value.to_str())
        .map(str::to_ascii_lowercase);
    match extension.as_deref() {
        Some("3pak") => {
            let reader = PackReader::load_from_file(path).map_err(|error| {
                format!("не удалось прочитать 3PAK {}: {error}", path.display())
            })?;
            let bytes = reader.read_blob("native.json").map_err(|error| {
                format!(
                    "3PAK {} не содержит blob native.json: {error}",
                    path.display()
                )
            })?;
            let text = std::str::from_utf8(bytes).map_err(|error| {
                format!(
                    "blob native.json в {} не является UTF-8: {error}",
                    path.display()
                )
            })?;
            parse_native_text(path, text)
        }
        Some("json") => {
            let text = fs::read_to_string(path)
                .map_err(|error| format!("не удалось прочитать {}: {error}", path.display()))?;
            parse_native_text(path, &text)
        }
        _ => Err(format!(
            "неподдерживаемый формат native-ассета {} (ожидается .native.json или .native.3pak)",
            path.display()
        )),
    }
}

fn take_label_matches(name: &str, needle: &str) -> bool {
    let label = name
        .rsplit('|')
        .next()
        .unwrap_or(name)
        .trim()
        .to_ascii_lowercase();
    label.contains(needle)
}

fn find_animation_index(native: &NativeAsset, kind: TakeKind) -> Option<usize> {
    let needle = match kind {
        TakeKind::Idle => "idle",
        TakeKind::Walk => "walk",
    };
    native.animations.iter().position(|animation| {
        take_label_matches(animation.clip.name(), needle)
            || take_label_matches(&animation.id, needle)
    })
}

fn clip_joint_coverage(clip: &AnimationClip, skeleton_len: usize) -> Result<usize, String> {
    let mut covered = vec![false; skeleton_len];
    for track in clip.tracks() {
        if let Track::Motor { joint, .. } = track {
            let index = usize::from(*joint);
            if index >= skeleton_len {
                return Err(format!(
                    "клип «{}» ссылается на сустав {joint} вне скелета из {skeleton_len}",
                    clip.name()
                ));
            }
            covered[index] = true;
        }
    }
    Ok(covered.iter().filter(|value| **value).count())
}

fn load_clip(
    native: &NativeAsset,
    index: usize,
    skeleton: &SkeletonAsset,
) -> Result<(CharacterClip, usize), String> {
    let animation = native
        .animations
        .get(index)
        .ok_or_else(|| format!("анимация native-ассета с индексом {index} отсутствует"))?;
    let clip = native
        .to_animation(index)
        .map_err(|error| format!("анимация «{}»: {error}", animation.clip.name()))?;
    if !clip.duration().is_finite() || clip.duration() <= 0.0 {
        return Err(format!(
            "клип «{}» имеет некорректную длительность {}",
            clip.name(),
            clip.duration()
        ));
    }
    clip.validate_skeleton(skeleton)
        .map_err(|error| format!("клип «{}» не соответствует скелету: {error}", clip.name()))?;
    let coverage = clip_joint_coverage(&clip, skeleton.len())?;
    if coverage == 0 {
        return Err(format!(
            "клип «{}» не содержит треков суставов",
            clip.name()
        ));
    }
    let full_pose = coverage == skeleton.len();
    Ok((
        CharacterClip {
            clip,
            loop_mode: animation.loop_mode,
            full_pose,
        },
        coverage,
    ))
}

fn load_takes(
    native: &NativeAsset,
    skeleton: &SkeletonAsset,
) -> Result<(CharacterTakes, usize), String> {
    let idle_index = find_animation_index(native, TakeKind::Idle)
        .ok_or_else(|| "в native-ассете нет анимации Idle".to_string())?;
    let walk_index = find_animation_index(native, TakeKind::Walk)
        .ok_or_else(|| "в native-ассете нет анимации Walk".to_string())?;
    if idle_index == walk_index {
        return Err("Idle и Walk указывают на один и тот же клип".to_string());
    }
    let (idle, idle_coverage) = load_clip(native, idle_index, skeleton)?;
    let (walk, walk_coverage) = load_clip(native, walk_index, skeleton)?;
    Ok((
        CharacterTakes { idle, walk },
        idle_coverage.min(walk_coverage),
    ))
}

fn bind_bounds(mesh: &MeshAsset, motor: &Motor) -> Result<([f32; 3], [f32; 3]), String> {
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for vertex in &mesh.vertices {
        let point = motor
            .apply_point(vertex.position)
            .map_err(|error| format!("bind-позиция вершины: {error}"))?;
        if !point.iter().all(|value| value.is_finite()) {
            return Err("неконечная bind-позиция вершины".to_string());
        }
        for axis in 0..3 {
            min[axis] = min[axis].min(point[axis]);
            max[axis] = max[axis].max(point[axis]);
        }
    }
    if !min.iter().chain(max.iter()).all(|value| value.is_finite()) {
        return Err("меш не содержит корректных вершин".to_string());
    }
    Ok((min, max))
}

/// Recover the mesh bind transform for a native asset (mesh-local -> Y-up).
///
/// `NativeAsset` stores mesh-local vertices and skeleton bind transforms but
/// does not serialize `FbxRig::mesh_bind_motor` separately. For the canonical
/// armature the non-deforming root joint's bind transform is `mesh_global^-1`,
/// so its inverse is the mesh bind transform. If that candidate does not put
/// the tallest mesh extent along +Y, the canonical Z-up -> Y-up rotation is
/// used instead.
fn native_bind_motor(
    skeleton: &SkeletonAsset,
    mesh: &MeshAsset,
) -> Result<(Motor, [f32; 3], [f32; 3]), String> {
    let root = skeleton
        .joint(0)
        .ok_or_else(|| "скелет не содержит корневого сустава".to_string())?;
    let root_inverse = root
        .bind_world
        .inverse()
        .map_err(|error| format!("корневой bind-мотор: {error}"))?;
    let z_up_fix = Motor::rotation([1.0, 0.0, 0.0], -std::f32::consts::FRAC_PI_2)
        .map_err(|error| format!("поворот Z-up -> Y-up: {error}"))?;
    for candidate in [root_inverse, z_up_fix] {
        let (min, max) = bind_bounds(mesh, &candidate)?;
        let extents = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
        let upright = extents
            .iter()
            .all(|value| value.is_finite() && *value > 0.0)
            && extents[1] > extents[0]
            && extents[1] > extents[2];
        if upright {
            return Ok((candidate, min, max));
        }
    }
    Err("не удалось сориентировать native-меш персонажа по оси +Y".to_string())
}

/// Move head/helmet/visor triangles to the end of the index buffer, append a
/// collar cap sealing the open neck seam, and return the number of first-person
/// body indices at the front (original body + cap; head follows).
///
/// The vertex buffer and skin weights are shared, so the same uploaded skinned
/// mesh handle serves the full reflection/third-person draw and the reduced
/// first-person body draw (which submits `fp_index_count`).
fn split_first_person_body_indices(
    mesh: &mut MeshAsset,
    weights: &mut Vec<SkinWeights>,
    skeleton: &SkeletonAsset,
    bind_motor: &Motor,
) -> Result<u32, String> {
    if mesh.indices.len() % 3 != 0 || mesh.indices.is_empty() {
        return Err("индексы меша должны быть кратны 3 и не пусты".to_string());
    }
    if weights.len() != mesh.vertices.len() {
        return Err("число весов не совпадает с числом вершин".to_string());
    }
    // Hide only head/helmet/visor geometry from the FP body so the camera inside
    // the head does not see inside faces. Keep neck/torso/shoulders/arms/legs visible.
    let mut excluded = vec![false; skeleton.len()];
    for (index, joint) in skeleton.joints().iter().enumerate() {
        let name = joint.name.as_str();
        let is_head = name == "head" || name == "helmet" || name == "visor";
        let is_helmet_socket =
            name.starts_with("socket_helmet") || name.starts_with("socket_visor");
        let parent_excluded = joint
            .parent
            .is_some_and(|parent| excluded.get(usize::from(parent)).copied().unwrap_or(false));
        if is_head || is_helmet_socket || parent_excluded {
            excluded[index] = true;
        }
    }
    if !excluded.iter().any(|value| *value) {
        return Ok(0);
    }
    let mut head_weight = Vec::with_capacity(weights.len());
    for entry in weights.iter() {
        let mut sum = 0.0_f32;
        for (&joint, &weight) in entry.joints.iter().zip(entry.weights.iter()) {
            if weight > 0.0 && excluded.get(usize::from(joint)).copied().unwrap_or(false) {
                sum += weight;
            }
        }
        head_weight.push(sum);
    }
    let mut body = Vec::with_capacity(mesh.indices.len());
    let mut head = Vec::new();
    let mut edge_sides: BTreeMap<(u32, u32), (bool, bool)> = BTreeMap::new();
    for triangle in mesh.indices.chunks_exact(3) {
        let mut sum = 0.0_f32;
        let mut valid = true;
        for &index in triangle {
            let slot = usize::try_from(index)
                .ok()
                .and_then(|index| head_weight.get(index))
                .copied();
            if let Some(value) = slot {
                sum += value;
            } else {
                valid = false;
                break;
            }
        }
        if !valid {
            return Err("индекс треугольника выходит за пределы вершин".to_string());
        }
        let is_head = sum / 3.0 > FP_BODY_HEAD_WEIGHT_THRESHOLD;
        for edge in 0..3 {
            let a = triangle[edge];
            let b = triangle[(edge + 1) % 3];
            let key = if a < b { (a, b) } else { (b, a) };
            let sides = edge_sides.entry(key).or_insert((false, false));
            if is_head {
                sides.1 = true;
            } else {
                sides.0 = true;
            }
        }
        if is_head {
            head.extend_from_slice(triangle);
        } else {
            body.extend_from_slice(triangle);
        }
    }
    if body.is_empty() {
        return Err("FP-разбиение не оставило треугольников тела".to_string());
    }
    // Seal the open neck seam with a small armor-colored cap generated into the
    // FP body subset. Without it the camera looking down sees the hollow inner
    // surfaces of the shoulders/chest through the removed head opening.
    let mut seam = BTreeSet::new();
    for (&(a, b), &(has_body, has_head)) in &edge_sides {
        if has_body && has_head {
            seam.insert(a);
            seam.insert(b);
        }
    }
    if !seam.is_empty() {
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        let mut joint_weights = vec![0.0_f64; skeleton.len()];
        for &vertex_index in &seam {
            let vertex = mesh
                .vertices
                .get(vertex_index as usize)
                .ok_or_else(|| "вершина шва вне меша".to_string())?;
            let local = bind_motor
                .apply_point(vertex.position)
                .map_err(|error| format!("шов FP-тела: {error}"))?;
            for axis in 0..3 {
                min[axis] = min[axis].min(local[axis]);
                max[axis] = max[axis].max(local[axis]);
            }
            if let Some(entry) = weights.get(vertex_index as usize) {
                for (&joint, &weight) in entry.joints.iter().zip(entry.weights.iter()) {
                    if !excluded.get(usize::from(joint)).copied().unwrap_or(false) {
                        if let Some(slot) = joint_weights.get_mut(usize::from(joint)) {
                            *slot += f64::from(weight.max(0.0));
                        }
                    }
                }
            }
        }
        let finite_bounds = min.iter().chain(max.iter()).all(|value| value.is_finite());
        if finite_bounds && min[1] <= max[1] {
            let uv = FP_COLLAR_CAP_UV;
            let center_x = (min[0] + max[0]) * 0.5;
            let center_z = (min[2] + max[2]) * 0.5;
            let radius_x = ((max[0] - min[0]) * 0.5).max(0.01) + 0.008;
            let radius_z = ((max[2] - min[2]) * 0.5).max(0.01) + 0.008;
            let plane_y = min[1] + (max[1] - min[1]) * 0.20;
            let joint_index = joint_weights
                .iter()
                .enumerate()
                .filter(|(index, weight)| **weight > 1.0e-6 && !excluded[*index])
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(index, _)| index);
            let joint = u16::try_from(joint_index)
                .map_err(|_| "сустав FP-воротника не помещается в u16".to_string())?;
            let inverse = bind_motor
                .inverse()
                .map_err(|error| format!("FP-воротник: {error}"))?;
            let base = u32::try_from(mesh.vertices.len())
                .map_err(|_| "вершин FP-воротника слишком много".to_string())?;
            let added = 1 + FP_COLLAR_CAP_SEGMENTS;
            if base
                .checked_add(u32::try_from(added).map_err(|_| "FP-воротник: размер".to_string())?)
                .is_none()
            {
                return Err("FP-воротник: переполнение индексов".to_string());
            }
            let mut normals = mesh.normals().map(<[[f32; 3]]>::to_vec);
            if let Some(list) = &normals {
                if list.len() != mesh.vertices.len() {
                    return Err("FP-воротник: несовпадение числа нормалей".to_string());
                }
            }
            let normal_local = inverse
                .transform_direction([0.0, 1.0, 0.0])
                .map_err(|error| format!("FP-воротник: {error}"))?;
            let normal_len = (normal_local[0] * normal_local[0]
                + normal_local[1] * normal_local[1]
                + normal_local[2] * normal_local[2])
                .sqrt();
            if !normal_len.is_finite() || normal_len <= f32::EPSILON {
                return Err("FP-воротник: вырожденная нормаль".to_string());
            }
            let normal_mesh = [
                normal_local[0] / normal_len,
                normal_local[1] / normal_len,
                normal_local[2] / normal_len,
            ];
            let mut local_points = Vec::with_capacity(added);
            local_points.push([center_x, plane_y, center_z]);
            for segment in 0..FP_COLLAR_CAP_SEGMENTS {
                let angle = std::f32::consts::TAU * segment as f32 / FP_COLLAR_CAP_SEGMENTS as f32;
                local_points.push([
                    center_x + radius_x * angle.cos(),
                    plane_y,
                    center_z + radius_z * angle.sin(),
                ]);
            }
            for local in local_points {
                if !local.iter().all(|value| value.is_finite()) {
                    return Err("FP-воротник: неконечная вершина".to_string());
                }
                let position = inverse
                    .apply_point(local)
                    .map_err(|error| format!("FP-воротник: {error}"))?;
                if !position.iter().all(|value| value.is_finite()) {
                    return Err("FP-воротник: неконечная вершина меша".to_string());
                }
                mesh.vertices.push(Vertex3::new(position, uv));
                weights.push(SkinWeights::rigid(joint));
                if let Some(list) = &mut normals {
                    list.push(normal_mesh);
                }
            }
            let center = base;
            let mut cap = Vec::with_capacity(FP_COLLAR_CAP_SEGMENTS * 3);
            for segment in 0..FP_COLLAR_CAP_SEGMENTS {
                let next = (segment + 1) % FP_COLLAR_CAP_SEGMENTS;
                let a = base
                    + 1
                    + u32::try_from(next).map_err(|_| "FP-воротник: индекс".to_string())?;
                let b = base
                    + 1
                    + u32::try_from(segment).map_err(|_| "FP-воротник: индекс".to_string())?;
                cap.extend_from_slice(&[center, a, b]);
            }
            if let Some(list) = normals {
                let base_mesh = mesh.clone();
                *mesh = base_mesh
                    .with_normals(list)
                    .map_err(|error| format!("FP-воротник: {error}"))?;
            }
            body.extend_from_slice(&cap);
        }
    }
    let body_count = u32::try_from(body.len())
        .map_err(|_| "число индексов FP-тела не помещается в u32".to_string())?;
    let mut reordered = Vec::with_capacity(
        mesh.indices
            .len()
            .saturating_add((body_count as usize).saturating_sub(mesh.indices.len())),
    );
    reordered.extend_from_slice(&body);
    reordered.extend_from_slice(&head);
    mesh.indices = reordered;
    Ok(body_count)
}
fn load_character_from_paths(
    spec: &CharacterSpec,
    native_path: &Path,
    albedo_path: &Path,
    arena: &mut ResourceArena<()>,
) -> Result<CharacterAsset, String> {
    let mut native = load_native_asset(native_path)?;
    let mut mesh = native.to_mesh().map_err(|error| {
        format!(
            "не удалось получить меш из {}: {error}",
            native_path.display()
        )
    })?;
    if mesh.normals().is_none() {
        return Err("native-меш не содержит нормалей, необходимых для lit-скиннинга".to_string());
    }
    if mesh.vertices.is_empty() || mesh.indices.is_empty() {
        return Err("native-меш пуст".to_string());
    }
    let skeleton = native.to_skeleton().map_err(|error| {
        format!(
            "не удалось получить скелет из {}: {error}",
            native_path.display()
        )
    })?;
    let skin_instance = {
        let skin_section = native
            .skin
            .as_ref()
            .ok_or_else(|| "native-ассет не содержит секцию skin".to_string())?;
        skin_section
            .to_skin_instance_for_mesh(&mesh, &skeleton)
            .map_err(|error| format!("скиннинг native-ассета: {error}"))?
    };
    let mut weights = native
        .skin
        .take()
        .map(|skin| skin.weights)
        .ok_or_else(|| "native-ассет не содержит весов скиннинга".to_string())?;
    if weights.len() != mesh.vertices.len() {
        return Err("число весов скиннинга не совпадает с числом вершин".to_string());
    }
    let albedo = load_image(albedo_path).map_err(|error| {
        format!(
            "не удалось загрузить альбедо {}: {error}",
            albedo_path.display()
        )
    })?;
    if albedo.width == 0 || albedo.height == 0 {
        return Err("альбедо имеет нулевой размер".to_string());
    }
    // Blender/FBX UV origin is bottom-left; the PNG stores rows top-down and
    // the GL upload maps row 0 to the bottom, so flip rows to align the base
    // color atlas with the mesh UVs.
    let albedo = flip_texture_vertical(&albedo, "альбедо персонажа")?;
    let (takes, animated_joints) = load_takes(&native, &skeleton)?;
    let full_index_count = u32::try_from(mesh.indices.len())
        .map_err(|_| "число индексов меша персонажа превышает u32".to_string())?;
    let (bind_motor, min, max) = native_bind_motor(&skeleton, &mesh)?;
    let fp_index_count = if spec.fp_body {
        let body =
            split_first_person_body_indices(&mut mesh, &mut weights, &skeleton, &bind_motor)?;
        if body == 0 {
            return Err("FP-разбиение не нашло головных суставов".to_string());
        }
        body
    } else {
        full_index_count
    };
    let height = max[1] - min[1];
    if !height.is_finite() || !(MIN_HEIGHT_METERS..=MAX_HEIGHT_METERS).contains(&height) {
        return Err(format!(
            "некорректный рост bind-позы {height:.3} м (нужно {MIN_HEIGHT_METERS}..={MAX_HEIGHT_METERS})"
        ));
    }
    // The native asset is used at its imported scale; only the bind-pose floor
    // offset is applied so the feet rest on the player's ground height.
    let ground_offset = -min[1];
    let bind_matrix = bind_motor
        .to_matrix()
        .map_err(|error| format!("bind-мотор персонажа: {error}"))?;
    let mut rig_state = CharacterRig::new(Pose::new(&skeleton), skin_instance);
    rig_state
        .skin
        .update_palette(&skeleton, &rig_state.pose)
        .map_err(|error| format!("начальная палитра скелета: {error}"))?;

    let handles = CharacterHandles {
        mesh: insert_handle(arena)?,
        texture: insert_handle(arena)?,
        material: insert_handle(arena)?,
        palette: insert_handle(arena)?,
    };
    let material = Material::with_texture([1.0, 1.0, 1.0, 1.0], handles.texture)
        .map_err(|error| format!("материал персонажа: {error}"))?;

    Ok(CharacterAsset {
        mesh,
        weights,
        skeleton,
        albedo,
        handles,
        material,
        rig: rig_state,
        takes,
        bind_matrix,
        ground_offset,
        height,
        fp_index_count,
        animated_joints,
    })
}

fn load_character(spec: &CharacterSpec, arena: &mut ResourceArena<()>) -> Option<CharacterAsset> {
    let Some((native_path, albedo_path)) = find_asset_pair(spec) else {
        eprintln!(
            "lan_demo: {}: native-ассеты не найдены; используется процедурный placeholder",
            spec.label
        );
        return None;
    };
    eprintln!(
        "lan_demo: загрузка {} из {} (альбедо {})",
        spec.label,
        native_path.display(),
        albedo_path.display()
    );
    match load_character_from_paths(spec, &native_path, &albedo_path, arena) {
        Ok(asset) => {
            eprintln!(
                "lan_demo: {} загружен: native-модель {:.2} м (ожидается ~{:.2} м), костей {}, вершин {}, индексов {}/{}, суставов с анимацией {}, клипы «{}» ({:.2} с) / «{}» ({:.2} с)",
                spec.label,
                asset.height(),
                spec.expected_height,
                asset.skeleton.len(),
                asset.mesh.vertices.len(),
                asset.fp_index_count(),
                asset.mesh.indices.len(),
                asset.animated_joints(),
                asset.take_name(TakeKind::Idle),
                asset.take_duration(TakeKind::Idle),
                asset.take_name(TakeKind::Walk),
                asset.take_duration(TakeKind::Walk),
            );
            Some(asset)
        }
        Err(error) => {
            eprintln!(
                "lan_demo: {}: не удалось загрузить native-модель ({error}); используется процедурный placeholder",
                spec.label
            );
            None
        }
    }
}

/// Whether a loaded character should be animated with the Walk clip.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CharacterMotion {
    /// Per-slot moving flag (index 0 Knight, 1 Kitten).
    pub moving: [bool; CHARACTER_COUNT],
}

/// Hysteresis tracker turning snapshot/input activity into Idle/Walk flags.
pub struct CharacterMotionTracker {
    last_positions: [[f32; 3]; CHARACTER_COUNT],
    initialised: [bool; CHARACTER_COUNT],
    walk_hold: [f32; CHARACTER_COUNT],
}

impl CharacterMotionTracker {
    #[must_use]
    pub fn new() -> Self {
        Self {
            last_positions: [[0.0; 3]; CHARACTER_COUNT],
            initialised: [false; CHARACTER_COUNT],
            walk_hold: [0.0; CHARACTER_COUNT],
        }
    }

    /// Update movement flags from the current player positions and local input.
    ///
    /// The local slot follows the local movement input (or snapshot delta when
    /// `local_moving_input` is `None`); the remote slot uses the
    /// snapshot/PlayerState horizontal speed with a short hold so 30 Hz
    /// snapshots do not flicker the walk clip on frames between updates.
    pub fn update(
        &mut self,
        dt: f32,
        knight: &threetone::net::PlayerState,
        kitten: &threetone::net::PlayerState,
        local_slot: u8,
        local_moving_input: Option<bool>,
    ) -> CharacterMotion {
        let dt = if dt.is_finite() && dt > 0.0 {
            dt.min(0.25)
        } else {
            0.0
        };
        let positions = [knight.position, kitten.position];
        let mut moving = [false; CHARACTER_COUNT];
        for (slot, position) in positions.iter().enumerate() {
            if !position.iter().all(|value| value.is_finite()) {
                self.initialised[slot] = false;
                self.walk_hold[slot] = 0.0;
                moving[slot] = false;
                continue;
            }
            let mut detected = false;
            if self.initialised[slot] && dt > 1e-4 {
                let dx = position[0] - self.last_positions[slot][0];
                let dz = position[2] - self.last_positions[slot][2];
                let speed = (dx * dx + dz * dz).sqrt() / dt;
                if speed.is_finite() && speed > WALK_SPEED_THRESHOLD && speed < MAX_PLAUSIBLE_SPEED
                {
                    detected = true;
                }
            }
            let is_local = u8::try_from(slot).ok() == Some(local_slot);
            let input_moving = is_local && local_moving_input == Some(true);
            if input_moving {
                detected = true;
            }
            if is_local && local_moving_input == Some(false) {
                // Local input is authoritative for the local character: release
                // immediately instead of waiting for snapshot latency.
                self.walk_hold[slot] = 0.0;
                detected = false;
            }
            if detected {
                self.walk_hold[slot] = WALK_HOLD_SECONDS;
                moving[slot] = true;
            } else if self.walk_hold[slot] > 0.0 {
                self.walk_hold[slot] = (self.walk_hold[slot] - dt).max(0.0);
                moving[slot] = self.walk_hold[slot] > 0.0;
            }
            self.last_positions[slot] = *position;
            self.initialised[slot] = true;
        }
        CharacterMotion { moving }
    }
}

impl Default for CharacterMotionTracker {
    fn default() -> Self {
        Self::new()
    }
}

/// Loaded characters for both slots plus upload/fallback state.
pub struct CharacterSet {
    slots: [Option<CharacterAsset>; CHARACTER_COUNT],
    uploaded: bool,
}

impl CharacterSet {
    /// Preload both canonical native rigs into the resource arena. Missing or
    /// corrupt assets leave the corresponding slot as `None` (procedural
    /// placeholder); this never fails the scene.
    #[must_use]
    pub fn load(arena: &mut ResourceArena<()>) -> Self {
        let knight = load_character(&KNIGHT_SPEC, arena);
        let kitten = load_character(&KITTEN_SPEC, arena);
        Self {
            slots: [knight, kitten],
            uploaded: false,
        }
    }

    /// Borrow the loaded character for `slot`, if available.
    #[must_use]
    pub fn get(&self, slot: usize) -> Option<&CharacterAsset> {
        self.slots.get(slot).and_then(Option::as_ref)
    }

    /// Mutable access to the loaded character for `slot` (tests/animation).
    #[cfg(test)]
    #[must_use]
    pub fn get_mut(&mut self, slot: usize) -> Option<&mut CharacterAsset> {
        self.slots.get_mut(slot).and_then(Option::as_mut)
    }

    /// Whether `slot` uses the procedural placeholder instead of a loaded rig.
    #[must_use]
    pub fn is_placeholder(&self, slot: usize) -> bool {
        self.get(slot).is_none()
    }

    /// Human-readable model source summary for the HUD.
    #[must_use]
    pub fn summary(&self) -> String {
        let knight = if self.is_placeholder(CHARACTER_KNIGHT) {
            "placeholder"
        } else {
            "native"
        };
        let kitten = if self.is_placeholder(CHARACTER_KITTEN) {
            "placeholder"
        } else {
            "native"
        };
        format!("рыцарь: {knight} • котёнок: {kitten}")
    }

    /// Upload textures/materials/skinned meshes/palettes once. A GPU upload
    /// failure demotes that character to the procedural placeholder instead of
    /// failing the frame.
    pub fn upload(&mut self, renderer: &mut dyn Renderer) {
        if self.uploaded {
            return;
        }
        for slot in 0..CHARACTER_COUNT {
            let Some(asset) = self.slots[slot].as_ref() else {
                continue;
            };
            let result = (|| -> Result<(), String> {
                renderer
                    .upload_texture(asset.handles.texture, &asset.albedo)
                    .map_err(|error| format!("текстура: {error}"))?;
                renderer
                    .upload_material(asset.handles.material, &asset.material)
                    .map_err(|error| format!("материал: {error}"))?;
                renderer
                    .upload_skinned_mesh(asset.handles.mesh, &asset.mesh, &asset.weights)
                    .map_err(|error| format!("скиннинг-меш: {error}"))?;
                renderer
                    .upload_skinned_palette(asset.handles.palette, asset.rig.palette())
                    .map_err(|error| format!("палитра скиннинга: {error}"))?;
                Ok(())
            })();
            if let Err(error) = result {
                eprintln!(
                    "lan_demo: {}: GPU-загрузка скиннинга недоступна ({error}); используется процедурный placeholder",
                    slot_label(slot)
                );
                self.slots[slot] = None;
            }
        }
        self.uploaded = true;
    }

    /// Sample Idle/Walk clips for every loaded character and push the updated
    /// joint palette to the renderer once per frame.
    ///
    /// Sampling errors or a palette update failure demote that character to the
    /// placeholder path (the scene keeps rendering).
    pub fn update_animation(
        &mut self,
        mut renderer: Option<&mut dyn Renderer>,
        time: f32,
        motion: CharacterMotion,
    ) {
        for slot in 0..CHARACTER_COUNT {
            let kind = if motion.moving[slot] {
                TakeKind::Walk
            } else {
                TakeKind::Idle
            };
            let mut demote = false;
            if let Some(asset) = self.slots[slot].as_mut() {
                if let Err(error) = asset.animate(kind, time) {
                    eprintln!(
                        "lan_demo: анимация {} ({kind:?}) не выполнилась ({error}); используется процедурный placeholder",
                        slot_label(slot)
                    );
                    demote = true;
                } else if let Some(renderer) = renderer.as_deref_mut() {
                    if let Err(error) =
                        renderer.update_skinned_palette(asset.handles.palette, asset.rig.palette())
                    {
                        eprintln!(
                            "lan_demo: обновление палитры {} не выполнилось ({error}); используется процедурный placeholder",
                            slot_label(slot)
                        );
                        demote = true;
                    }
                }
            }
            if demote {
                self.slots[slot] = None;
            }
        }
    }
}

fn slot_label(slot: usize) -> &'static str {
    match slot {
        CHARACTER_KNIGHT => KNIGHT_SPEC.label,
        CHARACTER_KITTEN => KITTEN_SPEC.label,
        _ => "персонаж",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};
    use threetone::net::PlayerState;
    use threetone::skinning::{skin_vertex, SkinningMode};

    const MISSING_PAIRS: [(&str, &str); 1] = [(
        "examples/3d/__missing__.native.json",
        "examples/3d/__missing__.png",
    )];
    const MISSING_SPEC: CharacterSpec = CharacterSpec {
        label: "тест",
        pairs: &MISSING_PAIRS,
        expected_height: 1.0,
        fp_body: false,
    };

    fn player_state(slot: u8, position: [f32; 3]) -> PlayerState {
        PlayerState {
            slot,
            position,
            velocity_y: 0.0,
            yaw: 0.0,
            grounded: true,
        }
    }

    /// Project a point with a column-major matrix (same convention as `gfx`).
    fn transform_point(matrix: &Mat4, p: [f32; 3]) -> [f32; 3] {
        [
            matrix[0] * p[0] + matrix[4] * p[1] + matrix[8] * p[2] + matrix[12],
            matrix[1] * p[0] + matrix[5] * p[1] + matrix[9] * p[2] + matrix[13],
            matrix[2] * p[0] + matrix[6] * p[1] + matrix[10] * p[2] + matrix[14],
        ]
    }

    fn skinned_model_bounds(asset: &CharacterAsset) -> Result<([f32; 3], [f32; 3]), String> {
        let model = asset.model_matrix([0.0, 0.0, 0.0], 0.0, 0.0)?;
        let palette = asset.rig.palette();
        let stride = (asset.mesh.vertices.len() / 600).max(1);
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for (index, vertex) in asset.mesh.vertices.iter().enumerate().step_by(stride) {
            let weights = asset
                .weights
                .get(index)
                .ok_or_else(|| format!("нет весов для вершины {index}"))?;
            let normal = asset
                .mesh
                .normals()
                .and_then(|normals| normals.get(index).copied());
            let skinned = skin_vertex(
                vertex.position,
                normal,
                None,
                weights,
                palette,
                SkinningMode::Lbs,
            )
            .map_err(|error| format!("скиннинг вершины {index}: {error}"))?;
            let world = transform_point(&model, skinned.position);
            if !world.iter().all(|value| value.is_finite()) {
                return Err(format!("неконечная skinned-вершина {index}"));
            }
            for axis in 0..3 {
                min[axis] = min[axis].min(world[axis]);
                max[axis] = max[axis].max(world[axis]);
            }
        }
        Ok((min, max))
    }

    /// Test-owned temporary file removed on drop (including on assertion failure).
    struct TempFile {
        path: PathBuf,
    }

    impl TempFile {
        fn new(name: &str, bytes: &[u8]) -> Result<Self, String> {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_err(|error| format!("время: {error}"))?
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "lan_demo_{}_{}_{}",
                std::process::id(),
                nanos,
                name
            ));
            fs::write(&path, bytes)
                .map_err(|error| format!("запись {}: {error}", path.display()))?;
            Ok(Self { path })
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.path);
        }
    }

    #[test]
    fn mat4_mul_follows_column_major_order() {
        let identity = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let translate = [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 5.0, 6.0, 7.0, 1.0,
        ];
        let scale = [
            2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let composed = mat4_mul(&translate, &scale);
        let mapped = transform_point(&composed, [1.0, 2.0, 3.0]);
        assert!((mapped[0] - 7.0).abs() < 1e-5);
        assert!((mapped[1] - 10.0).abs() < 1e-5);
        assert!((mapped[2] - 13.0).abs() < 1e-5);
        assert_eq!(mat4_mul(&identity, &translate), translate);
        assert_eq!(mat4_mul(&translate, &identity), translate);
    }

    #[test]
    fn missing_or_broken_assets_fall_back_without_error() {
        let mut arena = ResourceArena::new();
        assert!(load_character(&MISSING_SPEC, &mut arena).is_none());
        assert!(load_native_asset(Path::new("examples/3d/__absent__.native.json")).is_err());
        assert!(load_native_asset(Path::new("examples/3d/__absent__.native.3pak")).is_err());
        assert!(load_native_asset(Path::new("examples/3d/__absent__.fbx")).is_err());
        let result = load_character_from_paths(
            &KNIGHT_SPEC,
            Path::new("examples/3d/__absent__.native.json"),
            Path::new("examples/3d/__absent__.png"),
            &mut arena,
        );
        assert!(result.is_err(), "missing native asset must be reported");

        let mut set = CharacterSet {
            slots: [None, None],
            uploaded: false,
        };
        assert!(set.is_placeholder(CHARACTER_KNIGHT));
        assert!(set.is_placeholder(CHARACTER_KITTEN));
        assert_eq!(set.summary(), "рыцарь: placeholder • котёнок: placeholder");
        // Placeholder animation update is a no-op and must not panic.
        set.update_animation(None, 1.0, CharacterMotion::default());
        assert!(set.get(CHARACTER_KNIGHT).is_none());
        assert!(set.get(CHARACTER_KITTEN).is_none());
        assert!(set.get(99).is_none());
    }

    #[test]
    fn fp_body_split_hides_head_but_keeps_neck_torso_shoulders_arms_and_legs() {
        use threetone::skeleton::{JointLimits, RestJoint};
        let joint = |name: &str, parent: Option<u16>| RestJoint {
            name: name.to_string(),
            parent,
            rest_local: Motor::identity(),
            deform: true,
            socket: false,
            limits: JointLimits::default(),
        };
        let mut socket_head = joint("socket_head", Some(5));
        socket_head.socket = true;
        let skeleton = SkeletonAsset::from_rest_pose(vec![
            joint("root", None),            // 0
            joint("hips", Some(0)),         // 1
            joint("spine", Some(1)),        // 2
            joint("chest", Some(2)),        // 3
            joint("neck", Some(3)),         // 4
            joint("head", Some(4)),         // 5
            socket_head,                    // 6
            joint("shoulder_l", Some(3)),   // 7
            joint("upper_arm_l", Some(7)),  // 8
            joint("hand_l", Some(8)),       // 9
            joint("shoulder_r", Some(3)),   // 10
            joint("upper_arm_r", Some(10)), // 11
            joint("thigh_l", Some(1)),      // 12
            joint("foot_l", Some(12)),      // 13
        ])
        .expect("skeleton");
        let vertices = (0..18)
            .map(|index| Vertex3::new([index as f32, 0.0, 0.0], [0.0, 0.0]))
            .collect();
        // Triangles: head/socket, chest, shoulder, arm, leg, hips.
        let mut mesh = MeshAsset::new(
            vertices,
            vec![
                0, 1, 2, // head/socket_head -> excluded
                3, 4, 5, // chest/neck -> kept (visible FP body)
                6, 7, 8, // shoulder -> kept
                9, 10, 11, // arm/hand -> kept
                12, 13, 14, // leg -> kept
                15, 16, 17, // hips -> kept
            ],
        )
        .expect("mesh");
        let w =
            |joint_idx: u16| SkinWeights::from_influences(&[(joint_idx, 1.0)]).expect("weights");
        let mut weights = vec![
            w(5),
            w(5),
            w(6), // head / helmet socket
            w(3),
            w(4),
            w(3), // chest / neck (must stay)
            w(7),
            w(10),
            w(7), // shoulders (must stay)
            w(9),
            w(8),
            w(9), // hand/upper arm (must stay)
            w(13),
            w(12),
            w(13), // leg (must stay)
            w(1),
            w(1),
            w(2), // hips/spine (must stay)
        ];
        let identity = Motor::identity();
        let count = split_first_person_body_indices(&mut mesh, &mut weights, &skeleton, &identity)
            .expect("split body");
        assert_eq!(
            count, 15,
            "torso/shoulders/arms/legs must remain in FP body"
        );
        assert_eq!(
            &mesh.indices[..15],
            &[3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
        );
        assert_eq!(
            &mesh.indices[15..],
            &[0, 1, 2],
            "only head triangles hidden"
        );
        // Mismatched weights must fail without mutating the mesh.
        let mut short_weights = weights[..2].to_vec();
        assert!(split_first_person_body_indices(
            &mut mesh,
            &mut short_weights,
            &skeleton,
            &identity
        )
        .is_err());
    }

    #[test]
    fn fp_body_split_seals_neck_seam_with_collar_cap() {
        use threetone::skeleton::{JointLimits, RestJoint};
        let joint = |name: &str, parent: Option<u16>| RestJoint {
            name: name.to_string(),
            parent,
            rest_local: Motor::identity(),
            deform: true,
            socket: false,
            limits: JointLimits::default(),
        };
        let skeleton = SkeletonAsset::from_rest_pose(vec![
            joint("root", None),
            joint("chest", Some(0)),
            joint("head", Some(1)),
        ])
        .expect("skeleton");
        let vertices = vec![
            Vertex3::new([-0.10, 1.60, -0.10], [0.25, 0.25]),
            Vertex3::new([0.10, 1.60, 0.10], [0.75, 0.75]),
            Vertex3::new([0.0, 1.60, 0.0], [0.5, 0.5]),
            Vertex3::new([0.0, 1.80, 0.0], [0.5, 0.8]),
        ];
        let normals = vec![[0.0, 1.0, 0.0]; 4];
        let mut mesh = MeshAsset::new(
            vertices,
            vec![
                0, 1, 2, // body triangle sharing seam edge (0,1)
                0, 1, 3, // head triangle sharing seam edge (0,1)
            ],
        )
        .expect("mesh")
        .with_normals(normals)
        .expect("normals");
        let seam_weight =
            SkinWeights::from_influences(&[(1, 0.5), (2, 0.5)]).expect("seam weights");
        let mut weights = vec![
            seam_weight,
            seam_weight,
            SkinWeights::rigid(1),
            SkinWeights::rigid(2),
        ];
        let identity = Motor::identity();
        let body_count =
            split_first_person_body_indices(&mut mesh, &mut weights, &skeleton, &identity)
                .expect("split");
        let expected_cap = u32::try_from(FP_COLLAR_CAP_SEGMENTS * 3).expect("cap indices");
        assert_eq!(body_count, 3 + expected_cap);
        assert_eq!(mesh.indices.len(), 6 + expected_cap as usize);
        assert_eq!(&mesh.indices[..3], &[0, 1, 2]);
        assert_eq!(&mesh.indices[mesh.indices.len() - 3..], &[0, 1, 3]);
        let added_vertices = 1 + FP_COLLAR_CAP_SEGMENTS;
        assert_eq!(mesh.vertices.len(), 4 + added_vertices);
        assert_eq!(weights.len(), mesh.vertices.len());
        assert_eq!(
            mesh.normals().map(|list| list.len()),
            Some(mesh.vertices.len())
        );
        for (index, vertex) in mesh.vertices.iter().enumerate().skip(4) {
            assert!(vertex.position.iter().all(|value| value.is_finite()));
            assert!(
                (vertex.uv[0] - FP_COLLAR_CAP_UV[0]).abs() < 1e-6
                    && (vertex.uv[1] - FP_COLLAR_CAP_UV[1]).abs() < 1e-6,
                "collar cap must use the fixed uniform steel UV"
            );
            assert!(weights[index]
                .joints
                .iter()
                .zip(weights[index].weights.iter())
                .all(|(&joint, &weight)| joint <= 1 || weight == 0.0));
            let normal = mesh.normals().expect("normals")[index];
            assert!((normal[1] - 1.0).abs() < 1e-5, "cap normal must point up");
        }
        // The cap vertices must be part of the FP body subset only (before head).
        let cap_indices = &mesh.indices[3..3 + expected_cap as usize];
        assert!(cap_indices
            .iter()
            .all(|&index| index >= 4 && (index as usize) < mesh.vertices.len()));
    }

    #[test]
    fn native_loader_accepts_json_and_rejects_corrupt_pack() {
        let mesh = MeshAsset::new(
            vec![
                Vertex3::new([0.0, 0.0, 0.0], [0.0, 0.0]),
                Vertex3::new([1.0, 0.0, 0.0], [1.0, 0.0]),
                Vertex3::new([0.0, 1.0, 0.0], [0.0, 1.0]),
            ],
            vec![0, 1, 2],
        )
        .expect("triangle mesh");
        let asset =
            NativeAsset::from_mesh(&mesh, "lan_demo_native_probe", "Probe").expect("native asset");
        let json = asset.to_json_str().expect("native json");
        let json_file = TempFile::new("probe.native.json", json.as_bytes()).expect("temp json");
        let loaded = load_native_asset(&json_file.path).expect("load native json");
        assert_eq!(loaded.id, "lan_demo_native_probe");
        assert!(loaded.to_mesh().is_ok());

        let bad_pack = TempFile::new("probe.native.3pak", b"not a pack").expect("temp pack");
        let error = load_native_asset(&bad_pack.path).expect_err("corrupt pack must fail");
        assert!(error.contains("3PAK"), "error: {error}");

        // Wrong extension is rejected instead of guessing a parser.
        let wrong_ext = TempFile::new("probe.bin", b"{}").expect("temp bin");
        assert!(load_native_asset(&wrong_ext.path).is_err());
    }

    #[test]
    fn gpu_upload_failure_demotes_to_placeholder() {
        struct NoSkinnedRenderer;
        impl Renderer for NoSkinnedRenderer {
            fn begin_frame(&mut self, _viewport: [u32; 2]) -> Result<(), String> {
                Ok(())
            }
            fn submit(
                &mut self,
                _commands: &[threetone::render::DrawCommand],
            ) -> Result<(), String> {
                Ok(())
            }
            fn end_frame(&mut self) -> Result<(), String> {
                Ok(())
            }
            fn upload_texture(
                &mut self,
                _handle: ResourceHandle,
                _texture: &TextureAsset,
            ) -> Result<(), String> {
                Ok(())
            }
            fn upload_material(
                &mut self,
                _handle: ResourceHandle,
                _material: &Material,
            ) -> Result<(), String> {
                Ok(())
            }
            fn upload_skinned_mesh(
                &mut self,
                _handle: ResourceHandle,
                _mesh: &MeshAsset,
                _weights: &[SkinWeights],
            ) -> Result<(), String> {
                Err("backend does not support skinned meshes".into())
            }
        }
        let mut arena = ResourceArena::new();
        let mut set = CharacterSet::load(&mut arena);
        if set.get(CHARACTER_KNIGHT).is_none() && set.get(CHARACTER_KITTEN).is_none() {
            return;
        }
        let mut renderer = NoSkinnedRenderer;
        set.upload(&mut renderer);
        assert!(set.is_placeholder(CHARACTER_KNIGHT));
        assert!(set.is_placeholder(CHARACTER_KITTEN));
        assert!(set.summary().contains("placeholder"));
    }

    #[test]
    fn native_characters_load_and_animate_when_assets_present() {
        let mut arena = ResourceArena::new();
        let mut set = CharacterSet::load(&mut arena);
        if set.is_placeholder(CHARACTER_KNIGHT) && set.is_placeholder(CHARACTER_KITTEN) {
            // Clean checkout without the optional untracked `examples/3d` assets.
            return;
        }
        for slot in [CHARACTER_KNIGHT, CHARACTER_KITTEN] {
            let expected = if slot == CHARACTER_KNIGHT {
                KNIGHT_HEIGHT_METERS
            } else {
                KITTEN_HEIGHT_METERS
            };
            let Some(asset) = set.get_mut(slot) else {
                continue;
            };
            assert_eq!(asset.weights.len(), asset.mesh.vertices.len());
            assert!(asset.mesh.has_normals());
            assert!(!asset.mesh.indices.is_empty());
            assert!(asset.albedo.width >= 64 && asset.albedo.height >= 64);
            assert!(
                (asset.height() - expected).abs() < 0.06,
                "slot {slot}: native height {} != expected {expected}",
                asset.height()
            );
            assert!(
                asset.skeleton.len() >= 20,
                "slot {slot}: unexpected skeleton size {}",
                asset.skeleton.len()
            );
            let full_indices = asset.full_index_count().expect("full indices");
            if slot == CHARACTER_KNIGHT {
                assert!(
                    asset.fp_index_count() > 0 && asset.fp_index_count() < full_indices,
                    "Knight FP body must be a non-empty subset of the full mesh"
                );
                assert!(
                    full_indices % 3 == 0 && asset.fp_index_count() % 3 == 0,
                    "index counts must be triangle aligned"
                );
                let cap_vertex_count = 1 + FP_COLLAR_CAP_SEGMENTS;
                let cap_index_count = FP_COLLAR_CAP_SEGMENTS * 3;
                let vertex_count = asset.mesh.vertices.len();
                assert!(vertex_count > cap_vertex_count);
                let cap_vertex_start = vertex_count - cap_vertex_count;
                let cap_index_start = asset.fp_index_count() as usize - cap_index_count;
                let cap_indices =
                    &asset.mesh.indices[cap_index_start..cap_index_start + cap_index_count];
                assert!(cap_indices.iter().all(|&index| {
                    let index = index as usize;
                    index >= cap_vertex_start && index < vertex_count
                }));
                let model = asset
                    .model_matrix([0.0, 0.0, 0.0], 0.0, 0.0)
                    .expect("model");
                for index in cap_vertex_start..vertex_count {
                    let vertex = &asset.mesh.vertices[index];
                    let local = transform_point(&model, vertex.position);
                    assert!(
                        local[1] > 1.58 && local[1] < 1.75,
                        "Knight collar cap height {} outside neck seam",
                        local[1]
                    );
                    assert!(
                        (vertex.uv[0] - FP_COLLAR_CAP_UV[0]).abs() < 1e-6
                            && (vertex.uv[1] - FP_COLLAR_CAP_UV[1]).abs() < 1e-6,
                        "Knight collar cap UV must be fixed uniform steel"
                    );
                }
            } else {
                assert_eq!(asset.fp_index_count(), full_indices);
            }
            assert_eq!(
                asset.animated_joints(),
                asset.skeleton.len(),
                "slot {slot}: every joint must be animated"
            );
            let idle_name = asset.take_name(TakeKind::Idle).to_ascii_lowercase();
            let walk_name = asset.take_name(TakeKind::Walk).to_ascii_lowercase();
            assert!(idle_name.contains("idle"), "clip {idle_name}");
            assert!(walk_name.contains("walk"), "clip {walk_name}");
            let idle_duration = asset.take_duration(TakeKind::Idle);
            let walk_duration = asset.take_duration(TakeKind::Walk);
            assert!(idle_duration.is_finite() && idle_duration > 0.0);
            assert!(walk_duration.is_finite() && walk_duration > 0.0);

            // Palette is finite and sized to the skeleton after animation.
            asset.animate(TakeKind::Idle, 0.0).expect("idle t0");
            assert_eq!(asset.rig.palette().len(), asset.skeleton.len());
            assert!(asset
                .rig
                .palette()
                .iter()
                .all(|motor| motor.multivector().is_finite()));
            let idle_t0: Vec<Motor> = asset.rig.palette().to_vec();
            asset
                .animate(TakeKind::Idle, idle_duration as f32 * 0.3)
                .expect("idle t1");
            let idle_t1: Vec<Motor> = asset.rig.palette().to_vec();
            assert_ne!(idle_t0, idle_t1, "slot {slot}: Idle clip must animate");

            let sample_time = (idle_duration as f32 * 0.3).min(walk_duration as f32 * 0.3);
            asset
                .animate(TakeKind::Idle, sample_time)
                .expect("idle sample");
            let idle_palette: Vec<Motor> = asset.rig.palette().to_vec();
            asset
                .animate(TakeKind::Walk, sample_time)
                .expect("walk sample");
            let walk_palette: Vec<Motor> = asset.rig.palette().to_vec();
            assert_ne!(
                idle_palette, walk_palette,
                "slot {slot}: Idle and Walk clips must differ"
            );

            let (min_idle, max_idle) = skinned_model_bounds(asset).expect("idle bounds");
            // Re-sample Walk because the bounds helper used the current (Walk) palette.
            asset
                .animate(TakeKind::Walk, sample_time)
                .expect("walk sample");
            let (min_walk, max_walk) = skinned_model_bounds(asset).expect("walk bounds");
            for (kind, min, max) in [
                (TakeKind::Idle, min_idle, max_idle),
                (TakeKind::Walk, min_walk, max_walk),
            ] {
                let height = max[1] - min[1];
                assert!(
                    height > expected * 0.55 && height < expected * 1.35,
                    "slot {slot} {kind:?}: skinned height {height} out of range (min {min:?}, max {max:?})"
                );
                assert!(
                    min[1] > -expected * 0.25,
                    "slot {slot} {kind:?}: feet fall through the floor (min y {})",
                    min[1]
                );
                assert!(
                    (max[0] - min[0]) < expected * 2.5 && (max[2] - min[2]) < expected * 2.5,
                    "slot {slot} {kind:?}: model stretched horizontally ({min:?} .. {max:?})"
                );
            }
            asset.animate(TakeKind::Walk, 0.0).expect("walk t0");
            let walk_t0: Vec<Motor> = asset.rig.palette().to_vec();
            asset
                .animate(TakeKind::Walk, walk_duration as f32)
                .expect("walk wrap");
            assert_eq!(walk_t0, asset.rig.palette().to_vec());
            asset.animate(TakeKind::Walk, 0.0).expect("walk restart");
            asset
                .animate(TakeKind::Walk, sample_time)
                .expect("walk deterministic");
            assert_eq!(walk_palette, asset.rig.palette().to_vec());
        }
        assert!(
            set.summary().contains("native"),
            "summary must show canonical native models: {}",
            set.summary()
        );
        assert!(asset_height_ok(
            &set,
            CHARACTER_KNIGHT,
            KNIGHT_HEIGHT_METERS
        ));
        assert!(asset_height_ok(
            &set,
            CHARACTER_KITTEN,
            KITTEN_HEIGHT_METERS
        ));
    }

    fn asset_height_ok(set: &CharacterSet, slot: usize, expected: f32) -> bool {
        match set.get(slot) {
            Some(asset) => (asset.height() - expected).abs() < 0.06,
            None => true,
        }
    }

    #[test]
    fn motion_tracker_uses_input_and_snapshot_speed_with_hold() {
        let mut tracker = CharacterMotionTracker::new();
        let dt = 1.0 / 60.0;
        let mut knight = player_state(0, [0.0, 0.0, 0.0]);
        let kitten = player_state(1, [1.5, 0.0, 0.0]);
        let motion = tracker.update(dt, &knight, &kitten, 0, Some(false));
        assert_eq!(motion.moving, [false, false]);

        // Local input immediately selects Walk even before the snapshot moves.
        let motion = tracker.update(dt, &knight, &kitten, 0, Some(true));
        assert_eq!(motion.moving, [true, false]);
        let motion = tracker.update(dt, &knight, &kitten, 0, Some(false));
        assert_eq!(motion.moving, [false, false]);

        // Remote movement is derived from the snapshot delta and held briefly.
        let mut ticker = CharacterMotionTracker::new();
        let step = 4.5 * dt; // KNIGHT_SPEED per frame
        let remote_kitten = player_state(1, [1.5, 0.0, 0.0]);
        let mut knight_remote = player_state(0, [0.0, 0.0, 0.0]);
        ticker.update(dt, &knight_remote, &remote_kitten, 1, Some(false));
        knight_remote.position[0] += step;
        let motion = ticker.update(dt, &knight_remote, &remote_kitten, 1, Some(false));
        assert_eq!(motion.moving, [true, false]);
        // A repeated snapshot (zero delta) keeps Walk alive within the hold window.
        let motion = ticker.update(dt, &knight_remote, &remote_kitten, 1, Some(false));
        assert_eq!(motion.moving, [true, false]);
        let mut last_motion = motion;
        for _ in 0..40 {
            last_motion = ticker.update(dt, &knight_remote, &remote_kitten, 1, Some(false));
            if !last_motion.moving[0] {
                break;
            }
        }
        assert!(
            !last_motion.moving[0],
            "walk hold must expire when standing still"
        );

        // Teleports (implausible speed) are ignored.
        let mut teleport_tracker = CharacterMotionTracker::new();
        let mut knight_teleport = player_state(0, [0.0, 0.0, 0.0]);
        teleport_tracker.update(dt, &knight_teleport, &remote_kitten, 1, Some(false));
        knight_teleport.position[0] = 80.0;
        let motion = teleport_tracker.update(dt, &knight_teleport, &remote_kitten, 1, Some(false));
        assert_eq!(motion.moving, [false, false]);

        // Non-finite positions/input never panic and reset the slot.
        knight.position = [f32::NAN, 0.0, 0.0];
        let motion = tracker.update(f32::NAN, &knight, &remote_kitten, 0, Some(true));
        assert_eq!(motion.moving, [false, false]);
        knight.position = [0.0, 0.0, 0.0];
        let motion = tracker.update(-1.0, &knight, &remote_kitten, 0, Some(true));
        assert_eq!(motion.moving, [true, false]);
    }
}
