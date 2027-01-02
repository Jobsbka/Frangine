//! Риггинг для редактора 3Tone: скелет, иерархия, rest/bind, веса, лимиты,
//! валидация и превью скиннинга (модель без GUI/GL).
//!
//! Модуль чистый и детерминированный: никакого `unsafe`, паник и аллокаций
//! в горячих путях проверки. Ошибки — типизированные. Превью скиннинга
//! строится на реальных движковых `SkeletonAsset`/`MeshAsset` через
//! `threetone::skinning::SkinInstance`: либо из детерминированного
//! синтетического скелета/меша, либо из загруженного native-ассета.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use threetone::assets::MeshAsset;
use threetone::assets::Vertex3;
use threetone::ga::Motor;
use threetone::math::Quaternion;
use threetone::native_asset::NativeAsset;
use threetone::skeleton::{JointLimits, Pose, RestJoint, SkeletonAsset, SkeletonError};
use threetone::skinning::{
    SkinInstance, SkinWeights as EngineSkinWeights, SkinningError, SkinningMode,
};

/// Максимальное число суставов в скелете (движковый контракт).
pub const MAX_JOINTS: usize = threetone::skeleton::MAX_JOINTS;

/// Максимальное число влияний на вершину (движковый контракт: 8, два vec4-блока).
pub const MAX_INFLUENCES: usize = threetone::skinning::MAX_INFLUENCES;

/// Максимальное число вершин с весами.
pub const MAX_WEIGHTED_VERTICES: usize = 1_000_000;

/// Максимальный размер native-ассета для превью скиннинга (байт).
pub const MAX_PREVIEW_FILE_BYTES: u64 = 64 * 1024 * 1024;

const SYNTHETIC_SEGMENTS: usize = 8;
const SYNTHETIC_RINGS: usize = 4;
const SYNTHETIC_RADIUS: f32 = 0.45;
const SYNTHETIC_RING_STEP: f32 = 0.6;
const PREVIEW_POSE_ANGLE: f32 = 0.45;

/// Типизированные ошибки риггинга.
#[derive(Clone, Debug, PartialEq)]
pub enum RigError {
    /// Пустое/слишком длинное имя.
    InvalidName,
    /// Несоответствие размерностей.
    #[allow(dead_code)] // Retained public error variant for API compatibility.
    DimensionMismatch { expected: usize, actual: usize },
    /// Индекс вне диапазона.
    IndexOutOfRange { index: usize, limit: usize },
    /// Превышен лимит.
    LimitExceeded { count: usize, limit: usize },
    /// Не конечное число.
    NonFinite,
    /// Невалидное значение.
    InvalidValue {
        /// Контекст.
        context: &'static str,
    },
    /// Невалидный родитель/цикл.
    InvalidHierarchy,
    /// Веса не нормализованы.
    UnnormalizedWeights,
    /// Команда истории отменила/отклонила изменение.
    HistoryFailed(String),
}

impl std::fmt::Display for RigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidName => f.write_str("недопустимое имя сустава"),
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "ожидалось {expected}, получено {actual}")
            }
            Self::IndexOutOfRange { index, limit } => {
                write!(f, "индекс {index} вне диапазона (лимит {limit})")
            }
            Self::LimitExceeded { count, limit } => {
                write!(f, "количество {count} превышает лимит {limit}")
            }
            Self::NonFinite => f.write_str("неконечное число"),
            Self::InvalidValue { context } => write!(f, "недопустимое значение: {context}"),
            Self::InvalidHierarchy => f.write_str("невалидная иерархия суставов"),
            Self::UnnormalizedWeights => f.write_str("веса не нормализованы"),
            Self::HistoryFailed(error) => write!(f, "ошибка истории команд: {error}"),
        }
    }
}

impl std::error::Error for RigError {}

/// Ошибки построения/загрузки превью скиннинга.
#[derive(Clone, Debug, PartialEq)]
pub enum RigPreviewError {
    /// Ошибка валидации скелета движка.
    Skeleton(SkeletonError),
    /// Ошибка скиннинга движка.
    Skinning(SkinningError),
    /// Ошибка чтения native-ассета.
    Io(String),
    /// Ошибка разбора/валидации native-ассета.
    Parse(String),
    /// В native-ассете нет секции skin.
    MissingSkin,
    /// Ошибка построения/валидации меша.
    Mesh(String),
    /// Размер файла превышает лимит.
    LimitExceeded { bytes: u64, limit: u64 },
    /// Неконечные данные в результате превью.
    NonFinite,
}

impl fmt::Display for RigPreviewError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Skeleton(error) => write!(f, "ошибка скелета: {error}"),
            Self::Skinning(error) => write!(f, "ошибка скиннинга: {error}"),
            Self::Io(error) => write!(f, "ошибка чтения native-ассета: {error}"),
            Self::Parse(error) => write!(f, "ошибка разбора native-ассета: {error}"),
            Self::MissingSkin => f.write_str("в native-ассете нет весов скиннинга"),
            Self::Mesh(error) => write!(f, "ошибка меша: {error}"),
            Self::LimitExceeded { bytes, limit } => {
                write!(f, "размер ассета {bytes} байт превышает лимит {limit}")
            }
            Self::NonFinite => f.write_str("неконечные координаты в результате скиннинга"),
        }
    }
}

impl std::error::Error for RigPreviewError {}

impl From<SkeletonError> for RigPreviewError {
    fn from(value: SkeletonError) -> Self {
        Self::Skeleton(value)
    }
}

impl From<SkinningError> for RigPreviewError {
    fn from(value: SkinningError) -> Self {
        Self::Skinning(value)
    }
}

/// Сустав скелета.
#[derive(Clone, Debug, PartialEq)]
pub struct Joint {
    /// Имя сустава.
    pub name: String,
    /// Индекс родителя или None для корня.
    pub parent: Option<usize>,
    /// Rest-позиция (translation) в локальном пространстве.
    pub rest_translation: [f32; 3],
    /// Rest-вращение (кватернион x,y,z,w).
    pub rest_rotation: [f32; 4],
    /// Лимиты вращения/трансляции сустава.
    pub limits: JointLimits,
}

impl Joint {
    /// Создать и валидировать сустав.
    pub fn new(
        name: String,
        parent: Option<usize>,
        rest_translation: [f32; 3],
        rest_rotation: [f32; 4],
    ) -> Result<Self, RigError> {
        if name.is_empty() || name.len() > 128 {
            return Err(RigError::InvalidName);
        }
        for v in rest_translation.iter().chain(rest_rotation.iter()) {
            if !v.is_finite() {
                return Err(RigError::NonFinite);
            }
        }
        // кватернион должен быть единичным (допуск)
        let qn = rest_rotation[0] * rest_rotation[0]
            + rest_rotation[1] * rest_rotation[1]
            + rest_rotation[2] * rest_rotation[2]
            + rest_rotation[3] * rest_rotation[3];
        if (qn - 1.0).abs() > 1e-3 {
            return Err(RigError::InvalidValue {
                context: "rotation",
            });
        }
        Ok(Self {
            name,
            parent,
            rest_translation,
            rest_rotation,
            limits: JointLimits::default(),
        })
    }

    /// Задать и провалидировать лимиты сустава.
    pub fn set_limits(&mut self, limits: JointLimits) -> Result<(), RigError> {
        limits
            .validate()
            .map_err(|_| RigError::InvalidValue { context: "limits" })?;
        self.limits = limits;
        Ok(())
    }

    /// Включены ли лимиты сустава.
    #[must_use]
    pub const fn limits_enabled(&self) -> bool {
        self.limits.enabled
    }
}

/// Скелет: иерархия суставов.
#[derive(Clone, Debug, PartialEq)]
pub struct Skeleton {
    joints: Vec<Joint>,
}

impl Skeleton {
    /// Создать пустой скелет.
    #[must_use]
    pub fn new() -> Self {
        Self { joints: Vec::new() }
    }

    /// Число суставов.
    #[must_use]
    pub fn len(&self) -> usize {
        self.joints.len()
    }

    /// Пуст ли скелет.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.joints.is_empty()
    }

    /// Добавить сустав с валидацией иерархии.
    pub fn add_joint(&mut self, joint: Joint) -> Result<usize, RigError> {
        if self.joints.len() >= MAX_JOINTS {
            return Err(RigError::LimitExceeded {
                count: self.joints.len().saturating_add(1),
                limit: MAX_JOINTS,
            });
        }
        if let Some(parent) = joint.parent {
            if parent >= self.joints.len() {
                return Err(RigError::IndexOutOfRange {
                    index: parent,
                    limit: self.joints.len(),
                });
            }
        }
        let index = self.joints.len();
        self.joints.push(joint);
        // проверка циклов
        if self.has_cycle() {
            self.joints.pop();
            return Err(RigError::InvalidHierarchy);
        }
        Ok(index)
    }

    /// Получить сустав.
    #[must_use]
    pub fn joint(&self, index: usize) -> Option<&Joint> {
        self.joints.get(index)
    }

    /// Получить изменяемый сустав.
    #[must_use]
    pub fn joint_mut(&mut self, index: usize) -> Option<&mut Joint> {
        self.joints.get_mut(index)
    }

    /// Итератор по суставам.
    pub fn joints(&self) -> impl Iterator<Item = &Joint> {
        self.joints.iter()
    }

    fn has_cycle(&self) -> bool {
        for start in 0..self.joints.len() {
            let mut current = Some(start);
            let mut visited = 0usize;
            while let Some(idx) = current {
                visited = visited.saturating_add(1);
                if visited > self.joints.len() {
                    return true;
                }
                current = self.joints[idx].parent;
            }
        }
        false
    }

    /// Валидация всего скелета.
    pub fn validate(&self) -> Result<(), RigError> {
        if self.joints.len() > MAX_JOINTS {
            return Err(RigError::LimitExceeded {
                count: self.joints.len(),
                limit: MAX_JOINTS,
            });
        }
        for (i, joint) in self.joints.iter().enumerate() {
            if let Some(parent) = joint.parent {
                if parent >= i {
                    // родитель должен быть добавлен раньше (topological)
                    if parent >= self.joints.len() {
                        return Err(RigError::IndexOutOfRange {
                            index: parent,
                            limit: self.joints.len(),
                        });
                    }
                }
            }
            joint
                .limits
                .validate()
                .map_err(|_| RigError::InvalidValue { context: "limits" })?;
        }
        if self.has_cycle() {
            return Err(RigError::InvalidHierarchy);
        }
        Ok(())
    }
}

impl Default for Skeleton {
    fn default() -> Self {
        Self::new()
    }
}

/// Вес одного влияния.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Weight {
    /// Индекс сустава.
    pub joint: usize,
    /// Вес влияния (>=0, <=1).
    pub value: f32,
}

impl Weight {
    /// Создать и валидировать вес.
    pub fn new(joint: usize, value: f32, joint_count: usize) -> Result<Self, RigError> {
        if joint >= joint_count {
            return Err(RigError::IndexOutOfRange {
                index: joint,
                limit: joint_count,
            });
        }
        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
            return Err(RigError::InvalidValue { context: "weight" });
        }
        Ok(Self { joint, value })
    }
}

/// Веса вершины: до `MAX_INFLUENCES` влияний.
#[derive(Clone, Debug, PartialEq)]
pub struct VertexWeights {
    influences: Vec<Weight>,
}

impl VertexWeights {
    /// Создать из списка влияний с нормализацией/лимитами.
    pub fn from_influences(influences: Vec<Weight>, normalize: bool) -> Result<Self, RigError> {
        if influences.len() > MAX_INFLUENCES {
            return Err(RigError::LimitExceeded {
                count: influences.len(),
                limit: MAX_INFLUENCES,
            });
        }
        if influences.is_empty() {
            return Ok(Self {
                influences: Vec::new(),
            });
        }
        for influence in &influences {
            if !influence.value.is_finite() || influence.value < 0.0 {
                return Err(RigError::InvalidValue { context: "weight" });
            }
        }
        let mut sorted = influences;
        sorted.sort_by_key(|w| std::cmp::Reverse((w.value * 1_000_000.0) as i64));
        if sorted.len() > MAX_INFLUENCES {
            sorted.truncate(MAX_INFLUENCES);
        }
        if normalize {
            let sum: f32 = sorted.iter().map(|w| w.value).sum();
            if !sum.is_finite() || sum <= 0.0 {
                return Err(RigError::NonFinite);
            }
            for w in &mut sorted {
                w.value /= sum;
            }
        } else {
            let sum: f32 = sorted.iter().map(|w| w.value).sum();
            if (sum - 1.0).abs() > 1e-4 {
                return Err(RigError::UnnormalizedWeights);
            }
        }
        Ok(Self { influences: sorted })
    }

    /// Список влияний.
    #[must_use]
    pub fn influences(&self) -> &[Weight] {
        &self.influences
    }

    /// Число влияний.
    #[must_use]
    pub fn len(&self) -> usize {
        self.influences.len()
    }

    /// Пуст ли.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.influences.is_empty()
    }
}

/// Карта весов: вершина -> веса.
#[derive(Clone, Debug, PartialEq)]
pub struct SkinWeights {
    vertices: BTreeMap<usize, VertexWeights>,
}

impl SkinWeights {
    /// Создать пустую карту.
    #[must_use]
    pub fn new() -> Self {
        Self {
            vertices: BTreeMap::new(),
        }
    }

    /// Назначить веса вершине.
    pub fn set(&mut self, vertex: usize, weights: VertexWeights) -> Result<(), RigError> {
        if self.vertices.len() >= MAX_WEIGHTED_VERTICES && !self.vertices.contains_key(&vertex) {
            return Err(RigError::LimitExceeded {
                count: self.vertices.len().saturating_add(1),
                limit: MAX_WEIGHTED_VERTICES,
            });
        }
        self.vertices.insert(vertex, weights);
        Ok(())
    }

    /// Удалить веса вершины.
    pub fn remove(&mut self, vertex: usize) -> Option<VertexWeights> {
        self.vertices.remove(&vertex)
    }

    /// Получить веса вершины.
    #[must_use]
    pub fn get(&self, vertex: usize) -> Option<&VertexWeights> {
        self.vertices.get(&vertex)
    }

    /// Число вершин с весами.
    #[must_use]
    pub fn len(&self) -> usize {
        self.vertices.len()
    }

    /// Пуста ли карта.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.vertices.is_empty()
    }

    /// Итератор в порядке индексов вершин.
    pub fn iter(&self) -> impl Iterator<Item = (&usize, &VertexWeights)> {
        self.vertices.iter()
    }

    /// Нормализовать все веса (перенормировать по сумме).
    pub fn normalize_all(&mut self) {
        let keys: Vec<usize> = self.vertices.keys().copied().collect();
        for key in keys {
            if let Some(vw) = self.vertices.get(&key).cloned() {
                let sum: f32 = vw.influences().iter().map(|w| w.value).sum();
                if sum > 0.0 && sum.is_finite() {
                    let new_inf: Vec<Weight> = vw
                        .influences()
                        .iter()
                        .map(|w| Weight {
                            joint: w.joint,
                            value: w.value / sum,
                        })
                        .collect();
                    if let Ok(nw) = VertexWeights::from_influences(new_inf, false) {
                        self.vertices.insert(key, nw);
                    }
                }
            }
        }
    }

    /// Превью скиннинга: возвращает число вершин с ненулевыми весами.
    #[must_use]
    pub fn preview_count(&self) -> usize {
        self.vertices.values().filter(|vw| !vw.is_empty()).count()
    }
}

impl Default for SkinWeights {
    fn default() -> Self {
        Self::new()
    }
}

/// Источник данных для превью скиннинга.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum RigPreviewSource {
    /// Детерминированный синтетический скелет/меш по состоянию риггинга.
    #[default]
    Synthetic,
    /// Реальный native-ассет, загруженный из файла.
    Native(PathBuf),
}

/// Построенное превью скиннинга на движковых `SkeletonAsset`/`MeshAsset`.
#[derive(Clone, Debug, PartialEq)]
pub struct RigPreview {
    source_label: String,
    skeleton: SkeletonAsset,
    skinned_mesh: MeshAsset,
    base_vertices: usize,
    triangle_count: usize,
    weighted_vertices: usize,
    max_displacement: f32,
    checksum: u64,
    pose_joint: usize,
    mode: SkinningMode,
}

impl RigPreview {
    /// Human-readable source label for the panel.
    #[must_use]
    pub fn source_label(&self) -> &str {
        &self.source_label
    }

    /// Validated engine skeleton used for the preview.
    #[must_use]
    pub fn skeleton(&self) -> &SkeletonAsset {
        &self.skeleton
    }

    /// Skinned mesh ready for renderer upload.
    #[must_use]
    pub fn mesh(&self) -> &MeshAsset {
        &self.skinned_mesh
    }

    /// Number of vertices in the source mesh.
    #[must_use]
    pub const fn base_vertices(&self) -> usize {
        self.base_vertices
    }

    /// Number of mesh triangles.
    #[must_use]
    pub const fn triangle_count(&self) -> usize {
        self.triangle_count
    }

    /// Number of vertices with explicit weights from [`RiggingState`].
    #[must_use]
    pub const fn weighted_vertices(&self) -> usize {
        self.weighted_vertices
    }

    /// Maximum vertex displacement between bind and posed skinning.
    #[must_use]
    pub const fn max_displacement(&self) -> f32 {
        self.max_displacement
    }

    /// Deterministic FNV-1a checksum of skinned positions and normals.
    #[must_use]
    pub const fn checksum(&self) -> u64 {
        self.checksum
    }

    /// Joint index posed in the preview.
    #[must_use]
    pub const fn pose_joint(&self) -> usize {
        self.pose_joint
    }

    /// Short technical label of the preview skinning mode.
    #[must_use]
    pub const fn mode_label(&self) -> &'static str {
        match self.mode {
            SkinningMode::Lbs => "LBS",
            SkinningMode::DualQuaternion => "DQS",
        }
    }

    /// Build a deterministic synthetic preview from the edited rigging state.
    pub fn build_synthetic(state: &RiggingState) -> Result<Self, RigPreviewError> {
        let skeleton = skeleton_from_rigging(&state.skeleton)?;
        let base_mesh = build_synthetic_mesh()?;
        let (weights, weighted_vertices) = weights_for_synthetic(state, skeleton.len())?;
        let pose_joint = preview_pose_joint(state.selected_joint, skeleton.len());
        build_preview(
            "синтетический скелет/меш".to_string(),
            &base_mesh,
            skeleton,
            &weights,
            weighted_vertices,
            SkinningMode::Lbs,
            pose_joint,
        )
    }

    /// Load a real native asset and build its skinning preview.
    pub fn load_native(path: &Path, state: &RiggingState) -> Result<Self, RigPreviewError> {
        let metadata =
            fs::metadata(path).map_err(|error| RigPreviewError::Io(error.to_string()))?;
        if metadata.len() > MAX_PREVIEW_FILE_BYTES {
            return Err(RigPreviewError::LimitExceeded {
                bytes: metadata.len(),
                limit: MAX_PREVIEW_FILE_BYTES,
            });
        }
        let text =
            fs::read_to_string(path).map_err(|error| RigPreviewError::Io(error.to_string()))?;
        let asset = NativeAsset::from_json_str(&text)
            .map_err(|error| RigPreviewError::Parse(error.to_string()))?;
        let mesh = asset
            .to_mesh()
            .map_err(|error| RigPreviewError::Mesh(error.to_string()))?;
        let skeleton = asset
            .to_skeleton()
            .map_err(|error| RigPreviewError::Parse(error.to_string()))?;
        let skin = asset.skin.as_ref().ok_or(RigPreviewError::MissingSkin)?;
        let weights = skin.weights.clone();
        let weighted_vertices = weights.iter().filter(|entry| !entry.is_empty()).count();
        let pose_joint = preview_pose_joint(state.selected_joint, skeleton.len());
        build_preview(
            format!("native: {}", asset.name),
            &mesh,
            skeleton,
            &weights,
            weighted_vertices,
            skin.mode.to_skinning_mode(),
            pose_joint,
        )
    }
}

/// Headless rigging state owned by [`crate::model::EditorModel`].
#[derive(Clone, Debug, PartialEq)]
pub struct RiggingState {
    /// Skeleton being edited.
    pub skeleton: Skeleton,
    /// Vertex skin weights.
    pub weights: SkinWeights,
    /// Currently selected joint index.
    pub selected_joint: Option<usize>,
    /// Maximum influences enforced when assigning/painting.
    pub max_influences: usize,
    /// Last status message.
    pub last_message: String,
    /// Whether the last operation succeeded.
    pub last_ok: bool,
    /// Currently selected preview vertex.
    pub vertex: usize,
    /// Brush weight used by Assign (0..=1).
    pub brush_weight: f32,
    /// Paint strength used by Paint (0<..=1).
    pub paint_strength: f32,
    /// Preview source selected in the panel.
    pub preview_source: RigPreviewSource,
}

impl RiggingState {
    /// Create a state with a minimal valid skeleton.
    #[must_use]
    pub fn new() -> Self {
        let mut skeleton = Skeleton::new();
        if let Ok(joint) = Joint::new(
            "root".to_owned(),
            None,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ) {
            let _ = skeleton.add_joint(joint);
        }
        Self {
            skeleton,
            weights: SkinWeights::new(),
            selected_joint: Some(0),
            max_influences: MAX_INFLUENCES,
            last_message: "риггинг: готов".to_owned(),
            last_ok: true,
            vertex: 0,
            brush_weight: 0.5,
            paint_strength: 0.5,
            preview_source: RigPreviewSource::Synthetic,
        }
    }

    /// Select a joint by index (validates bounds).
    pub fn select_joint(&mut self, index: Option<usize>) -> Result<(), RigError> {
        if let Some(i) = index {
            if i >= self.skeleton.len() {
                return Err(RigError::IndexOutOfRange {
                    index: i,
                    limit: self.skeleton.len(),
                });
            }
        }
        self.selected_joint = index;
        Ok(())
    }

    /// Set and validate the maximum influence limit (`1..=MAX_INFLUENCES`).
    pub fn set_max_influences(&mut self, limit: usize) -> Result<(), RigError> {
        if limit == 0 || limit > MAX_INFLUENCES {
            return Err(RigError::InvalidValue {
                context: "max_influences",
            });
        }
        self.max_influences = limit;
        self.last_message = format!("риггинг: лимит влияний {limit}");
        self.last_ok = true;
        Ok(())
    }

    /// Assign weights to a vertex.
    pub fn assign_weights(
        &mut self,
        vertex: usize,
        influences: Vec<Weight>,
        normalize: bool,
    ) -> Result<(), RigError> {
        if influences.len() > self.max_influences {
            return Err(RigError::LimitExceeded {
                count: influences.len(),
                limit: self.max_influences,
            });
        }
        for influence in &influences {
            if influence.joint >= self.skeleton.len() {
                return Err(RigError::IndexOutOfRange {
                    index: influence.joint,
                    limit: self.skeleton.len(),
                });
            }
        }
        let vw = VertexWeights::from_influences(influences, normalize)?;
        self.weights.set(vertex, vw)?;
        self.last_message = format!("риггинг: веса вершины {vertex} назначены");
        self.last_ok = true;
        Ok(())
    }

    /// Paint the weight of `joint` on `vertex` toward `amount` (`0 < amount <= 1`),
    /// redistributing remaining weight across the other influences.
    pub fn paint_weights(
        &mut self,
        vertex: usize,
        joint: usize,
        amount: f32,
        normalize: bool,
    ) -> Result<(), RigError> {
        if joint >= self.skeleton.len() {
            return Err(RigError::IndexOutOfRange {
                index: joint,
                limit: self.skeleton.len(),
            });
        }
        if !amount.is_finite() || amount <= 0.0 || amount > 1.0 {
            return Err(RigError::InvalidValue { context: "paint" });
        }
        let mut others: BTreeMap<usize, f32> = BTreeMap::new();
        if let Some(existing) = self.weights.get(vertex) {
            for influence in existing.influences() {
                if influence.joint != joint {
                    others.insert(influence.joint, influence.value);
                }
            }
        }
        let other_sum: f32 = others.values().sum();
        let remaining = (1.0 - amount).max(0.0);
        let mut influences: Vec<Weight> = Vec::new();
        if remaining > 1e-6 {
            if other_sum > 1e-6 {
                for (other_joint, value) in &others {
                    let scaled = remaining * (*value / other_sum);
                    if scaled > 0.0 {
                        influences.push(Weight {
                            joint: *other_joint,
                            value: scaled,
                        });
                    }
                }
            } else if self.skeleton.len() > 1 {
                let fallback = if joint == 0 {
                    (joint + 1).min(self.skeleton.len() - 1)
                } else {
                    0
                };
                influences.push(Weight {
                    joint: fallback,
                    value: remaining,
                });
            } else {
                influences.push(Weight { joint, value: 1.0 });
            }
        } else {
            influences.push(Weight { joint, value: 1.0 });
        }
        if influences.iter().all(|entry| entry.joint != joint) {
            influences.push(Weight {
                joint,
                value: amount,
            });
        } else {
            for entry in &mut influences {
                if entry.joint == joint {
                    entry.value = amount;
                }
            }
        }
        let total: f32 = influences.iter().map(|entry| entry.value).sum();
        if !total.is_finite() || total <= 0.0 {
            return Err(RigError::NonFinite);
        }
        if normalize {
            for entry in &mut influences {
                entry.value /= total;
            }
        } else if (total - 1.0).abs() > 1e-4 {
            return Err(RigError::UnnormalizedWeights);
        }
        if influences.len() > self.max_influences {
            influences.sort_by_key(|w| std::cmp::Reverse((w.value * 1_000_000.0) as i64));
            influences.truncate(self.max_influences);
        }
        let vw = VertexWeights::from_influences(influences, true)?;
        self.weights.set(vertex, vw)?;
        self.last_message = format!("риггинг: покраска вершины {vertex}");
        self.last_ok = true;
        Ok(())
    }

    /// Normalize all vertex weights.
    pub fn normalize_all(&mut self) {
        self.weights.normalize_all();
        "риггинг: веса нормализованы".clone_into(&mut self.last_message);
        self.last_ok = true;
    }

    /// Validate skeleton and weights.
    pub fn validate(&self) -> Result<(), RigError> {
        if self.max_influences == 0 || self.max_influences > MAX_INFLUENCES {
            return Err(RigError::InvalidValue {
                context: "max_influences",
            });
        }
        self.skeleton.validate()?;
        for (_, vw) in self.weights.iter() {
            if vw.len() > self.max_influences {
                return Err(RigError::LimitExceeded {
                    count: vw.len(),
                    limit: self.max_influences,
                });
            }
            for influence in vw.influences() {
                if influence.joint >= self.skeleton.len() {
                    return Err(RigError::IndexOutOfRange {
                        index: influence.joint,
                        limit: self.skeleton.len(),
                    });
                }
                if !influence.value.is_finite() || !(0.0..=1.0).contains(&influence.value) {
                    return Err(RigError::InvalidValue { context: "weight" });
                }
            }
        }
        Ok(())
    }

    /// Number of vertices with non-empty weights (preview).
    #[must_use]
    pub fn preview_count(&self) -> usize {
        self.weights.preview_count()
    }
}

impl Default for RiggingState {
    fn default() -> Self {
        Self::new()
    }
}

/// Convert an editor skeleton to an engine [`SkeletonAsset`] for DCC/preview use.
pub fn skeleton_from_editor(skeleton: &Skeleton) -> Result<SkeletonAsset, RigPreviewError> {
    skeleton_from_rigging(skeleton)
}

fn skeleton_from_rigging(skeleton: &Skeleton) -> Result<SkeletonAsset, RigPreviewError> {
    if skeleton.is_empty() {
        return Err(RigPreviewError::Skeleton(SkeletonError::EmptySkeleton));
    }
    let mut rest = Vec::with_capacity(skeleton.len());
    for joint in skeleton.joints() {
        let parent = match joint.parent {
            Some(parent_index) => {
                let value = u16::try_from(parent_index)
                    .map_err(|_| RigPreviewError::Skeleton(SkeletonError::TooManyJoints))?;
                Some(value)
            }
            None => None,
        };
        let translation = Motor::translation(
            joint.rest_translation[0],
            joint.rest_translation[1],
            joint.rest_translation[2],
        )
        .map_err(SkeletonError::Ga)?;
        let quaternion = Quaternion {
            x: joint.rest_rotation[0],
            y: joint.rest_rotation[1],
            z: joint.rest_rotation[2],
            w: joint.rest_rotation[3],
        };
        let rotation = Motor::from_quaternion(quaternion).map_err(SkeletonError::Ga)?;
        let rest_local = translation.compose(&rotation).map_err(SkeletonError::Ga)?;
        rest.push(RestJoint {
            name: joint.name.clone(),
            parent,
            rest_local,
            deform: true,
            socket: false,
            limits: joint.limits,
        });
    }
    SkeletonAsset::from_rest_pose(rest).map_err(RigPreviewError::from)
}

fn build_synthetic_mesh() -> Result<MeshAsset, RigPreviewError> {
    let mut vertices = Vec::with_capacity((SYNTHETIC_RINGS + 1) * SYNTHETIC_SEGMENTS);
    let mut normals = Vec::with_capacity((SYNTHETIC_RINGS + 1) * SYNTHETIC_SEGMENTS);
    let mut indices = Vec::new();
    for ring in 0..=SYNTHETIC_RINGS {
        let y = ring as f32 * SYNTHETIC_RING_STEP;
        for segment in 0..SYNTHETIC_SEGMENTS {
            let angle = segment as f32 / SYNTHETIC_SEGMENTS as f32 * std::f32::consts::TAU;
            let nx = angle.cos();
            let nz = angle.sin();
            vertices.push(Vertex3::new(
                [nx * SYNTHETIC_RADIUS, y, nz * SYNTHETIC_RADIUS],
                [
                    segment as f32 / SYNTHETIC_SEGMENTS as f32,
                    ring as f32 / SYNTHETIC_RINGS as f32,
                ],
            ));
            normals.push([nx, 0.0, nz]);
        }
    }
    for ring in 0..SYNTHETIC_RINGS {
        for segment in 0..SYNTHETIC_SEGMENTS {
            let next = (segment + 1) % SYNTHETIC_SEGMENTS;
            let a = (ring * SYNTHETIC_SEGMENTS + segment) as u32;
            let b = (ring * SYNTHETIC_SEGMENTS + next) as u32;
            let c = ((ring + 1) * SYNTHETIC_SEGMENTS + segment) as u32;
            let d = ((ring + 1) * SYNTHETIC_SEGMENTS + next) as u32;
            indices.extend_from_slice(&[a, b, c, b, d, c]);
        }
    }
    let mesh = MeshAsset::new(vertices, indices)
        .map_err(|error| RigPreviewError::Mesh(error.to_string()))?;
    mesh.with_normals(normals)
        .map_err(|error| RigPreviewError::Mesh(error.to_string()))
}

fn default_weight(joint_count: usize, t: f32) -> EngineSkinWeights {
    if joint_count <= 1 {
        return EngineSkinWeights::rigid(0);
    }
    let position = t.clamp(0.0, 1.0) * (joint_count - 1) as f32;
    let lower = (position.floor() as usize).min(joint_count - 1);
    let frac = (position - lower as f32).clamp(0.0, 1.0);
    if frac <= 1e-4 {
        return EngineSkinWeights::rigid(lower as u16);
    }
    let upper = (lower + 1).min(joint_count - 1);
    if let Ok(lower_u16) = u16::try_from(lower) {
        if let Ok(upper_u16) = u16::try_from(upper) {
            if let Ok(weights) =
                EngineSkinWeights::canonicalize(&[(lower_u16, 1.0 - frac), (upper_u16, frac)])
            {
                return weights;
            }
        }
        return EngineSkinWeights::rigid(lower_u16);
    }
    EngineSkinWeights::rigid(0)
}

fn weights_for_synthetic(
    state: &RiggingState,
    joint_count: usize,
) -> Result<(Vec<EngineSkinWeights>, usize), RigPreviewError> {
    let vertex_count = (SYNTHETIC_RINGS + 1) * SYNTHETIC_SEGMENTS;
    let mut weights = Vec::with_capacity(vertex_count);
    let mut weighted_vertices = 0usize;
    for vertex in 0..vertex_count {
        let mut explicit = false;
        if let Some(entry) = state.weights.get(vertex) {
            if !entry.is_empty() {
                let influences: Vec<(u16, f32)> = entry
                    .influences()
                    .iter()
                    .filter_map(|influence| {
                        u16::try_from(influence.joint)
                            .ok()
                            .map(|joint| (joint, influence.value))
                    })
                    .collect();
                if !influences.is_empty() {
                    let canonical = EngineSkinWeights::canonicalize(&influences)?;
                    weights.push(canonical);
                    weighted_vertices += 1;
                    explicit = true;
                }
            }
        }
        if explicit {
            continue;
        }
        let ring = vertex / SYNTHETIC_SEGMENTS;
        let t = if SYNTHETIC_RINGS == 0 {
            0.0
        } else {
            ring as f32 / SYNTHETIC_RINGS as f32
        };
        weights.push(default_weight(joint_count, t));
    }
    Ok((weights, weighted_vertices))
}

fn preview_pose_joint(selected: Option<usize>, joint_count: usize) -> usize {
    if joint_count <= 1 {
        return 0;
    }
    match selected {
        Some(index) if index > 0 && index < joint_count => index,
        Some(_) | None => 1.min(joint_count - 1),
    }
}

fn build_preview(
    source_label: String,
    base_mesh: &MeshAsset,
    skeleton: SkeletonAsset,
    weights: &[EngineSkinWeights],
    weighted_vertices: usize,
    mode: SkinningMode,
    pose_joint: usize,
) -> Result<RigPreview, RigPreviewError> {
    if weights.len() != base_mesh.vertices.len() {
        return Err(RigPreviewError::Skinning(SkinningError::LengthMismatch {
            weights: weights.len(),
            vertices: base_mesh.vertices.len(),
        }));
    }
    let mut pose = Pose::new(&skeleton);
    let joint =
        skeleton
            .joint(pose_joint)
            .ok_or(SkinningError::Skeleton(SkeletonError::InvalidIndex {
                index: pose_joint,
                len: skeleton.len(),
            }))?;
    let rotation =
        Motor::rotation([0.0, 0.0, 1.0], PREVIEW_POSE_ANGLE).map_err(SkinningError::Ga)?;
    let posed_local = joint
        .rest_local
        .compose(&rotation)
        .map_err(SkinningError::Ga)?;
    pose.set_local(pose_joint, posed_local)?;
    pose.update_world(&skeleton)?;
    let mut instance = SkinInstance::new(&skeleton, base_mesh.vertices.len());
    instance.update_palette(&skeleton, &pose)?;
    instance.skin(base_mesh, weights, mode)?;
    let positions = instance.positions();
    let normals = instance.normals();
    if positions.len() != base_mesh.vertices.len() {
        return Err(RigPreviewError::NonFinite);
    }
    let mut max_displacement = 0.0_f32;
    let mut vertices = Vec::with_capacity(base_mesh.vertices.len());
    for (index, base_vertex) in base_mesh.vertices.iter().enumerate() {
        let position = positions[index];
        if position.iter().any(|value| !value.is_finite()) {
            return Err(RigPreviewError::NonFinite);
        }
        let delta = [
            position[0] - base_vertex.position[0],
            position[1] - base_vertex.position[1],
            position[2] - base_vertex.position[2],
        ];
        let distance = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
        if !distance.is_finite() {
            return Err(RigPreviewError::NonFinite);
        }
        max_displacement = max_displacement.max(distance);
        vertices.push(Vertex3::new(position, base_vertex.uv));
    }
    let skinned = MeshAsset::new(vertices, base_mesh.indices.clone())
        .map_err(|error| RigPreviewError::Mesh(error.to_string()))?;
    let skinned = if base_mesh.has_normals() && normals.len() == skinned.vertices.len() {
        skinned
            .with_normals(normals.to_vec())
            .map_err(|error| RigPreviewError::Mesh(error.to_string()))?
    } else {
        skinned
    };
    let checksum = mesh_checksum(&skinned);
    let triangle_count = skinned.indices.len() / 3;
    Ok(RigPreview {
        source_label,
        skeleton,
        skinned_mesh: skinned,
        base_vertices: base_mesh.vertices.len(),
        triangle_count,
        weighted_vertices,
        max_displacement,
        checksum,
        pose_joint,
        mode,
    })
}

fn mesh_checksum(mesh: &MeshAsset) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut mix = |value: u32| {
        for byte in value.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for vertex in &mesh.vertices {
        for value in vertex.position {
            mix(value.to_bits());
        }
    }
    if let Some(normals) = mesh.normals() {
        for normal in normals {
            for value in normal {
                mix(value.to_bits());
            }
        }
    }
    for index in &mesh.indices {
        mix(*index);
    }
    hash
}

// ---------------------------------------------------------------------------
// Тесты
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joint_validation() {
        let j = Joint::new(
            "root".to_owned(),
            None,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        )
        .unwrap();
        assert_eq!(j.name, "root");
        assert!(!j.limits_enabled());
        assert!(Joint::new(String::new(), None, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0],).is_err());
        assert!(Joint::new(
            "bad".to_owned(),
            None,
            [f32::NAN, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        )
        .is_err());
    }

    #[test]
    fn skeleton_hierarchy_and_cycle() {
        let mut sk = Skeleton::new();
        let i0 = sk
            .add_joint(
                Joint::new(
                    "root".to_owned(),
                    None,
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                )
                .unwrap(),
            )
            .unwrap();
        let i1 = sk
            .add_joint(
                Joint::new(
                    "child".to_owned(),
                    Some(i0),
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                )
                .unwrap(),
            )
            .unwrap();
        assert_eq!(i1, 1);
        assert!(sk.validate().is_ok());
        // цикл
        let mut sk2 = Skeleton::new();
        let a = sk2
            .add_joint(
                Joint::new("a".to_owned(), None, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]).unwrap(),
            )
            .unwrap();
        // попытка добавить родителя с индексом >= текущего (недопустимо как цикл)
        assert!(sk2
            .add_joint(
                Joint::new(
                    "b".to_owned(),
                    Some(5),
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                )
                .unwrap()
            )
            .is_err());
        let _ = a;
    }

    #[test]
    fn weights_normalize_and_limits() {
        let w = Weight::new(0, 0.5, 2).unwrap();
        assert_eq!(w.joint, 0);
        assert!(Weight::new(5, 0.5, 2).is_err());
        let vw = VertexWeights::from_influences(
            vec![
                Weight {
                    joint: 0,
                    value: 2.0,
                },
                Weight {
                    joint: 1,
                    value: 3.0,
                },
            ],
            true,
        )
        .unwrap();
        let sum: f32 = vw.influences().iter().map(|w| w.value).sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!(vw.len() <= MAX_INFLUENCES);
        // unnormalized reject
        assert!(VertexWeights::from_influences(
            vec![
                Weight {
                    joint: 0,
                    value: 0.3
                },
                Weight {
                    joint: 1,
                    value: 0.3
                }
            ],
            false
        )
        .is_err());
    }

    #[test]
    fn skin_weights_map() {
        let mut sw = SkinWeights::new();
        let vw = VertexWeights::from_influences(
            vec![Weight {
                joint: 0,
                value: 1.0,
            }],
            false,
        )
        .unwrap();
        sw.set(0, vw).unwrap();
        assert_eq!(sw.len(), 1);
        assert!(sw.get(0).is_some());
        sw.normalize_all();
        assert!(sw.preview_count() >= 1);
        sw.remove(0);
        assert!(sw.is_empty());
    }

    #[test]
    fn max_influences_enforced() {
        let mut inf = Vec::new();
        for _ in 0..(MAX_INFLUENCES + 1) {
            inf.push(Weight {
                joint: 0,
                value: 1.0,
            });
        }
        // joint index 0 valid for count 1
        assert!(VertexWeights::from_influences(inf, true).is_err());
    }

    #[test]
    fn paint_and_limits_validate_bounds() {
        let mut state = RiggingState::new();
        state
            .skeleton
            .add_joint(
                Joint::new(
                    "child".to_owned(),
                    Some(0),
                    [0.0, 0.5, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                )
                .unwrap(),
            )
            .unwrap();
        state.paint_weights(0, 1, 0.25, true).unwrap();
        let weights = state.weights.get(0).unwrap();
        let target = weights
            .influences()
            .iter()
            .find(|entry| entry.joint == 1)
            .unwrap();
        assert!((target.value - 0.25).abs() < 1e-5);
        let rest: f32 = weights.influences().iter().map(|entry| entry.value).sum();
        assert!((rest - 1.0).abs() < 1e-5);
        assert!(matches!(
            state.paint_weights(0, 1, 0.0, true),
            Err(RigError::InvalidValue { context: "paint" })
        ));
        assert!(state.paint_weights(0, 99, 0.5, true).is_err());
        assert!(matches!(
            state.set_max_influences(0),
            Err(RigError::InvalidValue {
                context: "max_influences"
            })
        ));
        assert!(state.set_max_influences(MAX_INFLUENCES + 1).is_err());
        state.set_max_influences(2).unwrap();
        assert_eq!(state.max_influences, 2);
        let mut limits = JointLimits::default();
        limits.enabled = true;
        limits.min_euler = [-90.0, -90.0, -90.0];
        limits.max_euler = [90.0, 90.0, 90.0];
        limits.min_trans = [-1.0, -1.0, -1.0];
        limits.max_trans = [1.0, 1.0, 1.0];
        state
            .skeleton
            .joint_mut(1)
            .unwrap()
            .set_limits(limits)
            .unwrap();
        assert!(state.skeleton.joint(1).unwrap().limits_enabled());
        let mut invalid = limits;
        invalid.min_euler = [10.0, 0.0, 0.0];
        invalid.max_euler = [-10.0, 0.0, 0.0];
        assert!(state
            .skeleton
            .joint_mut(1)
            .unwrap()
            .set_limits(invalid)
            .is_err());
    }

    #[test]
    fn synthetic_preview_is_deterministic_skinned_and_reacts_to_edits() {
        let mut state = RiggingState::new();
        state
            .skeleton
            .add_joint(
                Joint::new(
                    "spine".to_owned(),
                    Some(0),
                    [0.0, 0.6, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                )
                .unwrap(),
            )
            .unwrap();
        let first = RigPreview::build_synthetic(&state).unwrap();
        let second = RigPreview::build_synthetic(&state).unwrap();
        assert_eq!(first.checksum(), second.checksum());
        assert_eq!(first.skeleton().len(), 2);
        assert_eq!(first.base_vertices(), 40);
        assert_eq!(first.triangle_count(), 64);
        assert_eq!(first.weighted_vertices(), 0);
        assert!(first.max_displacement() > 0.01);
        assert!(first.max_displacement().is_finite());
        assert_eq!(first.pose_joint(), 1);
        assert_eq!(first.mesh().vertices.len(), 40);
        assert_eq!(first.mode_label(), "LBS");
        assert!(first.mesh().has_normals());
        assert!(first.source_label().contains("синтетический"));
        // Validation catches bad weights and empty skeletons before preview.
        state
            .assign_weights(
                20,
                vec![Weight {
                    joint: 0,
                    value: 1.0,
                }],
                false,
            )
            .unwrap();
        let edited = RigPreview::build_synthetic(&state).unwrap();
        assert_eq!(edited.weighted_vertices(), 1);
        assert_ne!(first.checksum(), edited.checksum());
        state.select_joint(Some(0)).unwrap();
        let root_posed = RigPreview::build_synthetic(&state).unwrap();
        assert_eq!(root_posed.pose_joint(), 1);
        assert!(state.validate().is_ok());
        let empty = RiggingState {
            skeleton: Skeleton::new(),
            ..RiggingState::new()
        };
        let error = RigPreview::build_synthetic(&empty).unwrap_err();
        assert!(matches!(error, RigPreviewError::Skeleton(_)));
        assert!(!error.to_string().is_empty());
    }

    #[test]
    fn native_preview_loads_real_asset_and_reports_io_errors() {
        let temp = std::env::temp_dir()
            .join("opencode")
            .join(format!("3tone_rig_native_{}.json", std::process::id()));
        if let Some(parent) = temp.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let mut skeleton_state = RiggingState::new();
        skeleton_state
            .skeleton
            .add_joint(
                Joint::new(
                    "child".to_owned(),
                    Some(0),
                    [0.0, 0.6, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                )
                .unwrap(),
            )
            .unwrap();
        let engine_skeleton = skeleton_from_rigging(&skeleton_state.skeleton).unwrap();
        let mesh = build_synthetic_mesh().unwrap();
        let weights: Vec<EngineSkinWeights> = (0..mesh.vertices.len())
            .map(|index| {
                if index % 2 == 0 {
                    EngineSkinWeights::rigid(0)
                } else {
                    EngineSkinWeights::rigid(1)
                }
            })
            .collect();
        let mut asset = NativeAsset::new("rig_test", "rig test").unwrap();
        asset.mesh = Some(threetone::native_asset::NativeMesh::from_mesh(&mesh, "mesh").unwrap());
        asset.skeleton = Some(
            threetone::native_asset::NativeSkeleton::from_skeleton(&engine_skeleton, "skeleton")
                .unwrap(),
        );
        asset.skin = Some(
            threetone::native_asset::NativeSkin::new(
                "skin",
                "mesh",
                "skeleton",
                threetone::native_asset::NativeSkinningMode::Lbs,
                weights,
            )
            .unwrap(),
        );
        let text = asset.to_json_str().unwrap();
        fs::write(&temp, text).unwrap();
        let preview = RigPreview::load_native(&temp, &skeleton_state).unwrap();
        assert_eq!(preview.base_vertices(), 40);
        assert_eq!(preview.triangle_count(), 64);
        assert_eq!(preview.weighted_vertices(), 40);
        assert!(preview.source_label().contains("rig test"));
        assert!(preview.max_displacement() > 0.01);
        let _ = fs::remove_file(&temp);

        let missing =
            std::env::temp_dir().join(format!("3tone_missing_native_{}.json", std::process::id()));
        let error = RigPreview::load_native(&missing, &skeleton_state).unwrap_err();
        assert!(matches!(error, RigPreviewError::Io(_)));
        assert!(!error.to_string().is_empty());
    }

    #[test]
    fn rigging_limits_match_engine_contract_and_accept_eight_influences() {
        assert_eq!(MAX_INFLUENCES, threetone::skinning::MAX_INFLUENCES);
        assert_eq!(MAX_INFLUENCES, 8);
        assert_eq!(MAX_JOINTS, threetone::skeleton::MAX_JOINTS);
        let mut state = RiggingState::new();
        for index in 1..MAX_INFLUENCES {
            state
                .skeleton
                .add_joint(
                    Joint::new(
                        format!("j{index}"),
                        Some(index - 1),
                        [0.0, 0.25, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    )
                    .unwrap(),
                )
                .unwrap();
        }
        assert_eq!(state.skeleton.len(), MAX_INFLUENCES);
        let influences: Vec<Weight> = (0..MAX_INFLUENCES)
            .map(|joint| Weight { joint, value: 1.0 })
            .collect();
        state.assign_weights(0, influences, true).unwrap();
        let stored = state.weights.get(0).unwrap();
        assert_eq!(stored.len(), MAX_INFLUENCES);
        let engine_influences: Vec<(u16, f32)> = stored
            .influences()
            .iter()
            .map(|entry| (u16::try_from(entry.joint).unwrap(), entry.value))
            .collect();
        let canonical = EngineSkinWeights::canonicalize(&engine_influences).unwrap();
        assert_eq!(canonical.active_count(), MAX_INFLUENCES);
        state.validate().unwrap();
        let preview = RigPreview::build_synthetic(&state).unwrap();
        assert_eq!(preview.weighted_vertices(), 1);
        assert!(preview.max_displacement().is_finite());
    }
}
