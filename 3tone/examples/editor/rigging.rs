//! Риггинг для редактора 3Tone: скелет, иерархия, rest/bind, веса, лимиты,
//! валидация и превью скиннинга (модель без GUI/GL).
//!
//! Модуль чистый и детерминированный: никакого `unsafe`, паник и аллокаций
//! в горячих путях проверки. Ошибки — типизированные.

#![allow(dead_code)] // Rigging toolkit API is exposed ahead of editor UI wiring.

use std::collections::BTreeMap;

/// Максимальное число суставов в скелете.
pub const MAX_JOINTS: usize = 256;

/// Максимальное число влияний на вершину.
pub const MAX_INFLUENCES: usize = 8;

/// Максимальное число вершин с весами.
pub const MAX_WEIGHTED_VERTICES: usize = 1_000_000;

/// Типизированные ошибки риггинга.
#[derive(Clone, Debug, PartialEq)]
pub enum RigError {
    /// Пустое/слишком длинное имя.
    InvalidName,
    /// Несоответствие размерностей.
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
        })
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
            last_message: "rigging: ready".to_owned(),
            last_ok: true,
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
        let vw = VertexWeights::from_influences(influences, normalize)?;
        self.weights.set(vertex, vw)?;
        self.last_message.clear();
        self.last_message.push_str("rigging: weights assigned");
        self.last_ok = true;
        Ok(())
    }

    /// Normalize all vertex weights.
    pub fn normalize_all(&mut self) {
        self.weights.normalize_all();
        self.last_message.clear();
        self.last_message.push_str("rigging: weights normalized");
        self.last_ok = true;
    }

    /// Validate skeleton and weights.
    pub fn validate(&self) -> Result<(), RigError> {
        self.skeleton.validate()?;
        for (_, vw) in self.weights.iter() {
            if vw.len() > self.max_influences {
                return Err(RigError::LimitExceeded {
                    count: vw.len(),
                    limit: self.max_influences,
                });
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
        for i in 0..(MAX_INFLUENCES + 1) {
            inf.push(Weight {
                joint: 0,
                value: 1.0,
            });
        }
        // joint index 0 valid for count 1
        assert!(VertexWeights::from_influences(inf, true).is_err());
    }
}
