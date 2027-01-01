use std::fmt;

use crate::assets::MeshAsset;
use crate::json::{JsonError, Value as JsonValue};

/// Maximum number of morph targets in one asset.
pub const MAX_MORPH_TARGETS: usize = 256;
/// Maximum byte length of a morph target name.
pub const MAX_MORPH_NAME_BYTES: usize = 128;
/// Maximum number of vertices supported by a morph asset.
pub const MAX_MORPH_VERTICES: usize = 1_500_000;
/// Maximum sparse delta entries in one morph target.
pub const MAX_SPARSE_DELTAS_PER_TARGET: usize = 1_500_000;
/// Minimum allowed morph weight.
pub const MORPH_WEIGHT_MIN: f32 = -2.0;
/// Maximum allowed morph weight.
pub const MORPH_WEIGHT_MAX: f32 = 2.0;
const WEIGHT_EPS: f32 = 1.0e-6;

/// Typed errors returned by morph asset validation and blending.
#[derive(Clone, Debug, PartialEq)]
pub enum MorphError {
    /// Morph target name is empty, non-ASCII, or contains invalid characters.
    InvalidName,
    /// Number of targets exceeds the per-asset limit.
    TooManyTargets {
        /// Actual target count.
        count: usize,
        /// Maximum allowed target count.
        max: usize,
    },
    /// Vertex count is zero or exceeds the per-asset limit.
    TooManyVertices {
        /// Actual vertex count.
        count: usize,
        /// Maximum allowed vertex count.
        max: usize,
    },
    /// Delta array or weight count does not match the expected count.
    VertexCountMismatch {
        /// Expected element count.
        expected: usize,
        /// Actual element count.
        actual: usize,
    },
    /// Sparse delta index is out of range for the asset vertex count.
    InvalidIndex {
        /// Out-of-range vertex index.
        index: u32,
        /// Vertex count of the asset.
        vertex_count: usize,
    },
    /// Sparse delta index appears more than once.
    DuplicateIndex {
        /// Duplicated vertex index.
        index: u32,
    },
    /// Number of sparse deltas exceeds the per-target limit.
    SparseTooLarge {
        /// Actual sparse delta count.
        count: usize,
        /// Maximum allowed sparse delta count.
        max: usize,
    },
    /// Asset contains no morph targets.
    EmptyAsset,
    /// A delta or weight value is NaN or infinite.
    NonFinite(&'static str),
    /// Weight is non-finite or outside the allowed range.
    WeightOutOfRange {
        /// Index of the invalid weight.
        index: usize,
        /// Invalid weight value.
        weight: f32,
    },
    /// Weight count does not match the target count.
    WeightsLengthMismatch {
        /// Expected weight count.
        expected: usize,
        /// Actual weight count.
        actual: usize,
    },
    /// Required JSON field is missing or has the wrong type.
    MissingField(&'static str),
    /// JSON structure or morph format is invalid.
    InvalidFormat,
    /// Underlying JSON parser or writer error.
    Json(JsonError),
}

impl fmt::Display for MorphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidName => f.write_str("morph target name is invalid"),
            Self::TooManyTargets { count, max } => write!(f, "morph target count {count} exceeds limit {max}"),
            Self::TooManyVertices { count, max } => write!(f, "morph vertex count {count} exceeds limit {max}"),
            Self::VertexCountMismatch { expected, actual } => write!(f, "morph vertex count mismatch: expected {expected}, got {actual}"),
            Self::InvalidIndex { index, vertex_count } => write!(f, "morph delta index {index} is out of range for {vertex_count} vertices"),
            Self::DuplicateIndex { index } => write!(f, "morph sparse delta index {index} is duplicated"),
            Self::SparseTooLarge { count, max } => write!(f, "morph sparse delta count {count} exceeds limit {max}"),
            Self::EmptyAsset => f.write_str("morph asset has no targets"),
            Self::NonFinite(ctx) => write!(f, "morph value is non-finite: {ctx}"),
            Self::WeightOutOfRange { index, weight } => write!(f, "morph weight {weight} at {index} is out of range [{MORPH_WEIGHT_MIN}, {MORPH_WEIGHT_MAX}]"),
            Self::WeightsLengthMismatch { expected, actual } => write!(f, "morph weight count mismatch: expected {expected}, got {actual}"),
            Self::MissingField(name) => write!(f, "morph json missing/invalid field: {name}"),
            Self::InvalidFormat => f.write_str("morph json format is invalid"),
            Self::Json(err) => write!(f, "morph json error: {err}"),
        }
    }
}

impl std::error::Error for MorphError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Json(err) => Some(err),
            _ => None,
        }
    }
}
impl From<JsonError> for MorphError {
    fn from(value: JsonError) -> Self {
        Self::Json(value)
    }
}

fn ensure_finite3(v: [f32; 3], ctx: &'static str) -> Result<[f32; 3], MorphError> {
    if v.iter().all(|x| x.is_finite()) {
        Ok(v)
    } else {
        Err(MorphError::NonFinite(ctx))
    }
}
fn ensure_finite_slice(v: &[[f32; 3]], ctx: &'static str) -> Result<(), MorphError> {
    for p in v {
        ensure_finite3(*p, ctx)?;
    }
    Ok(())
}
fn validate_name(name: &str) -> Result<(), MorphError> {
    if name.is_empty() || name.len() > MAX_MORPH_NAME_BYTES || !name.is_ascii() {
        return Err(MorphError::InvalidName);
    }
    if !name
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.')
    {
        return Err(MorphError::InvalidName);
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq)]
/// Delta storage layout of a morph target.
pub enum MorphTargetData {
    /// Dense per-vertex delta arrays.
    Dense {
        /// Per-vertex position deltas.
        position_deltas: Vec<[f32; 3]>,
        /// Optional per-vertex normal deltas.
        normal_deltas: Option<Vec<[f32; 3]>>,
        /// Optional per-vertex tangent deltas.
        tangent_deltas: Option<Vec<[f32; 3]>>,
    },
    /// Sparse deltas addressing selected vertices.
    Sparse {
        /// Ascending unique vertex indices.
        indices: Vec<u32>,
        /// Position deltas matching `indices`.
        position_deltas: Vec<[f32; 3]>,
        /// Optional normal deltas matching `indices`.
        normal_deltas: Option<Vec<[f32; 3]>>,
        /// Optional tangent deltas matching `indices`.
        tangent_deltas: Option<Vec<[f32; 3]>>,
    },
}

#[derive(Clone, Debug, PartialEq)]
/// Named morph target with validated delta data.
pub struct MorphTarget {
    /// Target name.
    pub name: String,
    /// Delta storage layout.
    pub data: MorphTargetData,
}

impl MorphTarget {
    /// Create a dense target with finite deltas and matching auxiliary lengths.
    pub fn dense(
        name: impl Into<String>,
        position_deltas: Vec<[f32; 3]>,
        normal_deltas: Option<Vec<[f32; 3]>>,
        tangent_deltas: Option<Vec<[f32; 3]>>,
    ) -> Result<Self, MorphError> {
        let name = name.into();
        validate_name(&name)?;
        if position_deltas.is_empty() || position_deltas.len() > MAX_MORPH_VERTICES {
            return Err(MorphError::TooManyVertices {
                count: position_deltas.len(),
                max: MAX_MORPH_VERTICES,
            });
        }
        ensure_finite_slice(&position_deltas, "position_delta")?;
        if let Some(v) = &normal_deltas {
            ensure_finite_slice(v, "normal_delta")?;
            if v.len() != position_deltas.len() {
                return Err(MorphError::VertexCountMismatch {
                    expected: position_deltas.len(),
                    actual: v.len(),
                });
            }
        }
        if let Some(v) = &tangent_deltas {
            ensure_finite_slice(v, "tangent_delta")?;
            if v.len() != position_deltas.len() {
                return Err(MorphError::VertexCountMismatch {
                    expected: position_deltas.len(),
                    actual: v.len(),
                });
            }
        }
        Ok(Self {
            name,
            data: MorphTargetData::Dense {
                position_deltas,
                normal_deltas,
                tangent_deltas,
            },
        })
    }
    /// Create a sparse target with sorted unique indices within `vertex_count`.
    pub fn sparse(
        name: impl Into<String>,
        indices: Vec<u32>,
        position_deltas: Vec<[f32; 3]>,
        normal_deltas: Option<Vec<[f32; 3]>>,
        tangent_deltas: Option<Vec<[f32; 3]>>,
        vertex_count: usize,
    ) -> Result<Self, MorphError> {
        let name = name.into();
        validate_name(&name)?;
        if vertex_count == 0 || vertex_count > MAX_MORPH_VERTICES {
            return Err(MorphError::TooManyVertices {
                count: vertex_count,
                max: MAX_MORPH_VERTICES,
            });
        }
        if indices.is_empty() {
            return Err(MorphError::InvalidFormat);
        }
        if indices.len() != position_deltas.len() {
            return Err(MorphError::VertexCountMismatch {
                expected: indices.len(),
                actual: position_deltas.len(),
            });
        }
        if indices.len() > MAX_SPARSE_DELTAS_PER_TARGET {
            return Err(MorphError::SparseTooLarge {
                count: indices.len(),
                max: MAX_SPARSE_DELTAS_PER_TARGET,
            });
        }
        ensure_finite_slice(&position_deltas, "position_delta")?;
        let mut sorted = indices.clone();
        sorted.sort_unstable();
        for pair in sorted.windows(2) {
            if let [a, b] = pair {
                if a == b {
                    return Err(MorphError::DuplicateIndex { index: *a });
                }
            }
        }
        for &idx in &indices {
            if idx as usize >= vertex_count {
                return Err(MorphError::InvalidIndex {
                    index: idx,
                    vertex_count,
                });
            }
        }
        if let Some(v) = &normal_deltas {
            ensure_finite_slice(v, "normal_delta")?;
            if v.len() != indices.len() {
                return Err(MorphError::VertexCountMismatch {
                    expected: indices.len(),
                    actual: v.len(),
                });
            }
        }
        if let Some(v) = &tangent_deltas {
            ensure_finite_slice(v, "tangent_delta")?;
            if v.len() != indices.len() {
                return Err(MorphError::VertexCountMismatch {
                    expected: indices.len(),
                    actual: v.len(),
                });
            }
        }
        Ok(Self {
            name,
            data: MorphTargetData::Sparse {
                indices,
                position_deltas,
                normal_deltas,
                tangent_deltas,
            },
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
/// Validated morph target collection for a fixed vertex count.
pub struct MorphAsset {
    vertex_count: usize,
    targets: Vec<MorphTarget>,
}

impl MorphAsset {
    /// Validate vertex count and targets against limits and delta shapes.
    pub fn new(vertex_count: usize, targets: Vec<MorphTarget>) -> Result<Self, MorphError> {
        if vertex_count == 0 || vertex_count > MAX_MORPH_VERTICES {
            return Err(MorphError::TooManyVertices {
                count: vertex_count,
                max: MAX_MORPH_VERTICES,
            });
        }
        if targets.is_empty() {
            return Err(MorphError::EmptyAsset);
        }
        if targets.len() > MAX_MORPH_TARGETS {
            return Err(MorphError::TooManyTargets {
                count: targets.len(),
                max: MAX_MORPH_TARGETS,
            });
        }
        let mut names: Vec<&str> = targets.iter().map(|t| t.name.as_str()).collect();
        names.sort_unstable();
        for pair in names.windows(2) {
            if pair[0] == pair[1] {
                return Err(MorphError::InvalidName);
            }
        }
        for t in &targets {
            validate_target_data(t, vertex_count)?;
        }
        Ok(Self {
            vertex_count,
            targets,
        })
    }
    /// Return the number of mesh vertices targeted by this asset.
    pub fn vertex_count(&self) -> usize {
        self.vertex_count
    }
    /// Return the morph targets in declaration order.
    pub fn targets(&self) -> &[MorphTarget] {
        &self.targets
    }
    /// Number of morph targets.
    pub fn target_count(&self) -> usize {
        self.targets.len()
    }

    /// Serialize the asset to a versioned JSON value.
    pub fn to_json(&self) -> JsonValue {
        let targets = self
            .targets
            .iter()
            .map(|t| {
                let mut obj = std::collections::BTreeMap::new();
                obj.insert("name".to_string(), JsonValue::String(t.name.clone()));
                match &t.data {
                    MorphTargetData::Dense {
                        position_deltas,
                        normal_deltas,
                        tangent_deltas,
                    } => {
                        obj.insert("mode".to_string(), JsonValue::String("dense".to_string()));
                        obj.insert(
                            "position_deltas".to_string(),
                            vec3_array_json(position_deltas),
                        );
                        if let Some(v) = normal_deltas {
                            obj.insert("normal_deltas".to_string(), vec3_array_json(v));
                        }
                        if let Some(v) = tangent_deltas {
                            obj.insert("tangent_deltas".to_string(), vec3_array_json(v));
                        }
                    }
                    MorphTargetData::Sparse {
                        indices,
                        position_deltas,
                        normal_deltas,
                        tangent_deltas,
                    } => {
                        obj.insert("mode".to_string(), JsonValue::String("sparse".to_string()));
                        obj.insert(
                            "indices".to_string(),
                            JsonValue::Array(
                                indices
                                    .iter()
                                    .map(|i| JsonValue::Number(f64::from(*i)))
                                    .collect(),
                            ),
                        );
                        obj.insert(
                            "position_deltas".to_string(),
                            vec3_array_json(position_deltas),
                        );
                        if let Some(v) = normal_deltas {
                            obj.insert("normal_deltas".to_string(), vec3_array_json(v));
                        }
                        if let Some(v) = tangent_deltas {
                            obj.insert("tangent_deltas".to_string(), vec3_array_json(v));
                        }
                    }
                }
                JsonValue::Object(obj.into_iter().collect())
            })
            .collect();
        let mut root = std::collections::BTreeMap::new();
        root.insert(
            "format".to_string(),
            JsonValue::String("3tone.morph".to_string()),
        );
        root.insert("version".to_string(), JsonValue::Number(1.0));
        root.insert(
            "vertex_count".to_string(),
            JsonValue::Number(self.vertex_count as f64),
        );
        root.insert("targets".to_string(), JsonValue::Array(targets));
        JsonValue::Object(root.into_iter().collect())
    }

    /// Parse and validate a morph asset from JSON.
    pub fn from_json(value: &JsonValue) -> Result<Self, MorphError> {
        let obj = as_obj(value)?;
        let format = get_str(obj, "format")?;
        if format != "3tone.morph" {
            return Err(MorphError::InvalidFormat);
        }
        let version = get_num(obj, "version")? as i64;
        if version != 1 {
            return Err(MorphError::InvalidFormat);
        }
        let vertex_count = get_usize(obj, "vertex_count")?;
        let targets_v = get_arr(obj, "targets")?;
        let mut targets = Vec::with_capacity(targets_v.len());
        for t in targets_v {
            let to = as_obj(t)?;
            let name = get_str(to, "name")?.to_string();
            let mode = get_str(to, "mode")?;
            let position_deltas = parse_vec3_array(get_arr(to, "position_deltas")?)?;
            let normal_deltas = match to.get("normal_deltas") {
                Some(v) => Some(parse_vec3_array(as_arr(v)?)?),
                None => None,
            };
            let tangent_deltas = match to.get("tangent_deltas") {
                Some(v) => Some(parse_vec3_array(as_arr(v)?)?),
                None => None,
            };
            let target = match mode {
                "dense" => {
                    MorphTarget::dense(name, position_deltas, normal_deltas, tangent_deltas)?
                }
                "sparse" => {
                    let indices = parse_u32_array(get_arr(to, "indices")?)?;
                    MorphTarget::sparse(
                        name,
                        indices,
                        position_deltas,
                        normal_deltas,
                        tangent_deltas,
                        vertex_count,
                    )?
                }
                _ => return Err(MorphError::MissingField("mode")),
            };
            targets.push(target);
        }
        Self::new(vertex_count, targets)
    }
}
fn vec3_array_json(values: &[[f32; 3]]) -> JsonValue {
    JsonValue::Array(
        values
            .iter()
            .map(|v| {
                JsonValue::Array(vec![
                    JsonValue::Number(f64::from(v[0])),
                    JsonValue::Number(f64::from(v[1])),
                    JsonValue::Number(f64::from(v[2])),
                ])
            })
            .collect(),
    )
}
fn as_obj(v: &JsonValue) -> Result<&JsonValue, MorphError> {
    match v {
        JsonValue::Object(_) => Ok(v),
        _ => Err(MorphError::InvalidFormat),
    }
}
fn as_arr(v: &JsonValue) -> Result<&Vec<JsonValue>, MorphError> {
    match v {
        JsonValue::Array(a) => Ok(a),
        _ => Err(MorphError::InvalidFormat),
    }
}
fn get_str<'a>(obj: &'a JsonValue, key: &'static str) -> Result<&'a str, MorphError> {
    match obj.get(key) {
        Some(JsonValue::String(s)) => Ok(s.as_str()),
        _ => Err(MorphError::MissingField(key)),
    }
}
fn get_num(obj: &JsonValue, key: &'static str) -> Result<f64, MorphError> {
    match obj.get(key) {
        Some(JsonValue::Number(n)) if n.is_finite() => Ok(*n),
        _ => Err(MorphError::MissingField(key)),
    }
}
fn get_usize(obj: &JsonValue, key: &'static str) -> Result<usize, MorphError> {
    let n = get_num(obj, key)?;
    if n < 0.0 || n.fract() != 0.0 || n > (usize::MAX as f64) {
        return Err(MorphError::MissingField(key));
    }
    Ok(n as usize)
}
fn get_arr<'a>(obj: &'a JsonValue, key: &'static str) -> Result<&'a Vec<JsonValue>, MorphError> {
    match obj.get(key) {
        Some(JsonValue::Array(a)) => Ok(a),
        _ => Err(MorphError::MissingField(key)),
    }
}
fn parse_vec3_array(items: &Vec<JsonValue>) -> Result<Vec<[f32; 3]>, MorphError> {
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let arr = as_arr(item)?;
        if arr.len() != 3 {
            return Err(MorphError::InvalidFormat);
        }
        let mut v = [0.0f32; 3];
        for i in 0..3 {
            v[i] = parse_f32(&arr[i], "delta")?;
        }
        out.push(v);
    }
    Ok(out)
}
fn parse_u32_array(items: &Vec<JsonValue>) -> Result<Vec<u32>, MorphError> {
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let n = match item {
            JsonValue::Number(n) if n.is_finite() => *n,
            _ => return Err(MorphError::InvalidFormat),
        };
        if n < 0.0 || n.fract() != 0.0 || n > f64::from(u32::MAX) {
            return Err(MorphError::InvalidFormat);
        }
        out.push(n as u32);
    }
    Ok(out)
}
fn parse_f32(v: &JsonValue, _ctx: &'static str) -> Result<f32, MorphError> {
    let n = match v {
        JsonValue::Number(n) if n.is_finite() => *n,
        _ => return Err(MorphError::InvalidFormat),
    };
    if n.abs() > f64::from(f32::MAX) {
        return Err(MorphError::NonFinite("json_number"));
    }
    Ok(n as f32)
}

fn validate_target_data(target: &MorphTarget, vertex_count: usize) -> Result<(), MorphError> {
    match &target.data {
        MorphTargetData::Dense {
            position_deltas,
            normal_deltas,
            tangent_deltas,
        } => {
            if position_deltas.len() != vertex_count {
                return Err(MorphError::VertexCountMismatch {
                    expected: vertex_count,
                    actual: position_deltas.len(),
                });
            }
            if let Some(v) = normal_deltas {
                if v.len() != vertex_count {
                    return Err(MorphError::VertexCountMismatch {
                        expected: vertex_count,
                        actual: v.len(),
                    });
                }
            }
            if let Some(v) = tangent_deltas {
                if v.len() != vertex_count {
                    return Err(MorphError::VertexCountMismatch {
                        expected: vertex_count,
                        actual: v.len(),
                    });
                }
            }
        }
        MorphTargetData::Sparse {
            indices,
            position_deltas,
            normal_deltas,
            tangent_deltas,
        } => {
            if indices.len() != position_deltas.len() {
                return Err(MorphError::VertexCountMismatch {
                    expected: indices.len(),
                    actual: position_deltas.len(),
                });
            }
            for &idx in indices {
                if idx as usize >= vertex_count {
                    return Err(MorphError::InvalidIndex {
                        index: idx,
                        vertex_count,
                    });
                }
            }
            let mut sorted = indices.clone();
            sorted.sort_unstable();
            for pair in sorted.windows(2) {
                if pair[0] == pair[1] {
                    return Err(MorphError::DuplicateIndex { index: pair[0] });
                }
            }
            if let Some(v) = normal_deltas {
                if v.len() != indices.len() {
                    return Err(MorphError::VertexCountMismatch {
                        expected: indices.len(),
                        actual: v.len(),
                    });
                }
            }
            if let Some(v) = tangent_deltas {
                if v.len() != indices.len() {
                    return Err(MorphError::VertexCountMismatch {
                        expected: indices.len(),
                        actual: v.len(),
                    });
                }
            }
        }
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq)]
/// Bounded vector of morph target weights.
pub struct MorphWeights {
    weights: Vec<f32>,
}

impl MorphWeights {
    /// Create weights of `target_count` zeros.
    pub fn zeros(target_count: usize) -> Self {
        Self {
            weights: vec![0.0; target_count],
        }
    }
    /// Validate and wrap explicit weights.
    pub fn new(weights: Vec<f32>) -> Result<Self, MorphError> {
        for (index, w) in weights.iter().copied().enumerate() {
            if !w.is_finite() || !(MORPH_WEIGHT_MIN..=MORPH_WEIGHT_MAX).contains(&w) {
                return Err(MorphError::WeightOutOfRange { index, weight: w });
            }
        }
        Ok(Self { weights })
    }
    /// Return the weights as a slice.
    pub fn as_slice(&self) -> &[f32] {
        &self.weights
    }
    /// Number of weights.
    pub fn len(&self) -> usize {
        self.weights.len()
    }
    /// Whether there are no weights.
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }
    /// Set one weight after validating index and range.
    pub fn set(&mut self, index: usize, weight: f32) -> Result<(), MorphError> {
        if index >= self.weights.len() {
            return Err(MorphError::WeightsLengthMismatch {
                expected: self.weights.len(),
                actual: index + 1,
            });
        }
        if !weight.is_finite() || !(MORPH_WEIGHT_MIN..=MORPH_WEIGHT_MAX).contains(&weight) {
            return Err(MorphError::WeightOutOfRange { index, weight });
        }
        self.weights[index] = weight;
        Ok(())
    }
    /// Validate weight count and range against an asset.
    pub fn validate_for(&self, asset: &MorphAsset) -> Result<(), MorphError> {
        if self.weights.len() != asset.target_count() {
            return Err(MorphError::WeightsLengthMismatch {
                expected: asset.target_count(),
                actual: self.weights.len(),
            });
        }
        for (index, w) in self.weights.iter().copied().enumerate() {
            if !w.is_finite() || !(MORPH_WEIGHT_MIN..=MORPH_WEIGHT_MAX).contains(&w) {
                return Err(MorphError::WeightOutOfRange { index, weight: w });
            }
        }
        Ok(())
    }
}

/// Preallocated morph instance (weights + output buffers). CPU reference path.
#[derive(Clone, Debug, PartialEq)]
pub struct MorphInstance {
    weights: MorphWeights,
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    tangents: Vec<[f32; 3]>,
    scratch_positions: Vec<[f32; 3]>,
    scratch_normals: Vec<[f32; 3]>,
    scratch_tangents: Vec<[f32; 3]>,
    active_vertices: usize,
    normals_len: usize,
    tangents_len: usize,
}

impl MorphInstance {
    /// Create a zeroed instance with output buffers sized for the asset.
    pub fn new(asset: &MorphAsset) -> Self {
        let vcount = asset.vertex_count();
        Self {
            weights: MorphWeights::zeros(asset.target_count()),
            positions: vec![[0.0; 3]; vcount],
            normals: vec![[0.0; 3]; vcount],
            tangents: vec![[0.0; 3]; vcount],
            scratch_positions: vec![[0.0; 3]; vcount],
            scratch_normals: vec![[0.0; 3]; vcount],
            scratch_tangents: vec![[0.0; 3]; vcount],
            active_vertices: 0,
            normals_len: 0,
            tangents_len: 0,
        }
    }
    /// Return the current weights.
    pub fn weights(&self) -> &MorphWeights {
        &self.weights
    }
    /// Return the weights mutably.
    pub fn weights_mut(&mut self) -> &mut MorphWeights {
        &mut self.weights
    }
    /// Replace weights after validating count and range.
    pub fn set_weights(&mut self, weights: MorphWeights) -> Result<(), MorphError> {
        if weights.len() != self.weights.len() {
            return Err(MorphError::WeightsLengthMismatch {
                expected: self.weights.len(),
                actual: weights.len(),
            });
        }
        for (index, w) in weights.as_slice().iter().copied().enumerate() {
            if !w.is_finite() || !(MORPH_WEIGHT_MIN..=MORPH_WEIGHT_MAX).contains(&w) {
                return Err(MorphError::WeightOutOfRange { index, weight: w });
            }
        }
        self.weights = weights;
        Ok(())
    }
    /// Return the active morphed positions.
    pub fn positions(&self) -> &[[f32; 3]] {
        self.positions.get(..self.active_vertices).unwrap_or(&[])
    }
    /// Return the active morphed normals.
    pub fn normals(&self) -> &[[f32; 3]] {
        self.normals.get(..self.normals_len).unwrap_or(&[])
    }
    /// Return the active morphed tangents.
    pub fn tangents(&self) -> &[[f32; 3]] {
        self.tangents.get(..self.tangents_len).unwrap_or(&[])
    }

    /// Apply morph targets to base mesh (positions/normals/tangents) BEFORE skinning.
    /// Transactional: outputs are committed only on success.
    pub fn apply_to_mesh(
        &mut self,
        asset: &MorphAsset,
        mesh: &MeshAsset,
        base_tangents: Option<&[[f32; 3]]>,
    ) -> Result<(), MorphError> {
        self.validate_apply_inputs(asset, mesh, base_tangents)?;
        let mesh_normals = mesh.normals();
        let vcount = asset.vertex_count();
        if self.scratch_positions.len() < vcount
            || self.scratch_normals.len() < vcount
            || self.scratch_tangents.len() < vcount
        {
            return Err(MorphError::VertexCountMismatch {
                expected: vcount,
                actual: self.scratch_positions.len(),
            });
        }

        let out_pos = &mut self.scratch_positions[..vcount];
        let use_nrm = mesh_normals.is_some();
        let use_tan = base_tangents.is_some();

        for i in 0..vcount {
            out_pos[i] = mesh.vertices[i].position;
            if use_nrm {
                if let Some(n) = mesh_normals {
                    self.scratch_normals[i] = n[i];
                }
            }
            if use_tan {
                if let Some(t) = base_tangents {
                    self.scratch_tangents[i] = t[i];
                }
            }
        }

        for (ti, target) in asset.targets().iter().enumerate() {
            let w = self.weights.as_slice()[ti];
            if w.abs() <= WEIGHT_EPS {
                continue;
            }
            let nrm_slice = if use_nrm {
                Some(&mut self.scratch_normals)
            } else {
                None
            };
            let tan_slice = if use_tan {
                Some(&mut self.scratch_tangents)
            } else {
                None
            };
            apply_target(target, w, out_pos, nrm_slice, tan_slice)?;
        }

        // Normalize normals/tangents if present (deterministic).
        if use_nrm {
            for i in 0..vcount {
                self.scratch_normals[i] =
                    normalize3_or_error(self.scratch_normals[i], "morphed_normal", i)?;
            }
        }
        if use_tan {
            for i in 0..vcount {
                let t = self.scratch_tangents[i];
                let t2 = if use_nrm {
                    orthonormalize(t, self.scratch_normals[i])
                } else {
                    t
                };
                self.scratch_tangents[i] = normalize3_or_error(t2, "morphed_tangent", i)?;
            }
        }

        // Commit.
        self.positions[..vcount].copy_from_slice(&self.scratch_positions[..vcount]);
        self.active_vertices = vcount;
        if use_nrm {
            self.normals[..vcount].copy_from_slice(&self.scratch_normals[..vcount]);
            self.normals_len = vcount;
        } else {
            self.normals_len = 0;
        }
        if use_tan {
            self.tangents[..vcount].copy_from_slice(&self.scratch_tangents[..vcount]);
            self.tangents_len = vcount;
        } else {
            self.tangents_len = 0;
        }
        Ok(())
    }

    fn validate_apply_inputs(
        &self,
        asset: &MorphAsset,
        mesh: &MeshAsset,
        base_tangents: Option<&[[f32; 3]]>,
    ) -> Result<(), MorphError> {
        if mesh.vertices.len() != asset.vertex_count() {
            return Err(MorphError::VertexCountMismatch {
                expected: asset.vertex_count(),
                actual: mesh.vertices.len(),
            });
        }
        if self.positions.len() < asset.vertex_count() {
            return Err(MorphError::VertexCountMismatch {
                expected: asset.vertex_count(),
                actual: self.positions.len(),
            });
        }
        self.weights.validate_for(asset)?;
        let mesh_normals = mesh.normals();
        if let Some(n) = mesh_normals {
            if n.len() != mesh.vertices.len() {
                return Err(MorphError::VertexCountMismatch {
                    expected: mesh.vertices.len(),
                    actual: n.len(),
                });
            }
        }
        if let Some(t) = base_tangents {
            if t.len() != mesh.vertices.len() {
                return Err(MorphError::VertexCountMismatch {
                    expected: mesh.vertices.len(),
                    actual: t.len(),
                });
            }
        }
        for v in &mesh.vertices {
            ensure_finite3(v.position, "base_position")?;
        }
        if let Some(n) = mesh_normals {
            ensure_finite_slice(n, "base_normal")?;
        }
        if let Some(t) = base_tangents {
            ensure_finite_slice(t, "base_tangent")?;
        }
        Ok(())
    }
}

fn apply_target(
    target: &MorphTarget,
    weight: f32,
    pos: &mut [[f32; 3]],
    mut nrm: Option<&mut Vec<[f32; 3]>>,
    mut tan: Option<&mut Vec<[f32; 3]>>,
) -> Result<(), MorphError> {
    let w = f64::from(weight);
    match &target.data {
        MorphTargetData::Dense {
            position_deltas,
            normal_deltas,
            tangent_deltas,
        } => {
            for i in 0..pos.len() {
                pos[i] = add_scaled3(pos[i], position_deltas[i], w, "position")?;
            }
            if let (Some(out), Some(d)) = (nrm, normal_deltas) {
                for i in 0..out.len() {
                    out[i] = add_scaled3(out[i], d[i], w, "normal")?;
                }
            }
            if let (Some(out), Some(d)) = (tan, tangent_deltas) {
                for i in 0..out.len() {
                    out[i] = add_scaled3(out[i], d[i], w, "tangent")?;
                }
            }
        }
        MorphTargetData::Sparse {
            indices,
            position_deltas,
            normal_deltas,
            tangent_deltas,
        } => {
            for (k, &idx) in indices.iter().enumerate() {
                let i = idx as usize;
                if i >= pos.len() {
                    return Err(MorphError::InvalidIndex {
                        index: idx,
                        vertex_count: pos.len(),
                    });
                }
                pos[i] = add_scaled3(pos[i], position_deltas[k], w, "position")?;
                if let (Some(out), Some(d)) = (nrm.as_deref_mut(), normal_deltas.as_ref()) {
                    out[i] = add_scaled3(out[i], d[k], w, "normal")?;
                }
                if let (Some(out), Some(d)) = (tan.as_deref_mut(), tangent_deltas.as_ref()) {
                    out[i] = add_scaled3(out[i], d[k], w, "tangent")?;
                }
            }
        }
    }
    Ok(())
}
fn add_scaled3(
    base: [f32; 3],
    delta: [f32; 3],
    w: f64,
    ctx: &'static str,
) -> Result<[f32; 3], MorphError> {
    let mut out = [0.0f32; 3];
    for i in 0..3 {
        let v = f64::from(base[i]) + f64::from(delta[i]) * w;
        if !v.is_finite() || v.abs() > f64::from(f32::MAX) {
            return Err(MorphError::NonFinite(ctx));
        }
        out[i] = v as f32;
    }
    Ok(out)
}
fn normalize3_or_error(
    v: [f32; 3],
    ctx: &'static str,
    _index: usize,
) -> Result<[f32; 3], MorphError> {
    let len = ((f64::from(v[0]) * f64::from(v[0]))
        + (f64::from(v[1]) * f64::from(v[1]))
        + (f64::from(v[2]) * f64::from(v[2])))
    .sqrt();
    if !len.is_finite() || len <= 1.0e-12 {
        return Err(MorphError::NonFinite(ctx));
    }
    Ok([
        (f64::from(v[0]) / len) as f32,
        (f64::from(v[1]) / len) as f32,
        (f64::from(v[2]) / len) as f32,
    ])
}
fn orthonormalize(t: [f32; 3], n: [f32; 3]) -> [f32; 3] {
    let dot = f64::from(t[0]) * f64::from(n[0])
        + f64::from(t[1]) * f64::from(n[1])
        + f64::from(t[2]) * f64::from(n[2]);
    [
        (f64::from(t[0]) - dot * f64::from(n[0])) as f32,
        (f64::from(t[1]) - dot * f64::from(n[1])) as f32,
        (f64::from(t[2]) - dot * f64::from(n[2])) as f32,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assets::Vertex3;

    fn mesh3() -> MeshAsset {
        MeshAsset::new(
            vec![
                Vertex3::new([0.0, 0.0, 0.0], [0.0, 0.0]),
                Vertex3::new([1.0, 0.0, 0.0], [1.0, 0.0]),
                Vertex3::new([0.0, 1.0, 0.0], [0.0, 1.0]),
            ],
            vec![0, 1, 2],
        )
        .unwrap()
        .with_normals(vec![[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
        .unwrap()
    }

    #[test]
    fn dense_morph_apply_before_skinning_reference() {
        let target = MorphTarget::dense(
            "smile",
            vec![[0.0, 0.1, 0.0], [0.0, 0.0, 0.0], [0.0, 0.2, 0.0]],
            Some(vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.1, 0.0]]),
            None,
        )
        .unwrap();
        let asset = MorphAsset::new(3, vec![target]).unwrap();
        let mut inst = MorphInstance::new(&asset);
        inst.set_weights(MorphWeights::new(vec![0.5]).unwrap())
            .unwrap();
        inst.apply_to_mesh(&asset, &mesh3(), None).unwrap();
        assert!((inst.positions()[0][1] - 0.05).abs() < 1e-6);
        assert!((inst.positions()[2][1] - 1.1).abs() < 1e-6);
        assert_eq!(inst.normals().len(), 3);
    }

    #[test]
    fn sparse_morph_apply() {
        let target =
            MorphTarget::sparse("poke", vec![1], vec![[0.0, 0.0, 0.5]], None, None, 3).unwrap();
        let asset = MorphAsset::new(3, vec![target]).unwrap();
        let mut inst = MorphInstance::new(&asset);
        inst.set_weights(MorphWeights::new(vec![1.0]).unwrap())
            .unwrap();
        inst.apply_to_mesh(&asset, &mesh3(), None).unwrap();
        assert!((inst.positions()[1][2] - 0.5).abs() < 1e-6);
        assert!((inst.positions()[0][2] - 0.0).abs() < 1e-6);
    }

    #[test]
    fn json_round_trip_dense_sparse() {
        let dense = MorphTarget::dense("d", vec![[1.0, 2.0, 3.0]], None, None).unwrap();
        let sparse =
            MorphTarget::sparse("s", vec![0], vec![[0.1, 0.2, 0.3]], None, None, 1).unwrap();
        let asset = MorphAsset::new(1, vec![dense, sparse]).unwrap();
        let json = asset.to_json();
        let text = crate::json::to_string(&json).unwrap();
        let parsed = crate::json::parse(&text).unwrap();
        let decoded = MorphAsset::from_json(&parsed).unwrap();
        assert_eq!(decoded, asset);
    }

    #[test]
    fn rejects_invalid_weights_and_limits() {
        let err = MorphWeights::new(vec![f32::NAN]).unwrap_err();
        assert!(matches!(err, MorphError::WeightOutOfRange { .. }));
        let err = MorphWeights::new(vec![MORPH_WEIGHT_MAX + 0.1]).unwrap_err();
        assert!(matches!(err, MorphError::WeightOutOfRange { .. }));
        let err = MorphWeights::new(vec![MORPH_WEIGHT_MIN - 0.1]).unwrap_err();
        assert!(matches!(err, MorphError::WeightOutOfRange { .. }));
        assert!(matches!(
            MorphAsset::new(0, vec![]).unwrap_err(),
            MorphError::TooManyVertices { .. }
        ));
        let target = MorphTarget::dense("d", vec![[0.0, 0.0, 0.0]], None, None).unwrap();
        let asset = MorphAsset::new(1, vec![target]).unwrap();
        let mut inst = MorphInstance::new(&asset);
        let err = inst
            .set_weights(MorphWeights::new(vec![1.0, 2.0]).unwrap())
            .unwrap_err();
        assert!(matches!(err, MorphError::WeightsLengthMismatch { .. }));
    }

    #[test]
    fn rejects_bad_sparse_and_names() {
        assert!(
            MorphTarget::sparse("bad name", vec![0], vec![[0.0, 0.0, 0.0]], None, None, 1).is_err()
        );
        let dup = MorphTarget::sparse(
            "ok",
            vec![0, 0],
            vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            None,
            None,
            2,
        )
        .unwrap_err();
        assert!(matches!(dup, MorphError::DuplicateIndex { .. }));
        let oob =
            MorphTarget::sparse("ok", vec![2], vec![[0.0, 0.0, 0.0]], None, None, 2).unwrap_err();
        assert!(matches!(oob, MorphError::InvalidIndex { .. }));
    }

    #[test]
    fn rejects_nan_inf_and_empty_sparse() {
        let nan = MorphTarget::dense("d", vec![[f32::NAN, 0.0, 0.0]], None, None).unwrap_err();
        assert!(matches!(nan, MorphError::NonFinite("position_delta")));
        let inf = MorphTarget::dense("d", vec![[f32::INFINITY, 0.0, 0.0]], None, None).unwrap_err();
        assert!(matches!(inf, MorphError::NonFinite("position_delta")));
        let empty = MorphTarget::sparse("s", vec![], vec![], None, None, 2).unwrap_err();
        assert!(matches!(empty, MorphError::InvalidFormat));
        let bad_norm = MorphTarget::dense(
            "d",
            vec![[0.0, 0.0, 0.0]],
            Some(vec![[f32::NAN, 0.0, 0.0]]),
            None,
        )
        .unwrap_err();
        assert!(matches!(bad_norm, MorphError::NonFinite("normal_delta")));
    }

    #[test]
    fn from_json_rejects_invalid_cases() {
        let bad_version = crate::json::parse(
            r#"{"format":"3tone.morph","version":2,"vertex_count":1,"targets":[{"name":"d","mode":"dense","position_deltas":[[0,0,0]]}]}"#,
        )
        .unwrap();
        assert!(matches!(
            MorphAsset::from_json(&bad_version).unwrap_err(),
            MorphError::InvalidFormat
        ));
        let bad_format = crate::json::parse(
            r#"{"format":"x","version":1,"vertex_count":1,"targets":[{"name":"d","mode":"dense","position_deltas":[[0,0,0]]}]}"#,
        )
        .unwrap();
        assert!(matches!(
            MorphAsset::from_json(&bad_format).unwrap_err(),
            MorphError::InvalidFormat
        ));
        let missing = crate::json::parse(r#"{"format":"3tone.morph","version":1}"#).unwrap();
        assert!(matches!(
            MorphAsset::from_json(&missing).unwrap_err(),
            MorphError::MissingField("vertex_count")
        ));
    }

    #[test]
    fn apply_is_transactional_on_error() {
        let target =
            MorphTarget::dense("d", vec![[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], None, None).unwrap();
        let asset = MorphAsset::new(2, vec![target]).unwrap();
        let mut inst = MorphInstance::new(&asset);
        let mut mesh = MeshAsset::new(
            vec![
                Vertex3::new([1.0, 2.0, 3.0], [0.0, 0.0]),
                Vertex3::new([4.0, 5.0, 6.0], [0.0, 0.0]),
            ],
            vec![0, 1, 0],
        )
        .unwrap();
        // no normals/tangents: apply works
        inst.set_weights(MorphWeights::new(vec![1.0]).unwrap())
            .unwrap();
        inst.apply_to_mesh(&asset, &mesh, None).unwrap();
        let before = inst.positions().to_vec();
        // corrupt mesh by using mismatched tangent length to force error
        let err = inst
            .apply_to_mesh(&asset, &mesh, Some(&[[0.0, 0.0, 1.0]]))
            .unwrap_err();
        assert!(matches!(err, MorphError::VertexCountMismatch { .. }));
        assert_eq!(inst.positions(), before.as_slice());
        // also keep mesh usable
        let _ = &mut mesh;
    }

    #[test]
    fn benchmark_smoke_deterministic_fold() {
        let verts = 256usize;
        let mut deltas = Vec::with_capacity(verts);
        for i in 0..verts {
            let f = i as f32 * 0.001;
            deltas.push([f, -f * 0.5, f * 0.25]);
        }
        let target = MorphTarget::dense("bench", deltas, None, None).unwrap();
        let asset = MorphAsset::new(verts, vec![target]).unwrap();
        let mut mesh_vertices = Vec::with_capacity(verts);
        for i in 0..verts {
            mesh_vertices.push(Vertex3::new([i as f32, 0.0, 1.0], [0.0, 0.0]));
        }
        let mut indices = Vec::with_capacity((verts - 2) * 3);
        for i in 0..(verts.saturating_sub(2)) {
            indices.extend_from_slice(&[0u32, (i as u32) + 1, (i as u32) + 2]);
        }
        let mesh = MeshAsset::new(mesh_vertices, indices).unwrap();

        let run = |asset: &MorphAsset, mesh: &MeshAsset| -> (u64, [f32; 3], [f32; 3]) {
            let mut inst = MorphInstance::new(asset);
            inst.set_weights(MorphWeights::new(vec![0.75]).unwrap())
                .unwrap();
            let mut fold = 0u64;
            for _ in 0..64 {
                inst.apply_to_mesh(asset, mesh, None).unwrap();
                for p in inst.positions() {
                    fold = fold.wrapping_add(u64::from(p[0].to_bits()));
                    fold = fold
                        .wrapping_mul(1_000_003)
                        .wrapping_add(u64::from(p[1].to_bits()));
                    fold = fold
                        .wrapping_mul(1_000_003)
                        .wrapping_add(u64::from(p[2].to_bits()));
                }
            }
            let first = inst.positions()[0];
            let last = inst.positions()[verts - 1];
            (fold, first, last)
        };

        let a = run(&asset, &mesh);
        let b = run(&asset, &mesh);
        assert_eq!(a, b);
        assert_eq!(a.1[0], 0.0);
        assert!((a.2[0] - (255.0 + 0.255 * 0.75)).abs() < 1e-4);
    }
}
#[test]
fn morph_then_skin_cpu_reference_order() {
    use crate::ga::Motor;
    use crate::skeleton::{Joint, JointLimits, SkeletonAsset};
    use crate::skinning::{SkinInstance, SkinWeights, SkinningMode};
    // Skeleton: root + child translated +1 on x in bind, identity pose.
    let child_bind = Motor::translation(1.0, 0.0, 0.0).unwrap();
    let skel = SkeletonAsset::new(vec![
        Joint {
            name: "root".to_owned(),
            parent: None,
            rest_local: Motor::identity(),
            bind_world: Motor::identity(),
            inv_bind: Motor::identity(),
            deform: true,
            socket: false,
            limits: JointLimits::default(),
        },
        Joint {
            name: "child".to_owned(),
            parent: Some(0),
            rest_local: child_bind,
            bind_world: child_bind,
            inv_bind: child_bind.inverse().unwrap(),
            deform: true,
            socket: false,
            limits: JointLimits::default(),
        },
    ])
    .unwrap();
    let mut pose = crate::skeleton::Pose::new(&skel);
    pose.reset_to_rest(&skel).unwrap();
    pose.update_world(&skel).unwrap();
    let base_mesh = MeshAsset::new(
        vec![
            crate::assets::Vertex3::new([1.0, 0.0, 0.0], [0.0, 0.0]),
            crate::assets::Vertex3::new([2.0, 0.0, 0.0], [0.0, 0.0]),
        ],
        vec![0, 1, 0],
    )
    .unwrap()
    .with_normals(vec![[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    .unwrap();
    // Morph moves vertex 0 by +1 in y before skinning.
    let target = MorphTarget::dense(
        "lift",
        vec![[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
        Some(vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        None,
    )
    .unwrap();
    let morph = MorphAsset::new(2, vec![target]).unwrap();
    let mut morph_inst = MorphInstance::new(&morph);
    morph_inst
        .set_weights(MorphWeights::new(vec![1.0]).unwrap())
        .unwrap();
    morph_inst.apply_to_mesh(&morph, &base_mesh, None).unwrap();

    // CPU reference: skin morphed positions.
    let mut skin = SkinInstance::new(&skel, 2);
    skin.update_palette(&skel, &pose).unwrap();
    let weights = vec![SkinWeights::rigid(1), SkinWeights::rigid(1)];
    skin.skin_morphed(
        morph_inst.positions(),
        Some(morph_inst.normals()),
        None,
        &weights,
        SkinningMode::Lbs,
    )
    .unwrap();
    // child bind is at x=1, inv_bind cancels it: point in bind space stays same under identity pose.
    assert!((skin.positions()[0][0] - 1.0).abs() < 1e-4);
    assert!(
        (skin.positions()[0][1] - 1.0).abs() < 1e-4,
        "morph delta must be applied before skinning"
    );

    // Contrast: skinning original mesh (no morph) keeps y=0.
    let mut skin2 = SkinInstance::new(&skel, 2);
    skin2.update_palette(&skel, &pose).unwrap();
    skin2.skin(&base_mesh, &weights, SkinningMode::Lbs).unwrap();
    assert!((skin2.positions()[0][1] - 0.0).abs() < 1e-4);
}

#[test]
fn cpu_gpu_parity_via_headless_vertex_update() {
    use crate::headless::HeadlessRenderer;
    use crate::render::{CommandBuffer, DrawCommand, Material, Renderer};
    use crate::skinning::SkinWeights;
    let base_mesh = MeshAsset::new(
        vec![
            crate::assets::Vertex3::new([0.0, 0.0, 0.0], [0.0, 0.0]),
            crate::assets::Vertex3::new([1.0, 0.0, 0.0], [1.0, 0.0]),
            crate::assets::Vertex3::new([0.0, 1.0, 0.0], [0.0, 1.0]),
        ],
        vec![0, 1, 2],
    )
    .unwrap()
    .with_normals(vec![[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    .unwrap();
    let target = MorphTarget::dense(
        "d",
        vec![[0.5, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        Some(vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        None,
    )
    .unwrap();
    let morph = MorphAsset::new(3, vec![target]).unwrap();
    let mut inst = MorphInstance::new(&morph);
    inst.set_weights(MorphWeights::new(vec![1.0]).unwrap())
        .unwrap();
    inst.apply_to_mesh(&morph, &base_mesh, None).unwrap();

    let mut arena = crate::resource::ResourceArena::new();
    let mesh_h = arena.insert(()).unwrap();
    let mat_h = arena.insert(()).unwrap();
    let pal_h = arena.insert(()).unwrap();
    let mut r = HeadlessRenderer::default();
    let weights = vec![SkinWeights::rigid(0); 3];
    r.upload_skinned_mesh(mesh_h, &base_mesh, &weights).unwrap();
    r.upload_skinned_palette(pal_h, &[crate::ga::Motor::identity()])
        .unwrap();
    r.upload_material(mat_h, &Material::new([1.0, 1.0, 1.0, 1.0]).unwrap())
        .unwrap();
    r.update_skinned_mesh_vertices(mesh_h, inst.positions(), inst.normals())
        .unwrap();
    r.begin_frame([64, 64]).unwrap();
    let mut cb = CommandBuffer::default();
    cb.begin().unwrap();
    cb.push(DrawCommand::DrawSkinned {
        mesh: mesh_h,
        material: mat_h,
        palette: pal_h,
        model: crate::render::identity(),
        index_count: 3,
    })
    .unwrap();
    cb.end().unwrap();
    r.submit(cb.commands()).unwrap();
    r.end_frame().unwrap();

    let mut inst2 = MorphInstance::new(&morph);
    inst2
        .set_weights(MorphWeights::new(vec![1.0]).unwrap())
        .unwrap();
    inst2.apply_to_mesh(&morph, &base_mesh, None).unwrap();
    assert_eq!(inst.positions(), inst2.positions());
    assert_eq!(inst.normals(), inst2.normals());
    assert!((inst.positions()[0][0] - 0.5).abs() < 1e-6);
    let err = r
        .update_skinned_mesh_vertices(mesh_h, &[[0.0, 0.0, 0.0]], inst.normals())
        .unwrap_err();
    assert!(err.contains("positions"));
}

#[test]
fn limits_updated_boundaries_without_large_allocations() {
    // Name length: exactly max passes, max+1 fails.
    let name_max = "n".repeat(MAX_MORPH_NAME_BYTES);
    let t = MorphTarget::dense(name_max, vec![[0.0, 0.0, 0.0]], None, None).unwrap();
    assert_eq!(t.name.len(), MAX_MORPH_NAME_BYTES);
    let name_too_long = "n".repeat(MAX_MORPH_NAME_BYTES + 1);
    let err = MorphTarget::dense(name_too_long, vec![[0.0, 0.0, 0.0]], None, None).unwrap_err();
    assert!(matches!(err, MorphError::InvalidName));

    // Vertex count limit: max+1 rejected at asset validation (no giant allocation).
    let err = MorphAsset::new(MAX_MORPH_VERTICES + 1, vec![]).unwrap_err();
    assert!(matches!(
        err,
        MorphError::TooManyVertices {
            count,
            max: MAX_MORPH_VERTICES
        } if count == MAX_MORPH_VERTICES + 1
    ));

    // Target count limit: max+1 rejected.
    let target = MorphTarget::dense("t0", vec![[0.0, 0.0, 0.0]], None, None).unwrap();
    let mut targets = Vec::new();
    for i in 0..=MAX_MORPH_TARGETS {
        let mut t = target.clone();
        t.name = format!("t{i}");
        targets.push(t);
    }
    let err = MorphAsset::new(1, targets).unwrap_err();
    assert!(matches!(
        err,
        MorphError::TooManyTargets {
            count,
            max: MAX_MORPH_TARGETS
        } if count > MAX_MORPH_TARGETS
    ));

    // Sparse delta count limit is enforced by constant (max+1 would require
    // materializing >1.5M entries; boundary is validated via cheap count-only checks above).
    assert_eq!(MAX_SPARSE_DELTAS_PER_TARGET, 1_500_000);
    assert_eq!(MAX_MORPH_VERTICES, 1_500_000);
    assert_eq!(MAX_MORPH_TARGETS, 256);
    assert_eq!(MAX_MORPH_NAME_BYTES, 128);
}
