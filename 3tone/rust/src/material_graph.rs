//! Procedural material graphs: nodes produce scalar or color values that feed
//! exactly one `PbrOutput` node, which is converted into
//! [`PbrMaterialParams`] and then into a [`MaterialDesc`].
//!
//! # Semantics
//!
//! * Nodes are stored in a `Vec<GraphNode>` in topological order: every input
//!   index must be smaller than the node index, which forbids cycles by
//!   construction for graphs built through [`MaterialGraph::push_node`].
//! * Each [`MaterialOp`] declares its input arity and the required port kind
//!   (scalar or color) of every input slot.
//! * The graph must contain exactly one node with [`MaterialOp::PbrOutput`];
//!   that node consumes the graph output: input 0 is a color (base color),
//!   input 1 is a scalar (metallic), input 2 is a scalar (roughness), and
//!   input 3 is a scalar (emissive, replicated to RGB).
//! * Evaluation is deterministic: nodes are evaluated in index order, UV is
//!   an explicit parameter, and procedural ops (checker, gradients, noise)
//!   are pure functions of the UV.
//! * Persistence uses the strict OGON v1 codec through the shared
//!   [`crate::ogon`] parser; JSON input is rejected.

use std::collections::BTreeMap;
use std::fmt;

use crate::assets::{AssetError, TextureAsset};
use crate::image::{self, ImageError};
use crate::material::{
    MaterialDesc, MaterialError, PbrMaterialError, PbrMaterialParams, MAX_NAME_LEN, MAX_OGON_BYTES,
};
use crate::ogon::{
    OgonDocument, OgonError, OgonGraph, OgonMetadata, OgonNode, OgonValue, OGON_VERSION,
};

/// Canonical OGON format identifier for material graphs.
pub const MATERIAL_GRAPH_OGON_FORMAT: &str = "3tone.material.graph";
/// Canonical OGON schema version string for material graphs.
pub const MATERIAL_GRAPH_OGON_SCHEMA: &str = "1";
/// OGON node type name used for material graph nodes.
pub const GRAPH_NODE_TYPE: &str = "MaterialGraphNode";
/// Maximum number of nodes in a material graph.
pub const MAX_MATERIAL_GRAPH_NODES: usize = 1024;
/// Maximum number of input connections on a single node.
pub const MAX_NODE_INPUTS: usize = 4;
/// Maximum DAG depth (longest chain of nodes).
pub const MAX_GRAPH_DEPTH: usize = 64;
/// Minimum preview size in pixels.
pub const MIN_PREVIEW_SIZE: u32 = 64;
/// Maximum preview size in pixels.
pub const MAX_PREVIEW_SIZE: u32 = 1024;
/// Maximum preview pixel count.
pub const MAX_PREVIEW_PIXELS: usize = 1_048_576;

/// Typed errors produced by material graph construction, validation,
/// evaluation, baking, and OGON persistence.
#[derive(Debug)]
pub enum MaterialGraphError {
    /// The graph violates a structural rule.
    InvalidGraph(String),
    /// A node input would create a cycle in the node ordering.
    Cycle,
    /// An input references a node index that does not exist.
    UnknownInput { node: usize, input: usize },
    /// An input's source node output kind does not match the required kind.
    TypeMismatch {
        /// Node that owns the input.
        node: usize,
        /// Input slot index.
        input: usize,
        /// Required port kind name.
        expected: &'static str,
        /// Actual source node output kind name.
        actual: &'static str,
    },
    /// A floating-point value is NaN or infinite.
    NonFinite { node: usize, field: &'static str },
    /// A floating-point value is outside the allowed range.
    OutOfRange {
        /// Node that owns the value.
        node: usize,
        /// Field name used in messages.
        field: &'static str,
        /// Offending value.
        value: f32,
    },
    /// A graph or node limit was exceeded.
    LimitExceeded(String),
    /// The graph does not contain exactly one `PbrOutput` node.
    MissingPbrOutput,
    /// The graph contains more than one `PbrOutput` node.
    MultiplePbrOutput,
    /// A PBR parameter validation error.
    Pbr(PbrMaterialError),
    /// A material error (for example a rejected material name).
    Material(MaterialError),
    /// A texture asset construction error.
    Asset(AssetError),
    /// A PNG encoding error.
    Image(ImageError),
    /// An OGON parse or serialization error.
    Ogon(OgonError),
    /// JSON input was supplied to the OGON-only entry point.
    JsonNotAllowed,
    /// The evaluation UV coordinate is NaN or infinite.
    UvNotFinite,
    /// The OGON metadata `format` is not [`MATERIAL_GRAPH_OGON_FORMAT`].
    UnsupportedOgonFormat(String),
    /// The OGON metadata `schema` is not [`MATERIAL_GRAPH_OGON_SCHEMA`].
    UnsupportedOgonSchema(String),
}

impl fmt::Display for MaterialGraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidGraph(message) => write!(f, "invalid material graph: {message}"),
            Self::Cycle => f.write_str("material graph would create a cycle"),
            Self::UnknownInput { node, input } => {
                write!(f, "node {node} input {input} references an unknown node")
            }
            Self::TypeMismatch {
                node,
                input,
                expected,
                actual,
            } => write!(
                f,
                "node {node} input {input} expects {expected} but node provides {actual}"
            ),
            Self::NonFinite { node, field } => {
                write!(f, "node {node} field '{field}' must be finite")
            }
            Self::OutOfRange { node, field, value } => write!(
                f,
                "node {node} field '{field}' value {value} is out of range"
            ),
            Self::LimitExceeded(message) => {
                write!(f, "material graph limit exceeded: {message}")
            }
            Self::MissingPbrOutput | Self::MultiplePbrOutput => {
                write!(f, "material graph must contain exactly one PbrOutput node")
            }
            Self::Pbr(error) => write!(f, "PBR parameter error: {error}"),
            Self::Material(error) => write!(f, "material error: {error}"),
            Self::Asset(error) => write!(f, "asset error: {error}"),
            Self::Image(error) => write!(f, "image error: {error}"),
            Self::Ogon(error) => write!(f, "OGON error: {error}"),
            Self::JsonNotAllowed => {
                f.write_str("JSON is not accepted by the material graph OGON codec")
            }
            Self::UvNotFinite => f.write_str("evaluation uv must be finite"),
            Self::UnsupportedOgonFormat(format) => {
                write!(f, "unsupported material graph OGON format '{format}'")
            }
            Self::UnsupportedOgonSchema(schema) => {
                write!(f, "unsupported material graph OGON schema '{schema}'")
            }
        }
    }
}

impl std::error::Error for MaterialGraphError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Pbr(error) => Some(error),
            Self::Material(error) => Some(error),
            Self::Asset(error) => Some(error),
            Self::Image(error) => Some(error),
            Self::Ogon(error) => Some(error),
            _ => None,
        }
    }
}

impl From<PbrMaterialError> for MaterialGraphError {
    fn from(error: PbrMaterialError) -> Self {
        Self::Pbr(error)
    }
}

impl From<MaterialError> for MaterialGraphError {
    fn from(error: MaterialError) -> Self {
        Self::Material(error)
    }
}

impl From<AssetError> for MaterialGraphError {
    fn from(error: AssetError) -> Self {
        Self::Asset(error)
    }
}

impl From<ImageError> for MaterialGraphError {
    fn from(error: ImageError) -> Self {
        Self::Image(error)
    }
}

impl From<OgonError> for MaterialGraphError {
    fn from(error: OgonError) -> Self {
        Self::Ogon(error)
    }
}

/// Output port kind produced by a node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PortKind {
    /// Scalar output (one `f32` component).
    Scalar,
    /// Color output (RGBA, four `f32` components).
    Color,
}

impl PortKind {
    /// Stable name used in typed errors.
    fn as_str(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Color => "color",
        }
    }
}

/// A computed node value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NodeValue {
    /// Scalar value.
    Scalar(f32),
    /// Color value (RGBA).
    Color([f32; 4]),
}

impl NodeValue {
    /// Output port kind of this value.
    fn kind(&self) -> PortKind {
        match self {
            Self::Scalar(_) => PortKind::Scalar,
            Self::Color(_) => PortKind::Color,
        }
    }
}

/// A material graph node: an op plus the indices of its input sources.
#[derive(Clone, Debug, PartialEq)]
pub struct GraphNode {
    /// The op that produces this node's output.
    pub op: MaterialOp,
    /// Input source node indices, in input slot order.
    pub inputs: Vec<usize>,
}

impl GraphNode {
    /// Check that the declared input count matches the op arity.
    fn validate_arity(&self, index: usize) -> Result<(), MaterialGraphError> {
        let expected = self.op.input_count();
        if self.inputs.len() != expected {
            return Err(MaterialGraphError::InvalidGraph(format!(
                "node {index} (op {}) expects {expected} input(s) but has {}",
                self.op.op_name(),
                self.inputs.len()
            )));
        }
        Ok(())
    }
}

/// A material graph node op.
#[derive(Clone, Debug, PartialEq)]
pub enum MaterialOp {
    /// Constant RGBA color.
    ConstantColor([f32; 4]),
    /// Constant scalar.
    ConstantScalar(f32),
    /// Checker pattern over the evaluation UV.
    Checker {
        /// Checker cell scale (must be positive).
        cell_scale: f32,
        /// Color for even checker cells.
        color_a: [f32; 4],
        /// Color for odd checker cells.
        color_b: [f32; 4],
    },
    /// Gradient along the U axis (UV coordinate as scalar).
    GradientU,
    /// Gradient along the V axis (UV coordinate as scalar).
    GradientV,
    /// Deterministic value noise over the evaluation UV.
    Noise {
        /// Noise scale (must be positive).
        scale: f32,
        /// Optional deterministic seed.
        seed: Option<u64>,
    },
    /// Mix of two scalar inputs with a constant factor.
    Mix {
        /// Mix factor in `[0, 1]`.
        factor: f32,
    },
    /// Product of two scalar inputs.
    Multiply,
    /// Sum of two scalar inputs.
    Add,
    /// Clamp a scalar input to `[0, 1]`.
    Clamp01,
    /// Expand a scalar input into a color `[s, s, s, 1]`.
    ScalarToColor,
    /// Graph output node; consumes four inputs.
    PbrOutput,
}

impl MaterialOp {
    /// Number of input connections required by this op.
    #[must_use]
    pub fn input_count(&self) -> usize {
        self.required_input_kinds().len()
    }

    /// Required port kind for every input slot, in input order.
    fn required_input_kinds(&self) -> &'static [PortKind] {
        match self {
            Self::ConstantColor(_)
            | Self::ConstantScalar(_)
            | Self::Checker { .. }
            | Self::GradientU
            | Self::GradientV
            | Self::Noise { .. } => &[],
            Self::Mix { .. } | Self::Multiply | Self::Add => &[PortKind::Scalar, PortKind::Scalar],
            Self::Clamp01 | Self::ScalarToColor => &[PortKind::Scalar],
            Self::PbrOutput => &[
                PortKind::Color,
                PortKind::Scalar,
                PortKind::Scalar,
                PortKind::Scalar,
            ],
        }
    }

    /// Output port kind, or `None` for the graph output node.
    fn output_kind(&self) -> Option<PortKind> {
        match self {
            Self::ConstantColor(_) | Self::Checker { .. } | Self::ScalarToColor => {
                Some(PortKind::Color)
            }
            Self::ConstantScalar(_)
            | Self::GradientU
            | Self::GradientV
            | Self::Noise { .. }
            | Self::Mix { .. }
            | Self::Multiply
            | Self::Add
            | Self::Clamp01 => Some(PortKind::Scalar),
            Self::PbrOutput => None,
        }
    }

    /// Stable op name used by the OGON codec.
    #[must_use]
    pub fn op_name(&self) -> &'static str {
        match self {
            Self::ConstantColor(_) => "ConstantColor",
            Self::ConstantScalar(_) => "ConstantScalar",
            Self::Checker { .. } => "Checker",
            Self::GradientU => "GradientU",
            Self::GradientV => "GradientV",
            Self::Noise { .. } => "Noise",
            Self::Mix { .. } => "Mix",
            Self::Multiply => "Multiply",
            Self::Add => "Add",
            Self::Clamp01 => "Clamp01",
            Self::ScalarToColor => "ScalarToColor",
            Self::PbrOutput => "PbrOutput",
        }
    }

    /// Validate op parameters for a node at `index`.
    fn validate(&self, index: usize) -> Result<(), MaterialGraphError> {
        match self {
            Self::ConstantColor(color) => ensure_unit_color(color, index)?,
            Self::ConstantScalar(value) => ensure_finite(*value, index, "value")?,
            Self::Checker {
                cell_scale,
                color_a,
                color_b,
            } => {
                ensure_positive(*cell_scale, index, "cell_scale")?;
                ensure_unit_color(color_a, index)?;
                ensure_unit_color(color_b, index)?;
            }
            Self::Noise { scale, .. } => ensure_positive(*scale, index, "scale")?,
            Self::Mix { factor } => {
                ensure_finite(*factor, index, "factor")?;
                ensure_unit_interval(*factor, index, "factor")?;
            }
            _ => {}
        }
        Ok(())
    }
}

fn ensure_finite(value: f32, node: usize, field: &'static str) -> Result<(), MaterialGraphError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(MaterialGraphError::NonFinite { node, field })
    }
}

fn ensure_unit_interval(
    value: f32,
    node: usize,
    field: &'static str,
) -> Result<(), MaterialGraphError> {
    if !value.is_finite() {
        return Err(MaterialGraphError::NonFinite { node, field });
    }
    if !(0.0..=1.0).contains(&value) {
        return Err(MaterialGraphError::OutOfRange { node, field, value });
    }
    Ok(())
}

fn ensure_unit_color(color: &[f32; 4], index: usize) -> Result<(), MaterialGraphError> {
    for slot in 0..4 {
        ensure_unit_interval(color[slot], index, "color")?;
    }
    Ok(())
}

fn ensure_positive(value: f32, node: usize, field: &'static str) -> Result<(), MaterialGraphError> {
    if !value.is_finite() {
        return Err(MaterialGraphError::NonFinite { node, field });
    }
    if value <= 0.0 {
        return Err(MaterialGraphError::OutOfRange { node, field, value });
    }
    Ok(())
}

/// A material graph.
#[derive(Clone, Debug)]
pub struct MaterialGraph {
    name: String,
    nodes: Vec<GraphNode>,
}

impl MaterialGraph {
    /// Create an empty graph with a validated name.
    pub fn new(name: impl Into<String>) -> Result<Self, MaterialGraphError> {
        let name = name.into();
        validate_graph_name(&name)?;
        Ok(Self {
            name,
            nodes: Vec::new(),
        })
    }

    /// Graph name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Nodes in index (topological) order.
    #[must_use]
    pub fn nodes(&self) -> &[GraphNode] {
        &self.nodes
    }

    /// Look up a node by index.
    #[must_use]
    pub fn node(&self, index: usize) -> Option<&GraphNode> {
        self.nodes.get(index)
    }

    /// Number of nodes.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Append a node after validating its op parameters, arity, and input
    /// indices (every input must already exist).
    pub fn push_node(&mut self, node: GraphNode) -> Result<(), MaterialGraphError> {
        if self.nodes.len() >= MAX_MATERIAL_GRAPH_NODES {
            return Err(MaterialGraphError::LimitExceeded(format!(
                "node count {} exceeds maximum {MAX_MATERIAL_GRAPH_NODES}",
                self.nodes.len()
            )));
        }
        let index = self.nodes.len();
        node.op.validate(index)?;
        node.validate_arity(index)?;
        for &input in &node.inputs {
            if input >= index {
                return Err(MaterialGraphError::UnknownInput { node: index, input });
            }
        }
        self.nodes.push(node);
        Ok(())
    }

    /// Validate name, node parameters, input indices, input types, the
    /// single `PbrOutput` requirement, and the depth limit.
    pub fn validate(&self) -> Result<(), MaterialGraphError> {
        validate_graph_name(&self.name)?;
        if self.nodes.len() > MAX_MATERIAL_GRAPH_NODES {
            return Err(MaterialGraphError::LimitExceeded(format!(
                "node count {} exceeds maximum {MAX_MATERIAL_GRAPH_NODES}",
                self.nodes.len()
            )));
        }
        for (index, node) in self.nodes.iter().enumerate() {
            node.op.validate(index)?;
            node.validate_arity(index)?;
            for (slot, &input) in node.inputs.iter().enumerate() {
                if input >= self.nodes.len() {
                    return Err(MaterialGraphError::UnknownInput { node: index, input });
                }
                if input >= index {
                    return Err(MaterialGraphError::Cycle);
                }
                let source_node = &self.nodes[input];
                let Some(source_kind) = source_node.op.output_kind() else {
                    return Err(MaterialGraphError::InvalidGraph(format!(
                        "node {index} input {slot} uses the PbrOutput node as a source"
                    )));
                };
                let expected = node.op.required_input_kinds()[slot];
                if source_kind != expected {
                    return Err(MaterialGraphError::TypeMismatch {
                        node: index,
                        input: slot,
                        expected: expected.as_str(),
                        actual: source_kind.as_str(),
                    });
                }
            }
        }
        let output_count = self
            .nodes
            .iter()
            .filter(|node| matches!(node.op, MaterialOp::PbrOutput))
            .count();
        if output_count == 0 {
            return Err(MaterialGraphError::MissingPbrOutput);
        }
        if output_count > 1 {
            return Err(MaterialGraphError::MultiplePbrOutput);
        }
        let mut depth = vec![0_usize; self.nodes.len()];
        for (index, node) in self.nodes.iter().enumerate() {
            let mut node_depth = 0_usize;
            for &input in &node.inputs {
                node_depth = node_depth.max(depth[input].saturating_add(1));
            }
            if node_depth > MAX_GRAPH_DEPTH {
                return Err(MaterialGraphError::LimitExceeded(format!(
                    "node depth {node_depth} at node {index} exceeds maximum {MAX_GRAPH_DEPTH}"
                )));
            }
            depth[index] = node_depth;
        }
        Ok(())
    }

    /// Index of the single `PbrOutput` node.
    pub fn output_index(&self) -> Result<usize, MaterialGraphError> {
        let mut found: Option<usize> = None;
        for (index, node) in self.nodes.iter().enumerate() {
            if matches!(node.op, MaterialOp::PbrOutput) {
                if found.is_some() {
                    return Err(MaterialGraphError::MultiplePbrOutput);
                }
                found = Some(index);
            }
        }
        match found {
            Some(index) => Ok(index),
            None => Err(MaterialGraphError::MissingPbrOutput),
        }
    }

    /// The single `PbrOutput` node.
    pub fn output_node(&self) -> Result<&GraphNode, MaterialGraphError> {
        let index = self.output_index()?;
        Ok(&self.nodes[index])
    }
}

fn validate_graph_name(name: &str) -> Result<(), MaterialGraphError> {
    if name.is_empty() {
        return Err(MaterialGraphError::InvalidGraph(
            "graph name must not be empty".to_owned(),
        ));
    }
    if name.len() > MAX_NAME_LEN {
        return Err(MaterialGraphError::InvalidGraph(format!(
            "graph name exceeds the {MAX_NAME_LEN}-byte limit"
        )));
    }
    for character in name.chars() {
        if !(character.is_ascii_alphanumeric() || matches!(character, '_' | '.' | '-')) {
            return Err(MaterialGraphError::InvalidGraph(format!(
                "graph name contains invalid character {character:?}"
            )));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Evaluation helpers
// ---------------------------------------------------------------------------

fn required_input_value(
    values: &[Option<NodeValue>],
    index: usize,
) -> Result<NodeValue, MaterialGraphError> {
    match values.get(index) {
        Some(Some(value)) => Ok(*value),
        Some(None) => Err(MaterialGraphError::InvalidGraph(format!(
            "node input source {index} was not evaluated"
        ))),
        None => Err(MaterialGraphError::UnknownInput {
            node: index,
            input: index,
        }),
    }
}

fn scalar_input(
    inputs: &[NodeValue],
    slot: usize,
    node_index: usize,
) -> Result<f32, MaterialGraphError> {
    match &inputs[slot] {
        NodeValue::Scalar(value) => Ok(*value),
        NodeValue::Color(_) => Err(MaterialGraphError::TypeMismatch {
            node: node_index,
            input: slot,
            expected: PortKind::Scalar.as_str(),
            actual: PortKind::Color.as_str(),
        }),
    }
}

fn ensure_finite_scalar(
    value: f32,
    node_index: usize,
    field: &'static str,
) -> Result<f32, MaterialGraphError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(MaterialGraphError::NonFinite {
            node: node_index,
            field,
        })
    }
}

fn checker_pattern(uv: [f32; 2], cell_scale: f32) -> bool {
    let cell_x = (uv[0] * cell_scale).floor() as i64;
    let cell_y = (uv[1] * cell_scale).floor() as i64;
    (cell_x + cell_y) % 2 == 0
}

fn mix_hash(mut hash: u64) -> u64 {
    hash ^= hash >> 30;
    hash = hash.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    hash ^= hash >> 27;
    hash = hash.wrapping_mul(0x94D0_49BB_1331_11EB);
    hash ^= hash >> 31;
    hash
}

fn noise_value(uv: [f32; 2], scale: f32, seed: u64) -> f32 {
    let mut hash: u64 = seed
        .wrapping_add(u64::from(uv[0].to_bits()))
        .wrapping_add(u64::from(uv[1].to_bits()))
        .wrapping_add(u64::from(scale.to_bits()));
    hash = mix_hash(hash);
    ((hash >> 32) as f64 / 4_294_967_295.0) as f32
}

impl MaterialGraph {
    /// Reject NaN or infinite UV coordinates.
    fn check_uv(uv: [f32; 2]) -> Result<(), MaterialGraphError> {
        for value in uv {
            if !value.is_finite() {
                return Err(MaterialGraphError::UvNotFinite);
            }
        }
        Ok(())
    }

    /// Evaluate every non-output node in index order.
    fn evaluate_nodes(&self, uv: [f32; 2]) -> Result<Vec<Option<NodeValue>>, MaterialGraphError> {
        let mut values: Vec<Option<NodeValue>> = vec![None; self.nodes.len()];
        for (index, node) in self.nodes.iter().enumerate() {
            if matches!(node.op, MaterialOp::PbrOutput) {
                continue;
            }
            let mut inputs: Vec<NodeValue> = Vec::with_capacity(node.inputs.len());
            for (slot, &source) in node.inputs.iter().enumerate() {
                let value = required_input_value(&values, source)?;
                let expected = node.op.required_input_kinds()[slot];
                if value.kind() != expected {
                    return Err(MaterialGraphError::TypeMismatch {
                        node: index,
                        input: slot,
                        expected: expected.as_str(),
                        actual: value.kind().as_str(),
                    });
                }
                inputs.push(value);
            }
            let value = Self::evaluate_node(node, index, &inputs, uv)?;
            values[index] = Some(value);
        }
        Ok(values)
    }

    /// Evaluate a single node from its input values and UV.
    fn evaluate_node(
        node: &GraphNode,
        node_index: usize,
        inputs: &[NodeValue],
        uv: [f32; 2],
    ) -> Result<NodeValue, MaterialGraphError> {
        match &node.op {
            MaterialOp::ConstantColor(color) => Ok(NodeValue::Color(*color)),
            MaterialOp::ConstantScalar(value) => Ok(NodeValue::Scalar(*value)),
            MaterialOp::Checker {
                cell_scale,
                color_a,
                color_b,
            } => {
                let pick_color_a = checker_pattern(uv, *cell_scale);
                Ok(NodeValue::Color(if pick_color_a {
                    *color_a
                } else {
                    *color_b
                }))
            }
            MaterialOp::GradientU => Ok(NodeValue::Scalar(uv[0])),
            MaterialOp::GradientV => Ok(NodeValue::Scalar(uv[1])),
            MaterialOp::Noise { scale, seed } => {
                let seed = match seed {
                    Some(seed) => *seed,
                    None => 0,
                };
                Ok(NodeValue::Scalar(noise_value(uv, *scale, seed)))
            }
            MaterialOp::Mix { factor } => {
                let a = scalar_input(inputs, 0, node_index)?;
                let b = scalar_input(inputs, 1, node_index)?;
                let result = (1.0 - factor) * a + factor * b;
                Ok(NodeValue::Scalar(ensure_finite_scalar(
                    result, node_index, "mix",
                )?))
            }
            MaterialOp::Multiply => {
                let a = scalar_input(inputs, 0, node_index)?;
                let b = scalar_input(inputs, 1, node_index)?;
                let result = a * b;
                Ok(NodeValue::Scalar(ensure_finite_scalar(
                    result, node_index, "multiply",
                )?))
            }
            MaterialOp::Add => {
                let a = scalar_input(inputs, 0, node_index)?;
                let b = scalar_input(inputs, 1, node_index)?;
                let result = a + b;
                Ok(NodeValue::Scalar(ensure_finite_scalar(
                    result, node_index, "add",
                )?))
            }
            MaterialOp::Clamp01 => {
                let value = scalar_input(inputs, 0, node_index)?;
                Ok(NodeValue::Scalar(value.clamp(0.0, 1.0)))
            }
            MaterialOp::ScalarToColor => {
                let value = scalar_input(inputs, 0, node_index)?;
                Ok(NodeValue::Color([value, value, value, 1.0]))
            }
            MaterialOp::PbrOutput => Err(MaterialGraphError::InvalidGraph(
                "the PbrOutput node has no evaluated value".to_owned(),
            )),
        }
    }

    /// Extract the four `PbrOutput` inputs from the evaluated node values.
    fn pbr_output_inputs(
        &self,
        values: &[Option<NodeValue>],
        output: usize,
    ) -> Result<([f32; 4], f32, f32, f32), MaterialGraphError> {
        let node = &self.nodes[output];
        if node.inputs.len() != 4 {
            return Err(MaterialGraphError::InvalidGraph(format!(
                "node {output} (PbrOutput) expects 4 inputs, got {}",
                node.inputs.len()
            )));
        }
        let base_color = match required_input_value(values, node.inputs[0])? {
            NodeValue::Color(color) => color,
            NodeValue::Scalar(_) => {
                return Err(MaterialGraphError::TypeMismatch {
                    node: output,
                    input: 0,
                    expected: PortKind::Color.as_str(),
                    actual: PortKind::Scalar.as_str(),
                })
            }
        };
        let metallic = match required_input_value(values, node.inputs[1])? {
            NodeValue::Scalar(value) => value,
            NodeValue::Color(_) => {
                return Err(MaterialGraphError::TypeMismatch {
                    node: output,
                    input: 1,
                    expected: PortKind::Scalar.as_str(),
                    actual: PortKind::Color.as_str(),
                })
            }
        };
        let roughness = match required_input_value(values, node.inputs[2])? {
            NodeValue::Scalar(value) => value,
            NodeValue::Color(_) => {
                return Err(MaterialGraphError::TypeMismatch {
                    node: output,
                    input: 2,
                    expected: PortKind::Scalar.as_str(),
                    actual: PortKind::Color.as_str(),
                })
            }
        };
        let emissive = match required_input_value(values, node.inputs[3])? {
            NodeValue::Scalar(value) => value,
            NodeValue::Color(_) => {
                return Err(MaterialGraphError::TypeMismatch {
                    node: output,
                    input: 3,
                    expected: PortKind::Scalar.as_str(),
                    actual: PortKind::Color.as_str(),
                })
            }
        };
        Ok((base_color, metallic, roughness, emissive))
    }
}

impl MaterialGraph {
    /// Evaluate the graph color: the base color of the `PbrOutput` node.
    ///
    /// The returned RGBA components are checked to be finite and inside
    /// `[0, 1]`.
    pub fn evaluate_color(&self, uv: [f32; 2]) -> Result<[f32; 4], MaterialGraphError> {
        Self::check_uv(uv)?;
        self.validate()?;
        let values = self.evaluate_nodes(uv)?;
        let output = self.output_index()?;
        let (base_color, _, _, _) = self.pbr_output_inputs(&values, output)?;
        for value in base_color {
            if !value.is_finite() {
                return Err(MaterialGraphError::NonFinite {
                    node: output,
                    field: "base_color",
                });
            }
            if !(0.0..=1.0).contains(&value) {
                return Err(MaterialGraphError::OutOfRange {
                    node: output,
                    field: "base_color",
                    value,
                });
            }
        }
        Ok(base_color)
    }

    /// Evaluate the graph at `uv` and produce validated PBR params.
    ///
    /// The `PbrOutput` inputs are a color (base color) and three scalars
    /// (metallic, roughness, emissive); the emissive scalar is replicated
    /// to RGB. The result is validated through
    /// [`PbrMaterialParams::validate`].
    pub fn evaluate_pbr(&self, uv: [f32; 2]) -> Result<PbrMaterialParams, MaterialGraphError> {
        Self::check_uv(uv)?;
        self.validate()?;
        let values = self.evaluate_nodes(uv)?;
        let output = self.output_index()?;
        let (base_color, metallic, roughness, emissive) =
            self.pbr_output_inputs(&values, output)?;
        let params = PbrMaterialParams {
            base_color,
            metallic,
            roughness,
            emissive: [emissive, emissive, emissive],
            normal_scale: None,
            occlusion_strength: None,
        };
        params.validate()?;
        Ok(params)
    }

    /// Evaluate a constant graph: PBR params at UV `[0, 0]`.
    pub fn evaluate_uniform(&self) -> Result<PbrMaterialParams, MaterialGraphError> {
        self.evaluate_pbr([0.0, 0.0])
    }

    /// Convert the graph into a [`MaterialDesc`] named `name`.
    ///
    /// The graph is evaluated at UV `[0, 0]` (its constant parameters are
    /// independent of UV), and the resulting `PbrMaterialParams` are
    /// installed into the material through
    /// [`PbrMaterialParams::apply_to`].
    pub fn to_material_desc(
        &self,
        name: impl Into<String>,
    ) -> Result<MaterialDesc, MaterialGraphError> {
        let params = self.evaluate_uniform()?;
        let mut material = MaterialDesc::new(name).map_err(MaterialGraphError::Material)?;
        params
            .apply_to(&mut material)
            .map_err(MaterialGraphError::Pbr)?;
        Ok(material)
    }
}

fn validate_preview_size(size: u32) -> Result<u32, MaterialGraphError> {
    if !(MIN_PREVIEW_SIZE..=MAX_PREVIEW_SIZE).contains(&size) {
        return Err(MaterialGraphError::LimitExceeded(format!(
            "preview size {size} is outside the supported range {MIN_PREVIEW_SIZE}..={MAX_PREVIEW_SIZE}"
        )));
    }
    Ok(size)
}

fn float_to_u8(value: f32) -> u8 {
    let scaled = value * 255.0;
    if scaled >= 255.0 {
        255
    } else {
        scaled as u8
    }
}

impl MaterialGraph {
    /// Bake a square preview of `size` pixels (sizes `64..=1024`).
    ///
    /// Each pixel is sampled at its UV coordinate in `(0, 1)`; the pixel
    /// color is `base_color + emissive`, clamped to `[0, 1]` for 8-bit
    /// output.
    pub fn bake_material_preview(&self, size: u32) -> Result<TextureAsset, MaterialGraphError> {
        self.validate()?;
        let size = validate_preview_size(size)?;
        let size_usize = usize::try_from(size).map_err(|_| {
            MaterialGraphError::LimitExceeded(format!("preview size {size} is out of range"))
        })?;
        let pixel_count = size_usize.checked_mul(size_usize).ok_or_else(|| {
            MaterialGraphError::LimitExceeded(format!(
                "preview pixel count overflow for size {size}"
            ))
        })?;
        if pixel_count > MAX_PREVIEW_PIXELS {
            return Err(MaterialGraphError::LimitExceeded(format!(
                "preview pixel count {pixel_count} exceeds maximum {MAX_PREVIEW_PIXELS}"
            )));
        }
        let mut rgba: Vec<u8> = Vec::with_capacity(pixel_count * 4);
        for y in 0..size {
            for x in 0..size {
                let uv = [
                    (f64::from(x) + 0.5) / f64::from(size),
                    (f64::from(y) + 0.5) / f64::from(size),
                ];
                let uv = [uv[0] as f32, uv[1] as f32];
                let params = self.evaluate_pbr(uv)?;
                for component in 0..3 {
                    let value = params.base_color[component] + params.emissive[component];
                    let value = value.clamp(0.0, 1.0);
                    rgba.push(float_to_u8(value));
                }
                rgba.push(float_to_u8(params.base_color[3]));
            }
        }
        let texture = TextureAsset::new(size, size, rgba).map_err(MaterialGraphError::Asset)?;
        Ok(texture)
    }

    /// Bake a preview and encode it as PNG bytes.
    pub fn bake_material_preview_png(
        &self,
        size: u32,
    ) -> Result<(TextureAsset, Vec<u8>), MaterialGraphError> {
        let texture = self.bake_material_preview(size)?;
        let png = image::encode_png(&texture)?;
        Ok((texture, png))
    }
}

// ---------------------------------------------------------------------------
// OGON codec
// ---------------------------------------------------------------------------

fn missing_attribute(index: usize, field: &str) -> MaterialGraphError {
    MaterialGraphError::InvalidGraph(format!("OGON node {index} is missing attribute '{field}'"))
}

fn usize_to_i64(value: usize) -> Result<i64, MaterialGraphError> {
    i64::try_from(value).map_err(|_| {
        MaterialGraphError::LimitExceeded(format!(
            "node index {value} exceeds the OGON integer range"
        ))
    })
}

fn u64_to_i64(value: u64) -> Result<i64, MaterialGraphError> {
    i64::try_from(value).map_err(|_| {
        MaterialGraphError::LimitExceeded(format!("seed {value} exceeds the OGON integer range"))
    })
}

fn color_to_ogon(color: &[f32; 4]) -> Result<OgonValue, MaterialGraphError> {
    let mut values = Vec::with_capacity(4);
    for component in color {
        if !component.is_finite() {
            return Err(MaterialGraphError::NonFinite {
                node: 0,
                field: "color",
            });
        }
        values.push(OgonValue::Float(f64::from(*component)));
    }
    Ok(OgonValue::Array(values))
}

fn graph_node_attributes(
    node: &GraphNode,
) -> Result<BTreeMap<String, OgonValue>, MaterialGraphError> {
    let mut attributes = BTreeMap::new();
    attributes.insert(
        "op".to_owned(),
        OgonValue::String(node.op.op_name().to_owned()),
    );
    match &node.op {
        MaterialOp::ConstantColor(color) => {
            attributes.insert("color".to_owned(), color_to_ogon(color)?);
        }
        MaterialOp::ConstantScalar(value) => {
            attributes.insert("value".to_owned(), OgonValue::Float(f64::from(*value)));
        }
        MaterialOp::Checker {
            cell_scale,
            color_a,
            color_b,
        } => {
            attributes.insert(
                "cell_scale".to_owned(),
                OgonValue::Float(f64::from(*cell_scale)),
            );
            attributes.insert("color_a".to_owned(), color_to_ogon(color_a)?);
            attributes.insert("color_b".to_owned(), color_to_ogon(color_b)?);
        }
        MaterialOp::Noise { scale, seed } => {
            attributes.insert("scale".to_owned(), OgonValue::Float(f64::from(*scale)));
            if let Some(seed) = seed {
                attributes.insert("seed".to_owned(), OgonValue::Int(u64_to_i64(*seed)?));
            }
        }
        MaterialOp::Mix { factor } => {
            attributes.insert("factor".to_owned(), OgonValue::Float(f64::from(*factor)));
        }
        _ => {}
    }
    let inputs: Vec<OgonValue> = node
        .inputs
        .iter()
        .map(|input| {
            let input = usize_to_i64(*input)?;
            Ok(OgonValue::Int(input))
        })
        .collect::<Result<Vec<_>, MaterialGraphError>>()?;
    attributes.insert("inputs".to_owned(), OgonValue::Array(inputs));
    Ok(attributes)
}

fn check_node_attribute_keys(
    attributes: &BTreeMap<String, OgonValue>,
    op: &MaterialOp,
    index: usize,
) -> Result<(), MaterialGraphError> {
    let (required, optional): (&[&str], &[&str]) = match op {
        MaterialOp::ConstantColor(_) => (&["op", "inputs", "color"], &[]),
        MaterialOp::ConstantScalar(_) => (&["op", "inputs", "value"], &[]),
        MaterialOp::Checker { .. } => (&["op", "inputs", "cell_scale", "color_a", "color_b"], &[]),
        MaterialOp::Noise { .. } => (&["op", "inputs", "scale"], &["seed"]),
        MaterialOp::Mix { .. } => (&["op", "inputs", "factor"], &[]),
        _ => (&["op", "inputs"], &[]),
    };
    for key in attributes.keys() {
        if !required.contains(&key.as_str()) && !optional.contains(&key.as_str()) {
            return Err(MaterialGraphError::InvalidGraph(format!(
                "OGON node {index} has unknown attribute '{key}'"
            )));
        }
    }
    for key in required {
        if !attributes.contains_key(*key) {
            return Err(MaterialGraphError::InvalidGraph(format!(
                "OGON node {index} is missing attribute '{key}'"
            )));
        }
    }
    Ok(())
}

fn parse_float(
    attributes: &BTreeMap<String, OgonValue>,
    index: usize,
    field: &str,
) -> Result<f32, MaterialGraphError> {
    let value = attributes
        .get(field)
        .ok_or_else(|| missing_attribute(index, field))?;
    let float = value.as_float().ok_or_else(|| {
        MaterialGraphError::InvalidGraph(format!(
            "OGON node {index} field '{field}' must be a float"
        ))
    })?;
    let result = if float.is_finite() {
        float as f32
    } else {
        return Err(MaterialGraphError::InvalidGraph(format!(
            "OGON node {index} field '{field}' must be finite"
        )));
    };
    if !result.is_finite() {
        return Err(MaterialGraphError::InvalidGraph(format!(
            "OGON node {index} field '{field}' value {float} overflows f32"
        )));
    }
    Ok(result)
}

fn parse_color4(
    attributes: &BTreeMap<String, OgonValue>,
    index: usize,
    field: &str,
) -> Result<[f32; 4], MaterialGraphError> {
    let value = attributes
        .get(field)
        .ok_or_else(|| missing_attribute(index, field))?;
    let array = value.as_array().ok_or_else(|| {
        MaterialGraphError::InvalidGraph(format!(
            "OGON node {index} field '{field}' must be an array"
        ))
    })?;
    if array.len() != 4 {
        return Err(MaterialGraphError::InvalidGraph(format!(
            "OGON node {index} field '{field}' must have 4 components"
        )));
    }
    let mut color = [0.0_f32; 4];
    for (slot, item) in array.iter().enumerate() {
        let float = item.as_float().ok_or_else(|| {
            MaterialGraphError::InvalidGraph(format!(
                "OGON node {index} field '{field}' component {slot} must be a float"
            ))
        })?;
        let component = if float.is_finite() {
            float as f32
        } else {
            return Err(MaterialGraphError::InvalidGraph(format!(
                "OGON node {index} field '{field}' component {slot} must be finite"
            )));
        };
        if !component.is_finite() {
            return Err(MaterialGraphError::InvalidGraph(format!(
                "OGON node {index} field '{field}' component {slot} overflows f32"
            )));
        }
        color[slot] = component;
    }
    Ok(color)
}

fn parse_graph_node(node: &OgonNode, index: usize) -> Result<GraphNode, MaterialGraphError> {
    let attributes = &node.attributes;
    let op_value = attributes
        .get("op")
        .ok_or_else(|| missing_attribute(index, "op"))?;
    let op_name = op_value
        .as_str()
        .ok_or_else(|| missing_attribute(index, "op"))?;
    let op = match op_name {
        "ConstantColor" => MaterialOp::ConstantColor(parse_color4(attributes, index, "color")?),
        "ConstantScalar" => MaterialOp::ConstantScalar(parse_float(attributes, index, "value")?),
        "Checker" => MaterialOp::Checker {
            cell_scale: parse_float(attributes, index, "cell_scale")?,
            color_a: parse_color4(attributes, index, "color_a")?,
            color_b: parse_color4(attributes, index, "color_b")?,
        },
        "GradientU" => MaterialOp::GradientU,
        "GradientV" => MaterialOp::GradientV,
        "Noise" => {
            let scale = parse_float(attributes, index, "scale")?;
            let seed = match attributes.get("seed") {
                None => None,
                Some(value) => {
                    let seed = value.as_int().ok_or_else(|| {
                        MaterialGraphError::InvalidGraph(format!(
                            "OGON node {index} field 'seed' must be an int"
                        ))
                    })?;
                    if seed < 0 {
                        return Err(MaterialGraphError::InvalidGraph(format!(
                            "OGON node {index} seed {seed} is negative"
                        )));
                    }
                    Some(u64::try_from(seed).map_err(|_| {
                        MaterialGraphError::InvalidGraph(format!(
                            "OGON node {index} seed {seed} is out of range"
                        ))
                    })?)
                }
            };
            MaterialOp::Noise { scale, seed }
        }
        "Mix" => MaterialOp::Mix {
            factor: parse_float(attributes, index, "factor")?,
        },
        "Multiply" => MaterialOp::Multiply,
        "Add" => MaterialOp::Add,
        "Clamp01" => MaterialOp::Clamp01,
        "ScalarToColor" => MaterialOp::ScalarToColor,
        "PbrOutput" => MaterialOp::PbrOutput,
        other => {
            return Err(MaterialGraphError::InvalidGraph(format!(
                "OGON node {index} has unknown op '{other}'"
            )));
        }
    };
    check_node_attribute_keys(attributes, &op, index)?;
    let inputs_value = attributes
        .get("inputs")
        .ok_or_else(|| missing_attribute(index, "inputs"))?;
    let array = inputs_value.as_array().ok_or_else(|| {
        MaterialGraphError::InvalidGraph(format!(
            "OGON node {index} field 'inputs' must be an array"
        ))
    })?;
    let mut inputs = Vec::with_capacity(array.len());
    for (slot, item) in array.iter().enumerate() {
        let int = item.as_int().ok_or_else(|| {
            MaterialGraphError::InvalidGraph(format!(
                "OGON node {index} input {slot} must be an int"
            ))
        })?;
        let input = usize::try_from(int).map_err(|_| {
            MaterialGraphError::InvalidGraph(format!(
                "OGON node {index} input {slot} index {int} is out of range"
            ))
        })?;
        inputs.push(input);
    }
    Ok(GraphNode { op, inputs })
}

fn validate_graph_ogon_metadata(metadata: &OgonMetadata) -> Result<String, MaterialGraphError> {
    if metadata.version.as_deref() != Some(OGON_VERSION) {
        return Err(MaterialGraphError::InvalidGraph(format!(
            "material graph OGON metadata must declare version {OGON_VERSION:?}"
        )));
    }
    if metadata.author.is_some() || metadata.description.is_some() {
        return Err(MaterialGraphError::InvalidGraph(
            "material graph OGON must not use author/description metadata".to_owned(),
        ));
    }
    for key in metadata.custom.keys() {
        if !matches!(key.as_str(), "format" | "schema" | "graph_name") {
            return Err(MaterialGraphError::InvalidGraph(format!(
                "unknown material graph OGON metadata key '{key}'"
            )));
        }
    }
    let format = metadata
        .custom
        .get("format")
        .ok_or_else(|| missing_attribute(0, "format"))?;
    if format != MATERIAL_GRAPH_OGON_FORMAT {
        return Err(MaterialGraphError::UnsupportedOgonFormat(format.clone()));
    }
    let schema = metadata
        .custom
        .get("schema")
        .ok_or_else(|| missing_attribute(0, "schema"))?;
    if schema != MATERIAL_GRAPH_OGON_SCHEMA {
        return Err(MaterialGraphError::UnsupportedOgonSchema(schema.clone()));
    }
    let graph_name = metadata
        .custom
        .get("graph_name")
        .ok_or_else(|| missing_attribute(0, "graph_name"))?;
    validate_graph_name(graph_name)?;
    Ok(graph_name.clone())
}

impl MaterialGraph {
    /// Serialize to a canonical OGON document.
    ///
    /// Nodes are stored as `MaterialGraphNode` entries with `op`,
    /// op parameters, and the ordered input index list; the graph name is
    /// stored in the metadata custom block.
    pub fn to_ogon_document(&self) -> Result<OgonDocument, MaterialGraphError> {
        self.validate()?;
        let mut custom = BTreeMap::new();
        custom.insert("format".to_owned(), MATERIAL_GRAPH_OGON_FORMAT.to_owned());
        custom.insert("schema".to_owned(), MATERIAL_GRAPH_OGON_SCHEMA.to_owned());
        custom.insert("graph_name".to_owned(), self.name.clone());
        let metadata = OgonMetadata {
            version: Some(OGON_VERSION.to_owned()),
            author: None,
            description: None,
            custom,
        };
        let mut graph = OgonGraph::new();
        for (index, node) in self.nodes.iter().enumerate() {
            let mut ogon_node = OgonNode::new(GRAPH_NODE_TYPE, format!("n{index}"));
            ogon_node.attributes = graph_node_attributes(node)?;
            graph
                .add_node(ogon_node)
                .map_err(MaterialGraphError::Ogon)?;
        }
        Ok(OgonDocument::from_graph(graph, metadata))
    }

    /// Serialize to a canonical OGON v1 string.
    pub fn to_ogon_string(&self) -> Result<String, MaterialGraphError> {
        let document = self.to_ogon_document()?;
        let text = document.to_ogon().map_err(MaterialGraphError::Ogon)?;
        if text.len() > MAX_OGON_BYTES {
            return Err(MaterialGraphError::LimitExceeded(format!(
                "material graph OGON output of {} bytes exceeds the {MAX_OGON_BYTES}-byte limit",
                text.len()
            )));
        }
        Ok(text)
    }

    /// Parse a strict material graph OGON string.
    ///
    /// JSON input is rejected.
    pub fn from_ogon_string(text: &str) -> Result<Self, MaterialGraphError> {
        if text.len() > MAX_OGON_BYTES {
            return Err(MaterialGraphError::LimitExceeded(format!(
                "material graph OGON payload of {} bytes exceeds the {MAX_OGON_BYTES}-byte limit",
                text.len()
            )));
        }
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err(MaterialGraphError::InvalidGraph(
                "material graph OGON is empty".to_owned(),
            ));
        }
        if trimmed.starts_with('{') || trimmed.starts_with('[') {
            return Err(MaterialGraphError::JsonNotAllowed);
        }
        let document = OgonDocument::parse(text).map_err(MaterialGraphError::Ogon)?;
        Self::from_ogon_document(&document)
    }

    /// Parse a strict material graph OGON document.
    pub fn from_ogon_document(document: &OgonDocument) -> Result<Self, MaterialGraphError> {
        let graph_name = validate_graph_ogon_metadata(&document.metadata)?;
        if !document.graph.data_blocks.is_empty()
            || !document.graph.tables.is_empty()
            || !document.graph.templates.is_empty()
        {
            return Err(MaterialGraphError::InvalidGraph(
                "material graph OGON must not contain data/table/template blocks".to_owned(),
            ));
        }
        let mut nodes = Vec::with_capacity(document.graph.nodes.len());
        for (index, ogon_node) in document.graph.nodes.iter().enumerate() {
            if ogon_node.type_name != GRAPH_NODE_TYPE {
                return Err(MaterialGraphError::InvalidGraph(format!(
                    "OGON node {index} type must be {GRAPH_NODE_TYPE:?}, got {:?}",
                    ogon_node.type_name
                )));
            }
            if ogon_node.id != format!("n{index}") {
                return Err(MaterialGraphError::InvalidGraph(format!(
                    "OGON node {index} id must be \"n{index}\", got {:?}",
                    ogon_node.id
                )));
            }
            if !ogon_node.tags.is_empty() {
                return Err(MaterialGraphError::InvalidGraph(format!(
                    "OGON node {index} must not have tags"
                )));
            }
            nodes.push(parse_graph_node(ogon_node, index)?);
        }
        let mut graph = Self::new(graph_name)?;
        for node in nodes {
            graph.push_node(node)?;
        }
        graph.validate()?;
        Ok(graph)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::{
        MaterialValue, PBR_UNIFORM_ALBEDO, PBR_UNIFORM_EMISSIVE, PBR_UNIFORM_METALLIC,
        PBR_UNIFORM_ROUGHNESS,
    };

    fn build(nodes: Vec<GraphNode>) -> MaterialGraph {
        let mut graph = MaterialGraph::new("test").unwrap();
        for node in nodes {
            graph.push_node(node).unwrap();
        }
        graph
    }

    fn constant_pbr() -> MaterialGraph {
        build(vec![
            GraphNode {
                op: MaterialOp::ConstantColor([1.0, 0.0, 0.0, 1.0]),
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::ConstantScalar(0.5),
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::ConstantScalar(0.5),
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::ConstantScalar(0.2),
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::PbrOutput,
                inputs: vec![0, 1, 2, 3],
            },
        ])
    }

    #[test]
    fn constant_graph_evaluates_pbr() {
        let graph = constant_pbr();
        let params = graph.evaluate_pbr([0.0, 0.0]).unwrap();
        assert_eq!(params.base_color, [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(params.metallic, 0.5);
        assert_eq!(params.roughness, 0.5);
        assert_eq!(params.emissive, [0.2, 0.2, 0.2]);
        assert_eq!(params.normal_scale, None);
        assert_eq!(params.occlusion_strength, None);
        let color = graph.evaluate_color([0.0, 0.0]).unwrap();
        assert_eq!(color, [1.0, 0.0, 0.0, 1.0]);
        let uniform = graph.evaluate_uniform().unwrap();
        assert_eq!(uniform, params);
    }

    #[test]
    fn to_material_desc_installs_pbr_uniforms() {
        let graph = constant_pbr();
        let material = graph.to_material_desc("wood").unwrap();
        assert_eq!(material.name(), "wood");
        assert_eq!(
            material.value(PBR_UNIFORM_ALBEDO),
            Some(&MaterialValue::Vec4([1.0, 0.0, 0.0, 1.0]))
        );
        assert_eq!(
            material.value(PBR_UNIFORM_METALLIC),
            Some(&MaterialValue::Float(0.5))
        );
        assert_eq!(
            material.value(PBR_UNIFORM_ROUGHNESS),
            Some(&MaterialValue::Float(0.5))
        );
        assert_eq!(
            material.value(PBR_UNIFORM_EMISSIVE),
            Some(&MaterialValue::Vec3([0.2, 0.2, 0.2]))
        );
    }

    #[test]
    fn checker_selects_color_by_uv() {
        let graph = build(vec![
            GraphNode {
                op: MaterialOp::Checker {
                    cell_scale: 2.0,
                    color_a: [1.0, 0.0, 0.0, 1.0],
                    color_b: [0.0, 0.0, 1.0, 1.0],
                },
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::ConstantScalar(0.5),
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::ConstantScalar(0.5),
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::ConstantScalar(0.2),
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::PbrOutput,
                inputs: vec![0, 1, 2, 3],
            },
        ]);
        let color = graph.evaluate_color([0.6, 0.6]).unwrap();
        assert_eq!(color, [1.0, 0.0, 0.0, 1.0]);
        let color = graph.evaluate_color([0.6, 0.2]).unwrap();
        assert_eq!(color, [0.0, 0.0, 1.0, 1.0]);
    }

    #[test]
    fn noise_is_deterministic_and_finite() {
        let graph = build(vec![
            GraphNode {
                op: MaterialOp::Noise {
                    scale: 4.0,
                    seed: Some(7),
                },
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::ScalarToColor,
                inputs: vec![0],
            },
            GraphNode {
                op: MaterialOp::ConstantScalar(0.5),
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::ConstantScalar(0.5),
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::ConstantScalar(0.2),
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::PbrOutput,
                inputs: vec![1, 2, 3, 4],
            },
        ]);
        let first = graph.evaluate_color([0.3, 0.7]).unwrap();
        let second = graph.evaluate_color([0.3, 0.7]).unwrap();
        assert_eq!(first, second);
        assert!(first[0] >= 0.0 && first[0] <= 1.0);
        assert_eq!(first[0], first[1]);
        assert_eq!(first[1], first[2]);
        assert_eq!(first[3], 1.0);
    }

    #[test]
    fn mix_blends_scalars() {
        let graph = build(vec![
            GraphNode {
                op: MaterialOp::ConstantScalar(0.5),
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::ConstantScalar(0.25),
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::Mix { factor: 0.5 },
                inputs: vec![0, 1],
            },
            GraphNode {
                op: MaterialOp::ScalarToColor,
                inputs: vec![2],
            },
            GraphNode {
                op: MaterialOp::ConstantScalar(0.5),
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::ConstantScalar(0.5),
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::ConstantScalar(0.1),
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::PbrOutput,
                inputs: vec![3, 4, 5, 6],
            },
        ]);
        let color = graph.evaluate_color([0.0, 0.0]).unwrap();
        assert_eq!(color, [0.375, 0.375, 0.375, 1.0]);
    }

    #[test]
    fn clamp01_clamps_scalar() {
        let graph = build(vec![
            GraphNode {
                op: MaterialOp::ConstantScalar(1.5),
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::Clamp01,
                inputs: vec![0],
            },
            GraphNode {
                op: MaterialOp::ScalarToColor,
                inputs: vec![1],
            },
            GraphNode {
                op: MaterialOp::ConstantScalar(0.5),
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::ConstantScalar(0.5),
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::ConstantScalar(0.1),
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::PbrOutput,
                inputs: vec![2, 3, 4, 5],
            },
        ]);
        let color = graph.evaluate_color([0.0, 0.0]).unwrap();
        assert_eq!(color, [1.0, 1.0, 1.0, 1.0]);
    }

    #[test]
    fn multiply_and_add_combine_scalars() {
        let multiply_graph = build(vec![
            GraphNode {
                op: MaterialOp::ConstantScalar(0.5),
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::ConstantScalar(0.25),
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::Multiply,
                inputs: vec![0, 1],
            },
            GraphNode {
                op: MaterialOp::ScalarToColor,
                inputs: vec![2],
            },
            GraphNode {
                op: MaterialOp::ConstantScalar(0.5),
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::ConstantScalar(0.5),
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::ConstantScalar(0.1),
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::PbrOutput,
                inputs: vec![3, 4, 5, 6],
            },
        ]);
        let color = multiply_graph.evaluate_color([0.0, 0.0]).unwrap();
        assert_eq!(color, [0.125, 0.125, 0.125, 1.0]);

        let add_graph = build(vec![
            GraphNode {
                op: MaterialOp::ConstantScalar(0.5),
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::ConstantScalar(0.25),
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::Add,
                inputs: vec![0, 1],
            },
            GraphNode {
                op: MaterialOp::ScalarToColor,
                inputs: vec![2],
            },
            GraphNode {
                op: MaterialOp::ConstantScalar(0.5),
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::ConstantScalar(0.5),
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::ConstantScalar(0.1),
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::PbrOutput,
                inputs: vec![3, 4, 5, 6],
            },
        ]);
        let color = add_graph.evaluate_color([0.0, 0.0]).unwrap();
        assert_eq!(color, [0.75, 0.75, 0.75, 1.0]);
    }

    #[test]
    fn gradients_use_uv_coordinates() {
        let graph = build(vec![
            GraphNode {
                op: MaterialOp::GradientU,
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::GradientV,
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::ScalarToColor,
                inputs: vec![0],
            },
            GraphNode {
                op: MaterialOp::ConstantScalar(0.5),
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::ConstantScalar(0.5),
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::ConstantScalar(0.1),
                inputs: Vec::new(),
            },
            GraphNode {
                op: MaterialOp::PbrOutput,
                inputs: vec![2, 3, 4, 5],
            },
        ]);
        let color = graph.evaluate_color([0.25, 0.75]).unwrap();
        assert_eq!(color, [0.25, 0.25, 0.25, 1.0]);
    }

    #[test]
    fn rejects_missing_output() {
        let graph = build(vec![GraphNode {
            op: MaterialOp::ConstantColor([0.0; 4]),
            inputs: Vec::new(),
        }]);
        assert!(matches!(
            graph.validate(),
            Err(MaterialGraphError::MissingPbrOutput)
        ));
    }

    #[test]
    fn rejects_cycle_unknown_input_and_type_mismatch() {
        let mut cycle = MaterialGraph::new("cycle").unwrap();
        cycle.nodes.push(GraphNode {
            op: MaterialOp::Clamp01,
            inputs: vec![1],
        });
        cycle.nodes.push(GraphNode {
            op: MaterialOp::ConstantScalar(0.5),
            inputs: Vec::new(),
        });
        assert!(matches!(cycle.validate(), Err(MaterialGraphError::Cycle)));

        let mut unknown = MaterialGraph::new("unknown").unwrap();
        unknown.nodes.push(GraphNode {
            op: MaterialOp::Clamp01,
            inputs: vec![5],
        });
        assert!(matches!(
            unknown.validate(),
            Err(MaterialGraphError::UnknownInput { node: 0, input: 5 })
        ));

        let mut mismatch = MaterialGraph::new("mismatch").unwrap();
        mismatch.nodes.push(GraphNode {
            op: MaterialOp::ConstantScalar(0.5),
            inputs: Vec::new(),
        });
        mismatch.nodes.push(GraphNode {
            op: MaterialOp::PbrOutput,
            inputs: vec![0, 0, 0, 0],
        });
        assert!(matches!(
            mismatch.validate(),
            Err(MaterialGraphError::TypeMismatch {
                node: 1,
                input: 0,
                expected: "color",
                actual: "scalar",
            })
        ));
    }

    #[test]
    fn rejects_invalid_op_parameters() {
        let mut nan = MaterialGraph::new("nan").unwrap();
        let err = nan
            .push_node(GraphNode {
                op: MaterialOp::ConstantColor([f32::NAN, 0.0, 0.0, 1.0]),
                inputs: Vec::new(),
            })
            .unwrap_err();
        assert!(matches!(err, MaterialGraphError::NonFinite { .. }));

        let mut out_of_range = MaterialGraph::new("range").unwrap();
        let err = out_of_range
            .push_node(GraphNode {
                op: MaterialOp::ConstantColor([1.5, 0.0, 0.0, 1.0]),
                inputs: Vec::new(),
            })
            .unwrap_err();
        assert!(matches!(err, MaterialGraphError::OutOfRange { .. }));

        let bad_name = MaterialGraph::new("bad name").unwrap_err();
        assert!(matches!(bad_name, MaterialGraphError::InvalidGraph(_)));

        let mut rough = MaterialGraph::new("rough").unwrap();
        rough
            .push_node(GraphNode {
                op: MaterialOp::ConstantColor([1.0, 1.0, 1.0, 1.0]),
                inputs: Vec::new(),
            })
            .unwrap();
        rough
            .push_node(GraphNode {
                op: MaterialOp::ConstantScalar(0.0),
                inputs: Vec::new(),
            })
            .unwrap();
        rough
            .push_node(GraphNode {
                op: MaterialOp::ConstantScalar(0.01),
                inputs: Vec::new(),
            })
            .unwrap();
        rough
            .push_node(GraphNode {
                op: MaterialOp::ConstantScalar(0.2),
                inputs: Vec::new(),
            })
            .unwrap();
        rough
            .push_node(GraphNode {
                op: MaterialOp::PbrOutput,
                inputs: vec![0, 1, 2, 3],
            })
            .unwrap();
        assert!(matches!(
            rough.evaluate_pbr([0.0, 0.0]),
            Err(MaterialGraphError::Pbr(_))
        ));
    }

    #[test]
    fn ogon_round_trip_is_canonical() {
        let graph = constant_pbr();
        let text = graph.to_ogon_string().unwrap();
        let restored = MaterialGraph::from_ogon_string(&text).unwrap();
        assert_eq!(restored.name(), graph.name());
        assert_eq!(restored.nodes(), graph.nodes());
        assert_eq!(restored.to_ogon_string().unwrap(), text);
        assert_eq!(text, graph.to_ogon_string().unwrap());
    }

    #[test]
    fn ogon_rejects_json_and_wrong_format() {
        assert!(matches!(
            MaterialGraph::from_ogon_string(r#"{"schema":1}"#),
            Err(MaterialGraphError::JsonNotAllowed)
        ));
        let graph = constant_pbr();
        let mut document = graph.to_ogon_document().unwrap();
        document
            .metadata
            .custom
            .insert("format".to_owned(), "3tone.wrong".to_owned());
        assert!(matches!(
            MaterialGraph::from_ogon_document(&document),
            Err(MaterialGraphError::UnsupportedOgonFormat(_))
        ));
    }

    #[test]
    fn bake_preview_sizes_determinism_and_png() {
        let graph = constant_pbr();
        let texture = graph.bake_material_preview(64).unwrap();
        assert_eq!(texture.width, 64);
        assert_eq!(texture.height, 64);
        assert_eq!(texture.rgba8.len(), 64 * 64 * 4);
        assert!(matches!(
            graph.bake_material_preview(0),
            Err(MaterialGraphError::LimitExceeded { .. })
        ));
        assert!(matches!(
            graph.bake_material_preview(1025),
            Err(MaterialGraphError::LimitExceeded { .. })
        ));
        let second = graph.bake_material_preview(64).unwrap();
        assert_eq!(texture, second);

        let (png_texture, png) = graph.bake_material_preview_png(64).unwrap();
        assert_eq!(png_texture.width, 64);
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
    }
}
