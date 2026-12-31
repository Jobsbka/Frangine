//! Deterministic, backend-agnostic evaluation of node graphs.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use crate::assets::{MeshAsset, TextureAsset};
use crate::ga::{GaError, Motor, Pga3d};
use crate::ga_field::{GaField, GaFieldError, GaValue};
use crate::json::{self, JsonError};
use crate::{Graph, GraphError, Node, NodeId};

/// Runtime value types supported by the portable core. Backend resources are handles,
/// not raw pointers, and can be added without weakening the core's safety guarantees.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    /// Boolean value.
    Bool(bool),
    /// Signed 64-bit integer value.
    Integer(i64),
    /// Finite 64-bit floating-point value.
    Number(f64),
    /// Two-component float vector.
    Vector2([f32; 2]),
    /// Three-component float vector.
    Vector3([f32; 3]),
    /// Quaternion stored as `[x, y, z, w]`.
    Quaternion([f32; 4]),
    /// Column-major 4x4 matrix with 16 elements.
    Matrix4([f32; 16]),
    /// UTF-8 text value.
    Text(String),
    /// Raw byte buffer value.
    Bytes(Vec<u8>),
    /// Shared CPU-side texture asset flowing through the graph (for example from an
    /// `AssetNode` or a procedural generator). Serialized into graph parameters only as
    /// a rejected value: persistent graphs reference assets by path, not inline data.
    Texture(Arc<TextureAsset>),
    /// Shared CPU-side mesh asset flowing through the graph.
    Mesh(Arc<MeshAsset>),
    /// PGA3D multivector flowing through the graph (16 finite coefficients).
    Pga3d(Pga3d),
    /// Rigid PGA3D motor (unit even versor) flowing through the graph.
    Motor(Motor),
    /// Role-tagged PGA3D multivector (`ga_value`) from the GA object algebra.
    ///
    /// Inline JSON is `{"type":"ga_value","value":{"schema":1,"role":...,"coeffs":[...]}}`;
    /// see [`GaValue::to_json_value`] / [`GaValue::from_json_value`].
    GaValue(GaValue),
    /// Shared CPU-side GA field (`ga_field`).
    ///
    /// Like texture and mesh assets, fields are referenced out-of-band: inline
    /// JSON serialization and deserialization are rejected.
    GaField(Arc<GaField>),
}

impl Value {
    #[must_use]
    /// Return the stable type name used in diagnostics and serialization.
    pub const fn type_name(&self) -> &'static str {
        match self {
            Self::Bool(_) => "bool",
            Self::Integer(_) => "integer",
            Self::Number(_) => "number",
            Self::Vector2(_) => "vec2",
            Self::Vector3(_) => "vec3",
            Self::Quaternion(_) => "quaternion",
            Self::Matrix4(_) => "matrix4",
            Self::Text(_) => "text",
            Self::Bytes(_) => "bytes",
            Self::Texture(_) => "texture",
            Self::Mesh(_) => "mesh",
            Self::Pga3d(_) => "pga3d",
            Self::Motor(_) => "motor",
            Self::GaValue(_) => "ga_value",
            Self::GaField(_) => "ga_field",
        }
    }

    /// Validate that numeric payload is finite (no NaN/Inf).
    ///
    /// This is a boundary guard for node parameters and runtime values. Non-numeric
    /// variants are accepted.
    pub fn validate_finite(&self) -> Result<(), String> {
        match self {
            Self::Bool(_)
            | Self::Integer(_)
            | Self::Text(_)
            | Self::Bytes(_)
            | Self::Texture(_)
            | Self::Mesh(_)
            | Self::GaField(_) => Ok(()),
            Self::Number(value) => {
                if value.is_finite() {
                    Ok(())
                } else {
                    Err("number value must be finite".into())
                }
            }
            Self::Vector2(values) => {
                if values.iter().all(|value| value.is_finite()) {
                    Ok(())
                } else {
                    Err("vec2 value must be finite".into())
                }
            }
            Self::Vector3(values) => {
                if values.iter().all(|value| value.is_finite()) {
                    Ok(())
                } else {
                    Err("vec3 value must be finite".into())
                }
            }
            Self::Quaternion(values) => {
                if values.iter().all(|value| value.is_finite()) {
                    Ok(())
                } else {
                    Err("quaternion value must be finite".into())
                }
            }
            Self::Matrix4(values) => {
                if values.iter().all(|value| value.is_finite()) {
                    Ok(())
                } else {
                    Err("matrix4 value must be finite".into())
                }
            }
            Self::Pga3d(value) => {
                if value.coefficients().iter().all(|value| value.is_finite()) {
                    Ok(())
                } else {
                    Err("pga3d value must be finite".into())
                }
            }
            Self::Motor(value) => {
                if value.coefficients().iter().all(|value| value.is_finite()) {
                    Ok(())
                } else {
                    Err("motor value must be finite".into())
                }
            }
            Self::GaValue(value) => {
                if value
                    .value()
                    .coefficients()
                    .iter()
                    .all(|coeff| coeff.is_finite())
                {
                    Ok(())
                } else {
                    Err("ga_value must be finite".into())
                }
            }
        }
    }

    /// Convert to a portable JSON value using an explicit tagged representation so
    /// integer, float, vector, byte, and GA values round-trip without coercion.
    ///
    /// `ga_value` wraps the schema-1 object produced by [`GaValue::to_json_value`]
    /// under `value`. Shared handles (`texture`, `mesh`, `ga_field`) cannot be
    /// serialized inline and return [`JsonError::UnsupportedValue`].
    pub fn to_json_value(&self) -> Result<json::Value, JsonError> {
        use json::Value as Json;
        let mut object = Json::object();
        object.insert("type", Json::string(self.type_name()))?;
        let payload = match self {
            Self::Bool(value) => Json::Bool(*value),
            Self::Integer(value) => Json::number(*value as f64)?,
            Self::Number(value) => Json::number(*value)?,
            Self::Vector2(v) => Json::Array(
                v.iter()
                    .map(|value| Json::number(f64::from(*value)))
                    .collect::<Result<_, _>>()?,
            ),
            Self::Vector3(v) => Json::Array(
                v.iter()
                    .map(|value| Json::number(f64::from(*value)))
                    .collect::<Result<_, _>>()?,
            ),
            Self::Quaternion(v) => Json::Array(
                v.iter()
                    .map(|value| Json::number(f64::from(*value)))
                    .collect::<Result<_, _>>()?,
            ),
            Self::Matrix4(v) => Json::Array(
                v.iter()
                    .map(|value| Json::number(f64::from(*value)))
                    .collect::<Result<_, _>>()?,
            ),
            Self::Text(value) => Json::string(value),
            Self::Bytes(value) => Json::Array(
                value
                    .iter()
                    .map(|byte| Json::number(f64::from(*byte)))
                    .collect::<Result<_, _>>()?,
            ),
            Self::Pga3d(value) => Json::Array(
                value
                    .coefficients()
                    .iter()
                    .map(|coefficient| Json::number(f64::from(*coefficient)))
                    .collect::<Result<_, _>>()?,
            ),
            Self::Motor(value) => Json::Array(
                value
                    .coefficients()
                    .iter()
                    .map(|coefficient| Json::number(f64::from(*coefficient)))
                    .collect::<Result<_, _>>()?,
            ),
            Self::GaValue(value) => value.to_json_value().map_err(map_ga_field_json_error)?,
            Self::Texture(_) | Self::Mesh(_) | Self::GaField(_) => {
                return Err(JsonError::UnsupportedValue(self.type_name()));
            }
        };
        object.insert("value", payload)?;
        Ok(object)
    }

    /// Parse the tagged representation produced by [`Self::to_json_value`].
    ///
    /// `ga_value` accepts exactly the schema-1 object shape; invalid schemas,
    /// roles, coefficient arrays, or non-finite numbers map to
    /// [`JsonError::Type`] / [`JsonError::NonFinite`]. Inline `ga_field` is
    /// rejected with [`JsonError::UnsupportedValue`] like other shared handles.
    pub fn from_json_value(value: &json::Value) -> Result<Self, JsonError> {
        use json::Value as Json;
        let kind = value
            .get("type")
            .and_then(Json::as_str)
            .ok_or(JsonError::MissingField("type".into()))?;
        let payload = value
            .get("value")
            .ok_or_else(|| JsonError::MissingField("value".into()))?;
        let float_array = |length: usize| -> Result<Vec<f32>, JsonError> {
            let array = payload.as_array().ok_or(JsonError::Type)?;
            if array.len() != length {
                return Err(JsonError::Type);
            }
            array
                .iter()
                .map(|value| {
                    value
                        .as_u64()
                        .map(|number| number as f32)
                        .or(match value {
                            Json::Number(number) => Some(*number as f32),
                            _ => None,
                        })
                        .ok_or(JsonError::Type)
                })
                .collect()
        };
        match kind {
            "bool" => match payload {
                Json::Bool(value) => Ok(Self::Bool(*value)),
                _ => Err(JsonError::Type),
            },
            "integer" => payload
                .as_u64()
                .map(|value| Self::Integer(value as i64))
                .ok_or(JsonError::Type),
            "number" => match payload {
                Json::Number(value) => Ok(Self::Number(*value)),
                _ => Err(JsonError::Type),
            },
            "vec2" => {
                let v = float_array(2)?;
                Ok(Self::Vector2([v[0], v[1]]))
            }
            "vec3" => {
                let v = float_array(3)?;
                Ok(Self::Vector3([v[0], v[1], v[2]]))
            }
            "quaternion" => {
                let v = float_array(4)?;
                Ok(Self::Quaternion([v[0], v[1], v[2], v[3]]))
            }
            "matrix4" => {
                let v = float_array(16)?;
                let mut matrix = [0.0; 16];
                matrix.copy_from_slice(&v);
                Ok(Self::Matrix4(matrix))
            }
            "text" => Ok(Self::Text(payload.as_str().ok_or(JsonError::Type)?.into())),
            "bytes" => {
                let array = payload.as_array().ok_or(JsonError::Type)?;
                array
                    .iter()
                    .map(|value| {
                        u8::try_from(value.as_u64().ok_or(JsonError::Type)?)
                            .map_err(|_| JsonError::Type)
                    })
                    .collect::<Result<Vec<_>, _>>()
                    .map(Self::Bytes)
            }
            "pga3d" => {
                let coefficients = parse_pga_coefficients(payload)?;
                Pga3d::from_coefficients(coefficients)
                    .map(Self::Pga3d)
                    .map_err(map_ga_json_error)
            }
            "motor" => {
                let coefficients = parse_pga_coefficients(payload)?;
                let multivector =
                    Pga3d::from_coefficients(coefficients).map_err(map_ga_json_error)?;
                Motor::from_multivector(multivector)
                    .map(Self::Motor)
                    .map_err(map_ga_json_error)
            }
            "ga_value" => GaValue::from_json_value(payload)
                .map(Self::GaValue)
                .map_err(map_ga_field_json_error),
            "texture" | "mesh" => Err(JsonError::UnsupportedValue("asset")),
            "ga_field" => Err(JsonError::UnsupportedValue("ga_field")),
            _ => Err(JsonError::Type),
        }
    }
}

fn parse_pga_coefficients(payload: &json::Value) -> Result<[f32; 16], JsonError> {
    use json::Value as Json;
    let array = payload.as_array().ok_or(JsonError::Type)?;
    if array.len() != Pga3d::COEFFICIENT_COUNT {
        return Err(JsonError::Type);
    }
    let mut coefficients = [0.0f32; Pga3d::COEFFICIENT_COUNT];
    for (index, value) in array.iter().enumerate() {
        let Json::Number(number) = value else {
            return Err(JsonError::Type);
        };
        if !number.is_finite() {
            return Err(JsonError::NonFinite);
        }
        let coefficient = *number as f32;
        if !coefficient.is_finite() {
            return Err(JsonError::NonFinite);
        }
        coefficients[index] = coefficient;
    }
    Ok(coefficients)
}

fn map_ga_json_error(error: GaError) -> JsonError {
    match error {
        GaError::NonFinite => JsonError::NonFinite,
        _ => JsonError::Type,
    }
}

fn map_ga_field_json_error(error: GaFieldError) -> JsonError {
    match error {
        GaFieldError::NonFinite | GaFieldError::NumericOverflow => JsonError::NonFinite,
        _ => JsonError::Type,
    }
}

#[derive(Clone, Debug, PartialEq)]
/// Errors produced while executing a graph.
pub enum ExecutionError {
    /// Graph structure or serialization error.
    Graph(GraphError),
    /// No kernel is registered for the node.
    MissingKernel(NodeId),
    /// Required input port has no produced value.
    MissingInput {
        /// Node with the missing input.
        node: NodeId,
        /// Missing input port index.
        port: u32,
    },
    /// Input value type does not match the declared port type.
    InputType {
        /// Node with the mismatched input.
        node: NodeId,
        /// Input port index.
        port: u32,
        /// Declared port type.
        expected: String,
        /// Runtime value type.
        actual: String,
    },
    /// Kernel returned the wrong number of outputs.
    OutputCount {
        /// Node that produced the wrong output count.
        node: NodeId,
        /// Expected output count.
        expected: usize,
        /// Actual output count.
        actual: usize,
    },
    /// Output value type does not match the declared port type.
    OutputType {
        /// Node with the mismatched output.
        node: NodeId,
        /// Output port index.
        port: u32,
        /// Declared port type.
        expected: String,
        /// Runtime value type.
        actual: String,
    },
    /// Kernel evaluation returned an error.
    Kernel {
        /// Node whose kernel failed.
        node: NodeId,
        /// Error message returned by the kernel.
        message: String,
    },
    /// Parallel execution was requested with zero workers.
    InvalidWorkerCount,
    /// A parallel worker thread panicked.
    WorkerPanicked,
}

impl From<GraphError> for ExecutionError {
    fn from(value: GraphError) -> Self {
        Self::Graph(value)
    }
}

impl fmt::Display for ExecutionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Graph(error) => write!(f, "graph error: {error}"),
            Self::MissingKernel(id) => write!(f, "node {} has no registered evaluator", id.get()),
            Self::MissingInput { node, port } => {
                write!(f, "node {} input {port} has no value", node.get())
            }
            Self::InputType {
                node,
                port,
                expected,
                actual,
            } => write!(
                f,
                "node {} input {port}: expected {expected}, got {actual}",
                node.get()
            ),
            Self::OutputCount {
                node,
                expected,
                actual,
            } => write!(
                f,
                "node {} returned {actual} outputs; expected {expected}",
                node.get()
            ),
            Self::OutputType {
                node,
                port,
                expected,
                actual,
            } => write!(
                f,
                "node {} output {port}: expected {expected}, got {actual}",
                node.get()
            ),
            Self::Kernel { node, message } => {
                write!(f, "node {} evaluator failed: {message}", node.get())
            }
            Self::InvalidWorkerCount => {
                f.write_str("parallel executor requires at least one worker")
            }
            Self::WorkerPanicked => f.write_str("parallel node worker panicked"),
        }
    }
}

impl std::error::Error for ExecutionError {}

/// Evaluation callback. Implementations should be deterministic and avoid external
/// side effects; render/audio side effects belong in explicit sink nodes.
pub trait NodeKernel: Send + Sync {
    /// Evaluate the kernel for the given input values.
    fn evaluate(&self, inputs: &[Value]) -> Result<Vec<Value>, String>;

    /// Evaluate a specific node with access to node metadata.
    fn evaluate_node(&self, _node: &Node, inputs: &[Value]) -> Result<Vec<Value>, String> {
        self.evaluate(inputs)
    }
}

impl<F> NodeKernel for F
where
    F: Fn(&[Value]) -> Result<Vec<Value>, String> + Send + Sync,
{
    fn evaluate(&self, inputs: &[Value]) -> Result<Vec<Value>, String> {
        self(inputs)
    }
}

/// Executes graphs in sequential or parallel topological order. Kernels can be registered
/// by node ID or reusable node kind; outputs are indexed by node ID and output port.
pub struct Executor<'a> {
    graph: &'a Graph,
    kernels: BTreeMap<NodeId, Box<dyn NodeKernel>>,
    node_kernels: BTreeMap<String, Box<dyn NodeKernel>>,
}

impl<'a> Executor<'a> {
    #[must_use]
    /// Create an executor for a graph with no registered kernels.
    pub fn new(graph: &'a Graph) -> Self {
        Self {
            graph,
            kernels: BTreeMap::new(),
            node_kernels: BTreeMap::new(),
        }
    }

    /// Register a reusable implementation for every node with this name. An instance-
    /// specific registration takes precedence.
    pub fn register_kind<K: NodeKernel + 'static>(&mut self, kind: impl Into<String>, kernel: K) {
        self.node_kernels.insert(kind.into(), Box::new(kernel));
    }

    /// Register a kernel for a specific node identifier.
    pub fn register<K: NodeKernel + 'static>(
        &mut self,
        id: NodeId,
        kernel: K,
    ) -> Result<(), ExecutionError> {
        if self.graph.node(id).is_none() {
            return Err(GraphError::UnknownNode(id).into());
        }
        self.kernels.insert(id, Box::new(kernel));
        Ok(())
    }

    /// Execute the complete graph in topological order.
    pub fn run(&self) -> Result<BTreeMap<NodeId, Vec<Value>>, ExecutionError> {
        self.run_to(&[])
    }

    /// Execute only the selected roots and the nodes needed to produce their inputs.
    /// An empty root list evaluates the complete graph.
    pub fn run_to(&self, roots: &[NodeId]) -> Result<BTreeMap<NodeId, Vec<Value>>, ExecutionError> {
        let selected = if roots.is_empty() {
            None
        } else {
            Some(self.graph.upstream(roots)?)
        };
        let mut results = BTreeMap::new();
        for id in self.graph.topological_order()? {
            if selected.as_ref().is_some_and(|set| !set.contains(&id)) {
                continue;
            }
            let inputs = self.collect_inputs(id, &results)?;
            results.insert(id, self.evaluate_node(id, &inputs)?);
        }
        Ok(results)
    }

    /// Evaluate independent nodes concurrently in topological layers. Each layer only
    /// sees outputs from completed predecessor layers, preserving deterministic results.
    pub fn run_parallel(
        &self,
        worker_count: usize,
    ) -> Result<BTreeMap<NodeId, Vec<Value>>, ExecutionError> {
        self.run_parallel_to(&[], worker_count)
    }

    /// Execute the selected roots and their upstream dependencies in parallel layers.
    pub fn run_parallel_to(
        &self,
        roots: &[NodeId],
        worker_count: usize,
    ) -> Result<BTreeMap<NodeId, Vec<Value>>, ExecutionError> {
        if worker_count == 0 {
            return Err(ExecutionError::InvalidWorkerCount);
        }
        let selected = if roots.is_empty() {
            None
        } else {
            Some(self.graph.upstream(roots)?)
        };
        let order = self
            .graph
            .topological_order()?
            .into_iter()
            .filter(|id| selected.as_ref().map_or(true, |set| set.contains(id)))
            .collect::<Vec<_>>();
        let mut levels = BTreeMap::<usize, Vec<NodeId>>::new();
        let mut node_levels = BTreeMap::<NodeId, usize>::new();
        for id in order {
            let level = self
                .graph
                .connections()
                .filter(|edge| edge.destination == id)
                .filter_map(|edge| node_levels.get(&edge.source).copied())
                .max()
                .map_or(0, |parent| parent + 1);
            node_levels.insert(id, level);
            levels.entry(level).or_default().push(id);
        }

        let mut results = BTreeMap::new();
        for ids in levels.values() {
            let mut jobs = Vec::with_capacity(ids.len());
            for &id in ids {
                jobs.push((id, self.collect_inputs(id, &results)?));
            }
            let batch_size = jobs.len().saturating_add(worker_count - 1) / worker_count;
            let mut evaluated = Vec::with_capacity(jobs.len());
            let mut panicked = false;
            std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for chunk in jobs.chunks(batch_size) {
                    handles.push(scope.spawn(move || {
                        chunk
                            .iter()
                            .map(|(id, inputs)| (*id, self.evaluate_node(*id, inputs)))
                            .collect::<Vec<_>>()
                    }));
                }
                for handle in handles {
                    match handle.join() {
                        Ok(mut batch) => evaluated.append(&mut batch),
                        Err(_) => panicked = true,
                    }
                }
            });
            if panicked {
                return Err(ExecutionError::WorkerPanicked);
            }
            evaluated.sort_by_key(|(id, _)| *id);
            for (id, output) in evaluated {
                results.insert(id, output?);
            }
        }
        Ok(results)
    }

    fn collect_inputs(
        &self,
        id: NodeId,
        results: &BTreeMap<NodeId, Vec<Value>>,
    ) -> Result<Vec<Value>, ExecutionError> {
        let node = self.graph.node(id).ok_or(GraphError::UnknownNode(id))?;
        let mut inputs: Vec<Option<Value>> = vec![None; node.input_types().len()];
        for edge in self
            .graph
            .connections()
            .filter(|edge| edge.destination == id)
        {
            let value = results
                .get(&edge.source)
                .and_then(|outputs| outputs.get(edge.source_port as usize))
                .cloned()
                .ok_or(ExecutionError::MissingInput {
                    node: id,
                    port: edge.destination_port,
                })?;
            let slot = inputs.get_mut(edge.destination_port as usize).ok_or(
                ExecutionError::MissingInput {
                    node: id,
                    port: edge.destination_port,
                },
            )?;
            *slot = Some(value);
        }
        inputs
            .into_iter()
            .enumerate()
            .map(|(port, value)| {
                value.ok_or(ExecutionError::MissingInput {
                    node: id,
                    port: port as u32,
                })
            })
            .collect()
    }

    fn evaluate_node(&self, id: NodeId, inputs: &[Value]) -> Result<Vec<Value>, ExecutionError> {
        let node = self.graph.node(id).ok_or(GraphError::UnknownNode(id))?;
        for (port, (value, expected)) in inputs.iter().zip(node.input_types()).enumerate() {
            if value.type_name() != expected {
                return Err(ExecutionError::InputType {
                    node: id,
                    port: port as u32,
                    expected: expected.clone(),
                    actual: value.type_name().into(),
                });
            }
        }
        let kernel = self
            .kernels
            .get(&id)
            .or_else(|| self.node_kernels.get(node.name()))
            .ok_or(ExecutionError::MissingKernel(id))?;
        let outputs = kernel
            .evaluate_node(node, inputs)
            .map_err(|message| ExecutionError::Kernel { node: id, message })?;
        if outputs.len() != node.output_types().len() {
            return Err(ExecutionError::OutputCount {
                node: id,
                expected: node.output_types().len(),
                actual: outputs.len(),
            });
        }
        for (port, (value, expected)) in outputs.iter().zip(node.output_types()).enumerate() {
            if value.type_name() != expected {
                return Err(ExecutionError::OutputType {
                    node: id,
                    port: port as u32,
                    expected: expected.clone(),
                    actual: value.type_name().into(),
                });
            }
        }
        Ok(outputs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ga_field::DomainRole;
    use crate::{Connection, Node};

    #[test]
    fn evaluates_pipeline_in_order_and_checks_output_contract() {
        let mut graph = Graph::new();
        let source = graph
            .add_node(Node::new("source", vec![], vec!["integer".into()]))
            .unwrap();
        let twice = graph
            .add_node(Node::new(
                "twice",
                vec!["integer".into()],
                vec!["integer".into()],
            ))
            .unwrap();
        graph
            .connect(Connection {
                source,
                source_port: 0,
                destination: twice,
                destination_port: 0,
            })
            .unwrap();
        let mut executor = Executor::new(&graph);
        executor
            .register(source, |_: &[Value]| Ok(vec![Value::Integer(21)]))
            .unwrap();
        executor
            .register(twice, |input: &[Value]| match input.first() {
                Some(Value::Integer(value)) => Ok(vec![Value::Integer(value * 2)]),
                _ => Err("expected integer".into()),
            })
            .unwrap();
        let output = executor.run().unwrap();
        assert_eq!(output[&twice], vec![Value::Integer(42)]);
        assert_eq!(executor.run_parallel(2).unwrap(), output);
        assert_eq!(
            executor.run_parallel(0),
            Err(ExecutionError::InvalidWorkerCount)
        );
    }

    #[test]
    fn targeted_execution_skips_unrelated_nodes_and_keeps_dependencies() {
        let mut graph = Graph::new();
        let source = graph
            .add_node(Node::new("source", vec![], vec!["integer".into()]))
            .unwrap();
        let sink = graph
            .add_node(Node::new(
                "sink",
                vec!["integer".into()],
                vec!["integer".into()],
            ))
            .unwrap();
        let unused = graph
            .add_node(Node::new("unused", vec![], vec!["integer".into()]))
            .unwrap();
        let unknown = graph
            .add_node(Node::new("removed", vec![], vec![]))
            .unwrap();
        graph.remove_node(unknown).unwrap();
        graph
            .connect(Connection {
                source,
                source_port: 0,
                destination: sink,
                destination_port: 0,
            })
            .unwrap();
        let mut executor = Executor::new(&graph);
        executor
            .register(source, |_: &[Value]| Ok(vec![Value::Integer(10)]))
            .unwrap();
        executor
            .register(sink, |inputs: &[Value]| Ok(vec![inputs[0].clone()]))
            .unwrap();
        let selected = executor.run_to(&[sink]).unwrap();
        assert_eq!(selected.len(), 2);
        assert!(!selected.contains_key(&unused));
        assert_eq!(executor.run_parallel_to(&[sink], 2).unwrap(), selected);
        assert!(matches!(
            executor.run_to(&[unknown]),
            Err(ExecutionError::Graph(GraphError::UnknownNode(_)))
        ));
    }

    #[test]
    fn registers_reusable_kernel_by_node_kind() {
        let mut graph = Graph::new();
        let first = graph
            .add_node(Node::new("constant", vec![], vec!["integer".into()]))
            .unwrap();
        let second = graph
            .add_node(Node::new("constant", vec![], vec!["integer".into()]))
            .unwrap();
        let mut executor = Executor::new(&graph);
        executor.register_kind("constant", |_: &[Value]| Ok(vec![Value::Integer(7)]));
        let values = executor.run().unwrap();
        assert_eq!(values[&first], vec![Value::Integer(7)]);
        assert_eq!(values[&second], vec![Value::Integer(7)]);
    }

    #[test]
    fn rejects_wrong_kernel_output_type() {
        let mut graph = Graph::new();
        let id = graph
            .add_node(Node::new("source", vec![], vec!["text".into()]))
            .unwrap();
        let mut executor = Executor::new(&graph);
        executor
            .register(id, |_: &[Value]| Ok(vec![Value::Bool(true)]))
            .unwrap();
        assert!(matches!(
            executor.run(),
            Err(ExecutionError::OutputType { .. })
        ));
    }

    #[test]
    fn json_round_trip_ga_values() {
        let pga = Pga3d::point(1.5, -2.0, 3.25)
            .unwrap()
            .add(&Pga3d::basis_blade(3).unwrap())
            .unwrap();
        let encoded = Value::Pga3d(pga).to_json_value().unwrap();
        let payload = encoded
            .get("value")
            .and_then(json::Value::as_array)
            .unwrap();
        assert_eq!(
            encoded.get("type").and_then(json::Value::as_str),
            Some("pga3d")
        );
        assert_eq!(payload.len(), 16);
        let text = json::to_string(&encoded).unwrap();
        let decoded = Value::from_json_value(&json::parse(&text).unwrap()).unwrap();
        assert_eq!(decoded, Value::Pga3d(pga));

        let motor = Motor::from_axis_angle(
            [0.0, 0.0, 1.0],
            std::f32::consts::FRAC_PI_2,
            [1.0, 2.0, 3.0],
        )
        .unwrap();
        let encoded = Value::Motor(motor).to_json_value().unwrap();
        assert_eq!(
            encoded.get("type").and_then(json::Value::as_str),
            Some("motor")
        );
        let text = json::to_string(&encoded).unwrap();
        let decoded = Value::from_json_value(&json::parse(&text).unwrap()).unwrap();
        let Value::Motor(decoded_motor) = decoded else {
            panic!("expected motor value");
        };
        assert!(motor.approx_eq(&decoded_motor, 1e-5));
    }

    #[test]
    fn json_rejects_invalid_ga_values() {
        let encode = |kind: &str, coefficients: &[f32; 16]| {
            let mut object = json::Value::object();
            object.insert("type", json::Value::string(kind)).unwrap();
            object
                .insert(
                    "value",
                    json::Value::Array(
                        coefficients
                            .iter()
                            .map(|value| json::Value::Number(f64::from(*value)))
                            .collect(),
                    ),
                )
                .unwrap();
            object
        };

        let mut short = json::Value::object();
        short.insert("type", json::Value::string("pga3d")).unwrap();
        short
            .insert(
                "value",
                json::Value::Array(vec![json::Value::Number(0.0); 15]),
            )
            .unwrap();
        assert_eq!(Value::from_json_value(&short), Err(JsonError::Type));

        let mut wrong_element = json::Value::object();
        wrong_element
            .insert("type", json::Value::string("pga3d"))
            .unwrap();
        let mut entries = vec![json::Value::Number(0.0); 16];
        entries[7] = json::Value::Bool(true);
        wrong_element
            .insert("value", json::Value::Array(entries))
            .unwrap();
        assert_eq!(Value::from_json_value(&wrong_element), Err(JsonError::Type));

        let mut coefficients = [0.0f32; 16];
        coefficients[0] = f32::NAN;
        assert_eq!(
            Value::from_json_value(&encode("pga3d", &coefficients)),
            Err(JsonError::NonFinite)
        );

        let mut overflow = json::Value::object();
        overflow
            .insert("type", json::Value::string("pga3d"))
            .unwrap();
        let mut entries = vec![json::Value::Number(0.0); 16];
        entries[0] = json::Value::Number(1.0e300);
        overflow
            .insert("value", json::Value::Array(entries))
            .unwrap();
        assert_eq!(Value::from_json_value(&overflow), Err(JsonError::NonFinite));

        let mut odd = [0.0f32; 16];
        odd[1] = 1.0;
        assert_eq!(
            Value::from_json_value(&encode("motor", &odd)),
            Err(JsonError::Type)
        );

        let mut non_versor = [0.0f32; 16];
        non_versor[0] = 1.0;
        non_versor[15] = 1.0;
        assert_eq!(
            Value::from_json_value(&encode("motor", &non_versor)),
            Err(JsonError::Type)
        );

        let missing_type = json::Value::object();
        assert_eq!(
            Value::from_json_value(&missing_type),
            Err(JsonError::MissingField("type".into()))
        );
        let mut missing_value = json::Value::object();
        missing_value
            .insert("type", json::Value::string("pga3d"))
            .unwrap();
        assert_eq!(
            Value::from_json_value(&missing_value),
            Err(JsonError::MissingField("value".into()))
        );
    }

    fn sample_ga_value() -> GaValue {
        let mut coefficients = [0.0f32; 16];
        coefficients[0] = 1.5;
        coefficients[3] = -2.0;
        coefficients[15] = 0.25;
        let multivector = Pga3d::from_coefficients(coefficients).unwrap();
        GaValue::new(multivector, DomainRole::Sound).unwrap()
    }

    #[test]
    fn json_round_trip_ga_value() {
        let ga = sample_ga_value();
        let encoded = Value::GaValue(ga).to_json_value().unwrap();
        let keys: Vec<&str> = encoded
            .as_object()
            .unwrap()
            .iter()
            .map(|(key, _)| key.as_str())
            .collect();
        assert_eq!(keys, vec!["type", "value"]);
        assert_eq!(
            encoded.get("type").and_then(json::Value::as_str),
            Some("ga_value")
        );
        let payload = encoded.get("value").unwrap();
        assert_eq!(payload, &ga.to_json_value().unwrap());
        let payload_keys: Vec<&str> = payload
            .as_object()
            .unwrap()
            .iter()
            .map(|(key, _)| key.as_str())
            .collect();
        assert_eq!(payload_keys, vec!["schema", "role", "coeffs"]);
        assert_eq!(payload.get("schema").and_then(json::Value::as_u64), Some(1));
        assert_eq!(
            payload.get("role").and_then(json::Value::as_str),
            Some("sound")
        );
        assert_eq!(
            payload
                .get("coeffs")
                .and_then(json::Value::as_array)
                .map(<[json::Value]>::len),
            Some(16)
        );

        let text = json::to_string(&encoded).unwrap();
        let decoded = Value::from_json_value(&json::parse(&text).unwrap()).unwrap();
        assert_eq!(decoded, Value::GaValue(ga));
    }

    #[test]
    fn json_rejects_invalid_ga_value_payloads() {
        let ga = sample_ga_value();
        let encoded = Value::GaValue(ga).to_json_value().unwrap();
        let payload = encoded.get("value").unwrap().clone();
        let with_value = |value: json::Value| {
            let mut object = json::Value::object();
            object
                .insert("type", json::Value::string("ga_value"))
                .unwrap();
            object.insert("value", value).unwrap();
            object
        };
        let with_field = |key: &str, replacement: json::Value| {
            let mut object = json::Value::object();
            for (name, entry) in payload.as_object().unwrap() {
                let entry = if name == key {
                    replacement.clone()
                } else {
                    entry.clone()
                };
                object.insert(name.clone(), entry).unwrap();
            }
            with_value(object)
        };

        assert_eq!(
            Value::from_json_value(&with_field("schema", json::Value::Number(2.0))),
            Err(JsonError::Type)
        );
        assert_eq!(
            Value::from_json_value(&with_field("schema", json::Value::string("1"))),
            Err(JsonError::Type)
        );
        assert_eq!(
            Value::from_json_value(&with_field("role", json::Value::string("Physics"))),
            Err(JsonError::Type)
        );
        assert_eq!(
            Value::from_json_value(&with_field("role", json::Value::Number(1.0))),
            Err(JsonError::Type)
        );
        assert_eq!(
            Value::from_json_value(&with_field(
                "coeffs",
                json::Value::Array(vec![json::Value::Number(0.0); 15])
            )),
            Err(JsonError::Type)
        );
        assert_eq!(
            Value::from_json_value(&with_field(
                "coeffs",
                json::Value::Array(vec![json::Value::Number(0.0); 17])
            )),
            Err(JsonError::Type)
        );
        let mut nan = vec![json::Value::Number(0.0); 16];
        nan[0] = json::Value::Number(f64::NAN);
        assert_eq!(
            Value::from_json_value(&with_field("coeffs", json::Value::Array(nan))),
            Err(JsonError::NonFinite)
        );
        let mut wrong_element = vec![json::Value::Number(0.0); 16];
        wrong_element[3] = json::Value::Bool(true);
        assert_eq!(
            Value::from_json_value(&with_field("coeffs", json::Value::Array(wrong_element))),
            Err(JsonError::Type)
        );
        assert_eq!(
            Value::from_json_value(&with_value(json::Value::Array(vec![]))),
            Err(JsonError::Type)
        );
        assert_eq!(
            Value::from_json_value(&with_value(json::Value::Number(1.0))),
            Err(JsonError::Type)
        );
        let mut extra = json::Value::object();
        for (name, entry) in payload.as_object().unwrap() {
            extra.insert(name.clone(), entry.clone()).unwrap();
        }
        extra.insert("extra", json::Value::Bool(true)).unwrap();
        assert_eq!(
            Value::from_json_value(&with_value(extra)),
            Err(JsonError::Type)
        );
        let mut missing_value = json::Value::object();
        missing_value
            .insert("type", json::Value::string("ga_value"))
            .unwrap();
        assert_eq!(
            Value::from_json_value(&missing_value),
            Err(JsonError::MissingField("value".into()))
        );
    }

    #[test]
    fn ga_value_and_field_value_contracts() {
        let ga = sample_ga_value();
        assert_eq!(Value::GaValue(ga).type_name(), "ga_value");
        assert_eq!(Value::GaValue(ga).clone(), Value::GaValue(ga));
        assert_ne!(
            Value::GaValue(ga),
            Value::GaValue(ga.with_role(DomainRole::Light))
        );

        let field = GaField::from_fn([2, 1, 1], [0.0; 3], [1.0; 3], DomainRole::Space, |_| {
            Ok(Pga3d::zero())
        })
        .unwrap();
        let value = Value::GaField(Arc::new(field));
        assert_eq!(value.type_name(), "ga_field");
        assert_eq!(value.clone(), value);
        let other = Value::GaField(Arc::new(
            GaField::from_fn([2, 1, 1], [0.0; 3], [1.0; 3], DomainRole::Light, |_| {
                Ok(Pga3d::zero())
            })
            .unwrap(),
        ));
        assert_ne!(value, other);
        assert_eq!(
            value.to_json_value(),
            Err(JsonError::UnsupportedValue("ga_field"))
        );

        let mut encoded_field = json::Value::object();
        encoded_field
            .insert("type", json::Value::string("ga_field"))
            .unwrap();
        encoded_field.insert("value", json::Value::Null).unwrap();
        assert_eq!(
            Value::from_json_value(&encoded_field),
            Err(JsonError::UnsupportedValue("ga_field"))
        );
    }

    #[test]
    fn graph_json_round_trip_preserves_ga_parameters() {
        let mut graph = Graph::new();
        let node = graph
            .add_node(Node::new(
                "ConstantMultivectorPGA",
                vec![],
                vec!["pga3d".into()],
            ))
            .unwrap();
        let pga = Pga3d::point(1.0, -2.0, 3.0).unwrap();
        let motor = Motor::from_axis_angle(
            [0.0, 0.0, 1.0],
            std::f32::consts::FRAC_PI_2,
            [1.0, 2.0, 3.0],
        )
        .unwrap();
        {
            let node = graph.node_mut(node).unwrap();
            node.set_parameter("value", Value::Pga3d(pga));
            node.set_parameter("motor", Value::Motor(motor));
        }
        let text = graph.to_json().unwrap();
        let restored = Graph::from_json(&text).unwrap();
        let restored_node = restored.node(node).unwrap();
        assert_eq!(restored_node.parameter("value"), Some(&Value::Pga3d(pga)));
        let Some(Value::Motor(restored_motor)) = restored_node.parameter("motor") else {
            panic!("expected motor parameter");
        };
        assert!(motor.approx_eq(restored_motor, 1e-5));
    }
}
