//! Deterministic, backend-agnostic evaluation of node graphs.

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::{Graph, GraphError, Node, NodeId};

/// Runtime value types supported by the portable core. Backend resources are handles,
/// not raw pointers, and can be added without weakening the core's safety guarantees.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub enum Value {
    Bool(bool),
    Integer(i64),
    Number(f64),
    Text(String),
    Bytes(Vec<u8>),
}

impl Value {
    #[must_use]
    pub const fn type_name(&self) -> &'static str {
        match self {
            Self::Bool(_) => "bool",
            Self::Integer(_) => "integer",
            Self::Number(_) => "number",
            Self::Text(_) => "text",
            Self::Bytes(_) => "bytes",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum ExecutionError {
    Graph(GraphError),
    MissingKernel(NodeId),
    MissingInput { node: NodeId, port: u32 },
    InputType { node: NodeId, port: u32, expected: String, actual: String },
    OutputCount { node: NodeId, expected: usize, actual: usize },
    OutputType { node: NodeId, port: u32, expected: String, actual: String },
    Kernel { node: NodeId, message: String },
}

impl From<GraphError> for ExecutionError {
    fn from(value: GraphError) -> Self { Self::Graph(value) }
}

impl fmt::Display for ExecutionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Graph(error) => write!(f, "graph error: {error}"),
            Self::MissingKernel(id) => write!(f, "node {} has no registered evaluator", id.get()),
            Self::MissingInput { node, port } => write!(f, "node {} input {port} has no value", node.get()),
            Self::InputType { node, port, expected, actual } => write!(f, "node {} input {port}: expected {expected}, got {actual}", node.get()),
            Self::OutputCount { node, expected, actual } => write!(f, "node {} returned {actual} outputs; expected {expected}", node.get()),
            Self::OutputType { node, port, expected, actual } => write!(f, "node {} output {port}: expected {expected}, got {actual}", node.get()),
            Self::Kernel { node, message } => write!(f, "node {} evaluator failed: {message}", node.get()),
        }
    }
}

impl std::error::Error for ExecutionError {}

/// Evaluation callback. Implementations should be deterministic and avoid external
/// side effects; render/audio side effects belong in explicit sink nodes.
pub trait NodeKernel: Send + Sync {
    fn evaluate(&self, inputs: &[Value]) -> Result<Vec<Value>, String>;

    fn evaluate_node(&self, _node: &Node, inputs: &[Value]) -> Result<Vec<Value>, String> {
        self.evaluate(inputs)
    }
}

impl<F> NodeKernel for F
where
    F: Fn(&[Value]) -> Result<Vec<Value>, String> + Send + Sync,
{
    fn evaluate(&self, inputs: &[Value]) -> Result<Vec<Value>, String> { self(inputs) }
}

/// Executes a graph in topological order. Kernels are registered by stable node ID;
/// returned values are indexed by node ID and output-port index.
pub struct Executor<'a> {
    graph: &'a Graph,
    kernels: BTreeMap<NodeId, Box<dyn NodeKernel>>,
    node_kernels: BTreeMap<String, Box<dyn NodeKernel>>,
}

impl<'a> Executor<'a> {
    #[must_use]
    pub fn new(graph: &'a Graph) -> Self { Self { graph, kernels: BTreeMap::new(), node_kernels: BTreeMap::new() } }

    /// Register a reusable implementation for every node with this name. An instance-
    /// specific registration takes precedence.
    pub fn register_kind<K: NodeKernel + 'static>(&mut self, kind: impl Into<String>, kernel: K) {
        self.node_kernels.insert(kind.into(), Box::new(kernel));
    }

    pub fn register<K: NodeKernel + 'static>(&mut self, id: NodeId, kernel: K) -> Result<(), ExecutionError> {
        if self.graph.node(id).is_none() { return Err(GraphError::UnknownNode(id).into()); }
        self.kernels.insert(id, Box::new(kernel));
        Ok(())
    }

    pub fn run(&self) -> Result<BTreeMap<NodeId, Vec<Value>>, ExecutionError> {
        let order = self.graph.topological_order()?;
        let mut results: BTreeMap<NodeId, Vec<Value>> = BTreeMap::new();
        for id in order {
            let node = self.graph.node(id).ok_or(GraphError::UnknownNode(id))?;
            let mut inputs: Vec<Option<Value>> = vec![None; node.input_types().len()];
            for edge in self.graph.connections().filter(|edge| edge.destination == id) {
                let value = results.get(&edge.source)
                    .and_then(|outputs| outputs.get(edge.source_port as usize))
                    .cloned()
                    .ok_or(ExecutionError::MissingInput { node: id, port: edge.destination_port })?;
                inputs[edge.destination_port as usize] = Some(value);
            }
            let inputs: Vec<Value> = inputs.into_iter().enumerate().map(|(port, value)| {
                value.ok_or(ExecutionError::MissingInput { node: id, port: port as u32 })
            }).collect::<Result<_, _>>()?;
            for (port, (value, expected)) in inputs.iter().zip(node.input_types()).enumerate() {
                if value.type_name() != expected {
                    return Err(ExecutionError::InputType { node: id, port: port as u32, expected: expected.clone(), actual: value.type_name().into() });
                }
            }
            let kernel = self.kernels.get(&id).or_else(|| self.node_kernels.get(node.name()))
                .ok_or(ExecutionError::MissingKernel(id))?;
            let outputs = kernel.evaluate_node(node, &inputs).map_err(|message| ExecutionError::Kernel { node: id, message })?;
            if outputs.len() != node.output_types().len() {
                return Err(ExecutionError::OutputCount { node: id, expected: node.output_types().len(), actual: outputs.len() });
            }
            for (port, (value, expected)) in outputs.iter().zip(node.output_types()).enumerate() {
                if value.type_name() != expected {
                    return Err(ExecutionError::OutputType { node: id, port: port as u32, expected: expected.clone(), actual: value.type_name().into() });
                }
            }
            results.insert(id, outputs);
        }
        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Connection, Node};

    #[test]
    fn evaluates_pipeline_in_order_and_checks_output_contract() {
        let mut graph = Graph::new();
        let source = graph.add_node(Node::new("source", vec![], vec!["integer".into()])).unwrap();
        let twice = graph.add_node(Node::new("twice", vec!["integer".into()], vec!["integer".into()])).unwrap();
        graph.connect(Connection { source, source_port: 0, destination: twice, destination_port: 0 }).unwrap();
        let mut executor = Executor::new(&graph);
        executor.register(source, |_: &[Value]| Ok(vec![Value::Integer(21)])).unwrap();
        executor.register(twice, |input: &[Value]| match input.first() {
            Some(Value::Integer(value)) => Ok(vec![Value::Integer(value * 2)]),
            _ => Err("expected integer".into()),
        }).unwrap();
        let output = executor.run().unwrap();
        assert_eq!(output[&twice], vec![Value::Integer(42)]);
    }

    #[test]
    fn registers_reusable_kernel_by_node_kind() {
        let mut graph = Graph::new();
        let first = graph.add_node(Node::new("constant", vec![], vec!["integer".into()])).unwrap();
        let second = graph.add_node(Node::new("constant", vec![], vec!["integer".into()])).unwrap();
        let mut executor = Executor::new(&graph);
        executor.register_kind("constant", |_: &[Value]| Ok(vec![Value::Integer(7)]));
        let values = executor.run().unwrap();
        assert_eq!(values[&first], vec![Value::Integer(7)]);
        assert_eq!(values[&second], vec![Value::Integer(7)]);
    }

    #[test]
    fn rejects_wrong_kernel_output_type() {
        let mut graph = Graph::new();
        let id = graph.add_node(Node::new("source", vec![], vec!["text".into()])).unwrap();
        let mut executor = Executor::new(&graph);
        executor.register(id, |_: &[Value]| Ok(vec![Value::Bool(true)])).unwrap();
        assert!(matches!(executor.run(), Err(ExecutionError::OutputType { .. })));
    }
}
