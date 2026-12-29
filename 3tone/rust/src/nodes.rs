//! First-party node kernels migrated from the legacy core node collection.

use std::sync::Arc;

use crate::assets::AssetManager;
use crate::math::{Quaternion, Vector3};
use crate::types::TypeRegistry;
use crate::{Executor, Node, NodeKernel, Value};

struct ConstantKernel;
impl NodeKernel for ConstantKernel {
    fn evaluate(&self, _: &[Value]) -> Result<Vec<Value>, String> {
        Err("constant kernel requires node parameters".into())
    }
    fn evaluate_node(&self, node: &Node, inputs: &[Value]) -> Result<Vec<Value>, String> {
        if !inputs.is_empty() {
            return Err("constant nodes do not accept inputs".into());
        }
        let value = node
            .parameter("value")
            .ok_or_else(|| "constant node is missing its value parameter".to_owned())?;
        let expected = node
            .output_types()
            .first()
            .ok_or_else(|| "constant node must declare one output".to_owned())?;
        if value.type_name() != expected {
            return Err(format!(
                "constant value type {} does not match declared output {expected}",
                value.type_name()
            ));
        }
        Ok(vec![value.clone()])
    }
}

struct ConversionKernel {
    converters: TypeRegistry,
}
impl NodeKernel for ConversionKernel {
    fn evaluate(&self, _: &[Value]) -> Result<Vec<Value>, String> {
        Err("conversion kernel requires its target type".into())
    }
    fn evaluate_node(&self, node: &Node, inputs: &[Value]) -> Result<Vec<Value>, String> {
        let [input] = inputs else {
            return Err("Convert expects one input".into());
        };
        let Some(Value::Text(target)) = node.parameter("target") else {
            return Err("Convert node is missing target type".into());
        };
        self.converters
            .convert(input, target)
            .map(|value| vec![value])
            .map_err(|error| error.to_string())
    }
}

struct GainKernel;
impl NodeKernel for GainKernel {
    fn evaluate(&self, _: &[Value]) -> Result<Vec<Value>, String> {
        Err("Gain requires its node gain parameter".into())
    }
    fn evaluate_node(&self, node: &Node, inputs: &[Value]) -> Result<Vec<Value>, String> {
        let [Value::Number(input)] = inputs else {
            return Err("Gain expects one number input".into());
        };
        let Some(Value::Number(gain)) = node.parameter("gain") else {
            return Err("Gain requires a numeric gain parameter".into());
        };
        Ok(vec![Value::Number(*input * *gain)])
    }
}

struct AssetNodeKernel {
    manager: Arc<AssetManager>,
}
impl NodeKernel for AssetNodeKernel {
    fn evaluate(&self, _: &[Value]) -> Result<Vec<Value>, String> {
        Err("AssetNode requires node parameters".into())
    }
    fn evaluate_node(&self, node: &Node, inputs: &[Value]) -> Result<Vec<Value>, String> {
        if !inputs.is_empty() {
            return Err("AssetNode does not accept inputs".into());
        }
        let Some(Value::Text(path)) = node.parameter("path") else {
            return Err("AssetNode requires a text path parameter".into());
        };
        let asset_type = match node.parameter("assetType") {
            Some(Value::Text(kind)) => kind.as_str(),
            Some(other) => {
                return Err(format!(
                    "AssetNode assetType must be text, got {}",
                    other.type_name()
                ))
            }
            None => "texture",
        };
        match asset_type {
            "texture" => self
                .manager
                .load_texture(path)
                .map(|texture| vec![Value::Texture(texture)])
                .map_err(|error| error.to_string()),
            "mesh" => self
                .manager
                .load_mesh(path)
                .map(|mesh| vec![Value::Mesh(mesh)])
                .map_err(|error| error.to_string()),
            other => Err(format!("AssetNode has unknown assetType {other}")),
        }
    }
}

/// Register the filesystem-backed `AssetNode` kernel. Loaded assets flow through the
/// graph as shared [`Value::Texture`]/[`Value::Mesh`] handles cached by the manager.
pub fn register_asset_kernels(executor: &mut Executor<'_>, manager: Arc<AssetManager>) {
    executor.register_kind("AssetNode", AssetNodeKernel { manager });
}

/// Register engine-owned kernels by the node names used in serialized graphs.
pub fn register_core_kernels(executor: &mut Executor<'_>) {
    register_core_kernels_with_types(executor, TypeRegistry::default());
}

pub fn register_core_kernels_with_types(executor: &mut Executor<'_>, converters: TypeRegistry) {
    executor.register_kind("Convert", ConversionKernel { converters });
    executor.register_kind("ConstantInt", ConstantKernel);
    executor.register_kind("ConstantFloat", ConstantKernel);
    executor.register_kind("ConstantVec3", ConstantKernel);
    executor.register_kind("ConstantQuaternion", ConstantKernel);
    executor.register_kind("Add", |inputs: &[Value]| {
        if inputs.len() != 2 {
            return Err("Add expects exactly two inputs".into());
        }
        match (&inputs[0], &inputs[1]) {
            (Value::Integer(a), Value::Integer(b)) => a
                .checked_add(*b)
                .map(Value::Integer)
                .map(|sum| vec![sum])
                .ok_or_else(|| "integer addition overflow".into()),
            (Value::Number(a), Value::Number(b)) => Ok(vec![Value::Number(*a + *b)]),
            (a, b) => Err(format!(
                "Add requires matching numeric inputs, got {} and {}",
                a.type_name(),
                b.type_name()
            )),
        }
    });
    executor.register_kind("Gain", GainKernel);
    executor.register_kind("Vector3Add", |inputs: &[Value]| match inputs {
        [Value::Vector3(a), Value::Vector3(b)] => Ok(vec![Value::Vector3([
            a[0] + b[0],
            a[1] + b[1],
            a[2] + b[2],
        ])]),
        _ => Err("Vector3Add expects two vec3 inputs".into()),
    });
    executor.register_kind("Vector3Dot", |inputs: &[Value]| match inputs {
        [Value::Vector3(a), Value::Vector3(b)] => Ok(vec![Value::Number(f64::from(
            a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
        ))]),
        _ => Err("Vector3Dot expects two vec3 inputs".into()),
    });
    executor.register_kind("Vector3Cross", |inputs: &[Value]| match inputs {
        [Value::Vector3(a), Value::Vector3(b)] => Ok(vec![Value::Vector3([
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ])]),
        _ => Err("Vector3Cross expects two vec3 inputs".into()),
    });
    executor.register_kind("Vector3Normalize", |inputs: &[Value]| match inputs {
        [Value::Vector3(v)] => Vector3 {
            x: v[0],
            y: v[1],
            z: v[2],
        }
        .normalized()
        .map(|n| vec![Value::Vector3([n.x, n.y, n.z])])
        .map_err(|e| e.to_string()),
        _ => Err("Vector3Normalize expects one vec3 input".into()),
    });
    executor.register_kind("QuaternionSlerp", |inputs: &[Value]| match inputs {
        [Value::Quaternion(a), Value::Quaternion(b), Value::Number(t)] => Quaternion {
            x: a[0],
            y: a[1],
            z: a[2],
            w: a[3],
        }
        .slerp(
            Quaternion {
                x: b[0],
                y: b[1],
                z: b[2],
                w: b[3],
            },
            *t as f32,
        )
        .map(|q| vec![Value::Quaternion([q.x, q.y, q.z, q.w])])
        .map_err(|e| e.to_string()),
        _ => Err("QuaternionSlerp expects quaternion, quaternion, number".into()),
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Connection, Graph};
    #[test]
    fn inserts_registered_conversion_kernel_transactionally() {
        let mut graph = Graph::new();
        let constant = graph
            .add_node(Node::new("ConstantInt", vec![], vec!["integer".into()]))
            .unwrap();
        let gain = graph
            .add_node(Node::new(
                "Gain",
                vec!["number".into()],
                vec!["number".into()],
            ))
            .unwrap();
        graph
            .node_mut(constant)
            .unwrap()
            .set_parameter("value", Value::Integer(8));
        graph
            .node_mut(gain)
            .unwrap()
            .set_parameter("gain", Value::Number(0.5));
        let converters = TypeRegistry::default();
        graph
            .connect_converting(
                Connection {
                    source: constant,
                    source_port: 0,
                    destination: gain,
                    destination_port: 0,
                },
                &converters,
            )
            .unwrap();
        assert_eq!(graph.nodes().count(), 3);
        let mut executor = Executor::new(&graph);
        register_core_kernels_with_types(&mut executor, converters);
        assert_eq!(executor.run().unwrap()[&gain], vec![Value::Number(4.0)]);
    }

    #[test]
    fn failed_converting_connection_rolls_back_intermediate_node() {
        let mut graph = Graph::new();
        let integer = graph
            .add_node(Node::new("ConstantInt", vec![], vec!["integer".into()]))
            .unwrap();
        let number = graph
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
            .connect(Connection {
                source: number,
                source_port: 0,
                destination: gain,
                destination_port: 0,
            })
            .unwrap();
        let error = graph.connect_converting(
            Connection {
                source: integer,
                source_port: 0,
                destination: gain,
                destination_port: 0,
            },
            &TypeRegistry::default(),
        );
        assert!(matches!(
            error,
            Err(crate::GraphError::InputAlreadyConnected { .. })
        ));
        assert_eq!(graph.nodes().count(), 3);
        assert_eq!(graph.connections().count(), 1);
    }

    #[test]
    fn evaluates_vector_math_nodes() {
        let mut graph = Graph::new();
        let x = graph
            .add_node(Node::new("ConstantVec3", vec![], vec!["vec3".into()]))
            .unwrap();
        let y = graph
            .add_node(Node::new("ConstantVec3", vec![], vec!["vec3".into()]))
            .unwrap();
        let cross = graph
            .add_node(Node::new(
                "Vector3Cross",
                vec!["vec3".into(), "vec3".into()],
                vec!["vec3".into()],
            ))
            .unwrap();
        graph
            .node_mut(x)
            .unwrap()
            .set_parameter("value", Value::Vector3([1.0, 0.0, 0.0]));
        graph
            .node_mut(y)
            .unwrap()
            .set_parameter("value", Value::Vector3([0.0, 1.0, 0.0]));
        graph
            .connect(Connection {
                source: x,
                source_port: 0,
                destination: cross,
                destination_port: 0,
            })
            .unwrap();
        graph
            .connect(Connection {
                source: y,
                source_port: 0,
                destination: cross,
                destination_port: 1,
            })
            .unwrap();
        let mut executor = Executor::new(&graph);
        register_core_kernels(&mut executor);
        assert_eq!(
            executor.run().unwrap()[&cross],
            vec![Value::Vector3([0.0, 0.0, 1.0])]
        );
    }

    #[test]
    fn evaluates_serializable_constants_and_addition() {
        let mut graph = Graph::new();
        let left = graph
            .add_node(Node::new("ConstantInt", vec![], vec!["integer".into()]))
            .unwrap();
        let right = graph
            .add_node(Node::new("ConstantInt", vec![], vec!["integer".into()]))
            .unwrap();
        let add = graph
            .add_node(Node::new(
                "Add",
                vec!["integer".into(), "integer".into()],
                vec!["integer".into()],
            ))
            .unwrap();
        graph
            .node_mut(left)
            .unwrap()
            .set_parameter("value", Value::Integer(19));
        graph
            .node_mut(right)
            .unwrap()
            .set_parameter("value", Value::Integer(23));
        graph
            .connect(Connection {
                source: left,
                source_port: 0,
                destination: add,
                destination_port: 0,
            })
            .unwrap();
        graph
            .connect(Connection {
                source: right,
                source_port: 0,
                destination: add,
                destination_port: 1,
            })
            .unwrap();
        let mut executor = Executor::new(&graph);
        register_core_kernels(&mut executor);
        assert_eq!(executor.run().unwrap()[&add], vec![Value::Integer(42)]);
    }
}
