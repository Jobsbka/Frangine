//! Validated node definition registry and constructor API.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::{Node, Value};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PortDefinition {
    pub name: String,
    pub type_name: String,
    pub required: bool,
}
impl PortDefinition {
    #[must_use]
    pub fn required(name: impl Into<String>, type_name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            type_name: type_name.into(),
            required: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct NodeDefinition {
    pub name: String,
    pub inputs: Vec<PortDefinition>,
    pub outputs: Vec<PortDefinition>,
    pub parameters: BTreeMap<String, Value>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FactoryError {
    EmptyName,
    DuplicateNode(String),
    UnknownNode(String),
    InvalidPort(String),
    DuplicatePort(String),
    InvalidParameter(String),
}
impl fmt::Display for FactoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "node factory error: {self:?}")
    }
}
impl std::error::Error for FactoryError {}

#[derive(Clone, Debug, Default)]
pub struct NodeFactory {
    definitions: BTreeMap<String, NodeDefinition>,
}
impl NodeFactory {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, definition: NodeDefinition) -> Result<(), FactoryError> {
        if definition.name.trim().is_empty() {
            return Err(FactoryError::EmptyName);
        }
        validate_ports(&definition.inputs)?;
        validate_ports(&definition.outputs)?;
        validate_parameters(&definition)?;
        let name = definition.name.clone();
        if self.definitions.contains_key(&name) {
            return Err(FactoryError::DuplicateNode(name));
        }
        self.definitions.insert(name, definition);
        Ok(())
    }

    #[must_use]
    pub fn definition(&self, name: &str) -> Option<&NodeDefinition> {
        self.definitions.get(name)
    }
    pub fn definitions(&self) -> impl Iterator<Item = &NodeDefinition> {
        self.definitions.values()
    }

    pub fn create(&self, name: &str) -> Result<Node, FactoryError> {
        let definition = self
            .definitions
            .get(name)
            .ok_or_else(|| FactoryError::UnknownNode(name.into()))?;
        let mut node = Node::new(
            name,
            definition
                .inputs
                .iter()
                .map(|p| p.type_name.clone())
                .collect(),
            definition
                .outputs
                .iter()
                .map(|p| p.type_name.clone())
                .collect(),
        );
        for (key, value) in &definition.parameters {
            node.set_parameter(key.clone(), value.clone());
        }
        Ok(node)
    }

    pub fn register_core(&mut self) -> Result<(), FactoryError> {
        let mut constant_int = NodeDefinition {
            name: "ConstantInt".into(),
            inputs: vec![],
            outputs: vec![PortDefinition::required("value", "integer")],
            parameters: BTreeMap::new(),
        };
        constant_int
            .parameters
            .insert("value".into(), Value::Integer(0));
        self.register(constant_int)?;
        let mut constant_number = NodeDefinition {
            name: "ConstantFloat".into(),
            inputs: vec![],
            outputs: vec![PortDefinition::required("value", "number")],
            parameters: BTreeMap::new(),
        };
        constant_number
            .parameters
            .insert("value".into(), Value::Number(0.0));
        self.register(constant_number)?;
        let mut constant_vec3 = NodeDefinition {
            name: "ConstantVec3".into(),
            inputs: vec![],
            outputs: vec![PortDefinition::required("value", "vec3")],
            parameters: BTreeMap::new(),
        };
        constant_vec3
            .parameters
            .insert("value".into(), Value::Vector3([0.0, 0.0, 0.0]));
        self.register(constant_vec3)?;
        let mut constant_quaternion = NodeDefinition {
            name: "ConstantQuaternion".into(),
            inputs: vec![],
            outputs: vec![PortDefinition::required("value", "quaternion")],
            parameters: BTreeMap::new(),
        };
        constant_quaternion
            .parameters
            .insert("value".into(), Value::Quaternion([0.0, 0.0, 0.0, 1.0]));
        self.register(constant_quaternion)?;
        self.register(NodeDefinition {
            name: "Add".into(),
            inputs: vec![
                PortDefinition::required("a", "integer"),
                PortDefinition::required("b", "integer"),
            ],
            outputs: vec![PortDefinition::required("sum", "integer")],
            parameters: BTreeMap::new(),
        })?;
        let mut gain = NodeDefinition {
            name: "Gain".into(),
            inputs: vec![PortDefinition::required("input", "number")],
            outputs: vec![PortDefinition::required("output", "number")],
            parameters: BTreeMap::new(),
        };
        gain.parameters.insert("gain".into(), Value::Number(1.0));
        self.register(gain)?;
        self.register(NodeDefinition {
            name: "Vector3Add".into(),
            inputs: vec![
                PortDefinition::required("a", "vec3"),
                PortDefinition::required("b", "vec3"),
            ],
            outputs: vec![PortDefinition::required("sum", "vec3")],
            parameters: BTreeMap::new(),
        })?;
        self.register(NodeDefinition {
            name: "Vector3Dot".into(),
            inputs: vec![
                PortDefinition::required("a", "vec3"),
                PortDefinition::required("b", "vec3"),
            ],
            outputs: vec![PortDefinition::required("dot", "number")],
            parameters: BTreeMap::new(),
        })?;
        self.register(NodeDefinition {
            name: "Vector3Cross".into(),
            inputs: vec![
                PortDefinition::required("a", "vec3"),
                PortDefinition::required("b", "vec3"),
            ],
            outputs: vec![PortDefinition::required("cross", "vec3")],
            parameters: BTreeMap::new(),
        })?;
        self.register(NodeDefinition {
            name: "Vector3Normalize".into(),
            inputs: vec![PortDefinition::required("vector", "vec3")],
            outputs: vec![PortDefinition::required("normalized", "vec3")],
            parameters: BTreeMap::new(),
        })?;
        self.register(NodeDefinition {
            name: "QuaternionSlerp".into(),
            inputs: vec![
                PortDefinition::required("a", "quaternion"),
                PortDefinition::required("b", "quaternion"),
                PortDefinition::required("t", "number"),
            ],
            outputs: vec![PortDefinition::required("result", "quaternion")],
            parameters: BTreeMap::new(),
        })
    }
}

fn validate_ports(ports: &[PortDefinition]) -> Result<(), FactoryError> {
    let mut names = BTreeSet::new();
    for port in ports {
        if port.name.trim().is_empty() || port.type_name.trim().is_empty() {
            return Err(FactoryError::InvalidPort(port.name.clone()));
        }
        if !names.insert(port.name.as_str()) {
            return Err(FactoryError::DuplicatePort(port.name.clone()));
        }
    }
    Ok(())
}

fn validate_parameters(definition: &NodeDefinition) -> Result<(), FactoryError> {
    for (key, value) in &definition.parameters {
        if key.trim().is_empty() {
            return Err(FactoryError::InvalidParameter(key.clone()));
        }
        value
            .validate_finite()
            .map_err(|_| FactoryError::InvalidParameter(key.clone()))?;
    }
    if let Some(value) = definition.parameters.get("value") {
        if definition.outputs.len() == 1 {
            let expected = &definition.outputs[0].type_name;
            if value.type_name() != expected {
                return Err(FactoryError::InvalidParameter("value".into()));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn core_factory_creates_nodes_with_default_parameters() {
        let mut factory = NodeFactory::new();
        factory.register_core().unwrap();
        let node = factory.create("ConstantInt").unwrap();
        assert_eq!(node.parameter("value"), Some(&Value::Integer(0)));
        assert_eq!(node.output_types(), &[String::from("integer")]);
        let add = factory.definition("Add").unwrap();
        assert_eq!(add.inputs[0].type_name, "integer");
        assert_eq!(add.inputs[1].type_name, "integer");
        assert_eq!(add.outputs[0].type_name, "integer");
        assert_eq!(factory.definitions().count(), 11);
    }
    #[test]
    fn rejects_duplicate_names_and_ports() {
        let mut factory = NodeFactory::new();
        factory.register_core().unwrap();
        assert!(matches!(
            factory.register_core(),
            Err(FactoryError::DuplicateNode(_))
        ));
        let bad = NodeDefinition {
            name: "bad".into(),
            inputs: vec![
                PortDefinition::required("x", "number"),
                PortDefinition::required("x", "number"),
            ],
            outputs: vec![],
            parameters: BTreeMap::new(),
        };
        assert!(matches!(
            factory.register(bad),
            Err(FactoryError::DuplicatePort(_))
        ));
    }

    #[test]
    fn rejects_invalid_default_parameters() {
        let mut factory = NodeFactory::new();
        let mut bad_key = NodeDefinition {
            name: "BadKey".into(),
            inputs: vec![],
            outputs: vec![PortDefinition::required("value", "number")],
            parameters: BTreeMap::new(),
        };
        bad_key.parameters.insert(String::new(), Value::Number(1.0));
        assert!(matches!(
            factory.register(bad_key),
            Err(FactoryError::InvalidParameter(_))
        ));

        let mut bad_value = NodeDefinition {
            name: "BadValue".into(),
            inputs: vec![],
            outputs: vec![PortDefinition::required("value", "number")],
            parameters: BTreeMap::new(),
        };
        bad_value
            .parameters
            .insert("value".into(), Value::Number(f64::NAN));
        assert!(matches!(
            factory.register(bad_value),
            Err(FactoryError::InvalidParameter(_))
        ));

        let mut bad_type = NodeDefinition {
            name: "BadType".into(),
            inputs: vec![],
            outputs: vec![PortDefinition::required("value", "number")],
            parameters: BTreeMap::new(),
        };
        bad_type
            .parameters
            .insert("value".into(), Value::Integer(1));
        assert!(matches!(
            factory.register(bad_type),
            Err(FactoryError::InvalidParameter(_))
        ));
    }
}
