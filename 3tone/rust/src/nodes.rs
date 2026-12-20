//! First-party node kernels migrated from the legacy core node collection.

use crate::{Executor, Node, NodeKernel, Value};

struct ConstantKernel;
impl NodeKernel for ConstantKernel {
    fn evaluate(&self, _: &[Value]) -> Result<Vec<Value>, String> {
        Err("constant kernel requires node parameters".into())
    }
    fn evaluate_node(&self, node: &Node, inputs: &[Value]) -> Result<Vec<Value>, String> {
        if !inputs.is_empty() { return Err("constant nodes do not accept inputs".into()); }
        let value=node.parameter("value").ok_or_else(|| "constant node is missing its value parameter".to_owned())?;
        let expected=node.output_types().first().ok_or_else(|| "constant node must declare one output".to_owned())?;
        if value.type_name()!=expected { return Err(format!("constant value type {} does not match declared output {expected}",value.type_name())); }
        Ok(vec![value.clone()])
    }
}

struct GainKernel;
impl NodeKernel for GainKernel {
    fn evaluate(&self, _: &[Value]) -> Result<Vec<Value>, String> { Err("Gain requires its node gain parameter".into()) }
    fn evaluate_node(&self, node: &Node, inputs: &[Value]) -> Result<Vec<Value>, String> {
        let [Value::Number(input)] = inputs else { return Err("Gain expects one number input".into()); };
        let Some(Value::Number(gain)) = node.parameter("gain") else { return Err("Gain requires a numeric gain parameter".into()); };
        Ok(vec![Value::Number(input*gain)])
    }
}

/// Register engine-owned kernels by the node names used in serialized graphs.
pub fn register_core_kernels(executor: &mut Executor<'_>) {
    executor.register_kind("ConstantInt", ConstantKernel);
    executor.register_kind("ConstantFloat", ConstantKernel);
    executor.register_kind("Add", |inputs: &[Value]| {
        if inputs.len()!=2 { return Err("Add expects exactly two inputs".into()); }
        match (&inputs[0],&inputs[1]) {
            (Value::Integer(a),Value::Integer(b)) => a.checked_add(*b).map(Value::Integer).map(|sum|vec![sum]).ok_or_else(||"integer addition overflow".into()),
            (Value::Number(a),Value::Number(b)) => Ok(vec![Value::Number(a+b)]),
            (a,b) => Err(format!("Add requires matching numeric inputs, got {} and {}",a.type_name(),b.type_name())),
        }
    });
    executor.register_kind("Gain", GainKernel);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Connection, Graph};
    #[test]
    fn evaluates_serializable_constants_and_addition() {
        let mut graph=Graph::new();
        let left=graph.add_node(Node::new("ConstantInt",vec![],vec!["integer".into()])).unwrap();
        let right=graph.add_node(Node::new("ConstantInt",vec![],vec!["integer".into()])).unwrap();
        let add=graph.add_node(Node::new("Add",vec!["integer".into(),"integer".into()],vec!["integer".into()])).unwrap();
        graph.node_mut(left).unwrap().set_parameter("value",Value::Integer(19));
        graph.node_mut(right).unwrap().set_parameter("value",Value::Integer(23));
        graph.connect(Connection { source:left,source_port:0,destination:add,destination_port:0 }).unwrap();
        graph.connect(Connection { source:right,source_port:0,destination:add,destination_port:1 }).unwrap();
        let mut executor=Executor::new(&graph);
        register_core_kernels(&mut executor);
        assert_eq!(executor.run().unwrap()[&add],vec![Value::Integer(42)]);
    }
}
