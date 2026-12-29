//! First-party node kernels migrated from the legacy core node collection.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use crate::assets::{AssetManager, TextureAsset};
use crate::font::Font;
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
            "image" => self
                .manager
                .load_texture_image(path)
                .map(|texture| vec![Value::Texture(texture)])
                .map_err(|error| error.to_string()),
            "mesh" => self
                .manager
                .load_mesh(path)
                .map(|mesh| vec![Value::Mesh(mesh)])
                .map_err(|error| error.to_string()),
            "obj" => self
                .manager
                .load_mesh_obj(path)
                .map(|mesh| vec![Value::Mesh(mesh)])
                .map_err(|error| error.to_string()),
            other => Err(format!("AssetNode has unknown assetType {other}")),
        }
    }
}

struct CheckerTextureKernel;
impl CheckerTextureKernel {
    fn parameter(node: &Node, name: &str, default: Option<i64>) -> Result<i64, String> {
        match node.parameter(name) {
            Some(Value::Integer(value)) => Ok(*value),
            Some(other) => Err(format!(
                "CheckerTexture {name} must be an integer, got {}",
                other.type_name()
            )),
            None => default.ok_or_else(|| format!("CheckerTexture requires {name}")),
        }
    }
}
impl NodeKernel for CheckerTextureKernel {
    fn evaluate(&self, _: &[Value]) -> Result<Vec<Value>, String> {
        Err("CheckerTexture requires node parameters".into())
    }
    fn evaluate_node(&self, node: &Node, inputs: &[Value]) -> Result<Vec<Value>, String> {
        if !inputs.is_empty() {
            return Err("CheckerTexture does not accept inputs".into());
        }
        let width = Self::parameter(node, "width", None)?;
        let height = Self::parameter(node, "height", None)?;
        let cells_x = Self::parameter(node, "cellsX", Some(8))?;
        let cells_y = Self::parameter(node, "cellsY", Some(8))?;
        if !(1..=8192).contains(&width)
            || !(1..=8192).contains(&height)
            || cells_x < 1
            || cells_y < 1
        {
            return Err("CheckerTexture parameters are out of range".into());
        }
        let width = width as u32;
        let height = height as u32;
        let pixel_count = usize::try_from(width)
            .ok()
            .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
            .ok_or("CheckerTexture size overflow")?;
        if pixel_count > 16_777_216 {
            return Err("CheckerTexture exceeds pixel limit".into());
        }
        let cell_width = ((width as i64) / cells_x).max(1) as u32;
        let cell_height = ((height as i64) / cells_y).max(1) as u32;
        let mut rgba = vec![0_u8; pixel_count * 4];
        for y in 0..height {
            let cell_y = y / cell_height;
            for x in 0..width {
                let cell_x = x / cell_width;
                let value = if (cell_x + cell_y) % 2 == 0 { 255 } else { 0 };
                let offset = ((y * width + x) * 4) as usize;
                rgba[offset] = value;
                rgba[offset + 1] = value;
                rgba[offset + 2] = value;
                rgba[offset + 3] = 255;
            }
        }
        let texture = TextureAsset::new(width, height, rgba).map_err(|error| error.to_string())?;
        Ok(vec![Value::Texture(Arc::new(texture))])
    }
}

struct TextTextureKernel {
    fonts: Mutex<BTreeMap<String, Arc<Font>>>,
}
impl TextTextureKernel {
    fn new() -> Self {
        Self {
            fonts: Mutex::new(BTreeMap::new()),
        }
    }
    fn font(&self, path: &str) -> Result<Arc<Font>, String> {
        if let Some(font) = self
            .fonts
            .lock()
            .map_err(|_| "TextTexture font cache is poisoned".to_owned())?
            .get(path)
            .cloned()
        {
            return Ok(font);
        }
        let font = Arc::new(Font::from_file(path).map_err(|error| error.to_string())?);
        self.fonts
            .lock()
            .map_err(|_| "TextTexture font cache is poisoned".to_owned())?
            .insert(path.to_owned(), Arc::clone(&font));
        Ok(font)
    }
}
struct NoiseTextureKernel;
impl NoiseTextureKernel {
    fn parameter(node: &Node, name: &str, default: Option<i64>) -> Result<i64, String> {
        match node.parameter(name) {
            Some(Value::Integer(value)) => Ok(*value),
            Some(other) => Err(format!(
                "NoiseTexture {name} must be an integer, got {}",
                other.type_name()
            )),
            None => default.ok_or_else(|| format!("NoiseTexture requires {name}")),
        }
    }
    fn float_parameter(node: &Node, name: &str, default: f64) -> Result<f64, String> {
        match node.parameter(name) {
            Some(Value::Number(value)) if value.is_finite() => Ok(*value),
            Some(Value::Integer(value)) => Ok(*value as f64),
            Some(other) => Err(format!(
                "NoiseTexture {name} must be numeric, got {}",
                other.type_name()
            )),
            None => Ok(default),
        }
    }
}
impl NodeKernel for NoiseTextureKernel {
    fn evaluate(&self, _: &[Value]) -> Result<Vec<Value>, String> {
        Err("NoiseTexture requires node parameters".into())
    }
    fn evaluate_node(&self, node: &Node, inputs: &[Value]) -> Result<Vec<Value>, String> {
        if !inputs.is_empty() {
            return Err("NoiseTexture does not accept inputs".into());
        }
        let width = Self::parameter(node, "width", None)?;
        let height = Self::parameter(node, "height", None)?;
        let seed = Self::parameter(node, "seed", Some(0))? as u64;
        let octaves = Self::parameter(node, "octaves", Some(4))?;
        let scale = Self::float_parameter(node, "scale", 4.0)?;
        let persistence = Self::float_parameter(node, "persistence", 0.5)?;
        if !(1..=4096).contains(&width)
            || !(1..=4096).contains(&height)
            || !(1..=8).contains(&octaves)
            || !scale.is_finite()
            || !(0.0 < scale && scale <= 4096.0)
            || !(0.0..=1.0).contains(&persistence)
        {
            return Err("NoiseTexture parameters are out of range".into());
        }
        let width_u32 = width as u32;
        let height_u32 = height as u32;
        let pixels = usize::try_from(width_u32)
            .ok()
            .and_then(|w| {
                usize::try_from(height_u32)
                    .ok()
                    .and_then(|h| w.checked_mul(h))
            })
            .ok_or("NoiseTexture size overflow")?;
        if pixels > 16_777_216 {
            return Err("NoiseTexture exceeds pixel limit".into());
        }
        let mut rgba = vec![0_u8; pixels * 4];
        let cell_size = width as f64 / scale;
        let octave_count = octaves as usize;
        for y in 0..height_u32 {
            for x in 0..width_u32 {
                let value = fractal_value_noise(
                    x as f64 / cell_size,
                    y as f64 / cell_size,
                    seed,
                    octave_count,
                    persistence,
                );
                let gray = (value.clamp(0.0, 1.0) * 255.0).round() as u8;
                let offset = ((y * width_u32 + x) * 4) as usize;
                rgba[offset] = gray;
                rgba[offset + 1] = gray;
                rgba[offset + 2] = gray;
                rgba[offset + 3] = 255;
            }
        }
        let texture =
            TextureAsset::new(width_u32, height_u32, rgba).map_err(|error| error.to_string())?;
        Ok(vec![Value::Texture(Arc::new(texture))])
    }
}

fn hash_noise(x: i64, y: i64, seed: u64) -> f64 {
    let mut value = (x as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (y as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ seed.wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^= value >> 30;
    value = value.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value ^= value >> 27;
    value = value.wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^= value >> 31;
    (value >> 11) as f64 / ((1_u64 << 53) as f64)
}

fn smooth(value: f64) -> f64 {
    value * value * (3.0 - 2.0 * value)
}

fn value_noise(x: f64, y: f64, seed: u64) -> f64 {
    let x0 = x.floor() as i64;
    let y0 = y.floor() as i64;
    let tx = smooth(x - x.floor());
    let ty = smooth(y - y.floor());
    let a = hash_noise(x0, y0, seed);
    let b = hash_noise(x0 + 1, y0, seed);
    let c = hash_noise(x0, y0 + 1, seed);
    let d = hash_noise(x0 + 1, y0 + 1, seed);
    (a + (b - a) * tx) * (1.0 - ty) + (c + (d - c) * tx) * ty
}

fn fractal_value_noise(x: f64, y: f64, seed: u64, octaves: usize, persistence: f64) -> f64 {
    let mut total = 0.0;
    let mut amplitude = 1.0;
    let mut normalization = 0.0;
    let mut frequency = 1.0;
    for octave in 0..octaves {
        total += value_noise(x * frequency, y * frequency, seed + octave as u64) * amplitude;
        normalization += amplitude;
        amplitude *= persistence;
        frequency *= 2.0;
    }
    if normalization > 0.0 {
        total / normalization
    } else {
        0.0
    }
}

impl NodeKernel for TextTextureKernel {
    fn evaluate(&self, _: &[Value]) -> Result<Vec<Value>, String> {
        Err("TextTexture requires node parameters".into())
    }
    fn evaluate_node(&self, node: &Node, inputs: &[Value]) -> Result<Vec<Value>, String> {
        if !inputs.is_empty() {
            return Err("TextTexture does not accept inputs".into());
        }
        let text = match node.parameter("text") {
            Some(Value::Text(text)) => text.as_str(),
            Some(other) => {
                return Err(format!(
                    "TextTexture text must be text, got {}",
                    other.type_name()
                ))
            }
            None => "",
        };
        let font_path = match node.parameter("fontPath") {
            Some(Value::Text(path)) => path.as_str(),
            _ => return Err("TextTexture requires a text fontPath parameter".into()),
        };
        let font_size = match node.parameter("fontSize") {
            Some(Value::Number(size)) => *size as f32,
            Some(Value::Integer(size)) => *size as f32,
            None => 24.0,
            Some(other) => {
                return Err(format!(
                    "TextTexture fontSize must be numeric, got {}",
                    other.type_name()
                ))
            }
        };
        let color = match node.parameter("color") {
            Some(Value::Integer(value)) => {
                u32::try_from(*value).map_err(|_| "TextTexture color must fit in u32".to_owned())?
            }
            None => 0xffff_ffff,
            Some(other) => {
                return Err(format!(
                    "TextTexture color must be an integer, got {}",
                    other.type_name()
                ))
            }
        };
        let rgba = [
            ((color >> 24) & 0xff) as u8,
            ((color >> 16) & 0xff) as u8,
            ((color >> 8) & 0xff) as u8,
            (color & 0xff) as u8,
        ];
        let font = self.font(font_path)?;
        let texture = font
            .render_text(text, font_size, rgba)
            .map_err(|error| error.to_string())?;
        Ok(vec![Value::Texture(Arc::new(texture))])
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
    executor.register_kind("CheckerTexture", CheckerTextureKernel);
    executor.register_kind("NoiseTexture", NoiseTextureKernel);
    executor.register_kind("TextTexture", TextTextureKernel::new());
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

    #[test]
    fn evaluates_checker_texture_kernel() {
        let mut graph = Graph::new();
        let node = graph
            .add_node(Node::new("CheckerTexture", vec![], vec!["texture".into()]))
            .unwrap();
        {
            let node = graph.node_mut(node).unwrap();
            node.set_parameter("width", Value::Integer(4));
            node.set_parameter("height", Value::Integer(2));
            node.set_parameter("cellsX", Value::Integer(2));
            node.set_parameter("cellsY", Value::Integer(2));
        }
        let mut executor = Executor::new(&graph);
        register_core_kernels(&mut executor);
        let outputs = executor.run().unwrap();
        let Value::Texture(texture) = &outputs[&node][0] else {
            panic!("expected texture output");
        };
        assert_eq!((texture.width, texture.height), (4, 2));
        assert_eq!(&texture.rgba8[0..4], &[255, 255, 255, 255]);
        assert_eq!(&texture.rgba8[8..12], &[0, 0, 0, 255]);
        assert_eq!(&texture.rgba8[16..20], &[0, 0, 0, 255]);
    }

    #[test]
    fn evaluates_deterministic_noise_texture_kernel() {
        let mut graph = Graph::new();
        let node = graph
            .add_node(Node::new("NoiseTexture", vec![], vec!["texture".into()]))
            .unwrap();
        {
            let node = graph.node_mut(node).unwrap();
            node.set_parameter("width", Value::Integer(16));
            node.set_parameter("height", Value::Integer(16));
            node.set_parameter("seed", Value::Integer(42));
            node.set_parameter("scale", Value::Number(4.0));
        }
        let mut executor = Executor::new(&graph);
        register_core_kernels(&mut executor);
        let outputs = executor.run().unwrap();
        let Value::Texture(first) = &outputs[&node][0] else {
            panic!("expected texture output");
        };
        assert_eq!((first.width, first.height), (16, 16));
        assert!(first.rgba8.chunks_exact(4).all(|pixel| pixel[3] == 255));
        assert!(first
            .rgba8
            .chunks_exact(4)
            .any(|pixel| pixel[0] != first.rgba8[0]));
        let second = executor.run().unwrap();
        let Value::Texture(second) = &second[&node][0] else {
            panic!("expected texture output");
        };
        assert_eq!(first, second);

        let mut changed = Graph::new();
        let other = changed
            .add_node(Node::new("NoiseTexture", vec![], vec!["texture".into()]))
            .unwrap();
        {
            let node = changed.node_mut(other).unwrap();
            node.set_parameter("width", Value::Integer(16));
            node.set_parameter("height", Value::Integer(16));
            node.set_parameter("seed", Value::Integer(43));
            node.set_parameter("scale", Value::Number(4.0));
        }
        let mut executor = Executor::new(&changed);
        register_core_kernels(&mut executor);
        let outputs = executor.run().unwrap();
        let Value::Texture(second) = &outputs[&other][0] else {
            panic!("expected texture output");
        };
        assert_ne!(first, second);

        let mut invalid = Graph::new();
        let bad = invalid
            .add_node(Node::new("NoiseTexture", vec![], vec!["texture".into()]))
            .unwrap();
        {
            let node = invalid.node_mut(bad).unwrap();
            node.set_parameter("width", Value::Integer(8));
            node.set_parameter("height", Value::Integer(8));
            node.set_parameter("octaves", Value::Integer(99));
        }
        let mut executor = Executor::new(&invalid);
        register_core_kernels(&mut executor);
        assert!(executor.run().is_err());
    }

    #[test]
    fn evaluates_text_texture_kernel_when_font_available() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("include/fonts/arial.ttf");
        if !path.exists() {
            return;
        }
        let mut graph = Graph::new();
        let node = graph
            .add_node(Node::new("TextTexture", vec![], vec!["texture".into()]))
            .unwrap();
        {
            let node = graph.node_mut(node).unwrap();
            node.set_parameter("text", Value::Text("Hi".into()));
            node.set_parameter("fontPath", Value::Text(path.to_string_lossy().into_owned()));
            node.set_parameter("fontSize", Value::Number(32.0));
            node.set_parameter("color", Value::Integer(0xff00_8040));
        }
        let mut executor = Executor::new(&graph);
        register_core_kernels(&mut executor);
        let outputs = executor.run().unwrap();
        let Value::Texture(texture) = &outputs[&node][0] else {
            panic!("expected texture output");
        };
        assert!(texture.width > 0 && texture.height > 0);
        assert!(texture.rgba8.chunks_exact(4).any(|pixel| pixel[3] > 0));
        let first_visible = texture
            .rgba8
            .chunks_exact(4)
            .find(|pixel| pixel[3] > 0)
            .unwrap();
        assert_eq!(&first_visible[0..3], &[0xff, 0x00, 0x80]);
    }
}
