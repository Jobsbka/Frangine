//! First-party node kernels migrated from the legacy core node collection.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use crate::assets::{AssetManager, TextureAsset};
use crate::font::Font;
use crate::ga::{Motor, Pga3d, EPSILON};
use crate::ga_field::{DomainRole, GaField, GaValue};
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
        value.validate_finite()?;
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
        if !input.is_finite() {
            return Err("Gain input must be finite".into());
        }
        let Some(Value::Number(gain)) = node.parameter("gain") else {
            return Err("Gain requires a numeric gain parameter".into());
        };
        if !gain.is_finite() {
            return Err("Gain parameter must be finite".into());
        }
        let output = *input * *gain;
        if !output.is_finite() {
            return Err("Gain output must be finite".into());
        }
        Ok(vec![Value::Number(output)])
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
        let cell_width = (i64::from(width) / cells_x).max(1) as u32;
        let cell_height = (i64::from(height) / cells_y).max(1) as u32;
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
        let valid_parameters = (1..=4096).contains(&width)
            && (1..=4096).contains(&height)
            && (1..=8).contains(&octaves)
            && scale.is_finite()
            && scale > 0.0
            && scale <= 4096.0
            && (0.0..=1.0).contains(&persistence);
        if !valid_parameters {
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
                    f64::from(x) / cell_size,
                    f64::from(y) / cell_size,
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
            Some(Value::Number(size)) if size.is_finite() => *size as f32,
            Some(Value::Number(_)) => {
                return Err("TextTexture fontSize must be finite".into());
            }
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

struct ConstantMultivectorPgaKernel;
impl NodeKernel for ConstantMultivectorPgaKernel {
    fn evaluate(&self, _: &[Value]) -> Result<Vec<Value>, String> {
        Err("ConstantMultivectorPGA requires its value parameter".into())
    }
    fn evaluate_node(&self, node: &Node, inputs: &[Value]) -> Result<Vec<Value>, String> {
        if !inputs.is_empty() {
            return Err("ConstantMultivectorPGA does not accept inputs".into());
        }
        let expected = node
            .output_types()
            .first()
            .ok_or_else(|| "ConstantMultivectorPGA must declare one output".to_owned())?;
        if expected != "pga3d" {
            return Err(format!(
                "ConstantMultivectorPGA must declare a pga3d output, got {expected}"
            ));
        }
        match node.parameter("value") {
            Some(Value::Pga3d(value)) => {
                if !value
                    .coefficients()
                    .iter()
                    .all(|coefficient| coefficient.is_finite())
                {
                    return Err("ConstantMultivectorPGA value must be finite".into());
                }
                Ok(vec![Value::Pga3d(*value)])
            }
            Some(other) => Err(format!(
                "ConstantMultivectorPGA value must be pga3d, got {}",
                other.type_name()
            )),
            None => Err("ConstantMultivectorPGA requires a pga3d value parameter".into()),
        }
    }
}

struct GeometricProductPgaKernel;
impl NodeKernel for GeometricProductPgaKernel {
    fn evaluate(&self, inputs: &[Value]) -> Result<Vec<Value>, String> {
        let [Value::Pga3d(lhs), Value::Pga3d(rhs)] = inputs else {
            return Err("GeometricProductPGA expects two pga3d inputs".into());
        };
        if !lhs.coefficients().iter().all(|value| value.is_finite())
            || !rhs.coefficients().iter().all(|value| value.is_finite())
        {
            return Err("GeometricProductPGA inputs must be finite".into());
        }
        let result = lhs
            .geometric_product(rhs)
            .map_err(|error| format!("GeometricProductPGA failed: {error}"))?;
        if !result.coefficients().iter().all(|value| value.is_finite()) {
            return Err("GeometricProductPGA output must be finite".into());
        }
        Ok(vec![Value::Pga3d(result)])
    }
}

struct WedgePgaKernel;
impl NodeKernel for WedgePgaKernel {
    fn evaluate(&self, inputs: &[Value]) -> Result<Vec<Value>, String> {
        let [Value::Pga3d(lhs), Value::Pga3d(rhs)] = inputs else {
            return Err("WedgePGA expects two pga3d inputs".into());
        };
        if !lhs.coefficients().iter().all(|value| value.is_finite())
            || !rhs.coefficients().iter().all(|value| value.is_finite())
        {
            return Err("WedgePGA inputs must be finite".into());
        }
        let result = lhs
            .wedge(rhs)
            .map_err(|error| format!("WedgePGA failed: {error}"))?;
        if !result.coefficients().iter().all(|value| value.is_finite()) {
            return Err("WedgePGA output must be finite".into());
        }
        Ok(vec![Value::Pga3d(result)])
    }
}

struct LeftContractionPgaKernel;
impl NodeKernel for LeftContractionPgaKernel {
    fn evaluate(&self, inputs: &[Value]) -> Result<Vec<Value>, String> {
        let [Value::Pga3d(lhs), Value::Pga3d(rhs)] = inputs else {
            return Err("LeftContractionPGA expects two pga3d inputs".into());
        };
        if !lhs.coefficients().iter().all(|value| value.is_finite())
            || !rhs.coefficients().iter().all(|value| value.is_finite())
        {
            return Err("LeftContractionPGA inputs must be finite".into());
        }
        let result = lhs
            .left_contraction(rhs)
            .map_err(|error| format!("LeftContractionPGA failed: {error}"))?;
        if !result.coefficients().iter().all(|value| value.is_finite()) {
            return Err("LeftContractionPGA output must be finite".into());
        }
        Ok(vec![Value::Pga3d(result)])
    }
}

struct ReversePgaKernel;
impl NodeKernel for ReversePgaKernel {
    fn evaluate(&self, inputs: &[Value]) -> Result<Vec<Value>, String> {
        let [Value::Pga3d(value)] = inputs else {
            return Err("ReversePGA expects one pga3d input".into());
        };
        if !value
            .coefficients()
            .iter()
            .all(|coefficient| coefficient.is_finite())
        {
            return Err("ReversePGA input must be finite".into());
        }
        let result = value.reverse();
        if !result
            .coefficients()
            .iter()
            .all(|coefficient| coefficient.is_finite())
        {
            return Err("ReversePGA output must be finite".into());
        }
        Ok(vec![Value::Pga3d(result)])
    }
}

struct GradePgaKernel;
impl NodeKernel for GradePgaKernel {
    fn evaluate(&self, _: &[Value]) -> Result<Vec<Value>, String> {
        Err("GradePGA requires its grade parameter".into())
    }
    fn evaluate_node(&self, node: &Node, inputs: &[Value]) -> Result<Vec<Value>, String> {
        let [Value::Pga3d(value)] = inputs else {
            return Err("GradePGA expects one pga3d input".into());
        };
        if !value
            .coefficients()
            .iter()
            .all(|coefficient| coefficient.is_finite())
        {
            return Err("GradePGA input must be finite".into());
        }
        let grade = match node.parameter("grade") {
            Some(Value::Integer(grade)) => *grade,
            Some(other) => {
                return Err(format!(
                    "GradePGA grade must be an integer, got {}",
                    other.type_name()
                ))
            }
            None => return Err("GradePGA requires a grade parameter".into()),
        };
        if !(0..=Pga3d::DIMENSION as i64).contains(&grade) {
            return Err(format!(
                "GradePGA grade {grade} is out of range 0..={}",
                Pga3d::DIMENSION
            ));
        }
        let graded = value
            .grade(grade as usize)
            .map_err(|error| format!("GradePGA failed: {error}"))?;
        if !graded
            .coefficients()
            .iter()
            .all(|coefficient| coefficient.is_finite())
        {
            return Err("GradePGA output must be finite".into());
        }
        Ok(vec![Value::Pga3d(graded)])
    }
}

struct NormalizePgaKernel;
impl NodeKernel for NormalizePgaKernel {
    fn evaluate(&self, inputs: &[Value]) -> Result<Vec<Value>, String> {
        let [Value::Pga3d(value)] = inputs else {
            return Err("NormalizePGA expects one pga3d input".into());
        };
        if !value
            .coefficients()
            .iter()
            .all(|coefficient| coefficient.is_finite())
        {
            return Err("NormalizePGA input must be finite".into());
        }
        let normalized = value
            .normalize()
            .map_err(|error| format!("NormalizePGA failed: {error}"))?;
        if !normalized
            .coefficients()
            .iter()
            .all(|coefficient| coefficient.is_finite())
        {
            return Err("NormalizePGA output must be finite".into());
        }
        Ok(vec![Value::Pga3d(normalized)])
    }
}

struct ConstructMotorPgaKernel;
impl NodeKernel for ConstructMotorPgaKernel {
    fn evaluate(&self, inputs: &[Value]) -> Result<Vec<Value>, String> {
        let [Value::Vector3(axis), Value::Number(angle), Value::Vector3(translation)] = inputs
        else {
            return Err(
                "ConstructMotorPGA expects vec3 axis, number angle, vec3 translation".into(),
            );
        };
        if !angle.is_finite() {
            return Err("ConstructMotorPGA angle must be finite".into());
        }
        if !axis.iter().all(|value| value.is_finite()) {
            return Err("ConstructMotorPGA axis must be finite".into());
        }
        if !translation.iter().all(|value| value.is_finite()) {
            return Err("ConstructMotorPGA translation must be finite".into());
        }
        if angle.abs() > f64::from(f32::MAX) {
            return Err("ConstructMotorPGA angle is outside the f32 range".into());
        }
        Motor::from_axis_angle(*axis, *angle as f32, *translation)
            .map(|motor| vec![Value::Motor(motor)])
            .map_err(|error| format!("ConstructMotorPGA failed: {error}"))
    }
}

struct VersorTransformPgaKernel;
impl NodeKernel for VersorTransformPgaKernel {
    fn evaluate(&self, inputs: &[Value]) -> Result<Vec<Value>, String> {
        let [Value::Motor(motor), Value::Pga3d(value)] = inputs else {
            return Err("VersorTransformPGA expects motor and pga3d inputs".into());
        };
        if !value
            .coefficients()
            .iter()
            .all(|coefficient| coefficient.is_finite())
        {
            return Err("VersorTransformPGA value must be finite".into());
        }
        if !motor
            .coefficients()
            .iter()
            .all(|coefficient| coefficient.is_finite())
        {
            return Err("VersorTransformPGA motor must be finite".into());
        }
        let transformed = motor
            .apply_multivector(value)
            .map_err(|error| format!("VersorTransformPGA failed: {error}"))?;
        if !transformed
            .coefficients()
            .iter()
            .all(|coefficient| coefficient.is_finite())
        {
            return Err("VersorTransformPGA output must be finite".into());
        }
        Ok(vec![Value::Pga3d(transformed)])
    }
}

struct SlerpPgaKernel;
impl NodeKernel for SlerpPgaKernel {
    fn evaluate(&self, inputs: &[Value]) -> Result<Vec<Value>, String> {
        let [Value::Motor(start), Value::Motor(end), Value::Number(t)] = inputs else {
            return Err("SlerpPGA expects motor, motor, number inputs".into());
        };
        if !t.is_finite() {
            return Err("SlerpPGA t must be finite".into());
        }
        if !start
            .coefficients()
            .iter()
            .all(|coefficient| coefficient.is_finite())
            || !end
                .coefficients()
                .iter()
                .all(|coefficient| coefficient.is_finite())
        {
            return Err("SlerpPGA motors must be finite".into());
        }
        if t.abs() > f64::from(f32::MAX) {
            return Err("SlerpPGA t is outside the f32 range".into());
        }
        start
            .slerp(end, *t as f32)
            .map(|motor| vec![Value::Motor(motor)])
            .map_err(|error| format!("SlerpPGA failed: {error}"))
    }
}

struct TransformPointPgaKernel;
impl NodeKernel for TransformPointPgaKernel {
    fn evaluate(&self, inputs: &[Value]) -> Result<Vec<Value>, String> {
        let [Value::Motor(motor), Value::Vector3(point)] = inputs else {
            return Err("TransformPointPGA expects motor and vec3 inputs".into());
        };
        if !point.iter().all(|value| value.is_finite()) {
            return Err("TransformPointPGA point must be finite".into());
        }
        if !motor
            .coefficients()
            .iter()
            .all(|coefficient| coefficient.is_finite())
        {
            return Err("TransformPointPGA motor must be finite".into());
        }
        let transformed = motor
            .apply_point(*point)
            .map_err(|error| format!("TransformPointPGA failed: {error}"))?;
        if !transformed.iter().all(|value| value.is_finite()) {
            return Err("TransformPointPGA output must be finite".into());
        }
        Ok(vec![Value::Vector3(transformed)])
    }
}

struct ExtractPointPgaKernel;
impl NodeKernel for ExtractPointPgaKernel {
    fn evaluate(&self, inputs: &[Value]) -> Result<Vec<Value>, String> {
        let [Value::Pga3d(value)] = inputs else {
            return Err("ExtractPointPGA expects one pga3d input".into());
        };
        if !value
            .coefficients()
            .iter()
            .all(|coefficient| coefficient.is_finite())
        {
            return Err("ExtractPointPGA input must be finite".into());
        }
        let point = value
            .extract_point(EPSILON)
            .map_err(|error| format!("ExtractPointPGA failed: {error}"))?;
        if !point.iter().all(|value| value.is_finite()) {
            return Err("ExtractPointPGA output must be finite".into());
        }
        Ok(vec![Value::Vector3(point)])
    }
}

fn sample_ga_field(field: &GaField, position: [f32; 3]) -> Result<Vec<Value>, String> {
    if !position.iter().all(|value| value.is_finite()) {
        return Err("GaFieldSample position must be finite".into());
    }
    let sample = field
        .sample_trilinear(position)
        .map_err(|error| format!("GaFieldSample failed: {error}"))?;
    if !sample.coefficients().iter().all(|value| value.is_finite()) {
        return Err("GaFieldSample output must be finite".into());
    }
    Ok(vec![Value::Pga3d(sample)])
}

/// `GaFieldSample` kernel.
///
/// Canonical ports: input 0 `field` (`ga_field`), input 1 `position` (`vec3`);
/// output `pga3d` from [`GaField::sample_trilinear`]. A node may instead hold
/// the field in its `field` parameter (`ga_field`) and declare a single
/// `position` (`vec3`) input.
struct GaFieldSampleKernel;
impl NodeKernel for GaFieldSampleKernel {
    fn evaluate(&self, inputs: &[Value]) -> Result<Vec<Value>, String> {
        let [Value::GaField(field), Value::Vector3(position)] = inputs else {
            return Err("GaFieldSample expects field (ga_field) and position (vec3) inputs".into());
        };
        sample_ga_field(field, *position)
    }

    fn evaluate_node(&self, node: &Node, inputs: &[Value]) -> Result<Vec<Value>, String> {
        match inputs {
            [Value::GaField(field), Value::Vector3(position)] => sample_ga_field(field, *position),
            [Value::Vector3(position)] => {
                let field = match node.parameter("field") {
                    Some(Value::GaField(field)) => field,
                    Some(other) => {
                        return Err(format!(
                            "GaFieldSample field parameter must be ga_field, got {}",
                            other.type_name()
                        ))
                    }
                    None => {
                        return Err(
                            "GaFieldSample requires a ga_field input or field parameter".into(),
                        )
                    }
                };
                sample_ga_field(field, *position)
            }
            _ => Err(
                "GaFieldSample expects field (ga_field) and position (vec3) inputs, or one vec3 position input with a field parameter"
                    .into(),
            ),
        }
    }
}

/// `GaValueFromPga3d` kernel.
///
/// Input 0 `value` (`pga3d`); required parameter `role` (text parsed strictly
/// by [`DomainRole::parse`]); output `ga_value`. Missing or unknown roles and
/// non-finite values are rejected with kernel errors.
struct GaValueFromPga3dKernel;
impl NodeKernel for GaValueFromPga3dKernel {
    fn evaluate(&self, _: &[Value]) -> Result<Vec<Value>, String> {
        Err("GaValueFromPga3d requires its role parameter".into())
    }

    fn evaluate_node(&self, node: &Node, inputs: &[Value]) -> Result<Vec<Value>, String> {
        let [Value::Pga3d(value)] = inputs else {
            return Err("GaValueFromPga3d expects one pga3d input".into());
        };
        let role = match node.parameter("role") {
            Some(Value::Text(role)) => DomainRole::parse(role)
                .map_err(|error| format!("GaValueFromPga3d has invalid role parameter: {error}"))?,
            Some(other) => {
                return Err(format!(
                    "GaValueFromPga3d role parameter must be text, got {}",
                    other.type_name()
                ))
            }
            None => return Err("GaValueFromPga3d requires a role parameter".into()),
        };
        GaValue::new(*value, role)
            .map(|value| vec![Value::GaValue(value)])
            .map_err(|error| format!("GaValueFromPga3d failed: {error}"))
    }
}

/// `GaValueToPga3d` kernel.
///
/// Input 0 `value` (`ga_value`); output `pga3d` carrying the underlying
/// multivector unchanged.
struct GaValueToPga3dKernel;
impl NodeKernel for GaValueToPga3dKernel {
    fn evaluate(&self, inputs: &[Value]) -> Result<Vec<Value>, String> {
        let [Value::GaValue(value)] = inputs else {
            return Err("GaValueToPga3d expects one ga_value input".into());
        };
        let pga = value.into_value();
        if !pga
            .coefficients()
            .iter()
            .all(|coefficient| coefficient.is_finite())
        {
            return Err("GaValueToPga3d output must be finite".into());
        }
        Ok(vec![Value::Pga3d(pga)])
    }
}

/// `GaFieldRole` kernel.
///
/// Input 0 `field` (`ga_field`); output `text` with the field's stable role
/// name ([`DomainRole::as_str`]).
struct GaFieldRoleKernel;
impl NodeKernel for GaFieldRoleKernel {
    fn evaluate(&self, inputs: &[Value]) -> Result<Vec<Value>, String> {
        let [Value::GaField(field)] = inputs else {
            return Err("GaFieldRole expects one ga_field input".into());
        };
        Ok(vec![Value::Text(field.role().as_str().to_owned())])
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

/// Register core kernels using an explicit type conversion registry.
pub fn register_core_kernels_with_types(executor: &mut Executor<'_>, converters: TypeRegistry) {
    executor.register_kind("Convert", ConversionKernel { converters });
    executor.register_kind("ConstantInt", ConstantKernel);
    executor.register_kind("ConstantFloat", ConstantKernel);
    executor.register_kind("ConstantVec3", ConstantKernel);
    executor.register_kind("ConstantQuaternion", ConstantKernel);
    executor.register_kind("ConstantText", ConstantKernel);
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
            (Value::Number(_), Value::Number(_)) => {
                Err("Add expects integer inputs (use a float-capable node instead)".into())
            }
            (a, b) => Err(format!(
                "Add requires matching integer inputs, got {} and {}",
                a.type_name(),
                b.type_name()
            )),
        }
    });
    executor.register_kind("Gain", GainKernel);
    executor.register_kind("CheckerTexture", CheckerTextureKernel);
    executor.register_kind("NoiseTexture", NoiseTextureKernel);
    executor.register_kind("TextTexture", TextTextureKernel::new());
    executor.register_kind("Material", MaterialKernel);
    executor.register_kind("Camera", CameraKernel);
    executor.register_kind("Scene", SceneKernel);
    executor.register_kind("RenderToTexture", RenderToTextureKernel);
    register_vector_kernels(executor);
    register_quaternion_kernels(executor);
    register_pga_kernels(executor);
}

fn register_vector_kernels(executor: &mut Executor<'_>) {
    executor.register_kind("Vector3Add", |inputs: &[Value]| match inputs {
        [Value::Vector3(a), Value::Vector3(b)] => {
            if !a.iter().all(|v| v.is_finite()) || !b.iter().all(|v| v.is_finite()) {
                return Err("Vector3Add inputs must be finite".into());
            }
            let out = [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
            if !out.iter().all(|v| v.is_finite()) {
                return Err("Vector3Add output must be finite".into());
            }
            Ok(vec![Value::Vector3(out)])
        }
        _ => Err("Vector3Add expects two vec3 inputs".into()),
    });
    executor.register_kind("Vector3Dot", |inputs: &[Value]| match inputs {
        [Value::Vector3(a), Value::Vector3(b)] => {
            if !a.iter().all(|v| v.is_finite()) || !b.iter().all(|v| v.is_finite()) {
                return Err("Vector3Dot inputs must be finite".into());
            }
            let dot = f64::from(a[0] * b[0] + a[1] * b[1] + a[2] * b[2]);
            if !dot.is_finite() {
                return Err("Vector3Dot output must be finite".into());
            }
            Ok(vec![Value::Number(dot)])
        }
        _ => Err("Vector3Dot expects two vec3 inputs".into()),
    });
    executor.register_kind("Vector3Cross", |inputs: &[Value]| match inputs {
        [Value::Vector3(a), Value::Vector3(b)] => {
            if !a.iter().all(|v| v.is_finite()) || !b.iter().all(|v| v.is_finite()) {
                return Err("Vector3Cross inputs must be finite".into());
            }
            let out = [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ];
            if !out.iter().all(|v| v.is_finite()) {
                return Err("Vector3Cross output must be finite".into());
            }
            Ok(vec![Value::Vector3(out)])
        }
        _ => Err("Vector3Cross expects two vec3 inputs".into()),
    });
    executor.register_kind("Vector3Normalize", |inputs: &[Value]| match inputs {
        [Value::Vector3(v)] => {
            if !v.iter().all(|value| value.is_finite()) {
                return Err("Vector3Normalize input must be finite".into());
            }
            Vector3 {
                x: v[0],
                y: v[1],
                z: v[2],
            }
            .normalized()
            .map(|n| vec![Value::Vector3([n.x, n.y, n.z])])
            .map_err(|e| e.to_string())
        }
        _ => Err("Vector3Normalize expects one vec3 input".into()),
    });
}

fn register_quaternion_kernels(executor: &mut Executor<'_>) {
    executor.register_kind("QuaternionSlerp", |inputs: &[Value]| match inputs {
        [Value::Quaternion(a), Value::Quaternion(b), Value::Number(t)] => {
            if !a.iter().all(|value| value.is_finite()) || !b.iter().all(|value| value.is_finite())
            {
                return Err("QuaternionSlerp inputs must be finite".into());
            }
            if !t.is_finite() {
                return Err("QuaternionSlerp t must be finite".into());
            }
            if t.abs() > f64::from(f32::MAX) {
                return Err("QuaternionSlerp t is outside the f32 range".into());
            }
            Quaternion {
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
            .map_err(|e| e.to_string())
        }
        _ => Err("QuaternionSlerp expects quaternion, quaternion, number".into()),
    });
}

fn register_pga_kernels(executor: &mut Executor<'_>) {
    executor.register_kind("ConstantMultivectorPGA", ConstantMultivectorPgaKernel);
    executor.register_kind("GeometricProductPGA", GeometricProductPgaKernel);
    executor.register_kind("WedgePGA", WedgePgaKernel);
    executor.register_kind("LeftContractionPGA", LeftContractionPgaKernel);
    executor.register_kind("ReversePGA", ReversePgaKernel);
    executor.register_kind("GradePGA", GradePgaKernel);
    executor.register_kind("NormalizePGA", NormalizePgaKernel);
    executor.register_kind("ConstructMotorPGA", ConstructMotorPgaKernel);
    executor.register_kind("VersorTransformPGA", VersorTransformPgaKernel);
    executor.register_kind("SlerpPGA", SlerpPgaKernel);
    executor.register_kind("TransformPointPGA", TransformPointPgaKernel);
    executor.register_kind("ExtractPointPGA", ExtractPointPgaKernel);
    executor.register_kind("GaFieldSample", GaFieldSampleKernel);
    executor.register_kind("GaValueFromPga3d", GaValueFromPga3dKernel);
    executor.register_kind("GaValueToPga3d", GaValueToPga3dKernel);
    executor.register_kind("GaFieldRole", GaFieldRoleKernel);
}

fn node_text_param(node: &Node, name: &str, default: &str) -> Result<String, String> {
    match node.parameter(name) {
        None => Ok(default.to_owned()),
        Some(Value::Text(value)) => Ok(value.clone()),
        Some(other) => Err(format!(
            "parameter '{}' must be text, got {}",
            name,
            other.type_name()
        )),
    }
}

fn node_number_param(node: &Node, name: &str, default: f64) -> Result<f64, String> {
    let value = match node.parameter(name) {
        None => default,
        Some(Value::Number(value)) => *value,
        Some(Value::Integer(value)) => *value as f64,
        Some(other) => {
            return Err(format!(
                "parameter '{}' must be number, got {}",
                name,
                other.type_name()
            ))
        }
    };
    if !value.is_finite() {
        return Err(format!("parameter '{name}' must be finite"));
    }
    Ok(value)
}

fn node_vec3_param(node: &Node, name: &str, default: [f32; 3]) -> Result<[f32; 3], String> {
    match node.parameter(name) {
        None => Ok(default),
        Some(Value::Vector3(values)) => {
            for value in values {
                if !value.is_finite() {
                    return Err(format!("parameter '{name}' must contain finite values"));
                }
            }
            Ok(*values)
        }
        Some(other) => Err(format!(
            "parameter '{}' must be vec3, got {}",
            name,
            other.type_name()
        )),
    }
}

fn node_bool_param(node: &Node, name: &str, default: bool) -> Result<bool, String> {
    match node.parameter(name) {
        None => Ok(default),
        Some(Value::Bool(value)) => Ok(*value),
        Some(other) => Err(format!(
            "parameter '{}' must be boolean, got {}",
            name,
            other.type_name()
        )),
    }
}

fn json_escape_string(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            ch if ch.is_control() => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", ch as u32);
            }
            ch => out.push(ch),
        }
    }
    out.push('"');
    out
}

fn json_to_string(value: &crate::json::Value) -> Result<String, String> {
    crate::json::to_string(value).map_err(|error| error.to_string())
}

fn normalize_json_text(label: &str, text: &str) -> Result<String, String> {
    let value = crate::json::parse(text).map_err(|error| format!("{label}: {error}"))?;
    json_to_string(&value).map_err(|error| format!("{label}: {error}"))
}

fn validate_material_json(label: &str, text: &str) -> Result<String, String> {
    let value = crate::json::parse(text).map_err(|error| format!("{label}: {error}"))?;
    let _object = value
        .as_object()
        .ok_or_else(|| format!("{label}: expected JSON object"))?;
    let schema = value
        .get("schema")
        .and_then(crate::json::Value::as_u64)
        .ok_or_else(|| format!("{label}: schema must be integer"))?;
    if schema != 1 {
        return Err(format!("{label}: unsupported schema {schema}"));
    }
    let name = value
        .get("name")
        .and_then(crate::json::Value::as_str)
        .ok_or_else(|| format!("{label}: name must be string"))?;
    if name.trim().is_empty() {
        return Err(format!("{label}: name must not be empty"));
    }
    let params_ok = value
        .get("parameters")
        .and_then(crate::json::Value::as_object)
        .is_some();
    if !params_ok {
        return Err(format!("{label}: parameters must be object"));
    }
    let textures_ok = value
        .get("textures")
        .and_then(crate::json::Value::as_object)
        .is_some();
    if !textures_ok {
        return Err(format!("{label}: textures must be object"));
    }
    json_to_string(&value).map_err(|error| format!("{label}: {error}"))
}

fn validate_scene_json(label: &str, text: &str) -> Result<String, String> {
    let value = crate::json::parse(text).map_err(|error| format!("{label}: {error}"))?;
    let _object = value
        .as_object()
        .ok_or_else(|| format!("{label}: expected JSON object"))?;
    let schema = value
        .get("schema")
        .and_then(crate::json::Value::as_u64)
        .ok_or_else(|| format!("{label}: schema must be integer"))?;
    if schema != 1 {
        return Err(format!("{label}: unsupported schema {schema}"));
    }
    let name = value
        .get("name")
        .and_then(crate::json::Value::as_str)
        .ok_or_else(|| format!("{label}: name must be string"))?;
    if name.trim().is_empty() {
        return Err(format!("{label}: name must not be empty"));
    }
    for key in ["objects", "lights"] {
        let arr = value
            .get(key)
            .and_then(crate::json::Value::as_array)
            .ok_or_else(|| format!("{label}: {key} must be array"))?;
        if arr.len() > 10_000 {
            return Err(format!("{label}: {key} exceeds limit"));
        }
    }
    let camera = value
        .get("camera")
        .and_then(crate::json::Value::as_str)
        .ok_or_else(|| format!("{label}: camera must be string"))?;
    if camera.trim().is_empty() {
        return Err(format!("{label}: camera must not be empty"));
    }
    json_to_string(&value).map_err(|error| format!("{label}: {error}"))
}

struct MaterialKernel;
impl NodeKernel for MaterialKernel {
    fn evaluate(&self, _inputs: &[Value]) -> Result<Vec<Value>, String> {
        Err("Material kernel requires node parameters".into())
    }
    fn evaluate_node(&self, node: &Node, inputs: &[Value]) -> Result<Vec<Value>, String> {
        let name = node_text_param(node, "name", "default")?;
        if name.trim().is_empty() {
            return Err("Material: name must not be empty".into());
        }
        let base_color = node_vec3_param(node, "baseColor", [1.0, 1.0, 1.0])?;
        for channel in base_color {
            if !(0.0..=1.0).contains(&channel) {
                return Err("Material: baseColor channels must be in 0..=1".into());
            }
        }
        let roughness = node_number_param(node, "roughness", 0.5)? as f32;
        let metallic = node_number_param(node, "metallic", 0.0)? as f32;
        if !(0.0..=1.0).contains(&roughness) || !(0.0..=1.0).contains(&metallic) {
            return Err("Material: roughness/metallic must be in 0..=1".into());
        }
        let double_sided = node_bool_param(node, "doubleSided", false)?;
        let base_texture = node_text_param(node, "baseColorTexture", "")?;

        let mut parameters = String::from("{");
        if let Some(input) = inputs.first() {
            let text = match input {
                Value::Text(t) => t.clone(),
                other => {
                    return Err(format!(
                        "Material input 0 must be text JSON, got {}",
                        other.type_name()
                    ))
                }
            };
            let value =
                crate::json::parse(&text).map_err(|e| format!("Material parameters: {e}"))?;
            let object = value
                .as_object()
                .ok_or_else(|| "Material parameters: expected JSON object".to_owned())?;
            parameters = json_to_string(&crate::json::Value::Object(object.to_vec()))
                .map_err(|e| format!("Material parameters: {e}"))?;
        }
        let _ = parameters;

        let material_json = format!(
            "{{\"schema\":1,\"name\":{},\"baseColor\":[{:.6},{:.6},{:.6}],\"roughness\":{:.6},\"metallic\":{:.6},\"doubleSided\":{},\"parameters\":{},\"textures\":{{\"baseColor\":{}}}}}",
            json_escape_string(name.trim()),
            base_color[0],
            base_color[1],
            base_color[2],
            roughness,
            metallic,
            if double_sided { "true" } else { "false" },
            if inputs.is_empty() { "{}".to_owned() } else {
                match &inputs[0] {
                    Value::Text(t) => normalize_json_text("Material parameters", t)?,
                    _ => "{}".to_owned(),
                }
            },
            json_escape_string(base_texture.trim())
        );
        let normalized = validate_material_json("Material", &material_json)?;
        Ok(vec![Value::Text(normalized)])
    }
}

struct CameraKernel;
impl NodeKernel for CameraKernel {
    fn evaluate(&self, _inputs: &[Value]) -> Result<Vec<Value>, String> {
        Err("Camera kernel requires node parameters".into())
    }
    fn evaluate_node(&self, node: &Node, _inputs: &[Value]) -> Result<Vec<Value>, String> {
        let position = node_vec3_param(node, "position", [0.0, 0.0, 5.0])?;
        let target = node_vec3_param(node, "target", [0.0, 0.0, 0.0])?;
        let up = node_vec3_param(node, "up", [0.0, 1.0, 0.0])?;
        let fov_y_radians =
            node_number_param(node, "fovYRadians", std::f64::consts::FRAC_PI_4)? as f32;
        let aspect = node_number_param(node, "aspect", 16.0 / 9.0)? as f32;
        let near = node_number_param(node, "near", 0.1)? as f32;
        let far = node_number_param(node, "far", 100.0)? as f32;
        if !fov_y_radians.is_finite()
            || fov_y_radians <= 0.0
            || fov_y_radians >= std::f32::consts::PI
        {
            return Err("Camera: fovYRadians must be in (0, pi)".into());
        }
        if !aspect.is_finite() || aspect <= 0.0 {
            return Err("Camera: aspect must be > 0".into());
        }
        if !near.is_finite() || !far.is_finite() || near <= 0.0 || far <= near {
            return Err("Camera: near/far must be finite and 0 < near < far".into());
        }
        let mut camera = crate::render::Camera::default();
        camera
            .set_perspective(fov_y_radians, aspect, near, far)
            .map_err(|error| format!("Camera: {error:?}"))?;
        camera
            .look_at(position, target, up)
            .map_err(|error| format!("Camera: {error:?}"))?;
        Ok(vec![
            Value::Matrix4(*camera.view()),
            Value::Matrix4(*camera.projection()),
        ])
    }
}

struct SceneKernel;
impl NodeKernel for SceneKernel {
    fn evaluate(&self, _inputs: &[Value]) -> Result<Vec<Value>, String> {
        Err("Scene kernel requires node parameters".into())
    }
    fn evaluate_node(&self, node: &Node, inputs: &[Value]) -> Result<Vec<Value>, String> {
        let name = node_text_param(node, "name", "default")?;
        if name.trim().is_empty() {
            return Err("Scene: name must not be empty".into());
        }
        let camera = node_text_param(node, "camera", "default")?;
        if camera.trim().is_empty() {
            return Err("Scene: camera must not be empty".into());
        }
        let objects = node_text_param(node, "objectsJson", "[]")?;
        let lights = node_text_param(node, "lightsJson", "[]")?;
        let objects_value =
            crate::json::parse(&objects).map_err(|e| format!("Scene objects: {e}"))?;
        let lights_value = crate::json::parse(&lights).map_err(|e| format!("Scene lights: {e}"))?;
        let objects_arr = objects_value
            .as_array()
            .ok_or_else(|| "Scene: objectsJson must be a JSON array".to_owned())?;
        let lights_arr = lights_value
            .as_array()
            .ok_or_else(|| "Scene: lightsJson must be a JSON array".to_owned())?;
        if objects_arr.len() > 10_000 || lights_arr.len() > 1024 {
            return Err("Scene: objects/lights exceed limits".into());
        }

        let camera_input = if let Some(input) = inputs.first() {
            Some(match input {
                Value::Text(text) => normalize_json_text("Scene camera input", text)?,
                other => {
                    return Err(format!(
                        "Scene input 0 must be text JSON, got {}",
                        other.type_name()
                    ))
                }
            })
        } else {
            None
        };
        let camera_name = camera_input
            .as_deref()
            .and_then(|text| crate::json::parse(text).ok())
            .and_then(|value| {
                value
                    .get("name")
                    .and_then(crate::json::Value::as_str)
                    .map(str::to_owned)
            })
            .unwrap_or_else(|| camera.trim().to_owned());

        let scene_json = format!(
            "{{\"schema\":1,\"name\":{},\"objects\":{},\"lights\":{},\"camera\":{}}}",
            json_escape_string(name.trim()),
            json_to_string(&objects_value).map_err(|e| format!("Scene objects: {e}"))?,
            json_to_string(&lights_value).map_err(|e| format!("Scene lights: {e}"))?,
            json_escape_string(&camera_name)
        );
        let normalized = validate_scene_json("Scene", &scene_json)?;
        Ok(vec![Value::Text(normalized)])
    }
}

struct RenderToTextureKernel;
impl NodeKernel for RenderToTextureKernel {
    fn evaluate(&self, _inputs: &[Value]) -> Result<Vec<Value>, String> {
        Err("RenderToTexture kernel requires node parameters".into())
    }
    fn evaluate_node(&self, node: &Node, inputs: &[Value]) -> Result<Vec<Value>, String> {
        let width = match inputs.first() {
            Some(Value::Integer(w)) => *w,
            Some(other) => {
                return Err(format!(
                    "RenderToTexture input 0 must be integer, got {}",
                    other.type_name()
                ))
            }
            None => {
                return Err(
                    "RenderToTexture expects at least width and height integer inputs".into(),
                )
            }
        };
        let height = match inputs.get(1) {
            Some(Value::Integer(h)) => *h,
            Some(other) => {
                return Err(format!(
                    "RenderToTexture input 1 must be integer, got {}",
                    other.type_name()
                ))
            }
            None => {
                return Err(
                    "RenderToTexture expects at least width and height integer inputs".into(),
                )
            }
        };
        if !(1..=16384).contains(&width) {
            return Err(format!(
                "RenderToTexture width {width} is out of range [1, 16384]"
            ));
        }
        if !(1..=16384).contains(&height) {
            return Err(format!(
                "RenderToTexture height {height} is out of range [1, 16384]"
            ));
        }

        let scene_text = match inputs.get(2) {
            Some(Value::Text(t)) => validate_scene_json("RenderToTexture scene", t)?,
            Some(other) => {
                return Err(format!(
                    "RenderToTexture input 2 must be text (scene), got {}",
                    other.type_name()
                ))
            }
            None => node_text_param(
                node,
                "sceneJson",
                r#"{"schema":1,"name":"default","objects":[],"lights":[],"camera":"default"}"#,
            )
            .and_then(|t| validate_scene_json("RenderToTexture scene", &t))?,
        };
        let camera_text = match inputs.get(3) {
            Some(Value::Text(t)) => normalize_json_text("RenderToTexture camera", t)?,
            Some(Value::Matrix4(_)) => {
                // Matrix input is accepted as already-resolved camera payload marker.
                "{\"schema\":1,\"type\":\"matrix4\"}".to_owned()
            }
            Some(other) => {
                return Err(format!(
                    "RenderToTexture input 3 must be text (camera) or matrix4, got {}",
                    other.type_name()
                ))
            }
            None => node_text_param(node, "cameraJson", r#"{"schema":1,"name":"default"}"#)
                .and_then(|t| normalize_json_text("RenderToTexture camera", &t))?,
        };

        // No GPU/render context is available in the node executor. Be honest.
        Err(format!(
            "RenderToTexture: GPU context unavailable (validated width={width}, height={height}, scene={scene_text}, camera={camera_text})"
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Connection, ExecutionError, Graph, NodeId};

    fn add_constant(graph: &mut Graph, kind: &str, output: &str, value: Value) -> NodeId {
        let id = graph
            .add_node(Node::new(kind, vec![], vec![output.into()]))
            .unwrap();
        graph.node_mut(id).unwrap().set_parameter("value", value);
        id
    }

    fn add_pga_constant(graph: &mut Graph, value: Pga3d) -> NodeId {
        add_constant(
            graph,
            "ConstantMultivectorPGA",
            "pga3d",
            Value::Pga3d(value),
        )
    }

    fn scalar_pga(scalar: f32) -> Pga3d {
        let mut coefficients = [0.0f32; 16];
        coefficients[0] = scalar;
        Pga3d::from_coefficients(coefficients).unwrap()
    }

    fn sample_field() -> GaField {
        GaField::from_fn(
            [2, 2, 1],
            [0.0; 3],
            [1.0; 3],
            DomainRole::Space,
            |[x, y, _]| Ok(scalar_pga(x as f32 + 2.0 * y as f32)),
        )
        .unwrap()
    }

    fn connect(graph: &mut Graph, source: NodeId, destination: NodeId, destination_port: u32) {
        graph
            .connect(Connection {
                source,
                source_port: 0,
                destination,
                destination_port,
            })
            .unwrap();
    }

    fn add_motor(graph: &mut Graph, axis: [f32; 3], angle: f64, translation: [f32; 3]) -> NodeId {
        let axis_node = add_constant(graph, "ConstantVec3", "vec3", Value::Vector3(axis));
        let angle_node = add_constant(graph, "ConstantFloat", "number", Value::Number(angle));
        let translation_node =
            add_constant(graph, "ConstantVec3", "vec3", Value::Vector3(translation));
        let motor = graph
            .add_node(Node::new(
                "ConstructMotorPGA",
                vec!["vec3".into(), "number".into(), "vec3".into()],
                vec!["motor".into()],
            ))
            .unwrap();
        connect(graph, axis_node, motor, 0);
        connect(graph, angle_node, motor, 1);
        connect(graph, translation_node, motor, 2);
        motor
    }

    fn run_core(graph: &Graph) -> BTreeMap<NodeId, Vec<Value>> {
        let mut executor = Executor::new(graph);
        register_core_kernels(&mut executor);
        executor.run().unwrap()
    }

    fn run_core_error(graph: &Graph) -> ExecutionError {
        let mut executor = Executor::new(graph);
        register_core_kernels(&mut executor);
        executor.run().unwrap_err()
    }

    fn assert_vec3_close(value: &Value, expected: [f32; 3], tolerance: f32) {
        let Value::Vector3(actual) = value else {
            panic!("expected vec3 value, got {}", value.type_name());
        };
        for axis in 0..3 {
            assert!(
                (actual[axis] - expected[axis]).abs() <= tolerance,
                "axis {axis}: {actual:?} != {expected:?}"
            );
        }
    }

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

    fn assert_non_finite_and_gain_rejected() {
        let mut graph = Graph::new();
        let c = graph
            .add_node(Node::new("ConstantFloat", vec![], vec!["number".into()]))
            .unwrap();
        graph
            .node_mut(c)
            .unwrap()
            .set_parameter("value", Value::Number(f64::NAN));
        let mut executor = Executor::new(&graph);
        register_core_kernels(&mut executor);
        let err = executor.run().unwrap_err().to_string();
        assert!(err.contains("finite"));

        let mut graph = Graph::new();
        let input = graph
            .add_node(Node::new("ConstantFloat", vec![], vec!["number".into()]))
            .unwrap();
        graph
            .node_mut(input)
            .unwrap()
            .set_parameter("value", Value::Number(1.0));
        let gain = graph
            .add_node(Node::new(
                "Gain",
                vec!["number".into()],
                vec!["number".into()],
            ))
            .unwrap();
        graph
            .node_mut(gain)
            .unwrap()
            .set_parameter("gain", Value::Number(f64::INFINITY));
        graph
            .connect(Connection {
                source: input,
                source_port: 0,
                destination: gain,
                destination_port: 0,
            })
            .unwrap();
        let mut executor = Executor::new(&graph);
        register_core_kernels(&mut executor);
        let err = executor.run().unwrap_err().to_string();
        assert!(err.contains("finite"));
    }

    fn assert_add_contract_mismatches_rejected() {
        let mut graph = Graph::new();
        let left = graph
            .add_node(Node::new("ConstantFloat", vec![], vec!["number".into()]))
            .unwrap();
        let right = graph
            .add_node(Node::new("ConstantFloat", vec![], vec!["number".into()]))
            .unwrap();
        graph
            .node_mut(left)
            .unwrap()
            .set_parameter("value", Value::Number(1.0));
        graph
            .node_mut(right)
            .unwrap()
            .set_parameter("value", Value::Number(2.0));
        let add = graph
            .add_node(Node::new(
                "Add",
                vec!["integer".into(), "integer".into()],
                vec!["integer".into()],
            ))
            .unwrap();
        let err = graph
            .connect(Connection {
                source: left,
                source_port: 0,
                destination: add,
                destination_port: 0,
            })
            .unwrap_err()
            .to_string();
        assert!(err.contains("number") && err.contains("integer"));

        let mut graph = Graph::new();
        let a = graph
            .add_node(Node::new("ConstantVec3", vec![], vec!["vec3".into()]))
            .unwrap();
        let b = graph
            .add_node(Node::new("ConstantVec3", vec![], vec!["vec3".into()]))
            .unwrap();
        graph
            .node_mut(a)
            .unwrap()
            .set_parameter("value", Value::Vector3([f32::NAN, 0.0, 0.0]));
        graph
            .node_mut(b)
            .unwrap()
            .set_parameter("value", Value::Vector3([1.0, 2.0, 3.0]));
        let add = graph
            .add_node(Node::new(
                "Vector3Add",
                vec!["vec3".into(), "vec3".into()],
                vec!["vec3".into()],
            ))
            .unwrap();
        graph
            .connect(Connection {
                source: a,
                source_port: 0,
                destination: add,
                destination_port: 0,
            })
            .unwrap();
        graph
            .connect(Connection {
                source: b,
                source_port: 0,
                destination: add,
                destination_port: 1,
            })
            .unwrap();
        let mut executor = Executor::new(&graph);
        register_core_kernels(&mut executor);
        let err = executor.run().unwrap_err().to_string();
        assert!(err.contains("finite"));
    }

    #[test]
    fn rejects_non_finite_and_add_contract_mismatches() {
        assert_non_finite_and_gain_rejected();
        assert_add_contract_mismatches_rejected();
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

    #[test]
    fn evaluates_pga_product_wedge_and_unary_kernels() {
        let mut graph = Graph::new();
        let e1 = add_pga_constant(&mut graph, Pga3d::basis_blade(1).unwrap());
        let e2 = add_pga_constant(&mut graph, Pga3d::basis_blade(2).unwrap());
        let e12 = add_pga_constant(&mut graph, Pga3d::basis_blade(3).unwrap());
        let mixed = Pga3d::from_coefficients([
            2.0, 1.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ])
        .unwrap();
        let mixed_node = add_pga_constant(&mut graph, mixed);
        let scaled = Pga3d::vector(3.0, 4.0, 0.0).unwrap();
        let scaled_node = add_pga_constant(&mut graph, scaled);

        let product = graph
            .add_node(Node::new(
                "GeometricProductPGA",
                vec!["pga3d".into(), "pga3d".into()],
                vec!["pga3d".into()],
            ))
            .unwrap();
        connect(&mut graph, e1, product, 0);
        connect(&mut graph, e2, product, 1);

        let wedge_forward = graph
            .add_node(Node::new(
                "WedgePGA",
                vec!["pga3d".into(), "pga3d".into()],
                vec!["pga3d".into()],
            ))
            .unwrap();
        connect(&mut graph, e1, wedge_forward, 0);
        connect(&mut graph, e2, wedge_forward, 1);

        let wedge_reverse = graph
            .add_node(Node::new(
                "WedgePGA",
                vec!["pga3d".into(), "pga3d".into()],
                vec!["pga3d".into()],
            ))
            .unwrap();
        connect(&mut graph, e2, wedge_reverse, 0);
        connect(&mut graph, e1, wedge_reverse, 1);

        let contraction = graph
            .add_node(Node::new(
                "LeftContractionPGA",
                vec!["pga3d".into(), "pga3d".into()],
                vec!["pga3d".into()],
            ))
            .unwrap();
        connect(&mut graph, e1, contraction, 0);
        connect(&mut graph, e12, contraction, 1);

        let reverse = graph
            .add_node(Node::new(
                "ReversePGA",
                vec!["pga3d".into()],
                vec!["pga3d".into()],
            ))
            .unwrap();
        connect(&mut graph, e12, reverse, 0);

        let grade = graph
            .add_node(Node::new(
                "GradePGA",
                vec!["pga3d".into()],
                vec!["pga3d".into()],
            ))
            .unwrap();
        graph
            .node_mut(grade)
            .unwrap()
            .set_parameter("grade", Value::Integer(2));
        connect(&mut graph, mixed_node, grade, 0);

        let normalize = graph
            .add_node(Node::new(
                "NormalizePGA",
                vec!["pga3d".into()],
                vec!["pga3d".into()],
            ))
            .unwrap();
        connect(&mut graph, scaled_node, normalize, 0);

        let outputs = run_core(&graph);
        let expected_e12 = Pga3d::basis_blade(3).unwrap();
        let assert_pga = |id: NodeId, expected: &Pga3d| {
            let Value::Pga3d(value) = &outputs[&id][0] else {
                panic!("expected pga3d output");
            };
            assert!(value.approx_eq(expected, 1e-6), "{value:?} != {expected:?}");
        };
        assert_pga(product, &expected_e12);
        assert_pga(wedge_forward, &expected_e12);
        assert_pga(wedge_reverse, &expected_e12.neg());
        assert_pga(contraction, &Pga3d::basis_blade(2).unwrap());
        assert_pga(reverse, &expected_e12.neg());
        assert_pga(grade, &expected_e12.scale(3.0).unwrap());
        assert_pga(normalize, &Pga3d::vector(0.6, 0.8, 0.0).unwrap());
        let Value::Pga3d(forward_mv) = &outputs[&wedge_forward][0] else {
            panic!("expected pga3d output");
        };
        let Value::Pga3d(reverse_mv) = &outputs[&wedge_reverse][0] else {
            panic!("expected pga3d output");
        };
        assert!(forward_mv
            .add(reverse_mv)
            .unwrap()
            .approx_eq(&Pga3d::zero(), 1e-6));
    }

    #[test]
    fn construct_motor_pga_transforms_points() {
        let mut graph = Graph::new();
        let rotation = add_motor(
            &mut graph,
            [0.0, 0.0, 1.0],
            f64::from(std::f32::consts::FRAC_PI_2),
            [0.0, 0.0, 0.0],
        );
        let translation = add_motor(&mut graph, [0.0, 0.0, 1.0], 0.0, [1.0, 2.0, 3.0]);
        let combined = add_motor(
            &mut graph,
            [0.0, 0.0, 1.0],
            f64::from(std::f32::consts::FRAC_PI_2),
            [1.0, 0.0, 0.0],
        );
        let make_transform = |graph: &mut Graph, motor: NodeId| {
            let point = add_constant(
                graph,
                "ConstantVec3",
                "vec3",
                Value::Vector3([1.0, 0.0, 0.0]),
            );
            let transform = graph
                .add_node(Node::new(
                    "TransformPointPGA",
                    vec!["motor".into(), "vec3".into()],
                    vec!["vec3".into()],
                ))
                .unwrap();
            connect(graph, motor, transform, 0);
            connect(graph, point, transform, 1);
            transform
        };
        let rotation_output = make_transform(&mut graph, rotation);
        let translation_output = make_transform(&mut graph, translation);
        let combined_output = make_transform(&mut graph, combined);

        let outputs = run_core(&graph);
        assert_vec3_close(&outputs[&rotation_output][0], [0.0, 1.0, 0.0], 1e-5);
        assert_vec3_close(&outputs[&translation_output][0], [2.0, 2.0, 3.0], 1e-5);
        assert_vec3_close(&outputs[&combined_output][0], [1.0, 1.0, 0.0], 1e-5);
    }

    #[test]
    fn evaluates_versor_transform_slerp_and_extract_point() {
        let mut graph = Graph::new();
        let motor = add_motor(
            &mut graph,
            [0.0, 0.0, 1.0],
            f64::from(std::f32::consts::FRAC_PI_2),
            [1.0, 2.0, 3.0],
        );
        let point = add_pga_constant(&mut graph, Pga3d::point(1.0, 0.0, 0.0).unwrap());
        let versor = graph
            .add_node(Node::new(
                "VersorTransformPGA",
                vec!["motor".into(), "pga3d".into()],
                vec!["pga3d".into()],
            ))
            .unwrap();
        connect(&mut graph, motor, versor, 0);
        connect(&mut graph, point, versor, 1);
        let extract = graph
            .add_node(Node::new(
                "ExtractPointPGA",
                vec!["pga3d".into()],
                vec!["vec3".into()],
            ))
            .unwrap();
        connect(&mut graph, versor, extract, 0);

        let start = add_motor(&mut graph, [0.0, 0.0, 1.0], 0.0, [1.0, 0.0, 0.0]);
        let end = add_motor(
            &mut graph,
            [0.0, 0.0, 1.0],
            f64::from(std::f32::consts::FRAC_PI_2),
            [0.0, 1.0, 0.0],
        );
        let make_slerp = |graph: &mut Graph, t: f64| {
            let t_node = add_constant(graph, "ConstantFloat", "number", Value::Number(t));
            let slerp = graph
                .add_node(Node::new(
                    "SlerpPGA",
                    vec!["motor".into(), "motor".into(), "number".into()],
                    vec!["motor".into()],
                ))
                .unwrap();
            connect(graph, start, slerp, 0);
            connect(graph, end, slerp, 1);
            connect(graph, t_node, slerp, 2);
            let point = add_constant(
                graph,
                "ConstantVec3",
                "vec3",
                Value::Vector3([1.0, 0.0, 0.0]),
            );
            let transform = graph
                .add_node(Node::new(
                    "TransformPointPGA",
                    vec!["motor".into(), "vec3".into()],
                    vec!["vec3".into()],
                ))
                .unwrap();
            connect(graph, slerp, transform, 0);
            connect(graph, point, transform, 1);
            (slerp, transform)
        };
        let (slerp_start, transform_start) = make_slerp(&mut graph, 0.0);
        let (slerp_end, transform_end) = make_slerp(&mut graph, 1.0);

        let outputs = run_core(&graph);
        let Value::Pga3d(transformed_point) = &outputs[&versor][0] else {
            panic!("expected pga3d output");
        };
        assert!(transformed_point.approx_eq(&Pga3d::point(1.0, 3.0, 3.0).unwrap(), 1e-5));
        assert_vec3_close(&outputs[&extract][0], [1.0, 3.0, 3.0], 1e-5);
        assert_vec3_close(&outputs[&transform_start][0], [2.0, 0.0, 0.0], 1e-5);
        assert_vec3_close(&outputs[&transform_end][0], [0.0, 2.0, 0.0], 1e-5);

        let expected_start = Motor::from_axis_angle([0.0, 0.0, 1.0], 0.0, [1.0, 0.0, 0.0]).unwrap();
        let expected_end = Motor::from_axis_angle(
            [0.0, 0.0, 1.0],
            std::f32::consts::FRAC_PI_2,
            [0.0, 1.0, 0.0],
        )
        .unwrap();
        let Value::Motor(start_motor) = &outputs[&slerp_start][0] else {
            panic!("expected motor output");
        };
        let Value::Motor(end_motor) = &outputs[&slerp_end][0] else {
            panic!("expected motor output");
        };
        assert!(start_motor.approx_eq(&expected_start, 1e-5));
        assert!(end_motor.approx_eq(&expected_end, 1e-5));
    }

    #[test]
    fn ga_kernels_reject_invalid_parameters_and_types() {
        let node = Node::new("ConstantMultivectorPGA", vec![], vec!["pga3d".into()]);
        assert!(ConstantMultivectorPgaKernel
            .evaluate_node(&node, &[])
            .is_err());
        let mut wrong_parameter = node;
        wrong_parameter.set_parameter("value", Value::Number(1.0));
        assert!(ConstantMultivectorPgaKernel
            .evaluate_node(&wrong_parameter, &[])
            .is_err());

        assert!(GeometricProductPgaKernel
            .evaluate(&[
                Value::Pga3d(Pga3d::basis_blade(1).unwrap()),
                Value::Number(1.0),
            ])
            .is_err());
        assert!(WedgePgaKernel.evaluate(&[Value::Number(1.0)]).is_err());
        assert!(LeftContractionPgaKernel.evaluate(&[]).is_err());
        assert!(ReversePgaKernel
            .evaluate(&[Value::Vector3([0.0; 3])])
            .is_err());
        assert!(NormalizePgaKernel.evaluate(&[Value::Number(0.0)]).is_err());
        assert!(ExtractPointPgaKernel
            .evaluate(&[Value::Text("x".into())])
            .is_err());
        assert!(ConstructMotorPgaKernel
            .evaluate(&[Value::Number(0.0), Value::Number(0.0), Value::Number(0.0),])
            .is_err());
        assert!(VersorTransformPgaKernel
            .evaluate(&[Value::Number(0.0)])
            .is_err());
        assert!(SlerpPgaKernel
            .evaluate(&[Value::Number(0.0), Value::Number(0.0), Value::Number(0.0),])
            .is_err());
        assert!(TransformPointPgaKernel
            .evaluate(&[Value::Number(0.0)])
            .is_err());

        let mut wrong_type_graph = Graph::new();
        let first = add_constant(
            &mut wrong_type_graph,
            "ConstantVec3",
            "vec3",
            Value::Vector3([1.0, 0.0, 0.0]),
        );
        let second = add_constant(
            &mut wrong_type_graph,
            "ConstantVec3",
            "vec3",
            Value::Vector3([0.0, 1.0, 0.0]),
        );
        let product = wrong_type_graph
            .add_node(Node::new(
                "GeometricProductPGA",
                vec!["vec3".into(), "vec3".into()],
                vec!["pga3d".into()],
            ))
            .unwrap();
        connect(&mut wrong_type_graph, first, product, 0);
        connect(&mut wrong_type_graph, second, product, 1);
        assert!(matches!(
            run_core_error(&wrong_type_graph),
            ExecutionError::Kernel { node, .. } if node == product
        ));

        let mut grade_graph = Graph::new();
        let input = add_pga_constant(&mut grade_graph, Pga3d::basis_blade(3).unwrap());
        let grade = grade_graph
            .add_node(Node::new(
                "GradePGA",
                vec!["pga3d".into()],
                vec!["pga3d".into()],
            ))
            .unwrap();
        connect(&mut grade_graph, input, grade, 0);
        assert!(matches!(
            run_core_error(&grade_graph),
            ExecutionError::Kernel { node, .. } if node == grade
        ));
        grade_graph
            .node_mut(grade)
            .unwrap()
            .set_parameter("grade", Value::Integer(5));
        assert!(matches!(
            run_core_error(&grade_graph),
            ExecutionError::Kernel { node, .. } if node == grade
        ));
        grade_graph
            .node_mut(grade)
            .unwrap()
            .set_parameter("grade", Value::Integer(-1));
        assert!(run_core_error(&grade_graph)
            .to_string()
            .contains("out of range"));
        grade_graph
            .node_mut(grade)
            .unwrap()
            .set_parameter("grade", Value::Number(2.0));
        assert!(run_core_error(&grade_graph)
            .to_string()
            .contains("must be an integer"));
    }

    #[test]
    fn ga_kernels_reject_degenerate_and_non_finite_inputs() {
        let mut zero_axis_graph = Graph::new();
        add_motor(
            &mut zero_axis_graph,
            [0.0, 0.0, 0.0],
            std::f64::consts::FRAC_PI_2,
            [0.0; 3],
        );
        assert!(run_core_error(&zero_axis_graph)
            .to_string()
            .contains("rotation axis"));

        let mut tiny_axis_graph = Graph::new();
        add_motor(&mut tiny_axis_graph, [1.0e-8, 0.0, 0.0], 1.0, [0.0; 3]);
        assert!(run_core_error(&tiny_axis_graph)
            .to_string()
            .contains("rotation axis"));

        let mut nan_angle_graph = Graph::new();
        add_motor(&mut nan_angle_graph, [0.0, 0.0, 1.0], f64::NAN, [0.0; 3]);
        assert!(run_core_error(&nan_angle_graph)
            .to_string()
            .contains("must be finite"));

        let mut huge_angle_graph = Graph::new();
        let motor = add_motor(&mut huge_angle_graph, [0.0, 0.0, 1.0], 1.0e300, [0.0; 3]);
        assert!(matches!(
            run_core_error(&huge_angle_graph),
            ExecutionError::Kernel { node, .. } if node == motor
        ));

        let mut nan_point_graph = Graph::new();
        let good_motor = add_motor(
            &mut nan_point_graph,
            [0.0, 0.0, 1.0],
            std::f64::consts::FRAC_PI_2,
            [0.0; 3],
        );
        let nan_point = add_constant(
            &mut nan_point_graph,
            "ConstantVec3",
            "vec3",
            Value::Vector3([f32::NAN, 0.0, 0.0]),
        );
        let transform = nan_point_graph
            .add_node(Node::new(
                "TransformPointPGA",
                vec!["motor".into(), "vec3".into()],
                vec!["vec3".into()],
            ))
            .unwrap();
        connect(&mut nan_point_graph, good_motor, transform, 0);
        connect(&mut nan_point_graph, nan_point, transform, 1);
        let err = run_core_error(&nan_point_graph);
        assert!(matches!(
            err,
            ExecutionError::Kernel { node, .. } if node == transform || node == nan_point
        ));
        assert!(err.to_string().contains("finite"));

        let mut zero_normalize_graph = Graph::new();
        let zero = add_pga_constant(&mut zero_normalize_graph, Pga3d::zero());
        let normalize = zero_normalize_graph
            .add_node(Node::new(
                "NormalizePGA",
                vec!["pga3d".into()],
                vec!["pga3d".into()],
            ))
            .unwrap();
        connect(&mut zero_normalize_graph, zero, normalize, 0);
        assert!(run_core_error(&zero_normalize_graph)
            .to_string()
            .contains("degenerate"));

        let mut degenerate_point_graph = Graph::new();
        let point = add_pga_constant(
            &mut degenerate_point_graph,
            Pga3d::point_homogeneous(1.0, 2.0, 3.0, 0.0).unwrap(),
        );
        let extract = degenerate_point_graph
            .add_node(Node::new(
                "ExtractPointPGA",
                vec!["pga3d".into()],
                vec!["vec3".into()],
            ))
            .unwrap();
        connect(&mut degenerate_point_graph, point, extract, 0);
        assert!(matches!(
            run_core_error(&degenerate_point_graph),
            ExecutionError::Kernel { node, .. } if node == extract
        ));

        assert!(SlerpPgaKernel
            .evaluate(&[
                Value::Motor(Motor::identity()),
                Value::Motor(Motor::identity()),
                Value::Number(f64::NAN),
            ])
            .is_err());
    }

    #[test]
    fn ga_value_kernels_round_trip_and_preserve_role() {
        let mut graph = Graph::new();
        let pga = Pga3d::point(1.5, -2.0, 3.25).unwrap();
        let source = add_pga_constant(&mut graph, pga);
        let to_value = graph
            .add_node(Node::new(
                "GaValueFromPga3d",
                vec!["pga3d".into()],
                vec!["ga_value".into()],
            ))
            .unwrap();
        graph
            .node_mut(to_value)
            .unwrap()
            .set_parameter("role", Value::Text("sound".into()));
        let to_pga = graph
            .add_node(Node::new(
                "GaValueToPga3d",
                vec!["ga_value".into()],
                vec!["pga3d".into()],
            ))
            .unwrap();
        connect(&mut graph, source, to_value, 0);
        connect(&mut graph, to_value, to_pga, 0);

        let outputs = run_core(&graph);
        let Value::GaValue(value) = &outputs[&to_value][0] else {
            panic!("expected ga_value output");
        };
        assert_eq!(value.role(), DomainRole::Sound);
        assert_eq!(value.value(), &pga);
        assert_eq!(outputs[&to_pga], vec![Value::Pga3d(pga)]);

        let mut executor = Executor::new(&graph);
        register_core_kernels(&mut executor);
        assert_eq!(executor.run().unwrap(), outputs);
        assert_eq!(executor.run_parallel(2).unwrap(), outputs);
    }

    #[test]
    fn ga_value_kernels_reject_invalid_roles_and_inputs() {
        let build = |role: Option<Value>| {
            let mut graph = Graph::new();
            let source = add_pga_constant(&mut graph, Pga3d::point(1.0, 0.0, 0.0).unwrap());
            let to_value = graph
                .add_node(Node::new(
                    "GaValueFromPga3d",
                    vec!["pga3d".into()],
                    vec!["ga_value".into()],
                ))
                .unwrap();
            if let Some(role) = role {
                graph
                    .node_mut(to_value)
                    .unwrap()
                    .set_parameter("role", role);
            }
            let to_pga = graph
                .add_node(Node::new(
                    "GaValueToPga3d",
                    vec!["ga_value".into()],
                    vec!["pga3d".into()],
                ))
                .unwrap();
            connect(&mut graph, source, to_value, 0);
            connect(&mut graph, to_value, to_pga, 0);
            (graph, to_value)
        };

        let (graph, to_value) = build(Some(Value::Text("Physics".into())));
        let error = run_core_error(&graph);
        assert!(matches!(error, ExecutionError::Kernel { node, .. } if node == to_value));
        assert!(error.to_string().contains("invalid domain role"));

        let (graph, to_value) = build(None);
        let error = run_core_error(&graph);
        assert!(matches!(error, ExecutionError::Kernel { node, .. } if node == to_value));
        assert!(error.to_string().contains("role parameter"));

        let (graph, to_value) = build(Some(Value::Number(1.0)));
        let error = run_core_error(&graph);
        assert!(matches!(error, ExecutionError::Kernel { node, .. } if node == to_value));
        assert!(error.to_string().contains("must be text"));
    }

    #[test]
    fn ga_value_kernels_reject_invalid_input_types() {
        let mut wrong_input = Graph::new();
        let vec_source = add_constant(
            &mut wrong_input,
            "ConstantVec3",
            "vec3",
            Value::Vector3([1.0, 0.0, 0.0]),
        );
        let from_pga = wrong_input
            .add_node(Node::new(
                "GaValueFromPga3d",
                vec!["vec3".into()],
                vec!["ga_value".into()],
            ))
            .unwrap();
        wrong_input
            .node_mut(from_pga)
            .unwrap()
            .set_parameter("role", Value::Text("sound".into()));
        connect(&mut wrong_input, vec_source, from_pga, 0);
        assert!(matches!(
            run_core_error(&wrong_input),
            ExecutionError::Kernel { node, .. } if node == from_pga
        ));

        let mut wrong_ga_input = Graph::new();
        let pga_source = add_pga_constant(&mut wrong_ga_input, Pga3d::basis_blade(1).unwrap());
        let to_pga = wrong_ga_input
            .add_node(Node::new(
                "GaValueToPga3d",
                vec!["pga3d".into()],
                vec!["pga3d".into()],
            ))
            .unwrap();
        connect(&mut wrong_ga_input, pga_source, to_pga, 0);
        assert!(matches!(
            run_core_error(&wrong_ga_input),
            ExecutionError::Kernel { node, .. } if node == to_pga
        ));

        let mut port_mismatch = Graph::new();
        let pga_source = add_pga_constant(&mut port_mismatch, Pga3d::basis_blade(1).unwrap());
        let to_pga = port_mismatch
            .add_node(Node::new(
                "GaValueToPga3d",
                vec!["ga_value".into()],
                vec!["pga3d".into()],
            ))
            .unwrap();
        assert!(port_mismatch
            .connect(Connection {
                source: pga_source,
                source_port: 0,
                destination: to_pga,
                destination_port: 0,
            })
            .is_err());

        assert!(GaValueFromPga3dKernel.evaluate(&[]).is_err());
        assert!(GaValueFromPga3dKernel
            .evaluate(&[Value::Number(1.0)])
            .is_err());
        assert!(GaValueToPga3dKernel
            .evaluate(&[Value::Number(1.0)])
            .is_err());
        assert!(GaValueToPga3dKernel.evaluate(&[]).is_err());
        let ga = GaValue::new(Pga3d::zero(), DomainRole::Generic).unwrap();
        assert_eq!(
            GaValueToPga3dKernel
                .evaluate(&[Value::GaValue(ga)])
                .unwrap(),
            vec![Value::Pga3d(Pga3d::zero())]
        );
    }

    #[test]
    fn ga_field_sample_graph_interpolates_nodes_midpoints_and_clamps() {
        let field = sample_field();
        let build = |position: [f32; 3]| {
            let mut graph = Graph::new();
            let sample = graph
                .add_node(Node::new(
                    "GaFieldSample",
                    vec!["vec3".into()],
                    vec!["pga3d".into()],
                ))
                .unwrap();
            graph
                .node_mut(sample)
                .unwrap()
                .set_parameter("field", Value::GaField(Arc::new(field.clone())));
            let position_node =
                add_constant(&mut graph, "ConstantVec3", "vec3", Value::Vector3(position));
            connect(&mut graph, position_node, sample, 0);
            (graph, sample)
        };

        let cases = [
            ([1.0, 1.0, 0.0], 3.0f32),
            ([0.5, 0.5, 0.0], 1.5),
            ([0.25, 0.5, 0.0], 1.25),
            ([-10.0, -10.0, 0.0], 0.0),
            ([10.0, 10.0, 0.0], 3.0),
        ];
        for (position, expected) in cases {
            let (graph, sample) = build(position);
            let outputs = run_core(&graph);
            let Value::Pga3d(actual) = &outputs[&sample][0] else {
                panic!("expected pga3d output");
            };
            assert!(
                actual.approx_eq(&scalar_pga(expected), 1e-5),
                "position {position:?}: expected {expected}, got {actual:?}"
            );
            assert_eq!(actual, &field.sample_trilinear(position).unwrap());
        }

        let (graph, sample) = build([0.25, 0.5, 0.0]);
        let mut executor = Executor::new(&graph);
        register_core_kernels(&mut executor);
        let first = executor.run().unwrap();
        assert_eq!(first, executor.run_parallel(2).unwrap());
        let Value::Pga3d(actual) = &first[&sample][0] else {
            panic!("expected pga3d output");
        };
        assert!(actual.approx_eq(&scalar_pga(1.25), 1e-5));

        let direct = GaFieldSampleKernel
            .evaluate(&[
                Value::GaField(Arc::new(field.clone())),
                Value::Vector3([0.5, 0.5, 0.0]),
            ])
            .unwrap();
        let Value::Pga3d(direct_sample) = &direct[0] else {
            panic!("expected pga3d output");
        };
        assert!(direct_sample.approx_eq(&scalar_pga(1.5), 1e-5));
    }

    #[test]
    fn ga_field_sample_accepts_field_input_port() {
        let field = sample_field();
        let mut graph = Graph::new();
        let source = graph
            .add_node(Node::new("GaFieldSource", vec![], vec!["ga_field".into()]))
            .unwrap();
        let sample = graph
            .add_node(Node::new(
                "GaFieldSample",
                vec!["ga_field".into(), "vec3".into()],
                vec!["pga3d".into()],
            ))
            .unwrap();
        let position = add_constant(
            &mut graph,
            "ConstantVec3",
            "vec3",
            Value::Vector3([0.5, 0.5, 0.0]),
        );
        connect(&mut graph, source, sample, 0);
        connect(&mut graph, position, sample, 1);
        let mut executor = Executor::new(&graph);
        register_core_kernels(&mut executor);
        executor
            .register(source, move |_: &[Value]| {
                Ok(vec![Value::GaField(Arc::new(field.clone()))])
            })
            .unwrap();
        let outputs = executor.run().unwrap();
        let Value::Pga3d(actual) = &outputs[&sample][0] else {
            panic!("expected pga3d output");
        };
        assert!(actual.approx_eq(&scalar_pga(1.5), 1e-5));
    }

    #[test]
    fn ga_field_kernels_reject_invalid_inputs_and_parameters() {
        let field = sample_field();
        assert!(GaFieldSampleKernel
            .evaluate(&[Value::Number(1.0), Value::Vector3([0.0; 3])])
            .is_err());
        assert!(GaFieldSampleKernel
            .evaluate(&[Value::GaField(Arc::new(field.clone())), Value::Number(0.0)])
            .is_err());
        assert!(GaFieldSampleKernel.evaluate(&[]).is_err());

        let build = |parameter: Option<Value>, position: [f32; 3]| {
            let mut graph = Graph::new();
            let sample = graph
                .add_node(Node::new(
                    "GaFieldSample",
                    vec!["vec3".into()],
                    vec!["pga3d".into()],
                ))
                .unwrap();
            if let Some(parameter) = parameter {
                graph
                    .node_mut(sample)
                    .unwrap()
                    .set_parameter("field", parameter);
            }
            let position_node =
                add_constant(&mut graph, "ConstantVec3", "vec3", Value::Vector3(position));
            connect(&mut graph, position_node, sample, 0);
            (graph, sample)
        };

        let (graph, sample) = build(Some(Value::Number(1.0)), [0.0, 0.0, 0.0]);
        let error = run_core_error(&graph);
        assert!(matches!(error, ExecutionError::Kernel { node, .. } if node == sample));
        assert!(error.to_string().contains("must be ga_field"));

        let (graph, sample) = build(None, [0.0, 0.0, 0.0]);
        let error = run_core_error(&graph);
        assert!(matches!(error, ExecutionError::Kernel { node, .. } if node == sample));
        assert!(error
            .to_string()
            .contains("requires a ga_field input or field parameter"));

        let (graph, _sample) = build(
            Some(Value::GaField(Arc::new(field.clone()))),
            [f32::NAN, 0.0, 0.0],
        );
        let err = run_core_error(&graph);
        assert!(matches!(err, ExecutionError::Kernel { .. }));
        assert!(err.to_string().contains("finite"));

        let mut wrong_type = Graph::new();
        let bad_position = add_constant(
            &mut wrong_type,
            "ConstantFloat",
            "number",
            Value::Number(1.0),
        );
        let sample = wrong_type
            .add_node(Node::new(
                "GaFieldSample",
                vec!["number".into()],
                vec!["pga3d".into()],
            ))
            .unwrap();
        wrong_type
            .node_mut(sample)
            .unwrap()
            .set_parameter("field", Value::GaField(Arc::new(field.clone())));
        connect(&mut wrong_type, bad_position, sample, 0);
        assert!(matches!(
            run_core_error(&wrong_type),
            ExecutionError::Kernel { node, .. } if node == sample
        ));
    }

    #[test]
    fn ga_field_role_kernel_rejects_invalid_inputs() {
        assert!(GaFieldRoleKernel.evaluate(&[]).is_err());
        assert!(GaFieldRoleKernel.evaluate(&[Value::Number(1.0)]).is_err());

        let mut bad_role_input = Graph::new();
        let number = add_constant(
            &mut bad_role_input,
            "ConstantFloat",
            "number",
            Value::Number(1.0),
        );
        let role_node = bad_role_input
            .add_node(Node::new(
                "GaFieldRole",
                vec!["number".into()],
                vec!["text".into()],
            ))
            .unwrap();
        connect(&mut bad_role_input, number, role_node, 0);
        assert!(matches!(
            run_core_error(&bad_role_input),
            ExecutionError::Kernel { node, .. } if node == role_node
        ));

        let mut wrong_role_kernel = Graph::new();
        let vec_node = add_constant(
            &mut wrong_role_kernel,
            "ConstantVec3",
            "vec3",
            Value::Vector3([0.0; 3]),
        );
        let role_node = wrong_role_kernel
            .add_node(Node::new(
                "GaFieldRole",
                vec!["vec3".into()],
                vec!["text".into()],
            ))
            .unwrap();
        connect(&mut wrong_role_kernel, vec_node, role_node, 0);
        assert!(matches!(
            run_core_error(&wrong_role_kernel),
            ExecutionError::Kernel { node, .. } if node == role_node
        ));
    }

    #[test]
    fn ga_field_role_kernel_reports_roles_deterministically() {
        for role in [
            DomainRole::Generic,
            DomainRole::Space,
            DomainRole::Sound,
            DomainRole::Ui,
        ] {
            let field =
                GaField::from_fn([1, 1, 1], [0.0; 3], [1.0; 3], role, |_| Ok(Pga3d::zero()))
                    .unwrap();
            let mut graph = Graph::new();
            let source = graph
                .add_node(Node::new("GaFieldSource", vec![], vec!["ga_field".into()]))
                .unwrap();
            let role_node = graph
                .add_node(Node::new(
                    "GaFieldRole",
                    vec!["ga_field".into()],
                    vec!["text".into()],
                ))
                .unwrap();
            connect(&mut graph, source, role_node, 0);
            let mut executor = Executor::new(&graph);
            register_core_kernels(&mut executor);
            executor
                .register(source, move |_: &[Value]| {
                    Ok(vec![Value::GaField(Arc::new(field.clone()))])
                })
                .unwrap();
            let outputs = executor.run().unwrap();
            assert_eq!(outputs[&role_node], vec![Value::Text(role.as_str().into())]);
            assert_eq!(executor.run_parallel(2).unwrap(), outputs);
        }
    }

    fn material_camera_scene_fixture() -> (Graph, NodeId, NodeId, NodeId) {
        let mut graph = Graph::new();
        let mat_id = graph
            .add_node(Node::new(
                "Material",
                vec!["text".into()],
                vec!["text".into()],
            ))
            .unwrap();
        let cam_id = graph
            .add_node(Node::new(
                "Camera",
                vec![],
                vec!["matrix4".into(), "matrix4".into()],
            ))
            .unwrap();
        let scene_id = graph
            .add_node(Node::new("Scene", vec!["text".into()], vec!["text".into()]))
            .unwrap();

        let mat_params = add_constant(&mut graph, "ConstantText", "text", Value::Text("{}".into()));
        let scene_camera = add_constant(
            &mut graph,
            "ConstantText",
            "text",
            Value::Text("{\"schema\":1,\"name\":\"main\"}".into()),
        );
        graph
            .connect(Connection {
                source: mat_params,
                source_port: 0,
                destination: mat_id,
                destination_port: 0,
            })
            .unwrap();
        graph
            .connect(Connection {
                source: scene_camera,
                source_port: 0,
                destination: scene_id,
                destination_port: 0,
            })
            .unwrap();

        graph
            .node_mut(mat_id)
            .unwrap()
            .set_parameter("name".to_owned(), Value::Text("stone".into()));
        graph
            .node_mut(mat_id)
            .unwrap()
            .set_parameter("roughness".to_owned(), Value::Number(0.25));
        graph
            .node_mut(cam_id)
            .unwrap()
            .set_parameter("position".to_owned(), Value::Vector3([0.0, 2.0, 5.0]));
        graph
            .node_mut(cam_id)
            .unwrap()
            .set_parameter("target".to_owned(), Value::Vector3([0.0, 0.0, 0.0]));
        graph.node_mut(cam_id).unwrap().set_parameter(
            "fovYRadians".to_owned(),
            Value::Number(std::f64::consts::FRAC_PI_4),
        );
        graph
            .node_mut(scene_id)
            .unwrap()
            .set_parameter("name".to_owned(), Value::Text("demo".into()));
        graph
            .node_mut(scene_id)
            .unwrap()
            .set_parameter("objectsJson".to_owned(), Value::Text("[]".into()));
        graph
            .node_mut(scene_id)
            .unwrap()
            .set_parameter("lightsJson".to_owned(), Value::Text("[]".into()));
        (graph, mat_id, cam_id, scene_id)
    }

    #[test]
    fn material_camera_scene_kernels_validate_and_are_deterministic() {
        let (graph, mat_id, cam_id, scene_id) = material_camera_scene_fixture();
        let mut executor = Executor::new(&graph);
        register_core_kernels(&mut executor);
        let out1 = executor.run().unwrap();
        let out2 = executor.run().unwrap();
        assert_eq!(out1, out2);

        let mat = match &out1[&mat_id][0] {
            Value::Text(t) => t.clone(),
            other => panic!("{}", other.type_name()),
        };
        let mat_json = crate::json::parse(&mat).unwrap();
        assert_eq!(
            mat_json.get("schema").and_then(crate::json::Value::as_u64),
            Some(1)
        );
        assert_eq!(mat_json.get("name").and_then(|v| v.as_str()), Some("stone"));

        match (&out1[&cam_id][0], &out1[&cam_id][1]) {
            (Value::Matrix4(view), Value::Matrix4(proj)) => {
                assert!(view.iter().all(|v| v.is_finite()));
                assert!(proj.iter().all(|v| v.is_finite()));
                assert_ne!(*view, [0.0; 16]);
                assert_ne!(*proj, [0.0; 16]);
            }
            _ => panic!("camera outputs"),
        }

        let scene = match &out1[&scene_id][0] {
            Value::Text(t) => t.clone(),
            other => panic!("{}", other.type_name()),
        };
        let scene_json = crate::json::parse(&scene).unwrap();
        assert_eq!(
            scene_json
                .get("schema")
                .and_then(crate::json::Value::as_u64),
            Some(1)
        );
        assert_eq!(
            scene_json.get("name").and_then(|v| v.as_str()),
            Some("demo")
        );
        assert_eq!(
            scene_json.get("camera").and_then(|v| v.as_str()),
            Some("main")
        );
    }

    #[test]
    fn render_to_texture_validates_and_returns_honest_gpu_error() {
        let mut graph = Graph::new();
        let rtt_id = graph
            .add_node(Node::new(
                "RenderToTexture",
                vec![
                    "integer".into(),
                    "integer".into(),
                    "text".into(),
                    "text".into(),
                ],
                vec!["text".into()],
            ))
            .unwrap();
        let w = add_constant(&mut graph, "ConstantInt", "integer", Value::Integer(64));
        let h = add_constant(&mut graph, "ConstantInt", "integer", Value::Integer(32));
        let scene = add_constant(
            &mut graph,
            "ConstantText",
            "text",
            Value::Text(
                "{\"schema\":1,\"name\":\"s\",\"objects\":[],\"lights\":[],\"camera\":\"c\"}"
                    .into(),
            ),
        );
        let cam = add_constant(
            &mut graph,
            "ConstantText",
            "text",
            Value::Text("{\"schema\":1,\"name\":\"cam\"}".into()),
        );
        graph
            .connect(Connection {
                source: w,
                source_port: 0,
                destination: rtt_id,
                destination_port: 0,
            })
            .unwrap();
        graph
            .connect(Connection {
                source: h,
                source_port: 0,
                destination: rtt_id,
                destination_port: 1,
            })
            .unwrap();
        graph
            .connect(Connection {
                source: scene,
                source_port: 0,
                destination: rtt_id,
                destination_port: 2,
            })
            .unwrap();
        graph
            .connect(Connection {
                source: cam,
                source_port: 0,
                destination: rtt_id,
                destination_port: 3,
            })
            .unwrap();
        let mut executor = Executor::new(&graph);
        register_core_kernels(&mut executor);
        let err = executor.run().unwrap_err().to_string();
        assert!(err.contains("GPU context unavailable"));
        assert!(err.contains("validated width=64"));
    }

    fn render_to_texture_fixture(
        width: i64,
        height: i64,
        scene_text: &str,
        camera_text: &str,
    ) -> Graph {
        let mut graph = Graph::new();
        let rtt_id = graph
            .add_node(Node::new(
                "RenderToTexture",
                vec![
                    "integer".into(),
                    "integer".into(),
                    "text".into(),
                    "text".into(),
                ],
                vec!["text".into()],
            ))
            .unwrap();
        let w = add_constant(&mut graph, "ConstantInt", "integer", Value::Integer(width));
        let h = add_constant(&mut graph, "ConstantInt", "integer", Value::Integer(height));
        let scene = add_constant(
            &mut graph,
            "ConstantText",
            "text",
            Value::Text(scene_text.into()),
        );
        let cam = add_constant(
            &mut graph,
            "ConstantText",
            "text",
            Value::Text(camera_text.into()),
        );
        for (source, destination_port) in [(w, 0), (h, 1), (scene, 2), (cam, 3)] {
            graph
                .connect(Connection {
                    source,
                    source_port: 0,
                    destination: rtt_id,
                    destination_port,
                })
                .unwrap();
        }
        graph
    }

    #[test]
    fn render_to_texture_rejects_invalid_bounds_and_bad_inputs() {
        let scene = "{\"schema\":1,\"name\":\"s\",\"objects\":[],\"lights\":[],\"camera\":\"c\"}";
        let camera = "{\"schema\":1}";
        let graph = render_to_texture_fixture(0, 16, scene, camera);
        let mut executor = Executor::new(&graph);
        register_core_kernels(&mut executor);
        let err = executor.run().unwrap_err().to_string();
        assert!(err.contains("out of range"));

        let graph2 = render_to_texture_fixture(16385, 16, scene, camera);
        let mut executor2 = Executor::new(&graph2);
        register_core_kernels(&mut executor2);
        let err2 = executor2.run().unwrap_err().to_string();
        assert!(err2.contains("out of range"));
    }

    fn fold_benchmark_node_values(values: &std::collections::BTreeMap<NodeId, Vec<Value>>) -> u64 {
        let mut fold = 0_u64;
        for (id, values) in values {
            fold = fold.wrapping_add(id.get());
            for value in values {
                match value {
                    Value::Vector3(v) => {
                        for component in v {
                            fold = fold
                                .wrapping_mul(31)
                                .wrapping_add(u64::from(component.to_bits()));
                        }
                    }
                    Value::Texture(texture) => {
                        for byte in &texture.rgba8 {
                            fold = fold.wrapping_add(u64::from(*byte));
                        }
                    }
                    Value::Text(text) => {
                        for byte in text.bytes() {
                            fold = fold.wrapping_add(u64::from(byte));
                        }
                    }
                    Value::Matrix4(matrix) => {
                        for component in matrix {
                            fold = fold
                                .wrapping_mul(17)
                                .wrapping_add(u64::from(component.to_bits()));
                        }
                    }
                    _ => {}
                }
            }
        }
        fold
    }

    #[test]
    fn benchmark_smoke_nodes_deterministic() {
        let mut graph = Graph::new();
        let x = graph
            .add_node(Node::new("ConstantVec3", vec![], vec!["vec3".into()]))
            .unwrap();
        let y = graph
            .add_node(Node::new("ConstantVec3", vec![], vec!["vec3".into()]))
            .unwrap();
        graph
            .node_mut(x)
            .unwrap()
            .set_parameter("value", Value::Vector3([1.0, 2.0, 3.0]));
        graph
            .node_mut(y)
            .unwrap()
            .set_parameter("value", Value::Vector3([4.0, 5.0, 6.0]));
        let add = graph
            .add_node(Node::new(
                "Vector3Add",
                vec!["vec3".into(), "vec3".into()],
                vec!["vec3".into()],
            ))
            .unwrap();
        graph
            .connect(Connection {
                source: x,
                source_port: 0,
                destination: add,
                destination_port: 0,
            })
            .unwrap();
        graph
            .connect(Connection {
                source: y,
                source_port: 0,
                destination: add,
                destination_port: 1,
            })
            .unwrap();

        let checker = graph
            .add_node(Node::new("CheckerTexture", vec![], vec!["texture".into()]))
            .unwrap();
        {
            let node = graph.node_mut(checker).unwrap();
            node.set_parameter("width", Value::Integer(8));
            node.set_parameter("height", Value::Integer(8));
            node.set_parameter("cellsX", Value::Integer(2));
            node.set_parameter("cellsY", Value::Integer(2));
        }

        let noise = graph
            .add_node(Node::new("NoiseTexture", vec![], vec!["texture".into()]))
            .unwrap();
        {
            let node = graph.node_mut(noise).unwrap();
            node.set_parameter("width", Value::Integer(8));
            node.set_parameter("height", Value::Integer(8));
            node.set_parameter("seed", Value::Integer(7));
            node.set_parameter("scale", Value::Number(4.0));
        }

        let mat = graph
            .add_node(Node::new(
                "Material",
                vec!["text".into()],
                vec!["text".into()],
            ))
            .unwrap();
        let params = add_constant(&mut graph, "ConstantText", "text", Value::Text("{}".into()));
        graph
            .connect(Connection {
                source: params,
                source_port: 0,
                destination: mat,
                destination_port: 0,
            })
            .unwrap();
        graph
            .node_mut(mat)
            .unwrap()
            .set_parameter("name", Value::Text("bench".into()));

        let mut executor = Executor::new(&graph);
        register_core_kernels(&mut executor);
        let first = executor.run().unwrap();
        let second = executor.run().unwrap();
        assert_eq!(first, second);

        let fold = fold_benchmark_node_values(&first);
        assert_ne!(fold, 0);
    }
}
