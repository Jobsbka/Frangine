#![allow(clippy::all, clippy::pedantic)]

use std::error::Error;
use std::fmt;
use std::path::Path;

use crate::assets::TextureAsset;
use crate::cga::{self, CgaError};
use crate::ga::Cga3d;
use crate::image;
use crate::platform_cuda::{
    self, CudaArg, CudaBuffer, CudaContext, CudaError, CudaFunction, CudaModule,
};

/// Maximum image width/height in pixels.
pub const MAX_DIMENSION: u32 = 4096;
/// Maximum total pixels (width * height).
pub const MAX_PIXELS: usize = 16_777_216; // 4096*4096
/// Maximum spheres in one scene.
pub const MAX_SPHERES: usize = 8;
/// PTX kernel block size (threads per block).
pub const BLOCK_SIZE: u32 = 256;

/// Typed error for CGA GPU rendering.
#[derive(Clone, Debug, PartialEq)]
pub enum CgaGpuError {
    /// CUDA driver/device is unavailable.
    NotAvailable(String),
    /// CUDA driver/runtime error.
    Cuda(String),
    /// Invalid user input.
    InvalidInput(String),
    /// Numeric/size limit exceeded.
    Limit(String),
    /// Image encoding/saving error.
    Image(String),
    /// CGA geometry error.
    Cga(String),
}

impl fmt::Display for CgaGpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotAvailable(msg) => write!(f, "CUDA недоступна: {msg}"),
            Self::Cuda(msg) => write!(f, "ошибка CUDA при CGA-рендере: {msg}"),
            Self::InvalidInput(msg) => write!(f, "некорректные данные CGA GPU: {msg}"),
            Self::Limit(msg) => write!(f, "превышен лимит CGA GPU: {msg}"),
            Self::Image(msg) => write!(f, "ошибка изображения CGA GPU: {msg}"),
            Self::Cga(msg) => write!(f, "ошибка CGA-геометрии: {msg}"),
        }
    }
}

impl Error for CgaGpuError {}

impl From<CudaError> for CgaGpuError {
    fn from(value: CudaError) -> Self {
        match value {
            CudaError::NotAvailable(msg) => Self::NotAvailable(msg),
            other => Self::Cuda(other.to_string()),
        }
    }
}

impl From<CgaError> for CgaGpuError {
    fn from(value: CgaError) -> Self {
        Self::Cga(value.to_string())
    }
}

impl From<image::ImageError> for CgaGpuError {
    fn from(value: image::ImageError) -> Self {
        Self::Image(value.to_string())
    }
}

impl From<crate::assets::AssetError> for CgaGpuError {
    fn from(value: crate::assets::AssetError) -> Self {
        Self::Image(value.to_string())
    }
}

fn ensure_finite(name: &str, value: f32) -> Result<(), CgaGpuError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(CgaGpuError::InvalidInput(format!(
            "параметр {name} должен быть конечным числом"
        )))
    }
}

fn ensure_finite3(name: &str, v: [f32; 3]) -> Result<(), CgaGpuError> {
    ensure_finite(&format!("{name}.x"), v[0])?;
    ensure_finite(&format!("{name}.y"), v[1])?;
    ensure_finite(&format!("{name}.z"), v[2])
}

fn vec3_len(v: [f32; 3]) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn vec3_norm(v: [f32; 3]) -> Result<[f32; 3], CgaGpuError> {
    let n = vec3_len(v);
    if !n.is_finite() || n <= 1e-8 {
        return Err(CgaGpuError::InvalidInput(
            "вектор направления/нормали не должен быть нулевым".to_owned(),
        ));
    }
    Ok([v[0] / n, v[1] / n, v[2] / n])
}

fn vec3_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn vec3_add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn vec3_scale(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn vec3_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn vec3_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Camera for CGA GPU ray rendering.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CgaGpuCamera {
    /// Camera origin in world space.
    pub origin: [f32; 3],
    /// Look-at target in world space.
    pub target: [f32; 3],
    /// Up direction hint.
    pub up: [f32; 3],
    /// Vertical field of view in degrees.
    pub vfov_degrees: f32,
}

impl CgaGpuCamera {
    /// Validates camera parameters.
    pub fn validate(&self) -> Result<(), CgaGpuError> {
        ensure_finite3("camera.origin", self.origin)?;
        ensure_finite3("camera.target", self.target)?;
        ensure_finite3("camera.up", self.up)?;
        ensure_finite("camera.vfov_degrees", self.vfov_degrees)?;
        if self.vfov_degrees <= 1.0 || self.vfov_degrees >= 179.0 {
            return Err(CgaGpuError::InvalidInput(
                "camera.vfov_degrees должен быть в диапазоне (1, 179)".to_owned(),
            ));
        }
        let forward = vec3_sub(self.target, self.origin);
        let fwd_n = vec3_norm(forward)?;
        let up_n = vec3_norm(self.up)?;
        let right = vec3_cross(fwd_n, up_n);
        if vec3_len(right) <= 1e-6 {
            return Err(CgaGpuError::InvalidInput(
                "camera.up не должен быть коллинеарен направлению взгляда".to_owned(),
            ));
        }
        Ok(())
    }

    fn basis(&self, width: u32, height: u32) -> Result<CameraBasis, CgaGpuError> {
        self.validate()?;
        let forward = vec3_norm(vec3_sub(self.target, self.origin))?;
        let right = vec3_norm(vec3_cross(forward, vec3_norm(self.up)?))?;
        let up = vec3_norm(vec3_cross(right, forward))?;
        let aspect = width as f32 / height as f32;
        let tan_half = (self.vfov_degrees.to_radians() * 0.5).tan();
        if !tan_half.is_finite() || tan_half <= 0.0 {
            return Err(CgaGpuError::InvalidInput(
                "некорректный тангенс угла обзора камеры".to_owned(),
            ));
        }
        Ok(CameraBasis {
            forward,
            right_scaled: vec3_scale(right, tan_half * aspect),
            up_scaled: vec3_scale(up, tan_half),
        })
    }
}

/// Material for a rendered surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CgaGpuMaterial {
    /// Base RGB color in [0, 1].
    pub color: [f32; 3],
    /// Ambient coefficient.
    pub ambient: f32,
    /// Diffuse coefficient.
    pub diffuse: f32,
    /// Specular coefficient.
    pub specular: f32,
    /// Shininess exponent.
    pub shininess: f32,
}

impl CgaGpuMaterial {
    /// Validates material values.
    pub fn validate(&self) -> Result<(), CgaGpuError> {
        ensure_finite3("material.color", self.color)?;
        ensure_finite("material.ambient", self.ambient)?;
        ensure_finite("material.diffuse", self.diffuse)?;
        ensure_finite("material.specular", self.specular)?;
        ensure_finite("material.shininess", self.shininess)?;
        for (name, v) in [
            ("material.color.r", self.color[0]),
            ("material.color.g", self.color[1]),
            ("material.color.b", self.color[2]),
            ("material.ambient", self.ambient),
            ("material.diffuse", self.diffuse),
            ("material.specular", self.specular),
        ] {
            if !(0.0..=4.0).contains(&v) {
                return Err(CgaGpuError::InvalidInput(format!(
                    "параметр {name} вне допустимого диапазона [0, 4]"
                )));
            }
        }
        if !(1.0..=256.0).contains(&self.shininess) {
            return Err(CgaGpuError::InvalidInput(
                "material.shininess должен быть в диапазоне [1, 256]".to_owned(),
            ));
        }
        Ok(())
    }
}

/// A CGA sphere primitive for GPU rendering.
///
/// The sphere is stored as a real CGA multivector (`Cl(4,1,0)`) and can be
/// created from center/radius (via [`cga::sphere`]) or from an embedded point
/// transformed by a CGA versor (`translator`/`rotator`/`dilator`/`compose_versor`).
#[derive(Clone, Debug, PartialEq)]
pub struct CgaGpuSphere {
    /// Conformal GA sphere multivector.
    pub multivector: Cga3d,
    /// Surface material.
    pub material: CgaGpuMaterial,
}

impl CgaGpuSphere {
    /// Creates a CGA sphere from center and radius using [`cga::sphere`].
    pub fn from_center_radius(
        center: [f32; 3],
        radius: f32,
        material: CgaGpuMaterial,
    ) -> Result<Self, CgaGpuError> {
        material.validate()?;
        ensure_finite3("sphere.center", center)?;
        ensure_finite("sphere.radius", radius)?;
        if radius <= 0.0 {
            return Err(CgaGpuError::InvalidInput(
                "радиус сферы должен быть > 0".to_owned(),
            ));
        }
        let mv = cga::sphere(center, radius)?;
        Ok(Self {
            multivector: mv,
            material,
        })
    }

    /// Creates a CGA sphere from an embedded conformal point and radius.
    /// This uses [`cga::embed_sphere`] with identity motor pose (`local center -> world center`).
    pub fn from_embedded_point(
        center: [f32; 3],
        radius: f32,
        material: CgaGpuMaterial,
    ) -> Result<Self, CgaGpuError> {
        material.validate()?;
        ensure_finite3("sphere.center", center)?;
        ensure_finite("sphere.radius", radius)?;
        if radius <= 0.0 {
            return Err(CgaGpuError::InvalidInput(
                "радиус сферы должен быть > 0".to_owned(),
            ));
        }
        let pose = crate::ga::Motor::identity();
        let mv = cga::embed_sphere(&pose, center, radius)?;
        Ok(Self {
            multivector: mv,
            material,
        })
    }

    /// Applies a CGA versor/motor transform via [`cga::transform_sphere`].
    pub fn transformed(&self, versor: &Cga3d) -> Result<Self, CgaGpuError> {
        let mv = cga::transform_sphere(versor, &self.multivector)?;
        Ok(Self {
            multivector: mv,
            material: self.material,
        })
    }

    /// Validates the sphere.
    pub fn validate(&self) -> Result<(), CgaGpuError> {
        self.material.validate()?;
        let info = cga::extract_sphere(&self.multivector)?;
        ensure_finite3("sphere.center", info.center)?;
        ensure_finite("sphere.radius", info.radius)?;
        if info.radius <= 0.0 {
            return Err(CgaGpuError::InvalidInput(
                "радиус CGA-сферы должен быть > 0".to_owned(),
            ));
        }
        Ok(())
    }

    fn packed_coeffs(&self) -> Result<[f32; 16], CgaGpuError> {
        self.validate()?;
        // CGA vector coefficients: e1=mask 1, e2=2, e3=4, e4=8, e5=16.
        let e1 = coeff_or_err(&self.multivector, 1, "e1")?;
        let e2 = coeff_or_err(&self.multivector, 2, "e2")?;
        let e3 = coeff_or_err(&self.multivector, 4, "e3")?;
        let e4 = coeff_or_err(&self.multivector, 8, "e4")?;
        let e5 = coeff_or_err(&self.multivector, 16, "e5")?;
        Ok([
            e1,
            e2,
            e3,
            e4,
            e5,
            self.material.color[0],
            self.material.color[1],
            self.material.color[2],
            self.material.ambient,
            self.material.diffuse,
            self.material.specular,
            self.material.shininess,
            0.0,
            0.0,
            0.0,
            0.0,
        ])
    }
}

fn coeff_or_err(mv: &Cga3d, mask: usize, name: &str) -> Result<f32, CgaGpuError> {
    let v = mv
        .coeff(mask)
        .map_err(|e| CgaGpuError::Cga(e.to_string()))?;
    ensure_finite(name, v)?;
    Ok(v)
}

/// A CGA plane (floor/wall) represented as `n + d*n_inf`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CgaGpuPlane {
    /// Plane normal (will be normalized/validated).
    pub normal: [f32; 3],
    /// Signed offset `n.x = offset`.
    pub offset: f32,
    /// Surface material.
    pub material: CgaGpuMaterial,
}

impl CgaGpuPlane {
    /// Creates and validates a CGA plane.
    pub fn new(
        normal: [f32; 3],
        offset: f32,
        material: CgaGpuMaterial,
    ) -> Result<Self, CgaGpuError> {
        material.validate()?;
        ensure_finite3("plane.normal", normal)?;
        ensure_finite("plane.offset", offset)?;
        let n = vec3_norm(normal)?;
        Ok(Self {
            normal: n,
            offset,
            material,
        })
    }

    fn packed_coeffs(&self) -> Result<[f32; 16], CgaGpuError> {
        let n = vec3_norm(self.normal)?;
        ensure_finite("plane.offset", self.offset)?;
        self.material.validate()?;
        // CGA plane: n + d*n_inf => e1=n.x,e2=n.y,e3=n.z,e4=d,e5=d
        Ok([
            n[0],
            n[1],
            n[2],
            self.offset,
            self.offset,
            self.material.color[0],
            self.material.color[1],
            self.material.color[2],
            self.material.ambient,
            self.material.diffuse,
            self.material.specular,
            self.material.shininess,
            1.0,
            0.0,
            0.0,
            0.0, // enabled flag in slot 12
        ])
    }
}

/// Scene for CGA GPU rendering.
#[derive(Clone, Debug, PartialEq)]
pub struct CgaGpuScene {
    /// Camera.
    pub camera: CgaGpuCamera,
    /// Spheres (max 8).
    pub spheres: Vec<CgaGpuSphere>,
    /// Optional floor/plane.
    pub plane: Option<CgaGpuPlane>,
    /// Directional light direction (points toward the scene / light travel direction is -this normalized).
    pub light_dir: [f32; 3],
    /// Background color.
    pub background: [f32; 3],
}

impl CgaGpuScene {
    /// Validates scene.
    pub fn validate(&self) -> Result<(), CgaGpuError> {
        self.camera.validate()?;
        if self.spheres.is_empty() {
            return Err(CgaGpuError::InvalidInput(
                "сцена должна содержать хотя бы одну CGA-сферу".to_owned(),
            ));
        }
        if self.spheres.len() > MAX_SPHERES {
            return Err(CgaGpuError::Limit(format!(
                "слишком много сфер: {count} (лимит {MAX_SPHERES})",
                count = self.spheres.len()
            )));
        }
        for (idx, sphere) in self.spheres.iter().enumerate() {
            sphere
                .validate()
                .map_err(|e| CgaGpuError::InvalidInput(format!("сфера #{idx}: {e}")))?;
        }
        if let Some(plane) = self.plane {
            // validate
            let _ = plane.packed_coeffs()?;
        }
        ensure_finite3("scene.light_dir", self.light_dir)?;
        let ln = vec3_len(self.light_dir);
        if !ln.is_finite() || ln <= 1e-8 {
            return Err(CgaGpuError::InvalidInput(
                "scene.light_dir не должен быть нулевым".to_owned(),
            ));
        }
        ensure_finite3("scene.background", self.background)?;
        for (name, v) in [
            ("background.r", self.background[0]),
            ("background.g", self.background[1]),
            ("background.b", self.background[2]),
        ] {
            if !(0.0..=1.0).contains(&v) {
                return Err(CgaGpuError::InvalidInput(format!(
                    "параметр {name} вне диапазона [0, 1]"
                )));
            }
        }
        Ok(())
    }
}

/// Render result.
#[derive(Clone, Debug, PartialEq)]
pub struct CgaGpuRender {
    /// RGBA8 pixels.
    pub rgba8: Vec<u8>,
    /// Width.
    pub width: u32,
    /// Height.
    pub height: u32,
    /// GPU name.
    pub gpu_name: String,
    /// CUDA driver version.
    pub driver_version: i32,
}

/// Renders the scene on CUDA GPU and returns RGBA8 pixels.
///
/// Uses a PTX 8.0 `sm_80` kernel (one thread per pixel, 256 threads/block).
/// GPU buffers carry CGA multivector coefficients (`e1,e2,e3,e4,e5`) for
/// spheres and plane; the kernel extracts center/radius/normal from CGA
/// coefficients using the same conformal formulas as `cga::extract_sphere`
/// and `cga::ray_sphere_intersection`:
/// `alpha = S·n_inf = e4-e5`, `inv=-1/alpha`, `center=(e1,e2,e3)*inv`,
/// `r^2=(e1^2+e2^2+e3^2+e4^2-e5^2)*inv^2`.
pub fn render_rgba8(
    width: u32,
    height: u32,
    scene: &CgaGpuScene,
) -> Result<CgaGpuRender, CgaGpuError> {
    validate_dimensions(width, height)?;
    scene.validate()?;

    let devices = platform_cuda::cuda_probe()?;
    let device = devices
        .first()
        .ok_or_else(|| CgaGpuError::NotAvailable("CUDA-устройство не найдено".to_owned()))?;
    let gpu_name = device.name.clone();
    let driver_version = platform_cuda::cuda_driver_version()?;

    let basis = scene.camera.basis(width, height)?;
    let light = vec3_norm(scene.light_dir)?;

    let mut cam_buf = [0.0f32; 16];
    cam_buf[0] = scene.camera.origin[0];
    cam_buf[1] = scene.camera.origin[1];
    cam_buf[2] = scene.camera.origin[2];
    cam_buf[3] = basis.forward[0];
    cam_buf[4] = basis.forward[1];
    cam_buf[5] = basis.forward[2];
    cam_buf[6] = basis.right_scaled[0];
    cam_buf[7] = basis.right_scaled[1];
    cam_buf[8] = basis.right_scaled[2];
    cam_buf[9] = basis.up_scaled[0];
    cam_buf[10] = basis.up_scaled[1];
    cam_buf[11] = basis.up_scaled[2];
    cam_buf[12] = width as f32;
    cam_buf[13] = height as f32;
    cam_buf[14] = light[0];
    cam_buf[15] = light[1];
    // light.z and bg packed in a separate small buffer to keep layout simple.
    let mut scene_buf = [0.0f32; 16];
    scene_buf[0] = light[2];
    scene_buf[1] = scene.background[0];
    scene_buf[2] = scene.background[1];
    scene_buf[3] = scene.background[2];
    scene_buf[4] = scene.spheres.len() as f32;
    scene_buf[5] = if scene.plane.is_some() { 1.0 } else { 0.0 };

    let mut spheres_buf = [0.0f32; MAX_SPHERES * 16];
    for (i, sphere) in scene.spheres.iter().enumerate() {
        let packed = sphere.packed_coeffs()?;
        let base = i * 16;
        spheres_buf[base..base + 16].copy_from_slice(&packed);
    }

    let mut plane_buf = [0.0f32; 16];
    if let Some(plane) = scene.plane {
        plane_buf = plane.packed_coeffs()?;
    } else {
        plane_buf[12] = 0.0;
    }

    let pixel_count = (width as usize) * (height as usize);
    let out_len = pixel_count * 4;
    let mut out_host = vec![0.0f32; out_len];

    let ctx = CudaContext::new()?;
    let cam_dev = CudaBuffer::alloc_f32(&ctx, cam_buf.len())?;
    let scene_dev = CudaBuffer::alloc_f32(&ctx, scene_buf.len())?;
    let spheres_dev = CudaBuffer::alloc_f32(&ctx, spheres_buf.len())?;
    let plane_dev = CudaBuffer::alloc_f32(&ctx, plane_buf.len())?;
    let out_dev = CudaBuffer::alloc_f32(&ctx, out_len)?;

    cam_dev.copy_from_f32(&cam_buf)?;
    scene_dev.copy_from_f32(&scene_buf)?;
    spheres_dev.copy_from_f32(&spheres_buf)?;
    plane_dev.copy_from_f32(&plane_buf)?;
    out_dev.copy_from_f32(&out_host)?;

    let ptx = build_ptx();
    let module = CudaModule::load_ptx(&ctx, &ptx)?;
    let kernel = CudaFunction::find(&module, "render_cga_spheres")?;

    let total = pixel_count as u32;
    let grid_x = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel.launch(
        (grid_x, 1, 1),
        (BLOCK_SIZE, 1, 1),
        0,
        &[
            CudaArg::DevicePtr(&cam_dev),
            CudaArg::DevicePtr(&scene_dev),
            CudaArg::DevicePtr(&spheres_dev),
            CudaArg::DevicePtr(&plane_dev),
            CudaArg::DevicePtr(&out_dev),
            CudaArg::U32(total),
        ],
    )?;

    out_dev.copy_to_f32(&mut out_host)?;

    let mut rgba8 = Vec::with_capacity(out_len);
    for v in &out_host {
        rgba8.push(clamp_u8(*v));
    }

    Ok(CgaGpuRender {
        rgba8,
        width,
        height,
        gpu_name,
        driver_version,
    })
}

/// Renders and saves PNG to path.
pub fn render_png(
    width: u32,
    height: u32,
    scene: &CgaGpuScene,
    path: impl AsRef<Path>,
) -> Result<CgaGpuRender, CgaGpuError> {
    let render = render_rgba8(width, height, scene)?;
    let texture = TextureAsset::new(render.width, render.height, render.rgba8.clone())?;
    image::save_png(path.as_ref(), &texture)?;
    Ok(render)
}

fn validate_dimensions(width: u32, height: u32) -> Result<(), CgaGpuError> {
    if width == 0 || height == 0 {
        return Err(CgaGpuError::InvalidInput(
            "ширина и высота должны быть > 0".to_owned(),
        ));
    }
    if width > MAX_DIMENSION || height > MAX_DIMENSION {
        return Err(CgaGpuError::Limit(format!(
            "размер {width}x{height} превышает лимит {MAX_DIMENSION}"
        )));
    }
    let pixels = (width as usize) * (height as usize);
    if pixels > MAX_PIXELS {
        return Err(CgaGpuError::Limit(format!(
            "количество пикселей {pixels} превышает лимит {MAX_PIXELS}"
        )));
    }
    Ok(())
}

fn clamp_u8(v: f32) -> u8 {
    if !v.is_finite() {
        return 0;
    }
    let x = (v * 255.0).round().clamp(0.0, 255.0);
    x as u8
}

fn clamp01(v: f32) -> f32 {
    v.clamp(0.0, 1.0)
}

#[derive(Clone, Copy, Debug)]
struct CameraBasis {
    forward: [f32; 3],
    right_scaled: [f32; 3],
    up_scaled: [f32; 3],
}

struct CpuSphere {
    center: [f32; 3],
    radius: f32,
    material: CgaGpuMaterial,
}

#[derive(Clone, Copy, Debug)]
struct CpuPlane {
    normal: [f32; 3],
    offset: f32,
    material: CgaGpuMaterial,
}

fn trace_pixel(
    origin: [f32; 3],
    dir: [f32; 3],
    spheres: &[CpuSphere],
    plane: Option<CpuPlane>,
    light: [f32; 3],
    background: [f32; 3],
) -> Result<(u8, u8, u8, u8), CgaGpuError> {
    let mut best_t = f32::INFINITY;
    let mut hit_kind: u8 = 0;
    let mut hit_sphere: usize = 0;
    let mut hit_n = [0.0f32; 3];
    let mut hit_p = [0.0f32; 3];

    for (si, s) in spheres.iter().enumerate() {
        let oc = vec3_sub(origin, s.center);
        let b = vec3_dot(oc, dir);
        let cterm = vec3_dot(oc, oc) - s.radius * s.radius;
        let disc = b * b - cterm;
        if disc < 0.0 {
            continue;
        }
        let sqrt_disc = disc.sqrt();
        let mut t = -b - sqrt_disc;
        if t < 1e-4 {
            t = -b + sqrt_disc;
        }
        if t < 1e-4 || t >= best_t {
            continue;
        }
        best_t = t;
        hit_kind = 1;
        hit_sphere = si;
        hit_p = vec3_add(origin, vec3_scale(dir, t));
        hit_n = vec3_norm(vec3_sub(hit_p, s.center))?;
    }

    if let Some(p) = plane {
        let denom = vec3_dot(p.normal, dir);
        if denom.abs() > 1e-6 {
            let t = (p.offset - vec3_dot(p.normal, origin)) / denom;
            if t >= 1e-4 && t < best_t {
                hit_kind = 2;
                hit_p = vec3_add(origin, vec3_scale(dir, t));
                hit_n = if vec3_dot(p.normal, dir) < 0.0 {
                    p.normal
                } else {
                    vec3_scale(p.normal, -1.0)
                };
            }
        }
    }

    let (r, g, b) = if hit_kind == 1 {
        shade(spheres[hit_sphere].material, hit_n, dir, light)
    } else if hit_kind == 2 {
        let p = plane
            .ok_or_else(|| CgaGpuError::InvalidInput("внутренняя ошибка плоскости".to_owned()))?;
        let checker = ((hit_p[0].floor() as i32) + (hit_p[2].floor() as i32)) & 1;
        let mut m = p.material;
        if checker != 0 {
            m.color = [m.color[0] * 0.75, m.color[1] * 0.75, m.color[2] * 0.75];
        }
        shade(m, hit_n, dir, light)
    } else {
        (background[0], background[1], background[2])
    };
    Ok((clamp_u8(r), clamp_u8(g), clamp_u8(b), 255))
}

/// CPU reference renderer (same scene math, used for parity tests).
/// Uses CGA coefficient extraction equivalent to the PTX kernel.
pub fn render_rgba8_cpu_reference(
    width: u32,
    height: u32,
    scene: &CgaGpuScene,
) -> Result<Vec<u8>, CgaGpuError> {
    validate_dimensions(width, height)?;
    scene.validate()?;
    let basis = scene.camera.basis(width, height)?;
    let light = vec3_norm(scene.light_dir)?;

    // Pre-extract sphere data from CGA coefficients.
    let mut spheres: Vec<CpuSphere> = Vec::new();
    for sphere in &scene.spheres {
        let info = cga::extract_sphere(&sphere.multivector)?;
        spheres.push(CpuSphere {
            center: info.center,
            radius: info.radius,
            material: sphere.material,
        });
    }
    let plane = scene
        .plane
        .map(|p| {
            vec3_norm(p.normal).map(|normal| CpuPlane {
                normal,
                offset: p.offset,
                material: p.material,
            })
        })
        .transpose()?;

    let mut out = Vec::with_capacity((width as usize) * (height as usize) * 4);
    for py in 0..height {
        for px in 0..width {
            let u = ((px as f32 + 0.5) / width as f32) * 2.0 - 1.0;
            let v = 1.0 - ((py as f32 + 0.5) / height as f32) * 2.0;
            let dir = vec3_norm(vec3_add(
                basis.forward,
                vec3_add(
                    vec3_scale(basis.right_scaled, u),
                    vec3_scale(basis.up_scaled, v),
                ),
            ))?;
            let (r, g, b, a) = trace_pixel(
                scene.camera.origin,
                dir,
                &spheres,
                plane,
                light,
                scene.background,
            )?;
            out.push(r);
            out.push(g);
            out.push(b);
            out.push(a);
        }
    }
    Ok(out)
}

fn shade(
    mat: CgaGpuMaterial,
    normal: [f32; 3],
    ray_dir: [f32; 3],
    light_dir: [f32; 3],
) -> (f32, f32, f32) {
    // light_dir points as provided; use direction toward light as -light_dir?
    // Convention: scene.light_dir is direction of light rays; diffuse uses dot(n, -light_dir)
    let l = vec3_norm_or(light_dir, [0.0, -1.0, 0.0]);
    let to_light = [-l[0], -l[1], -l[2]];
    let ndl = vec3_dot(normal, to_light).max(0.0);
    let view = vec3_norm_or([-ray_dir[0], -ray_dir[1], -ray_dir[2]], [0.0, 0.0, 1.0]);
    let half = vec3_norm_or(vec3_add(to_light, view), view);
    let ndh = vec3_dot(normal, half).max(0.0);
    let spec = ndh.powf(mat.shininess);
    let r = mat.color[0] * (mat.ambient + mat.diffuse * ndl) + mat.specular * spec;
    let g = mat.color[1] * (mat.ambient + mat.diffuse * ndl) + mat.specular * spec;
    let b = mat.color[2] * (mat.ambient + mat.diffuse * ndl) + mat.specular * spec;
    (clamp01(r), clamp01(g), clamp01(b))
}

fn vec3_norm_or(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let n = vec3_len(v);
    if !n.is_finite() || n <= 1e-8 {
        fallback
    } else {
        [v[0] / n, v[1] / n, v[2] / n]
    }
}

fn build_ptx() -> Vec<u8> {
    let mut ptx = String::new();
    ptx_part_0(&mut ptx);
    ptx_part_1(&mut ptx);
    ptx_part_2(&mut ptx);
    ptx_part_3(&mut ptx);
    ptx_part_4(&mut ptx);
    ptx_part_5(&mut ptx);
    ptx_part_6(&mut ptx);
    let mut bytes = ptx.into_bytes();
    bytes.push(0);
    bytes
}

fn ptx_part_0(ptx: &mut String) {
    ptx.push_str(".version 8.0\n");
    ptx.push_str(".target sm_80\n");
    ptx.push_str(".address_size 64\n\n");
    ptx.push_str(".visible .entry render_cga_spheres(\n");
    ptx.push_str("    .param .u64 cam_ptr,\n");
    ptx.push_str("    .param .u64 scene_ptr,\n");
    ptx.push_str("    .param .u64 spheres_ptr,\n");
    ptx.push_str("    .param .u64 plane_ptr,\n");
    ptx.push_str("    .param .u64 out_ptr,\n");
    ptx.push_str("    .param .u32 n_pixels\n");
    ptx.push_str(")\n{\n");
    ptx.push_str("    .reg .pred %p<20>;\n");
    ptx.push_str("    .reg .u32 %r<64>;\n");
    ptx.push_str("    .reg .u64 %rd<64>;\n");
    ptx.push_str("    .reg .f32 %f<160>;\n\n");
    ptx.push_str("    ld.param.u64 %rd1, [cam_ptr];\n");
    ptx.push_str("    ld.param.u64 %rd2, [scene_ptr];\n");
    ptx.push_str("    ld.param.u64 %rd3, [spheres_ptr];\n");
    ptx.push_str("    ld.param.u64 %rd4, [plane_ptr];\n");
    ptx.push_str("    ld.param.u64 %rd5, [out_ptr];\n");
    ptx.push_str("    ld.param.u32 %r1, [n_pixels];\n\n");
    ptx.push_str("    mov.u32 %r2, %ctaid.x;\n");
    ptx.push_str("    mov.u32 %r3, %ntid.x;\n");
    ptx.push_str("    mov.u32 %r4, %tid.x;\n");
    ptx.push_str("    mad.lo.s32 %r5, %r2, %r3, %r4;\n");
    ptx.push_str("    setp.ge.u32 %p0, %r5, %r1;\n");
    ptx.push_str("    @%p0 bra DONE;\n\n");
    ptx.push_str("    ld.global.f32 %f1, [%rd1+0];\n");
    ptx.push_str("    ld.global.f32 %f2, [%rd1+4];\n");
    ptx.push_str("    ld.global.f32 %f3, [%rd1+8];\n");
    ptx.push_str("    ld.global.f32 %f4, [%rd1+12];\n");
    ptx.push_str("    ld.global.f32 %f5, [%rd1+16];\n");
    ptx.push_str("    ld.global.f32 %f6, [%rd1+20];\n");
    ptx.push_str("    ld.global.f32 %f7, [%rd1+24];\n");
    ptx.push_str("    ld.global.f32 %f8, [%rd1+28];\n");
    ptx.push_str("    ld.global.f32 %f9, [%rd1+32];\n");
    ptx.push_str("    ld.global.f32 %f10, [%rd1+36];\n");
    ptx.push_str("    ld.global.f32 %f11, [%rd1+40];\n");
    ptx.push_str("    ld.global.f32 %f12, [%rd1+44];\n");
    ptx.push_str("    ld.global.f32 %f13, [%rd1+48];\n");
    ptx.push_str("    ld.global.f32 %f14, [%rd1+52];\n");
    ptx.push_str("    ld.global.f32 %f15, [%rd1+56];\n");
    ptx.push_str("    ld.global.f32 %f16, [%rd1+60];\n");
    ptx.push_str("    ld.global.f32 %f17, [%rd2+0];\n");
    ptx.push_str("    ld.global.f32 %f18, [%rd2+4];\n");
}

fn ptx_part_1(ptx: &mut String) {
    ptx.push_str("    ld.global.f32 %f19, [%rd2+8];\n");
    ptx.push_str("    ld.global.f32 %f20, [%rd2+12];\n");
    ptx.push_str("    ld.global.f32 %f21, [%rd2+16];\n");
    ptx.push_str("    ld.global.f32 %f22, [%rd2+20];\n");
    ptx.push_str("    cvt.rzi.u32.f32 %r6, %f13;\n");
    ptx.push_str("    rem.u32 %r8, %r5, %r6;\n");
    ptx.push_str("    div.u32 %r9, %r5, %r6;\n");
    ptx.push_str("    cvt.rn.f32.u32 %f23, %r8;\n");
    ptx.push_str("    cvt.rn.f32.u32 %f24, %r9;\n");
    ptx.push_str("    add.f32 %f23, %f23, 0f3F000000;\n");
    ptx.push_str("    add.f32 %f24, %f24, 0f3F000000;\n");
    ptx.push_str("    div.rn.f32 %f23, %f23, %f13;\n");
    ptx.push_str("    div.rn.f32 %f24, %f24, %f14;\n");
    ptx.push_str("    add.f32 %f23, %f23, %f23;\n");
    ptx.push_str("    add.f32 %f24, %f24, %f24;\n");
    ptx.push_str("    sub.f32 %f23, %f23, 0f3F800000;\n");
    ptx.push_str("    sub.f32 %f24, 0f3F800000, %f24;\n");
    ptx.push_str("    mul.f32 %f25, %f7, %f23;\n");
    ptx.push_str("    mul.f32 %f26, %f8, %f23;\n");
    ptx.push_str("    mul.f32 %f27, %f9, %f23;\n");
    ptx.push_str("    fma.rn.f32 %f25, %f10, %f24, %f25;\n");
    ptx.push_str("    fma.rn.f32 %f26, %f11, %f24, %f26;\n");
    ptx.push_str("    fma.rn.f32 %f27, %f12, %f24, %f27;\n");
    ptx.push_str("    add.f32 %f25, %f4, %f25;\n");
    ptx.push_str("    add.f32 %f26, %f5, %f26;\n");
    ptx.push_str("    add.f32 %f27, %f6, %f27;\n");
    ptx.push_str("    mul.f32 %f28, %f25, %f25;\n");
    ptx.push_str("    fma.rn.f32 %f28, %f26, %f26, %f28;\n");
    ptx.push_str("    fma.rn.f32 %f28, %f27, %f27, %f28;\n");
    ptx.push_str("    sqrt.rn.f32 %f28, %f28;\n");
    ptx.push_str("    rcp.rn.f32 %f28, %f28;\n");
    ptx.push_str("    mul.f32 %f25, %f25, %f28;\n");
    ptx.push_str("    mul.f32 %f26, %f26, %f28;\n");
    ptx.push_str("    mul.f32 %f27, %f27, %f28;\n");
    ptx.push_str("    mov.f32 %f30, 0f7F7FFFFF;\n");
    ptx.push_str("    mov.u32 %r10, 0;\n");
    ptx.push_str("    mov.u32 %r11, 0;\n");
    ptx.push_str("    mov.f32 %f31, 0f00000000;\n");
    ptx.push_str("    mov.f32 %f32, 0f00000000;\n");
    ptx.push_str("    mov.f32 %f33, 0f00000000;\n");
    ptx.push_str("    mov.f32 %f34, 0f00000000;\n");
    ptx.push_str("    mov.f32 %f35, 0f00000000;\n");
    ptx.push_str("    mov.f32 %f36, 0f00000000;\n");
    ptx.push_str("    cvt.rzi.u32.f32 %r12, %f21;\n");
    ptx.push_str("    mov.u32 %r13, 0;\n");
}

fn ptx_part_2(ptx: &mut String) {
    ptx.push_str("SPHERE_LOOP:\n");
    ptx.push_str("    setp.ge.u32 %p1, %r13, %r12;\n");
    ptx.push_str("    @%p1 bra SPHERE_LOOP_END;\n");
    ptx.push_str("    mul.lo.u32 %r14, %r13, 64;\n");
    ptx.push_str("    cvt.u64.u32 %rd6, %r14;\n");
    ptx.push_str("    add.u64 %rd7, %rd3, %rd6;\n");
    ptx.push_str("    ld.global.f32 %f40, [%rd7+0];\n");
    ptx.push_str("    ld.global.f32 %f41, [%rd7+4];\n");
    ptx.push_str("    ld.global.f32 %f42, [%rd7+8];\n");
    ptx.push_str("    ld.global.f32 %f43, [%rd7+12];\n");
    ptx.push_str("    ld.global.f32 %f44, [%rd7+16];\n");
    ptx.push_str("    sub.f32 %f45, %f43, %f44;\n");
    ptx.push_str("    abs.f32 %f46, %f45;\n");
    ptx.push_str("    setp.lt.f32 %p2, %f46, 0f358637BD;\n");
    ptx.push_str("    @%p2 bra SPHERE_NEXT;\n");
    ptx.push_str("    neg.f32 %f47, %f45;\n");
    ptx.push_str("    rcp.rn.f32 %f47, %f47;\n");
    ptx.push_str("    mul.f32 %f48, %f40, %f47;\n");
    ptx.push_str("    mul.f32 %f49, %f41, %f47;\n");
    ptx.push_str("    mul.f32 %f50, %f42, %f47;\n");
    ptx.push_str("    mul.f32 %f51, %f40, %f40;\n");
    ptx.push_str("    fma.rn.f32 %f51, %f41, %f41, %f51;\n");
    ptx.push_str("    fma.rn.f32 %f51, %f42, %f42, %f51;\n");
    ptx.push_str("    fma.rn.f32 %f51, %f43, %f43, %f51;\n");
    ptx.push_str("    mul.f32 %f52, %f44, %f44;\n");
    ptx.push_str("    sub.f32 %f51, %f51, %f52;\n");
    ptx.push_str("    mul.f32 %f52, %f47, %f47;\n");
    ptx.push_str("    mul.f32 %f51, %f51, %f52;\n");
    ptx.push_str("    setp.lt.f32 %p3, %f51, 0fBCCCCCCD;\n");
    ptx.push_str("    @%p3 bra SPHERE_NEXT;\n");
    ptx.push_str("    max.f32 %f51, %f51, 0f00000000;\n");
    ptx.push_str("    sub.f32 %f53, %f1, %f48;\n");
    ptx.push_str("    sub.f32 %f54, %f2, %f49;\n");
    ptx.push_str("    sub.f32 %f55, %f3, %f50;\n");
    ptx.push_str("    mul.f32 %f56, %f53, %f25;\n");
    ptx.push_str("    fma.rn.f32 %f56, %f54, %f26, %f56;\n");
    ptx.push_str("    fma.rn.f32 %f56, %f55, %f27, %f56;\n");
    ptx.push_str("    mul.f32 %f57, %f53, %f53;\n");
    ptx.push_str("    fma.rn.f32 %f57, %f54, %f54, %f57;\n");
    ptx.push_str("    fma.rn.f32 %f57, %f55, %f55, %f57;\n");
    ptx.push_str("    sub.f32 %f57, %f57, %f51;\n");
    ptx.push_str("    mul.f32 %f58, %f56, %f56;\n");
    ptx.push_str("    sub.f32 %f58, %f58, %f57;\n");
    ptx.push_str("    setp.lt.f32 %p4, %f58, 0f00000000;\n");
    ptx.push_str("    @%p4 bra SPHERE_NEXT;\n");
}

fn ptx_part_3(ptx: &mut String) {
    ptx.push_str("    sqrt.rn.f32 %f58, %f58;\n");
    ptx.push_str("    neg.f32 %f59, %f56;\n");
    ptx.push_str("    sub.f32 %f60, %f59, %f58;\n");
    ptx.push_str("    setp.lt.f32 %p5, %f60, 0f38D1B717;\n");
    ptx.push_str("    @%p5 bra SPHERE_TRY_FAR;\n");
    ptx.push_str("    bra SPHERE_HIT_TEST;\n");
    ptx.push_str("SPHERE_TRY_FAR:\n");
    ptx.push_str("    add.f32 %f60, %f59, %f58;\n");
    ptx.push_str("    setp.lt.f32 %p6, %f60, 0f38D1B717;\n");
    ptx.push_str("    @%p6 bra SPHERE_NEXT;\n");
    ptx.push_str("SPHERE_HIT_TEST:\n");
    ptx.push_str("    setp.ge.f32 %p7, %f60, %f30;\n");
    ptx.push_str("    @%p7 bra SPHERE_NEXT;\n");
    ptx.push_str("    mov.f32 %f30, %f60;\n");
    ptx.push_str("    mov.u32 %r10, 1;\n");
    ptx.push_str("    mov.u32 %r11, %r13;\n");
    ptx.push_str("    fma.rn.f32 %f34, %f25, %f60, %f1;\n");
    ptx.push_str("    fma.rn.f32 %f35, %f26, %f60, %f2;\n");
    ptx.push_str("    fma.rn.f32 %f36, %f27, %f60, %f3;\n");
    ptx.push_str("    sub.f32 %f31, %f34, %f48;\n");
    ptx.push_str("    sub.f32 %f32, %f35, %f49;\n");
    ptx.push_str("    sub.f32 %f33, %f36, %f50;\n");
    ptx.push_str("    mul.f32 %f61, %f31, %f31;\n");
    ptx.push_str("    fma.rn.f32 %f61, %f32, %f32, %f61;\n");
    ptx.push_str("    fma.rn.f32 %f61, %f33, %f33, %f61;\n");
    ptx.push_str("    sqrt.rn.f32 %f61, %f61;\n");
    ptx.push_str("    rcp.rn.f32 %f61, %f61;\n");
    ptx.push_str("    mul.f32 %f31, %f31, %f61;\n");
    ptx.push_str("    mul.f32 %f32, %f32, %f61;\n");
    ptx.push_str("    mul.f32 %f33, %f33, %f61;\n");
    ptx.push_str("SPHERE_NEXT:\n");
    ptx.push_str("    add.u32 %r13, %r13, 1;\n");
    ptx.push_str("    bra SPHERE_LOOP;\n");
    ptx.push_str("SPHERE_LOOP_END:\n\n");
    ptx.push_str("    setp.eq.f32 %p8, %f22, 0f00000000;\n");
    ptx.push_str("    @%p8 bra PLANE_END;\n");
    ptx.push_str("    ld.global.f32 %f70, [%rd4+0];\n");
    ptx.push_str("    ld.global.f32 %f71, [%rd4+4];\n");
    ptx.push_str("    ld.global.f32 %f72, [%rd4+8];\n");
    ptx.push_str("    ld.global.f32 %f73, [%rd4+12];\n");
    ptx.push_str("    ld.global.f32 %f74, [%rd4+16];\n");
    ptx.push_str("    add.f32 %f75, %f73, %f74;\n");
    ptx.push_str("    mul.f32 %f75, %f75, 0f3F000000;\n");
    ptx.push_str("    mul.f32 %f76, %f70, %f25;\n");
    ptx.push_str("    fma.rn.f32 %f76, %f71, %f26, %f76;\n");
}

fn ptx_part_4(ptx: &mut String) {
    ptx.push_str("    fma.rn.f32 %f76, %f72, %f27, %f76;\n");
    ptx.push_str("    abs.f32 %f77, %f76;\n");
    ptx.push_str("    setp.lt.f32 %p9, %f77, 0f358637BD;\n");
    ptx.push_str("    @%p9 bra PLANE_END;\n");
    ptx.push_str("    mul.f32 %f78, %f70, %f1;\n");
    ptx.push_str("    fma.rn.f32 %f78, %f71, %f2, %f78;\n");
    ptx.push_str("    fma.rn.f32 %f78, %f72, %f3, %f78;\n");
    ptx.push_str("    sub.f32 %f78, %f75, %f78;\n");
    ptx.push_str("    div.rn.f32 %f78, %f78, %f76;\n");
    ptx.push_str("    setp.lt.f32 %p10, %f78, 0f38D1B717;\n");
    ptx.push_str("    @%p10 bra PLANE_END;\n");
    ptx.push_str("    setp.ge.f32 %p11, %f78, %f30;\n");
    ptx.push_str("    @%p11 bra PLANE_END;\n");
    ptx.push_str("    mov.f32 %f30, %f78;\n");
    ptx.push_str("    mov.u32 %r10, 2;\n");
    ptx.push_str("    fma.rn.f32 %f34, %f25, %f78, %f1;\n");
    ptx.push_str("    fma.rn.f32 %f35, %f26, %f78, %f2;\n");
    ptx.push_str("    fma.rn.f32 %f36, %f27, %f78, %f3;\n");
    ptx.push_str("    mov.f32 %f31, %f70;\n");
    ptx.push_str("    mov.f32 %f32, %f71;\n");
    ptx.push_str("    mov.f32 %f33, %f72;\n");
    ptx.push_str("    setp.ge.f32 %p12, %f76, 0f00000000;\n");
    ptx.push_str("    @!%p12 bra PLANE_END;\n");
    ptx.push_str("    neg.f32 %f31, %f31;\n");
    ptx.push_str("    neg.f32 %f32, %f32;\n");
    ptx.push_str("    neg.f32 %f33, %f33;\n");
    ptx.push_str("PLANE_END:\n\n");
    ptx.push_str("    mov.f32 %f80, %f18;\n");
    ptx.push_str("    mov.f32 %f81, %f19;\n");
    ptx.push_str("    mov.f32 %f82, %f20;\n");
    ptx.push_str("    mov.f32 %f83, 0f3F800000;\n");
    ptx.push_str("    setp.eq.u32 %p13, %r10, 0;\n");
    ptx.push_str("    @%p13 bra WRITE_OUT;\n");
    ptx.push_str("    setp.eq.u32 %p14, %r10, 2;\n");
    ptx.push_str("    @%p14 bra LOAD_PLANE_MAT;\n");
    ptx.push_str("    mul.lo.u32 %r15, %r11, 64;\n");
    ptx.push_str("    cvt.u64.u32 %rd8, %r15;\n");
    ptx.push_str("    add.u64 %rd9, %rd3, %rd8;\n");
    ptx.push_str("    ld.global.f32 %f84, [%rd9+20];\n");
    ptx.push_str("    ld.global.f32 %f85, [%rd9+24];\n");
    ptx.push_str("    ld.global.f32 %f86, [%rd9+28];\n");
    ptx.push_str("    ld.global.f32 %f87, [%rd9+32];\n");
    ptx.push_str("    ld.global.f32 %f88, [%rd9+36];\n");
    ptx.push_str("    ld.global.f32 %f89, [%rd9+40];\n");
    ptx.push_str("    ld.global.f32 %f90, [%rd9+44];\n");
}

fn ptx_part_5(ptx: &mut String) {
    ptx.push_str("    bra MAT_LOADED;\n");
    ptx.push_str("LOAD_PLANE_MAT:\n");
    ptx.push_str("    ld.global.f32 %f84, [%rd4+20];\n");
    ptx.push_str("    ld.global.f32 %f85, [%rd4+24];\n");
    ptx.push_str("    ld.global.f32 %f86, [%rd4+28];\n");
    ptx.push_str("    ld.global.f32 %f87, [%rd4+32];\n");
    ptx.push_str("    ld.global.f32 %f88, [%rd4+36];\n");
    ptx.push_str("    ld.global.f32 %f89, [%rd4+40];\n");
    ptx.push_str("    ld.global.f32 %f90, [%rd4+44];\n");
    ptx.push_str("    cvt.rmi.s32.f32 %r16, %f34;\n");
    ptx.push_str("    cvt.rmi.s32.f32 %r17, %f36;\n");
    ptx.push_str("    add.s32 %r18, %r16, %r17;\n");
    ptx.push_str("    and.b32 %r18, %r18, 1;\n");
    ptx.push_str("    setp.eq.s32 %p15, %r18, 0;\n");
    ptx.push_str("    @%p15 bra MAT_LOADED;\n");
    ptx.push_str("    mul.f32 %f84, %f84, 0f3F400000;\n");
    ptx.push_str("    mul.f32 %f85, %f85, 0f3F400000;\n");
    ptx.push_str("    mul.f32 %f86, %f86, 0f3F400000;\n");
    ptx.push_str("MAT_LOADED:\n");
    ptx.push_str("    neg.f32 %f91, %f15;\n");
    ptx.push_str("    neg.f32 %f92, %f16;\n");
    ptx.push_str("    neg.f32 %f93, %f17;\n");
    ptx.push_str("    mul.f32 %f94, %f31, %f91;\n");
    ptx.push_str("    fma.rn.f32 %f94, %f32, %f92, %f94;\n");
    ptx.push_str("    fma.rn.f32 %f94, %f33, %f93, %f94;\n");
    ptx.push_str("    max.f32 %f94, %f94, 0f00000000;\n");
    ptx.push_str("    neg.f32 %f95, %f25;\n");
    ptx.push_str("    neg.f32 %f96, %f26;\n");
    ptx.push_str("    neg.f32 %f97, %f27;\n");
    ptx.push_str("    add.f32 %f98, %f91, %f95;\n");
    ptx.push_str("    add.f32 %f99, %f92, %f96;\n");
    ptx.push_str("    add.f32 %f100, %f93, %f97;\n");
    ptx.push_str("    mul.f32 %f101, %f98, %f98;\n");
    ptx.push_str("    fma.rn.f32 %f101, %f99, %f99, %f101;\n");
    ptx.push_str("    fma.rn.f32 %f101, %f100, %f100, %f101;\n");
    ptx.push_str("    sqrt.rn.f32 %f101, %f101;\n");
    ptx.push_str("    rcp.rn.f32 %f101, %f101;\n");
    ptx.push_str("    mul.f32 %f98, %f98, %f101;\n");
    ptx.push_str("    mul.f32 %f99, %f99, %f101;\n");
    ptx.push_str("    mul.f32 %f100, %f100, %f101;\n");
    ptx.push_str("    mul.f32 %f102, %f31, %f98;\n");
    ptx.push_str("    fma.rn.f32 %f102, %f32, %f99, %f102;\n");
    ptx.push_str("    fma.rn.f32 %f102, %f33, %f100, %f102;\n");
    ptx.push_str("    max.f32 %f102, %f102, 0f00000000;\n");
    ptx.push_str("    lg2.approx.f32 %f103, %f102;\n");
}

fn ptx_part_6(ptx: &mut String) {
    ptx.push_str("    mul.f32 %f103, %f90, %f103;\n");
    ptx.push_str("    ex2.approx.f32 %f103, %f103;\n");
    ptx.push_str("    setp.le.f32 %p16, %f102, 0f00000000;\n");
    ptx.push_str("    @%p16 mov.f32 %f103, 0f00000000;\n");
    ptx.push_str("    mul.f32 %f104, %f88, %f94;\n");
    ptx.push_str("    add.f32 %f104, %f87, %f104;\n");
    ptx.push_str("    mul.f32 %f80, %f84, %f104;\n");
    ptx.push_str("    fma.rn.f32 %f80, %f89, %f103, %f80;\n");
    ptx.push_str("    mul.f32 %f81, %f85, %f104;\n");
    ptx.push_str("    fma.rn.f32 %f81, %f89, %f103, %f81;\n");
    ptx.push_str("    mul.f32 %f82, %f86, %f104;\n");
    ptx.push_str("    fma.rn.f32 %f82, %f89, %f103, %f82;\n");
    ptx.push_str("    max.f32 %f80, %f80, 0f00000000;\n");
    ptx.push_str("    min.f32 %f80, %f80, 0f3F800000;\n");
    ptx.push_str("    max.f32 %f81, %f81, 0f00000000;\n");
    ptx.push_str("    min.f32 %f81, %f81, 0f3F800000;\n");
    ptx.push_str("    max.f32 %f82, %f82, 0f00000000;\n");
    ptx.push_str("    min.f32 %f82, %f82, 0f3F800000;\n");
    ptx.push_str("WRITE_OUT:\n");
    ptx.push_str("    mul.wide.u32 %rd10, %r5, 16;\n");
    ptx.push_str("    add.u64 %rd11, %rd5, %rd10;\n");
    ptx.push_str("    st.global.f32 [%rd11+0], %f80;\n");
    ptx.push_str("    st.global.f32 [%rd11+4], %f81;\n");
    ptx.push_str("    st.global.f32 [%rd11+8], %f82;\n");
    ptx.push_str("    st.global.f32 [%rd11+12], %f83;\n");
    ptx.push_str("DONE:\n");
    ptx.push_str("    ret;\n");
    ptx.push_str("}\n");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cga;
    use crate::image;
    use std::path::PathBuf;

    fn temp_png(name: &str) -> PathBuf {
        let mut p = std::env::temp_dir();
        p.push("opencode");
        let _ = std::fs::create_dir_all(&p);
        p.push(name);
        p
    }

    fn demo_camera() -> CgaGpuCamera {
        CgaGpuCamera {
            origin: [0.0, 1.0, 5.0],
            target: [0.0, 0.5, 0.0],
            up: [0.0, 1.0, 0.0],
            vfov_degrees: 45.0,
        }
    }

    fn mat(color: [f32; 3]) -> CgaGpuMaterial {
        CgaGpuMaterial {
            color,
            ambient: 0.08,
            diffuse: 0.75,
            specular: 0.25,
            shininess: 32.0,
        }
    }

    fn demo_scene() -> Result<CgaGpuScene, CgaGpuError> {
        let s1 = CgaGpuSphere::from_center_radius([-0.8, 0.5, 0.0], 0.8, mat([0.85, 0.2, 0.2]))?;
        // second sphere: build via embed_sphere then translate by CGA versor
        let base = CgaGpuSphere::from_embedded_point([0.0, 0.5, 0.0], 0.5, mat([0.2, 0.75, 0.35]))?;
        let translator = cga::translator(1.2, 0.0, -0.3)?;
        let s2 = base.transformed(&translator)?;
        // third sphere: scaled by dilator
        let s3_base =
            CgaGpuSphere::from_center_radius([0.0, 0.35, 1.4], 0.35, mat([0.2, 0.45, 0.95]))?;
        let dil = cga::dilator(1.2)?;
        let s3 = s3_base.transformed(&dil)?;
        let plane = CgaGpuPlane::new([0.0, 1.0, 0.0], 0.0, mat([0.7, 0.7, 0.72]))?;
        Ok(CgaGpuScene {
            camera: demo_camera(),
            spheres: vec![s1, s2, s3],
            plane: Some(plane),
            light_dir: [-0.4, -1.0, -0.3],
            background: [0.08, 0.10, 0.14],
        })
    }

    fn cuda_available() -> bool {
        match platform_cuda::cuda_probe() {
            Ok(devs) => !devs.is_empty(),
            Err(_) => false,
        }
    }

    fn skip_if_no_cuda() -> bool {
        if cuda_available() {
            return false;
        }
        match platform_cuda::cuda_probe() {
            Err(CudaError::NotAvailable(msg)) => {
                eprintln!("SKIP: CUDA недоступна: {msg}");
                true
            }
            Err(err) => {
                eprintln!("SKIP: CUDA probe ошибка: {err}");
                true
            }
            Ok(_) => false,
        }
    }

    fn approx_eq(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn cga_coeff_extraction_matches_extract_sphere() {
        let s = cga::sphere([1.0, 2.0, 3.0], 4.0).expect("sphere");
        let info = cga::extract_sphere(&s).expect("extract");
        assert!(approx_eq(info.center[0], 1.0, 1e-5));
        assert!(approx_eq(info.center[1], 2.0, 1e-5));
        assert!(approx_eq(info.center[2], 3.0, 1e-5));
        assert!(approx_eq(info.radius, 4.0, 1e-4));
        // Manual CGA coefficient formula (same as PTX): alpha=e4-e5, inv=-1/alpha.
        let e1 = s.coeff(1).expect("e1");
        let e2 = s.coeff(2).expect("e2");
        let e3 = s.coeff(4).expect("e3");
        let e4 = s.coeff(8).expect("e4");
        let e5 = s.coeff(16).expect("e5");
        let alpha = e4 - e5;
        let inv = -1.0 / alpha;
        let cx = e1 * inv;
        let cy = e2 * inv;
        let cz = e3 * inv;
        let r2 = (e1 * e1 + e2 * e2 + e3 * e3 + e4 * e4 - e5 * e5) * inv * inv;
        assert!(approx_eq(cx, 1.0, 1e-5));
        assert!(approx_eq(cy, 2.0, 1e-5));
        assert!(approx_eq(cz, 3.0, 1e-5));
        assert!(approx_eq(r2.sqrt(), 4.0, 1e-4));
    }

    #[test]
    fn versor_transform_changes_sphere_predictably() {
        let base = cga::sphere([0.0, 0.0, 0.0], 1.0).expect("sphere");
        let tr = cga::translator(2.0, 3.0, -1.0).expect("translator");
        let moved = cga::transform_sphere(&tr, &base).expect("transform");
        let info = cga::extract_sphere(&moved).expect("extract");
        assert!(approx_eq(info.center[0], 2.0, 1e-3));
        assert!(approx_eq(info.center[1], 3.0, 1e-3));
        assert!(approx_eq(info.center[2], -1.0, 1e-3));
        assert!(approx_eq(info.radius, 1.0, 1e-3));

        let dil = cga::dilator(2.0).expect("dilator");
        let scaled = cga::transform_sphere(&dil, &base).expect("scale");
        let info2 = cga::extract_sphere(&scaled).expect("extract2");
        assert!(approx_eq(info2.radius, 2.0, 1e-2));
        assert!(approx_eq(info2.center[0], 0.0, 1e-2));

        let rot = cga::rotator([0.0, 1.0, 0.0], std::f32::consts::FRAC_PI_2).expect("rot");
        let moved2 = cga::transform_sphere(&tr, &base).expect("moved2");
        let rotated = cga::transform_sphere(&rot, &moved2).expect("rotated");
        let info3 = cga::extract_sphere(&rotated).expect("extract3");
        // (2,3,-1) rotated 90deg around Y -> (-1,3,-2)
        assert!(approx_eq(info3.center[0], -1.0, 1e-2));
        assert!(approx_eq(info3.center[1], 3.0, 1e-2));
        assert!(approx_eq(info3.center[2], -2.0, 1e-2));
        assert!(approx_eq(info3.radius, 1.0, 1e-2));
    }

    #[test]
    fn invalid_inputs_are_rejected() {
        let cam = demo_camera();
        let mat_ok = mat([0.5, 0.5, 0.5]);
        let sphere =
            CgaGpuSphere::from_center_radius([0.0, 0.0, 0.0], 1.0, mat_ok).expect("sphere");
        let scene = CgaGpuScene {
            camera: cam,
            spheres: vec![sphere.clone()],
            plane: None,
            light_dir: [0.0, -1.0, 0.0],
            background: [0.0, 0.0, 0.0],
        };
        assert!(render_rgba8(0, 10, &scene).is_err());
        assert!(render_rgba8(10, 0, &scene).is_err());
        assert!(render_rgba8(MAX_DIMENSION + 1, 1, &scene).is_err());

        let bad_radius = CgaGpuSphere::from_center_radius([0.0, 0.0, 0.0], 0.0, mat_ok);
        assert!(bad_radius.is_err());
        let bad_nan = CgaGpuSphere::from_center_radius([f32::NAN, 0.0, 0.0], 1.0, mat_ok);
        assert!(bad_nan.is_err());

        let mut bad_scene = scene.clone();
        bad_scene.light_dir = [0.0, 0.0, 0.0];
        assert!(bad_scene.validate().is_err());

        let mut too_many = scene.clone();
        too_many.spheres = (0..=MAX_SPHERES).map(|_| sphere.clone()).collect();
        assert!(too_many.validate().is_err());

        let mut bad_cam = scene.clone();
        bad_cam.camera.vfov_degrees = f32::NAN;
        assert!(bad_cam.validate().is_err());
    }

    #[test]
    fn cpu_reference_produces_background_and_sphere_hit() {
        let scene = demo_scene().expect("scene");
        let rgba = render_rgba8_cpu_reference(64, 48, &scene).expect("cpu");
        assert_eq!(rgba.len(), 64 * 48 * 4);
        // corner should be background-ish (top-left)
        let corner = &rgba[0..4];
        let bg = [
            ((scene.background[0] * 255.0).round() as u8),
            ((scene.background[1] * 255.0).round() as u8),
            ((scene.background[2] * 255.0).round() as u8),
        ];
        assert!((i32::from(corner[0]) - i32::from(bg[0])).abs() <= 4);
        assert!((i32::from(corner[1]) - i32::from(bg[1])).abs() <= 4);
        assert!((i32::from(corner[2]) - i32::from(bg[2])).abs() <= 4);
        // center pixel should hit something non-background (sphere)
        let mid = ((48 / 2) * 64 + (64 / 2)) * 4;
        let center = &rgba[mid..mid + 4];
        let is_bg = (i32::from(center[0]) - i32::from(bg[0])).abs() <= 4
            && (i32::from(center[1]) - i32::from(bg[1])).abs() <= 4
            && (i32::from(center[2]) - i32::from(bg[2])).abs() <= 4;
        assert!(!is_bg, "center pixel should not be background: {center:?}");
    }

    #[test]
    fn cpu_reference_occlusion_two_spheres() {
        // front red sphere occludes back green sphere at center ray
        let front = CgaGpuSphere::from_center_radius([0.0, 0.0, -2.0], 0.8, mat([0.9, 0.1, 0.1]))
            .expect("front");
        let back = CgaGpuSphere::from_center_radius([0.0, 0.0, -5.0], 0.8, mat([0.1, 0.9, 0.1]))
            .expect("back");
        let scene = CgaGpuScene {
            camera: CgaGpuCamera {
                origin: [0.0, 0.0, 2.0],
                target: [0.0, 0.0, 0.0],
                up: [0.0, 1.0, 0.0],
                vfov_degrees: 45.0,
            },
            spheres: vec![front, back],
            plane: None,
            light_dir: [0.0, 0.0, -1.0],
            background: [0.0, 0.0, 0.0],
        };
        let rgba = render_rgba8_cpu_reference(32, 32, &scene).expect("cpu");
        let mid = ((16) * 32 + 16) * 4;
        let p = &rgba[mid..mid + 3];
        assert!(p[0] > p[1], "front red sphere should dominate: {p:?}");
    }

    #[test]
    fn gpu_render_real_cuda_png_and_parity() {
        if skip_if_no_cuda() {
            return;
        }
        let scene = demo_scene().expect("scene");
        let width = 128u32;
        let height = 96u32;
        let gpu = render_rgba8(width, height, &scene).expect("gpu render");
        assert_eq!(gpu.rgba8.len(), (width as usize) * (height as usize) * 4);
        assert!(!gpu.gpu_name.trim().is_empty());
        eprintln!("GPU: {} driver {}", gpu.gpu_name, gpu.driver_version);

        // PNG save/load roundtrip
        let out_path = temp_png("cga_sphere_gpu_test.png");
        let texture = TextureAsset::new(gpu.width, gpu.height, gpu.rgba8.clone()).expect("texture");
        image::save_png(&out_path, &texture).expect("save png");
        let decoded = image::load_image(&out_path).expect("decode png");
        assert_eq!(decoded.width, width);
        assert_eq!(decoded.height, height);
        assert_eq!(decoded.rgba8.len(), gpu.rgba8.len());

        // center vs corner
        let bg = [
            ((scene.background[0] * 255.0).round() as u8),
            ((scene.background[1] * 255.0).round() as u8),
            ((scene.background[2] * 255.0).round() as u8),
        ];
        let corner = &gpu.rgba8[0..4];
        assert!((i32::from(corner[0]) - i32::from(bg[0])).abs() <= 8);
        let mid = (((height / 2) * width + (width / 2)) * 4) as usize;
        let center = &gpu.rgba8[mid..mid + 4];
        let is_bg = (i32::from(center[0]) - i32::from(bg[0])).abs() <= 8
            && (i32::from(center[1]) - i32::from(bg[1])).abs() <= 8
            && (i32::from(center[2]) - i32::from(bg[2])).abs() <= 8;
        assert!(!is_bg, "center should hit sphere, got {center:?}");

        // CPU parity (tolerance: per-channel abs diff <= 8 on most pixels; allow small raster diffs)
        let cpu = render_rgba8_cpu_reference(width, height, &scene).expect("cpu");
        let mut max_diff: i32 = 0;
        let mut big_diff_count: usize = 0;
        for i in 0..cpu.len() {
            let d = (i32::from(cpu[i]) - i32::from(gpu.rgba8[i])).abs();
            if d > max_diff {
                max_diff = d;
            }
            if d > 12 {
                big_diff_count += 1;
            }
        }
        eprintln!(
            "parity: max_diff={max_diff} big_diff_count={big_diff_count} / {}",
            cpu.len()
        );
        // Strict enough to catch broken geometry, tolerant to f32/rsqrt/shading approximation.
        assert!(max_diff <= 40, "max channel diff too large: {max_diff}");
        let ratio = big_diff_count as f32 / cpu.len() as f32;
        assert!(
            ratio < 0.02,
            "too many differing pixels: {big_diff_count} ({ratio})"
        );

        // deterministic repeated render
        let gpu2 = render_rgba8(width, height, &scene).expect("gpu render 2");
        assert_eq!(
            gpu.rgba8, gpu2.rgba8,
            "GPU render must be bitwise deterministic"
        );

        let _ = std::fs::remove_file(&out_path);
    }

    #[test]
    fn gpu_versor_transform_and_floor_plane() {
        if skip_if_no_cuda() {
            return;
        }
        let base = CgaGpuSphere::from_center_radius([0.0, 0.5, 0.0], 0.5, mat([0.9, 0.2, 0.1]))
            .expect("base");
        let tr = cga::translator(1.2, 0.0, 0.0).expect("tr");
        let moved = base.transformed(&tr).expect("moved");
        let info = cga::extract_sphere(&moved.multivector).expect("extract");
        assert!(approx_eq(info.center[0], 1.2, 1e-2));
        assert!(approx_eq(info.center[1], 0.5, 1e-2));

        let scene = CgaGpuScene {
            camera: CgaGpuCamera {
                origin: [0.0, 1.0, 4.0],
                target: [0.0, 0.4, 0.0],
                up: [0.0, 1.0, 0.0],
                vfov_degrees: 50.0,
            },
            spheres: vec![
                moved,
                CgaGpuSphere::from_center_radius([-0.8, 0.4, -0.5], 0.4, mat([0.2, 0.3, 0.9]))
                    .expect("s2"),
            ],
            plane: Some(
                CgaGpuPlane::new([0.0, 1.0, 0.0], 0.0, mat([0.6, 0.6, 0.6])).expect("plane"),
            ),
            light_dir: [-0.3, -1.0, -0.2],
            background: [0.05, 0.07, 0.1],
        };
        let gpu = render_rgba8(96, 72, &scene).expect("gpu");
        // bottom-middle should hit floor (not background)
        let bottom = (((72 - 4) * 96 + 48) * 4) as usize;
        let px = &gpu.rgba8[bottom..bottom + 3];
        let bg = [13u8, 18u8, 26u8];
        let is_bg = (i32::from(px[0]) - i32::from(bg[0])).abs() <= 10
            && (i32::from(px[1]) - i32::from(bg[1])).abs() <= 10
            && (i32::from(px[2]) - i32::from(bg[2])).abs() <= 10;
        assert!(!is_bg, "floor pixel should not be background: {px:?}");
    }

    #[test]
    fn render_png_writes_file() {
        if skip_if_no_cuda() {
            return;
        }
        let scene = demo_scene().expect("scene");
        let out = temp_png("cga_gpu_render_png_test.png");
        let render = render_png(64, 48, &scene, &out).expect("render png");
        assert_eq!(render.width, 64);
        let decoded = image::load_image(&out).expect("decode");
        assert_eq!(decoded.width, 64);
        assert_eq!(decoded.height, 48);
        let _ = std::fs::remove_file(&out);
    }

    #[test]
    fn benchmark_smoke_no_instant() {
        // Deterministic CPU-only smoke "benchmark" without std::time::Instant.
        let scene = demo_scene().expect("scene");
        let mut checksum: u64 = 0;
        for i in 0..3u32 {
            let w = 32 + i * 8;
            let h = 24 + i * 6;
            let rgba = render_rgba8_cpu_reference(w, h, &scene).expect("cpu");
            for (idx, b) in rgba.iter().enumerate() {
                checksum = checksum
                    .wrapping_add(u64::from(*b).wrapping_mul((idx as u64) + 1 + u64::from(i)));
            }
        }
        assert!(checksum > 0);
    }
}
