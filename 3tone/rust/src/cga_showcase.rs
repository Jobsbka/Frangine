#![allow(clippy::all, clippy::pedantic)]

use std::error::Error;
use std::f32::consts::PI;
use std::fmt;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::cga;
use crate::ga::Cga3d;
use crate::image;
use crate::platform_cuda::{
    self, CudaArg, CudaBuffer, CudaContext, CudaError, CudaEvent, CudaFunction, CudaModule,
};

pub const MAX_DIMENSION: u32 = 4096;
pub const MAX_PIXELS: usize = 16_777_216;
pub const MAX_SPHERES: usize = 1024;
pub const MIN_SPHERES: usize = 1;
pub const DEFAULT_SPHERES: usize = 320;
pub const MAX_FRAMES: u32 = 10_000;
pub const BLOCK_SIZE: u32 = 256;
const SPHERE_STRIDE_F32: usize = 16;
const MIN_RADIUS: f32 = 0.015;
const DEDUPE_EPS: f32 = 1e-3;

#[derive(Clone, Debug, PartialEq)]
pub enum CgaShowcaseError {
    NotAvailable(String),
    Cuda(String),
    InvalidInput(String),
    Limit(String),
    Image(String),
    Cga(String),
    Io(String),
}

impl fmt::Display for CgaShowcaseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotAvailable(msg) => write!(f, "CUDA недоступна для CGA-витрины: {msg}"),
            Self::Cuda(msg) => write!(f, "ошибка CUDA в CGA-витрине: {msg}"),
            Self::InvalidInput(msg) => write!(f, "некорректные данные CGA-витрины: {msg}"),
            Self::Limit(msg) => write!(f, "превышен лимит CGA-витрины: {msg}"),
            Self::Image(msg) => write!(f, "ошибка изображения CGA-витрины: {msg}"),
            Self::Cga(msg) => write!(f, "ошибка CGA-геометрии в витрине: {msg}"),
            Self::Io(msg) => write!(f, "ошибка ввода-вывода CGA-витрины: {msg}"),
        }
    }
}

impl Error for CgaShowcaseError {}

impl From<CudaError> for CgaShowcaseError {
    fn from(value: CudaError) -> Self {
        match value {
            CudaError::NotAvailable(msg) => Self::NotAvailable(msg),
            other => Self::Cuda(other.to_string()),
        }
    }
}

impl From<cga::CgaError> for CgaShowcaseError {
    fn from(value: cga::CgaError) -> Self {
        Self::Cga(value.to_string())
    }
}

impl From<image::ImageError> for CgaShowcaseError {
    fn from(value: image::ImageError) -> Self {
        Self::Image(value.to_string())
    }
}

impl From<std::io::Error> for CgaShowcaseError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value.to_string())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShowcaseSphere {
    pub center: [f32; 3],
    pub radius: f32,
    pub color: [f32; 3],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub origin: [f32; 3],
    pub target: [f32; 3],
    pub up: [f32; 3],
    pub vfov_degrees: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ShowcaseConfig {
    pub width: u32,
    pub height: u32,
    pub sphere_count: usize,
    pub frame_index: u32,
    pub frame_count: u32,
    pub camera: Camera,
    pub background: [f32; 3],
    pub light_dir: [f32; 3],
}

impl Default for ShowcaseConfig {
    fn default() -> Self {
        Self {
            width: 1920,
            height: 1080,
            sphere_count: DEFAULT_SPHERES,
            frame_index: 0,
            frame_count: 1,
            camera: Camera {
                origin: [0.0, 0.85, 4.6],
                target: [0.0, -0.05, 0.0],
                up: [0.0, 1.0, 0.0],
                vfov_degrees: 42.0,
            },
            background: [0.03, 0.05, 0.09],
            light_dir: [-0.45, -1.0, -0.35],
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ShowcaseReport {
    pub width: u32,
    pub height: u32,
    pub pixels: usize,
    pub sphere_count: usize,
    pub gpu_kernel_ms: f32,
    pub gpu_total_ms: f32,
    pub wall_ms: f32,
    pub mpix_per_sec: f64,
    pub rays_per_sec: f64,
    pub sphere_tests_per_sec: f64,
    pub buffer_bytes: usize,
    pub device_name: String,
    pub driver_version: i32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FrameRecord {
    pub frame_index: u32,
    pub path: PathBuf,
    pub report: ShowcaseReport,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AnimationSummary {
    pub frames: usize,
    pub width: u32,
    pub height: u32,
    pub spheres: usize,
    pub total_wall_ms: f64,
    pub avg_kernel_ms: f64,
    pub min_kernel_ms: f64,
    pub max_kernel_ms: f64,
    pub fps_equivalent: f64,
    pub pixels: usize,
    pub sphere_tests_per_sec_avg: f64,
}

fn ensure_finite(name: &str, value: f32) -> Result<(), CgaShowcaseError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(CgaShowcaseError::InvalidInput(format!(
            "параметр {name} должен быть конечным числом"
        )))
    }
}

fn ensure_finite3(name: &str, v: [f32; 3]) -> Result<(), CgaShowcaseError> {
    ensure_finite(&format!("{name}.x"), v[0])?;
    ensure_finite(&format!("{name}.y"), v[1])?;
    ensure_finite(&format!("{name}.z"), v[2])
}

fn vec3_len(v: [f32; 3]) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn vec3_norm(v: [f32; 3]) -> Result<[f32; 3], CgaShowcaseError> {
    let n = vec3_len(v);
    if !n.is_finite() || n <= 1e-8 {
        return Err(CgaShowcaseError::InvalidInput(
            "вектор не должен быть нулевым".to_owned(),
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

pub fn validate_config(config: &ShowcaseConfig) -> Result<usize, CgaShowcaseError> {
    if config.width == 0 || config.height == 0 {
        return Err(CgaShowcaseError::InvalidInput(
            "ширина и высота должны быть > 0".to_owned(),
        ));
    }
    if config.width > MAX_DIMENSION || config.height > MAX_DIMENSION {
        return Err(CgaShowcaseError::Limit(format!(
            "размер {}x{} превышает лимит {MAX_DIMENSION}",
            config.width, config.height
        )));
    }
    let pixels = (config.width as usize)
        .checked_mul(config.height as usize)
        .ok_or_else(|| CgaShowcaseError::Limit("переполнение количества пикселей".to_owned()))?;
    if pixels > MAX_PIXELS {
        return Err(CgaShowcaseError::Limit(format!(
            "количество пикселей {pixels} превышает лимит {MAX_PIXELS}"
        )));
    }
    if config.sphere_count < MIN_SPHERES || config.sphere_count > MAX_SPHERES {
        return Err(CgaShowcaseError::Limit(format!(
            "количество сфер {} вне диапазона [{MIN_SPHERES}, {MAX_SPHERES}]",
            config.sphere_count
        )));
    }
    if config.frame_count == 0 || config.frame_count > MAX_FRAMES {
        return Err(CgaShowcaseError::Limit(format!(
            "количество кадров {} вне диапазона [1, {MAX_FRAMES}]",
            config.frame_count
        )));
    }
    if config.frame_index >= config.frame_count {
        return Err(CgaShowcaseError::InvalidInput(format!(
            "индекс кадра {} вне диапазона [0, {})",
            config.frame_index, config.frame_count
        )));
    }
    ensure_finite3("camera.origin", config.camera.origin)?;
    ensure_finite3("camera.target", config.camera.target)?;
    ensure_finite3("camera.up", config.camera.up)?;
    ensure_finite("camera.vfov_degrees", config.camera.vfov_degrees)?;
    if config.camera.vfov_degrees <= 1.0 || config.camera.vfov_degrees >= 179.0 {
        return Err(CgaShowcaseError::InvalidInput(
            "camera.vfov_degrees должен быть в диапазоне (1, 179)".to_owned(),
        ));
    }
    let forward = vec3_sub(config.camera.target, config.camera.origin);
    let up = vec3_norm(config.camera.up)?;
    let fwd = vec3_norm(forward)?;
    let right = vec3_cross(fwd, up);
    if vec3_len(right) <= 1e-6 {
        return Err(CgaShowcaseError::InvalidInput(
            "camera.up не должен быть коллинеарен направлению взгляда".to_owned(),
        ));
    }
    ensure_finite3("background", config.background)?;
    ensure_finite3("light_dir", config.light_dir)?;
    for (name, v) in [
        ("background.r", config.background[0]),
        ("background.g", config.background[1]),
        ("background.b", config.background[2]),
    ] {
        if !(0.0..=1.0).contains(&v) {
            return Err(CgaShowcaseError::InvalidInput(format!(
                "параметр {name} вне диапазона [0, 1]"
            )));
        }
    }
    if vec3_len(config.light_dir) <= 1e-8 {
        return Err(CgaShowcaseError::InvalidInput(
            "light_dir не должен быть нулевым".to_owned(),
        ));
    }
    Ok(pixels)
}

fn dedupe_key(center: [f32; 3], radius: f32) -> (i32, i32, i32, i32) {
    let scale = 1.0 / DEDUPE_EPS;
    (
        (center[0] * scale).round() as i32,
        (center[1] * scale).round() as i32,
        (center[2] * scale).round() as i32,
        (radius * scale).round() as i32,
    )
}

const MAX_SPHERE_RADIUS: f32 = 0.26;
const CLUSTER_RADIUS: f32 = 1.85;

fn is_valid_sphere(center: [f32; 3], radius: f32) -> bool {
    center[0].is_finite()
        && center[1].is_finite()
        && center[2].is_finite()
        && radius.is_finite()
        && radius > MIN_RADIUS
        && radius <= MAX_SPHERE_RADIUS
        && center[0].abs() < 10.0
        && center[1].abs() < 10.0
        && center[2].abs() < 10.0
}

fn fract(x: f32) -> f32 {
    x - x.floor()
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> [f32; 3] {
    let h6 = fract(h) * 6.0;
    let i = h6.floor();
    let f = h6 - i;
    let p = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));
    match (i as i32).rem_euclid(6) {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

fn color_for_sphere(center: [f32; 3], radius: f32, depth: u32) -> [f32; 3] {
    // Saturated palette driven by conformal depth/size/position so neighbouring
    // spheres of the packing read as distinct glossy spheres.
    let hue = fract(
        0.52 + (depth as f32) * 0.173
            + (radius / MAX_SPHERE_RADIUS) * 0.41
            + center[0] * 0.09
            + center[2] * 0.13,
    );
    let sat = (0.72 + 0.24 * fract(center[1] * 0.7 + 0.5)).clamp(0.0, 0.96);
    let val = (0.86 + 0.14 * (1.0 - radius / MAX_SPHERE_RADIUS)).clamp(0.0, 1.0);
    hsv_to_rgb(hue, sat, val)
}

fn push_sphere(
    out: &mut Vec<ShowcaseSphere>,
    seen: &mut std::collections::BTreeSet<(i32, i32, i32, i32)>,
    center: [f32; 3],
    radius: f32,
    depth: u32,
    limit: usize,
) -> bool {
    if out.len() >= limit {
        return false;
    }
    if !is_valid_sphere(center, radius) {
        return false;
    }
    // Keep the packing inside a bounded cluster so the camera stays outside
    // and the whole composition fits the frame; huge inverted spheres that
    // would enclose the camera are rejected here.
    let dist = vec3_len(center);
    if dist + radius > CLUSTER_RADIUS {
        return false;
    }
    let key = dedupe_key(center, radius);
    if !seen.insert(key) {
        return false;
    }
    out.push(ShowcaseSphere {
        center,
        radius,
        color: color_for_sphere(center, radius, depth),
    });
    true
}

fn animation_phase(frame_index: u32, frame_count: u32) -> f32 {
    if frame_count <= 1 {
        0.0
    } else {
        (frame_index as f32) / (frame_count as f32) * 2.0 * PI
    }
}

fn build_anim_versor(phase: f32) -> Result<Cga3d, CgaShowcaseError> {
    // Conformal animation versors (CGA): dilator "breathing" + slow rotation + vertical lift.
    let breath = 0.92 + 0.10 * phase.sin();
    let dil = cga::dilator(breath)?;
    let rot = cga::rotator([0.0, 1.0, 0.0], phase * 0.7)?;
    let lift = cga::translator(0.0, 0.08 * (phase * 1.3).sin(), 0.0)?;
    Ok(cga::compose_versor(
        &cga::compose_versor(&lift, &rot)?,
        &dil,
    )?)
}

/// Builds a CGA sphere at `center` with `radius` via conformal versors:
/// unit sphere -> dilator (scale) -> translator (place).
fn place_sphere_via_versors(center: [f32; 3], radius: f32) -> Result<Cga3d, CgaShowcaseError> {
    let unit = cga::sphere([0.0, 0.0, 0.0], 1.0)?;
    let dil = cga::dilator(radius)?;
    let shift = cga::translator(center[0], center[1], center[2])?;
    let pose = cga::compose_versor(&shift, &dil)?;
    Ok(cga::transform_sphere(&pose, &unit)?)
}

/// Generates a deterministic conformal CGA sphere bloom.
///
/// The scene is built from CGA sphere primitives: every sphere starts as the
/// unit CGA sphere, is scaled/translated by CGA versors (`dilator` /
/// `translator`, `compose_versor`) and mapped through `transform_sphere`.
/// The animation versor (dilator breathing + rotator + lift) is then applied
/// conformally to the spheres of the Fibonacci shells, so spheres stay spheres
/// and the whole sculpture moves as one conformal transformation. The GPU
/// kernel receives only the resulting Cl(4,1,0) coefficients `e1..e5`.
pub fn generate_packing(
    max_spheres: usize,
    frame_index: u32,
    frame_count: u32,
) -> Result<Vec<ShowcaseSphere>, CgaShowcaseError> {
    if !(MIN_SPHERES..=MAX_SPHERES).contains(&max_spheres) {
        return Err(CgaShowcaseError::Limit(format!(
            "слишком много сфер: {max_spheres} (допустимо [{MIN_SPHERES}, {MAX_SPHERES}])"
        )));
    }
    if frame_count == 0 || frame_count > MAX_FRAMES || frame_index >= frame_count {
        return Err(CgaShowcaseError::InvalidInput(
            "некорректный номер кадра анимации".to_owned(),
        ));
    }

    let phase = animation_phase(frame_index, frame_count);
    let anim = build_anim_versor(phase)?;
    let mut out: Vec<ShowcaseSphere> = Vec::with_capacity(max_spheres);
    let mut seen: std::collections::BTreeSet<(i32, i32, i32, i32)> =
        std::collections::BTreeSet::new();

    let inner_count = max_spheres / 4;
    let outer_count = max_spheres - inner_count;
    let shells: [(f32, usize, f32, f32); 2] = [
        (1.42, outer_count, 0.060, 0.150),
        (0.72, inner_count, 0.035, 0.105),
    ];
    let golden_angle = 2.399_963_1_f32;
    let mut index: usize = 0;
    for (shell_idx, (shell_r, count, r_min, r_max)) in shells.iter().enumerate() {
        if *count == 0 {
            continue;
        }
        for i in 0..*count {
            let y = 1.0 - 2.0 * (i as f32 + 0.5) / (*count as f32);
            let ring = (1.0 - y * y).max(0.0).sqrt();
            let theta = (i as f32) * golden_angle;
            let mut center = [
                ring * theta.cos() * *shell_r,
                y * *shell_r,
                ring * theta.sin() * *shell_r,
            ];
            if shell_idx == 1 {
                let a = 0.6_f32;
                center = [
                    center[0] * a.cos() - center[2] * a.sin(),
                    center[1],
                    center[0] * a.sin() + center[2] * a.cos(),
                ];
            }
            let mix = ((i as f32) * 0.618_034 + (shell_idx as f32) * 0.31).sin() * 0.5 + 0.5;
            let radius = r_min + (r_max - r_min) * mix;
            let sphere_mv = place_sphere_via_versors(center, radius)?;
            let animated = cga::transform_sphere(&anim, &sphere_mv)?;
            let info = cga::extract_sphere(&animated)?;
            let depth = (index as u32) + (shell_idx as u32) * 37;
            if push_sphere(
                &mut out,
                &mut seen,
                info.center,
                info.radius,
                depth,
                max_spheres,
            ) {
                index += 1;
            }
        }
    }

    if out.is_empty() {
        return Err(CgaShowcaseError::Cga(
            "не удалось построить CGA-сферы витрины".to_owned(),
        ));
    }
    Ok(out)
}

fn pack_spheres(spheres: &[ShowcaseSphere]) -> Result<Vec<f32>, CgaShowcaseError> {
    if spheres.is_empty() {
        return Err(CgaShowcaseError::InvalidInput(
            "сцена должна содержать хотя бы одну сферу".to_owned(),
        ));
    }
    if spheres.len() > MAX_SPHERES {
        return Err(CgaShowcaseError::Limit(format!(
            "слишком много сфер: {} (лимит {MAX_SPHERES})",
            spheres.len()
        )));
    }
    let mut out = Vec::with_capacity(spheres.len() * SPHERE_STRIDE_F32);
    for (idx, s) in spheres.iter().enumerate() {
        ensure_finite3(&format!("sphere[{idx}].center"), s.center)?;
        ensure_finite(&format!("sphere[{idx}].radius"), s.radius)?;
        ensure_finite3(&format!("sphere[{idx}].color"), s.color)?;
        if s.radius <= 0.0 || !s.radius.is_finite() {
            return Err(CgaShowcaseError::InvalidInput(format!(
                "сфера #{idx} имеет некорректный радиус"
            )));
        }
        let mv = cga::sphere(s.center, s.radius)?;
        let e1 = mv
            .coeff(1)
            .map_err(|e| CgaShowcaseError::Cga(e.to_string()))?;
        let e2 = mv
            .coeff(2)
            .map_err(|e| CgaShowcaseError::Cga(e.to_string()))?;
        let e3 = mv
            .coeff(4)
            .map_err(|e| CgaShowcaseError::Cga(e.to_string()))?;
        let e4 = mv
            .coeff(8)
            .map_err(|e| CgaShowcaseError::Cga(e.to_string()))?;
        let e5 = mv
            .coeff(16)
            .map_err(|e| CgaShowcaseError::Cga(e.to_string()))?;
        out.extend_from_slice(&[
            e1,
            e2,
            e3,
            e4,
            e5,
            s.color[0].clamp(0.0, 1.0),
            s.color[1].clamp(0.0, 1.0),
            s.color[2].clamp(0.0, 1.0),
            0.08,
            0.78,
            0.28,
            42.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ]);
    }
    Ok(out)
}

type CameraBasis = ([f32; 3], [f32; 3], [f32; 3]);

fn build_camera_basis(config: &ShowcaseConfig) -> Result<CameraBasis, CgaShowcaseError> {
    let forward = vec3_norm(vec3_sub(config.camera.target, config.camera.origin))?;
    let right = vec3_norm(vec3_cross(forward, vec3_norm(config.camera.up)?))?;
    let up = vec3_norm(vec3_cross(right, forward))?;
    let aspect = (config.width as f32) / (config.height as f32);
    let tan_half = (config.camera.vfov_degrees.to_radians() * 0.5).tan();
    if !tan_half.is_finite() || tan_half <= 0.0 {
        return Err(CgaShowcaseError::InvalidInput(
            "некорректный тангенс угла обзора камеры".to_owned(),
        ));
    }
    Ok((
        forward,
        vec3_scale(right, tan_half * aspect),
        vec3_scale(up, tan_half),
    ))
}

fn shade(normal: [f32; 3], ray_dir: [f32; 3], light_dir: [f32; 3], color: [f32; 3]) -> [f32; 3] {
    let l = vec3_norm(light_dir).unwrap_or([0.0, -1.0, 0.0]);
    let to_light = [-l[0], -l[1], -l[2]];
    let ndl = vec3_dot(normal, to_light).max(0.0);
    let view = vec3_norm([-ray_dir[0], -ray_dir[1], -ray_dir[2]]).unwrap_or([0.0, 0.0, 1.0]);
    let half = vec3_norm(vec3_add(to_light, view)).unwrap_or(view);
    let ndh = vec3_dot(normal, half).max(0.0);
    let spec = ndh.powf(42.0);
    let ambient = 0.14;
    let diffuse = 0.82 * ndl;
    let specular = 0.32 * spec;
    [
        (color[0] * (ambient + diffuse) + specular).clamp(0.0, 1.0),
        (color[1] * (ambient + diffuse) + specular).clamp(0.0, 1.0),
        (color[2] * (ambient + diffuse) + specular).clamp(0.0, 1.0),
    ]
}

fn background_color(config: &ShowcaseConfig, py: u32) -> [f32; 3] {
    let gy = (py as f32) / (config.height as f32).max(1.0);
    [
        (config.background[0] * (1.0 - gy) + 0.12 * gy).clamp(0.0, 1.0),
        (config.background[1] * (1.0 - gy) + 0.16 * gy).clamp(0.0, 1.0),
        (config.background[2] * (1.0 - gy) + 0.24 * gy).clamp(0.0, 1.0),
    ]
}

fn put_rgb(out: &mut [u8], idx: usize, rgb: [f32; 3]) {
    out[idx] = (rgb[0] * 255.0).round().clamp(0.0, 255.0) as u8;
    out[idx + 1] = (rgb[1] * 255.0).round().clamp(0.0, 255.0) as u8;
    out[idx + 2] = (rgb[2] * 255.0).round().clamp(0.0, 255.0) as u8;
    out[idx + 3] = 255;
}

fn cpu_extract_spheres(
    spheres: &[ShowcaseSphere],
) -> Result<Vec<([f32; 3], f32, [f32; 3])>, CgaShowcaseError> {
    let mut extracted = Vec::with_capacity(spheres.len());
    for s in spheres {
        let mv = cga::sphere(s.center, s.radius)?;
        let info = cga::extract_sphere(&mv)?;
        extracted.push((info.center, info.radius, s.color));
    }
    Ok(extracted)
}

pub fn render_rgba8_cpu_reference(
    config: &ShowcaseConfig,
    spheres: &[ShowcaseSphere],
) -> Result<Vec<u8>, CgaShowcaseError> {
    let pixels = validate_config(config)?;
    if spheres.is_empty() {
        return Err(CgaShowcaseError::InvalidInput(
            "нет сфер для CPU-рендера".to_owned(),
        ));
    }
    let (forward, right_scaled, up_scaled) = build_camera_basis(config)?;
    let light = vec3_norm(config.light_dir)?;
    let extracted = cpu_extract_spheres(spheres)?;

    let mut out = vec![0u8; pixels * 4];
    for py in 0..config.height {
        for px in 0..config.width {
            let u = ((px as f32 + 0.5) / config.width as f32) * 2.0 - 1.0;
            let v = 1.0 - ((py as f32 + 0.5) / config.height as f32) * 2.0;
            let dir = vec3_norm(vec3_add(
                forward,
                vec3_add(vec3_scale(right_scaled, u), vec3_scale(up_scaled, v)),
            ))?;
            let mut best_t = f32::INFINITY;
            let mut hit_n = [0.0f32; 3];
            let mut hit_color = config.background;
            let mut hit = false;
            for (center, radius, color) in &extracted {
                let oc = vec3_sub(config.camera.origin, *center);
                let b = vec3_dot(oc, dir);
                let cterm = vec3_dot(oc, oc) - radius * radius;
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
                let p = vec3_add(config.camera.origin, vec3_scale(dir, t));
                hit_n = vec3_norm(vec3_sub(p, *center))?;
                hit_color = *color;
                hit = true;
            }

            // Floor plane y = -1.2, bounded disc so the far field fades to sky.
            let floor_y = -1.2f32;
            let idx = ((py * config.width + px) * 4) as usize;
            if dir[1].abs() > 1e-6 {
                let t_floor = (floor_y - config.camera.origin[1]) / dir[1];
                if t_floor >= 1e-4 && t_floor < best_t {
                    let p = vec3_add(config.camera.origin, vec3_scale(dir, t_floor));
                    if p[0] * p[0] + p[2] * p[2] > 196.0 {
                        put_rgb(&mut out, idx, background_color(config, py));
                        continue;
                    }
                    let checker = ((p[0] * 0.28).floor() as i32 + (p[2] * 0.28).floor() as i32) & 1;
                    let base = if checker == 0 {
                        [0.16, 0.18, 0.24]
                    } else {
                        [0.09, 0.10, 0.15]
                    };
                    let n = if dir[1] < 0.0 {
                        [0.0, 1.0, 0.0]
                    } else {
                        [0.0, -1.0, 0.0]
                    };
                    put_rgb(&mut out, idx, shade(n, dir, light, base));
                    continue;
                }
            }

            if hit {
                put_rgb(&mut out, idx, shade(hit_n, dir, light, hit_color));
            } else {
                put_rgb(&mut out, idx, background_color(config, py));
            }
        }
    }
    Ok(out)
}

fn ptx_write_header(ptx: &mut String) {
    // PTX 8.0 / sm_80, one thread per pixel. Brute-force sphere intersection from CGA coeffs.
    // Sphere buffer layout per sphere (16 f32): e1,e2,e3,e4,e5,r,g,b,ambient,diffuse,specular,shininess,pad,pad,pad,pad
    // Cam buffer (16 f32): ox,oy,oz,fx,fy,fz,rx,ry,rz,ux,uy,uz,width,height,lightx,lighty
    // Scene buffer (16 f32): lightz,bg_r,bg_g,bg_b,sphere_count,floor_y,_,_,...
    ptx.push_str(".version 8.0\n");
    ptx.push_str(".target sm_80\n");
    ptx.push_str(".address_size 64\n\n");
    ptx.push_str(".visible .entry render_cga_showcase(\n");
    ptx.push_str("    .param .u64 cam_ptr,\n");
    ptx.push_str("    .param .u64 scene_ptr,\n");
    ptx.push_str("    .param .u64 spheres_ptr,\n");
    ptx.push_str("    .param .u64 out_ptr,\n");
    ptx.push_str("    .param .u32 n_pixels\n");
    ptx.push_str(")\n{\n");
    ptx.push_str("    .reg .pred %p<16>;\n");
    ptx.push_str("    .reg .u32 %r<40>;\n");
    ptx.push_str("    .reg .u64 %rd<32>;\n");
    ptx.push_str("    .reg .f32 %f<140>;\n\n");
    ptx.push_str("    ld.param.u64 %rd1, [cam_ptr];\n");
    ptx.push_str("    ld.param.u64 %rd2, [scene_ptr];\n");
    ptx.push_str("    ld.param.u64 %rd3, [spheres_ptr];\n");
    ptx.push_str("    ld.param.u64 %rd4, [out_ptr];\n");
    ptx.push_str("    ld.param.u32 %r1, [n_pixels];\n");
    ptx.push_str("    mov.u32 %r2, %ctaid.x;\n");
    ptx.push_str("    mov.u32 %r3, %ntid.x;\n");
    ptx.push_str("    mov.u32 %r4, %tid.x;\n");
    ptx.push_str("    mad.lo.s32 %r5, %r2, %r3, %r4;\n");
    ptx.push_str("    setp.ge.u32 %p0, %r5, %r1;\n");
    ptx.push_str("    @%p0 bra DONE;\n");
}

fn ptx_write_setup(ptx: &mut String) {
    // load cam
    ptx.push_str("    ld.global.f32 %f1, [%rd1+0];\n"); // ox
    ptx.push_str("    ld.global.f32 %f2, [%rd1+4];\n"); // oy
    ptx.push_str("    ld.global.f32 %f3, [%rd1+8];\n"); // oz
    ptx.push_str("    ld.global.f32 %f4, [%rd1+12];\n"); // fx
    ptx.push_str("    ld.global.f32 %f5, [%rd1+16];\n"); // fy
    ptx.push_str("    ld.global.f32 %f6, [%rd1+20];\n"); // fz
    ptx.push_str("    ld.global.f32 %f7, [%rd1+24];\n"); // rx
    ptx.push_str("    ld.global.f32 %f8, [%rd1+28];\n"); // ry
    ptx.push_str("    ld.global.f32 %f9, [%rd1+32];\n"); // rz
    ptx.push_str("    ld.global.f32 %f10, [%rd1+36];\n"); // ux
    ptx.push_str("    ld.global.f32 %f11, [%rd1+40];\n"); // uy
    ptx.push_str("    ld.global.f32 %f12, [%rd1+44];\n"); // uz
    ptx.push_str("    ld.global.f32 %f13, [%rd1+48];\n"); // width
    ptx.push_str("    ld.global.f32 %f14, [%rd1+52];\n"); // height
    ptx.push_str("    ld.global.f32 %f15, [%rd1+56];\n"); // lightx
    ptx.push_str("    ld.global.f32 %f16, [%rd1+60];\n"); // lighty
    ptx.push_str("    ld.global.f32 %f17, [%rd2+0];\n"); // lightz
    ptx.push_str("    ld.global.f32 %f18, [%rd2+4];\n"); // bg.r
    ptx.push_str("    ld.global.f32 %f19, [%rd2+8];\n"); // bg.g
    ptx.push_str("    ld.global.f32 %f20, [%rd2+12];\n"); // bg.b
    ptx.push_str("    ld.global.f32 %f21, [%rd2+16];\n"); // sphere_count
    ptx.push_str("    ld.global.f32 %f22, [%rd2+20];\n"); // floor_y

    // pixel coords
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

    // dir = normalize(forward + right*u + up*v)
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

    // best_t = +inf, hit kind 0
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

fn ptx_write_intersect(ptx: &mut String) {
    // sphere loop
    ptx.push_str("SPHERE_LOOP:\n");
    ptx.push_str("    setp.ge.u32 %p1, %r13, %r12;\n");
    ptx.push_str("    @%p1 bra SPHERE_LOOP_END;\n");
    ptx.push_str("    mul.lo.u32 %r14, %r13, 64;\n"); // 16*f32 = 64 bytes
    ptx.push_str("    cvt.u64.u32 %rd6, %r14;\n");
    ptx.push_str("    add.u64 %rd7, %rd3, %rd6;\n");
    ptx.push_str("    ld.global.f32 %f40, [%rd7+0];\n"); // e1
    ptx.push_str("    ld.global.f32 %f41, [%rd7+4];\n"); // e2
    ptx.push_str("    ld.global.f32 %f42, [%rd7+8];\n"); // e3
    ptx.push_str("    ld.global.f32 %f43, [%rd7+12];\n"); // e4
    ptx.push_str("    ld.global.f32 %f44, [%rd7+16];\n"); // e5
                                                          // alpha = e4-e5; inv = -1/alpha
    ptx.push_str("    sub.f32 %f45, %f43, %f44;\n");
    ptx.push_str("    abs.f32 %f46, %f45;\n");
    ptx.push_str("    setp.lt.f32 %p2, %f46, 0f358637BD;\n"); // 1e-6
    ptx.push_str("    @%p2 bra SPHERE_NEXT;\n");
    ptx.push_str("    neg.f32 %f47, %f45;\n");
    ptx.push_str("    rcp.rn.f32 %f47, %f47;\n"); // inv
    ptx.push_str("    mul.f32 %f48, %f40, %f47;\n"); // cx
    ptx.push_str("    mul.f32 %f49, %f41, %f47;\n"); // cy
    ptx.push_str("    mul.f32 %f50, %f42, %f47;\n"); // cz
                                                     // r2 = (e1^2+e2^2+e3^2+e4^2-e5^2)*inv^2
    ptx.push_str("    mul.f32 %f51, %f40, %f40;\n");
    ptx.push_str("    fma.rn.f32 %f51, %f41, %f41, %f51;\n");
    ptx.push_str("    fma.rn.f32 %f51, %f42, %f42, %f51;\n");
    ptx.push_str("    fma.rn.f32 %f51, %f43, %f43, %f51;\n");
    ptx.push_str("    mul.f32 %f52, %f44, %f44;\n");
    ptx.push_str("    sub.f32 %f51, %f51, %f52;\n");
    ptx.push_str("    mul.f32 %f52, %f47, %f47;\n");
    ptx.push_str("    mul.f32 %f51, %f51, %f52;\n");
    ptx.push_str("    setp.lt.f32 %p3, %f51, 0f00000000;\n");
    ptx.push_str("    @%p3 bra SPHERE_NEXT;\n");
    // oc = origin - center
    ptx.push_str("    sub.f32 %f53, %f1, %f48;\n");
    ptx.push_str("    sub.f32 %f54, %f2, %f49;\n");
    ptx.push_str("    sub.f32 %f55, %f3, %f50;\n");
    ptx.push_str("    mul.f32 %f56, %f53, %f25;\n");
    ptx.push_str("    fma.rn.f32 %f56, %f54, %f26, %f56;\n");
    ptx.push_str("    fma.rn.f32 %f56, %f55, %f27, %f56;\n"); // b
    ptx.push_str("    mul.f32 %f57, %f53, %f53;\n");
    ptx.push_str("    fma.rn.f32 %f57, %f54, %f54, %f57;\n");
    ptx.push_str("    fma.rn.f32 %f57, %f55, %f55, %f57;\n");
    ptx.push_str("    sub.f32 %f57, %f57, %f51;\n"); // cterm
    ptx.push_str("    mul.f32 %f58, %f56, %f56;\n");
    ptx.push_str("    sub.f32 %f58, %f58, %f57;\n"); // disc
    ptx.push_str("    setp.lt.f32 %p4, %f58, 0f00000000;\n");
    ptx.push_str("    @%p4 bra SPHERE_NEXT;\n");
    ptx.push_str("    sqrt.rn.f32 %f58, %f58;\n");
    ptx.push_str("    neg.f32 %f59, %f56;\n");
    ptx.push_str("    sub.f32 %f60, %f59, %f58;\n"); // t0
    ptx.push_str("    setp.lt.f32 %p5, %f60, 0f38D1B717;\n"); // 1e-4
    ptx.push_str("    @%p5 bra SPHERE_TRY_FAR;\n");
    ptx.push_str("    bra SPHERE_HIT_TEST;\n");
    ptx.push_str("SPHERE_TRY_FAR:\n");
    ptx.push_str("    add.f32 %f60, %f59, %f58;\n");
    ptx.push_str("    setp.lt.f32 %p6, %f60, 0f38D1B717;\n");
    ptx.push_str("    @%p6 bra SPHERE_NEXT;\n");
    ptx.push_str("SPHERE_HIT_TEST:\n");
    ptx.push_str("    setp.ge.f32 %p7, %f60, %f30;\n");
    ptx.push_str("    @%p7 bra SPHERE_NEXT;\n");
    // hit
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
    ptx.push_str("SPHERE_LOOP_END:\n");

    // floor plane y = floor_y (normal 0,1,0)
    ptx.push_str("    abs.f32 %f70, %f26;\n");
    ptx.push_str("    setp.lt.f32 %p8, %f70, 0f358637BD;\n");
    ptx.push_str("    @%p8 bra PLANE_END;\n");
    ptx.push_str("    sub.f32 %f71, %f22, %f2;\n"); // floor_y - oy
    ptx.push_str("    div.rn.f32 %f71, %f71, %f26;\n"); // t
    ptx.push_str("    setp.lt.f32 %p9, %f71, 0f38D1B717;\n");
    ptx.push_str("    @%p9 bra PLANE_END;\n");
    ptx.push_str("    setp.ge.f32 %p10, %f71, %f30;\n");
    ptx.push_str("    @%p10 bra PLANE_END;\n");
    ptx.push_str("    fma.rn.f32 %f34, %f25, %f71, %f1;\n");
    ptx.push_str("    fma.rn.f32 %f35, %f26, %f71, %f2;\n");
    ptx.push_str("    fma.rn.f32 %f36, %f27, %f71, %f3;\n");
    // Bounded floor disc (radius 14) so the far field falls back to sky.
    ptx.push_str("    mul.f32 %f72, %f34, %f34;\n");
    ptx.push_str("    fma.rn.f32 %f72, %f36, %f36, %f72;\n");
    ptx.push_str("    setp.gt.f32 %p10, %f72, 0f43440000;\n");
    ptx.push_str("    @%p10 bra PLANE_END;\n");
    ptx.push_str("    mov.f32 %f30, %f71;\n");
    ptx.push_str("    mov.u32 %r10, 2;\n");
    ptx.push_str("    mov.f32 %f31, 0f00000000;\n");
    ptx.push_str("    mov.f32 %f32, 0f3F800000;\n");
    ptx.push_str("    mov.f32 %f33, 0f00000000;\n");
    ptx.push_str("    setp.lt.f32 %p11, %f26, 0f00000000;\n");
    ptx.push_str("    @%p11 bra PLANE_END;\n");
    ptx.push_str("    mov.f32 %f32, 0fBF800000;\n");
    ptx.push_str("PLANE_END:\n");
}

fn ptx_write_background(ptx: &mut String) {
    // default background gradient
    ptx.push_str("    mov.f32 %f80, %f18;\n");
    ptx.push_str("    mov.f32 %f81, %f19;\n");
    ptx.push_str("    mov.f32 %f82, %f20;\n");
    ptx.push_str("    mov.f32 %f83, 0f3F800000;\n");
    // gradient by py: gy = (1 - v) / 2, where v is the NDC y coordinate.
    ptx.push_str("    neg.f32 %f72, %f24;\n");
    ptx.push_str("    add.f32 %f72, %f72, 0f3F800000;\n");
    ptx.push_str("    mul.f32 %f72, %f72, 0f3F000000;\n");
    ptx.push_str("    sub.f32 %f73, 0f3F800000, %f72;\n");
    ptx.push_str("    mul.f32 %f80, %f18, %f73;\n");
    ptx.push_str("    mul.f32 %f81, %f19, %f73;\n");
    ptx.push_str("    mul.f32 %f82, %f20, %f73;\n");
    ptx.push_str("    fma.rn.f32 %f80, %f72, 0f3DF5C28F, %f80;\n"); // 0.12
    ptx.push_str("    fma.rn.f32 %f81, %f72, 0f3E23D70A, %f81;\n"); // 0.16
    ptx.push_str("    fma.rn.f32 %f82, %f72, 0f3E75C28F, %f82;\n"); // 0.24

    ptx.push_str("    setp.eq.u32 %p12, %r10, 0;\n");
    ptx.push_str("    @%p12 bra WRITE_OUT;\n");
}

fn ptx_write_shade_and_store(ptx: &mut String) {
    // material
    ptx.push_str("    mov.f32 %f84, 0f3F19999A;\n"); // default 0.6
    ptx.push_str("    mov.f32 %f85, 0f3F19999A;\n");
    ptx.push_str("    mov.f32 %f86, 0f3F19999A;\n");
    ptx.push_str("    setp.eq.u32 %p13, %r10, 2;\n");
    ptx.push_str("    @%p13 bra FLOOR_MAT;\n");
    // sphere mat
    ptx.push_str("    mul.lo.u32 %r15, %r11, 64;\n");
    ptx.push_str("    cvt.u64.u32 %rd8, %r15;\n");
    ptx.push_str("    add.u64 %rd9, %rd3, %rd8;\n");
    ptx.push_str("    ld.global.f32 %f84, [%rd9+20];\n");
    ptx.push_str("    ld.global.f32 %f85, [%rd9+24];\n");
    ptx.push_str("    ld.global.f32 %f86, [%rd9+28];\n");
    ptx.push_str("    bra SHADE;\n");
    ptx.push_str("FLOOR_MAT:\n");
    ptx.push_str("    mul.f32 %f72, %f34, 0f3E8F5C29;\n"); // *0.28 cell scale
    ptx.push_str("    mul.f32 %f73, %f36, 0f3E8F5C29;\n");
    ptx.push_str("    cvt.rmi.s32.f32 %r16, %f72;\n");
    ptx.push_str("    cvt.rmi.s32.f32 %r17, %f73;\n");
    ptx.push_str("    add.s32 %r18, %r16, %r17;\n");
    ptx.push_str("    and.b32 %r18, %r18, 1;\n");
    ptx.push_str("    setp.eq.s32 %p14, %r18, 0;\n");
    ptx.push_str("    mov.f32 %f84, 0f3E23D70A;\n"); // 0.16
    ptx.push_str("    mov.f32 %f85, 0f3E3851EC;\n"); // 0.18
    ptx.push_str("    mov.f32 %f86, 0f3E75C28F;\n"); // 0.24
    ptx.push_str("    @%p14 bra SHADE;\n");
    ptx.push_str("    mov.f32 %f84, 0f3DB851EC;\n"); // 0.09
    ptx.push_str("    mov.f32 %f85, 0f3DCCCCCD;\n"); // 0.10
    ptx.push_str("    mov.f32 %f86, 0f3E19999A;\n"); // 0.15

    ptx.push_str("SHADE:\n");
    // to_light = -light_dir
    ptx.push_str("    neg.f32 %f90, %f15;\n");
    ptx.push_str("    neg.f32 %f91, %f16;\n");
    ptx.push_str("    neg.f32 %f92, %f17;\n");
    // ndl = max(dot(n,to_light),0)
    ptx.push_str("    mul.f32 %f93, %f31, %f90;\n");
    ptx.push_str("    fma.rn.f32 %f93, %f32, %f91, %f93;\n");
    ptx.push_str("    fma.rn.f32 %f93, %f33, %f92, %f93;\n");
    ptx.push_str("    max.f32 %f93, %f93, 0f00000000;\n");
    // view = -ray_dir
    ptx.push_str("    neg.f32 %f94, %f25;\n");
    ptx.push_str("    neg.f32 %f95, %f26;\n");
    ptx.push_str("    neg.f32 %f96, %f27;\n");
    // half = normalize(to_light + view)
    ptx.push_str("    add.f32 %f97, %f90, %f94;\n");
    ptx.push_str("    add.f32 %f98, %f91, %f95;\n");
    ptx.push_str("    add.f32 %f99, %f92, %f96;\n");
    ptx.push_str("    mul.f32 %f100, %f97, %f97;\n");
    ptx.push_str("    fma.rn.f32 %f100, %f98, %f98, %f100;\n");
    ptx.push_str("    fma.rn.f32 %f100, %f99, %f99, %f100;\n");
    ptx.push_str("    sqrt.rn.f32 %f100, %f100;\n");
    ptx.push_str("    rcp.rn.f32 %f100, %f100;\n");
    ptx.push_str("    mul.f32 %f97, %f97, %f100;\n");
    ptx.push_str("    mul.f32 %f98, %f98, %f100;\n");
    ptx.push_str("    mul.f32 %f99, %f99, %f100;\n");
    // ndh
    ptx.push_str("    mul.f32 %f101, %f31, %f97;\n");
    ptx.push_str("    fma.rn.f32 %f101, %f32, %f98, %f101;\n");
    ptx.push_str("    fma.rn.f32 %f101, %f33, %f99, %f101;\n");
    ptx.push_str("    max.f32 %f101, %f101, 0f00000000;\n");
    // spec = pow(ndh, 42) approx via log2/exp2
    ptx.push_str("    lg2.approx.f32 %f102, %f101;\n");
    ptx.push_str("    mul.f32 %f102, %f102, 0f42280000;\n"); // 42.0
    ptx.push_str("    ex2.approx.f32 %f102, %f102;\n");
    // ambient+diffuse
    ptx.push_str("    mul.f32 %f103, %f93, 0f3F51EB85;\n"); // 0.82
    ptx.push_str("    add.f32 %f103, %f103, 0f3E0F5C29;\n"); // +0.14
    ptx.push_str("    mul.f32 %f80, %f84, %f103;\n");
    ptx.push_str("    mul.f32 %f81, %f85, %f103;\n");
    ptx.push_str("    mul.f32 %f82, %f86, %f103;\n");
    ptx.push_str("    fma.rn.f32 %f80, %f102, 0f3EA3D70A, %f80;\n"); // +spec*0.32
    ptx.push_str("    fma.rn.f32 %f81, %f102, 0f3EA3D70A, %f81;\n");
    ptx.push_str("    fma.rn.f32 %f82, %f102, 0f3EA3D70A, %f82;\n");
    // clamp
    ptx.push_str("    max.f32 %f80, %f80, 0f00000000;\n");
    ptx.push_str("    min.f32 %f80, %f80, 0f3F800000;\n");
    ptx.push_str("    max.f32 %f81, %f81, 0f00000000;\n");
    ptx.push_str("    min.f32 %f81, %f81, 0f3F800000;\n");
    ptx.push_str("    max.f32 %f82, %f82, 0f00000000;\n");
    ptx.push_str("    min.f32 %f82, %f82, 0f3F800000;\n");

    ptx.push_str("WRITE_OUT:\n");
    ptx.push_str("    mul.wide.u32 %rd10, %r5, 16;\n");
    ptx.push_str("    add.u64 %rd11, %rd4, %rd10;\n");
    ptx.push_str("    st.global.f32 [%rd11+0], %f80;\n");
    ptx.push_str("    st.global.f32 [%rd11+4], %f81;\n");
    ptx.push_str("    st.global.f32 [%rd11+8], %f82;\n");
    ptx.push_str("    st.global.f32 [%rd11+12], %f83;\n");
    ptx.push_str("DONE:\n");
    ptx.push_str("    ret;\n");
    ptx.push_str("}\n");
}

fn build_ptx() -> Vec<u8> {
    let mut ptx = String::new();
    ptx_write_header(&mut ptx);
    ptx_write_setup(&mut ptx);
    ptx_write_intersect(&mut ptx);
    ptx_write_background(&mut ptx);
    ptx_write_shade_and_store(&mut ptx);
    let mut bytes = ptx.into_bytes();
    bytes.push(0);
    bytes
}

struct GpuRenderer {
    ctx: CudaContext,
    kernel: CudaFunction,
    gpu_name: String,
    driver_version: i32,
}

impl GpuRenderer {
    fn new() -> Result<Self, CgaShowcaseError> {
        let devices = platform_cuda::cuda_probe()?;
        let device = devices.first().ok_or_else(|| {
            CgaShowcaseError::NotAvailable("CUDA-устройство не найдено".to_owned())
        })?;
        let gpu_name = device.name.clone();
        let driver_version = platform_cuda::cuda_driver_version()?;
        let ctx = CudaContext::new()?;
        let module = CudaModule::load_ptx(&ctx, &build_ptx())?;
        let kernel = CudaFunction::find(&module, "render_cga_showcase")?;
        Ok(Self {
            ctx,
            kernel,
            gpu_name,
            driver_version,
        })
    }

    fn render(
        &self,
        config: &ShowcaseConfig,
        spheres: &[ShowcaseSphere],
    ) -> Result<(Vec<u8>, ShowcaseReport), CgaShowcaseError> {
        let pixels = validate_config(config)?;
        let sphere_buf = pack_spheres(spheres)?;
        let (forward, right_scaled, up_scaled) = build_camera_basis(config)?;
        let light = vec3_norm(config.light_dir)?;

        let mut cam_buf = [0.0f32; 16];
        cam_buf[0] = config.camera.origin[0];
        cam_buf[1] = config.camera.origin[1];
        cam_buf[2] = config.camera.origin[2];
        cam_buf[3] = forward[0];
        cam_buf[4] = forward[1];
        cam_buf[5] = forward[2];
        cam_buf[6] = right_scaled[0];
        cam_buf[7] = right_scaled[1];
        cam_buf[8] = right_scaled[2];
        cam_buf[9] = up_scaled[0];
        cam_buf[10] = up_scaled[1];
        cam_buf[11] = up_scaled[2];
        cam_buf[12] = config.width as f32;
        cam_buf[13] = config.height as f32;
        cam_buf[14] = light[0];
        cam_buf[15] = light[1];

        let mut scene_buf = [0.0f32; 16];
        scene_buf[0] = light[2];
        scene_buf[1] = config.background[0];
        scene_buf[2] = config.background[1];
        scene_buf[3] = config.background[2];
        scene_buf[4] = spheres.len() as f32;
        scene_buf[5] = -1.2; // floor_y

        let out_len = pixels * 4;
        let mut out_host = vec![0.0f32; out_len];

        let wall_start = Instant::now();

        let cam_dev = CudaBuffer::alloc_f32(&self.ctx, cam_buf.len())?;
        let scene_dev = CudaBuffer::alloc_f32(&self.ctx, scene_buf.len())?;
        let spheres_dev = CudaBuffer::alloc_f32(&self.ctx, sphere_buf.len())?;
        let out_dev = CudaBuffer::alloc_f32(&self.ctx, out_len)?;

        cam_dev.copy_from_f32(&cam_buf)?;
        scene_dev.copy_from_f32(&scene_buf)?;
        spheres_dev.copy_from_f32(&sphere_buf)?;
        out_dev.copy_from_f32(&out_host)?;

        let total_threads = pixels as u32;
        let grid_x = (total_threads + BLOCK_SIZE - 1) / BLOCK_SIZE;

        let ev_start = CudaEvent::create(&self.ctx)?;
        let ev_end = CudaEvent::create(&self.ctx)?;
        ev_start.record()?;
        self.kernel.launch(
            (grid_x, 1, 1),
            (BLOCK_SIZE, 1, 1),
            0,
            &[
                CudaArg::DevicePtr(&cam_dev),
                CudaArg::DevicePtr(&scene_dev),
                CudaArg::DevicePtr(&spheres_dev),
                CudaArg::DevicePtr(&out_dev),
                CudaArg::U32(total_threads),
            ],
        )?;
        ev_end.record()?;
        ev_end.synchronize()?;
        let gpu_kernel_ms = ev_start.elapsed_ms(&ev_end)?;

        out_dev.copy_to_f32(&mut out_host)?;
        let gpu_total_ms = wall_start.elapsed().as_secs_f64() as f32 * 1000.0;
        let wall_ms = gpu_total_ms;

        let mut rgba8 = Vec::with_capacity(out_len);
        for v in &out_host {
            let c = if v.is_finite() {
                (v * 255.0).round().clamp(0.0, 255.0) as u8
            } else {
                0
            };
            rgba8.push(c);
        }

        let buffer_bytes = (cam_buf.len() + scene_buf.len() + sphere_buf.len() + out_len)
            * std::mem::size_of::<f32>();
        let sec_kernel = f64::from(gpu_kernel_ms) / 1000.0;
        let sec_wall = f64::from(wall_ms) / 1000.0;
        let mpix = (pixels as f64) / 1_000_000.0;
        let rays = pixels as f64;
        let tests = (pixels as f64) * (spheres.len() as f64);
        let denom = if sec_wall > 0.0 { sec_wall } else { 1e-9 };
        let kernel_denom = if sec_kernel > 0.0 { sec_kernel } else { denom };
        let report = ShowcaseReport {
            width: config.width,
            height: config.height,
            pixels,
            sphere_count: spheres.len(),
            gpu_kernel_ms,
            gpu_total_ms,
            wall_ms,
            mpix_per_sec: mpix / denom,
            rays_per_sec: rays / denom,
            sphere_tests_per_sec: tests / kernel_denom,
            buffer_bytes,
            device_name: self.gpu_name.clone(),
            driver_version: self.driver_version,
        };
        Ok((rgba8, report))
    }
}

pub fn render_frame_rgba8(
    config: &ShowcaseConfig,
) -> Result<(Vec<u8>, ShowcaseReport, Vec<ShowcaseSphere>), CgaShowcaseError> {
    let _ = validate_config(config)?;
    let spheres = generate_packing(config.sphere_count, config.frame_index, config.frame_count)?;
    let renderer = GpuRenderer::new()?;
    let (rgba, report) = renderer.render(config, &spheres)?;
    Ok((rgba, report, spheres))
}

pub fn render_frame_png(
    config: &ShowcaseConfig,
    path: impl AsRef<Path>,
) -> Result<(ShowcaseReport, Vec<ShowcaseSphere>), CgaShowcaseError> {
    let (rgba, report, spheres) = render_frame_rgba8(config)?;
    let texture = crate::assets::TextureAsset::new(config.width, config.height, rgba)
        .map_err(|e| CgaShowcaseError::Image(e.to_string()))?;
    image::save_png(path.as_ref(), &texture)?;
    Ok((report, spheres))
}

pub fn render_animation(
    base: &ShowcaseConfig,
    frames: u32,
    out_dir: impl AsRef<Path>,
) -> Result<(Vec<FrameRecord>, AnimationSummary), CgaShowcaseError> {
    if frames == 0 || frames > MAX_FRAMES {
        return Err(CgaShowcaseError::Limit(format!(
            "количество кадров {frames} вне диапазона [1, {MAX_FRAMES}]"
        )));
    }
    let out_dir = out_dir.as_ref();
    std::fs::create_dir_all(out_dir)?;
    let renderer = GpuRenderer::new()?;
    let mut records: Vec<FrameRecord> = Vec::new();
    let mut total_wall_ms: f64 = 0.0;
    let mut total_kernel_ms: f64 = 0.0;
    let mut min_kernel_ms: f64 = f64::INFINITY;
    let mut max_kernel_ms: f64 = 0.0;
    let mut tests_per_sec_sum: f64 = 0.0;
    let mut last_spheres: usize = 0;
    let mut pixels: usize = 0;

    for frame_index in 0..frames {
        let mut cfg = base.clone();
        cfg.frame_index = frame_index;
        cfg.frame_count = frames;
        pixels = validate_config(&cfg)?;
        let spheres = generate_packing(cfg.sphere_count, cfg.frame_index, cfg.frame_count)?;
        last_spheres = spheres.len();
        let (rgba, report) = renderer.render(&cfg, &spheres)?;
        let texture = crate::assets::TextureAsset::new(cfg.width, cfg.height, rgba)
            .map_err(|e| CgaShowcaseError::Image(e.to_string()))?;
        let name = format!("frame_{frame_index:05}.png");
        let path = out_dir.join(name);
        image::save_png(&path, &texture)?;
        total_wall_ms += f64::from(report.wall_ms);
        total_kernel_ms += f64::from(report.gpu_kernel_ms);
        if f64::from(report.gpu_kernel_ms) < min_kernel_ms {
            min_kernel_ms = f64::from(report.gpu_kernel_ms);
        }
        if f64::from(report.gpu_kernel_ms) > max_kernel_ms {
            max_kernel_ms = f64::from(report.gpu_kernel_ms);
        }
        tests_per_sec_sum += report.sphere_tests_per_sec;
        records.push(FrameRecord {
            frame_index,
            path,
            report,
        });
    }

    let frames_f = f64::from(frames);
    let avg_kernel_ms = if frames_f > 0.0 {
        total_kernel_ms / frames_f
    } else {
        0.0
    };
    let fps_equivalent = if avg_kernel_ms > 0.0 {
        1000.0 / avg_kernel_ms
    } else {
        0.0
    };
    let summary = AnimationSummary {
        frames: frames as usize,
        width: base.width,
        height: base.height,
        spheres: last_spheres,
        total_wall_ms,
        avg_kernel_ms,
        min_kernel_ms: if min_kernel_ms.is_finite() {
            min_kernel_ms
        } else {
            0.0
        },
        max_kernel_ms,
        fps_equivalent,
        pixels,
        sphere_tests_per_sec_avg: if frames_f > 0.0 {
            tests_per_sec_sum / frames_f
        } else {
            0.0
        },
    };
    Ok((records, summary))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assets::TextureAsset;
    use std::path::PathBuf;

    fn temp_png(name: &str) -> PathBuf {
        let mut p = std::env::temp_dir();
        p.push("opencode");
        let _ = std::fs::create_dir_all(&p);
        p.push(name);
        p
    }

    fn cuda_available() -> bool {
        match platform_cuda::cuda_probe() {
            Ok(devs) => !devs.is_empty(),
            Err(CudaError::NotAvailable(_) | _) => false,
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
    fn generation_is_deterministic_and_valid() {
        let a = generate_packing(128, 0, 1).expect("gen a");
        let b = generate_packing(128, 0, 1).expect("gen b");
        assert_eq!(a.len(), b.len());
        assert!(!a.is_empty());
        for (sa, sb) in a.iter().zip(b.iter()) {
            assert_eq!(sa.center, sb.center);
            assert_eq!(sa.radius, sb.radius);
            assert_eq!(sa.color, sb.color);
        }
        for s in &a {
            assert!(s.radius > MIN_RADIUS);
            assert!(s.radius.is_finite());
            assert!(s.center[0].is_finite() && s.center[1].is_finite() && s.center[2].is_finite());
            let mv = cga::sphere(s.center, s.radius).expect("sphere mv");
            let info = cga::extract_sphere(&mv).expect("extract");
            assert!(approx_eq(info.center[0], s.center[0], 1e-3));
            assert!(approx_eq(info.center[1], s.center[1], 1e-3));
            assert!(approx_eq(info.center[2], s.center[2], 1e-3));
            assert!(approx_eq(info.radius, s.radius, 1e-3));
        }
    }

    #[test]
    fn generation_limits_and_errors() {
        let err = generate_packing(0, 0, 1).expect_err("zero spheres must fail");
        assert!(matches!(err, CgaShowcaseError::Limit(_)));
        let err = generate_packing(MAX_SPHERES + 1, 0, 1).expect_err("too many spheres must fail");
        assert!(matches!(err, CgaShowcaseError::Limit(_)));
        let err = generate_packing(10, 2, 2).expect_err("bad frame index must fail");
        assert!(matches!(err, CgaShowcaseError::InvalidInput(_)));
    }

    #[test]
    fn inversion_maps_sphere_to_sphere() {
        // CGA inversion formula: S' = V * S * reverse(V), normalized by transform_sphere.
        let inversor = cga::sphere([1.2, 0.0, 0.0], 1.35).expect("inversor");
        let target = cga::sphere([0.0, 0.0, 0.0], 0.55).expect("target");
        let inverted = cga::transform_sphere(&inversor, &target).expect("invert");
        let info = cga::extract_sphere(&inverted).expect("extract");
        assert!(info.radius.is_finite() && info.radius > 0.0);
        assert!(
            info.center[0].is_finite() && info.center[1].is_finite() && info.center[2].is_finite()
        );
        // Inversion should move the sphere away/toward depending on geometry but remain a valid sphere.
        let d =
            ((info.center[0] - 0.0f32).powi(2) + info.center[1].powi(2) + info.center[2].powi(2))
                .sqrt();
        assert!(d.is_finite());
    }

    #[test]
    fn cpu_reference_nonuniform() {
        let spheres = generate_packing(64, 0, 1).expect("pack");
        let cfg = ShowcaseConfig {
            width: 96,
            height: 64,
            sphere_count: spheres.len(),
            frame_index: 0,
            frame_count: 1,
            ..ShowcaseConfig::default()
        };
        let rgba = render_rgba8_cpu_reference(&cfg, &spheres).expect("cpu");
        assert_eq!(rgba.len(), 96 * 64 * 4);
        let first = [rgba[0], rgba[1], rgba[2], rgba[3]];
        let mut any_diff = false;
        for px in rgba.chunks_exact(4) {
            if px[0] != first[0] || px[1] != first[1] || px[2] != first[2] {
                any_diff = true;
                break;
            }
        }
        assert!(any_diff, "CPU render should not be uniform");
    }

    #[test]
    fn benchmark_smoke_no_instant() {
        let spheres = generate_packing(32, 0, 1).expect("pack");
        let cfg = ShowcaseConfig {
            width: 48,
            height: 32,
            sphere_count: spheres.len(),
            frame_index: 0,
            frame_count: 1,
            ..ShowcaseConfig::default()
        };
        let mut checksum: u64 = 0;
        for i in 0..2u32 {
            let mut c = cfg.clone();
            c.width = 48 + i * 8;
            c.height = 32 + i * 8;
            let rgba = render_rgba8_cpu_reference(&c, &spheres).expect("cpu");
            for (idx, b) in rgba.iter().enumerate() {
                checksum = checksum.wrapping_add(u64::from(*b).wrapping_mul((idx as u64) + 1));
            }
        }
        assert!(checksum > 0);
    }

    #[test]
    fn gpu_render_png_and_determinism() {
        if skip_if_no_cuda() {
            return;
        }
        let cfg = ShowcaseConfig {
            width: 256,
            height: 144,
            sphere_count: 96,
            ..ShowcaseConfig::default()
        };
        let (rgba1, report1, spheres1) = render_frame_rgba8(&cfg).expect("gpu1");
        let (rgba2, report2, spheres2) = render_frame_rgba8(&cfg).expect("gpu2");
        assert_eq!(spheres1, spheres2, "packing must be deterministic");
        assert_eq!(
            rgba1, rgba2,
            "GPU render must be bitwise deterministic on repeat"
        );
        assert_eq!(report1.pixels, 256 * 144);
        assert_eq!(report1.width, 256);
        assert_eq!(report1.height, 144);
        assert!(report1.gpu_kernel_ms >= 0.0);
        assert!(report1.gpu_total_ms >= 0.0);
        assert!(report1.sphere_tests_per_sec > 0.0);
        assert!(report1.buffer_bytes > 0);
        assert!(!report1.device_name.trim().is_empty());
        assert_eq!(report1.sphere_count, spheres1.len());
        assert_eq!(report2.sphere_count, spheres2.len());

        let out = temp_png("cga_showcase_test.png");
        let (report, _spheres) = render_frame_png(&cfg, &out).expect("png");
        assert_eq!(report.width, 256);
        let tex = TextureAsset::new(cfg.width, cfg.height, rgba1.clone()).expect("tex");
        let _ = tex;
        let decoded = crate::image::load_image(&out).expect("decode");
        assert_eq!(decoded.width, 256);
        assert_eq!(decoded.height, 144);
        // non-uniform
        let first = decoded.rgba8[0];
        let any_diff = decoded.rgba8.iter().any(|b| *b != first);
        assert!(any_diff);
        let _ = std::fs::remove_file(&out);
    }

    #[test]
    fn gpu_cpu_parity_small() {
        if skip_if_no_cuda() {
            return;
        }
        let cfg = ShowcaseConfig {
            width: 96,
            height: 72,
            sphere_count: 48,
            ..ShowcaseConfig::default()
        };
        let spheres = generate_packing(cfg.sphere_count, 0, 1).expect("pack");
        let cpu = render_rgba8_cpu_reference(&cfg, &spheres).expect("cpu");
        let renderer = GpuRenderer::new().expect("renderer");
        let (gpu, report) = renderer.render(&cfg, &spheres).expect("gpu");
        assert_eq!(cpu.len(), gpu.len());
        let mut max_diff: i32 = 0;
        let mut big: usize = 0;
        for i in 0..cpu.len() {
            let d = (i32::from(cpu[i]) - i32::from(gpu[i])).abs();
            if d > max_diff {
                max_diff = d;
            }
            if d > 20 {
                big += 1;
            }
        }
        eprintln!(
            "parity: max_diff={max_diff} big={big}/{} spheres={} gpu_kernel_ms={:.3}",
            cpu.len(),
            report.sphere_count,
            report.gpu_kernel_ms
        );
        // Tolerance documented by test: f32 PTX approx vs CPU can differ slightly.
        assert!(max_diff <= 80, "max diff too large: {max_diff}");
        let ratio = (big as f64) / (cpu.len() as f64);
        assert!(
            ratio < 0.05,
            "too many differing bytes: {big} ratio={ratio}"
        );
    }

    #[test]
    fn animation_determinism_and_limits() {
        if skip_if_no_cuda() {
            return;
        }
        let cfg = ShowcaseConfig {
            width: 64,
            height: 64,
            sphere_count: 32,
            ..ShowcaseConfig::default()
        };
        let out_dir = temp_png("cga_showcase_anim_test");
        let _ = std::fs::remove_dir_all(&out_dir);
        let (records, summary) = render_animation(&cfg, 3, &out_dir).expect("anim");
        assert_eq!(records.len(), 3);
        assert_eq!(summary.frames, 3);
        assert!(summary.avg_kernel_ms >= 0.0);
        assert!(summary.min_kernel_ms >= 0.0);
        assert!(summary.max_kernel_ms >= summary.min_kernel_ms);
        assert!(summary.sphere_tests_per_sec_avg > 0.0);
        for rec in &records {
            let meta = std::fs::metadata(&rec.path).expect("frame exists");
            assert!(meta.len() > 0);
        }
        // determinism: render frame 1 again
        let mut cfg1 = cfg.clone();
        cfg1.frame_index = 1;
        cfg1.frame_count = 3;
        let (rgba_a, _, _) = render_frame_rgba8(&cfg1).expect("a");
        let (rgba_b, _, _) = render_frame_rgba8(&cfg1).expect("b");
        assert_eq!(rgba_a, rgba_b);
        let _ = std::fs::remove_dir_all(&out_dir);

        // limits
        let err = render_animation(&cfg, 0, &out_dir).expect_err("0 frames must fail");
        assert!(matches!(err, CgaShowcaseError::Limit(_)));
    }
}
