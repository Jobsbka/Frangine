use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use threetone::ga_dcc::{DccDocument, DccError, DccPrimitive, DccStats};
use threetone::mesh_edit::{EdgeId, FaceId, MeshEditCommand, VertexId};

use crate::lang::{self, Lang};

pub const DCC_FILE_NAME: &str = "mesh.ga.dcc.ogon";
static DCC_SAVE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Primitive kind selectable in the DCC panel.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DccPrimitiveKind {
    Box,
    Plane,
    Cylinder,
    UvSphere,
    Torus,
}

impl DccPrimitiveKind {
    pub const ALL: [Self; 5] = [
        Self::Box,
        Self::Plane,
        Self::Cylinder,
        Self::UvSphere,
        Self::Torus,
    ];

    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Box => "box",
            Self::Plane => "plane",
            Self::Cylinder => "cylinder",
            Self::UvSphere => "uv_sphere",
            Self::Torus => "torus",
        }
    }

    #[must_use]
    pub fn label(self, lang: Lang) -> &'static str {
        let s = lang.s();
        match self {
            Self::Box => s.dcc_primitive_box,
            Self::Plane => s.dcc_primitive_plane,
            Self::Cylinder => s.dcc_primitive_cylinder,
            Self::UvSphere => s.dcc_primitive_sphere,
            Self::Torus => s.dcc_primitive_torus,
        }
    }

    /// Default valid primitive parameters.
    #[must_use]
    pub fn default_primitive(self) -> DccPrimitive {
        match self {
            Self::Box => DccPrimitive::Box {
                size: [1.0, 1.0, 1.0],
            },
            Self::Plane => DccPrimitive::Plane {
                size: [2.0, 2.0],
                subdivisions_x: 1,
                subdivisions_y: 1,
            },
            Self::Cylinder => DccPrimitive::Cylinder {
                radius: 0.5,
                height: 1.5,
                segments: 16,
                caps: true,
            },
            Self::UvSphere => DccPrimitive::UvSphere {
                radius: 0.75,
                segments: 16,
                rings: 8,
            },
            Self::Torus => DccPrimitive::Torus {
                major_radius: 0.75,
                minor_radius: 0.25,
                major_segments: 20,
                minor_segments: 10,
            },
        }
    }
}

/// DCC workspace state owned by the editor model.
#[derive(Clone, Debug)]
pub struct DccWorkspaceState {
    pub path: PathBuf,
    pub document: DccDocument,
    pub primitive: DccPrimitiveKind,
    pub dirty: bool,
    pub last_status: String,
    pub last_error: Option<String>,
    /// Yaw angle (radians) for preview camera orbit.
    pub preview_yaw: f32,
    /// Pitch angle (radians) for preview camera orbit.
    pub preview_pitch: f32,
    /// Zoom factor for preview projection.
    pub preview_zoom: f32,
}

impl DccWorkspaceState {
    /// Create a new DCC state with a default box primitive.
    pub fn new(project_dir: &Path) -> Self {
        let mut state = Self {
            path: dcc_path(project_dir),
            document: default_document(),
            primitive: DccPrimitiveKind::Box,
            dirty: false,
            last_status: String::new(),
            last_error: None,
            preview_yaw: 0.7,
            preview_pitch: 0.45,
            preview_zoom: 1.0,
        };
        "DCC ready".clone_into(&mut state.last_status);
        state
    }

    pub fn set_project_dir(&mut self, project_dir: &Path) {
        self.path = dcc_path(project_dir);
    }

    pub fn reset_default(&mut self) {
        self.document = default_document();
        self.primitive = DccPrimitiveKind::Box;
        self.dirty = false;
        self.last_error = None;
        "DCC reset".clone_into(&mut self.last_status);
        self.preview_yaw = 0.7;
        self.preview_pitch = 0.45;
        self.preview_zoom = 1.0;
    }

    #[must_use]
    pub fn stats(&self) -> Option<DccStats> {
        self.document.stats().ok()
    }

    pub fn create_primitive(&mut self, replace: bool, lang: Lang) -> Result<(), String> {
        let primitive = self.primitive.default_primitive();
        let result = if replace {
            self.document.set_primitive(&primitive)
        } else {
            // If document is empty, set_primitive is more intuitive than add.
            if self.document.mesh().vertex_count() == 0 {
                self.document.set_primitive(&primitive)
            } else {
                self.document.add_primitive(&primitive)
            }
        };
        match result {
            Ok(()) => {
                self.dirty = true;
                self.last_error = None;
                let stats = self.document.stats().map_err(|e| e.to_string())?;
                self.last_status = lang::msg_dcc_created(
                    lang,
                    self.primitive.label(lang),
                    stats.vertex_count,
                    stats.face_count,
                );
                Ok(())
            }
            Err(err) => {
                let msg = err.to_string();
                self.last_error = Some(msg.clone());
                self.last_status = lang::msg_dcc_op_failed(lang, "create", &msg);
                Err(self.last_status.clone())
            }
        }
    }

    fn apply_command(
        &mut self,
        command: MeshEditCommand,
        op_name: &str,
        lang: Lang,
    ) -> Result<(), String> {
        match self.document.apply_command(command) {
            Ok(()) => {
                self.dirty = true;
                self.last_error = None;
                self.last_status = format!("DCC: {op_name}");
                let _ = lang;
                Ok(())
            }
            Err(err) => {
                let msg = err.to_string();
                self.last_error = Some(msg.clone());
                self.last_status = lang::msg_dcc_op_failed(lang, op_name, &msg);
                Err(self.last_status.clone())
            }
        }
    }

    fn first_face(&self) -> Option<FaceId> {
        self.document.mesh().faces().next().map(|(id, _)| id)
    }

    fn selected_or_first_face(&mut self, lang: Lang, op: &str) -> Result<FaceId, String> {
        if let Some(id) = self.document.selection().faces().next() {
            return Ok(id);
        }
        let first = self.first_face();
        if let Some(id) = first {
            self.document.selection_mut().clear();
            let _ = self.document.selection_mut().select_face(id);
            return Ok(id);
        }
        let msg = lang::msg_dcc_no_selection(lang, op);
        self.last_error = Some(msg.clone());
        self.last_status.clone_from(&msg);
        Err(msg)
    }

    fn selected_or_first_edge(&mut self, lang: Lang, op: &str) -> Result<EdgeId, String> {
        if let Some(id) = self.document.selection().edges().next() {
            return Ok(id);
        }
        let first = self.document.mesh().edges().next().map(|(id, _)| id);
        if let Some(id) = first {
            self.document.selection_mut().clear();
            let _ = self.document.selection_mut().select_edge(id);
            return Ok(id);
        }
        let msg = lang::msg_dcc_no_selection(lang, op);
        self.last_error = Some(msg.clone());
        self.last_status.clone_from(&msg);
        Err(msg)
    }

    pub fn extrude_selected(&mut self, lang: Lang) -> Result<(), String> {
        let face = self.selected_or_first_face(lang, "extrude")?;
        self.apply_command(
            MeshEditCommand::ExtrudeFaces {
                face_ids: vec![face],
                distance: 0.25,
                direction: None,
            },
            "extrude",
            lang,
        )
    }

    pub fn inset_selected(&mut self, lang: Lang) -> Result<(), String> {
        let face = self.selected_or_first_face(lang, "inset")?;
        self.apply_command(
            MeshEditCommand::InsetFaces {
                face_ids: vec![face],
                thickness: 0.2,
                depth: 0.0,
            },
            "inset",
            lang,
        )
    }

    pub fn bevel_selected(&mut self, lang: Lang) -> Result<(), String> {
        let edge = self.selected_or_first_edge(lang, "bevel")?;
        self.apply_command(
            MeshEditCommand::BevelEdges {
                edge_ids: vec![edge],
                width: 0.1,
            },
            "bevel",
            lang,
        )
    }

    pub fn loop_cut_selected(&mut self, lang: Lang) -> Result<(), String> {
        let edge = self.selected_or_first_edge(lang, "loop_cut")?;
        self.apply_command(
            MeshEditCommand::LoopCut {
                edge_id: edge,
                t: 0.5,
            },
            "loop_cut",
            lang,
        )
    }

    pub fn weld_selected(&mut self, lang: Lang) -> Result<(), String> {
        // Deterministic: use selected vertices if >=2, else first two vertices of mesh.
        let mut ids: Vec<VertexId> = self.document.selection().vertices().collect();
        if ids.len() < 2 {
            ids.clear();
            let mut it = self.document.mesh().vertices();
            if let Some((a, _)) = it.next() {
                ids.push(a);
            }
            if let Some((b, _)) = it.next() {
                ids.push(b);
            }
        }
        if ids.len() < 2 {
            let msg = lang::msg_dcc_no_selection(lang, "weld");
            self.last_error = Some(msg.clone());
            self.last_status.clone_from(&msg);
            return Err(msg);
        }
        self.apply_command(
            MeshEditCommand::WeldVertices {
                vertex_ids: ids,
                target_position: None,
            },
            "weld",
            lang,
        )
    }

    pub fn flip_selected(&mut self, lang: Lang) -> Result<(), String> {
        let face = self.selected_or_first_face(lang, "flip")?;
        self.apply_command(
            MeshEditCommand::FlipFaces {
                face_ids: vec![face],
            },
            "flip",
            lang,
        )
    }

    pub fn recalculate_normals(&mut self, lang: Lang) -> Result<(), String> {
        // Empty list means all vertices (per mesh_edit API contract).
        self.apply_command(
            MeshEditCommand::RecalculateNormals {
                vertex_ids: Vec::new(),
                smoothing_angle_radians: 0.7,
            },
            "normals",
            lang,
        )
    }

    pub fn undo(&mut self, lang: Lang) -> Result<(), String> {
        match self.document.undo() {
            Ok(()) => {
                self.dirty = true;
                self.last_error = None;
                self.last_status = lang::msg_dcc_undo(lang);
                Ok(())
            }
            Err(err) => {
                let msg = match err {
                    DccError::Mesh(threetone::mesh_edit::MeshEditError::EmptyHistory) => {
                        lang::msg_dcc_nothing_to_undo(lang)
                    }
                    other => lang::msg_dcc_op_failed(lang, "undo", &other.to_string()),
                };
                self.last_error = Some(msg.clone());
                self.last_status.clone_from(&msg);
                Err(msg)
            }
        }
    }

    pub fn redo(&mut self, lang: Lang) -> Result<(), String> {
        match self.document.redo() {
            Ok(()) => {
                self.dirty = true;
                self.last_error = None;
                self.last_status = lang::msg_dcc_redo(lang);
                Ok(())
            }
            Err(err) => {
                let msg = match err {
                    DccError::Mesh(threetone::mesh_edit::MeshEditError::NothingToRedo) => {
                        lang::msg_dcc_nothing_to_redo(lang)
                    }
                    other => lang::msg_dcc_op_failed(lang, "redo", &other.to_string()),
                };
                self.last_error = Some(msg.clone());
                self.last_status.clone_from(&msg);
                Err(msg)
            }
        }
    }

    pub fn validate(&mut self, lang: Lang) -> Result<(), String> {
        match self.document.validate() {
            Ok(()) => {
                // Also run topology report; report is informational but we keep status clear.
                let report = self.document.topology_report();
                if report.is_clean() {
                    self.last_error = None;
                    self.last_status = lang::msg_dcc_valid(lang);
                    Ok(())
                } else {
                    let msg = format!(
                        "topology: non_manifold={} degenerate={} dup={} isolated={}",
                        report.non_manifold_edges.len(),
                        report.zero_area_faces.len(),
                        report.duplicate_faces.len(),
                        report.isolated_vertices.len()
                    );
                    self.last_error = Some(msg.clone());
                    self.last_status = lang::msg_dcc_invalid(lang, &msg);
                    Err(self.last_status.clone())
                }
            }
            Err(err) => {
                let msg = err.to_string();
                self.last_error = Some(msg.clone());
                self.last_status = lang::msg_dcc_invalid(lang, &msg);
                Err(self.last_status.clone())
            }
        }
    }

    pub fn save_to_project(&mut self, project_dir: &Path, lang: Lang) -> Result<(), String> {
        let path = dcc_path(project_dir);
        let text = self.document.to_ogon_string().map_err(|e| {
            lang::msg_dcc_save_failed(lang, &path.display().to_string(), &e.to_string())
        })?;
        write_atomic(&path, &text)
            .map_err(|e| lang::msg_dcc_save_failed(lang, &path.display().to_string(), &e))?;
        self.path.clone_from(&path);
        self.dirty = false;
        self.last_error = None;
        self.last_status = lang::msg_dcc_saved(lang, &path.display().to_string());
        Ok(())
    }

    pub fn load_from_project(&mut self, project_dir: &Path, lang: Lang) -> Result<bool, String> {
        let path = dcc_path(project_dir);
        self.path.clone_from(&path);
        if !path.exists() {
            self.reset_default();
            self.path = path;
            "DCC: new document".clone_into(&mut self.last_status);
            return Ok(false);
        }
        if !path.is_file() {
            let msg = format!("DCC path is not a file: {}", path.display());
            self.last_error = Some(msg.clone());
            self.last_status = lang::msg_dcc_load_failed(lang, &path.display().to_string(), &msg);
            return Err(self.last_status.clone());
        }
        let text = fs::read_to_string(&path).map_err(|e| {
            let msg = e.to_string();
            self.last_error = Some(msg.clone());
            self.last_status = lang::msg_dcc_load_failed(lang, &path.display().to_string(), &msg);
            self.last_status.clone()
        })?;
        match parse_dcc_ogon(&text, &path) {
            Ok(doc) => {
                self.document = doc;
                self.dirty = false;
                self.last_error = None;
                self.last_status = lang::msg_dcc_loaded(lang, &path.display().to_string());
                Ok(true)
            }
            Err(msg) => {
                self.last_error = Some(msg.clone());
                self.last_status =
                    lang::msg_dcc_load_failed(lang, &path.display().to_string(), &msg);
                Err(self.last_status.clone())
            }
        }
    }

    /// Rotate preview camera (radians delta).
    pub fn rotate_preview(&mut self, dyaw: f32, dpitch: f32) {
        if dyaw.is_finite() {
            self.preview_yaw += dyaw;
        }
        if dpitch.is_finite() {
            self.preview_pitch = (self.preview_pitch + dpitch).clamp(-1.45, 1.45);
        }
    }

    /// Zoom preview (multiplicative factor).
    pub fn zoom_preview(&mut self, factor: f32) {
        if factor.is_finite() && factor > 0.0 {
            self.preview_zoom = (self.preview_zoom * factor).clamp(0.1, 20.0);
        }
    }
}

fn default_document() -> DccDocument {
    // Default is a box so the panel has a visible preview immediately.
    let mut doc = match DccDocument::new("dcc_mesh", "Mesh") {
        Ok(doc) => doc,
        Err(_) => {
            // Fallback: empty document; should not happen with valid constants.
            // Use a known-good id/name.
            DccDocument::new("dcc", "Mesh").unwrap_or_else(|_| {
                // Last resort: build via empty path not possible; but new() only fails on bad strings.
                // "dcc" and "Mesh" are valid.
                unreachable!("DccDocument::new with valid constants must not fail")
            })
        }
    };
    let primitive = DccPrimitiveKind::Box.default_primitive();
    if doc.set_primitive(&primitive).is_err() {
        // Keep empty doc as fallback; UI will show no-mesh state.
    }
    doc
}

pub fn dcc_path(project_dir: &Path) -> PathBuf {
    project_dir.join("scenes").join(DCC_FILE_NAME)
}

pub fn parse_dcc_ogon(text: &str, path: &Path) -> Result<DccDocument, String> {
    let trimmed = text.trim_start();
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        return Err(format!(
            "file '{}' looks like JSON; DCC uses OGON only (.ga.dcc.ogon)",
            path.display()
        ));
    }
    DccDocument::from_ogon_str(text).map_err(|e| format!("{}: {e}", path.display()))
}

pub fn serialize_dcc_ogon(doc: &DccDocument) -> Result<String, String> {
    doc.to_ogon_string().map_err(|e| e.to_string())
}

fn temp_sibling_path(path: &Path, counter: u64) -> Result<PathBuf, String> {
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| format!("invalid DCC file name: '{}'", path.display()))?;
    Ok(path.with_file_name(format!(
        ".{file_name}.{}.{}.tmp",
        std::process::id(),
        counter
    )))
}

pub fn write_atomic(path: &Path, text: &str) -> Result<(), String> {
    let parent = path
        .parent()
        .ok_or_else(|| format!("invalid DCC path: '{}'", path.display()))?;
    fs::create_dir_all(parent)
        .map_err(|e| format!("failed to create dir '{}': {e}", parent.display()))?;
    let counter = DCC_SAVE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let temp = temp_sibling_path(path, counter)?;
    fs::write(&temp, text)
        .map_err(|e| format!("failed to write temp '{}': {e}", temp.display()))?;
    if let Err(err) = fs::rename(&temp, path) {
        let _ = fs::remove_file(&temp);
        return Err(format!(
            "failed to atomically replace DCC file '{}': {err}",
            path.display()
        ));
    }
    Ok(())
}

/// A projected 2D point for preview rendering.
#[derive(Clone, Copy, Debug)]
pub struct ProjectedPoint {
    pub x: f32,
    pub y: f32,
    pub depth: f32,
}

/// Project mesh vertices to 2D panel coordinates with a simple orbit camera.
///
/// Returns (`projected_points_by_vertex_index_order`, `edges_as_index_pairs`).
/// The vertex list is in mesh iteration order (`BTreeMap` order = deterministic).
pub struct MeshPreview {
    pub points: Vec<ProjectedPoint>,
    /// Edges as indices into `points`.
    pub edges: Vec<(usize, usize)>,
}

#[must_use]
pub fn build_mesh_preview(doc: &DccDocument, yaw: f32, pitch: f32, zoom: f32) -> MeshPreview {
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut id_to_index: std::collections::BTreeMap<VertexId, usize> =
        std::collections::BTreeMap::new();
    for (id, v) in doc.mesh().vertices() {
        let idx = positions.len();
        positions.push(v.position);
        id_to_index.insert(id, idx);
    }

    // Compute bounds/center for normalization.
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for p in &positions {
        for axis in 0..3 {
            if p[axis] < min[axis] {
                min[axis] = p[axis];
            }
            if p[axis] > max[axis] {
                max[axis] = p[axis];
            }
        }
    }
    let center = if positions.is_empty() {
        [0.0f32; 3]
    } else {
        [
            (min[0] + max[0]) * 0.5,
            (min[1] + max[1]) * 0.5,
            (min[2] + max[2]) * 0.5,
        ]
    };
    let mut extent = 0.0f32;
    for axis in 0..3 {
        let d = max[axis] - min[axis];
        if d.is_finite() && d > extent {
            extent = d;
        }
    }
    if !extent.is_finite() || extent <= 1e-6 {
        extent = 1.0;
    }
    let scale = 1.0f32 / extent;

    let (sy, cy) = yaw.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    let zf = if zoom.is_finite() && zoom > 0.0 {
        zoom
    } else {
        1.0
    };

    let mut points = Vec::with_capacity(positions.len());
    for p in &positions {
        // Center and scale to ~[-0.5,0.5]
        let mut x = (p[0] - center[0]) * scale;
        let mut y = (p[1] - center[1]) * scale;
        let mut z = (p[2] - center[2]) * scale;

        // Yaw around Y
        let rx = x * cy + z * sy;
        let rz = -x * sy + z * cy;
        x = rx;
        z = rz;
        // Pitch around X
        let ry = y * cp - z * sp;
        let rz2 = y * sp + z * cp;
        y = ry;
        z = rz2;

        // Simple perspective projection.
        let cam_dist = 2.8f32;
        let denom = cam_dist - z;
        let persp = if denom.abs() > 1e-3 {
            (cam_dist / denom) * zf
        } else {
            zf
        };
        points.push(ProjectedPoint {
            x: x * persp,
            y: -y * persp, // screen Y down
            depth: z,
        });
    }

    let mut edges: Vec<(usize, usize)> = Vec::new();
    for (_, edge) in doc.mesh().edges() {
        let a = id_to_index.get(&edge.a);
        let b = id_to_index.get(&edge.b);
        if let (Some(&ia), Some(&ib)) = (a, b) {
            edges.push((ia, ib));
        }
    }
    edges.sort_unstable();
    edges.dedup();

    MeshPreview { points, edges }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let mut dir = std::env::temp_dir();
        dir.push(format!(
            "threetone_dcc_{name}_{}_{}",
            std::process::id(),
            DCC_SAVE_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        dir
    }

    #[test]
    fn create_primitives_and_stats() {
        let dir = temp_dir("prims");
        let mut state = DccWorkspaceState::new(&dir);
        for kind in DccPrimitiveKind::ALL {
            state.primitive = kind;
            state.create_primitive(true, Lang::Ru).expect("create");
            let stats = state.stats().expect("stats");
            assert!(stats.vertex_count > 0);
            assert!(stats.face_count > 0);
            assert!(stats.bounds_min.is_some());
            assert!(stats.centroid.is_some());
        }
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn extrude_undo_redo_roundtrip() {
        let dir = temp_dir("undo");
        let mut state = DccWorkspaceState::new(&dir);
        state.primitive = DccPrimitiveKind::Box;
        state.create_primitive(true, Lang::Ru).expect("create");
        let before = state.stats().expect("stats").face_count;
        state.extrude_selected(Lang::Ru).expect("extrude");
        let after = state.stats().expect("stats").face_count;
        assert!(after > before);
        state.undo(Lang::Ru).expect("undo");
        let undone = state.stats().expect("stats").face_count;
        assert_eq!(undone, before);
        state.redo(Lang::Ru).expect("redo");
        let redone = state.stats().expect("stats").face_count;
        assert_eq!(redone, after);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn save_load_roundtrip_and_json_rejected() {
        let dir = temp_dir("save");
        fs::create_dir_all(dir.join("scenes")).expect("mkdir");
        let mut state = DccWorkspaceState::new(&dir);
        state.primitive = DccPrimitiveKind::Cylinder;
        state.create_primitive(true, Lang::Ru).expect("create");
        state.save_to_project(&dir, Lang::Ru).expect("save");
        let path = dcc_path(&dir);
        let text = fs::read_to_string(&path).expect("read");
        assert!(text.contains("3tone.ga.dcc.mesh"));

        let mut loaded = DccWorkspaceState::new(&dir);
        let ok = loaded.load_from_project(&dir, Lang::Ru).expect("load");
        assert!(ok);
        let a = state.stats().expect("stats");
        let b = loaded.stats().expect("stats");
        assert_eq!(a.vertex_count, b.vertex_count);
        assert_eq!(a.face_count, b.face_count);

        // JSON refusal
        let bad = dir.join("scenes").join("bad.ga.dcc.ogon");
        fs::write(&bad, "{\n  \"oops\": true\n}\n").expect("write");
        let err = parse_dcc_ogon(&fs::read_to_string(&bad).expect("read"), &bad).unwrap_err();
        assert!(err.contains("JSON") || err.contains("OGON"));

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn preview_is_deterministic_and_non_empty() {
        let doc = default_document();
        let p1 = build_mesh_preview(&doc, 0.7, 0.4, 1.0);
        let p2 = build_mesh_preview(&doc, 0.7, 0.4, 1.0);
        assert!(!p1.points.is_empty());
        assert!(!p1.edges.is_empty());
        assert_eq!(p1.points.len(), p2.points.len());
        assert_eq!(p1.edges, p2.edges);
        for p in &p1.points {
            assert!(p.x.is_finite() && p.y.is_finite() && p.depth.is_finite());
        }
    }
}
