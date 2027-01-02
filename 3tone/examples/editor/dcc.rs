use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use threetone::dcc_bake::{bake_uv_atlas, BakeOptions, BakeSize, BakeSource, UvOutside};
use threetone::ga::Motor;
use threetone::ga_dcc::{
    pack_uv_rects, solve_ik_pose_with_solution, validate_uv_document, AutoWeightOptions,
    DccDocument, DccError, DccPrimitive, DccRig, DccRigError, DccStats, IkPoseOptions, UvAxis,
    UvPackingOptions, UvProjection, UvProjectionOptions, UvRect,
};
use threetone::image;
use threetone::math::Quaternion;
use threetone::mesh_edit::{EdgeId, FaceId, MeshEditCommand, VertexId};
use threetone::skeleton::{Pose, RestJoint, SkeletonAsset};
use threetone::skinning::SkinningMode;

use crate::lang::{self, Lang};

pub const DCC_FILE_NAME: &str = "mesh.ga.dcc.ogon";
pub const DCC_RIG_FILE_NAME: &str = "mesh.rig.ogon";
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

/// Rotation axis for DCC rig preview pose control.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DccRigAxis {
    X,
    Y,
    Z,
}

impl DccRigAxis {
    pub const ALL: [Self; 3] = [Self::X, Self::Y, Self::Z];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::X => "X",
            Self::Y => "Y",
            Self::Z => "Z",
        }
    }

    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::X => "x",
            Self::Y => "y",
            Self::Z => "z",
        }
    }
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

/// UV projection kind for the DCC panel.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DccUvProjectionKind {
    Planar,
    Box,
    Cylindrical,
    Spherical,
}

impl DccUvProjectionKind {
    pub const ALL: [Self; 4] = [Self::Planar, Self::Box, Self::Cylindrical, Self::Spherical];

    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Planar => "planar",
            Self::Box => "box",
            Self::Cylindrical => "cyl",
            Self::Spherical => "sph",
        }
    }

    #[must_use]
    pub fn label(self, lang: Lang) -> &'static str {
        let s = lang.s();
        match self {
            Self::Planar => s.dcc_uv_planar,
            Self::Box => s.dcc_uv_box,
            Self::Cylindrical => s.dcc_uv_cyl,
            Self::Spherical => s.dcc_uv_sph,
        }
    }

    #[must_use]
    pub const fn to_projection(self, axis: DccUvAxisKind) -> UvProjection {
        match self {
            Self::Planar => UvProjection::Planar {
                axis: axis.to_axis(),
            },
            Self::Box => UvProjection::Box,
            Self::Cylindrical => UvProjection::Cylindrical {
                axis: axis.to_axis(),
            },
            Self::Spherical => UvProjection::Spherical {
                axis: axis.to_axis(),
            },
        }
    }

    #[must_use]
    pub const fn uses_axis(self) -> bool {
        !matches!(self, Self::Box)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DccUvAxisKind {
    X,
    Y,
    Z,
}

impl DccUvAxisKind {
    pub const ALL: [Self; 3] = [Self::X, Self::Y, Self::Z];

    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::X => "x",
            Self::Y => "y",
            Self::Z => "z",
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::X => "X",
            Self::Y => "Y",
            Self::Z => "Z",
        }
    }

    #[must_use]
    pub const fn to_axis(self) -> UvAxis {
        match self {
            Self::X => UvAxis::X,
            Self::Y => UvAxis::Y,
            Self::Z => UvAxis::Z,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DccBakeSourceKind {
    Constant,
    Checker,
    GradientU,
    GradientV,
    FacePalette,
}

impl DccBakeSourceKind {
    pub const ALL: [Self; 5] = [
        Self::Constant,
        Self::Checker,
        Self::GradientU,
        Self::GradientV,
        Self::FacePalette,
    ];

    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Constant => "constant",
            Self::Checker => "checker",
            Self::GradientU => "grad_u",
            Self::GradientV => "grad_v",
            Self::FacePalette => "face",
        }
    }

    #[must_use]
    pub fn label(self, lang: Lang) -> &'static str {
        let s = lang.s();
        match self {
            Self::Constant => s.dcc_bake_constant,
            Self::Checker => s.dcc_bake_checker,
            Self::GradientU => s.dcc_bake_gradient_u,
            Self::GradientV => s.dcc_bake_gradient_v,
            Self::FacePalette => s.dcc_bake_face,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DccBakeSizeKind {
    S128,
    S256,
    S512,
}

impl DccBakeSizeKind {
    pub const ALL: [Self; 3] = [Self::S128, Self::S256, Self::S512];

    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::S128 => "128",
            Self::S256 => "256",
            Self::S512 => "512",
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        self.id()
    }

    #[must_use]
    pub const fn size(self) -> u32 {
        match self {
            Self::S128 => 128,
            Self::S256 => 256,
            Self::S512 => 512,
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
    /// Selected UV projection kind.
    pub uv_projection: DccUvProjectionKind,
    /// Selected UV axis (used by planar/cylindrical/spherical).
    pub uv_axis: DccUvAxisKind,
    /// UV scale option (safe default 1.0).
    pub uv_scale: f32,
    /// UV offset option.
    pub uv_offset: [f32; 2],
    /// UV wrap option (for cylindrical/spherical).
    pub uv_wrap: bool,
    /// Selected bake source.
    pub bake_source: DccBakeSourceKind,
    /// Selected bake texture size.
    pub bake_size: DccBakeSizeKind,
    /// Bake padding/dilation in pixels.
    pub bake_padding_px: u32,
    /// Last UV validation/pack report for UI.
    pub last_uv_report: String,
    /// Last bake report for UI.
    pub last_bake_report: String,
    /// Face-palette preset index (0=default, 1=warm, 2=cool).
    pub bake_palette_preset: u8,
    /// Bound rig weights for the current DCC mesh (in-memory preview state).
    pub rig: Option<DccRig>,
    /// Skeleton used for the current DCC rig bind/preview.
    pub rig_skeleton: Option<SkeletonAsset>,
    /// Current pose used for DCC rig deformation preview.
    pub rig_pose: Option<Pose>,
    /// Selected joint index for pose control.
    pub rig_joint: usize,
    /// Pose rotation angle in degrees for the selected joint.
    pub rig_angle_deg: f32,
    /// Rotation axis for the selected joint.
    pub rig_axis: DccRigAxis,
    /// Skinning mode for deformation preview.
    pub rig_mode: SkinningMode,
    /// Last rig status line for UI.
    pub rig_status: String,
    /// Last rig error for UI/log (does not mutate bind document).
    pub rig_error: Option<String>,
    /// IK target offset (world-space delta) from the current chain end position.
    pub ik_target_offset: [f32; 3],
    /// Last IK status line for UI.
    pub ik_last_status: String,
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
            uv_projection: DccUvProjectionKind::Box,
            uv_axis: DccUvAxisKind::Y,
            uv_scale: 1.0,
            uv_offset: [0.0, 0.0],
            uv_wrap: true,
            bake_source: DccBakeSourceKind::Checker,
            bake_size: DccBakeSizeKind::S256,
            bake_padding_px: 2,
            last_uv_report: String::new(),
            last_bake_report: String::new(),
            bake_palette_preset: 0,
            rig: None,
            rig_skeleton: None,
            rig_pose: None,
            rig_joint: 0,
            rig_angle_deg: 0.0,
            rig_axis: DccRigAxis::Z,
            rig_mode: SkinningMode::Lbs,
            rig_status: String::new(),
            rig_error: None,
            ik_target_offset: [0.0, 0.0, 0.0],
            ik_last_status: String::new(),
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
        self.uv_projection = DccUvProjectionKind::Box;
        self.uv_axis = DccUvAxisKind::Y;
        self.uv_scale = 1.0;
        self.uv_offset = [0.0, 0.0];
        self.uv_wrap = true;
        self.bake_source = DccBakeSourceKind::Checker;
        self.bake_size = DccBakeSizeKind::S256;
        self.bake_padding_px = 2;
        self.last_uv_report.clear();
        self.last_bake_report.clear();
        self.bake_palette_preset = 0;
        self.clear_rig_state();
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
                self.clear_rig_state();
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
                self.clear_rig_state();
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
                self.clear_rig_state();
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
                self.clear_rig_state();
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

    pub fn uv_projection_options(&self) -> UvProjectionOptions {
        UvProjectionOptions {
            scale: self.uv_scale,
            offset: self.uv_offset,
            wrap: self.uv_wrap,
        }
    }

    pub fn project_uvs(&mut self, lang: Lang) -> Result<(), String> {
        let projection = self.uv_projection.to_projection(self.uv_axis);
        let options = self.uv_projection_options();
        match self.document.project_uvs(projection, options) {
            Ok(report) => {
                self.dirty = true;
                self.last_error = None;
                self.last_uv_report = format!(
                    "UV: verts={} deg_v={} deg_f={} min=[{:.3},{:.3}] max=[{:.3},{:.3}]",
                    report.vertex_count,
                    report.degenerate_vertex_count,
                    report.degenerate_face_count,
                    report.min_uv[0],
                    report.min_uv[1],
                    report.max_uv[0],
                    report.max_uv[1]
                );
                self.last_status = lang::msg_dcc_uv_projected(
                    lang,
                    self.uv_projection.label(lang),
                    report.vertex_count,
                    report.degenerate_vertex_count,
                );
                Ok(())
            }
            Err(err) => {
                let msg = err.to_string();
                self.last_error = Some(msg.clone());
                self.last_status = lang::msg_dcc_uv_project_failed(lang, &msg);
                self.last_uv_report = self.last_status.clone();
                Err(self.last_status.clone())
            }
        }
    }

    pub fn validate_uv(&mut self, lang: Lang) -> Result<(), String> {
        match validate_uv_document(&self.document, 0.0001) {
            Ok(report) => {
                let detail = format!(
                    "non_finite={} out_of_range={} degenerate_faces={} overlaps={}",
                    report.non_finite_uv_count,
                    report.out_of_unit_range_count,
                    report.degenerate_face_count,
                    report.overlapping_uv_bounds_count
                );
                if report.ok {
                    self.last_error = None;
                    self.last_uv_report.clone_from(&detail);
                    self.last_status =
                        lang::msg_dcc_uv_valid(lang, report.vertex_count, report.face_count);
                    Ok(())
                } else {
                    self.last_error = Some(detail.clone());
                    self.last_uv_report.clone_from(&detail);
                    self.last_status = lang::msg_dcc_uv_invalid(lang, &detail);
                    Err(self.last_status.clone())
                }
            }
            Err(err) => {
                let msg = err.to_string();
                self.last_error = Some(msg.clone());
                self.last_uv_report.clone_from(&msg);
                self.last_status = lang::msg_dcc_uv_invalid(lang, &msg);
                Err(self.last_status.clone())
            }
        }
    }

    pub fn pack_uvs(&mut self, lang: Lang) -> Result<(), String> {
        // Collect face UV AABBs as rects (deterministic face order).
        let mut rects: Vec<UvRect> = Vec::new();
        for (_fid, face) in self.document.mesh().faces() {
            let vertex_ids = face.vertices();
            if vertex_ids.len() < 3 {
                continue;
            }
            let mut min = [f32::INFINITY; 2];
            let mut max = [f32::NEG_INFINITY; 2];
            let mut any = false;
            let mut bad = false;
            for vid in vertex_ids {
                let Some(vertex) = self.document.mesh().vertex(*vid) else {
                    bad = true;
                    break;
                };
                let uv = vertex.uv;
                if !uv[0].is_finite() || !uv[1].is_finite() {
                    bad = true;
                    break;
                }
                any = true;
                if uv[0] < min[0] {
                    min[0] = uv[0];
                }
                if uv[1] < min[1] {
                    min[1] = uv[1];
                }
                if uv[0] > max[0] {
                    max[0] = uv[0];
                }
                if uv[1] > max[1] {
                    max[1] = uv[1];
                }
            }
            if bad || !any {
                continue;
            }
            let clamp01 = |v: f32| v.clamp(0.0, 1.0);
            let rmin = [clamp01(min[0]), clamp01(min[1])];
            let mut rmax = [clamp01(max[0]), clamp01(max[1])];
            if rmax[0] <= rmin[0] {
                rmax[0] = (rmin[0] + 0.001).min(1.0);
            }
            if rmax[1] <= rmin[1] {
                rmax[1] = (rmin[1] + 0.001).min(1.0);
            }
            if rmax[0] <= rmin[0] || rmax[1] <= rmin[1] {
                continue;
            }
            rects.push(UvRect {
                min: rmin,
                max: rmax,
            });
        }
        if rects.is_empty() {
            let msg = lang::msg_dcc_uv_pack_failed(lang, "no UV rects to pack");
            self.last_error = Some(msg.clone());
            self.last_status.clone_from(&msg);
            self.last_uv_report.clone_from(&msg);
            return Err(msg);
        }
        let options = UvPackingOptions {
            atlas_size: [1024, 1024],
            padding: 0.002,
            max_rects: 100_000,
        };
        match pack_uv_rects(&rects, options) {
            Ok(report) => {
                self.last_error = None;
                self.last_uv_report = format!(
                    "pack: rects={} scale={:.4} used=[{:.3},{:.3}]",
                    report.placements.len(),
                    report.scale,
                    report.used_size[0],
                    report.used_size[1]
                );
                self.last_status = lang::msg_dcc_uv_pack_ok(
                    lang,
                    report.placements.len(),
                    report.used_size[0],
                    report.used_size[1],
                );
                Ok(())
            }
            Err(err) => {
                let msg = err.to_string();
                self.last_error = Some(msg.clone());
                self.last_status = lang::msg_dcc_uv_pack_failed(lang, &msg);
                self.last_uv_report = self.last_status.clone();
                Err(self.last_status.clone())
            }
        }
    }

    pub fn bake_texture_to_project(
        &mut self,
        project_dir: &Path,
        lang: Lang,
    ) -> Result<PathBuf, String> {
        let size_px = self.bake_size.size();
        let size = BakeSize::new(size_px, size_px).map_err(|e| {
            let msg = e.to_string();
            self.last_error = Some(msg.clone());
            self.last_status = lang::msg_dcc_bake_failed(lang, &msg);
            let status = self.last_status.clone();
            self.last_bake_report.clone_from(&status);
            status
        })?;

        let source = self.build_bake_source();
        let options = BakeOptions {
            size,
            source,
            background: [0.0, 0.0, 0.0, 0.0],
            padding_px: self.bake_padding_px,
            flip_v: false,
            uv_outside: UvOutside::Clamp,
        };
        if let Err(err) = options.validate() {
            let msg = err.to_string();
            self.last_error = Some(msg.clone());
            self.last_status = lang::msg_dcc_bake_failed(lang, &msg);
            self.last_bake_report = self.last_status.clone();
            return Err(self.last_status.clone());
        }

        let baked = match bake_uv_atlas(&self.document, &options) {
            Ok(baked) => baked,
            Err(err) => {
                let msg = err.to_string();
                self.last_error = Some(msg.clone());
                self.last_status = lang::msg_dcc_bake_failed(lang, &msg);
                self.last_bake_report = self.last_status.clone();
                return Err(self.last_status.clone());
            }
        };

        let png = match image::encode_png(&baked.texture) {
            Ok(bytes) => bytes,
            Err(err) => {
                let msg = err.to_string();
                self.last_error = Some(msg.clone());
                self.last_status = lang::msg_dcc_bake_failed(lang, &msg);
                self.last_bake_report = self.last_status.clone();
                return Err(self.last_status.clone());
            }
        };

        let base = sanitize_file_stem(self.document.id());
        let file_name = format!("{base}_bake.png");
        let out_path = project_dir.join("assets").join("textures").join(file_name);
        if let Err(err) = write_atomic_bytes(&out_path, &png) {
            self.last_error = Some(err.clone());
            self.last_status = lang::msg_dcc_bake_failed(lang, &err);
            self.last_bake_report = self.last_status.clone();
            return Err(self.last_status.clone());
        }

        self.last_error = None;
        let path_text = out_path.display().to_string();
        self.last_bake_report = format!(
            "bake: {}x{} filled={} triangles={} skipped={} clamped={} padded={} path={}",
            size_px,
            size_px,
            baked.filled_pixels,
            baked.covered_triangles,
            baked.skipped_degenerate,
            baked.clamped_uv_components,
            baked.padded_pixels,
            path_text
        );
        self.last_status = lang::msg_dcc_bake_ok(
            lang,
            &path_text,
            baked.filled_pixels,
            baked.covered_triangles,
            baked.skipped_degenerate,
            baked.clamped_uv_components,
            baked.padded_pixels,
        );
        Ok(out_path)
    }

    fn build_bake_source(&self) -> BakeSource {
        match self.bake_source {
            DccBakeSourceKind::Constant => BakeSource::Constant([0.72, 0.72, 0.78, 1.0]),
            DccBakeSourceKind::Checker => BakeSource::Checker {
                cell_px: 16,
                color_a: [0.92, 0.92, 0.92, 1.0],
                color_b: [0.18, 0.20, 0.26, 1.0],
            },
            DccBakeSourceKind::GradientU => BakeSource::GradientU {
                left: [0.15, 0.25, 0.85, 1.0],
                right: [0.95, 0.75, 0.20, 1.0],
            },
            DccBakeSourceKind::GradientV => BakeSource::GradientV {
                top: [0.20, 0.80, 0.35, 1.0],
                bottom: [0.10, 0.10, 0.12, 1.0],
            },
            DccBakeSourceKind::FacePalette => BakeSource::FacePalette {
                colors: face_palette_for_preset(self.bake_palette_preset),
            },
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
                self.clear_rig_state();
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

    /// Save the current bound DCC rig to `<project_dir>/scenes/mesh.rig.ogon`.
    ///
    /// The rig is serialized via `DccRig::to_ogon_string()` (canonical OGON)
    /// and written atomically (temp + rename). The DCC mesh document dirty flag
    /// is not changed because the rig sidecar is stored separately.
    pub fn save_rig_to_project(&mut self, project_dir: &Path, lang: Lang) -> Result<(), String> {
        let Some(rig) = self.rig.as_ref() else {
            let msg = lang::msg_dcc_rig_no_rig_to_save(lang);
            self.rig_error = Some(msg.clone());
            self.rig_status.clone_from(&msg);
            self.last_error = Some(msg.clone());
            self.last_status.clone_from(&msg);
            return Err(msg);
        };
        let path = dcc_rig_path(project_dir);
        let text = rig.to_ogon_string().map_err(|e| {
            let msg =
                lang::msg_dcc_rig_save_failed(lang, &path.display().to_string(), &e.to_string());
            self.rig_error = Some(msg.clone());
            self.rig_status.clone_from(&msg);
            self.last_error = Some(msg.clone());
            self.last_status.clone_from(&msg);
            msg
        })?;
        write_atomic(&path, &text).map_err(|e| {
            let msg = lang::msg_dcc_rig_save_failed(lang, &path.display().to_string(), &e);
            self.rig_error = Some(msg.clone());
            self.rig_status.clone_from(&msg);
            self.last_error = Some(msg.clone());
            self.last_status.clone_from(&msg);
            msg
        })?;
        self.rig_error = None;
        self.last_error = None;
        self.last_status = lang::msg_dcc_rig_saved(lang, &path.display().to_string());
        self.rig_status = self.last_status.clone();
        Ok(())
    }

    /// Load a DCC rig from `<project_dir>/scenes/mesh.rig.ogon`.
    ///
    /// The file is parsed with `DccRig::from_ogon_str()`, then validated against
    /// the current mesh, skeleton, and pose. On any error (missing file, format/
    /// JSON, bind/pose mismatch, invalid indices) the current rig state is NOT
    /// replaced and a status/log error is returned.
    pub fn load_rig_from_project(
        &mut self,
        project_dir: &Path,
        lang: Lang,
    ) -> Result<bool, String> {
        let path = dcc_rig_path(project_dir);
        if !path.exists() {
            let msg = lang::msg_dcc_rig_load_no_file(lang, &path.display().to_string());
            self.rig_error = Some(msg.clone());
            self.rig_status.clone_from(&msg);
            self.last_error = Some(msg.clone());
            self.last_status.clone_from(&msg);
            return Err(msg);
        }
        if !path.is_file() {
            let msg = lang::msg_dcc_rig_load_failed(
                lang,
                &path.display().to_string(),
                "path is not a file",
            );
            self.rig_error = Some(msg.clone());
            self.rig_status.clone_from(&msg);
            self.last_error = Some(msg.clone());
            self.last_status.clone_from(&msg);
            return Err(msg);
        }
        let text = fs::read_to_string(&path).map_err(|e| {
            let msg =
                lang::msg_dcc_rig_load_failed(lang, &path.display().to_string(), &e.to_string());
            self.rig_error = Some(msg.clone());
            self.rig_status.clone_from(&msg);
            self.last_error = Some(msg.clone());
            self.last_status.clone_from(&msg);
            msg
        })?;

        // Parse (strict OGON, no JSON) without mutating current state.
        let new_rig = DccRig::from_ogon_str(&text).map_err(|e| {
            let msg =
                lang::msg_dcc_rig_load_failed(lang, &path.display().to_string(), &e.to_string());
            self.rig_error = Some(msg.clone());
            self.rig_status.clone_from(&msg);
            self.last_error = Some(msg.clone());
            self.last_status.clone_from(&msg);
            msg
        })?;

        // Validate against current skeleton/pose/mesh before committing.
        let Some(skeleton) = self.rig_skeleton.as_ref() else {
            let msg = lang::msg_dcc_rig_no_skeleton_for_load(lang);
            self.rig_error = Some(msg.clone());
            self.rig_status.clone_from(&msg);
            self.last_error = Some(msg.clone());
            self.last_status.clone_from(&msg);
            return Err(msg);
        };
        if new_rig.joint_count() != skeleton.len() {
            let msg = lang::msg_dcc_rig_load_failed(
                lang,
                &path.display().to_string(),
                &format!(
                    "joint count mismatch: rig={} skeleton={}",
                    new_rig.joint_count(),
                    skeleton.len()
                ),
            );
            self.rig_error = Some(msg.clone());
            self.rig_status.clone_from(&msg);
            self.last_error = Some(msg.clone());
            self.last_status.clone_from(&msg);
            return Err(msg);
        }
        let mesh_vertex_count = self.document.mesh().vertex_count();
        if new_rig.vertex_count() != mesh_vertex_count {
            let msg = lang::msg_dcc_rig_load_failed(
                lang,
                &path.display().to_string(),
                &format!(
                    "vertex count mismatch: rig={} mesh={}",
                    new_rig.vertex_count(),
                    mesh_vertex_count
                ),
            );
            self.rig_error = Some(msg.clone());
            self.rig_status.clone_from(&msg);
            self.last_error = Some(msg.clone());
            self.last_status.clone_from(&msg);
            return Err(msg);
        }

        let pose = if let Some(existing) = self.rig_pose.as_ref() {
            existing.clone()
        } else {
            Pose::new(skeleton)
        };
        // Dry-run deform to catch bind/fingerprint/pose/weight issues without mutating state.
        if let Err(e) =
            new_rig.deform_document_preview(&self.document, skeleton, &pose, self.rig_mode)
        {
            let msg =
                lang::msg_dcc_rig_load_failed(lang, &path.display().to_string(), &e.to_string());
            self.rig_error = Some(msg.clone());
            self.rig_status.clone_from(&msg);
            self.last_error = Some(msg.clone());
            self.last_status.clone_from(&msg);
            return Err(msg);
        }

        // Commit only after all checks pass.
        self.rig = Some(new_rig);
        self.rig_pose = Some(pose);
        self.rig_error = None;
        self.last_error = None;
        self.ik_target_offset = [0.0, 0.0, 0.0];
        self.ik_last_status.clear();
        self.rig_refresh_status(lang);
        self.last_status = lang::msg_dcc_rig_loaded(lang, &path.display().to_string());
        self.rig_status = self.last_status.clone();
        Ok(true)
    }

    /// Clear in-memory rig/skin preview state.
    pub fn clear_rig_state(&mut self) {
        self.rig = None;
        self.rig_skeleton = None;
        self.rig_pose = None;
        self.rig_joint = 0;
        self.rig_angle_deg = 0.0;
        self.rig_axis = DccRigAxis::Z;
        self.rig_mode = SkinningMode::Lbs;
        self.rig_status.clear();
        self.rig_error = None;
        self.ik_target_offset = [0.0, 0.0, 0.0];
        self.ik_last_status.clear();
    }

    /// Build a deterministic demo skeleton (2-4 joints chain) for DCC rig preview.
    ///
    /// The chain is aligned along +Y so it maps naturally to box/cylinder/sphere
    /// primitives centered at origin. Each child joint is offset by +0.5 in Y
    /// relative to its parent (non-zero bone lengths, IK-friendly).
    pub fn build_demo_skeleton(joint_count: usize) -> Result<SkeletonAsset, String> {
        let count = joint_count.clamp(2, 4);
        let mut joints = Vec::with_capacity(count);
        for index in 0..count {
            let (name, parent, local_y) = match index {
                0 => ("root".to_owned(), None, -0.5_f32),
                1 => ("spine".to_owned(), Some(0_u16), 0.5_f32),
                2 => ("upper".to_owned(), Some(1_u16), 0.5_f32),
                _ => ("tip".to_owned(), Some(2_u16), 0.5_f32),
            };
            let rest_local = Motor::translation(0.0, local_y, 0.0)
                .map_err(|e| format!("demo skeleton translation: {e}"))?;
            joints.push(RestJoint {
                name,
                parent,
                rest_local,
                deform: true,
                socket: false,
                limits: threetone::skeleton::JointLimits::default(),
            });
        }
        SkeletonAsset::from_rest_pose(joints).map_err(|e| format!("demo skeleton: {e}"))
    }

    /// Build a demo skeleton sized for the current mesh height.
    #[must_use]
    pub fn suggested_demo_joint_count(&self) -> usize {
        let stats = self.document.stats().ok();
        let height = stats
            .and_then(|s| match (s.bounds_min, s.bounds_max) {
                (Some(min), Some(max)) => Some((max[1] - min[1]).abs()),
                _ => None,
            })
            .unwrap_or(1.0);
        if height > 1.5 {
            4
        } else if height > 0.75 {
            3
        } else {
            2
        }
    }

    fn rig_apply_current_pose(&mut self) -> Result<(), String> {
        let skeleton = self
            .rig_skeleton
            .as_ref()
            .ok_or_else(|| "no rig skeleton".to_owned())?;
        let joint_count = skeleton.len();
        if joint_count == 0 {
            return Err("rig skeleton is empty".to_owned());
        }
        let joint = self.rig_joint.min(joint_count.saturating_sub(1));
        self.rig_joint = joint;
        let mut pose = Pose::new(skeleton);
        pose.reset_to_rest(skeleton)
            .map_err(|e| format!("pose reset: {e}"))?;
        // keep rest pose, then apply selected joint local rotation
        let angle_rad = self.rig_angle_deg.to_radians();
        if angle_rad.is_finite() && angle_rad.abs() > 0.000_001 {
            let (axis_x, axis_y, axis_z) = match self.rig_axis {
                DccRigAxis::X => (1.0_f32, 0.0_f32, 0.0_f32),
                DccRigAxis::Y => (0.0_f32, 1.0_f32, 0.0_f32),
                DccRigAxis::Z => (0.0_f32, 0.0_f32, 1.0_f32),
            };
            let half = angle_rad * 0.5;
            let (sin_half, cos_half) = half.sin_cos();
            let quat = Quaternion {
                x: axis_x * sin_half,
                y: axis_y * sin_half,
                z: axis_z * sin_half,
                w: cos_half,
            };
            let rotation =
                Motor::from_quaternion(quat).map_err(|e| format!("pose rotation: {e}"))?;
            let base = skeleton
                .joint(joint)
                .ok_or_else(|| format!("joint {joint} out of range"))?
                .rest_local;
            let posed_local = base
                .compose(&rotation)
                .map_err(|e| format!("pose compose: {e}"))?;
            pose.set_local(joint, posed_local)
                .map_err(|e| format!("pose set_local: {e}"))?;
        }
        pose.update_world(skeleton)
            .map_err(|e| format!("pose update: {e}"))?;
        self.rig_pose = Some(pose);
        Ok(())
    }

    fn rig_refresh_status(&mut self, lang: Lang) {
        let Some(rig) = self.rig.as_ref() else {
            self.rig_status = lang::msg_dcc_rig_not_bound(lang);
            return;
        };
        let joint_count = rig.joint_count();
        let vertex_count = rig.vertex_count();
        let mut max_influences = 0_usize;
        let mut min_sum = 1.0_f32;
        let mut max_sum = 0.0_f32;
        for w in rig.weights() {
            let sum = w.sum();
            let mut count = 0_usize;
            for weight in w.weights {
                if weight > 0.0 {
                    count += 1;
                }
            }
            if count > max_influences {
                max_influences = count;
            }
            if sum < min_sum {
                min_sum = sum;
            }
            if sum > max_sum {
                max_sum = sum;
            }
        }
        if vertex_count == 0 {
            min_sum = 0.0;
            max_sum = 0.0;
        }
        let mode = match self.rig_mode {
            SkinningMode::Lbs => "LBS",
            SkinningMode::DualQuaternion => "DQS",
        };
        self.rig_status = lang::msg_dcc_rig_bound(
            lang,
            vertex_count,
            joint_count,
            max_influences,
            min_sum,
            max_sum,
            mode,
        );
    }

    /// Bind current DCC mesh to a skeleton using automatic weights.
    ///
    /// Does not mutate the DCC bind document. On failure, rig state is cleared
    /// and an error is returned; the document remains unchanged.
    pub fn rig_bind_auto(&mut self, skeleton: SkeletonAsset, lang: Lang) -> Result<(), String> {
        let pose = Pose::new(&skeleton);
        let options = AutoWeightOptions::default();
        match DccRig::auto_bind(&self.document, &skeleton, &pose, options) {
            Ok(rig) => {
                self.rig = Some(rig);
                self.rig_skeleton = Some(skeleton);
                self.rig_pose = Some(pose);
                self.rig_joint = 0;
                self.rig_angle_deg = 0.0;
                self.rig_error = None;
                self.ik_target_offset = [0.0, 0.0, 0.0];
                self.ik_last_status.clear();
                self.rig_refresh_status(lang);
                self.last_status = self.rig_status.clone();
                self.last_error = None;
                Ok(())
            }
            Err(err) => {
                let msg = format_dcc_rig_error(lang, &err);
                self.clear_rig_state();
                self.rig_error = Some(msg.clone());
                self.rig_status.clone_from(&msg);
                self.last_error = Some(msg.clone());
                Err(msg)
            }
        }
    }

    /// Bind using a demo skeleton (deterministic 2-4 joint chain).
    pub fn rig_bind_auto_demo(&mut self, lang: Lang) -> Result<(), String> {
        let count = self.suggested_demo_joint_count();
        let skeleton = Self::build_demo_skeleton(count)?;
        self.rig_bind_auto(skeleton, lang)
    }

    /// Reset rig pose to rest (keeps bind).
    pub fn rig_reset_pose(&mut self, lang: Lang) -> Result<(), String> {
        let Some(skeleton) = self.rig_skeleton.as_ref() else {
            let msg = lang::msg_dcc_rig_not_bound(lang);
            self.rig_error = Some(msg.clone());
            return Err(msg);
        };
        self.rig_angle_deg = 0.0;
        let pose = Pose::new(skeleton);
        self.rig_pose = Some(pose);
        self.rig_error = None;
        self.rig_refresh_status(lang);
        self.last_status = lang::msg_dcc_rig_pose_reset(lang);
        self.last_error = None;
        Ok(())
    }

    /// Change selected joint for pose control.
    pub fn rig_select_joint(&mut self, joint: usize) {
        let max = self
            .rig_skeleton
            .as_ref()
            .map_or(0, |s| s.len().saturating_sub(1));
        self.rig_joint = joint.min(max);
    }

    /// Step selected joint rotation by delta degrees and update pose.
    pub fn rig_step_angle(&mut self, delta_deg: f32, lang: Lang) -> Result<(), String> {
        if !delta_deg.is_finite() {
            return Err(lang::msg_dcc_rig_invalid_angle(lang));
        }
        let next = (self.rig_angle_deg + delta_deg).clamp(-180.0, 180.0);
        self.rig_angle_deg = next;
        self.rig_apply_current_pose().map_err(|err| {
            let msg = lang::msg_dcc_rig_pose_error(lang, &err);
            self.rig_error = Some(msg.clone());
            self.rig_status.clone_from(&msg);
            msg
        })?;
        self.rig_error = None;
        self.rig_refresh_status(lang);
        self.last_status = lang::msg_dcc_rig_pose_updated(lang, self.rig_joint, self.rig_angle_deg);
        self.last_error = None;
        Ok(())
    }

    /// Set skinning mode (LBS/DQS) for preview.
    pub fn rig_set_mode(&mut self, mode: SkinningMode, lang: Lang) {
        self.rig_mode = mode;
        if self.rig.is_some() {
            self.rig_refresh_status(lang);
        }
    }

    /// Set rotation axis and re-apply pose.
    pub fn rig_set_axis(&mut self, axis: DccRigAxis, lang: Lang) -> Result<(), String> {
        self.rig_axis = axis;
        if self.rig.is_some() {
            self.rig_apply_current_pose().map_err(|err| {
                let msg = lang::msg_dcc_rig_pose_error(lang, &err);
                self.rig_error = Some(msg.clone());
                msg
            })?;
            self.rig_refresh_status(lang);
        }
        Ok(())
    }

    /// Returns a deterministic IK chain (root-to-tip) for the selected joint.
    ///
    /// Uses the selected joint as tip and includes up to two ancestors
    /// (2-3 joints total = 1-2 bones). If the selected joint has no parent chain
    /// (e.g. root is selected), falls back to the last joint in the skeleton so
    /// a valid demo/editor chain is always available when the skeleton is linear.
    /// Returns `None` when no skeleton is bound or the skeleton has fewer than 2 joints.
    #[must_use]
    pub fn rig_ik_chain(&self) -> Option<Vec<usize>> {
        let skeleton = self.rig_skeleton.as_ref()?;
        let joint_count = skeleton.len();
        if joint_count < 2 {
            return None;
        }
        let selected = self.rig_joint.min(joint_count.saturating_sub(1));
        // Prefer a chain ending at the selected joint.
        if let Some(chain) = Self::rig_ik_chain_for_tip(skeleton, selected) {
            return Some(chain);
        }
        // Fallback: use the last joint (common for linear demo skeletons).
        let fallback_tip = joint_count.saturating_sub(1);
        if fallback_tip != selected {
            if let Some(chain) = Self::rig_ik_chain_for_tip(skeleton, fallback_tip) {
                return Some(chain);
            }
        }
        // Last resort: first two joints in order if directly parented.
        if joint_count >= 2 {
            let parent = skeleton.joint(1).and_then(|j| j.parent);
            if parent == Some(0) {
                return Some(vec![0, 1]);
            }
        }
        None
    }

    fn rig_ik_chain_for_tip(skeleton: &SkeletonAsset, tip: usize) -> Option<Vec<usize>> {
        let joint_count = skeleton.len();
        if tip >= joint_count {
            return None;
        }
        let mut chain = vec![tip];
        let mut cur = tip;
        while chain.len() < 3 {
            let parent = skeleton.joint(cur)?.parent? as usize;
            if parent >= joint_count || chain.contains(&parent) {
                break;
            }
            chain.push(parent);
            cur = parent;
        }
        if chain.len() < 2 {
            return None;
        }
        chain.reverse();
        // Verify direct-parent chain.
        for pair in chain.windows(2) {
            let parent_idx = pair[0];
            let child_idx = pair[1];
            let actual_parent = skeleton.joint(child_idx).and_then(|j| j.parent)? as usize;
            if actual_parent != parent_idx {
                return None;
            }
        }
        Some(chain)
    }

    /// Adjust IK target offset by delta on axis (0=X,1=Y,2=Z).
    pub fn rig_adjust_ik_target_offset(&mut self, axis: usize, delta: f32) {
        if axis >= 3 || !delta.is_finite() {
            return;
        }
        let next = self.ik_target_offset[axis] + delta;
        if next.is_finite() {
            self.ik_target_offset[axis] = next.clamp(-10.0, 10.0);
        }
    }

    /// Solve IK for the current chain and apply the result to the preview pose.
    ///
    /// Uses `solve_ik_pose_with_solution` (two-bone/FABRIK selected by chain
    /// length, explicit iteration/tolerance limits). The base pose is cloned by
    /// the solver; on any error the current pose/rig state is not mutated.
    pub fn rig_solve_ik(&mut self, lang: Lang) -> Result<(), String> {
        let skeleton = self.rig_skeleton.clone().ok_or_else(|| {
            let msg = lang::msg_dcc_rig_ik_no_chain(lang);
            self.rig_error = Some(msg.clone());
            self.ik_last_status.clone_from(&msg);
            msg
        })?;
        if self.rig.is_none() {
            let msg = lang::msg_dcc_rig_not_bound(lang);
            self.rig_error = Some(msg.clone());
            self.ik_last_status.clone_from(&msg);
            return Err(msg);
        }
        let chain = self.rig_ik_chain().ok_or_else(|| {
            let msg = lang::msg_dcc_rig_ik_no_chain(lang);
            self.rig_error = Some(msg.clone());
            self.ik_last_status.clone_from(&msg);
            msg
        })?;

        let mut base_pose = self
            .rig_pose
            .clone()
            .unwrap_or_else(|| Pose::new(&skeleton));
        if let Err(e) = base_pose.update_world(&skeleton) {
            let msg = lang::msg_dcc_rig_ik_error(lang, &e.to_string());
            self.rig_error = Some(msg.clone());
            self.ik_last_status.clone_from(&msg);
            return Err(msg);
        }
        let tip = *chain.last().ok_or_else(|| {
            let msg = lang::msg_dcc_rig_ik_no_chain(lang);
            self.rig_error = Some(msg.clone());
            self.ik_last_status.clone_from(&msg);
            msg
        })?;
        let end_motor = base_pose.world().get(tip).copied().ok_or_else(|| {
            let msg = lang::msg_dcc_rig_ik_error(lang, "tip joint out of range");
            self.rig_error = Some(msg.clone());
            self.ik_last_status.clone_from(&msg);
            msg
        })?;
        let end_pos = end_motor.apply_point([0.0, 0.0, 0.0]).map_err(|e| {
            let msg = lang::msg_dcc_rig_ik_error(lang, &format!("end effector: {e}"));
            self.rig_error = Some(msg.clone());
            self.ik_last_status.clone_from(&msg);
            msg
        })?;
        let target = [
            end_pos[0] + self.ik_target_offset[0],
            end_pos[1] + self.ik_target_offset[1],
            end_pos[2] + self.ik_target_offset[2],
        ];
        if target.iter().any(|v| !v.is_finite()) {
            let msg = lang::msg_dcc_rig_ik_error(lang, "target is not finite");
            self.rig_error = Some(msg.clone());
            self.ik_last_status.clone_from(&msg);
            return Err(msg);
        }

        let options = IkPoseOptions {
            solver: None, // auto: two-bone for 2 bones, FABRIK for longer
            max_iterations: 32,
            tolerance: 1.0e-3,
        };
        match solve_ik_pose_with_solution(&skeleton, &base_pose, &chain, target, None, options) {
            Ok((new_pose, solution)) => {
                // Commit only on success.
                self.rig_pose = Some(new_pose);
                self.rig_error = None;
                self.last_error = None;
                self.rig_refresh_status(lang);
                let status = lang::msg_dcc_rig_ik_solved(
                    lang,
                    solution.iterations,
                    solution.error,
                    solution.converged,
                );
                self.ik_last_status = status.clone();
                self.last_status = status;
                Ok(())
            }
            Err(e) => {
                let msg = lang::msg_dcc_rig_ik_error(lang, &e.to_string());
                self.rig_error = Some(msg.clone());
                self.ik_last_status.clone_from(&msg);
                self.last_error = Some(msg.clone());
                self.last_status.clone_from(&msg);
                Err(msg)
            }
        }
    }

    /// Reset IK target offset and pose to bind/rest.
    pub fn rig_reset_ik_pose(&mut self, lang: Lang) -> Result<(), String> {
        self.ik_target_offset = [0.0, 0.0, 0.0];
        self.ik_last_status.clear();
        self.rig_reset_pose(lang)
    }

    /// Build deformed preview mesh and record a rig error on failure.
    ///
    /// On success returns the deformed preview. On failure (e.g. mesh changed
    /// after bind) keeps the bind document intact, stores a status/error, and
    /// returns `None` so the caller can fall back to the original preview.
    pub fn rig_preview_document_checked(
        &mut self,
        lang: Lang,
    ) -> Option<threetone::mesh_edit::EditableMesh> {
        let rig = self.rig.as_ref()?;
        let skeleton = self.rig_skeleton.as_ref()?;
        let pose = self.rig_pose.as_ref()?;
        match rig.deform_document_preview(&self.document, skeleton, pose, self.rig_mode) {
            Ok(mesh) => Some(mesh),
            Err(err) => {
                let msg = format_dcc_rig_error(lang, &err);
                self.rig_error = Some(msg.clone());
                self.rig_status = msg;
                None
            }
        }
    }

    /// Human-readable rig status for panel.
    #[must_use]
    pub fn rig_status_line(&self, lang: Lang) -> String {
        if let Some(err) = &self.rig_error {
            return err.clone();
        }
        if self.rig_status.is_empty() {
            return lang::msg_dcc_rig_not_bound(lang);
        }
        self.rig_status.clone()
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

fn format_dcc_rig_error(_lang: Lang, err: &DccRigError) -> String {
    // DccRigError Display is already localized-ish but may be garbled in some builds;
    // keep it explicit and stable for the editor UI/log.
    err.to_string()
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

/// Canonical path for the DCC rig sidecar (OGON, deterministic).
///
/// Stored next to the DCC mesh document as `scenes/mesh.rig.ogon`.
#[must_use]
pub fn dcc_rig_path(project_dir: &Path) -> PathBuf {
    project_dir.join("scenes").join(DCC_RIG_FILE_NAME)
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

fn default_face_palette() -> Vec<[f32; 4]> {
    vec![
        [0.90, 0.35, 0.35, 1.0],
        [0.35, 0.75, 0.45, 1.0],
        [0.35, 0.55, 0.95, 1.0],
        [0.95, 0.80, 0.30, 1.0],
        [0.80, 0.45, 0.90, 1.0],
        [0.30, 0.85, 0.85, 1.0],
        [0.95, 0.60, 0.35, 1.0],
        [0.75, 0.75, 0.78, 1.0],
    ]
}

pub fn face_palette_for_preset(preset: u8) -> Vec<[f32; 4]> {
    match preset % 3 {
        1 => vec![
            [0.98, 0.90, 0.72, 1.0],
            [0.95, 0.65, 0.35, 1.0],
            [0.85, 0.35, 0.25, 1.0],
            [0.55, 0.20, 0.15, 1.0],
            [0.35, 0.22, 0.18, 1.0],
        ],
        2 => vec![
            [0.78, 0.92, 1.00, 1.0],
            [0.35, 0.70, 0.95, 1.0],
            [0.20, 0.45, 0.80, 1.0],
            [0.16, 0.28, 0.55, 1.0],
            [0.10, 0.16, 0.28, 1.0],
        ],
        _ => default_face_palette(),
    }
}

fn sanitize_file_stem(input: &str) -> String {
    let mut out = String::new();
    for ch in input.chars() {
        let ok = ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' || ch == '.';
        if ok {
            out.push(ch);
        } else {
            out.push('_');
        }
        if out.len() >= 64 {
            break;
        }
    }
    let trimmed = out.trim_matches(|c: char| c == '.' || c == '_' || c == '-');
    if trimmed.is_empty() {
        "dcc_mesh".to_owned()
    } else {
        trimmed.to_owned()
    }
}
pub fn write_atomic(path: &Path, text: &str) -> Result<(), String> {
    write_atomic_bytes(path, text.as_bytes())
}

pub fn write_atomic_bytes(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let parent = path
        .parent()
        .ok_or_else(|| format!("invalid DCC path: '{}'", path.display()))?;
    fs::create_dir_all(parent)
        .map_err(|e| format!("failed to create dir '{}': {e}", parent.display()))?;
    let counter = DCC_SAVE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let temp = temp_sibling_path(path, counter)?;
    fs::write(&temp, bytes)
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
    build_mesh_preview_mesh(doc.mesh(), yaw, pitch, zoom)
}

#[must_use]
pub fn build_mesh_preview_mesh(
    mesh: &threetone::mesh_edit::EditableMesh,
    yaw: f32,
    pitch: f32,
    zoom: f32,
) -> MeshPreview {
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut id_to_index: std::collections::BTreeMap<VertexId, usize> =
        std::collections::BTreeMap::new();
    for (id, v) in mesh.vertices() {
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
    for (_, edge) in mesh.edges() {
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

    #[test]
    fn project_uvs_box_and_ogon_roundtrip_preserves_uv() {
        let dir = temp_dir("uv_roundtrip");
        let mut state = DccWorkspaceState::new(&dir);
        state.primitive = DccPrimitiveKind::Box;
        state.create_primitive(true, Lang::Ru).expect("create");
        state.uv_projection = DccUvProjectionKind::Box;
        state.project_uvs(Lang::Ru).expect("project");
        let mut saw_nonzero = false;
        for (_id, v) in state.document.mesh().vertices() {
            assert!(v.uv[0].is_finite() && v.uv[1].is_finite());
            if v.uv[0].abs() > 0.0001 || v.uv[1].abs() > 0.0001 {
                saw_nonzero = true;
            }
        }
        assert!(saw_nonzero);
        state.save_to_project(&dir, Lang::Ru).expect("save");
        let mut loaded = DccWorkspaceState::new(&dir);
        let ok = loaded.load_from_project(&dir, Lang::Ru).expect("load");
        assert!(ok);
        let a: Vec<_> = state
            .document
            .mesh()
            .vertices()
            .map(|(id, v)| (id, v.uv))
            .collect();
        let b: Vec<_> = loaded
            .document
            .mesh()
            .vertices()
            .map(|(id, v)| (id, v.uv))
            .collect();
        assert_eq!(a, b);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn bake_sources_write_png_deterministically_and_non_empty() {
        let dir = temp_dir("bake");
        fs::create_dir_all(&dir).expect("mkdir");
        let mut state = DccWorkspaceState::new(&dir);
        state.primitive = DccPrimitiveKind::Box;
        state.create_primitive(true, Lang::Ru).expect("create");
        state.uv_projection = DccUvProjectionKind::Box;
        state.project_uvs(Lang::Ru).expect("project uv");

        for (kind, name) in [
            (DccBakeSourceKind::Checker, "checker"),
            (DccBakeSourceKind::GradientU, "grad_u"),
            (DccBakeSourceKind::FacePalette, "face"),
        ] {
            state.bake_source = kind;
            state.bake_size = DccBakeSizeKind::S128;
            state.bake_padding_px = 2;
            let out = state.bake_texture_to_project(&dir, Lang::Ru).expect(name);
            assert!(out.exists(), "{name} missing");
            let bytes = fs::read(&out).expect("read png");
            assert!(bytes.len() > 64, "{name} png too small");
            assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
            let decoded = threetone::image::decode_png(&bytes).expect("decode png");
            assert_eq!(decoded.width, 128);
            assert_eq!(decoded.height, 128);
            let non_bg = decoded
                .rgba8
                .chunks_exact(4)
                .filter(|px| px[3] != 0)
                .count();
            assert!(non_bg > 0, "{name} has no filled pixels");

            // Determinism: bake again -> same bytes.
            let out2 = state.bake_texture_to_project(&dir, Lang::Ru).expect(name);
            let bytes2 = fs::read(&out2).expect("read2");
            assert_eq!(bytes, bytes2, "{name} not deterministic");
            assert_eq!(out, out2);
        }
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn uv_and_bake_errors_do_not_mutate_document() {
        let dir = temp_dir("uv_err");
        fs::create_dir_all(&dir).expect("mkdir");
        let mut state = DccWorkspaceState::new(&dir);
        state.primitive = DccPrimitiveKind::Box;
        state.create_primitive(true, Lang::Ru).expect("create");
        let before = state.document.to_ogon_string().expect("serialize");
        let dirty_before = state.dirty;

        // Invalid UV options: NaN scale.
        state.uv_scale = f32::NAN;
        let err = state.project_uvs(Lang::Ru).expect_err("must fail");
        assert!(!err.is_empty());
        assert!(state.last_error.is_some());
        let after = state.document.to_ogon_string().expect("serialize");
        assert_eq!(before, after, "document mutated on UV error");
        assert_eq!(dirty_before, state.dirty);

        // Restore valid options, then force bake error via invalid padding.
        state.uv_scale = 1.0;
        state.project_uvs(Lang::Ru).expect("project");
        let before_bake = state.document.to_ogon_string().expect("serialize");
        state.bake_padding_px = 10_000;
        let bake_err = state
            .bake_texture_to_project(&dir, Lang::Ru)
            .expect_err("bake must fail");
        assert!(!bake_err.is_empty());
        let after_bake = state.document.to_ogon_string().expect("serialize");
        assert_eq!(before_bake, after_bake, "document mutated on bake error");
        assert!(state.last_error.is_some());
        let _ = fs::remove_dir_all(dir);
    }

    fn demo_skeleton_2() -> threetone::skeleton::SkeletonAsset {
        DccWorkspaceState::build_demo_skeleton(2).expect("demo skeleton")
    }

    #[test]
    fn rig_bind_auto_box_and_plane_preview_changes_but_doc_unchanged() {
        let dir = temp_dir("rig_bind");
        let mut state = DccWorkspaceState::new(&dir);
        for kind in [DccPrimitiveKind::Box, DccPrimitiveKind::Plane] {
            state.primitive = kind;
            state.create_primitive(true, Lang::Ru).expect("create");
            let bind_doc = state.document.to_ogon_string().expect("serialize bind");
            let skeleton = demo_skeleton_2();
            state.rig_bind_auto(skeleton, Lang::Ru).expect("bind");
            assert!(state.rig.is_some());
            assert!(state.rig_error.is_none());
            let status = state.rig_status_line(Lang::Ru);
            assert!(
                status.contains("2"),
                "status should mention joint count: {status}"
            );

            let before = build_mesh_preview(
                &state.document,
                state.preview_yaw,
                state.preview_pitch,
                state.preview_zoom,
            );
            state.rig_step_angle(35.0, Lang::Ru).expect("angle");
            let deformed = state
                .rig_preview_document_checked(Lang::Ru)
                .expect("deformed preview");
            let after = build_mesh_preview_mesh(
                &deformed,
                state.preview_yaw,
                state.preview_pitch,
                state.preview_zoom,
            );
            assert_eq!(before.points.len(), after.points.len());
            let moved = before.points.iter().zip(after.points.iter()).any(|(a, b)| {
                (a.x - b.x).abs() > 0.001
                    || (a.y - b.y).abs() > 0.001
                    || (a.depth - b.depth).abs() > 0.001
            });
            assert!(moved, "preview should move after pose change for {kind:?}");

            let bind_doc_after = state
                .document
                .to_ogon_string()
                .expect("serialize bind after");
            assert_eq!(
                bind_doc, bind_doc_after,
                "bind document mutated for {kind:?}"
            );
        }
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn rig_lbs_dqs_are_finite_and_different() {
        let dir = temp_dir("rig_modes");
        let mut state = DccWorkspaceState::new(&dir);
        state.primitive = DccPrimitiveKind::Cylinder;
        state.create_primitive(true, Lang::Ru).expect("create");
        let skeleton = DccWorkspaceState::build_demo_skeleton(4).expect("demo skeleton");
        state.rig_bind_auto(skeleton, Lang::Ru).expect("bind");
        state.rig_select_joint(1);
        state.rig_step_angle(90.0, Lang::Ru).expect("angle");

        state.rig_set_mode(SkinningMode::Lbs, Lang::En);
        let lbs = state.rig_preview_document_checked(Lang::En).expect("lbs");
        let lbs_status = state.rig_status_line(Lang::En);
        state.rig_set_mode(SkinningMode::DualQuaternion, Lang::En);
        let dqs = state.rig_preview_document_checked(Lang::En).expect("dqs");
        let dqs_status = state.rig_status_line(Lang::En);

        let lbs_pos: Vec<[f32; 3]> = lbs.vertices().map(|(_, v)| v.position).collect();
        let dqs_pos: Vec<[f32; 3]> = dqs.vertices().map(|(_, v)| v.position).collect();
        assert_eq!(lbs_pos.len(), dqs_pos.len());
        assert!(lbs_pos.iter().flatten().all(|v| v.is_finite()));
        assert!(dqs_pos.iter().flatten().all(|v| v.is_finite()));
        assert!(lbs_status.contains("LBS"));
        assert!(dqs_status.contains("DQS"));
        let diff = lbs_pos.iter().zip(dqs_pos.iter()).any(|(a, b)| {
            (a[0] - b[0]).abs() > 0.00001
                || (a[1] - b[1]).abs() > 0.00001
                || (a[2] - b[2]).abs() > 0.00001
        });
        assert!(diff, "LBS and DQS should differ for rotated pose");
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn rig_errors_do_not_panic_and_do_not_mutate_document() {
        let dir = temp_dir("rig_err");
        let mut state = DccWorkspaceState::new(&dir);
        state.primitive = DccPrimitiveKind::Box;
        state.create_primitive(true, Lang::Ru).expect("create");
        let before = state.document.to_ogon_string().expect("serialize");

        // No skeleton / invalid skeleton (empty) should be reported, not panic.
        let empty = threetone::skeleton::SkeletonAsset::from_rest_pose(Vec::new());
        assert!(empty.is_err());

        // Pose/reset without bind reports error.
        let err = state.rig_reset_pose(Lang::Ru).expect_err("no bind");
        assert!(!err.is_empty());
        assert!(state.rig_error.is_some());

        // Bind, then mutate mesh => rig invalidated; preview checked is safe.
        state
            .rig_bind_auto(demo_skeleton_2(), Lang::En)
            .expect("bind");
        state.rig_step_angle(20.0, Lang::En).expect("angle");
        let _ = state
            .extrude_selected(Lang::En)
            .expect("extrude mutates mesh");
        let preview = state.rig_preview_document_checked(Lang::En);
        assert!(preview.is_none());
        assert!(state.rig.is_none(), "mesh mutation should invalidate rig");

        let after = state.document.to_ogon_string().expect("serialize after");
        assert!(after.contains("3tone.ga.dcc.mesh"));
        assert_ne!(before, after, "extrude should have changed document");
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn rig_status_line_ru_en() {
        let dir = temp_dir("rig_lang");
        let mut state = DccWorkspaceState::new(&dir);
        state.primitive = DccPrimitiveKind::Plane;
        state.create_primitive(true, Lang::En).expect("create");
        let ru = state.rig_status_line(Lang::Ru);
        let en = state.rig_status_line(Lang::En);
        assert!(!ru.is_empty());
        assert!(!en.is_empty());
        state
            .rig_bind_auto(demo_skeleton_2(), Lang::En)
            .expect("bind");
        let bound_en = state.rig_status_line(Lang::En);
        let bound_ru = state.rig_status_line(Lang::Ru);
        assert!(bound_en.to_lowercase().contains("rig") || bound_en.contains("LBS"));
        assert!(bound_ru.contains("Риг") || bound_ru.contains("LBS"));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn rig_save_load_roundtrip_and_errors_do_not_mutate() {
        let dir = temp_dir("rig_save_load");
        fs::create_dir_all(dir.join("scenes")).expect("mkdir scenes");
        let mut state = DccWorkspaceState::new(&dir);
        state.primitive = DccPrimitiveKind::Box;
        state.create_primitive(true, Lang::Ru).expect("create");
        state.rig_bind_auto_demo(Lang::Ru).expect("bind demo rig");

        let before_rig = state
            .rig
            .as_ref()
            .expect("rig bound")
            .to_ogon_string()
            .expect("rig ogon");
        let before_doc = state.document.to_ogon_string().expect("doc ogon");

        state.save_rig_to_project(&dir, Lang::Ru).expect("save rig");
        let rig_path = dcc_rig_path(&dir);
        assert!(rig_path.exists(), "rig file should exist");
        let saved_text = fs::read_to_string(&rig_path).expect("read rig");
        assert!(saved_text.contains("3tone.ga.dcc.rig"));

        // Load into a fresh state with same mesh+skeleton.
        let mut loaded = DccWorkspaceState::new(&dir);
        loaded.primitive = DccPrimitiveKind::Box;
        loaded.create_primitive(true, Lang::Ru).expect("create");
        loaded
            .rig_bind_auto_demo(Lang::Ru)
            .expect("bind demo rig for load");
        loaded
            .load_rig_from_project(&dir, Lang::Ru)
            .expect("load rig");
        let loaded_rig = loaded
            .rig
            .as_ref()
            .expect("loaded rig")
            .to_ogon_string()
            .expect("loaded ogon");
        assert_eq!(before_rig, loaded_rig);

        // Broken OGON should fail and not mutate current rig.
        fs::write(&rig_path, "not ogon at all").expect("write broken");
        let err = loaded.load_rig_from_project(&dir, Lang::Ru).unwrap_err();
        assert!(!err.is_empty());
        let after_err = loaded
            .rig
            .as_ref()
            .expect("rig still present")
            .to_ogon_string()
            .expect("ogon");
        assert_eq!(after_err, loaded_rig, "broken load must not mutate rig");

        // JSON must be rejected and not mutate.
        fs::write(&rig_path, "{\n  \"oops\": true\n}\n").expect("write json");
        let err = loaded.load_rig_from_project(&dir, Lang::En).unwrap_err();
        let lower = err.to_lowercase();
        assert!(lower.contains("json") || lower.contains("ogon") || lower.contains("format"));
        let after_json = loaded
            .rig
            .as_ref()
            .expect("rig still present")
            .to_ogon_string()
            .expect("ogon");
        assert_eq!(after_json, loaded_rig, "JSON load must not mutate rig");

        // Missing file is an error and does not mutate.
        fs::remove_file(&rig_path).expect("remove rig");
        let err = loaded.load_rig_from_project(&dir, Lang::En).unwrap_err();
        assert!(!err.is_empty());
        let after_missing = loaded
            .rig
            .as_ref()
            .expect("rig still present")
            .to_ogon_string()
            .expect("ogon");
        assert_eq!(
            after_missing, loaded_rig,
            "missing load must not mutate rig"
        );

        // Document must remain unchanged through rig save/load errors.
        let after_doc = loaded.document.to_ogon_string().expect("doc ogon after");
        assert_eq!(before_doc, after_doc);

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn rig_ik_solve_demo_chain_converges_and_errors_without_mutation() {
        let dir = temp_dir("rig_ik");
        let mut state = DccWorkspaceState::new(&dir);
        state.primitive = DccPrimitiveKind::Box;
        state.create_primitive(true, Lang::En).expect("create");
        state.rig_bind_auto_demo(Lang::En).expect("bind demo");

        let chain = state.rig_ik_chain().expect("ik chain");
        assert!(chain.len() >= 2);
        let before_pose = state.rig_pose.clone().expect("pose");
        let before_doc = state.document.to_ogon_string().expect("doc");

        // Small reachable offset.
        state.ik_target_offset = [0.05, 0.0, 0.0];
        state.rig_solve_ik(Lang::En).expect("ik solve");
        let status = state.ik_last_status.clone();
        assert!(status.to_lowercase().contains("converged") || status.contains("IK"));
        assert!(state.rig_error.is_none(), "solve should clear rig error");

        // End effector should be near target (within tolerance-ish).
        let skel = state.rig_skeleton.clone().expect("skeleton");
        let pose = state.rig_pose.clone().expect("pose after solve");
        let mut pose_check = pose;
        pose_check.update_world(&skel).expect("update world");
        let tip = *chain.last().expect("tip");
        let end = pose_check.world()[tip]
            .apply_point([0.0, 0.0, 0.0])
            .expect("end");
        // Verify pose actually changed and end is finite.
        assert!(end.iter().all(|v| v.is_finite()));
        let before_world = {
            let mut p = before_pose.clone();
            p.update_world(&skel).expect("before world");
            p.world()[tip]
                .apply_point([0.0, 0.0, 0.0])
                .expect("before end")
        };
        let moved = (end[0] - before_world[0]).abs()
            + (end[1] - before_world[1]).abs()
            + (end[2] - before_world[2]).abs();
        assert!(moved > 0.0001, "IK should move end effector, moved={moved}");

        // Unreachable target: should not panic or partially mutate into invalid state.
        let pose_before_unreachable = state.rig_pose.clone().expect("pose");
        state.ik_target_offset = [100.0, 100.0, 100.0];
        let result = state.rig_solve_ik(Lang::Ru);
        // Either Ok (extended, converged=false) or Err — both acceptable as long as no panic/mutation corruption.
        match result {
            Ok(()) => {
                assert!(!state.ik_last_status.is_empty());
                let p = state.rig_pose.as_ref().expect("pose still present");
                let mut p2 = p.clone();
                p2.update_world(&skel)
                    .expect("pose still valid after unreachable");
            }
            Err(e) => {
                assert!(!e.is_empty());
                let p = state.rig_pose.as_ref().expect("pose still present");
                let a = p.world();
                let b = pose_before_unreachable.world();
                assert_eq!(a.len(), b.len());
            }
        }

        // Reset IK/pose restores rest.
        state.rig_reset_ik_pose(Lang::En).expect("reset ik");
        assert_eq!(state.ik_target_offset, [0.0, 0.0, 0.0]);
        let reset_pose = state.rig_pose.clone().expect("reset pose");
        let mut rp = reset_pose;
        rp.update_world(&skel).expect("reset world");
        let end_reset = rp.world()[tip]
            .apply_point([0.0, 0.0, 0.0])
            .expect("end reset");
        let diff = (end_reset[0] - before_world[0]).abs()
            + (end_reset[1] - before_world[1]).abs()
            + (end_reset[2] - before_world[2]).abs();
        assert!(
            diff < 1.0e-3,
            "reset should restore rest end effector, diff={diff}"
        );

        // Bind document unchanged.
        let after_doc = state.document.to_ogon_string().expect("doc after");
        assert_eq!(before_doc, after_doc);

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn rig_ik_errors_and_preview_changes_without_mutating_bind() {
        let dir = temp_dir("rig_ik_err");
        let mut state = DccWorkspaceState::new(&dir);
        state.primitive = DccPrimitiveKind::Box;
        state.create_primitive(true, Lang::En).expect("create");

        // No skeleton/chain.
        let err = state.rig_solve_ik(Lang::En).unwrap_err();
        assert!(!err.is_empty());
        assert!(state.rig.is_none(), "no rig should be created by failed IK");

        // Bind then solve.
        state.rig_bind_auto_demo(Lang::En).expect("bind");
        let before_doc = state.document.to_ogon_string().expect("doc");
        let before_preview = build_mesh_preview(
            &state.document,
            state.preview_yaw,
            state.preview_pitch,
            state.preview_zoom,
        );

        state.ik_target_offset = [0.1, 0.0, 0.0];
        state.rig_solve_ik(Lang::En).expect("solve");
        let deformed = state
            .rig_preview_document_checked(Lang::En)
            .expect("deformed preview");
        let after_preview = build_mesh_preview_mesh(
            &deformed,
            state.preview_yaw,
            state.preview_pitch,
            state.preview_zoom,
        );

        // Preview should change (pose changed).
        assert_eq!(before_preview.points.len(), after_preview.points.len());
        let mut any_diff = false;
        for (a, b) in before_preview
            .points
            .iter()
            .zip(after_preview.points.iter())
        {
            if (a.x - b.x).abs() > 0.001 || (a.y - b.y).abs() > 0.001 {
                any_diff = true;
                break;
            }
        }
        assert!(
            any_diff,
            "IK/deformed preview should differ from bind preview"
        );

        // Bind document unchanged.
        let after_doc = state.document.to_ogon_string().expect("doc after");
        assert_eq!(before_doc, after_doc);

        let _ = fs::remove_dir_all(dir);
    }
}
