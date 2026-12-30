"""Build the armored cat-knight rig and export a rigged FBX with Blender.

T-062h, stage A. Run headless from the repository root:

    blender -b --factory-startup -P 3tone/tools/blender/rig_cat.py -- [options]

Options (everything after ``--``):
    --obj PATH       source OBJ (default: 3tone/examples/3d/cat_obj/*.obj)
    --out PATH       output FBX (default: 3tone/examples/3d/cat_rigged.fbx)
    --albedo PATH    output 1024x1024 albedo PNG
                     (default: 3tone/examples/3d/cat_rigged_albedo.png)
    --albedo-src PATH source albedo PNG
                     (default: 3tone/examples/3d/cat_obj/texture_pbr_20260108.png)
    --shots-dir DIR  directory for preview screenshots (default:
                     %TEMP%/opencode/gui/shots)
    --skip-render    do not render preview screenshots
    --skip-albedo    do not generate the downscaled albedo

The script is deterministic: no randomness, fixed bone layout, fixed weight
falloff, fixed animation curves. It validates its inputs and exits with a
non-zero status and a clear message when a precondition or postcondition fails.

Coordinate conventions:
    * Blender is Z-up; the cat faces -Y, height is 1.075 m, feet at z = 0.
    * Character left is +X (``*_l`` bones), right is -X (``*_r`` bones).
    * The exported FBX uses -Z forward / Y up (binary 7400), matching cat.fbx.

The mesh material is exported without textures (only the diffuse colour); the
separate ``cat_rigged_albedo.png`` is generated for the demo/engine.
"""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion, Vector

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

FPS = 30
IDLE_FRAMES = 61  # 2.0 s loop, frame 1 == frame 61
WALK_FRAMES = 31  # 1.0 s loop, frame 1 == frame 31
IDLE_KEY_STEP = 5
WALK_KEY_STEP = 3

EXPECTED_HEIGHT = (1.0, 1.15)
MAX_INFLUENCES = 4
MIN_WEIGHT = 0.005
DIST_EPS = 0.01  # metres, clamps the inverse-distance falloff

# Bone layout in Blender space (Z up, character faces -Y, left = +X).
# name: (head, tail, parent, connected, deform)
BONES = [
    ("root", (0.0, 0.0, 0.0), (0.0, 0.0, 0.10), None, False, False),
    ("hips", (0.0, 0.01, 0.42), (0.0, 0.01, 0.52), "root", False, True),
    ("spine", (0.0, 0.01, 0.52), (0.0, 0.01, 0.62), "hips", True, True),
    ("chest", (0.0, 0.01, 0.62), (0.0, 0.01, 0.74), "spine", True, True),
    ("neck", (0.0, 0.0, 0.74), (0.0, 0.0, 0.80), "chest", True, True),
    ("head", (0.0, 0.0, 0.80), (0.0, 0.0, 1.00), "neck", True, True),
    # Left arm (+X), rest T-pose slightly below horizontal, as in the mesh.
    ("shoulder_l", (0.05, 0.0, 0.68), (0.19, 0.0, 0.64), "chest", False, True),
    ("upper_arm_l", (0.19, 0.0, 0.64), (0.33, 0.005, 0.60), "shoulder_l", True, True),
    ("forearm_l", (0.33, 0.005, 0.60), (0.43, 0.0, 0.58), "upper_arm_l", True, True),
    ("hand_l", (0.43, 0.0, 0.58), (0.51, 0.0, 0.565), "forearm_l", True, True),
    # Right arm (-X).
    ("shoulder_r", (-0.05, 0.0, 0.68), (-0.19, 0.0, 0.64), "chest", False, True),
    ("upper_arm_r", (-0.19, 0.0, 0.64), (-0.33, 0.005, 0.60), "shoulder_r", True, True),
    ("forearm_r", (-0.33, 0.005, 0.60), (-0.43, 0.0, 0.58), "upper_arm_r", True, True),
    ("hand_r", (-0.43, 0.0, 0.58), (-0.51, 0.0, 0.565), "forearm_r", True, True),
    # Left leg (+X).
    ("thigh_l", (0.125, 0.005, 0.44), (0.12, -0.005, 0.24), "hips", False, True),
    ("shin_l", (0.12, -0.005, 0.24), (0.125, -0.005, 0.08), "thigh_l", True, True),
    ("foot_l", (0.125, -0.005, 0.08), (0.125, -0.10, 0.02), "shin_l", True, True),
    # Right leg (-X).
    ("thigh_r", (-0.125, 0.005, 0.44), (-0.12, -0.005, 0.24), "hips", False, True),
    ("shin_r", (-0.12, -0.005, 0.24), (-0.125, -0.005, 0.08), "thigh_r", True, True),
    ("foot_r", (-0.125, -0.005, 0.08), (-0.125, -0.10, 0.02), "shin_r", True, True),
    # Tail (curls up behind the cat, at +Y).
    ("tail_1", (0.0, 0.13, 0.30), (0.0, 0.28, 0.18), "hips", False, True),
    ("tail_2", (0.0, 0.28, 0.18), (0.0, 0.40, 0.15), "tail_1", True, True),
]

ARMATURE_OBJECT_NAME = "CatRig"
ARMATURE_DATA_NAME = "CatRigData"
MESH_OBJECT_NAME = "CatKnight"
MESH_DATA_NAME = "CatKnightMesh"


def log(message: str) -> None:
    print(f"[rig_cat] {message}", flush=True)


def fail(message: str) -> "NoReturn":  # type: ignore[name-defined]
    print(f"[rig_cat] ERROR: {message}", file=sys.stderr, flush=True)
    raise SystemExit(1)


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------


def parse_args(argv: list[str]) -> dict:
    script_dir = Path(__file__).resolve().parent
    engine_dir = script_dir.parents[1]  # <repo>/3tone
    repo_root = engine_dir.parent
    temp_root = Path(
        os.environ.get("TEMP") or os.environ.get("TMP") or "/tmp"
    ).resolve()
    opts = {
        "obj": engine_dir / "examples" / "3d" / "cat_obj" / "23779af9a5dbf9f1602a0d31516c252d.obj",
        "out": engine_dir / "examples" / "3d" / "cat_rigged.fbx",
        "albedo": engine_dir / "examples" / "3d" / "cat_rigged_albedo.png",
        "albedo_src": engine_dir / "examples" / "3d" / "cat_obj" / "texture_pbr_20260108.png",
        "shots_dir": temp_root / "opencode" / "gui" / "shots",
        "render": True,
        "albedo_enabled": True,
        "repo_root": repo_root,
    }
    value_keys = {
        "--obj": "obj",
        "--out": "out",
        "--albedo": "albedo",
        "--albedo-src": "albedo_src",
        "--shots-dir": "shots_dir",
    }
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--":
            i += 1
            continue
        if arg in value_keys:
            if i + 1 >= len(argv):
                fail(f"option {arg} requires a value")
            opts[value_keys[arg]] = Path(argv[i + 1])
            i += 2
            continue
        if arg == "--skip-render":
            opts["render"] = False
            i += 1
            continue
        if arg == "--skip-albedo":
            opts["albedo_enabled"] = False
            i += 1
            continue
        if arg in ("-h", "--help"):
            print(__doc__)
            raise SystemExit(0)
        fail(f"unknown option: {arg}")
    for key in ("obj", "out", "albedo", "albedo_src", "shots_dir"):
        opts[key] = Path(opts[key]).resolve()
    return opts


# ---------------------------------------------------------------------------
# Scene setup and mesh import
# ---------------------------------------------------------------------------


def reset_scene() -> bpy.types.Scene:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.render.fps_base = 1.0
    scene.frame_start = 1
    scene.frame_end = IDLE_FRAMES
    scene.frame_set(1)
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    return scene


def import_cat(obj_path: Path) -> bpy.types.Object:
    if not obj_path.is_file():
        fail(f"source OBJ not found: {obj_path}")
    log(f"importing OBJ: {obj_path}")
    started = time.perf_counter()
    if hasattr(bpy.ops.wm, "obj_import"):
        bpy.ops.wm.obj_import(filepath=str(obj_path))
    elif hasattr(bpy.ops.import_scene, "obj"):
        bpy.ops.import_scene.obj(filepath=str(obj_path))
    else:
        fail("no OBJ importer operator available in this Blender build")
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if len(meshes) != 1:
        fail(f"expected exactly one mesh from {obj_path}, got {len(meshes)}")
    mesh_obj = meshes[0]
    for other in list(bpy.context.scene.objects):
        if other is not mesh_obj:
            bpy.data.objects.remove(other, do_unlink=True)

    # Apply the OBJ importer's axis-conversion rotation so the object transform
    # is identity (scale 1, rotation 0) before export.
    bpy.ops.object.select_all(action="DESELECT")
    mesh_obj.select_set(True)
    bpy.context.view_layer.objects.active = mesh_obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    mesh_obj.name = MESH_OBJECT_NAME
    mesh_obj.data.name = MESH_DATA_NAME
    mesh_obj.location = (0.0, 0.0, 0.0)
    mesh_obj.rotation_euler = (0.0, 0.0, 0.0)
    mesh_obj.scale = (1.0, 1.0, 1.0)

    me = mesh_obj.data
    if len(me.vertices) == 0 or len(me.polygons) == 0:
        fail("imported mesh is empty")
    if len(me.materials) != 1:
        log(f"warning: expected 1 material, got {len(me.materials)}")
    log(
        f"imported {len(me.vertices)} vertices, {len(me.polygons)} polygons, "
        f"{sum(len(p.vertices) for p in me.polygons)} polygon corners in "
        f"{time.perf_counter() - started:.2f}s"
    )

    coords = vertex_coords(me)
    zmin = float(coords[:, 2].min())
    zmax = float(coords[:, 2].max())
    xmin = float(coords[:, 0].min())
    xmax = float(coords[:, 0].max())
    log(
        "bbox (Blender Z-up): "
        f"x[{xmin:.3f}, {xmax:.3f}] y[{coords[:, 1].min():.3f}, {coords[:, 1].max():.3f}] "
        f"z[{zmin:.3f}, {zmax:.3f}]"
    )
    height = zmax - zmin
    if not (EXPECTED_HEIGHT[0] <= height <= EXPECTED_HEIGHT[1]):
        fail(f"unexpected character height {height:.3f} m (expected ~1.075 m)")
    if abs(zmin) > 0.02:
        fail(f"character is not standing on the ground: z_min={zmin:.4f}")
    # T-pose sanity: arms must span clearly wider than the body.
    if xmax < 0.40 or xmin > -0.40:
        fail(f"character does not look like a T-pose (x span {xmin:.3f}..{xmax:.3f})")
    return mesh_obj


def vertex_coords(me: bpy.types.Mesh) -> np.ndarray:
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    return co.reshape(-1, 3).astype(np.float64)


def strip_material_textures(mesh_obj: bpy.types.Object) -> None:
    """Keep the material but drop image textures so the FBX stays small.

    The 8K PNGs live next to the OBJ; they are not embedded or referenced by
    the rigged FBX. The engine uses the separate 1024x1024 albedo instead.
    """
    removed = 0
    for mat in mesh_obj.data.materials:
        if mat is None:
            continue
        mat.diffuse_color = (0.8, 0.8, 0.8, 1.0)
        if mat.node_tree is not None:
            nt = mat.node_tree
            for node in list(nt.nodes):
                if node.type in {
                    "TEX_IMAGE",
                    "TEX_COORD",
                    "MAPPING",
                    "NORMAL_MAP",
                    "SEPARATE_COLOR",
                    "SEPRGB",
                    "SEPARATE_RGB",
                    "SEPARATE_XYZ",
                }:
                    nt.nodes.remove(node)
                    removed += 1
            for node in nt.nodes:
                if node.type == "BSDF_PRINCIPLED":
                    node.inputs["Base Color"].default_value = (0.8, 0.8, 0.8, 1.0)
                    node.inputs["Metallic"].default_value = 0.0
                    node.inputs["Roughness"].default_value = 0.65
    for img in list(bpy.data.images):
        if img.users == 0:
            bpy.data.images.remove(img)
    log(f"stripped {removed} texture helper nodes from material; FBX will have no images")


# ---------------------------------------------------------------------------
# Armature
# ---------------------------------------------------------------------------


def build_armature(scene: bpy.types.Scene) -> bpy.types.Object:
    arm_data = bpy.data.armatures.new(ARMATURE_DATA_NAME)
    arm_obj = bpy.data.objects.new(ARMATURE_OBJECT_NAME, arm_data)
    scene.collection.objects.link(arm_obj)
    arm_obj.location = (0.0, 0.0, 0.0)
    arm_obj.rotation_euler = (0.0, 0.0, 0.0)
    arm_obj.scale = (1.0, 1.0, 1.0)
    arm_obj.show_in_front = True
    arm_data.display_type = "OCTAHEDRAL"

    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    for name, head, tail, parent, connected, deform in BONES:
        eb = arm_data.edit_bones.new(name)
        eb.head = head
        eb.tail = tail
        eb.roll = 0.0
        eb.use_deform = deform
        if parent is not None:
            eb.parent = arm_data.edit_bones[parent]
            eb.use_connect = connected
    bpy.ops.object.mode_set(mode="OBJECT")

    if len(arm_data.bones) != len(BONES):
        fail(f"bone count mismatch: {len(arm_data.bones)} != {len(BONES)}")
    deform_count = sum(1 for b in arm_data.bones if b.use_deform)
    log(f"created armature '{arm_obj.name}' with {len(BONES)} bones ({deform_count} deform)")
    return arm_obj


# ---------------------------------------------------------------------------
# Deterministic skin weights
# ---------------------------------------------------------------------------


def smoothstep(edge0: float, edge1: float, values: np.ndarray) -> np.ndarray:
    t = np.clip((values - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def mesh_island_roots(me: bpy.types.Mesh) -> np.ndarray:
    """Connected-component id (root vertex index) for every mesh vertex."""
    count = len(me.vertices)
    edge_count = len(me.edges)
    edges = np.empty(edge_count * 2, dtype=np.int32)
    me.edges.foreach_get("vertices", edges)
    edges = edges.reshape(-1, 2)
    parent = np.arange(count, dtype=np.int32)
    for i in range(edge_count):
        a = int(edges[i, 0])
        b = int(edges[i, 1])
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = int(parent[a])
        while parent[b] != b:
            parent[b] = parent[parent[b]]
            b = int(parent[b])
        if a != b:
            if a < b:
                parent[b] = a
            else:
                parent[a] = b
    roots = np.empty(count, dtype=np.int32)
    for i in range(count):
        r = i
        while parent[r] != r:
            r = int(parent[r])
        roots[i] = r
    return roots


def segment_distance(points: np.ndarray, head: Vector, tail: Vector) -> np.ndarray:
    a = np.array(head, dtype=np.float64)
    b = np.array(tail, dtype=np.float64)
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom <= 1e-12:
        fail("degenerate bone segment with zero length")
    t = np.clip(((points - a) @ ab) / denom, 0.0, 1.0)
    closest = a + t[:, None] * ab
    return np.linalg.norm(points - closest, axis=1)


def compute_weights(mesh_obj: bpy.types.Object) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Return (deform bone names, top-4 group indices (4,N), weights (4,N))."""
    points = vertex_coords(mesh_obj.data)
    count = points.shape[0]
    x, y, z = points[:, 0], points[:, 1], points[:, 2]

    # Regional masks keep limbs from pulling the torso/opposite limb while
    # letting inverse-distance weighting blend smoothly across joints.
    arm_z = smoothstep(0.50, 0.56, z) * (1.0 - smoothstep(0.76, 0.84, z))
    arm_l = smoothstep(0.13, 0.21, x) * arm_z
    arm_r = smoothstep(0.13, 0.21, -x) * arm_z
    leg_z = 1.0 - smoothstep(0.34, 0.48, z)
    leg_l = smoothstep(-0.03, 0.06, x) * leg_z
    leg_r = smoothstep(-0.03, 0.06, -x) * leg_z

    # The sword hangs on the left hip (rigid prop) and must follow the torso,
    # not the left thigh. Identify its mesh islands by a seed region that only
    # the blade/scabbard occupies (x > 0.27, z < 0.32; the tail is at |x|<0.07
    # and the left leg armor stays below x ~0.22).
    roots = mesh_island_roots(mesh_obj.data)
    sword_roots = np.unique(roots[(x > 0.27) & (z < 0.32)])
    sword_vertex = np.isin(roots, sword_roots)
    if sword_roots.size == 0 or int(sword_vertex.sum()) < 500:
        fail("could not identify the sword mesh islands for weight exclusion")
    log(f"sword islands: {sword_roots.size} islands, {int(sword_vertex.sum())} vertices")
    leg_l = leg_l * (~sword_vertex).astype(np.float64)
    tail_mask = (
        (1.0 - smoothstep(0.06, 0.10, np.abs(x)))
        * smoothstep(0.11, 0.16, y)
        * (1.0 - smoothstep(0.30, 0.36, z))
    )

    masks = {
        "shoulder_l": arm_l,
        "upper_arm_l": arm_l,
        "forearm_l": arm_l,
        "hand_l": arm_l,
        "shoulder_r": arm_r,
        "upper_arm_r": arm_r,
        "forearm_r": arm_r,
        "hand_r": arm_r,
        "thigh_l": leg_l,
        "shin_l": leg_l,
        "foot_l": leg_l,
        "thigh_r": leg_r,
        "shin_r": leg_r,
        "foot_r": leg_r,
        "tail_1": tail_mask,
        "tail_2": tail_mask,
    }

    bone_map = {name: (head, tail) for name, head, tail, _, _, deform in BONES if deform}
    deform_names = [name for name, _, _, _, _, deform in BONES if deform]
    weights = np.zeros((len(deform_names), count), dtype=np.float64)
    for row, name in enumerate(deform_names):
        head, tail = bone_map[name]
        dist = np.maximum(segment_distance(points, Vector(head), Vector(tail)), DIST_EPS)
        raw = 1.0 / (dist ** 4)
        mask = masks.get(name)
        if mask is not None:
            raw = raw * mask
        weights[row] = raw

    totals = weights.sum(axis=0)
    if np.any(totals <= 0.0):
        fail(f"{int(np.sum(totals <= 0.0))} vertices received no weight before head blend")
    weights /= totals[None, :]

    # The head is large and rigid above the collar; blend smoothly across
    # z = 0.77..0.84 and make everything above 0.84 (head, ears, whiskers) rigid.
    head_row = deform_names.index("head")
    head_blend = smoothstep(0.77, 0.84, z)
    weights *= (1.0 - head_blend)[None, :]
    weights[head_row] += head_blend
    weights /= weights.sum(axis=0)[None, :]

    # Top-4 influences, drop tiny weights, renormalize to exactly 1.
    top = np.argpartition(-weights, MAX_INFLUENCES - 1, axis=0)[:MAX_INFLUENCES]
    vals = np.take_along_axis(weights, top, axis=0)
    order = np.argsort(-vals, axis=0, kind="stable")
    top = np.take_along_axis(top, order, axis=0)
    vals = np.take_along_axis(vals, order, axis=0)
    vals[vals < MIN_WEIGHT] = 0.0
    sums = vals.sum(axis=0)
    if np.any(sums <= 0.0):
        fail("weight normalization failed after thresholding")
    vals /= sums[None, :]
    return deform_names, top.astype(np.int32), vals.astype(np.float32)


def assign_weights(mesh_obj: bpy.types.Object, arm_obj: bpy.types.Object) -> None:
    started = time.perf_counter()
    deform_names, top, vals = compute_weights(mesh_obj)
    log(f"computed weights for {len(deform_names)} deform bones in {time.perf_counter() - started:.2f}s")

    for group in list(mesh_obj.vertex_groups):
        mesh_obj.vertex_groups.remove(group)
    groups = [mesh_obj.vertex_groups.new(name=name) for name in deform_names]

    me = mesh_obj.data
    count = len(me.vertices)
    if top.shape[1] != count:
        fail("internal error: weight vertex count mismatch")
    # Assign per vertex (up to 4 calls per vertex). This is slower than bmesh
    # but never touches UV/normal/custom-data layers of the imported mesh.
    started = time.perf_counter()
    top_list = top.T.tolist()
    vals_list = vals.T.tolist()
    for vertex_index in range(count):
        for slot in range(MAX_INFLUENCES):
            weight = vals_list[vertex_index][slot]
            if weight > 0.0:
                groups[top_list[vertex_index][slot]].add(
                    [vertex_index], float(weight), "REPLACE"
                )
    log(f"assigned vertex groups in {time.perf_counter() - started:.2f}s")

    # Parent mesh to armature and add the Armature modifier.
    mesh_obj.parent = arm_obj
    mesh_obj.matrix_parent_inverse.identity()
    for mod in list(mesh_obj.modifiers):
        if mod.type == "ARMATURE":
            mesh_obj.modifiers.remove(mod)
    mod = mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm_obj
    mod.use_vertex_groups = True
    mod.use_bone_envelopes = False

    verify_weights(mesh_obj, deform_names)


def verify_weights(mesh_obj: bpy.types.Object, deform_names: list[str]) -> None:
    group_names = {g.index: g.name for g in mesh_obj.vertex_groups}
    if sorted(group_names.values()) != sorted(deform_names):
        fail("vertex group names do not match deform bones")
    uncovered = 0
    over_limit = 0
    max_influences = 0
    min_influences = MAX_INFLUENCES + 1
    max_sum_error = 0.0
    bad_weight = 0
    used = set()
    for v in mesh_obj.data.vertices:
        influences = 0
        total = 0.0
        for g in v.groups:
            if g.weight > 0.0:
                influences += 1
                total += g.weight
                used.add(group_names[g.group])
            if not math.isfinite(g.weight) or g.weight < 0.0 or g.weight > 1.0001:
                bad_weight += 1
        if influences == 0:
            uncovered += 1
        if influences > MAX_INFLUENCES:
            over_limit += 1
        max_influences = max(max_influences, influences)
        min_influences = min(min_influences, influences)
        max_sum_error = max(max_sum_error, abs(total - 1.0))
    log(
        f"weights verified: vertices={len(mesh_obj.data.vertices)} "
        f"influences=[{min_influences},{max_influences}] uncovered={uncovered} "
        f"over_limit={over_limit} max_sum_error={max_sum_error:.2e} "
        f"bad_weights={bad_weight} groups_used={len(used)}/{len(deform_names)}"
    )
    if uncovered or over_limit or bad_weight or max_sum_error > 1e-4:
        fail("skin weights violate invariants (coverage/sum/limit/finiteness)")
    unused = sorted(set(deform_names) - used)
    if unused:
        log(f"warning: deform bones without weights: {unused}")


# ---------------------------------------------------------------------------
# Animations
# ---------------------------------------------------------------------------

# Armature-space axes: X = character's right/left axis (pitch/swing forward),
# Y = arm drop/raise (roll), Z = yaw/twist.
AX_X = (1.0, 0.0, 0.0)
AX_Y = (0.0, 1.0, 0.0)
AX_Z = (0.0, 0.0, 1.0)


def arm_quaternion(rotations: list[tuple[tuple[float, float, float], float]]) -> Quaternion:
    """Compose armature-space axis/angle rotations (first listed applied first)."""
    q = Quaternion((1.0, 0.0, 0.0, 0.0))
    for axis, angle in rotations:
        if abs(angle) > 0.0:
            q = Quaternion(Vector(axis), angle) @ q
    return q


def idle_pose(t: float) -> dict[str, dict]:
    """2 s breathing/weaving loop, t in [0, 1]."""
    p = 2.0 * math.pi * t
    s = math.sin
    hip_bob = 0.006 * s(p)
    return {
        "hips": {"rot": [(AX_Z, 0.025 * s(p))], "loc": (0.0, 0.0, hip_bob)},
        "spine": {"rot": [(AX_X, 0.012 * s(p)), (AX_Z, -0.015 * s(p))]},
        "chest": {"rot": [(AX_X, 0.022 * s(p)), (AX_Z, -0.02 * s(p))]},
        "neck": {"rot": [(AX_X, -0.012 * s(p))]},
        "head": {
            "rot": [
                (AX_X, 0.03 * s(p + 0.5) - 0.015),
                (AX_Z, 0.07 * s(p + 1.1)),
                (AX_Y, 0.025 * s(p - 0.4)),
            ]
        },
        "shoulder_l": {"rot": [(AX_Y, 0.03 + 0.015 * s(p))]},
        "shoulder_r": {"rot": [(AX_Y, -0.03 - 0.015 * s(p))]},
        # Drop the arms clearly below the T-pose near the hips; AX_X then
        # provides a subtle forward/back sway around the lowered arm.
        "upper_arm_l": {"rot": [(AX_Y, 1.02 + 0.025 * s(p + 0.3)), (AX_X, 0.035 * s(p))]},
        "upper_arm_r": {"rot": [(AX_Y, -1.02 - 0.025 * s(p + 0.3)), (AX_X, 0.035 * s(p))]},
        "forearm_l": {"rot": [(AX_X, -0.16 - 0.025 * s(p + 0.6))]},
        "forearm_r": {"rot": [(AX_X, -0.16 + 0.025 * s(p + 0.6))]},
        "hand_l": {"rot": [(AX_X, -0.04 + 0.02 * s(p + 0.8))]},
        "hand_r": {"rot": [(AX_X, -0.04 - 0.02 * s(p + 0.8))]},
        "thigh_l": {"rot": [(AX_X, -0.01 * s(p))]},
        "thigh_r": {"rot": [(AX_X, 0.01 * s(p))]},
        "tail_1": {"rot": [(AX_Z, 0.22 * s(p)), (AX_X, 0.04 * s(2.0 * p))]},
        "tail_2": {"rot": [(AX_Z, 0.34 * s(p - 0.7))]},
    }


def walk_pose(t: float) -> dict[str, dict]:
    """1 s in-place walk loop, t in [0, 1]."""
    p = 2.0 * math.pi * t
    s = math.sin
    c = math.cos
    # Leg swing: left leg forward at p = pi/2.
    thigh = 0.42 * s(p)
    knee_l = 0.12 + 0.42 * (0.5 + 0.5 * c(p + 0.3))
    knee_r = 0.12 + 0.42 * (0.5 + 0.5 * c(p + math.pi + 0.3))
    foot_l = -0.22 * s(p + 0.25)
    foot_r = 0.22 * s(p + 0.25)
    bob = -0.012 * c(2.0 * p) + 0.006
    arm_swing = 0.32 * s(p)
    return {
        "hips": {
            "rot": [(AX_Z, 0.06 * s(p)), (AX_X, 0.03), (AX_Y, 0.025 * s(p))],
            "loc": (0.0, 0.0, bob),
        },
        "spine": {"rot": [(AX_Z, -0.035 * s(p)), (AX_X, 0.02)]},
        "chest": {"rot": [(AX_Z, -0.07 * s(p)), (AX_X, 0.035), (AX_Y, -0.02 * s(p))]},
        "neck": {"rot": [(AX_X, -0.03)]},
        "head": {"rot": [(AX_X, -0.025 + 0.02 * c(2.0 * p)), (AX_Z, 0.04 * s(p))]},
        "shoulder_l": {"rot": [(AX_Y, 0.03 + 0.02 * s(p))]},
        "shoulder_r": {"rot": [(AX_Y, -0.03 + 0.02 * s(p))]},
        # Arms hang near the hips and counter-swing around the left-right
        # (AX_X) axis opposite to the legs.
        "upper_arm_l": {"rot": [(AX_Y, 1.04), (AX_X, arm_swing)]},
        "upper_arm_r": {"rot": [(AX_Y, -1.04), (AX_X, -arm_swing)]},
        "forearm_l": {"rot": [(AX_X, -0.24 - 0.08 * s(p))]},
        "forearm_r": {"rot": [(AX_X, -0.24 + 0.08 * s(p))]},
        "hand_l": {"rot": [(AX_X, -0.04)]},
        "hand_r": {"rot": [(AX_X, -0.04)]},
        "thigh_l": {"rot": [(AX_X, -thigh)]},
        "thigh_r": {"rot": [(AX_X, thigh)]},
        "shin_l": {"rot": [(AX_X, knee_l)]},
        "shin_r": {"rot": [(AX_X, knee_r)]},
        "foot_l": {"rot": [(AX_X, foot_l)]},
        "foot_r": {"rot": [(AX_X, foot_r)]},
        "tail_1": {"rot": [(AX_X, 0.05), (AX_Z, 0.16 * s(p + 0.4))]},
        "tail_2": {"rot": [(AX_Z, 0.24 * s(p - 0.3))]},
    }


def reset_pose(arm_obj: bpy.types.Object) -> None:
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.location = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)


def set_active_action(arm_obj: bpy.types.Object, name: str | None) -> None:
    """Assign an action together with its slotted-action slot (Blender 4.4+)."""
    anim = arm_obj.animation_data
    if not anim:
        anim = arm_obj.animation_data_create()
    if name is None:
        anim.action = None
        return
    act = bpy.data.actions.get(name)
    if act is None:
        fail(f"action '{name}' does not exist")
    anim.action = act
    slots = list(act.slots)
    if not slots:
        fail(f"action '{name}' has no slots")
    anim.action_slot = slots[0]


def build_action(
    arm_obj: bpy.types.Object,
    name: str,
    frame_end: int,
    key_step: int,
    sampler,
) -> bpy.types.Action:
    act = bpy.data.actions.new(name)
    act.use_fake_user = True
    arm_obj.animation_data.action = act
    reset_pose(arm_obj)
    rest_rot = {
        b.name: b.matrix_local.to_quaternion() for b in arm_obj.data.bones
    }
    frames = list(range(1, frame_end + 1, key_step))
    if frames[-1] != frame_end:
        frames.append(frame_end)
    span = float(frame_end - 1)
    for frame in frames:
        t = (frame - 1) / span
        pose = sampler(t)
        for bone_name, channels in pose.items():
            if bone_name not in arm_obj.pose.bones:
                fail(f"animation '{name}' references unknown bone '{bone_name}'")
            pb = arm_obj.pose.bones[bone_name]
            rest_q = rest_rot[bone_name]
            q_arm = arm_quaternion(channels.get("rot", []))
            q_local = rest_q.inverted() @ q_arm @ rest_q
            q_local.normalize()
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = q_local
            pb.keyframe_insert("rotation_quaternion", frame=frame)
            loc = channels.get("loc")
            if loc is not None:
                # Key location even at zero so loop endpoints and extrapolation
                # stay exact (a missing endpoint key breaks the loop).
                loc_local = rest_q.inverted() @ Vector(loc)
                pb.location = loc_local
                pb.keyframe_insert("location", frame=frame)
            else:
                pb.location = (0.0, 0.0, 0.0)
    # Deterministic linear interpolation between sampled keys (the exporter
    # resamples every frame anyway; linear keeps Blender playback predictable).
    for layer in act.layers:
        for strip in layer.strips:
            for channelbag in strip.channelbags:
                for fcurve in channelbag.fcurves:
                    for kp in fcurve.keyframe_points:
                        kp.interpolation = "LINEAR"
    # Verify loop closure: first and last frame poses must match.
    set_active_action(arm_obj, name)
    scene = bpy.context.scene
    scene.frame_set(1)
    bpy.context.view_layer.update()
    first = {pb.name: pb.matrix_basis.copy() for pb in arm_obj.pose.bones}
    scene.frame_set(frame_end)
    bpy.context.view_layer.update()
    max_delta = 0.0
    worst_bone = ""
    for pb in arm_obj.pose.bones:
        rest = first[pb.name]
        cur = pb.matrix_basis
        for r in range(4):
            for c in range(4):
                delta = abs(cur[r][c] - rest[r][c])
                if delta > max_delta:
                    max_delta = delta
                    worst_bone = pb.name
    log(
        f"action '{name}': frames 1..{frame_end} "
        f"({span / FPS:.2f}s at {FPS} fps), keys at {len(frames)} frames, "
        f"loop max delta {max_delta:.2e} ({worst_bone})"
    )
    if max_delta > 1e-4:
        fail(f"action '{name}' is not loop-closed (max delta {max_delta:.2e} at '{worst_bone}')")
    return act


def build_actions(arm_obj: bpy.types.Object) -> None:
    arm_obj.animation_data_create()
    prior = [a for a in bpy.data.actions if a.name in ("Idle", "Walk")]
    for act in prior:
        bpy.data.actions.remove(act)
    build_action(arm_obj, "Idle", IDLE_FRAMES, IDLE_KEY_STEP, idle_pose)
    build_action(arm_obj, "Walk", WALK_FRAMES, WALK_KEY_STEP, walk_pose)
    # Leave Idle as the active action; the exporter bakes every compatible
    # action into its own FBX AnimationStack (Idle, Walk).
    set_active_action(arm_obj, "Idle")
    bpy.context.scene.frame_start = 1
    bpy.context.scene.frame_end = IDLE_FRAMES
    bpy.context.scene.frame_set(1)
    log(f"actions present: {[a.name for a in bpy.data.actions]}")


# ---------------------------------------------------------------------------
# Preview renders (Workbench, headless)
# ---------------------------------------------------------------------------


def setup_render(scene: bpy.types.Scene, shots_dir: Path) -> bpy.types.Object:
    shots_dir.mkdir(parents=True, exist_ok=True)
    scene.render.engine = "BLENDER_WORKBENCH"
    shading = scene.display.shading
    shading.light = "STUDIO"
    shading.show_cavity = True
    shading.cavity_type = "BOTH"
    shading.color_type = "SINGLE"
    shading.single_color = (0.72, 0.66, 0.56)
    shading.show_shadows = True
    scene.display.render_aa = "8"
    scene.render.resolution_x = 720
    scene.render.resolution_y = 900
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    world = bpy.data.worlds.new("PreviewWorld")
    world.color = (0.12, 0.12, 0.15)
    scene.world = world
    cam_data = bpy.data.cameras.new("PreviewCam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = 1.35
    cam = bpy.data.objects.new("PreviewCam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    return cam


def aim_camera(cam: bpy.types.Object, location: tuple[float, float, float], target=(0.0, 0.0, 0.55)) -> None:
    cam.location = location
    direction = Vector(target) - Vector(location)
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def render_shot(scene: bpy.types.Scene, cam: bpy.types.Object, path: Path, location, target=(0.0, 0.0, 0.55)) -> None:
    aim_camera(cam, location, target)
    scene.render.filepath = str(path)
    bpy.context.view_layer.update()
    bpy.ops.render.render(write_still=True)
    if not path.is_file() or path.stat().st_size == 0:
        fail(f"preview render failed: {path}")
    log(f"rendered {path.name} ({path.stat().st_size} bytes)")


def render_previews(
    scene: bpy.types.Scene,
    mesh_obj: bpy.types.Object,
    arm_obj: bpy.types.Object,
    shots_dir: Path,
) -> None:
    cam = setup_render(scene, shots_dir)
    front = (0.0, -3.0, 0.55)
    three_quarter = (1.9, -2.2, 0.95)
    side = (3.0, 0.0, 0.55)

    # 1) Rest T-pose.
    set_active_action(arm_obj, None)
    reset_pose(arm_obj)
    scene.frame_set(1)
    render_shot(scene, cam, shots_dir / "cat_rig_rest_front.png", front)
    render_shot(scene, cam, shots_dir / "cat_rig_rest_threequarter.png", three_quarter)

    # 2) Test pose: left arm raised, right arm forward, left leg lifted/bent,
    # head turned/tilted, torso twist, tail swung. Also verify the evaluated
    # mesh stays finite and fully populated.
    test_pose = {
        "spine": {"rot": [(AX_X, 0.10), (AX_Z, 0.12)]},
        "chest": {"rot": [(AX_Z, 0.18), (AX_X, 0.05)]},
        "neck": {"rot": [(AX_Z, 0.10)]},
        "head": {"rot": [(AX_Z, 0.35), (AX_X, 0.12), (AX_Y, 0.10)]},
        "shoulder_l": {"rot": [(AX_Y, -0.25)]},
        "upper_arm_l": {"rot": [(AX_Y, -1.05)]},
        "forearm_l": {"rot": [(AX_Z, -0.95)]},
        "hand_l": {"rot": [(AX_Z, -0.25)]},
        "shoulder_r": {"rot": [(AX_Y, 0.15)]},
        "upper_arm_r": {"rot": [(AX_Y, 0.55), (AX_Z, 0.55)]},
        "forearm_r": {"rot": [(AX_Z, 0.85)]},
        "hand_r": {"rot": [(AX_Z, 0.25)]},
        "thigh_l": {"rot": [(AX_X, -0.80)]},
        "shin_l": {"rot": [(AX_X, 1.05)]},
        "foot_l": {"rot": [(AX_X, 0.20)]},
        "thigh_r": {"rot": [(AX_X, 0.15)]},
        "tail_1": {"rot": [(AX_Z, 0.55), (AX_X, 0.15)]},
        "tail_2": {"rot": [(AX_Z, 0.55)]},
    }
    reset_pose(arm_obj)
    for bone_name, channels in test_pose.items():
        pb = arm_obj.pose.bones[bone_name]
        rest_q = arm_obj.data.bones[bone_name].matrix_local.to_quaternion()
        q_local = rest_q.inverted() @ arm_quaternion(channels["rot"]) @ rest_q
        pb.rotation_quaternion = q_local
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = mesh_obj.evaluated_get(depsgraph)
    eval_mesh = eval_obj.to_mesh()
    eval_co = np.empty(len(eval_mesh.vertices) * 3, dtype=np.float32)
    eval_mesh.vertices.foreach_get("co", eval_co)
    eval_co = eval_co.reshape(-1, 3)
    if not np.all(np.isfinite(eval_co)):
        eval_obj.to_mesh_clear()
        fail("test pose produced non-finite deformed vertices")
    rest_co = vertex_coords(mesh_obj.data)
    if len(eval_co) != len(rest_co):
        eval_obj.to_mesh_clear()
        fail("test pose changed vertex count")
    moved = float(np.max(np.linalg.norm(eval_co - rest_co, axis=1)))
    log(
        "test pose deformed bbox: "
        f"x[{eval_co[:,0].min():.3f}, {eval_co[:,0].max():.3f}] "
        f"y[{eval_co[:,1].min():.3f}, {eval_co[:,1].max():.3f}] "
        f"z[{eval_co[:,2].min():.3f}, {eval_co[:,2].max():.3f}], "
        f"max vertex displacement {moved:.3f} m"
    )
    if moved < 0.15:
        eval_obj.to_mesh_clear()
        fail(f"test pose barely deformed the mesh (max displacement {moved:.3f} m)")
    eval_obj.to_mesh_clear()
    render_shot(scene, cam, shots_dir / "cat_rig_testpose_front.png", front)
    render_shot(scene, cam, shots_dir / "cat_rig_testpose_threequarter.png", three_quarter)
    render_shot(scene, cam, shots_dir / "cat_rig_testpose_side.png", side)

    # 3) Idle (frame 16) and Walk (four phases) from the active actions.
    reset_pose(arm_obj)
    set_active_action(arm_obj, "Idle")
    scene.frame_set(16)
    render_shot(scene, cam, shots_dir / "cat_rig_idle_f16.png", three_quarter)

    set_active_action(arm_obj, "Walk")
    for frame in (1, 8, 16, 23):
        scene.frame_set(frame)
        render_shot(scene, cam, shots_dir / f"cat_rig_walk_f{frame:02d}.png", three_quarter)
    set_active_action(arm_obj, "Idle")
    scene.frame_set(1)
    reset_pose(arm_obj)
    # Remove preview-only camera and world so they never reach the FBX.
    bpy.data.objects.remove(cam, do_unlink=True)
    for cam_data in list(bpy.data.cameras):
        if cam_data.users == 0:
            bpy.data.cameras.remove(cam_data)
    for world in list(bpy.data.worlds):
        if world.users == 0:
            bpy.data.worlds.remove(world)
    scene.camera = None


# ---------------------------------------------------------------------------
# Albedo downscale
# ---------------------------------------------------------------------------


def make_albedo(src: Path, dst: Path, size: int = 1024) -> None:
    if not src.is_file():
        fail(f"albedo source not found: {src}")
    log(f"downscaling albedo {src.name} -> {dst.name} ({size}x{size})")
    started = time.perf_counter()
    img = bpy.data.images.load(str(src), check_existing=False)
    try:
        src_size = tuple(img.size)
        img.scale(size, size)
        dst.parent.mkdir(parents=True, exist_ok=True)
        img.filepath_raw = str(dst)
        img.file_format = "PNG"
        img.save()
    finally:
        bpy.data.images.remove(img)
    if not dst.is_file() or dst.stat().st_size == 0:
        fail(f"failed to write albedo: {dst}")
    check = bpy.data.images.load(str(dst), check_existing=False)
    try:
        out_size = tuple(check.size)
    finally:
        bpy.data.images.remove(check)
    if out_size != (size, size):
        fail(f"albedo has wrong size {out_size} (expected {(size, size)})")
    log(
        f"albedo {src_size} -> {out_size}, {dst.stat().st_size} bytes "
        f"in {time.perf_counter() - started:.2f}s"
    )


# ---------------------------------------------------------------------------
# FBX export
# ---------------------------------------------------------------------------


def export_fbx(scene: bpy.types.Scene, mesh_obj: bpy.types.Object, arm_obj: bpy.types.Object, out_path: Path) -> str:
    if not hasattr(bpy.ops.export_scene, "fbx"):
        fail(
            "bpy.ops.export_scene.fbx is not available; enable the bundled "
            "io_scene_fbx add-on in this Blender build"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    bpy.ops.object.select_all(action="DESELECT")
    mesh_obj.select_set(True)
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()

    operator_name = "bpy.ops.export_scene.fbx"
    log(f"exporting FBX with {operator_name}: {out_path}")
    started = time.perf_counter()
    result = bpy.ops.export_scene.fbx(
        filepath=str(out_path),
        use_selection=True,
        use_visible=False,
        object_types={"ARMATURE", "MESH"},
        global_scale=1.0,
        apply_unit_scale=True,
        apply_scale_options="FBX_SCALE_ALL",
        use_space_transform=True,
        bake_space_transform=False,
        use_mesh_modifiers=False,
        mesh_smooth_type="OFF",
        use_tspace=False,
        use_triangles=False,
        colors_type="NONE",
        use_custom_props=False,
        add_leaf_bones=False,
        primary_bone_axis="Y",
        secondary_bone_axis="X",
        use_armature_deform_only=False,
        armature_nodetype="NULL",
        bake_anim=True,
        bake_anim_use_all_bones=True,
        bake_anim_use_nla_strips=False,
        bake_anim_use_all_actions=True,
        bake_anim_force_startend_keying=True,
        bake_anim_step=1.0,
        bake_anim_simplify_factor=0.0,
        path_mode="AUTO",
        embed_textures=False,
        batch_mode="OFF",
        use_metadata=True,
        axis_forward="-Z",
        axis_up="Y",
    )
    if "FINISHED" not in result:
        fail(f"FBX export returned {result}")
    if not out_path.is_file() or out_path.stat().st_size == 0:
        fail(f"FBX export did not produce a file: {out_path}")
    size = out_path.stat().st_size
    if size > 150 * 1024 * 1024:
        fail(f"exported FBX is unexpectedly large ({size} bytes); textures embedded?")
    log(f"exported {out_path.name}: {size} bytes ({size / (1024 * 1024):.2f} MiB) in {time.perf_counter() - started:.2f}s")
    return operator_name


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    opts = parse_args(argv)
    started = time.perf_counter()
    log(f"Blender {bpy.app.version_string}")
    scene = reset_scene()
    mesh_obj = import_cat(opts["obj"])
    strip_material_textures(mesh_obj)
    arm_obj = build_armature(scene)
    assign_weights(mesh_obj, arm_obj)
    build_actions(arm_obj)
    if opts["render"]:
        render_previews(scene, mesh_obj, arm_obj, opts["shots_dir"])
    if opts["albedo_enabled"]:
        make_albedo(opts["albedo_src"], opts["albedo"])
    operator_name = export_fbx(scene, mesh_obj, arm_obj, opts["out"])

    # Final summary for the log.
    me = mesh_obj.data
    log("summary:")
    log(f"  operator: {operator_name}")
    log(f"  fbx: {opts['out']} ({opts['out'].stat().st_size} bytes)")
    log(f"  mesh: {mesh_obj.name} verts={len(me.vertices)} polys={len(me.polygons)} materials={len(me.materials)}")
    log(f"  armature: {arm_obj.name} bones={len(arm_obj.data.bones)} deform={sum(1 for b in arm_obj.data.bones if b.use_deform)}")
    log(f"  vertex groups: {len(mesh_obj.vertex_groups)} -> {[g.name for g in mesh_obj.vertex_groups]}")
    log(f"  actions: {[a.name for a in bpy.data.actions]}")
    log(f"  total time: {time.perf_counter() - started:.2f}s")


if __name__ == "__main__":
    main()
