"""Build the armored knight rig from the designer FBX and export a rigged FBX.

Run headless from the repository root:

    blender -b --factory-startup -P 3tone/tools/blender/rig_knight.py -- [options]

Options (everything after ``--``):
    --src PATH           source FBX (default: <repo>/кир/3D/рыцарь.fbx)
    --out PATH           output FBX (default: 3tone/examples/3d/knight_rigged.fbx)
    --textures-dir DIR   directory for extracted PBR PNGs (default: 3tone/examples/3d)
    --texture-size N     extracted texture size, 256..4096 (default: 1024)
    --shots-dir DIR      preview screenshots directory
                         (default: %TEMP%/opencode/gui/shots)
    --skip-render        do not render preview screenshots
    --skip-verify        do not re-import the exported FBX for verification

The script is deterministic: fixed bone layout, fixed weight masks/falloff,
fixed animation curves. It validates its inputs and exits non-zero with a clear
message when a precondition or postcondition fails.

Coordinate conventions (same as rig_cat.py):
    * Blender is Z-up; the knight faces -Y, height is 2.0 m, feet at z = 0,
      character left is +X (``*_l`` bones), right is -X (``*_r`` bones).
    * The source FBX imports with rotation X = 90 deg and height ~1.143; the
      transform is applied, the mesh is re-centred and uniformly scaled to
      2.0 m (GDD 1.98..2.02 m) before binding.
    * The exported FBX is binary 7400 with -Z forward / Y up, armature + mesh +
      Idle/Walk animation stacks. Extracted PBR PNGs live next to the FBX and
      are referenced externally (``embed_textures=False``).

Bone layout (25 bones, 19 deform):
    root (non-deform), hips, spine, chest, neck, head,
    shoulder_l/r, upper_arm_l/r, forearm_l/r, hand_l/r,
    thigh_l/r, shin_l/r, foot_l/r,
    plus non-deform attachment sockets:
    socket_weapon_r, socket_shield_l, socket_kitten_shoulder_l,
    socket_kitten_helmet, socket_visor.
"""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

FPS = 30
IDLE_FRAMES = 61  # 2.0 s loop, frame 1 == frame 61
WALK_FRAMES = 31  # 1.0 s loop, frame 1 == frame 31
IDLE_KEY_STEP = 5
WALK_KEY_STEP = 3

TARGET_HEIGHT = 2.0  # GDD: knight 1.98..2.02 m
EXPECTED_SRC_HEIGHT = (1.0, 1.35)  # designer source is ~1.143
HEIGHT_TOLERANCE = 0.005
MAX_INFLUENCES = 4
MIN_WEIGHT = 0.005
DIST_EPS = 0.01  # metres, clamps the inverse-distance falloff
MAX_FBX_BYTES = 150 * 1024 * 1024

TEXTURE_NAMES = {
    "albedo": "knight_albedo.png",
    "normal": "knight_normal.png",
    "roughness": "knight_roughness.png",
    "metallic": "knight_metallic.png",
}

ARMATURE_OBJECT_NAME = "KnightRig"
ARMATURE_DATA_NAME = "KnightRigData"
MESH_OBJECT_NAME = "Knight"
MESH_DATA_NAME = "KnightMesh"

# Bone layout in Blender space for the normalized 2.0 m mesh (Z up, faces -Y,
# character left = +X). Fitted to the designer mesh's A-pose: arms slope down
# ~40 deg, hands at x ~ +-0.65, z ~ 1.07; knees at z ~ 0.50; helmet 1.66..2.0.
# name: (head, tail, parent, connected, deform)
BONES = [
    ("root", (0.0, 0.0, 0.0), (0.0, 0.0, 0.12), None, False, False),
    ("hips", (0.0, 0.02, 0.88), (0.0, 0.02, 1.00), "root", False, True),
    ("spine", (0.0, 0.02, 1.00), (0.0, 0.02, 1.18), "hips", True, True),
    ("chest", (0.0, 0.02, 1.18), (0.0, 0.02, 1.54), "spine", True, True),
    ("neck", (0.0, 0.01, 1.54), (0.0, 0.0, 1.68), "chest", True, True),
    ("head", (0.0, 0.0, 1.68), (0.0, 0.0, 1.96), "neck", True, True),
    # Left arm (+X), A-pose.
    ("shoulder_l", (0.06, 0.02, 1.52), (0.28, 0.03, 1.50), "chest", False, True),
    ("upper_arm_l", (0.28, 0.03, 1.50), (0.45, 0.02, 1.36), "shoulder_l", True, True),
    ("forearm_l", (0.45, 0.02, 1.36), (0.57, -0.04, 1.17), "upper_arm_l", True, True),
    ("hand_l", (0.57, -0.04, 1.17), (0.69, -0.10, 1.06), "forearm_l", True, True),
    # Right arm (-X).
    ("shoulder_r", (-0.06, 0.02, 1.52), (-0.28, 0.03, 1.50), "chest", False, True),
    ("upper_arm_r", (-0.28, 0.03, 1.50), (-0.45, 0.02, 1.36), "shoulder_r", True, True),
    ("forearm_r", (-0.45, 0.02, 1.36), (-0.57, -0.04, 1.17), "upper_arm_r", True, True),
    ("hand_r", (-0.57, -0.04, 1.17), (-0.69, -0.10, 1.06), "forearm_r", True, True),
    # Left leg (+X).
    ("thigh_l", (0.16, 0.03, 0.88), (0.18, 0.03, 0.50), "hips", False, True),
    ("shin_l", (0.18, 0.03, 0.50), (0.19, 0.03, 0.14), "thigh_l", True, True),
    ("foot_l", (0.19, 0.03, 0.14), (0.20, -0.16, 0.02), "shin_l", True, True),
    # Right leg (-X).
    ("thigh_r", (-0.16, 0.03, 0.88), (-0.18, 0.03, 0.50), "hips", False, True),
    ("shin_r", (-0.18, 0.03, 0.50), (-0.19, 0.03, 0.14), "thigh_r", True, True),
    ("foot_r", (-0.19, 0.03, 0.14), (-0.20, -0.16, 0.02), "shin_r", True, True),
    # Non-deform attachment sockets (engine hooks for props/co-op).
    ("socket_weapon_r", (-0.66, -0.10, 1.08), (-0.66, -0.32, 1.05), "hand_r", False, False),
    ("socket_shield_l", (0.55, -0.03, 1.21), (0.55, -0.20, 1.21), "forearm_l", False, False),
    ("socket_kitten_shoulder_l", (0.28, 0.04, 1.66), (0.28, 0.04, 1.82), "shoulder_l", False, False),
    ("socket_kitten_helmet", (0.0, 0.0, 2.00), (0.0, 0.0, 2.14), "head", False, False),
    ("socket_visor", (0.0, -0.16, 1.82), (0.0, -0.30, 1.82), "head", False, False),
]

DEFORM_BONES = [b[0] for b in BONES if b[5]]


def log(message: str) -> None:
    print(f"[rig_knight] {message}", flush=True)


def fail(message: str) -> "NoReturn":  # type: ignore[name-defined]
    print(f"[rig_knight] ERROR: {message}", file=sys.stderr, flush=True)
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
        "src": repo_root / "кир" / "3D" / "рыцарь.fbx",
        "out": engine_dir / "examples" / "3d" / "knight_rigged.fbx",
        "textures_dir": engine_dir / "examples" / "3d",
        "texture_size": 1024,
        "shots_dir": temp_root / "opencode" / "gui" / "shots",
        "render": True,
        "verify": True,
    }
    value_keys = {
        "--src": "src",
        "--out": "out",
        "--textures-dir": "textures_dir",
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
        if arg == "--texture-size":
            if i + 1 >= len(argv):
                fail("option --texture-size requires a value")
            try:
                size = int(argv[i + 1])
            except ValueError:
                fail(f"--texture-size expects an integer, got {argv[i + 1]!r}")
            if not 256 <= size <= 4096:
                fail(f"--texture-size out of range 256..4096: {size}")
            opts["texture_size"] = size
            i += 2
            continue
        if arg == "--skip-render":
            opts["render"] = False
            i += 1
            continue
        if arg == "--skip-verify":
            opts["verify"] = False
            i += 1
            continue
        if arg in ("-h", "--help"):
            print(__doc__)
            raise SystemExit(0)
        fail(f"unknown option: {arg}")
    for key in ("src", "out", "textures_dir", "shots_dir"):
        opts[key] = Path(opts[key]).resolve()
    if opts["out"] == opts["src"]:
        fail("--out must not overwrite --src")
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


def vertex_coords(me: bpy.types.Mesh) -> np.ndarray:
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    return co.reshape(-1, 3).astype(np.float64)


def bbox_summary(coords: np.ndarray) -> str:
    return (
        f"x[{coords[:, 0].min():.3f}, {coords[:, 0].max():.3f}] "
        f"y[{coords[:, 1].min():.3f}, {coords[:, 1].max():.3f}] "
        f"z[{coords[:, 2].min():.3f}, {coords[:, 2].max():.3f}]"
    )


def import_knight(src_path: Path) -> bpy.types.Object:
    if not src_path.is_file():
        fail(f"source FBX not found: {src_path}")
    log(f"importing FBX: {src_path} ({src_path.stat().st_size} bytes)")
    started = time.perf_counter()
    try:
        result = bpy.ops.import_scene.fbx(filepath=str(src_path))
    except Exception as exc:  # pragma: no cover - Blender operator failure
        fail(f"FBX import failed: {exc}")
    if "FINISHED" not in result:
        fail(f"FBX import returned {result}")
    objects = list(bpy.context.scene.objects)
    armatures = [o for o in objects if o.type == "ARMATURE"]
    if armatures:
        fail(
            f"source {src_path.name} contains {len(armatures)} armature(s); "
            "expected a static designer mesh (use transfer_cat_rig.py for rigged sources?)"
        )
    meshes = [o for o in objects if o.type == "MESH"]
    if len(meshes) != 1:
        fail(f"expected exactly one mesh from {src_path}, got {len(meshes)}")
    mesh_obj = meshes[0]
    for other in objects:
        if other is not mesh_obj:
            bpy.data.objects.remove(other, do_unlink=True)

    raw_rot = tuple(round(v, 4) for v in mesh_obj.rotation_euler)
    log(
        f"imported object '{mesh_obj.name}': loc={tuple(round(v, 4) for v in mesh_obj.location)} "
        f"rot={raw_rot} scale={tuple(round(v, 4) for v in mesh_obj.scale)}"
    )
    # Apply the FBX axis-conversion rotation (rotation X = 90 deg) and any
    # object transform so the mesh and armature share identity transforms.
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
    if len(me.uv_layers) == 0:
        fail("imported mesh has no UV layer")
    if len(me.materials) != 1 or me.materials[0] is None:
        fail(f"expected exactly one material, got {len(me.materials)}")
    log(
        f"imported {len(me.vertices)} vertices, {len(me.polygons)} polygons, "
        f"uv={[u.name for u in me.uv_layers]}, material='{me.materials[0].name}' "
        f"in {time.perf_counter() - started:.2f}s"
    )
    if len(me.vertices) < 500 or len(me.polygons) < 500:
        fail("source mesh is unexpectedly small; refusing to rig")
    return mesh_obj


def normalize_mesh(mesh_obj: bpy.types.Object) -> dict:
    """Scale the mesh to TARGET_HEIGHT, feet on z=0, pivot between the feet."""
    me = mesh_obj.data
    co = vertex_coords(me)
    if not np.all(np.isfinite(co)):
        fail("imported mesh has non-finite vertex coordinates")
    xmin, ymin, zmin = co.min(axis=0)
    xmax, ymax, zmax = co.max(axis=0)
    log(f"source bbox (Z-up before normalize): {bbox_summary(co)}")
    height = zmax - zmin
    if not (EXPECTED_SRC_HEIGHT[0] <= height <= EXPECTED_SRC_HEIGHT[1]):
        fail(
            f"unexpected source height {height:.3f} m (expected "
            f"{EXPECTED_SRC_HEIGHT[0]:.2f}..{EXPECTED_SRC_HEIGHT[1]:.2f} m); "
            "wrong mesh or axes?"
        )
    if abs(zmin) > 0.03:
        fail(f"source character is not standing on the ground: z_min={zmin:.4f}")
    # Foot centre in Y: use the lowest 8% of the mesh (boots).
    foot_band = co[co[:, 2] < zmin + 0.08 * height]
    foot_y = 0.5 * (foot_band[:, 1].min() + foot_band[:, 1].max())
    pivot_x = 0.5 * (xmin + xmax)
    scale = TARGET_HEIGHT / height

    co[:, 0] -= pivot_x
    co[:, 1] -= foot_y
    co[:, 2] -= zmin
    co *= scale
    me.vertices.foreach_set("co", co.astype(np.float32).ravel())
    me.update()
    me.calc_loop_triangles()

    co = vertex_coords(me)
    zmin2 = float(co[:, 2].min())
    zmax2 = float(co[:, 2].max())
    height2 = zmax2 - zmin2
    log(f"normalized bbox: {bbox_summary(co)} (uniform scale {scale:.4f})")
    if abs(height2 - TARGET_HEIGHT) > HEIGHT_TOLERANCE:
        fail(f"normalized height {height2:.4f} m differs from {TARGET_HEIGHT} m")
    if abs(zmin2) > 1e-4:
        fail(f"normalized mesh feet not on z=0: z_min={zmin2:.6f}")
    if abs(0.5 * (co[:, 0].min() + co[:, 0].max())) > 1e-3:
        fail("normalized mesh is not centred on X")
    return {
        "source_height": height,
        "scale": scale,
        "height": height2,
        "foot_y_shift": -foot_y,
        "x_shift": -pivot_x,
    }


# ---------------------------------------------------------------------------
# PBR texture extraction and material preservation
# ---------------------------------------------------------------------------


def find_principled(material: bpy.types.Material) -> bpy.types.Node | None:
    if material.node_tree is None:
        return None
    for node in material.node_tree.nodes:
        if node.type == "BSDF_PRINCIPLED":
            return node
    return None


def image_from_socket(socket, visited=None):
    """Follow upstream links from a Principled input to the first image texture."""
    if visited is None:
        visited = set()
    if not socket.is_linked:
        return None
    node = socket.links[0].from_node
    if node in visited:
        return None
    visited.add(node)
    if node.type == "TEX_IMAGE" and node.image is not None:
        return node.image
    for inp in node.inputs:
        if inp.is_linked:
            found = image_from_socket(inp, visited)
            if found is not None:
                return found
    return None


def extract_textures(mesh_obj: bpy.types.Object, textures_dir: Path, size: int) -> dict:
    material = mesh_obj.data.materials[0]
    bsdf = find_principled(material)
    if bsdf is None:
        fail(f"material '{material.name}' has no Principled BSDF node")
    slots = {
        "albedo": bsdf.inputs["Base Color"],
        "normal": bsdf.inputs["Normal"],
        "roughness": bsdf.inputs["Roughness"],
        "metallic": bsdf.inputs["Metallic"],
    }
    images = {}
    missing = []
    for key, socket in slots.items():
        img = image_from_socket(socket)
        if img is None:
            missing.append(key)
        else:
            images[key] = img
    if missing:
        fail(f"embedded PBR textures not found for slot(s): {', '.join(missing)}")

    textures_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for key, img in images.items():
        dst = textures_dir / TEXTURE_NAMES[key]
        dst.parent.mkdir(parents=True, exist_ok=True)
        src_size = tuple(img.size)
        if src_size[0] <= 0 or src_size[1] <= 0:
            fail(f"texture '{img.name}' for {key} has invalid size {src_size}")
        started = time.perf_counter()
        # Work on a copy so the source node graph stays intact until repointing.
        work = img.copy()
        work.name = f"_extract_{key}"
        try:
            if work.size[0] != size or work.size[1] != size:
                work.scale(size, size)
            work.filepath_raw = str(dst)
            work.file_format = "PNG"
            work.save()
        finally:
            bpy.data.images.remove(work)
        if not dst.is_file() or dst.stat().st_size == 0:
            fail(f"failed to write extracted texture: {dst}")
        # Validate dimensions and non-blank content.
        check = bpy.data.images.load(str(dst), check_existing=False)
        try:
            out_size = tuple(check.size)
            if out_size != (size, size):
                fail(f"extracted {key} has size {out_size}, expected {(size, size)}")
            px = np.empty(size * size * 4, dtype=np.float32)
            check.pixels.foreach_get(px)
            px = px.reshape(-1, 4)[:, :3]
            if not np.all(np.isfinite(px)):
                fail(f"extracted {key} contains non-finite pixels")
            std = float(px.std(axis=0).mean())
            mean = tuple(round(float(v), 3) for v in px.mean(axis=0))
            if std < 0.002:
                fail(f"extracted {key} looks blank (std {std:.4f})")
        finally:
            bpy.data.images.remove(check)
        outputs[key] = dst
        log(
            f"extracted {key}: {img.name} {src_size} -> {dst.name} {out_size} "
            f"mean={mean} std={std:.3f} {dst.stat().st_size} bytes "
            f"in {time.perf_counter() - started:.2f}s"
        )
    return outputs


def repoint_material_textures(mesh_obj: bpy.types.Object, textures: dict) -> None:
    """Point the material's image nodes at the extracted PNGs (no packed images)."""
    material = mesh_obj.data.materials[0]
    if material.node_tree is None:
        fail("material lost its node tree")
    loaded = {}
    for key, path in textures.items():
        img = bpy.data.images.load(str(path), check_existing=False)
        img.name = path.stem
        img.colorspace_settings.name = "sRGB" if key == "albedo" else "Non-Color"
        loaded[key] = img
    # Rewrite every TEX_IMAGE node role by matching its old image name suffix
    # to the extracted role (base, normal, roughness, metallic).
    old_images = [n.image for n in material.node_tree.nodes if n.type == "TEX_IMAGE" and n.image]
    for node in material.node_tree.nodes:
        if node.type != "TEX_IMAGE" or node.image is None:
            continue
        old_name = node.image.name.lower()
        role = None
        for key in textures:
            if key == "albedo" and not any(
                k in old_name for k in ("normal", "rough", "metal")
            ):
                role = key
            elif key != "albedo" and key in old_name:
                role = key
        if role is None:
            continue
        node.image = loaded[role]
    for img in list(bpy.data.images):
        if img.users == 0:
            bpy.data.images.remove(img)
    packed = [img.name for img in bpy.data.images if img.packed_file is not None]
    if packed:
        fail(f"packed images still present after repointing: {packed}")
    log(
        f"material '{material.name}' kept; image nodes reference external PNGs: "
        f"{', '.join(sorted(p.name for p in textures.values()))}"
    )
    if not old_images:
        log("warning: material had no image nodes to repoint")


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
    log(
        f"created armature '{arm_obj.name}' with {len(BONES)} bones "
        f"({deform_count} deform, {len(BONES) - deform_count} helpers/sockets)"
    )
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


def rigid_overrides(mesh_obj: bpy.types.Object, points: np.ndarray) -> dict[str, np.ndarray]:
    """Detect rigid armour islands (helmet, hands, boots, pauldrons, tassets)."""
    me = mesh_obj.data
    roots = mesh_island_roots(me)
    unique_roots = np.unique(roots)
    masks = {name: np.zeros(len(points), dtype=bool) for name in DEFORM_BONES}
    summary = []
    for root in unique_roots:
        idx = np.nonzero(roots == root)[0]
        count = int(idx.size)
        pts = points[idx]
        mn = pts.min(axis=0)
        mx = pts.max(axis=0)
        ctr = 0.5 * (mn + mx)
        x_extent = float(max(abs(mn[0]), abs(mx[0])))
        bone = None
        if mx[2] > 1.85:
            bone = "head"  # helmet shell (the only geometry reaching z >= 1.85)
        elif count >= 150 and ctr[2] > 0.95 and abs(ctr[0]) > 0.55:
            bone = "hand_l" if ctr[0] > 0.0 else "hand_r"  # gauntlets
        elif count >= 100 and mx[2] < 0.22 and abs(ctr[0]) > 0.10:
            bone = "foot_l" if ctr[0] > 0.0 else "foot_r"  # sabatons
        elif (
            count >= 200
            and 1.42 <= ctr[2] <= 1.65
            and abs(ctr[0]) > 0.22
            and x_extent > 0.40
        ):
            bone = "shoulder_l" if ctr[0] > 0.0 else "shoulder_r"  # pauldrons
        elif (
            30 <= count <= 120
            and 0.75 <= ctr[2] <= 1.12
            and abs(ctr[0]) > 0.18
            and x_extent < 0.36
        ):
            bone = "hips"  # hanging tassets / hip plates
        if bone is not None:
            masks[bone][idx] = True
            summary.append((bone, count, tuple(round(float(v), 2) for v in ctr)))
    for bone, count, ctr in summary:
        log(f"rigid island -> {bone}: {count} verts, ctr={ctr}")
    return masks


def compute_weights(mesh_obj: bpy.types.Object) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Return (deform bone names, top-4 group indices (4,N), weights (4,N))."""
    points = vertex_coords(mesh_obj.data)
    count = points.shape[0]
    x, y, z = points[:, 0], points[:, 1], points[:, 2]

    # Arm masks: the A-pose arms occupy x > 0.40; near the shoulder the mask is
    # gated by height so the tassets/skirt (|x| <= 0.30, z <= 1.1) stay torso.
    def arm_mask(side: float) -> np.ndarray:
        xs = x * side if side > 0 else -x
        xs = x * side
        far = smoothstep(0.38, 0.50, xs)
        near = smoothstep(0.22, 0.33, xs) * smoothstep(1.18, 1.32, z)
        return np.maximum(far, near) * (1.0 - smoothstep(1.80, 1.90, z))

    arm_l = arm_mask(1.0)
    arm_r = arm_mask(-1.0)
    leg_z = 1.0 - smoothstep(0.72, 0.86, z)
    leg_l = smoothstep(-0.01, 0.05, x) * leg_z
    leg_r = smoothstep(-0.01, 0.05, -x) * leg_z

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
    }

    bone_map = {name: (head, tail) for name, head, tail, _, _, deform in BONES if deform}
    deform_names = list(DEFORM_BONES)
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

    # Neck/head blend: only the central collar/neck column above the chest is
    # blended; wide shoulder pauldrons (|x| >= 0.13) are excluded.
    head_row = deform_names.index("head")
    head_blend = smoothstep(1.60, 1.72, z) * (1.0 - smoothstep(0.09, 0.13, np.abs(x)))
    weights *= (1.0 - head_blend)[None, :]
    weights[head_row] += head_blend
    weights /= weights.sum(axis=0)[None, :]

    # Rigid armour islands: overwrite weights with a single bone.
    rigid = rigid_overrides(mesh_obj, points)
    for name, mask in rigid.items():
        if not np.any(mask):
            continue
        weights[:, mask] = 0.0
        weights[deform_names.index(name), mask] = 1.0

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
        fail(f"deform bones without weights (empty groups): {unused}")


# ---------------------------------------------------------------------------
# Animations
# ---------------------------------------------------------------------------

AX_X = (1.0, 0.0, 0.0)
AX_Y = (0.0, 1.0, 0.0)
AX_Z = (0.0, 0.0, 1.0)
ARM_DROP = 0.46  # extra Y rotation from the A-pose to hang arms at the sides


def arm_quaternion(rotations: list[tuple[tuple[float, float, float], float]]) -> Quaternion:
    """Compose armature-space axis/angle rotations (first listed applied first)."""
    q = Quaternion((1.0, 0.0, 0.0, 0.0))
    for axis, angle in rotations:
        if abs(angle) > 0.0:
            q = Quaternion(Vector(axis), angle) @ q
    return q


def idle_pose(t: float) -> dict[str, dict]:
    """2 s heavy-breathing loop with arms lowered from the A-pose, t in [0, 1]."""
    p = 2.0 * math.pi * t
    s = math.sin
    hip_bob = 0.008 * s(p)
    return {
        "hips": {"rot": [(AX_Z, 0.012 * s(p))], "loc": (0.0, 0.0, hip_bob)},
        "spine": {"rot": [(AX_X, 0.010 * s(p)), (AX_Z, -0.008 * s(p))]},
        "chest": {"rot": [(AX_X, 0.020 * s(p)), (AX_Z, -0.012 * s(p))]},
        "neck": {"rot": [(AX_X, -0.010 * s(p))]},
        "head": {
            "rot": [
                (AX_X, 0.022 * s(p + 0.5) - 0.010),
                (AX_Z, 0.035 * s(p + 1.1)),
                (AX_Y, 0.015 * s(p - 0.4)),
            ]
        },
        "shoulder_l": {"rot": [(AX_Y, 0.018 + 0.010 * s(p))]},
        "shoulder_r": {"rot": [(AX_Y, -0.018 - 0.010 * s(p))]},
        # Arms lowered near the hips; AX_X gives a subtle forward/back sway.
        "upper_arm_l": {"rot": [(AX_Y, ARM_DROP + 0.018 * s(p + 0.3)), (AX_X, 0.022 * s(p))]},
        "upper_arm_r": {"rot": [(AX_Y, -ARM_DROP - 0.018 * s(p + 0.3)), (AX_X, 0.022 * s(p))]},
        "forearm_l": {"rot": [(AX_X, -0.14 - 0.018 * s(p + 0.6))]},
        "forearm_r": {"rot": [(AX_X, -0.14 + 0.018 * s(p + 0.6))]},
        "hand_l": {"rot": [(AX_X, -0.03 + 0.012 * s(p + 0.8))]},
        "hand_r": {"rot": [(AX_X, -0.03 - 0.012 * s(p + 0.8))]},
        "thigh_l": {"rot": [(AX_X, -0.008 * s(p))]},
        "thigh_r": {"rot": [(AX_X, 0.008 * s(p))]},
    }


def walk_pose(t: float) -> dict[str, dict]:
    """1 s in-place heavy armoured walk loop, t in [0, 1]."""
    p = 2.0 * math.pi * t
    s = math.sin
    c = math.cos
    thigh = 0.36 * s(p)
    knee_l = 0.10 + 0.36 * (0.5 + 0.5 * c(p + 0.3))
    knee_r = 0.10 + 0.36 * (0.5 + 0.5 * c(p + math.pi + 0.3))
    foot_l = -0.18 * s(p + 0.25)
    foot_r = 0.18 * s(p + 0.25)
    bob = -0.014 * c(2.0 * p) + 0.006
    arm_swing = 0.24 * s(p)
    return {
        "hips": {
            "rot": [(AX_Z, 0.05 * s(p)), (AX_X, 0.025), (AX_Y, 0.02 * s(p))],
            "loc": (0.0, 0.0, bob),
        },
        "spine": {"rot": [(AX_Z, -0.03 * s(p)), (AX_X, 0.015)]},
        "chest": {"rot": [(AX_Z, -0.06 * s(p)), (AX_X, 0.03), (AX_Y, -0.015 * s(p))]},
        "neck": {"rot": [(AX_X, -0.025)]},
        "head": {"rot": [(AX_X, -0.02 + 0.015 * c(2.0 * p)), (AX_Z, 0.03 * s(p))]},
        "shoulder_l": {"rot": [(AX_Y, 0.02 + 0.015 * s(p))]},
        "shoulder_r": {"rot": [(AX_Y, -0.02 + 0.015 * s(p))]},
        "upper_arm_l": {"rot": [(AX_Y, ARM_DROP), (AX_X, arm_swing)]},
        "upper_arm_r": {"rot": [(AX_Y, -ARM_DROP), (AX_X, -arm_swing)]},
        "forearm_l": {"rot": [(AX_X, -0.20 - 0.06 * s(p))]},
        "forearm_r": {"rot": [(AX_X, -0.20 + 0.06 * s(p))]},
        "hand_l": {"rot": [(AX_X, -0.03)]},
        "hand_r": {"rot": [(AX_X, -0.03)]},
        "thigh_l": {"rot": [(AX_X, -thigh)]},
        "thigh_r": {"rot": [(AX_X, thigh)]},
        "shin_l": {"rot": [(AX_X, knee_l)]},
        "shin_r": {"rot": [(AX_X, knee_r)]},
        "foot_l": {"rot": [(AX_X, foot_l)]},
        "foot_r": {"rot": [(AX_X, foot_r)]},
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
    rest_rot = {b.name: b.matrix_local.to_quaternion() for b in arm_obj.data.bones}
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
                loc_local = rest_q.inverted() @ Vector(loc)
                pb.location = loc_local
                pb.keyframe_insert("location", frame=frame)
            else:
                pb.location = (0.0, 0.0, 0.0)
    for layer in act.layers:
        for strip in layer.strips:
            for channelbag in strip.channelbags:
                for fcurve in channelbag.fcurves:
                    for kp in fcurve.keyframe_points:
                        kp.interpolation = "LINEAR"
    # Verify loop closure: first and last frame poses must match exactly.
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
    for act in [a for a in bpy.data.actions if a.name in ("Idle", "Walk")]:
        bpy.data.actions.remove(act)
    build_action(arm_obj, "Idle", IDLE_FRAMES, IDLE_KEY_STEP, idle_pose)
    build_action(arm_obj, "Walk", WALK_FRAMES, WALK_KEY_STEP, walk_pose)
    set_active_action(arm_obj, "Idle")
    bpy.context.scene.frame_start = 1
    bpy.context.scene.frame_end = IDLE_FRAMES
    bpy.context.scene.frame_set(1)
    log(f"actions present: {[a.name for a in bpy.data.actions]}")


# ---------------------------------------------------------------------------
# Preview renders (Workbench textured, headless)
# ---------------------------------------------------------------------------


def setup_render(scene: bpy.types.Scene, shots_dir: Path) -> bpy.types.Object:
    shots_dir.mkdir(parents=True, exist_ok=True)
    scene.render.engine = "BLENDER_WORKBENCH"
    shading = scene.display.shading
    shading.light = "STUDIO"
    shading.show_cavity = True
    shading.cavity_type = "BOTH"
    shading.color_type = "TEXTURE"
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
    cam_data.ortho_scale = 2.5
    cam = bpy.data.objects.new("PreviewCam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    return cam


def render_shot(scene, cam, path: Path, location, target=(0.0, 0.0, 1.02)) -> None:
    cam.location = location
    direction = Vector(target) - Vector(location)
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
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
    front = (0.0, -5.5, 1.02)
    three_quarter = (3.2, -3.8, 1.7)
    side = (5.5, 0.0, 1.02)

    # 1) Rest A-pose.
    set_active_action(arm_obj, None)
    reset_pose(arm_obj)
    scene.frame_set(1)
    render_shot(scene, cam, shots_dir / "knight_rig_rest_front.png", front)
    render_shot(scene, cam, shots_dir / "knight_rig_rest_threequarter.png", three_quarter)

    # 2) Test pose: arms out/raised, torso twist, left leg lifted, head turned.
    # Verify the evaluated mesh stays finite and actually deforms.
    test_pose = {
        "spine": {"rot": [(AX_X, 0.08), (AX_Z, 0.10)]},
        "chest": {"rot": [(AX_Z, 0.15), (AX_X, 0.04)]},
        "neck": {"rot": [(AX_Z, 0.08)]},
        "head": {"rot": [(AX_Z, 0.30), (AX_X, 0.10), (AX_Y, 0.08)]},
        "shoulder_l": {"rot": [(AX_Y, -0.15)]},
        "upper_arm_l": {"rot": [(AX_Y, -0.45)]},
        "forearm_l": {"rot": [(AX_X, -0.55)]},
        "hand_l": {"rot": [(AX_X, -0.15)]},
        "shoulder_r": {"rot": [(AX_Y, 0.10)]},
        "upper_arm_r": {"rot": [(AX_Y, -0.10), (AX_X, 0.35)]},
        "forearm_r": {"rot": [(AX_X, -0.45)]},
        "hand_r": {"rot": [(AX_X, -0.15)]},
        "thigh_l": {"rot": [(AX_X, -0.65)]},
        "shin_l": {"rot": [(AX_X, 0.85)]},
        "foot_l": {"rot": [(AX_X, 0.15)]},
        "thigh_r": {"rot": [(AX_X, 0.12)]},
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
    render_shot(scene, cam, shots_dir / "knight_rig_testpose_threequarter.png", three_quarter)
    render_shot(scene, cam, shots_dir / "knight_rig_testpose_side.png", side)

    # 3) Idle and Walk samples from the active actions.
    reset_pose(arm_obj)
    set_active_action(arm_obj, "Idle")
    scene.frame_set(16)
    render_shot(scene, cam, shots_dir / "knight_rig_idle_f16.png", three_quarter)

    set_active_action(arm_obj, "Walk")
    for frame in (1, 8, 16, 23):
        scene.frame_set(frame)
        render_shot(scene, cam, shots_dir / f"knight_rig_walk_f{frame:02d}.png", three_quarter)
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
# FBX export
# ---------------------------------------------------------------------------


def export_fbx(scene, mesh_obj, arm_obj, out_path: Path) -> None:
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
    scene.frame_set(1)
    bpy.context.view_layer.update()

    log(f"exporting FBX: {out_path}")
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
    if size > MAX_FBX_BYTES:
        fail(f"exported FBX is unexpectedly large ({size} bytes); textures embedded?")
    log(
        f"exported {out_path.name}: {size} bytes ({size / (1024 * 1024):.2f} MiB) "
        f"in {time.perf_counter() - started:.2f}s"
    )


# ---------------------------------------------------------------------------
# Re-import verification
# ---------------------------------------------------------------------------


def verify_export(opts: dict, expected_verts: int, expected_polys: int) -> None:
    out_path: Path = opts["out"]
    log(f"re-importing exported FBX for verification: {out_path.name}")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    result = bpy.ops.import_scene.fbx(filepath=str(out_path))
    if "FINISHED" not in result:
        fail(f"verification FBX import returned {result}")
    objects = list(bpy.context.scene.objects)
    armatures = [o for o in objects if o.type == "ARMATURE"]
    meshes = [o for o in objects if o.type == "MESH"]
    if len(armatures) != 1 or len(meshes) != 1:
        fail(
            f"re-import expected 1 armature + 1 mesh, got "
            f"{len(armatures)} armature(s), {len(meshes)} mesh(es)"
        )
    arm = armatures[0]
    mesh = meshes[0]
    me = mesh.data

    bone_names = [b.name for b in arm.data.bones]
    if len(bone_names) != len(BONES):
        fail(f"re-import bone count {len(bone_names)} != {len(BONES)}")
    missing_bones = [b[0] for b in BONES if b[0] not in bone_names]
    if missing_bones:
        fail(f"re-import missing bones: {missing_bones}")

    # Hierarchy must be acyclic and parents present.
    for bone in arm.data.bones:
        seen = set()
        cur = bone
        while cur.parent is not None:
            if cur.name in seen:
                fail(f"bone hierarchy cycle at '{cur.name}'")
            seen.add(cur.name)
            cur = cur.parent

    if len(me.uv_layers) == 0:
        fail("re-import mesh has no UV layer")

    # World bbox ~2.0 m tall, feet on z=0.
    wm = mesh.matrix_world
    co = np.array([tuple(wm @ v.co) for v in me.vertices])
    if not np.all(np.isfinite(co)):
        fail("re-import mesh has non-finite vertices")
    height = float(co[:, 2].max() - co[:, 2].min())
    zmin = float(co[:, 2].min())
    log(
        f"re-import mesh: verts={len(me.vertices)} (source {expected_verts}) "
        f"polys={len(me.polygons)} (source {expected_polys}) "
        f"bbox height={height:.4f} zmin={zmin:.4f}"
    )
    if abs(height - TARGET_HEIGHT) > 0.02:
        fail(f"re-import height {height:.4f} m not ~{TARGET_HEIGHT} m")
    if abs(zmin) > 0.005:
        fail(f"re-import feet not on z=0: zmin={zmin:.4f}")

    # Weights: coverage, <=4 influences, normalized sums, all deform groups used.
    group_names = {g.index: g.name for g in mesh.vertex_groups}
    deform_groups = set(DEFORM_BONES)
    if not deform_groups.issubset(set(group_names.values())):
        fail(
            "re-import vertex groups missing deform bones: "
            f"{sorted(deform_groups - set(group_names.values()))}"
        )
    uncovered = 0
    over_limit = 0
    max_influences = 0
    max_sum_error = 0.0
    used = set()
    for v in me.vertices:
        influences = 0
        total = 0.0
        for g in v.groups:
            w = g.weight
            if not math.isfinite(w) or w < 0.0:
                fail(f"re-import vertex {v.index} has invalid weight {w}")
            if w > 0.0:
                influences += 1
                total += w
                used.add(group_names[g.group])
        if influences == 0:
            uncovered += 1
        if influences > MAX_INFLUENCES:
            over_limit += 1
        max_influences = max(max_influences, influences)
        max_sum_error = max(max_sum_error, abs(total - 1.0))
    unused_groups = sorted(deform_groups - used)
    log(
        f"re-import weights: uncovered={uncovered} over_limit={over_limit} "
        f"max_influences={max_influences} max_sum_error={max_sum_error:.2e} "
        f"used_groups={len(used & deform_groups)}/{len(deform_groups)}"
    )
    if uncovered or over_limit or max_sum_error > 1e-3:
        fail("re-import skin weights violate invariants")
    if unused_groups:
        fail(f"re-import has empty deform vertex groups: {unused_groups}")

    # Actions Idle/Walk must exist (names are prefixed by the FBX exporter).
    actions = {a.name: a for a in bpy.data.actions}
    log(f"re-import actions: {sorted(actions)}")
    for wanted in ("Idle", "Walk"):
        matches = [a for name, a in actions.items() if name == wanted or name.endswith("|" + wanted)]
        if not matches:
            fail(f"re-import missing action '{wanted}' (got {sorted(actions)})")
        frame_range = tuple(round(v, 2) for v in matches[0].frame_range)
        log(f"  action {matches[0].name}: frame_range={frame_range}")

    # Material + external textures resolve after re-import.
    if len(me.materials) != 1 or me.materials[0] is None:
        fail(f"re-import expected 1 material, got {len(me.materials)}")
    material = me.materials[0]
    tex_images = []
    if material.node_tree is not None:
        for node in material.node_tree.nodes:
            if node.type == "TEX_IMAGE" and node.image is not None:
                tex_images.append(node.image)
    size = opts["texture_size"]
    loaded_sizes = sorted({tuple(img.size) for img in tex_images})
    log(
        f"re-import material '{material.name}': {len(tex_images)} texture node(s) "
        f"sizes={loaded_sizes} files={[Path(bpy.path.abspath(i.filepath)).name for i in tex_images]}"
    )
    if len(tex_images) < 4:
        fail(f"re-import expected 4 material textures, got {len(tex_images)}")
    if any(tuple(img.size) != (size, size) for img in tex_images):
        fail(f"re-import texture sizes {loaded_sizes} != ({size}, {size})")
    for img in tex_images:
        path = Path(bpy.path.abspath(img.filepath))
        if not path.is_file():
            fail(f"re-import texture file does not resolve: {path}")
    for key, name in TEXTURE_NAMES.items():
        p = opts["textures_dir"] / name
        if not p.is_file() or p.stat().st_size == 0:
            fail(f"expected extracted texture missing: {p}")
    log("re-import verification passed")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    opts = parse_args(argv)
    started = time.perf_counter()
    log(f"Blender {bpy.app.version_string}")
    scene = reset_scene()
    mesh_obj = import_knight(opts["src"])
    normalize_mesh(mesh_obj)
    textures = extract_textures(mesh_obj, opts["textures_dir"], opts["texture_size"])
    repoint_material_textures(mesh_obj, textures)
    arm_obj = build_armature(scene)
    assign_weights(mesh_obj, arm_obj)
    build_actions(arm_obj)
    if opts["render"]:
        render_previews(scene, mesh_obj, arm_obj, opts["shots_dir"])
    expected_verts = len(mesh_obj.data.vertices)
    expected_polys = len(mesh_obj.data.polygons)
    export_fbx(scene, mesh_obj, arm_obj, opts["out"])
    if opts["verify"]:
        verify_export(opts, expected_verts, expected_polys)

    log("summary:")
    log(f"  fbx: {opts['out']} ({opts['out'].stat().st_size} bytes)")
    log(
        f"  mesh: {MESH_OBJECT_NAME} verts={expected_verts} polys={expected_polys} "
        f"materials=1 uv_layers=1"
    )
    log(
        f"  armature: {ARMATURE_OBJECT_NAME} bones={len(BONES)} "
        f"deform={len(DEFORM_BONES)} sockets={len(BONES) - len(DEFORM_BONES) - 1}"
    )
    log(f"  textures: {', '.join(p.name for p in textures.values())} in {opts['textures_dir']}")
    log(f"  actions: Idle ({IDLE_FRAMES} frames), Walk ({WALK_FRAMES} frames)")
    log(f"  total time: {time.perf_counter() - started:.2f}s")


if __name__ == "__main__":
    main()
