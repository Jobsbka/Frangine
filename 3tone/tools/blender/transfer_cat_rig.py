"""Transfer the old cat rig onto a new kitten FBX and export a rigged FBX.

Run headless from the repository root:

    blender -b --factory-startup -P 3tone/tools/blender/transfer_cat_rig.py -- [options]

Options (everything after ``--``):
    --src PATH            new kitten FBX (default: <repo>/кир/3D/котенок.fbx)
    --old-rig PATH        old working cat rig FBX
                          (default: 3tone/examples/3d/cat_rigged.fbx)
    --out PATH            output rigged FBX
                          (default: 3tone/examples/3d/kitten_rigged.fbx)
    --textures-dir DIR    extracted/composed texture directory
                          (default: 3tone/examples/3d)
    --texture-size N      extracted/composed map size, 256..4096 (default: 1024)
    --target-height F     normalized height in metres (default: 0.34;
                          GDD range 0.32..0.35)
    --uv-scale F          fur detail tiling repeat across the albedo (default: 4)
    --fur-strength F      fur overlay strength 0..1 (default: 0.75)
    --seed N              deterministic fur RNG seed (default: 20261230)
    --shots-dir DIR       preview screenshots directory
                          (default: %TEMP%/opencode/gui/shots)
    --skip-fur            skip procedural fur detail generation/compositing
    --skip-render         do not render preview screenshots
    --skip-verify         do not re-import the exported FBX for verification

What it does:
    1. Validates the source mesh and *refuses* the knight mesh (the old
       mistaken ``котенок.fbx`` was a copy of the static knight: 10751 verts /
       10470 polys, height 1.143, width/height ~0.70, depth/height ~0.22).
    2. Applies the import rotation (X = 90 deg), centres the mesh on the feet,
       puts the feet on z = 0 and uniformly scales it to ``--target-height``.
    3. Extracts the source PBR textures as ``kitten_albedo.png``,
       ``kitten_normal.png``, ``kitten_roughness.png``, ``kitten_metallic.png``
       (when the source has no images, e.g. the old cat round-trip, the old
       ``cat_rigged_albedo.png`` is copied as the albedo fallback).
    4. Imports the old cat rig, scales its skeleton proportionally to the new
       height (same 22 bones / hierarchy), transfers skin weights by nearest
       surface interpolation (DataTransfer, POLYINTERP_NEAREST) with a
       geometric inverse-distance fallback, then clamps to top-4 weights and
       normalizes them (no uncovered vertices, all groups used or pruned).
    5. Retargets the old ``Idle`` (2 s) and ``Walk`` (1 s) actions frame by
       frame to the new armature (rotations preserved, translations scaled).
    6. Generates the procedural fur detail maps (``kitten_fur_textures.py``),
       composes them over the new kitten albedo/normal/roughness/metallic in
       the mesh's own UV space (``kitten_*_fur.png`` + ``kitten_fur_mask.png``)
       and wires the material to the composed maps (external PNG references,
       no embedded textures).
    7. Exports binary FBX (-Z forward / Y up, armature + mesh + Idle/Walk),
       renders previews and re-imports the FBX for verification.

The script is deterministic. It exits non-zero with a clear message when a
precondition or postcondition fails.
"""

from __future__ import annotations

import math
import os
import shutil
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
sys.dont_write_bytecode = True  # keep tools/blender free of __pycache__
import kitten_fur_textures as fur  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

FPS = 30
MAX_INFLUENCES = 4
MIN_WEIGHT = 0.005
DIST_EPS = 0.01
TARGET_HEIGHT_DEFAULT = 0.34
GDD_HEIGHT_RANGE = (0.32, 0.35)
MAX_FBX_BYTES = 150 * 1024 * 1024
MAX_SOURCE_VERTS = 1_500_000
MAX_SOURCE_POLYS = 1_500_000

ARMATURE_OBJECT_NAME = "KittenRig"
ARMATURE_DATA_NAME = "KittenRigData"
MESH_OBJECT_NAME = "Kitten"
MESH_DATA_NAME = "KittenMesh"

TEXTURE_NAMES = {
    "albedo": "kitten_albedo.png",
    "normal": "kitten_normal.png",
    "roughness": "kitten_roughness.png",
    "metallic": "kitten_metallic.png",
}
FINAL_TEXTURE_NAMES = {
    "albedo": "kitten_albedo_fur.png",
    "normal": "kitten_normal_fur.png",
    "roughness": "kitten_roughness_fur.png",
    "metallic": "kitten_metallic_fur.png",
}


def log(message: str) -> None:
    print(f"[transfer_cat_rig] {message}", flush=True)


def fail(message: str) -> "NoReturn":  # type: ignore[name-defined]
    print(f"[transfer_cat_rig] ERROR: {message}", file=sys.stderr, flush=True)
    raise SystemExit(1)


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------


def parse_args(argv: list[str]) -> dict:
    engine_dir = SCRIPT_DIR.parents[1]  # <repo>/3tone
    repo_root = engine_dir.parent
    temp_root = Path(
        os.environ.get("TEMP") or os.environ.get("TMP") or "/tmp"
    ).resolve()
    opts = {
        "src": repo_root / "кир" / "3D" / "котенок.fbx",
        "old_rig": engine_dir / "examples" / "3d" / "cat_rigged.fbx",
        "out": engine_dir / "examples" / "3d" / "kitten_rigged.fbx",
        "textures_dir": engine_dir / "examples" / "3d",
        "texture_size": 1024,
        "target_height": TARGET_HEIGHT_DEFAULT,
        "uv_scale": 4.0,
        "fur_strength": 0.75,
        "seed": fur.DEFAULT_SEED,
        "shots_dir": temp_root / "opencode" / "gui" / "shots",
        "fur": True,
        "render": True,
        "verify": True,
    }
    value_keys = {
        "--src": "src",
        "--old-rig": "old_rig",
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
        if arg in ("--texture-size", "--seed"):
            if i + 1 >= len(argv):
                fail(f"option {arg} requires a value")
            try:
                value = int(argv[i + 1])
            except ValueError:
                fail(f"{arg} expects an integer, got {argv[i + 1]!r}")
            if arg == "--texture-size":
                if not 256 <= value <= 4096:
                    fail(f"--texture-size out of range 256..4096: {value}")
                opts["texture_size"] = value
            else:
                if value < 0:
                    fail(f"--seed must be non-negative: {value}")
                opts["seed"] = value
            i += 2
            continue
        if arg in ("--target-height", "--uv-scale", "--fur-strength"):
            if i + 1 >= len(argv):
                fail(f"option {arg} requires a value")
            try:
                value = float(argv[i + 1])
            except ValueError:
                fail(f"{arg} expects a number, got {argv[i + 1]!r}")
            if not math.isfinite(value):
                fail(f"{arg} must be finite")
            if arg == "--target-height":
                if not 0.20 <= value <= 0.60:
                    fail(f"--target-height out of range 0.20..0.60: {value}")
                opts["target_height"] = value
            elif arg == "--uv-scale":
                if not 0.25 <= value <= 64.0:
                    fail(f"--uv-scale out of range 0.25..64: {value}")
                opts["uv_scale"] = value
            else:
                if not 0.0 <= value <= 1.0:
                    fail(f"--fur-strength out of range 0..1: {value}")
                opts["fur_strength"] = value
            i += 2
            continue
        if arg == "--skip-fur":
            opts["fur"] = False
            i += 1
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
    for key in ("src", "old_rig", "out", "textures_dir", "shots_dir"):
        opts[key] = Path(opts[key]).resolve()
    if opts["out"] == opts["src"]:
        fail("--out must not overwrite --src")
    target = opts["target_height"]
    if not (GDD_HEIGHT_RANGE[0] - 0.02 <= target <= GDD_HEIGHT_RANGE[1] + 0.02):
        log(
            f"warning: target height {target:.3f} m is outside the GDD kitten "
            f"range {GDD_HEIGHT_RANGE[0]}..{GDD_HEIGHT_RANGE[1]} m"
        )
    return opts


# ---------------------------------------------------------------------------
# Scene / import helpers
# ---------------------------------------------------------------------------


def reset_scene() -> bpy.types.Scene:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.render.fps_base = 1.0
    scene.frame_start = 1
    scene.frame_end = 61
    scene.frame_set(1)
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    return scene


def vertex_coords(me: bpy.types.Mesh) -> np.ndarray:
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    return co.reshape(-1, 3).astype(np.float64)


def world_coords(obj: bpy.types.Object) -> np.ndarray:
    local = vertex_coords(obj.data)
    m = np.array(obj.matrix_world, dtype=np.float64)
    return local @ m[:3, :3].T + m[:3, 3]


def bbox_summary(coords: np.ndarray) -> str:
    return (
        f"x[{coords[:, 0].min():.3f}, {coords[:, 0].max():.3f}] "
        f"y[{coords[:, 1].min():.3f}, {coords[:, 1].max():.3f}] "
        f"z[{coords[:, 2].min():.3f}, {coords[:, 2].max():.3f}]"
    )


def purge_actions() -> None:
    for act in list(bpy.data.actions):
        bpy.data.actions.remove(act)


def import_source_mesh(src_path: Path) -> bpy.types.Object:
    if not src_path.is_file():
        fail(f"source FBX not found: {src_path}")
    log(f"importing new kitten FBX: {src_path} ({src_path.stat().st_size} bytes)")
    started = time.perf_counter()
    try:
        result = bpy.ops.import_scene.fbx(filepath=str(src_path))
    except Exception as exc:  # pragma: no cover
        fail(f"FBX import failed: {exc}")
    if "FINISHED" not in result:
        fail(f"FBX import returned {result}")
    objects = list(bpy.context.scene.objects)
    meshes = [o for o in objects if o.type == "MESH"]
    armatures = [o for o in objects if o.type == "ARMATURE"]
    if len(meshes) != 1:
        fail(f"expected exactly one mesh in {src_path.name}, got {len(meshes)}")
    mesh_obj = meshes[0]
    if armatures:
        log(
            f"source already has {len(armatures)} armature(s); ignoring its skeleton "
            "and re-binding to the proven old cat rig (Idle/Walk retargeted)"
        )
        for obj in objects:
            if obj.type == "ARMATURE":
                bpy.data.objects.remove(obj, do_unlink=True)
        mesh_obj.parent = None
        mesh_obj.matrix_world = Matrix.Identity(4)
        for mod in list(mesh_obj.modifiers):
            if mod.type == "ARMATURE":
                mesh_obj.modifiers.remove(mod)
        mesh_obj.animation_data_clear()
        purge_actions()
    for other in list(bpy.context.scene.objects):
        if other is not mesh_obj:
            bpy.data.objects.remove(other, do_unlink=True)

    bpy.ops.object.select_all(action="DESELECT")
    mesh_obj.select_set(True)
    bpy.context.view_layer.objects.active = mesh_obj
    raw_rot = tuple(round(v, 4) for v in mesh_obj.rotation_euler)
    log(
        f"imported object '{mesh_obj.name}': rot={raw_rot} "
        f"scale={tuple(round(v, 4) for v in mesh_obj.scale)}"
    )
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    mesh_obj.name = MESH_OBJECT_NAME
    mesh_obj.data.name = MESH_DATA_NAME
    mesh_obj.location = (0.0, 0.0, 0.0)
    mesh_obj.rotation_euler = (0.0, 0.0, 0.0)
    mesh_obj.scale = (1.0, 1.0, 1.0)
    for g in list(mesh_obj.vertex_groups):
        mesh_obj.vertex_groups.remove(g)

    me = mesh_obj.data
    if len(me.vertices) == 0 or len(me.polygons) == 0:
        fail("source mesh is empty")
    if len(me.vertices) > MAX_SOURCE_VERTS or len(me.polygons) > MAX_SOURCE_POLYS:
        fail(
            f"source mesh too large ({len(me.vertices)} verts, "
            f"{len(me.polygons)} polys; limits {MAX_SOURCE_VERTS}/{MAX_SOURCE_POLYS})"
        )
    if len(me.uv_layers) == 0:
        fail("source mesh has no UV layer; cannot apply UV textures/fur")
    log(
        f"imported {len(me.vertices)} verts, {len(me.polygons)} polys, "
        f"uv={[u.name for u in me.uv_layers]}, materials={len(me.materials)} "
        f"in {time.perf_counter() - started:.2f}s"
    )
    return mesh_obj


def reject_if_knight(mesh_obj: bpy.types.Object, src_path: Path) -> None:
    """Refuse the knight mesh (old mistaken котенок.fbx) and invalid shapes."""
    me = mesh_obj.data
    co = vertex_coords(me)
    if not np.all(np.isfinite(co)):
        fail("source mesh has non-finite vertex coordinates")
    mn = co.min(axis=0)
    mx = co.max(axis=0)
    width, depth, height = (mx - mn).tolist()
    if height <= 0.0:
        fail("source mesh has zero height")
    n_verts = len(me.vertices)
    n_polys = len(me.polygons)
    wh = width / height
    dh = depth / height
    log(
        f"source shape: bbox {bbox_summary(co)} height={height:.4f} "
        f"w/h={wh:.3f} d/h={dh:.3f} verts={n_verts} polys={n_polys}"
    )
    # Fingerprints of the knight mesh (both the old 563 KB copy and the 33 MB one).
    exact_counts = abs(n_verts - 10751) <= 250 and abs(n_polys - 10470) <= 250
    knight_shape = (
        1.0 <= height <= 1.35
        and 0.64 <= wh <= 0.76
        and 0.17 <= dh <= 0.27
        and 8000 <= n_polys <= 15000
        and 8000 <= n_verts <= 15000
    )
    if exact_counts or knight_shape:
        fail(
            f"source {src_path.name} looks like the KNIGHT static mesh "
            f"(verts={n_verts}, polys={n_polys}, height={height:.3f}, "
            f"w/h={wh:.3f}, d/h={dh:.3f}), not a kitten. Refusing to rig it as "
            "the kitten; provide the designer kitten FBX (T-pose, pointed ears, "
            "tail, kitten armour)."
        )
    # Upright T/A-pose kitten should be taller than half its max horizontal extent.
    if height < 0.5 * max(width, depth):
        fail(
            f"source mesh does not look upright (height={height:.3f}, "
            f"width={width:.3f}, depth={depth:.3f}); wrong axes or mesh?"
        )
    if height < 0.05 or height > 1000.0:
        fail(f"unexpected source height {height:.4f} (units?); refusing")


def normalize_mesh(mesh_obj: bpy.types.Object, target_height: float) -> dict:
    me = mesh_obj.data
    co = vertex_coords(me)
    zmin = float(co[:, 2].min())
    zmax = float(co[:, 2].max())
    height = zmax - zmin
    # Feet band: lowest 2% of the bunny/kitten (excludes the tail).
    foot = co[co[:, 2] <= zmin + 0.02 * height]
    if foot.shape[0] == 0:
        fail("could not identify foot vertices for pivot alignment")
    foot_cx = 0.5 * (float(foot[:, 0].min()) + float(foot[:, 0].max()))
    foot_cy = 0.5 * (float(foot[:, 1].min()) + float(foot[:, 1].max()))
    scale = target_height / height
    co[:, 0] -= foot_cx
    co[:, 1] -= foot_cy
    co[:, 2] -= zmin
    co *= scale
    me.vertices.foreach_set("co", co.astype(np.float32).ravel())
    me.update()
    me.calc_loop_triangles()

    co = vertex_coords(me)
    zmin2 = float(co[:, 2].min())
    height2 = float(co[:, 2].max() - zmin2)
    log(
        f"normalized bbox: {bbox_summary(co)} height={height2:.4f} "
        f"(uniform scale {scale:.4f}, feet pivot shift x={-foot_cx:.4f} y={-foot_cy:.4f})"
    )
    if abs(height2 - target_height) > 1e-3:
        fail(f"normalized height {height2:.4f} != {target_height}")
    if abs(zmin2) > 1e-4:
        fail(f"normalized feet not on z=0: zmin={zmin2:.6f}")
    return {
        "source_height": height,
        "scale": scale,
        "height": height2,
        "foot_center": (foot_cx, foot_cy),
        "zmin": zmin,
    }


# ---------------------------------------------------------------------------
# Texture extraction
# ---------------------------------------------------------------------------


def find_principled(material):
    if material is None or material.node_tree is None:
        return None
    for node in material.node_tree.nodes:
        if node.type == "BSDF_PRINCIPLED":
            return node
    return None


def image_from_socket(socket, visited=None):
    if visited is None:
        visited = set()
    if socket is None or not socket.is_linked:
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


def _save_scaled_png(img: bpy.types.Image, dst: Path, size: int, check_std: bool) -> dict:
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_size = tuple(img.size)
    if src_size[0] <= 0 or src_size[1] <= 0:
        fail(f"texture '{img.name}' has invalid size {src_size}")
    started = time.perf_counter()
    work = img.copy()
    work.name = f"_extract_{dst.stem}"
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
    check = bpy.data.images.load(str(dst), check_existing=False)
    try:
        out_size = tuple(check.size)
        if out_size != (size, size):
            fail(f"extracted {dst.name} has size {out_size}, expected {(size, size)}")
        px = np.empty(size * size * 4, dtype=np.float32)
        check.pixels.foreach_get(px)
        px = px.reshape(-1, 4)[:, :3]
        if not np.all(np.isfinite(px)):
            fail(f"extracted {dst.name} contains non-finite pixels")
        std = float(px.std(axis=0).mean())
        mean = tuple(round(float(v), 3) for v in px.mean(axis=0))
        if check_std and std < 0.002:
            fail(f"extracted {dst.name} looks blank (std {std:.4f})")
    finally:
        bpy.data.images.remove(check)
    log(
        f"extracted {dst.name}: {img.name} {src_size} -> {out_size} "
        f"mean={mean} std={std:.3f} {dst.stat().st_size} bytes "
        f"in {time.perf_counter() - started:.2f}s"
    )
    return {"path": dst, "src_size": src_size, "std": std}


def extract_textures(
    mesh_obj: bpy.types.Object,
    textures_dir: Path,
    size: int,
    old_rig_path: Path,
) -> dict:
    textures_dir.mkdir(parents=True, exist_ok=True)
    material = mesh_obj.data.materials[0] if mesh_obj.data.materials else None
    bsdf = find_principled(material)
    found = {}
    if bsdf is not None:
        for key, socket in (
            ("albedo", bsdf.inputs["Base Color"]),
            ("normal", bsdf.inputs["Normal"]),
            ("roughness", bsdf.inputs["Roughness"]),
            ("metallic", bsdf.inputs["Metallic"]),
        ):
            img = image_from_socket(socket)
            if img is not None:
                found[key] = img
    if material is None or bsdf is None:
        log("warning: source material has no Principled BSDF; extracting no textures")
    extracted = {}
    for key, img in found.items():
        dst = textures_dir / TEXTURE_NAMES[key]
        extracted[key] = _save_scaled_png(img, dst, size, check_std=(key == "albedo"))

    missing = [k for k in TEXTURE_NAMES if k not in extracted]
    if "albedo" in missing:
        # Round-trip fallback (old cat_rigged.fbx has no embedded textures).
        candidates = [
            old_rig_path.parent / "cat_rigged_albedo.png",
            textures_dir / "cat_rigged_albedo.png",
        ]
        fallback = next((p for p in candidates if p.is_file()), None)
        if fallback is None:
            fail(
                "source has no albedo texture and no fallback "
                f"{old_rig_path.parent / 'cat_rigged_albedo.png'} exists"
            )
        dst = textures_dir / TEXTURE_NAMES["albedo"]
        if dst.resolve() != fallback.resolve():
            shutil.copyfile(fallback, dst)
        log(f"no albedo in source; copied fallback {fallback.name} -> {dst.name}")
        extracted["albedo"] = {"path": dst, "src_size": (0, 0), "std": 0.0}
        missing.remove("albedo")
    if missing:
        log(
            f"source lacks texture map(s): {', '.join(missing)}; "
            "synthesizing neutral fallback PNGs"
        )
        for key in list(missing):
            dst = textures_dir / TEXTURE_NAMES[key]
            if key == "normal":
                arr = np.empty((size, size, 3), dtype=np.float64)
                arr[:, :, 0] = 0.5
                arr[:, :, 1] = 0.5
                arr[:, :, 2] = 1.0
                fur.image_save_rgb(dst, arr, "Non-Color")
            elif key == "roughness":
                fur.image_save_gray(dst, np.full((size, size), 0.6), "Non-Color")
            elif key == "metallic":
                fur.image_save_gray(dst, np.zeros((size, size)), "Non-Color")
            extracted[key] = {"path": dst, "src_size": (0, 0), "std": 0.0}
            missing.remove(key)
            log(f"  fallback {key}: {dst.name} {size}x{size}")
    return {k: v["path"] for k, v in extracted.items()}


# ---------------------------------------------------------------------------
# Old rig import and analysis
# ---------------------------------------------------------------------------


def import_old_rig(old_rig_path: Path) -> dict:
    if not old_rig_path.is_file():
        fail(f"old rig FBX not found: {old_rig_path}")
    log(f"importing old cat rig: {old_rig_path} ({old_rig_path.stat().st_size} bytes)")
    started = time.perf_counter()
    try:
        result = bpy.ops.import_scene.fbx(filepath=str(old_rig_path))
    except Exception as exc:  # pragma: no cover
        fail(f"old rig FBX import failed: {exc}")
    if "FINISHED" not in result:
        fail(f"old rig FBX import returned {result}")
    objects = [o for o in bpy.context.scene.objects if o.name not in (MESH_OBJECT_NAME,)]
    armatures = [o for o in objects if o.type == "ARMATURE"]
    meshes = [
        o for o in objects if o.type == "MESH" and o.name != MESH_OBJECT_NAME
    ]
    if len(armatures) != 1:
        fail(f"old rig expected 1 armature, got {len(armatures)}")
    if len(meshes) != 1:
        fail(f"old rig expected 1 mesh, got {len(meshes)}")
    old_arm = armatures[0]
    old_mesh = meshes[0]
    if len(old_arm.data.bones) < 8:
        fail(f"old rig armature has too few bones ({len(old_arm.data.bones)})")
    if len(old_arm.data.bones) > 64:
        fail(f"old rig armature exceeds 64 joints ({len(old_arm.data.bones)})")
    old_groups = [g.name for g in old_mesh.vertex_groups]
    deform_names = [
        b.name for b in old_arm.data.bones if b.name in set(old_groups)
    ]
    if len(deform_names) < 8:
        fail(
            f"old rig mesh has only {len(deform_names)} weighted deform bones; "
            "expected a full cat rig"
        )
    old_co = world_coords(old_mesh)
    zmin = float(old_co[:, 2].min())
    height = float(old_co[:, 2].max() - zmin)
    if height < 0.05:
        fail(f"old rig mesh height too small: {height}")
    foot = old_co[old_co[:, 2] <= zmin + 0.02 * height]
    pivot = np.array(
        [
            0.5 * (float(foot[:, 0].min()) + float(foot[:, 0].max())),
            0.5 * (float(foot[:, 1].min()) + float(foot[:, 1].max())),
            zmin,
        ],
        dtype=np.float64,
    )
    log(
        f"old rig: armature '{old_arm.name}' bones={len(old_arm.data.bones)} "
        f"deform_groups={len(deform_names)} mesh={len(old_mesh.data.vertices)} verts "
        f"height={height:.4f} bbox={bbox_summary(old_co)} in "
        f"{time.perf_counter() - started:.2f}s"
    )
    return {
        "arm_obj": old_arm,
        "mesh_obj": old_mesh,
        "old_coords": old_co,
        "pivot": pivot,
        "height": height,
        "deform_names": deform_names,
        "all_groups": old_groups,
    }


def make_old_reference(old: dict, scale: float) -> bpy.types.Object:
    """Duplicate the old mesh in normalized kitten space (with vertex groups)."""
    old_mesh = old["mesh_obj"]
    pivot = old["pivot"]
    co = (old["old_coords"] - pivot[None, :]) * scale
    ref_me = old_mesh.data.copy()
    ref_me.name = "_OldCatRefMesh"
    ref_me.vertices.foreach_set("co", co.astype(np.float32).ravel())
    ref_me.update()
    ref_me.calc_loop_triangles()
    ref_obj = bpy.data.objects.new("_OldCatRef", ref_me)
    bpy.context.scene.collection.objects.link(ref_obj)
    ref_obj.matrix_world = Matrix.Identity(4)
    for name in old["all_groups"]:
        ref_obj.vertex_groups.new(name=name)
    return ref_obj


# ---------------------------------------------------------------------------
# New armature (scaled copy of old rig hierarchy)
# ---------------------------------------------------------------------------


def build_new_armature(old: dict, scale: float) -> bpy.types.Object:
    old_arm = old["arm_obj"]
    pivot = old["pivot"]
    deform_set = set(old["deform_names"])
    world_m = old_arm.matrix_world.copy()
    world_rot = world_m.to_3x3()

    arm_data = bpy.data.armatures.new(ARMATURE_DATA_NAME)
    arm_obj = bpy.data.objects.new(ARMATURE_OBJECT_NAME, arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    arm_obj.location = (0.0, 0.0, 0.0)
    arm_obj.rotation_euler = (0.0, 0.0, 0.0)
    arm_obj.scale = (1.0, 1.0, 1.0)
    arm_obj.show_in_front = True
    arm_data.display_type = "OCTAHEDRAL"

    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    old_bones = list(old_arm.data.bones)
    z_axes = {}
    for bone in old_bones:
        eb = arm_data.edit_bones.new(bone.name)
        head_w = world_m @ bone.head_local
        tail_w = world_m @ bone.tail_local
        eb.head = (Vector(head_w) - Vector(pivot.tolist())) * scale
        eb.tail = (Vector(tail_w) - Vector(pivot.tolist())) * scale
        if (eb.tail - eb.head).length < 1e-5:
            fail(f"degenerate scaled bone '{bone.name}'")
        eb.use_deform = bone.name in deform_set
        z_axes[bone.name] = world_rot @ (bone.matrix_local.to_3x3() @ Vector((0.0, 0.0, 1.0)))
    for bone in old_bones:
        eb = arm_data.edit_bones[bone.name]
        if bone.parent is not None:
            eb.parent = arm_data.edit_bones[bone.parent.name]
            eb.use_connect = bone.use_connect
        eb.align_roll(z_axes[bone.name])
    bpy.ops.object.mode_set(mode="OBJECT")

    if len(arm_data.bones) != len(old_bones):
        fail(f"new armature bone count {len(arm_data.bones)} != {len(old_bones)}")
    for bone in arm_data.bones:
        if bone.parent is not None and bone.parent.name not in arm_data.bones:
            fail(f"new armature orphan bone '{bone.name}'")
    deform_count = sum(1 for b in arm_data.bones if b.use_deform)
    if deform_count != len(deform_set):
        fail(f"new armature deform bone count {deform_count} != {len(deform_set)}")
    log(
        f"built armature '{arm_obj.name}': {len(old_bones)} bones "
        f"({deform_count} deform, {len(old_bones) - deform_count} helper), scaled by {scale:.4f}"
    )
    return arm_obj


# ---------------------------------------------------------------------------
# Weight transfer (DataTransfer + geometric fallback)
# ---------------------------------------------------------------------------


def _collect_weights(mesh_obj: bpy.types.Object, deform_names: list[str]) -> tuple[np.ndarray, np.ndarray, dict]:
    """Read up to top-4 weights per vertex from the current vertex groups."""
    name_to_row = {name: i for i, name in enumerate(deform_names)}
    group_to_row = {}
    for g in mesh_obj.vertex_groups:
        if g.name in name_to_row:
            group_to_row[g.index] = name_to_row[g.name]
    count = len(mesh_obj.data.vertices)
    top = np.zeros((MAX_INFLUENCES, count), dtype=np.int32)
    vals = np.zeros((MAX_INFLUENCES, count), dtype=np.float64)
    uncovered_before = 0
    for v in mesh_obj.data.vertices:
        pairs = []
        for g in v.groups:
            if g.group not in group_to_row:
                continue
            w = float(g.weight)
            if not math.isfinite(w) or w <= 0.0:
                continue
            pairs.append((group_to_row[g.group], w))
        if not pairs:
            uncovered_before += 1
            continue
        pairs.sort(key=lambda p: (-p[1], p[0]))
        pairs = pairs[:MAX_INFLUENCES]
        total = sum(w for _, w in pairs)
        if total <= 0.0:
            uncovered_before += 1
            continue
        for slot, (row, w) in enumerate(pairs):
            top[slot, v.index] = row
            vals[slot, v.index] = w / total
    vals[vals < MIN_WEIGHT] = 0.0
    sums = vals.sum(axis=0)
    empty = sums <= 0.0
    uncovered_before += int(empty.sum())
    vals[:, ~empty] /= sums[None, ~empty]
    return top, vals, {"uncovered_before": uncovered_before}


def _geometric_weights(mesh_obj: bpy.types.Object, arm_obj: bpy.types.Object, deform_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    points = vertex_coords(mesh_obj.data)
    count = points.shape[0]
    weights = np.zeros((len(deform_names), count), dtype=np.float64)
    bones = arm_obj.data.bones
    for row, name in enumerate(deform_names):
        bone = bones[name]
        a = np.array(bone.head_local, dtype=np.float64)
        b = np.array(bone.tail_local, dtype=np.float64)
        ab = b - a
        denom = float(np.dot(ab, ab))
        if denom <= 1e-12:
            fail(f"degenerate fallback bone '{name}'")
        t = np.clip(((points - a) @ ab) / denom, 0.0, 1.0)
        closest = a + t[:, None] * ab
        dist = np.maximum(np.linalg.norm(points - closest, axis=1), DIST_EPS * 0.1)
        weights[row] = 1.0 / (dist ** 4)
    totals = weights.sum(axis=0)
    weights /= totals[None, :]
    top = np.argpartition(-weights, MAX_INFLUENCES - 1, axis=0)[:MAX_INFLUENCES]
    vals = np.take_along_axis(weights, top, axis=0)
    return top.astype(np.int32), vals.astype(np.float64)


def _reset_groups_and_assign(mesh_obj: bpy.types.Object, deform_names: list[str], top: np.ndarray, vals: np.ndarray) -> None:
    for g in list(mesh_obj.vertex_groups):
        mesh_obj.vertex_groups.remove(g)
    groups = [mesh_obj.vertex_groups.new(name=name) for name in deform_names]
    count = len(mesh_obj.data.vertices)
    top_list = top.T.tolist()
    vals_list = vals.T.tolist()
    for vertex_index in range(count):
        for slot in range(MAX_INFLUENCES):
            w = vals_list[vertex_index][slot]
            if w > 0.0:
                groups[top_list[vertex_index][slot]].add([vertex_index], float(w), "REPLACE")


def _verify_weights(mesh_obj: bpy.types.Object, deform_names: list[str], stage: str) -> dict:
    group_names = {g.index: g.name for g in mesh_obj.vertex_groups}
    if sorted(group_names.values()) != sorted(deform_names):
        fail(f"{stage}: vertex group names do not match deform bones")
    uncovered = 0
    over_limit = 0
    max_influences = 0
    min_influences = MAX_INFLUENCES + 1
    max_sum_error = 0.0
    bad = 0
    used = set()
    counts = {name: 0 for name in deform_names}
    for v in mesh_obj.data.vertices:
        influences = 0
        total = 0.0
        for g in v.groups:
            w = g.weight
            if not math.isfinite(w) or w < 0.0 or w > 1.0001:
                bad += 1
            if w > 0.0:
                influences += 1
                total += w
                gname = group_names[g.group]
                used.add(gname)
                counts[gname] += 1
        if influences == 0:
            uncovered += 1
        if influences > MAX_INFLUENCES:
            over_limit += 1
        max_influences = max(max_influences, influences)
        min_influences = min(min_influences, influences)
        max_sum_error = max(max_sum_error, abs(total - 1.0))
    unused = sorted(set(deform_names) - used)
    log(
        f"{stage}: vertices={len(mesh_obj.data.vertices)} "
        f"influences=[{min_influences},{max_influences}] uncovered={uncovered} "
        f"over_limit={over_limit} max_sum_error={max_sum_error:.2e} bad={bad} "
        f"groups_used={len(used)}/{len(deform_names)}"
    )
    if uncovered or over_limit or bad or max_sum_error > 1e-4:
        fail(f"{stage}: skin weights violate invariants")
    if unused:
        log(f"warning: deform bones without transferred vertices: {unused}")
    return {"unused": unused, "counts": counts}


def transfer_weights(new_mesh: bpy.types.Object, old_ref: bpy.types.Object, old: dict, new_arm: bpy.types.Object) -> None:
    deform_names = old["deform_names"]
    started = time.perf_counter()
    for g in list(new_mesh.vertex_groups):
        new_mesh.vertex_groups.remove(g)
    for name in deform_names:
        new_mesh.vertex_groups.new(name=name)
    bpy.ops.object.select_all(action="DESELECT")
    new_mesh.select_set(True)
    bpy.context.view_layer.objects.active = new_mesh
    mod = new_mesh.modifiers.new(name="WeightTransfer", type="DATA_TRANSFER")
    mod.object = old_ref
    mod.use_vert_data = True
    mod.data_types_verts = {"VGROUP_WEIGHTS"}
    mod.vert_mapping = "POLYINTERP_NEAREST"
    mod.layers_vgroup_select_src = "ALL"
    mod.layers_vgroup_select_dst = "NAME"
    mod.mix_mode = "REPLACE"
    mod.mix_factor = 1.0
    bpy.context.view_layer.update()
    used_fallback = False
    try:
        result = bpy.ops.object.modifier_apply(modifier=mod.name)
        if "FINISHED" not in result:
            fail(f"DataTransfer modifier returned {result}")
        top, vals, info = _collect_weights(new_mesh, deform_names)
        log(
            f"DataTransfer weights: uncovered={info['uncovered_before']} "
            f"in {time.perf_counter() - started:.2f}s"
        )
        if info["uncovered_before"] > 0:
            log("DataTransfer left uncovered vertices; using geometric fallback")
            used_fallback = True
            top, vals = _geometric_weights(new_mesh, new_arm, deform_names)
    except Exception as exc:  # pragma: no cover - fallback path
        log(f"DataTransfer failed ({exc}); using geometric fallback")
        if mod.name in new_mesh.modifiers:
            new_mesh.modifiers.remove(mod)
        used_fallback = True
        top, vals = _geometric_weights(new_mesh, new_arm, deform_names)

    if used_fallback:
        # Re-normalize top-4 (geometric already has 4); renormalize after threshold.
        pass
    # Threshold tiny weights and renormalize exactly.
    vals = vals.astype(np.float64)
    vals[vals < MIN_WEIGHT] = 0.0
    sums = vals.sum(axis=0)
    if np.any(sums <= 0.0):
        fail("weight normalization failed after thresholding (uncovered vertices)")
    vals /= sums[None, :]
    _reset_groups_and_assign(new_mesh, deform_names, top, vals)
    verify = _verify_weights(new_mesh, deform_names, "transferred weights")
    # Prune unused vertex groups so the exported skin has no empty clusters.
    if verify["unused"]:
        for name in verify["unused"]:
            g = new_mesh.vertex_groups.get(name)
            if g is not None:
                new_mesh.vertex_groups.remove(g)
        log(f"pruned {len(verify['unused'])} empty vertex group(s): {verify['unused']}")
        _verify_weights_after_prune(new_mesh, deform_names, verify["unused"])

    new_mesh.parent = new_arm
    new_mesh.matrix_parent_inverse.identity()
    for m in list(new_mesh.modifiers):
        if m.type == "ARMATURE":
            new_mesh.modifiers.remove(m)
    arm_mod = new_mesh.modifiers.new(name="Armature", type="ARMATURE")
    arm_mod.object = new_arm
    arm_mod.use_vertex_groups = True
    arm_mod.use_bone_envelopes = False
    log(f"weights assigned in {time.perf_counter() - started:.2f}s (geometric_fallback={used_fallback})")


def _verify_weights_after_prune(mesh_obj: bpy.types.Object, deform_names: list[str], pruned: list[str]) -> None:
    kept = [n for n in deform_names if n not in set(pruned)]
    _verify_weights(mesh_obj, kept, "weights after pruning empty groups")


# ---------------------------------------------------------------------------
# Actions retarget
# ---------------------------------------------------------------------------


def reset_pose(arm_obj: bpy.types.Object) -> None:
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.location = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)


def set_active_action(arm_obj: bpy.types.Object, name: str | None) -> None:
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


def _assign_imported_action(arm_obj: bpy.types.Object, act: bpy.types.Action) -> None:
    anim = arm_obj.animation_data or arm_obj.animation_data_create()
    anim.action = act
    slots = list(act.slots)
    if not slots:
        fail(f"imported action '{act.name}' has no slots")
    # Prefer an OBJECT slot.
    chosen = None
    for slot in slots:
        if getattr(slot, "target_id_type", "OBJECT") == "OBJECT":
            chosen = slot
            break
    anim.action_slot = chosen or slots[0]


def find_old_actions() -> dict[str, bpy.types.Action]:
    actions = list(bpy.data.actions)
    found = {}
    for wanted in ("Idle", "Walk"):
        matches = [
            a
            for a in actions
            if a.name == wanted
            or a.name.endswith("|" + wanted)
            or a.name.endswith("_" + wanted)
        ]
        if not matches:
            # Fallback: substring match on the tail of the name.
            matches = [a for a in actions if wanted in a.name]
        if not matches:
            fail(
                f"old rig has no '{wanted}' action (found: "
                f"{[a.name for a in actions]})"
            )
        matches.sort(key=lambda a: a.name)
        found[wanted] = matches[0]
    log(f"old rig actions: " + ", ".join(f"{k}={v.name}" for k, v in found.items()))
    return found


def sample_old_action(old_arm: bpy.types.Object, act: bpy.types.Action, scale: float) -> tuple[list[dict], tuple[int, int]]:
    scene = bpy.context.scene
    _assign_imported_action(old_arm, act)
    f0 = int(round(act.frame_range[0]))
    f1 = int(round(act.frame_range[1]))
    if f1 <= f0:
        fail(f"action '{act.name}' has invalid frame range {f0}..{f1}")
    samples = []
    for frame in range(f0, f1 + 1):
        scene.frame_set(frame)
        bpy.context.view_layer.update()
        pose = {}
        for pb in old_arm.pose.bones:
            loc, quat, scl = pb.matrix_basis.decompose()
            loc_scaled = Vector((loc.x * scale, loc.y * scale, loc.z * scale))
            pose[pb.name] = (loc_scaled, quat.copy(), Vector(scl))
        samples.append(pose)
    # Verify loop closure on the old action: first == last.
    if len(samples) >= 2:
        max_delta = 0.0
        for name in samples[0]:
            loc0, q0, s0 = samples[0][name]
            loc1, q1, s1 = samples[-1][name]
            max_delta = max(
                max_delta,
                (loc0 - loc1).length,
                1.0 - abs(q0.dot(q1)),
                (s0 - s1).length,
            )
        log(
            f"sampled old '{act.name}': frames {f0}..{f1} "
            f"({(f1 - f0) / FPS:.2f}s at {FPS} fps), loop delta {max_delta:.2e}"
        )
        if max_delta > 1e-3:
            log(f"warning: old action '{act.name}' is not loop-closed (delta {max_delta:.2e})")
    return samples, (f0, f1)


def build_action_from_samples(
    new_arm: bpy.types.Object,
    name: str,
    samples: list[dict],
    frame_start: int,
) -> bpy.types.Action:
    anim = new_arm.animation_data or new_arm.animation_data_create()
    act = bpy.data.actions.new(name)
    act.use_fake_user = True
    anim.action = act
    reset_pose(new_arm)
    prev_q = {}
    for idx, pose in enumerate(samples):
        frame = frame_start + idx
        for pb in new_arm.pose.bones:
            if pb.name not in pose:
                continue
            loc, quat, scl = pose[pb.name]
            if pb.name in prev_q and prev_q[pb.name].dot(quat) < 0.0:
                quat = -quat
            prev_q[pb.name] = quat.copy()
            pb.rotation_mode = "QUATERNION"
            pb.location = loc
            pb.rotation_quaternion = quat
            pb.scale = scl
            pb.keyframe_insert("location", frame=frame)
            pb.keyframe_insert("rotation_quaternion", frame=frame)
            pb.keyframe_insert("scale", frame=frame)
    for layer in act.layers:
        for strip in layer.strips:
            for channelbag in strip.channelbags:
                for fcurve in channelbag.fcurves:
                    for kp in fcurve.keyframe_points:
                        kp.interpolation = "LINEAR"
    # Loop closure check on the new action.
    scene = bpy.context.scene
    f0 = frame_start
    f1 = frame_start + len(samples) - 1
    anim.action = act
    anim.action_slot = list(act.slots)[0]
    scene.frame_set(f0)
    bpy.context.view_layer.update()
    first = {pb.name: pb.matrix_basis.copy() for pb in new_arm.pose.bones}
    scene.frame_set(f1)
    bpy.context.view_layer.update()
    max_delta = 0.0
    worst = ""
    for pb in new_arm.pose.bones:
        a = first[pb.name]
        b = pb.matrix_basis
        for r in range(4):
            for c in range(4):
                d = abs(a[r][c] - b[r][c])
                if d > max_delta:
                    max_delta = d
                    worst = pb.name
    log(
        f"new action '{name}': frames {f0}..{f1} "
        f"({(f1 - f0) / FPS:.2f}s), {len(samples)} sampled frames, "
        f"loop max delta {max_delta:.2e} ({worst})"
    )
    if max_delta > 1e-3:
        fail(f"new action '{name}' is not loop-closed (max delta {max_delta:.2e})")
    return act


# ---------------------------------------------------------------------------
# Material rebuild
# ---------------------------------------------------------------------------


def rebuild_material(
    mesh_obj: bpy.types.Object,
    textures_dir: Path,
    final_paths: dict,
    source_material_name: str,
) -> bpy.types.Material:
    old_mats = [m for m in mesh_obj.data.materials if m is not None]
    name = source_material_name or (old_mats[0].name if old_mats else "KittenMaterial")
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
    if mat.node_tree is None:
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (420, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (80, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    bsdf.inputs["Roughness"].default_value = 0.7
    bsdf.inputs["Metallic"].default_value = 0.0
    loaded = {}
    for key, path in final_paths.items():
        if path is None or not Path(path).is_file():
            continue
        img = bpy.data.images.load(str(path), check_existing=False)
        img.name = Path(path).stem
        img.colorspace_settings.name = "sRGB" if key == "albedo" else "Non-Color"
        loaded[key] = img
    node_positions = {
        "albedo": (-520, 220),
        "metallic": (-520, -60),
        "roughness": (-520, -220),
        "normal": (-520, -460),
    }
    for key, img in loaded.items():
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        tex.location = node_positions[key]
        if key == "albedo":
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        elif key == "metallic":
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Metallic"])
        elif key == "roughness":
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Roughness"])
        elif key == "normal":
            nmap = nt.nodes.new("ShaderNodeNormalMap")
            nmap.location = (-200, -420)
            nmap.inputs["Strength"].default_value = 1.0
            nt.links.new(tex.outputs["Color"], nmap.inputs["Color"])
            nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    mat.diffuse_color = (0.82, 0.66, 0.5, 1.0)
    mesh_obj.data.materials.clear()
    mesh_obj.data.materials.append(mat)
    for old in old_mats:
        if old is not mat and old.users == 0:
            bpy.data.materials.remove(old)
    for img in list(bpy.data.images):
        if img.users == 0:
            bpy.data.images.remove(img)
    packed = [img.name for img in bpy.data.images if img.packed_file is not None]
    if packed:
        fail(f"packed images still present after material rebuild: {packed}")
    log(
        f"material '{mat.name}' wired to external textures: "
        + ", ".join(sorted(img.name for img in loaded.values()))
    )
    return mat


# ---------------------------------------------------------------------------
# Previews
# ---------------------------------------------------------------------------


def setup_render(scene: bpy.types.Scene, shots_dir: Path, target_height: float) -> bpy.types.Object:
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
    cam_data.ortho_scale = target_height * 1.25
    cam = bpy.data.objects.new("PreviewCam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    return cam


def render_shot(scene, cam, path: Path, location, target) -> None:
    cam.location = location
    direction = Vector(target) - Vector(location)
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(path)
    bpy.context.view_layer.update()
    bpy.ops.render.render(write_still=True)
    if not path.is_file() or path.stat().st_size == 0:
        fail(f"preview render failed: {path}")
    log(f"rendered {path.name} ({path.stat().st_size} bytes)")


def render_previews(scene, mesh_obj, arm_obj, shots_dir: Path, target_height: float) -> None:
    cam = setup_render(scene, shots_dir, target_height)
    tz = target_height * 0.5
    dist = target_height * 5.0
    front = (0.0, -dist, tz)
    three_quarter = (dist * 0.55, -dist * 0.8, tz * 1.9)
    side = (dist, 0.0, tz)

    # Rest T-pose.
    set_active_action(arm_obj, None)
    reset_pose(arm_obj)
    scene.frame_set(1)
    bpy.context.view_layer.update()
    rest_co = vertex_coords(mesh_obj.data)
    render_shot(scene, cam, shots_dir / "kitten_rig_rest_front.png", front, (0.0, 0.0, tz))
    render_shot(scene, cam, shots_dir / "kitten_rig_rest_threequarter.png", three_quarter, (0.0, 0.0, tz))

    # Idle: arms lowered; check finite deformation and real movement.
    set_active_action(arm_obj, "Idle")
    scene.frame_set(16)
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = mesh_obj.evaluated_get(depsgraph)
    eval_mesh = eval_obj.to_mesh()
    eval_co = np.empty(len(eval_mesh.vertices) * 3, dtype=np.float32)
    eval_mesh.vertices.foreach_get("co", eval_co)
    eval_co = eval_co.reshape(-1, 3)
    if not np.all(np.isfinite(eval_co)):
        eval_obj.to_mesh_clear()
        fail("Idle pose produced non-finite deformed vertices")
    if len(eval_co) != len(rest_co):
        eval_obj.to_mesh_clear()
        fail("Idle pose changed vertex count")
    moved = float(np.max(np.linalg.norm(eval_co - rest_co, axis=1)))
    log(
        f"Idle f16 deformed bbox: x[{eval_co[:,0].min():.3f},{eval_co[:,0].max():.3f}] "
        f"y[{eval_co[:,1].min():.3f},{eval_co[:,1].max():.3f}] "
        f"z[{eval_co[:,2].min():.3f},{eval_co[:,2].max():.3f}], "
        f"max displacement {moved:.4f} m"
    )
    eval_obj.to_mesh_clear()
    if moved < 0.02 * (target_height / 0.34):
        fail(f"Idle pose barely deformed the kitten mesh (max displacement {moved:.4f} m)")
    render_shot(scene, cam, shots_dir / "kitten_rig_idle_f16.png", three_quarter, (0.0, 0.0, tz))

    set_active_action(arm_obj, "Walk")
    for frame in (1, 8, 16, 23):
        scene.frame_set(frame)
        render_shot(scene, cam, shots_dir / f"kitten_rig_walk_f{frame:02d}.png", three_quarter, (0.0, 0.0, tz))
    set_active_action(arm_obj, "Idle")
    scene.frame_set(1)
    reset_pose(arm_obj)

    bpy.data.objects.remove(cam, do_unlink=True)
    for cam_data in list(bpy.data.cameras):
        if cam_data.users == 0:
            bpy.data.cameras.remove(cam_data)
    for world in list(bpy.data.worlds):
        if world.users == 0:
            bpy.data.worlds.remove(world)
    scene.camera = None


# ---------------------------------------------------------------------------
# FBX export and verification
# ---------------------------------------------------------------------------


def export_fbx(scene, mesh_obj, arm_obj, out_path: Path) -> None:
    if not hasattr(bpy.ops.export_scene, "fbx"):
        fail("bpy.ops.export_scene.fbx is not available in this Blender build")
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


def verify_export(opts: dict, expected_bones: int, deform_names: list[str], expected_verts: int, expected_polys: int) -> None:
    out_path: Path = opts["out"]
    target_height = opts["target_height"]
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
    if len(bone_names) != expected_bones:
        fail(f"re-import bone count {len(bone_names)} != {expected_bones}")
    missing = [b for b in deform_names if b not in bone_names]
    if missing:
        fail(f"re-import missing deform bones: {missing}")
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
    if abs(height - target_height) > 0.01:
        fail(f"re-import height {height:.4f} m not ~{target_height} m")
    if abs(zmin) > 0.005:
        fail(f"re-import feet not on z=0: zmin={zmin:.4f}")

    group_names = {g.index: g.name for g in mesh.vertex_groups}
    if not set(group_names.values()).issubset(set(deform_names)):
        fail("re-import has vertex groups that are not deform bones")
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
    empty_groups = sorted(set(group_names.values()) - used)
    log(
        f"re-import weights: groups={len(group_names)} uncovered={uncovered} "
        f"over_limit={over_limit} max_influences={max_influences} "
        f"max_sum_error={max_sum_error:.2e} used_groups={len(used)}/{len(group_names)}"
    )
    if uncovered or over_limit or max_sum_error > 1e-3:
        fail("re-import skin weights violate invariants")
    if empty_groups:
        fail(f"re-import has empty vertex groups: {empty_groups}")

    actions = {a.name: a for a in bpy.data.actions}
    log(f"re-import actions: {sorted(actions)}")
    for wanted in ("Idle", "Walk"):
        matches = [a for name, a in actions.items() if name == wanted or name.endswith("|" + wanted)]
        if not matches:
            fail(f"re-import missing action '{wanted}' (got {sorted(actions)})")
        log(f"  action {matches[0].name}: frame_range={tuple(round(v, 2) for v in matches[0].frame_range)}")

    if len(me.materials) != 1 or me.materials[0] is None:
        fail(f"re-import expected 1 material, got {len(me.materials)}")
    material = me.materials[0]
    tex_images = []
    if material.node_tree is not None:
        for node in material.node_tree.nodes:
            if node.type == "TEX_IMAGE" and node.image is not None:
                tex_images.append(node.image)
    size = opts["texture_size"]
    log(
        f"re-import material '{material.name}': {len(tex_images)} texture(s) "
        f"sizes={sorted({tuple(i.size) for i in tex_images})} "
        f"files={[Path(bpy.path.abspath(i.filepath)).name for i in tex_images]}"
    )
    if len(tex_images) < 4:
        fail(f"re-import expected 4 material textures, got {len(tex_images)}")
    for img in tex_images:
        if tuple(img.size) != (size, size):
            fail(f"re-import texture '{img.name}' size {tuple(img.size)} != {(size, size)}")
        path = Path(bpy.path.abspath(img.filepath))
        if not path.is_file():
            fail(f"re-import texture file does not resolve: {path}")
    required = list(TEXTURE_NAMES.values())
    if opts["fur"]:
        required += list(FINAL_TEXTURE_NAMES.values()) + [
            "kitten_fur_albedo.png",
            "kitten_fur_normal.png",
            "kitten_fur_roughness.png",
            "kitten_fur_pattern.png",
            "kitten_fur_pattern.json",
            "kitten_fur_mask.png",
        ]
    for name in required:
        p = opts["textures_dir"] / name
        if not p.is_file() or p.stat().st_size == 0:
            fail(f"expected texture file missing: {p}")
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
    mesh_obj = import_source_mesh(opts["src"])
    source_material_name = (
        mesh_obj.data.materials[0].name
        if mesh_obj.data.materials and mesh_obj.data.materials[0] is not None
        else ""
    )
    reject_if_knight(mesh_obj, opts["src"])
    norm = normalize_mesh(mesh_obj, opts["target_height"])
    textures = extract_textures(mesh_obj, opts["textures_dir"], opts["texture_size"], opts["old_rig"])

    # Import the old cat rig (after the source mesh is prepared).
    old = import_old_rig(opts["old_rig"])
    scale = norm["height"] / old["height"]
    old_ref = make_old_reference(old, scale)
    new_arm = build_new_armature(old, scale)
    transfer_weights(mesh_obj, old_ref, old, new_arm)

    # Retarget actions from the old armature to the new one.
    old_actions = find_old_actions()
    samples_by_name = {}
    frames_by_name = {}
    for wanted in ("Idle", "Walk"):
        samples, frames = sample_old_action(old["arm_obj"], old_actions[wanted], scale)
        samples_by_name[wanted] = samples
        frames_by_name[wanted] = frames
    # Delete old actions before creating new ones with the same names.
    for act in list(bpy.data.actions):
        bpy.data.actions.remove(act)
    for wanted in ("Idle", "Walk"):
        build_action_from_samples(new_arm, wanted, samples_by_name[wanted], frames_by_name[wanted][0])
    set_active_action(new_arm, "Idle")
    scene.frame_start = frames_by_name["Idle"][0]
    scene.frame_end = frames_by_name["Idle"][1]
    scene.frame_set(scene.frame_start)

    old_bone_count = len(old["arm_obj"].data.bones)
    # Remove the old rig objects and temporary reference mesh.
    for obj in (old_ref, old["mesh_obj"], old["arm_obj"]):
        if obj is not None:
            bpy.data.objects.remove(obj, do_unlink=True)
    for arm_data in list(bpy.data.armatures):
        if arm_data.users == 0:
            bpy.data.armatures.remove(arm_data)
    for m in list(bpy.data.meshes):
        if m.users == 0:
            bpy.data.meshes.remove(m)
    for mat in list(bpy.data.materials):
        if mat.users == 0:
            bpy.data.materials.remove(mat)
    for img in list(bpy.data.images):
        if img.users == 0:
            bpy.data.images.remove(img)
    # Defensive: only the new armature and mesh remain in the scene.
    for obj in list(bpy.context.scene.objects):
        if obj not in (mesh_obj, new_arm):
            bpy.data.objects.remove(obj, do_unlink=True)
    if len([o for o in bpy.context.scene.objects if o.type == "ARMATURE"]) != 1:
        fail("scene cleanup failed: expected exactly one armature before export")

    # Fur maps + composite in the new mesh UV space.
    final_paths = {
        "albedo": textures.get("albedo"),
        "normal": textures.get("normal"),
        "roughness": textures.get("roughness"),
        "metallic": textures.get("metallic"),
    }
    composite = None
    if opts["fur"]:
        demo = fur.generate_detail_maps(opts["textures_dir"], opts["texture_size"], opts["seed"])
        composite = fur.compose_fur(
            textures["albedo"],
            opts["textures_dir"],
            demo["paths"],
            fur_mask=None,
            uv_scale=opts["uv_scale"],
            strength=opts["fur_strength"],
            out_albedo=opts["textures_dir"] / FINAL_TEXTURE_NAMES["albedo"],
            out_normal=opts["textures_dir"] / FINAL_TEXTURE_NAMES["normal"],
            out_roughness=opts["textures_dir"] / FINAL_TEXTURE_NAMES["roughness"],
            out_metallic=opts["textures_dir"] / FINAL_TEXTURE_NAMES["metallic"],
            save_mask=opts["textures_dir"] / "kitten_fur_mask.png",
            base_normal=textures.get("normal"),
            base_roughness=textures.get("roughness"),
            base_metallic=textures.get("metallic"),
        )
        final_paths = {
            "albedo": composite["albedo"],
            "normal": composite["normal"],
            "roughness": composite["roughness"],
            "metallic": composite["metallic"],
        }
    rebuild_material(mesh_obj, opts["textures_dir"], final_paths, source_material_name)

    if opts["render"]:
        render_previews(scene, mesh_obj, new_arm, opts["shots_dir"], opts["target_height"])

    expected_verts = len(mesh_obj.data.vertices)
    expected_polys = len(mesh_obj.data.polygons)
    new_bone_count = len(new_arm.data.bones)
    action_names = sorted(a.name for a in bpy.data.actions)
    export_fbx(scene, mesh_obj, new_arm, opts["out"])

    kept_deform = [g.name for g in mesh_obj.vertex_groups]
    if opts["verify"]:
        verify_export(
            opts,
            expected_bones=old_bone_count,
            deform_names=kept_deform,
            expected_verts=expected_verts,
            expected_polys=expected_polys,
        )

    log("summary:")
    log(f"  src: {opts['src']}")
    log(f"  old rig: {opts['old_rig']}")
    log(f"  fbx: {opts['out']} ({opts['out'].stat().st_size} bytes)")
    log(
        f"  mesh: {MESH_OBJECT_NAME} verts={expected_verts} polys={expected_polys} "
        f"height={norm['height']:.3f} m (source {norm['source_height']:.3f}, scale {norm['scale']:.4f})"
    )
    log(
        f"  armature: {ARMATURE_OBJECT_NAME} bones={new_bone_count} "
        f"deform_groups={len(kept_deform)} actions={action_names}"
    )
    if composite:
        log(
            f"  fur composite: {composite['albedo'].name} (+ normal/roughness/metallic), "
            f"mask={composite['mask'].name}, coverage={composite['coverage'] * 100:.1f}%"
        )
    log(f"  total time: {time.perf_counter() - started:.2f}s")


if __name__ == "__main__":
    main()
