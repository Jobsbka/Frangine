"""Procedural fur imitation textures for the kitten (no geometry cards/groom).

Run headless from the repository root:

    blender -b --factory-startup -P 3tone/tools/blender/kitten_fur_textures.py -- [options]

Default mode (demo maps + previews):
    --out-dir DIR        output directory (default: 3tone/examples/3d)
    --size N             map size, 256..2048 (default: 1024)
    --seed N             deterministic RNG seed (default: 20261230)
    --shots-dir DIR      preview screenshots directory
                         (default: %TEMP%/opencode/gui/shots)
    --skip-render        do not render preview screenshots

Composite mode (overlay fur detail on a new kitten albedo using its UVs):
    --kitten-albedo PATH  new kitten albedo PNG in the mesh's UV space
    --fur-mask PATH       optional grayscale mask (1 = fur, 0 = armor/bow/etc.);
                          if omitted it is classified from the albedo colours
    --uv-scale FLOAT      detail tiling repeat across the albedo (default: 4)
    --strength FLOAT      detail strength 0..1 (default: 0.85)
    --out-albedo PATH     composited albedo (default: <out-dir>/kitten_albedo_fur.png)
    --out-normal PATH     composited normal map (default: <out-dir>/kitten_normal_fur.png)
    --out-roughness PATH  composited roughness (default: <out-dir>/kitten_roughness_fur.png)
    --out-metallic PATH   composited metallic (default: <out-dir>/kitten_metallic_fur.png)
    --save-mask PATH      save the fur mask used (default: <out-dir>/kitten_fur_mask.png)
    --base-normal PATH    base normal map to combine with the fur normal
                          (default: <out-dir>/kitten_normal.png if it exists)
    --base-roughness PATH base roughness map
                          (default: <out-dir>/kitten_roughness.png if it exists)
    --base-metallic PATH  base metallic map
                          (default: <out-dir>/kitten_metallic.png if it exists)

Generated maps (tileable, seamless via periodic spectral synthesis):
    kitten_fur_albedo.png     base-colour detail tile (mid-grey warm strand
                              highlights/grooves, for overlay blending)
    kitten_fur_normal.png     tangent-space normal map (OpenGL +Y up) of fur
                              clumps and individual strands
    kitten_fur_roughness.png  roughness variation (grayscale, mean ~0.72)
    kitten_fur_pattern.png    reference-colour tabby pattern atlas (2x2:
                              dorsal stripes, white bib/paws/muzzle, inner ear
                              pink + white ear tip, tail rings + white tip)
    kitten_fur_pattern.json   atlas region rects + colour contract

Overlay contract for the new kitten mesh:
    The fur maps are authored in a *tileable UV-detail space*, not in the
    character UV atlas. For the final albedo, sample the detail maps with the
    tile's UVs scaled by ``uv_scale`` and overlay them only where the fur mask
    is 1 (fur pixels); armor, leather, eyes and the pink bow stay untouched.
    When the designer provides a dedicated fur-mask texture for the new UVs,
    pass it via ``--fur-mask``. Without a mask the script classifies warm
    orange/cream fur pixels in the albedo and excludes neutral steel, dark
    leather and pink/purple accents; this heuristic is a demo fallback and
    should be replaced by an authored mask for production.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import bpy
import numpy as np

DEFAULT_SEED = 20261230
SIZE_RANGE = (256, 2048)
ROUGHNESS_MEAN = 0.72

FUR_COLORS = {
    "orange": (0.89, 0.63, 0.37),
    "orange_light": (0.95, 0.76, 0.52),
    "stripe_dark": (0.64, 0.39, 0.18),
    "cream_white": (0.95, 0.91, 0.83),
    "cream_shadow": (0.84, 0.76, 0.64),
    "ear_pink": (0.94, 0.62, 0.68),
    "ear_pink_deep": (0.74, 0.40, 0.48),
    "tail_dark": (0.55, 0.33, 0.15),
}


def log(message: str) -> None:
    print(f"[kitten_fur] {message}", flush=True)


def fail(message: str) -> "NoReturn":  # type: ignore[name-defined]
    print(f"[kitten_fur] ERROR: {message}", file=sys.stderr, flush=True)
    raise SystemExit(1)


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------


def parse_args(argv: list[str]) -> dict:
    script_dir = Path(__file__).resolve().parent
    engine_dir = script_dir.parents[1]
    temp_root = Path(
        os.environ.get("TEMP") or os.environ.get("TMP") or "/tmp"
    ).resolve()
    opts = {
        "out_dir": engine_dir / "examples" / "3d",
        "size": 1024,
        "seed": DEFAULT_SEED,
        "shots_dir": temp_root / "opencode" / "gui" / "shots",
        "render": True,
        "kitten_albedo": None,
        "fur_mask": None,
        "uv_scale": 4.0,
        "strength": 0.85,
        "out_albedo": None,
        "out_normal": None,
        "out_roughness": None,
        "out_metallic": None,
        "save_mask": None,
        "base_normal": None,
        "base_roughness": None,
        "base_metallic": None,
    }
    value_keys = {
        "--out-dir": "out_dir",
        "--shots-dir": "shots_dir",
        "--kitten-albedo": "kitten_albedo",
        "--fur-mask": "fur_mask",
        "--out-albedo": "out_albedo",
        "--out-normal": "out_normal",
        "--out-roughness": "out_roughness",
        "--out-metallic": "out_metallic",
        "--save-mask": "save_mask",
        "--base-normal": "base_normal",
        "--base-roughness": "base_roughness",
        "--base-metallic": "base_metallic",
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
        if arg in ("--size", "--seed"):
            if i + 1 >= len(argv):
                fail(f"option {arg} requires a value")
            try:
                value = int(argv[i + 1])
            except ValueError:
                fail(f"{arg} expects an integer, got {argv[i + 1]!r}")
            if arg == "--size":
                if not SIZE_RANGE[0] <= value <= SIZE_RANGE[1]:
                    fail(f"--size out of range {SIZE_RANGE}: {value}")
                opts["size"] = value
            else:
                if value < 0:
                    fail(f"--seed must be non-negative: {value}")
                opts["seed"] = value
            i += 2
            continue
        if arg in ("--uv-scale", "--strength"):
            if i + 1 >= len(argv):
                fail(f"option {arg} requires a value")
            try:
                value = float(argv[i + 1])
            except ValueError:
                fail(f"{arg} expects a number, got {argv[i + 1]!r}")
            if not math.isfinite(value):
                fail(f"{arg} must be finite")
            if arg == "--uv-scale":
                if not 0.25 <= value <= 64.0:
                    fail(f"--uv-scale out of range 0.25..64: {value}")
                opts["uv_scale"] = value
            else:
                if not 0.0 <= value <= 1.0:
                    fail(f"--strength out of range 0..1: {value}")
                opts["strength"] = value
            i += 2
            continue
        if arg == "--skip-render":
            opts["render"] = False
            i += 1
            continue
        if arg in ("-h", "--help"):
            print(__doc__)
            raise SystemExit(0)
        fail(f"unknown option: {arg}")
    for key in (
        "out_dir",
        "shots_dir",
        "kitten_albedo",
        "fur_mask",
        "out_albedo",
        "out_normal",
        "out_roughness",
        "out_metallic",
        "save_mask",
        "base_normal",
        "base_roughness",
        "base_metallic",
    ):
        if opts[key] is not None:
            opts[key] = Path(opts[key]).resolve()
    if opts["out_dir"] is None:
        fail("--out-dir requires a value")
    opts["out_dir"] = Path(opts["out_dir"]).resolve()
    return opts


# ---------------------------------------------------------------------------
# Image IO (raw PNG values are kept in display/sRGB space)
# ---------------------------------------------------------------------------


def image_load_rgb(path: Path) -> np.ndarray:
    if not path.is_file():
        fail(f"image not found: {path}")
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        w, h = img.size
        if w <= 0 or h <= 0:
            fail(f"image has invalid size: {path}")
        px = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(px)
        arr = px.reshape(h, w, 4)[:, :, :3].astype(np.float64).copy()
    finally:
        bpy.data.images.remove(img)
    if not np.all(np.isfinite(arr)):
        fail(f"image has non-finite pixels: {path}")
    return arr


def image_save_rgb(path: Path, arr: np.ndarray, colorspace: str = "sRGB") -> None:
    if arr.ndim != 3 or arr.shape[2] != 3:
        fail(f"internal error: image array shape {arr.shape} is not HxWx3")
    if not np.all(np.isfinite(arr)):
        fail(f"refusing to save non-finite image: {path}")
    arr = np.clip(arr, 0.0, 1.0)
    h, w, _ = arr.shape
    px = np.ones((h, w, 4), dtype=np.float32)
    px[:, :, :3] = arr.astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    img = bpy.data.images.new(f"_save_{path.stem}", width=w, height=h, alpha=False, float_buffer=False)
    try:
        img.colorspace_settings.name = colorspace
        img.pixels.foreach_set(px.ravel())
        img.filepath_raw = str(path)
        img.file_format = "PNG"
        img.save()
    finally:
        bpy.data.images.remove(img)
    if not path.is_file() or path.stat().st_size == 0:
        fail(f"failed to write PNG: {path}")


def image_save_gray(path: Path, gray: np.ndarray, colorspace: str = "Non-Color") -> None:
    rgb = np.repeat(gray[:, :, None], 3, axis=2)
    image_save_rgb(path, rgb, colorspace)


# ---------------------------------------------------------------------------
# Tileable procedural fur field
# ---------------------------------------------------------------------------


def _spectral_noise(rng: np.random.Generator, size: int, ang_deg: float, s_across: float, s_along: float) -> np.ndarray:
    """Periodic anisotropic Gaussian noise elongated along ``ang_deg``.

    Frequencies are filtered in Fourier space, so the result is exactly
    tileable on a torus. ``s_across``/``s_along`` are Gaussian bandwidths in
    cycles/pixel across and along the strand direction.
    """
    fy = np.fft.fftfreq(size)[:, None]
    fx = np.fft.fftfreq(size)[None, :]
    theta = math.radians(ang_deg)
    # Spatial strand direction d = (sin theta, cos theta); theta = 0 -> +Y.
    f_along = fx * math.sin(theta) + fy * math.cos(theta)
    f_across = fx * math.cos(theta) - fy * math.sin(theta)
    amp = np.exp(-0.5 * ((f_across / s_across) ** 2 + (f_along / s_along) ** 2))
    white = rng.standard_normal((size, size))
    spec = np.fft.fft2(white) * amp
    out = np.fft.ifft2(spec).real
    std = float(out.std())
    if std <= 1e-12:
        fail("degenerate spectral fur noise")
    return (out - float(out.mean())) / std


def _normalize(a: np.ndarray) -> np.ndarray:
    return (a - float(a.mean())) / (float(a.std()) + 1e-9)


def generate_fur_fields(size: int, seed: int) -> dict:
    """Generate height, detail albedo, normal and roughness arrays."""
    rng = np.random.default_rng(seed)
    # Long clumpy locks + medium strands + fine hairs, slightly varied angles.
    h = np.zeros((size, size), dtype=np.float64)
    for ang, s_across, s_along, weight in (
        (-4.0, 0.022, 0.0055, 0.42),
        (2.5, 0.026, 0.0065, 0.40),
        (-1.5, 0.055, 0.011, 0.60),
        (3.0, 0.062, 0.012, 0.52),
        (0.5, 0.115, 0.020, 0.34),
        (-5.5, 0.125, 0.018, 0.24),
    ):
        h += weight * _spectral_noise(rng, size, ang, s_across, s_along)
    h = _normalize(h)
    # Soft ridges: sharpen the tips of locks while keeping smooth grooves.
    ridge = np.tanh(1.35 * h)
    tips = _spectral_noise(rng, size, 1.0, 0.19, 0.045)
    fine = _spectral_noise(rng, size, -2.0, 0.21, 0.050)
    height = 0.72 * ridge + 0.20 * tips + 0.12 * fine
    height = _normalize(height)

    # Tangent-space normal map (OpenGL +Y up, v increases with array row).
    strength = 2.6
    dh_du = 0.5 * (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1))
    dh_dv = 0.5 * (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0))
    nx = -dh_du * strength * size / 512.0
    ny = -dh_dv * strength * size / 512.0
    nz = np.ones_like(nx)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    normal = np.stack([nx * inv, ny * inv, nz * inv], axis=2)
    normal_rgb = normal * 0.5 + 0.5

    # Detail albedo tile centred on 0.5 (overlay blend => no change at 0.5).
    lum = 0.5 + 0.15 * height + 0.035 * tips
    # Warm highlights, cooler/darker grooves; a touch of orange strand tint.
    tint_r = 0.5 + (lum - 0.5) * 1.02 + 0.018 * height
    tint_g = 0.5 + (lum - 0.5) * 0.99 + 0.006 * height
    tint_b = 0.5 + (lum - 0.5) * 0.92 - 0.022 * height
    detail_albedo = np.stack([tint_r, tint_g, tint_b], axis=2)
    detail_albedo = np.clip(detail_albedo, 0.0, 1.0)

    # Roughness variation: tips/surface highlights slightly smoother, grooves rougher.
    rough = ROUGHNESS_MEAN + 0.085 * height + 0.03 * fine
    rough = np.clip(rough, 0.30, 0.95)

    return {
        "height": height,
        "ridge": ridge,
        "detail_albedo": detail_albedo,
        "normal_rgb": np.clip(normal_rgb, 0.0, 1.0),
        "roughness": rough,
    }


# ---------------------------------------------------------------------------
# Reference-colour tabby pattern atlas
# ---------------------------------------------------------------------------


def _rgb(c) -> np.ndarray:
    return np.array(c, dtype=np.float64)[None, None, :]


def _shade(base_rgb: np.ndarray, detail_rgb: np.ndarray, height: np.ndarray) -> np.ndarray:
    """Apply fur strand shading to a flat colour field."""
    lum = detail_rgb.mean(axis=2, keepdims=True) * 2.0  # ~1.0 at neutral
    factor = 0.72 + 0.40 * lum + 0.07 * height[:, :, None]
    tinted = base_rgb * factor
    # Lift highlights toward warm cream on strand tips.
    tip = np.clip((height - 0.35) * 0.8, 0.0, 1.0)[:, :, None]
    tinted = tinted * (1.0 - 0.09 * tip) + _rgb((0.98, 0.90, 0.78)) * (0.09 * tip)
    return tinted


def generate_pattern(size: int, fields: dict, seed: int) -> tuple[np.ndarray, dict]:
    """Build the 2x2 reference pattern atlas and its region description."""
    rng = np.random.default_rng(seed + 17)
    half = size // 2
    height = fields["height"]
    detail = fields["detail_albedo"]
    # Smooth low-frequency warp for wavy tabby stripes (periodic).
    warp = _spectral_noise(rng, size, 0.0, 0.004, 0.010)
    warp2 = _spectral_noise(rng, size, 90.0, 0.004, 0.008)
    arr = np.zeros((size, size, 3), dtype=np.float64)

    # --- Top-left (u 0..0.5, v 0.5..1): dorsal orange tabby stripes. --------
    rows = slice(half, size)
    cols = slice(0, half)
    u = np.linspace(0.0, 1.0, half)[None, :]
    v = np.linspace(0.0, 1.0, half)[:, None]
    w1 = warp[rows, cols]
    stripe_phase = u * 5.2 + 0.30 * w1 + 0.10 * np.sin(v * 2.0 * math.pi)
    stripes = np.clip((np.cos(stripe_phase * 2.0 * math.pi) - 0.15) * 2.2, 0.0, 1.0)
    # Darker along the back (top of region), lighter toward the flanks (bottom).
    flank = np.clip((1.0 - v) * 0.45, 0.0, 1.0)
    base = _rgb(FUR_COLORS["orange"]) * (1.0 - 0.35 * flank[:, :, None]) + _rgb(
        FUR_COLORS["orange_light"]
    ) * (0.35 * flank[:, :, None])
    base = base * (1.0 - stripes[:, :, None]) + _rgb(FUR_COLORS["stripe_dark"]) * stripes[:, :, None]
    arr[rows, cols] = _shade(base, detail[rows, cols], height[rows, cols])

    # --- Top-right (u 0.5..1, v 0.5..1): white bib / muzzle / paws. ---------
    rows = slice(half, size)
    cols = slice(half, size)
    w1 = warp[rows, cols]
    shade_var = np.clip(0.5 + 0.5 * w1, 0.0, 1.0)[:, :, None]
    base = _rgb(FUR_COLORS["cream_white"]) * (1.0 - 0.35 * shade_var) + _rgb(
        FUR_COLORS["cream_shadow"]
    ) * (0.35 * shade_var)
    arr[rows, cols] = _shade(base, detail[rows, cols], height[rows, cols])

    # --- Bottom-left (u 0..0.5, v 0..0.5): inner ear pink + white ear tip. --
    rows = slice(0, half)
    cols = slice(0, half)
    u = np.linspace(0.0, 1.0, half)[None, :]
    v = np.linspace(0.0, 1.0, half)[:, None]
    w1 = warp[rows, cols]
    # Pink inner ear occupies lower ~70%, soft transition to white ear tip.
    tip_t = np.clip((v - 0.60 + 0.06 * w1) / 0.16, 0.0, 1.0)
    depth = np.clip(1.0 - v * 1.15 + 0.15 * w1, 0.0, 1.0)
    pink = _rgb(FUR_COLORS["ear_pink"]) * (1.0 - 0.55 * depth[:, :, None]) + _rgb(
        FUR_COLORS["ear_pink_deep"]
    ) * (0.55 * depth[:, :, None])
    # Fine vertical vein-like streaks in the inner ear.
    veins = np.clip(0.5 + 0.5 * np.sin((u * 9.0 + 0.25 * w1) * 2.0 * math.pi), 0.0, 1.0)
    pink = pink * (1.0 - 0.12 * veins[:, :, None])
    base = pink * (1.0 - tip_t[:, :, None]) + _rgb(FUR_COLORS["cream_white"]) * tip_t[:, :, None]
    arr[rows, cols] = _shade(base, detail[rows, cols], height[rows, cols])

    # --- Bottom-right (u 0.5..1, v 0..0.5): tail rings + white tip. ---------
    rows = slice(0, half)
    cols = slice(half, size)
    u = np.linspace(0.0, 1.0, half)[None, :]
    v = np.linspace(0.0, 1.0, half)[:, None]
    w1 = warp[rows, cols]
    rings = np.clip((np.cos((v * 6.5 + 0.18 * w1) * 2.0 * math.pi) - 0.10) * 2.4, 0.0, 1.0)
    white_tip = np.clip((v - 0.86 + 0.03 * w1) / 0.07, 0.0, 1.0)
    base = _rgb(FUR_COLORS["orange"]) * (1.0 - 0.85 * rings[:, :, None]) + _rgb(
        FUR_COLORS["tail_dark"]
    ) * (0.85 * rings[:, :, None])
    base = base * (1.0 - white_tip[:, :, None]) + _rgb(FUR_COLORS["cream_white"]) * white_tip[:, :, None]
    arr[rows, cols] = _shade(base, detail[rows, cols], height[rows, cols])

    arr = np.clip(arr, 0.0, 1.0)
    meta = {
        "schema": "3tone.kitten_fur_pattern.v1",
        "size": [size, size],
        "uv_origin": "bottom-left, v up (Blender/OpenGL)",
        "note": (
            "Reference-colour tabby pattern atlas; regions are semantic blocks "
            "for hand/auto mapping when the final kitten UVs are authored."
        ),
        "colors": {k: [round(c, 4) for c in v] for k, v in FUR_COLORS.items()},
        "regions": {
            "dorsal_orange_stripes": {
                "uv_min": [0.0, 0.5],
                "uv_max": [0.5, 1.0],
                "intended_use": "back, flanks, top of head, outer ears, upper arms/legs",
            },
            "white_bib_muzzle_paws": {
                "uv_min": [0.5, 0.5],
                "uv_max": [1.0, 1.0],
                "intended_use": "chest bib, muzzle, paws, belly, inner legs",
            },
            "inner_ear_pink_white_tip": {
                "uv_min": [0.0, 0.0],
                "uv_max": [0.5, 0.5],
                "intended_use": "inner ears (pink) with white ear tip gradient",
            },
            "tail_rings_white_tip": {
                "uv_min": [0.5, 0.0],
                "uv_max": [1.0, 0.5],
                "intended_use": "tail dark rings and white tip",
            },
        },
    }
    return arr, meta


# ---------------------------------------------------------------------------
# Fur mask classification and compositing
# ---------------------------------------------------------------------------


def _rgb_to_hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    delta = mx - mn
    sat = np.where(mx > 1e-8, delta / np.maximum(mx, 1e-8), 0.0)
    hue = np.zeros_like(mx)
    mask = delta > 1e-8
    r_max = mask & (mx == r)
    g_max = mask & (mx == g) & ~r_max
    b_max = mask & ~r_max & ~g_max
    hue = np.where(r_max, ((g - b) / np.maximum(delta, 1e-8)) % 6.0, hue)
    hue = np.where(g_max, (b - r) / np.maximum(delta, 1e-8) + 2.0, hue)
    hue = np.where(b_max, (r - g) / np.maximum(delta, 1e-8) + 4.0, hue)
    hue = (hue / 6.0) % 1.0
    return hue, sat, mx


def _box_blur(img: np.ndarray, radius: int = 1, passes: int = 2) -> np.ndarray:
    out = img.astype(np.float64)
    for _ in range(passes):
        for axis in (0, 1):
            acc = np.zeros_like(out)
            count = 0
            for shift in range(-radius, radius + 1):
                acc += np.roll(out, shift, axis=axis)
                count += 1
            out = acc / count
    return out


def classify_fur_mask(albedo_rgb: np.ndarray) -> np.ndarray:
    """Heuristic fur mask (1 = warm orange/cream fur, 0 = armor/leather/pink)."""
    r, g, b = albedo_rgb[:, :, 0], albedo_rgb[:, :, 1], albedo_rgb[:, :, 2]
    hue, sat, val = _rgb_to_hsv(albedo_rgb)
    warm_hue = (hue >= 0.030) & (hue <= 0.155)
    # Orange / tan fur (exclude dark saturated leather: low value).
    orange = warm_hue & (sat >= 0.115) & (val >= 0.42) & ~((sat > 0.62) & (val < 0.50))
    # Cream / warm white fur (exclude neutral/cool steel: require r-b warmth).
    cream = (
        (val >= 0.62)
        & (sat <= 0.26)
        & warm_hue
        & ((r - b) >= 0.035)
        & (g >= b * 0.98)
    )
    # Exclude pink/purple accents (nose, inner ear pink, bow): b >= g while red dominates.
    pink = (r > 0.45) & (b >= g - 0.015) & ((r - g) > 0.09)
    mask = (orange | cream) & ~pink
    mask = mask.astype(np.float64)
    mask = _box_blur(mask, radius=1, passes=2)
    return np.clip(mask, 0.0, 1.0)


def _sample_tile(tile: np.ndarray, out_h: int, out_w: int, uv_scale: float) -> np.ndarray:
    th, tw = tile.shape[:2]
    if tile.ndim == 2:
        tile = tile[:, :, None]
    y_idx = (np.floor(np.arange(out_h) * uv_scale * th / out_h).astype(np.int64)) % th
    x_idx = (np.floor(np.arange(out_w) * uv_scale * tw / out_w).astype(np.int64)) % tw
    sampled = tile[y_idx[:, None], x_idx[None, :], :]
    if sampled.shape[2] == 1:
        return sampled[:, :, 0]
    return sampled


def _overlay(base: np.ndarray, blend: np.ndarray) -> np.ndarray:
    base_c = np.clip(base, 0.0, 1.0)
    blend_c = np.clip(blend, 0.0, 1.0)
    return np.where(
        base_c < 0.5,
        2.0 * base_c * blend_c,
        1.0 - 2.0 * (1.0 - base_c) * (1.0 - blend_c),
    )


def generate_detail_maps(out_dir: Path, size: int, seed: int) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    fields = generate_fur_fields(size, seed)
    pattern, meta = generate_pattern(size, fields, seed)
    paths = {
        "albedo": out_dir / "kitten_fur_albedo.png",
        "normal": out_dir / "kitten_fur_normal.png",
        "roughness": out_dir / "kitten_fur_roughness.png",
        "pattern": out_dir / "kitten_fur_pattern.png",
        "pattern_json": out_dir / "kitten_fur_pattern.json",
    }
    image_save_rgb(paths["albedo"], fields["detail_albedo"], "sRGB")
    image_save_rgb(paths["normal"], fields["normal_rgb"], "Non-Color")
    image_save_gray(paths["roughness"], fields["roughness"], "Non-Color")
    image_save_rgb(paths["pattern"], pattern, "sRGB")
    paths["pattern_json"].write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    log(
        f"generated fur maps {size}x{size} in {out_dir} "
        f"({time.perf_counter() - started:.2f}s): "
        + ", ".join(p.name for p in paths.values())
    )
    log(
        f"  detail albedo mean={fields['detail_albedo'].mean(axis=(0,1)).round(3).tolist()} "
        f"normal mean={fields['normal_rgb'].mean(axis=(0,1)).round(3).tolist()} "
        f"roughness mean={fields['roughness'].mean():.3f} "
        f"std={fields['roughness'].std():.3f}"
    )
    return {"fields": fields, "paths": paths, "meta": meta}


def compose_fur(
    kitten_albedo: Path,
    out_dir: Path,
    fur_paths: dict,
    *,
    fur_mask: Path | None = None,
    uv_scale: float = 4.0,
    strength: float = 0.85,
    out_albedo: Path | None = None,
    out_normal: Path | None = None,
    out_roughness: Path | None = None,
    out_metallic: Path | None = None,
    save_mask: Path | None = None,
    base_normal: Path | None = None,
    base_roughness: Path | None = None,
    base_metallic: Path | None = None,
) -> dict:
    """Overlay fur detail onto a kitten albedo (UV space) using a fur mask."""
    if not kitten_albedo.is_file():
        fail(f"--kitten-albedo not found: {kitten_albedo}")
    out_albedo = out_albedo or (out_dir / "kitten_albedo_fur.png")
    out_normal = out_normal or (out_dir / "kitten_normal_fur.png")
    out_roughness = out_roughness or (out_dir / "kitten_roughness_fur.png")
    out_metallic = out_metallic or (out_dir / "kitten_metallic_fur.png")
    save_mask = save_mask or (out_dir / "kitten_fur_mask.png")
    base_normal = base_normal or (out_dir / "kitten_normal.png")
    base_roughness = base_roughness or (out_dir / "kitten_roughness.png")
    base_metallic = base_metallic or (out_dir / "kitten_metallic.png")

    started = time.perf_counter()
    base = image_load_rgb(kitten_albedo)
    h, w = base.shape[:2]
    tiled_albedo = _sample_tile(image_load_rgb(fur_paths["albedo"]), h, w, uv_scale)
    tiled_normal = _sample_tile(image_load_rgb(fur_paths["normal"]), h, w, uv_scale)
    tiled_rough_rgb = _sample_tile(image_load_rgb(fur_paths["roughness"]), h, w, uv_scale)
    tiled_rough = tiled_rough_rgb.mean(axis=2) if tiled_rough_rgb.ndim == 3 else tiled_rough_rgb

    if fur_mask is not None:
        if not fur_mask.is_file():
            fail(f"--fur-mask not found: {fur_mask}")
        mask_arr = image_load_rgb(fur_mask)
        if mask_arr.shape[:2] != (h, w):
            fail(f"fur mask size {mask_arr.shape[:2][::-1]} != albedo {(w, h)}")
        mask = mask_arr.mean(axis=2)
        mask_source = str(fur_mask)
    else:
        mask = classify_fur_mask(base)
        mask_source = "auto (warm fur colour classification)"
    mask = np.clip(mask, 0.0, 1.0)
    mask_eff = mask[:, :, None] * strength

    # Albedo: overlay strand detail on fur pixels only.
    detail = 0.5 + (tiled_albedo - 0.5) * 1.0
    furred = _overlay(base, detail)
    out_base = base * (1.0 - mask_eff) + furred * mask_eff
    out_base = np.clip(out_base, 0.0, 1.0)
    image_save_rgb(out_albedo, out_base, "sRGB")

    # Normal: combine base tangent normal with detail tangent normal (whiteout-ish),
    # weighted by the fur mask.
    if base_normal is not None and base_normal.is_file():
        base_n_rgb = image_load_rgb(base_normal)
        if base_n_rgb.shape[:2] != (h, w):
            fail(f"base normal size mismatch: {base_normal}")
    else:
        base_n_rgb = np.full((h, w, 3), 0.5, dtype=np.float64)
        base_n_rgb[:, :, 2] = 1.0
    n1 = base_n_rgb * 2.0 - 1.0
    n2 = tiled_normal * 2.0 - 1.0
    # Whiteout-style combination: detail xy added, z kept positive.
    n2_scaled = np.empty_like(n2)
    n2_scaled[:, :, 0] = n2[:, :, 0] * 0.85
    n2_scaled[:, :, 1] = n2[:, :, 1] * 0.85
    n2_scaled[:, :, 2] = 0.0
    comb = n1 + n2_scaled
    comb[:, :, 2] = np.maximum(n1[:, :, 2], 0.05)
    norm = np.sqrt(np.sum(comb * comb, axis=2, keepdims=True))
    comb = comb / np.maximum(norm, 1e-8)
    n1_norm = np.sqrt(np.sum(n1 * n1, axis=2, keepdims=True))
    n1 = n1 / np.maximum(n1_norm, 1e-8)
    blended_n = n1 * (1.0 - mask_eff) + comb * mask_eff
    bn = np.sqrt(np.sum(blended_n * blended_n, axis=2, keepdims=True))
    blended_n = blended_n / np.maximum(bn, 1e-8)
    normal_arr = np.clip(blended_n * 0.5 + 0.5, 0.0, 1.0)
    image_save_rgb(out_normal, normal_arr, "Non-Color")

    # Roughness: add centred strand variation on furry pixels.
    if base_roughness is not None and base_roughness.is_file():
        base_rough_rgb = image_load_rgb(base_roughness)
        if base_rough_rgb.shape[:2] != (h, w):
            fail(f"base roughness size mismatch: {base_roughness}")
        base_rough = base_rough_rgb.mean(axis=2)
    else:
        base_rough = np.full((h, w), 0.55, dtype=np.float64)
    delta_rough = (tiled_rough - ROUGHNESS_MEAN) * 0.9
    out_rough = np.clip(base_rough + delta_rough * mask * strength, 0.0, 1.0)
    image_save_gray(out_roughness, out_rough, "Non-Color")

    # Metallic: fur is dielectric -> drive metallic to 0 on fur pixels.
    if base_metallic is not None and base_metallic.is_file():
        base_metal_rgb = image_load_rgb(base_metallic)
        if base_metal_rgb.shape[:2] != (h, w):
            fail(f"base metallic size mismatch: {base_metallic}")
        base_metal = base_metal_rgb.mean(axis=2)
    else:
        base_metal = np.zeros((h, w), dtype=np.float64)
    out_metal = np.clip(base_metal * (1.0 - mask), 0.0, 1.0)
    image_save_gray(out_metallic, out_metal, "Non-Color")

    image_save_gray(save_mask, mask, "Non-Color")
    coverage = float((mask > 0.5).mean())
    log(
        f"composed fur onto {kitten_albedo.name} -> {out_albedo.name} "
        f"(uv_scale={uv_scale}, strength={strength}, mask={mask_source}, "
        f"fur coverage={coverage * 100:.1f}%) in {time.perf_counter() - started:.2f}s"
    )
    log(
        f"  albedo mean {base.mean(axis=(0,1)).round(3).tolist()} -> "
        f"{out_base.mean(axis=(0,1)).round(3).tolist()}; "
        f"normal/roughness/metallic -> {Path(out_normal).name}, {Path(out_roughness).name}, {Path(out_metallic).name}"
    )
    return {
        "albedo": out_albedo,
        "normal": out_normal,
        "roughness": out_roughness,
        "metallic": out_metallic,
        "mask": save_mask,
        "coverage": coverage,
        "mask_array": mask,
    }


# ---------------------------------------------------------------------------
# Previews (EEVEE PBR with Workbench fallback)
# ---------------------------------------------------------------------------


def _aim(cam, loc, target):
    from mathutils import Vector

    cam.location = loc
    direction = Vector(target) - Vector(loc)
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _image_node(nt, path: Path, colorspace: str, scale: float = 1.0):
    tex = nt.nodes.new("ShaderNodeTexImage")
    img = bpy.data.images.load(str(path), check_existing=False)
    img.colorspace_settings.name = colorspace
    tex.image = img
    if scale != 1.0:
        mapping = nt.nodes.new("ShaderNodeMapping")
        mapping.inputs["Scale"].default_value = (scale, scale, 1.0)
        coord = nt.nodes.new("ShaderNodeTexCoord")
        nt.links.new(coord.outputs["UV"], mapping.inputs["Vector"])
        nt.links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
    return tex


def _make_pbr_plane(name, location, size, material):
    bpy.ops.mesh.primitive_plane_add(size=size, location=location)
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.append(material)
    return obj


def _make_uv_sphere(name, location, radius, material):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=radius, location=location)
    obj = bpy.context.active_object
    obj.name = name
    for poly in obj.data.polygons:
        poly.use_smooth = True
    obj.data.materials.append(material)
    return obj


def _build_material(name, albedo: Path, normal: Path | None, roughness: Path | None, tile_scale=None, base_color=None):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    alb = _image_node(nt, albedo, "sRGB", tile_scale or 1.0)
    if base_color is not None:
        # Overlay/multiply detail over the base colour (generic demo).
        mix = nt.nodes.new("ShaderNodeMixRGB")
        mix.blend_type = "OVERLAY"
        mix.inputs["Fac"].default_value = 1.0
        mix.inputs["Color1"].default_value = (*base_color, 1.0)
        nt.links.new(alb.outputs["Color"], mix.inputs["Color2"])
        nt.links.new(mix.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        nt.links.new(alb.outputs["Color"], bsdf.inputs["Base Color"])
    if normal is not None and normal.is_file():
        ntex = _image_node(nt, normal, "Non-Color", tile_scale or 1.0)
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = 1.0
        nt.links.new(ntex.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    if roughness is not None and roughness.is_file():
        rtex = _image_node(nt, roughness, "Non-Color", tile_scale or 1.0)
        nt.links.new(rtex.outputs["Color"], bsdf.inputs["Roughness"])
    else:
        bsdf.inputs["Roughness"].default_value = 0.75
    bsdf.inputs["Metallic"].default_value = 0.0
    return mat


def render_previews(fur_paths: dict, shots_dir: Path) -> None:
    shots_dir.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.resolution_x = 900
    scene.render.resolution_y = 900
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    world = bpy.data.worlds.new("FurPreviewWorld")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.16, 0.16, 0.19, 1.0)
        bg.inputs["Strength"].default_value = 0.7
    scene.world = world
    cam_data = bpy.data.cameras.new("FurPreviewCam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = 3.6
    cam = bpy.data.objects.new("FurPreviewCam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam

    # Atlas plane (left) + fur sphere (right).
    atlas_mat = _build_material("AtlasMat", fur_paths["pattern"], None, None)
    # Make the atlas unlit-ish so its colours read clearly.
    bsdf = next(n for n in atlas_mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Roughness"].default_value = 0.9
    _make_pbr_plane("PatternPlane", (-0.95, 0.0, 0.0), 1.55, atlas_mat)
    bpy.context.active_object.rotation_euler = (math.radians(90.0), 0.0, 0.0)

    sphere_mat = _build_material(
        "FurSphereMat",
        fur_paths["albedo"],
        fur_paths["normal"],
        fur_paths["roughness"],
        tile_scale=3.0,
        base_color=(0.89, 0.63, 0.37),
    )
    _make_uv_sphere("FurSphere", (0.95, 0.0, 0.0), 0.72, sphere_mat)

    key_data = bpy.data.lights.new("Key", type="AREA")
    key_data.energy = 500.0
    key_data.size = 4.0
    key = bpy.data.objects.new("Key", key_data)
    key.location = (2.0, -3.0, 3.0)
    _aim(key, key.location, (0.0, 0.0, 0.0))
    scene.collection.objects.link(key)
    fill_data = bpy.data.lights.new("Fill", type="AREA")
    fill_data.energy = 180.0
    fill_data.size = 4.0
    fill = bpy.data.objects.new("Fill", fill_data)
    fill.location = (-3.0, -2.0, 1.5)
    _aim(fill, fill.location, (0.0, 0.0, 0.0))
    scene.collection.objects.link(fill)

    _aim(cam, (0.0, -5.0, 0.0), (0.0, 0.0, 0.0))
    out_path = shots_dir / "kitten_fur_preview_atlas_sphere.png"
    scene.render.engine = "BLENDER_EEVEE"
    try:
        scene.eevee.taa_render_samples = 32
    except AttributeError:
        pass
    ok = False
    try:
        scene.render.filepath = str(out_path)
        result = bpy.ops.render.render(write_still=True)
        ok = "FINISHED" in result and out_path.is_file() and out_path.stat().st_size > 0
    except Exception as exc:  # pragma: no cover - GPU/EEVEE fallback
        log(f"EEVEE preview failed ({exc}); falling back to Workbench")
    if not ok:
        scene.render.engine = "BLENDER_WORKBENCH"
        shading = scene.display.shading
        shading.light = "STUDIO"
        shading.color_type = "TEXTURE"
        shading.show_cavity = True
        shading.cavity_type = "BOTH"
        scene.display.render_aa = "8"
        scene.render.filepath = str(out_path)
        result = bpy.ops.render.render(write_still=True)
        ok = "FINISHED" in result and out_path.is_file() and out_path.stat().st_size > 0
    if not ok:
        fail(f"fur preview render failed: {out_path}")
    log(f"rendered {out_path.name} ({out_path.stat().st_size} bytes)")

    # Additional flat tile preview (albedo detail tile x2).
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    shading = scene.display.shading
    shading.light = "FLAT"
    shading.color_type = "TEXTURE"
    shading.show_cavity = False
    scene.display.render_aa = "8"
    scene.render.resolution_x = 768
    scene.render.resolution_y = 768
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    world = bpy.data.worlds.new("W")
    world.color = (0.1, 0.1, 0.12)
    scene.world = world
    cam_data = bpy.data.cameras.new("C")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = 2.2
    cam = bpy.data.objects.new("C", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.location = (0.0, -3.0, 0.0)
    _aim(cam, cam.location, (0.0, 0.0, 0.0))
    for idx, (path, x0) in enumerate(
        ((fur_paths["albedo"], -1.12), (fur_paths["normal"], 0.0), (fur_paths["roughness"], 1.12))
    ):
        mat = bpy.data.materials.new(f"Flat{idx}")
        mat.use_nodes = True
        nt = mat.node_tree
        bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        tex = _image_node(nt, path, "sRGB" if idx == 0 else "Non-Color")
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = 1.0
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=(x0, 0.0, 0.0))
        plane = bpy.context.active_object
        plane.rotation_euler = (math.radians(90.0), 0.0, 0.0)
        plane.data.materials.append(mat)
    out_tiles = shots_dir / "kitten_fur_preview_tiles.png"
    scene.render.filepath = str(out_tiles)
    result = bpy.ops.render.render(write_still=True)
    if "FINISHED" not in result or not out_tiles.is_file() or out_tiles.stat().st_size == 0:
        fail(f"fur tile preview render failed: {out_tiles}")
    log(f"rendered {out_tiles.name} ({out_tiles.stat().st_size} bytes)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    opts = parse_args(argv)
    started = time.perf_counter()
    log(f"Blender {bpy.app.version_string}")
    demo = generate_detail_maps(opts["out_dir"], opts["size"], opts["seed"])
    composite = None
    if opts["kitten_albedo"] is not None:
        composite = compose_fur(
            opts["kitten_albedo"],
            opts["out_dir"],
            demo["paths"],
            fur_mask=opts["fur_mask"],
            uv_scale=opts["uv_scale"],
            strength=opts["strength"],
            out_albedo=opts["out_albedo"],
            out_normal=opts["out_normal"],
            out_roughness=opts["out_roughness"],
            out_metallic=opts["out_metallic"],
            save_mask=opts["save_mask"],
            base_normal=opts["base_normal"],
            base_roughness=opts["base_roughness"],
            base_metallic=opts["base_metallic"],
        )
    if opts["render"]:
        try:
            render_previews(demo["paths"], opts["shots_dir"])
        except SystemExit:
            raise
        except Exception as exc:  # pragma: no cover - preview is non-fatal
            log(f"warning: preview rendering skipped: {exc}")
    log(f"summary: out_dir={opts['out_dir']} size={opts['size']} seed={opts['seed']}")
    log(f"  tileable maps: {', '.join(p.name for k, p in demo['paths'].items() if k != 'pattern_json')}")
    if composite:
        log(
            f"  composite: {composite['albedo'].name}, {composite['normal'].name}, "
            f"{composite['roughness'].name}, {composite['metallic'].name}, "
            f"{composite['mask'].name} (fur coverage {composite['coverage'] * 100:.1f}%)"
        )
    log(f"  total time: {time.perf_counter() - started:.2f}s")


if __name__ == "__main__":
    main()
