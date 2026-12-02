"""
High-Definition Procedural 3D-Shaded Sprite & Dojo Environment Generator.

Creates production-grade 32-bit RGBA sprites with Phong surface normals,
specular highlights, authentic botanical textures, dynamic cut-flesh interiors,
iron bombs, juice wall splatters, and the ORB-stitched Dojo Wooden Wall.
"""

import math
import os
import cv2
import numpy as np
import pygame

from src.config import CACHE_DIR, FRUIT_SPECS, SCREEN_HEIGHT, SCREEN_WIDTH
from src.image_formats import (
    dct_block_compress_preview,
    save_bmp_manual,
    save_png_manual,
    stitch_dojo_panels_orb,
)


def numpy_rgba_to_surface(rgba: np.ndarray) -> pygame.Surface:
    """Converts an (H, W, 4) uint8 RGBA NumPy array into a hardware-friendly Pygame Surface."""
    h, w = rgba.shape[:2]
    surf = pygame.image.frombuffer(np.ascontiguousarray(rgba).tobytes(), (w, h), "RGBA")
    return surf.convert_alpha()


def numpy_bgr_to_surface(bgr: np.ndarray) -> pygame.Surface:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    surf = pygame.image.frombuffer(np.ascontiguousarray(rgb).tobytes(), (w, h), "RGB")
    return surf.convert()


def _generate_wood_panel(width: int, height: int, x_offset: int, total_width: int) -> np.ndarray:
    """Generates a detailed cedar/mahogany dojo wall panel in BGR format."""
    y_idx, x_idx = np.mgrid[0:height, 0:width].astype(np.float32)
    gx = x_idx + float(x_offset)

    # Horizontal wooden planks (90px tall planks with dark bevel seams)
    plank_h = 90.0
    plank_id = np.floor(y_idx / plank_h)
    plank_local_y = (y_idx % plank_h) / plank_h

    # Deterministic per-plank variation
    plank_seed = np.sin(plank_id * 12.9898) * 43758.5453
    plank_tone = (plank_seed - np.floor(plank_seed)) * 0.22 + 0.88
    phase_shift = (plank_id * 97.3) % 500.0

    # Multi-frequency wood grain fibers + subtle knots
    knot_x = ((plank_id * 317.0) % (total_width - 200)) + 100.0
    knot_y = plank_id * plank_h + 45.0
    dist_knot = np.sqrt(((gx - knot_x) * 0.32) ** 2 + ((y_idx - knot_y) * 1.35) ** 2)
    knot_warp = 16.0 * np.exp(-dist_knot / 42.0)

    fiber = (
        np.sin((y_idx * 0.42 + knot_warp) + np.sin((gx + phase_shift) * 0.014) * 4.5) * 0.5
        + np.sin((y_idx * 1.15 + knot_warp * 0.6) + np.cos((gx + phase_shift) * 0.031) * 2.2) * 0.3
        + np.sin(gx * 0.008 + y_idx * 0.09) * 0.2
    )

    # Plank horizontal bevel shadow + vertical plank joints
    seam_y = np.minimum(plank_local_y, 1.0 - plank_local_y)
    bevel = np.clip(seam_y / 0.06, 0.32, 1.0)

    joint_x = ((plank_id * 431.0) % 420.0) + 220.0
    joint_dist = np.abs(((gx + joint_x) % 560.0) - 280.0)
    bevel_x = np.clip((280.0 - joint_dist) / 3.5, 0.0, 1.0)
    bevel = bevel * (1.0 - 0.55 * bevel_x)

    # Warm cedar/rosewood RGB palette
    base_r = (118.0 + fiber * 19.0) * plank_tone * bevel
    base_g = (68.0 + fiber * 12.0) * plank_tone * bevel
    base_b = (38.0 + fiber * 7.0) * plank_tone * bevel

    panel = np.stack([base_b, base_g, base_r], axis=-1)
    panel = np.clip(panel, 0, 255).astype(np.uint8)

    # Carved Dojo Center Medallion (subtle burned-wood watermark for ORB keypoints & aesthetics)
    cx = total_width * 0.5 - x_offset
    cy = height * 0.50
    for r_ring, thick in [(195, 6), (174, 2), (128, 3)]:
        cv2.circle(panel, (int(cx), int(cy)), r_ring, (28, 46, 78), thick, lineType=cv2.LINE_AA)

    # Decorative geometric Dojo sun-rays / blossom emblem inside medallion (rich ORB corners!)
    for i in range(12):
        ang = i * (math.pi / 6.0)
        p1 = (int(cx + math.cos(ang) * 52), int(cy + math.sin(ang) * 52))
        p2 = (int(cx + math.cos(ang) * 165), int(cy + math.sin(ang) * 165))
        cv2.line(panel, p1, p2, (26, 44, 74), 2, lineType=cv2.LINE_AA)
        rivet = (int(cx + math.cos(ang) * 184), int(cy + math.sin(ang) * 184))
        cv2.circle(panel, rivet, 4, (22, 36, 62), -1, lineType=cv2.LINE_AA)

    # Stylized Torii / Katana crest in center
    pts_blade1 = np.array([
        [cx - 85, cy + 65], [cx + 75, cy - 75], [cx + 88, cy - 78], [cx - 76, cy + 74]
    ], dtype=np.int32)
    pts_blade2 = np.array([
        [cx + 85, cy + 65], [cx - 75, cy - 75], [cx - 88, cy - 78], [cx + 76, cy + 74]
    ], dtype=np.int32)
    overlay = panel.copy()
    cv2.fillPoly(overlay, [pts_blade1, pts_blade2], (22, 38, 66))
    cv2.circle(overlay, (int(cx), int(cy)), 36, (25, 42, 72), -1, lineType=cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.45, panel, 0.55, 0, panel)

    # Dark timber top & bottom beams with brass studs
    cv2.rectangle(panel, (0, 0), (width, 26), (18, 28, 46), -1)
    cv2.rectangle(panel, (0, height - 26), (width, height), (16, 24, 40), -1)
    cv2.line(panel, (0, 26), (width, 26), (48, 86, 132), 2)
    cv2.line(panel, (0, height - 26), (width, height - 26), (48, 86, 132), 2)

    for sx in range(40, total_width, 120):
        lx = int(sx - x_offset)
        if -10 <= lx <= width + 10:
            cv2.circle(panel, (lx, 13), 5, (72, 148, 195), -1, lineType=cv2.LINE_AA)
            cv2.circle(panel, (lx, height - 13), 5, (72, 148, 195), -1, lineType=cv2.LINE_AA)

    return panel


def build_dojo_backdrop() -> tuple[pygame.Surface, np.ndarray, dict]:
    """
    Synthesizes 3 overlapping Dojo panels, stitches them via ORB + Homography,
    applies warm lantern lighting & vignette, and exports BMP/PNG + DCT stats.
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    panel_w = 560
    overlap = 140
    step = panel_w - overlap  # 420 -> 3 panels span 420*2 + 560 = 1400px

    panels = [
        _generate_wood_panel(panel_w, SCREEN_HEIGHT, i * step, 1400)
        for i in range(3)
    ]

    stitched_bgr, stitch_stats = stitch_dojo_panels_orb(panels)
    stitched_bgr = cv2.resize(stitched_bgr, (SCREEN_WIDTH, SCREEN_HEIGHT), interpolation=cv2.INTER_AREA)

    # Apply warm Dojo lantern spotlight + cinematic edge vignette
    yy, xx = np.mgrid[0:SCREEN_HEIGHT, 0:SCREEN_WIDTH].astype(np.float32)
    nx = (xx - SCREEN_WIDTH * 0.5) / (SCREEN_WIDTH * 0.58)
    ny = (yy - SCREEN_HEIGHT * 0.44) / (SCREEN_HEIGHT * 0.62)
    r2 = nx * nx + ny * ny
    light = np.clip(1.18 - 0.52 * r2, 0.36, 1.18)[..., None]

    lit_bgr = np.clip(stitched_bgr.astype(np.float32) * light, 0, 255).astype(np.uint8)

    # Save using our native BMP and PNG encoders & run DCT compression benchmark
    bmp_meta = save_bmp_manual(os.path.join(CACHE_DIR, "dojo_panorama.bmp"), lit_bgr)
    rgb_pano = cv2.cvtColor(lit_bgr, cv2.COLOR_BGR2RGB)
    png_meta = save_png_manual(os.path.join(CACHE_DIR, "dojo_panorama.png"), rgb_pano)
    gray_pano = cv2.cvtColor(lit_bgr, cv2.COLOR_BGR2GRAY)
    _, dct_meta = dct_block_compress_preview(gray_pano, quality_scale=1.4)

    telemetry = {
        "stitch": stitch_stats,
        "bmp": bmp_meta,
        "png": png_meta,
        "dct": dct_meta,
    }
    return numpy_bgr_to_surface(lit_bgr), lit_bgr, telemetry


def _render_banana_rgba(spec: dict) -> tuple[np.ndarray, np.ndarray]:
    """Renders a 3D curved special Arcade Banana + sliced interior RGBA."""
    r = spec["radius"]
    size = r * 2 + 24
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx, cy = size * 0.5, size * 0.5

    # Crescent moon / banana distance field: circle1 minus shifted circle2
    d1 = np.sqrt((xx - (cx - r * 0.12)) ** 2 + (yy - cy) ** 2) - r * 0.98
    d2 = np.sqrt((xx - (cx + r * 0.48)) ** 2 + (yy - (cy - r * 0.12)) ** 2) - r * 0.88
    banana_sdf = np.maximum(d1, -d2)

    mask = banana_sdf < 0.0
    anti_alias = np.clip(1.0 - (banana_sdf + 1.2) / 2.2, 0.0, 1.0)

    # Approximate 3D surface normal from SDF depth
    depth = np.clip(-banana_sdf / (r * 0.36), 0.0, 1.0)
    gx = cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=3)
    nz = np.sqrt(np.maximum(0.08, 1.0 - np.clip(gx * gx + gy * gy, 0.0, 0.92)))
    light_dir = np.array([-0.48, -0.56, 0.67], dtype=np.float32)
    diff = np.clip(-gx * light_dir[0] - gy * light_dir[1] + nz * light_dir[2], 0.22, 1.0)
    spec_hl = np.clip(diff, 0.0, 1.0) ** 22 * 0.55

    outer = np.array(spec["outer"], dtype=np.float32)
    stripe = np.array(spec["stripe"], dtype=np.float32)
    wave = 0.5 + 0.5 * np.sin((xx + yy) * 0.24)
    col = outer * (1.0 - 0.35 * wave[..., None]) + stripe * (0.35 * wave[..., None])
    shaded = np.clip(col * diff[..., None] + 255.0 * spec_hl[..., None], 0, 255)

    rgba[..., :3] = shaded.astype(np.uint8)
    rgba[..., 3] = (anti_alias * 255.0 * mask).astype(np.uint8)
    # Soft outer glow for special banana
    glow_mask = np.clip(1.0 - np.maximum(0.0, banana_sdf) / 8.0, 0.0, 1.0) * (~mask)
    rgba[..., :3] = np.where(
        (glow_mask > 0.05)[..., None],
        np.array(spec["stripe"], dtype=np.uint8),
        rgba[..., :3],
    )
    rgba[..., 3] = np.maximum(rgba[..., 3], (glow_mask * 125).astype(np.uint8))

    # Interior flesh version
    flesh_rgba = rgba.copy()
    inner_mask = banana_sdf < -5.0
    flesh_col = np.array(spec["flesh"], dtype=np.float32) * (0.82 + 0.18 * diff[..., None])
    flesh_rgba[inner_mask, :3] = np.clip(flesh_col[inner_mask], 0, 255).astype(np.uint8)
    return rgba, flesh_rgba


def _render_fruit_rgba(kind: str, spec: dict) -> tuple[np.ndarray, np.ndarray]:
    """
    Renders both:
    1) Full 3D-lit exterior RGBA sprite
    2) Matching cross-section interior RGBA sprite (exposed when sliced!)
    """
    if kind.startswith("banana"):
        return _render_banana_rgba(spec)

    r = spec["radius"]
    pad = 16
    size = (r + pad) * 2
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = cy = size * 0.5
    dx = xx - cx
    dy = yy - cy

    # Slight botanical shape modulation (apple/peach cleft, pineapple oval)
    angle = np.arctan2(dy, dx)
    if kind in ("apple", "peach"):
        r_mod = r * (1.0 - 0.08 * np.exp(-((angle + math.pi * 0.5) ** 2) / 0.18) + 0.04 * np.cos(angle * 2))
    elif kind == "pineapple":
        r_mod = r * (0.86 + 0.14 * (np.sin(angle) ** 2))
    else:
        r_mod = np.full_like(dx, float(r))

    dist = np.sqrt(dx * dx + dy * dy)
    norm_r = dist / np.maximum(1.0, r_mod)
    alpha = np.clip((1.0 - norm_r) * r * 0.75 + 0.5, 0.0, 1.0)
    inside = norm_r <= 1.02

    # 3D Sphere Surface Normals
    nx = np.clip(dx / np.maximum(1.0, r_mod), -1.0, 1.0)
    ny = np.clip(dy / np.maximum(1.0, r_mod), -1.0, 1.0)
    nz = np.sqrt(np.maximum(0.0, 1.0 - np.clip(nx * nx + ny * ny, 0.0, 1.0)))

    # Key light + warm dojo rim bounce + glossy Phong specular
    lx, ly, lz = -0.45, -0.55, 0.703
    ndotl = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
    diffuse = 0.28 + 0.76 * ndotl
    rim = 0.20 * ((1.0 - nz) ** 2.6)

    hx, hy, hz = -0.25, -0.32, 0.914
    ndoth = np.clip(nx * hx + ny * hy + nz * hz, 0.0, 1.0)
    gloss_power = 34.0 if kind in ("apple", "pomegranate", "watermelon") else 16.0
    gloss_amp = 0.58 if kind in ("apple", "pomegranate", "watermelon") else 0.24
    specular = (ndoth ** gloss_power) * gloss_amp

    outer = np.array(spec["outer"], dtype=np.float32)
    stripe = np.array(spec["stripe"], dtype=np.float32)

    # Botanical skin texturing per fruit species
    if kind == "watermelon":
        wavy = np.sin(nx * 14.0 + np.sin(ny * 9.0) * 1.4)
        t_mix = np.clip(wavy * 2.2, 0.0, 1.0)[..., None]
        albedo = outer * (1.0 - t_mix) + stripe * t_mix
    elif kind == "pineapple":
        d_grid = np.abs(np.sin((dx + dy) * 0.28)) * np.abs(np.sin((dx - dy) * 0.28))
        t_mix = np.clip(1.0 - d_grid * 2.1, 0.0, 1.0)[..., None]
        albedo = outer * (1.0 - t_mix * 0.75) + stripe * (t_mix * 0.75)
    elif kind == "orange":
        pores = 0.5 + 0.5 * np.sin(dx * 1.7) * np.cos(dy * 1.7)
        albedo = outer * (0.92 + 0.08 * pores[..., None])
        specular *= 0.65 + 0.35 * pores
    elif kind == "peach":
        blush = np.clip(0.55 - ny * 0.6 + nx * 0.35, 0.0, 1.0)[..., None]
        albedo = outer * (1.0 - blush * 0.65) + stripe * (blush * 0.65)
    elif kind == "kiwi":
        fuzz = (np.sin(dx * 3.1 + dy * 1.9) * np.cos(dx * 1.7 - dy * 2.9)) * 0.08
        albedo = outer * (0.94 + fuzz[..., None])
        specular *= 0.15
    else:
        grad = np.clip(0.5 + 0.5 * ny, 0.0, 1.0)[..., None]
        albedo = outer * (1.0 - 0.35 * grad) + stripe * (0.35 * grad)

    rgb = albedo * diffuse[..., None] + 255.0 * specular[..., None] + np.array([255, 195, 130]) * rim[..., None]
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    rgba[..., 3] = (alpha * 255.0 * inside).astype(np.uint8)

    # Stem / Leaf details on exterior
    top_y = int(cy - r * 0.92)
    if kind in ("apple", "peach"):
        cv2.line(rgba, (int(cx), top_y + 5), (int(cx + 4), top_y - 9), (75, 46, 24, 255), 4, cv2.LINE_AA)
        leaf_pts = np.array([
            [cx + 2, top_y - 2], [cx + 16, top_y - 11], [cx + 24, top_y - 3], [cx + 11, top_y + 3]
        ], dtype=np.int32)
        cv2.fillPoly(rgba, [leaf_pts], (54, 168, 48, 255), cv2.LINE_AA)
    elif kind == "pineapple":
        for ang_off, h_leaf in [(-0.45, 20), (-0.2, 26), (0.0, 30), (0.2, 26), (0.45, 20)]:
            lx2 = int(cx + math.sin(ang_off) * 24)
            ly2 = int(top_y - h_leaf + abs(ang_off) * 12)
            tri = np.array([[cx - 7, top_y + 6], [lx2, ly2], [cx + 7, top_y + 6]], dtype=np.int32)
            cv2.fillPoly(rgba, [tri], (42, 152, 48, 255), cv2.LINE_AA)
    elif kind == "pomegranate":
        crown = np.array([
            [cx - 10, top_y + 4], [cx - 13, top_y - 8], [cx - 4, top_y - 2],
            [cx, top_y - 10], [cx + 4, top_y - 2], [cx + 13, top_y - 8], [cx + 10, top_y + 4]
        ], dtype=np.int32)
        cv2.fillPoly(rgba, [crown], (168, 24, 48, 255), cv2.LINE_AA)

    # ------------------------------------------------------------------------
    # Cross-Section Juicy Interior Sprite (exposed when cut!)
    # ------------------------------------------------------------------------
    flesh_rgba = rgba.copy()
    rind_col = np.array(spec["rind"], dtype=np.float32)
    flesh_col = np.array(spec["flesh"], dtype=np.float32)
    seed_col = spec["seed"] + (255,)

    in_rind = norm_r <= 0.92
    in_flesh = norm_r <= 0.82
    wet_sheen = 0.86 + 0.18 * ndotl[..., None] + 0.18 * (ndoth ** 20)[..., None]

    flesh_rgb = flesh_rgba[..., :3].astype(np.float32)
    flesh_rgb[in_rind] = np.clip(rind_col * (0.9 + 0.1 * ndotl[in_rind, None]), 0, 255)

    # Species-specific juicy cross-section details
    if kind == "orange":
        seg_wave = np.abs(np.sin(angle * 5.0))
        membrane = (seg_wave < 0.09) | (norm_r < 0.14)
        citrus = flesh_col * (0.90 + 0.12 * np.sin(dist * 0.9)[..., None]) * wet_sheen
        flesh_rgb[in_flesh] = np.clip(citrus[in_flesh], 0, 255)
        flesh_rgb[in_flesh & membrane] = rind_col
    elif kind == "kiwi":
        rays = 0.92 + 0.08 * np.sin(angle * 18.0)[..., None]
        flesh_rgb[in_flesh] = np.clip(flesh_col * rays * wet_sheen, 0, 255)[in_flesh]
        core = norm_r < 0.24
        flesh_rgb[core] = np.array([235, 248, 198], dtype=np.float32)
    else:
        radial = 1.0 - 0.12 * (norm_r[..., None] ** 2)
        flesh_rgb[in_flesh] = np.clip(flesh_col * radial * wet_sheen, 0, 255)[in_flesh]

    flesh_rgba[..., :3] = flesh_rgb.astype(np.uint8)

    # Draw seeds onto interior
    if kind == "watermelon":
        for i in range(10):
            sa = i * (2.0 * math.pi / 10.0) + 0.2
            sr = r * (0.48 if i % 2 == 0 else 0.60)
            sx, sy = int(cx + math.cos(sa) * sr), int(cy + math.sin(sa) * sr)
            cv2.ellipse(flesh_rgba, (sx, sy), (4, 2), math.degrees(sa), 0, 360, seed_col, -1, cv2.LINE_AA)
    elif kind == "kiwi":
        for i in range(16):
            sa = i * (2.0 * math.pi / 16.0)
            sr = r * 0.36
            sx, sy = int(cx + math.cos(sa) * sr), int(cy + math.sin(sa) * sr)
            cv2.circle(flesh_rgba, (sx, sy), 2, seed_col, -1, cv2.LINE_AA)
    elif kind == "apple":
        for sa in (-0.4, 0.4):
            sx, sy = int(cx + math.sin(sa) * 7), int(cy)
            cv2.ellipse(flesh_rgba, (sx, sy), (3, 5), 0, 0, 360, seed_col, -1, cv2.LINE_AA)
    elif kind == "peach":
        cv2.ellipse(flesh_rgba, (int(cx), int(cy)), (10, 13), 0, 0, 360, seed_col, -1, cv2.LINE_AA)
    elif kind == "pomegranate":
        rng = np.random.default_rng(7)
        for _ in range(28):
            sa = rng.uniform(0, 2 * math.pi)
            sr = r * math.sqrt(rng.uniform(0.05, 0.56))
            sx, sy = int(cx + math.cos(sa) * sr), int(cy + math.sin(sa) * sr)
            cv2.circle(flesh_rgba, (sx, sy), 4, seed_col, -1, cv2.LINE_AA)
            cv2.circle(flesh_rgba, (sx - 1, sy - 1), 1, (255, 220, 230, 255), -1, cv2.LINE_AA)

    return rgba, flesh_rgba


def slice_fruit_dynamic(
    exterior_rgba: np.ndarray,
    interior_rgba: np.ndarray,
    cut_angle_rad: float,
) -> tuple[pygame.Surface, pygame.Surface]:
    """
    Splits a 32-bit RGBA fruit bitmap into two physical halves along the exact
    katana cut angle `cut_angle_rad`, revealing a 3D beveled inner flesh strip
    along the freshly severed edge!
    """
    h, w = exterior_rgba.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w * 0.5, h * 0.5

    # Normal vector perpendicular to the cut trajectory
    nx = -math.sin(cut_angle_rad)
    ny = math.cos(cut_angle_rad)
    signed_dist = (xx - cx) * nx + (yy - cy) * ny

    # Exposed juicy cross-section band near the cut plane (0..18px deep)
    flesh_band_1 = (signed_dist >= 0.0) & (signed_dist < 17.0)
    flesh_band_2 = (signed_dist <= 0.0) & (signed_dist > -17.0)

    half1 = exterior_rgba.copy()
    pos_d1 = np.clip(signed_dist / 17.0, 0.0, 1.0)
    flesh_mix1 = (1.0 - (pos_d1 ** 1.6))[..., None]
    blended1 = interior_rgba[..., :3].astype(np.float32) * flesh_mix1 + exterior_rgba[..., :3].astype(np.float32) * (1.0 - flesh_mix1)
    half1[..., :3] = np.where(flesh_band_1[..., None], np.clip(blended1, 0, 255).astype(np.uint8), half1[..., :3])
    aa1 = np.clip(signed_dist + 1.0, 0.0, 1.0)
    half1[..., 3] = (half1[..., 3].astype(np.float32) * aa1).astype(np.uint8)

    half2 = exterior_rgba.copy()
    pos_d2 = np.clip((-signed_dist) / 17.0, 0.0, 1.0)
    flesh_mix2 = (1.0 - (pos_d2 ** 1.6))[..., None]
    blended2 = interior_rgba[..., :3].astype(np.float32) * flesh_mix2 + exterior_rgba[..., :3].astype(np.float32) * (1.0 - flesh_mix2)
    half2[..., :3] = np.where(flesh_band_2[..., None], np.clip(blended2, 0, 255).astype(np.uint8), half2[..., :3])
    aa2 = np.clip(-signed_dist + 1.0, 0.0, 1.0)
    half2[..., 3] = (half2[..., 3].astype(np.float32) * aa2).astype(np.uint8)

    return numpy_rgba_to_surface(half1), numpy_rgba_to_surface(half2)


def render_bomb_sprite(radius: int = 48) -> tuple[pygame.Surface, tuple[int, int]]:
    """Renders a 3D metallic cast-iron bomb with crimson kanji/skull crest and rope fuse."""
    pad = 28
    size = (radius + pad) * 2
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx, cy = size * 0.5, size * 0.54
    dx, dy = xx - cx, yy - cy
    dist = np.sqrt(dx * dx + dy * dy)
    norm_r = dist / radius
    inside = norm_r <= 1.02
    alpha = np.clip((1.0 - norm_r) * radius * 0.8 + 0.5, 0.0, 1.0)

    nx = np.clip(dx / radius, -1.0, 1.0)
    ny = np.clip(dy / radius, -1.0, 1.0)
    nz = np.sqrt(np.maximum(0.0, 1.0 - np.clip(nx * nx + ny * ny, 0.0, 1.0)))

    ndotl = np.clip(nx * -0.45 + ny * -0.55 + nz * 0.70, 0.0, 1.0)
    ndoth = np.clip(nx * -0.25 + ny * -0.35 + nz * 0.90, 0.0, 1.0)
    metal_base = np.array([34.0, 36.0, 42.0]) * (0.35 + 0.85 * ndotl[..., None])
    spec = (ndoth ** 26)[..., None] * np.array([185.0, 195.0, 215.0])
    red_rim = ((1.0 - nz) ** 3.2)[..., None] * np.array([190.0, 35.0, 25.0])

    rgba[..., :3] = np.clip(metal_base + spec + red_rim, 0, 255).astype(np.uint8)
    rgba[..., 3] = (alpha * 255.0 * inside).astype(np.uint8)

    # Crimson hazard cross emblem on bomb belly
    icx, icy = int(cx), int(cy + 3)
    cv2.line(rgba, (icx - 15, icy - 15), (icx + 15, icy + 15), (230, 48, 42, 235), 6, cv2.LINE_AA)
    cv2.line(rgba, (icx + 15, icy - 15), (icx - 15, icy + 15), (230, 48, 42, 235), 6, cv2.LINE_AA)

    # Brass fuse collar + curved hemp fuse
    collar_y = int(cy - radius + 4)
    cv2.ellipse(rgba, (icx, collar_y), (12, 6), 0, 0, 360, (165, 132, 62, 255), -1, cv2.LINE_AA)
    fuse_pts = np.array([
        [icx, collar_y - 2],
        [icx + 6, collar_y - 12],
        [icx + 16, collar_y - 19],
        [icx + 24, collar_y - 16],
    ], dtype=np.int32)
    cv2.polylines(rgba, [fuse_pts], False, (196, 162, 98, 255), 4, cv2.LINE_AA)
    fuse_tip = (icx + 24, collar_y - 16)
    return numpy_rgba_to_surface(rgba), fuse_tip


def generate_splatter_templates(count: int = 5) -> list[np.ndarray]:
    """Generates organic alpha masks (160x160) for juicy wall splatters."""
    templates = []
    rng = np.random.default_rng(108)
    size = 170
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = cy = size * 0.5
    ang = np.arctan2(yy - cy, xx - cx)
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)

    for _ in range(count):
        lobes = np.zeros_like(ang)
        for freq in (3, 5, 7, 11):
            phase = rng.uniform(0, 2 * math.pi)
            lobes += rng.uniform(0.08, 0.22) * np.sin(ang * freq + phase)
        base_r = 42.0 * (1.0 + lobes)
        alpha = np.clip((base_r - dist) * 0.45, 0.0, 1.0)

        # Add satellite droplets
        for _ in range(14):
            da = rng.uniform(0, 2 * math.pi)
            dr = rng.uniform(36, 74)
            rad = rng.uniform(3.0, 9.5)
            dx2 = xx - (cx + math.cos(da) * dr)
            dy2 = yy - (cy + math.sin(da) * dr)
            drop = np.clip((rad - np.sqrt(dx2 * dx2 + dy2 * dy2)) * 0.8, 0.0, 1.0)
            alpha = np.maximum(alpha, drop)

        templates.append((alpha * 215.0).astype(np.uint8))
    return templates


class AssetBank:
    """Pre-generates and caches all HD sprites, splatters, and Dojo surfaces."""

    def __init__(self) -> None:
        self.dojo_surface, self.dojo_bgr, self.format_telemetry = build_dojo_backdrop()
        self.fruit_surfaces: dict[str, pygame.Surface] = {}
        self.fruit_ext_rgba: dict[str, np.ndarray] = {}
        self.fruit_int_rgba: dict[str, np.ndarray] = {}

        for kind, spec in FRUIT_SPECS.items():
            ext_rgba, int_rgba = _render_fruit_rgba(kind, spec)
            self.fruit_ext_rgba[kind] = ext_rgba
            self.fruit_int_rgba[kind] = int_rgba
            self.fruit_surfaces[kind] = numpy_rgba_to_surface(ext_rgba)

        # Save one showcase PNG sprite with full 32-bit alpha channel for course telemetry
        sample_png = save_png_manual(
            os.path.join(CACHE_DIR, "watermelon_32bit_alpha.png"),
            self.fruit_ext_rgba["watermelon"],
        )
        self.format_telemetry["sprite_png"] = sample_png

        self.bomb_surface, self.bomb_fuse_offset = render_bomb_sprite(48)
        self.splatter_masks = generate_splatter_templates(5)

    def make_splatter_surface(self, rgb_color: tuple[int, int, int], variant: int) -> pygame.Surface:
        alpha = self.splatter_masks[variant % len(self.splatter_masks)]
        h, w = alpha.shape
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[..., 0] = rgb_color[0]
        rgba[..., 1] = rgb_color[1]
        rgba[..., 2] = rgb_color[2]
        rgba[..., 3] = alpha
        return numpy_rgba_to_surface(rgba)
