"""
Kinect Dojo UI, Typography, Menu Rings, Silhouette Compositor, and Hidden
Academic Vision Inspector (toggled only via TAB / F1 for course presentation).
"""

import math
import cv2
import numpy as np
import pygame

from src.assets_gen import AssetBank, numpy_bgr_to_surface
from src.config import PROC_HEIGHT, PROC_WIDTH, SCREEN_HEIGHT, SCREEN_WIDTH
from src.entities import FloatingCallout, segment_circle_intersect
from src.vision_pipeline import VisionSnapshot


class FontBank:
    """Loads crisp bold arcade fonts on Windows with clean fallbacks."""

    def __init__(self) -> None:
        pygame.font.init()
        preferred = ["segoeui", "trebuchetms", "arialblack", " impact", "verdana"]
        chosen = pygame.font.match_font(preferred)
        title_font = pygame.font.match_font(["impact", "arialblack", "segoeui"])

        self.hero = pygame.font.Font(title_font, 86)
        self.h1 = pygame.font.Font(title_font, 56)
        self.h2 = pygame.font.Font(title_font, 38)
        self.h3 = pygame.font.Font(chosen, 26)
        self.body = pygame.font.Font(chosen, 20)
        self.small = pygame.font.Font(chosen, 15)
        self.mono = pygame.font.SysFont("consolas", 14, bold=True)


def draw_beveled_text(
    surface: pygame.Surface,
    font: pygame.font.Font,
    text: str,
    pos: tuple[int, int],
    color: tuple[int, int, int],
    outline: tuple[int, int, int] = (24, 12, 6),
    center: bool = True,
    shadow_offset: int = 4,
) -> pygame.Rect:
    """Renders arcade text with drop shadow and crisp dark wood outline."""
    txt_surf = font.render(text, True, color)
    out_surf = font.render(text, True, outline)
    rect = txt_surf.get_rect(center=pos) if center else txt_surf.get_rect(topleft=pos)

    # Drop shadow
    sh_rect = rect.move(shadow_offset, shadow_offset + 1)
    surface.blit(out_surf, sh_rect)
    # 8-way outline
    for ox, oy in [(-2, 0), (2, 0), (0, -2), (0, 2), (-2, -2), (2, -2), (-2, 2), (2, 2)]:
        surface.blit(out_surf, rect.move(ox, oy))
    surface.blit(txt_surf, rect)
    return rect


class MenuRingOption:
    """
    Iconic Fruit Ninja rotating wooden/calligraphy ring containing a spinning 3D fruit.
    Slice through the fruit inside the ring (or hover/click) to trigger!
    """

    def __init__(
        self,
        action_id: str,
        label: str,
        sublabel: str,
        cx: int,
        cy: int,
        ring_radius: int,
        ring_color: tuple[int, int, int],
        sprite: pygame.Surface,
    ) -> None:
        self.action_id = action_id
        self.label = label
        self.sublabel = sublabel
        self.cx = cx
        self.cy = cy
        self.ring_radius = ring_radius
        self.ring_color = ring_color
        self.sprite = sprite
        self.angle = 0.0
        self.fruit_angle = 0.0
        self.hover_amount = 0.0

    def update(self, dt: float, blade_positions: list[tuple[float, float]]) -> None:
        self.angle = (self.angle + 36.0 * dt) % 360.0
        self.fruit_angle = (self.fruit_angle - 48.0 * dt) % 360.0

        hovered = any(
            math.hypot(bx - self.cx, by - self.cy) <= self.ring_radius * 1.05
            for bx, by in blade_positions
        )
        target = 1.0 if hovered else 0.0
        self.hover_amount += (target - self.hover_amount) * min(1.0, dt * 10.0)

    def check_sliced(self, x1: float, y1: float, x2: float, y2: float) -> bool:
        return segment_circle_intersect(x1, y1, x2, y2, self.cx, self.cy, self.ring_radius * 0.72)

    def draw(self, surface: pygame.Surface, fonts: FontBank, best_score: int | None = None) -> None:
        r = int(self.ring_radius * (1.0 + 0.07 * self.hover_amount))

        # Translucent dark medallion backing
        pad = r + 24
        ring_surf = pygame.Surface((pad * 2, pad * 2), pygame.SRCALPHA)
        pygame.draw.circle(ring_surf, (18, 10, 6, 145), (pad, pad), r + 6)
        pygame.draw.circle(ring_surf, self.ring_color + (235,), (pad, pad), r, 8)
        pygame.draw.circle(ring_surf, (255, 240, 195, 190), (pad, pad), r - 9, 2)

        # Orbiting decorative kanji/notch ticks around ring
        for i in range(8):
            ang = math.radians(self.angle + i * 45.0)
            p1 = (int(pad + math.cos(ang) * (r - 6)), int(pad + math.sin(ang) * (r - 6)))
            p2 = (int(pad + math.cos(ang) * (r + 7)), int(pad + math.sin(ang) * (r + 7)))
            pygame.draw.line(ring_surf, (255, 236, 180, 220), p1, p2, 3)

        surface.blit(ring_surf, (self.cx - pad, self.cy - pad))

        # Rotating 3D fruit or bomb inside the ring
        scale = 0.92 + 0.09 * self.hover_amount
        rot_fruit = pygame.transform.rotozoom(self.sprite, self.fruit_angle, scale)
        surface.blit(rot_fruit, rot_fruit.get_rect(center=(self.cx, self.cy)))

        # Curved/stacked arcade title & subtitle
        draw_beveled_text(
            surface,
            fonts.h3,
            self.label,
            (self.cx, self.cy - r - 24),
            (255, 244, 206),
        )
        if self.sublabel:
            draw_beveled_text(
                surface,
                fonts.small,
                self.sublabel,
                (self.cx, self.cy + r + 18),
                (235, 205, 155),
                shadow_offset=2,
            )
        if best_score is not None and best_score > 0:
            draw_beveled_text(
                surface,
                fonts.small,
                f"RÉCORD: {best_score}",
                (self.cx, self.cy + r + 38),
                (255, 215, 75),
                shadow_offset=2,
            )


def render_kinect_shadow_on_wall(
    surface: pygame.Surface,
    snapshot: VisionSnapshot,
) -> None:
    """
    Projects the player's morphological silhouette onto the wooden Dojo planks
    just like Xbox 360 *Fruit Ninja Kinect* — mystical burned-charcoal shadow
    with a faint warm golden spirit rim, ZERO raw webcam pixels shown!
    """
    if not snapshot.camera_active or snapshot.silhouette_mask is None:
        return

    sil = snapshot.silhouette_mask  # (PROC_H, PROC_W)
    grad = snapshot.morph_gradient

    rgba = np.zeros((PROC_HEIGHT, PROC_WIDTH, 4), dtype=np.uint8)
    # Warm dark umber shadow body
    rgba[..., 0] = 14
    rgba[..., 1] = 8
    rgba[..., 2] = 4
    rgba[..., 3] = (sil.astype(np.float32) * 0.22).astype(np.uint8)

    # Subtle golden-amber spirit edge along morphological gradient
    if grad is not None:
        rim = grad > 20
        rgba[rim, 0] = 255
        rgba[rim, 1] = 195
        rgba[rim, 2] = 95
        rgba[rim, 3] = 58

    small_surf = pygame.image.frombuffer(np.ascontiguousarray(rgba).tobytes(), (PROC_WIDTH, PROC_HEIGHT), "RGBA")
    scaled = pygame.transform.smoothscale(small_surf, (SCREEN_WIDTH, SCREEN_HEIGHT))
    surface.blit(scaled, (0, 0))


def draw_gameplay_hud(
    surface: pygame.Surface,
    fonts: FontBank,
    assets: AssetBank,
    mode: str,
    score: int,
    best_score: int,
    lives: int,
    time_left: float,
    freeze_timer: float,
    frenzy_timer: float,
    double_timer: float,
    callouts: list[FloatingCallout],
    missed_markers: list[dict],
) -> None:
    """Draws authentic Halfbrick / Kinect HUD: Top-left watermelon score, top-right lives/timer, borders, popups."""
    # Special Arcade Power-Up Screen Borders
    if freeze_timer > 0.0:
        frost = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
        alpha = int(85 * min(1.0, freeze_timer))
        pygame.draw.rect(frost, (130, 225, 255, alpha), (0, 0, SCREEN_WIDTH, SCREEN_HEIGHT), 22)
        pygame.draw.rect(frost, (215, 248, 255, alpha // 2), (14, 14, SCREEN_WIDTH - 28, SCREEN_HEIGHT - 28), 10)
        surface.blit(frost, (0, 0))
        draw_beveled_text(surface, fonts.h3, "CÁMARA LENTA", (SCREEN_WIDTH // 2, 48), (155, 238, 255))

    if frenzy_timer > 0.0:
        fire = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
        alpha = int(75 * min(1.0, frenzy_timer))
        pygame.draw.rect(fire, (255, 130, 35, alpha), (0, 0, SCREEN_WIDTH, SCREEN_HEIGHT), 18)
        surface.blit(fire, (0, 0))

    if double_timer > 0.0:
        draw_beveled_text(
            surface,
            fonts.h3,
            f"PUNTOS DOBLES 2X ({double_timer:0.1f}s)",
            (SCREEN_WIDTH // 2, 84 if freeze_timer > 0 else 48),
            (255, 225, 65),
        )

    # Top-Left: Mini Watermelon Emblem + Giant Score + Best Score
    wm_icon = pygame.transform.smoothscale(assets.fruit_surfaces["watermelon"], (58, 58))
    surface.blit(wm_icon, (24, 22))
    draw_beveled_text(surface, fonts.h1, str(score), (94, 14), (255, 224, 72), center=False)
    draw_beveled_text(surface, fonts.small, f"MEJOR: {max(score, best_score)}", (96, 76), (235, 198, 138), center=False, shadow_offset=2)

    # Top-Right: Lives (Classic) or Arcade/Zen Timer
    if mode == "classic":
        for i in range(3):
            lost = i >= lives
            cx = SCREEN_WIDTH - 145 + i * 52
            cy = 48
            size = 16 + (0 if lost else 2)
            col = (225, 38, 38) if lost else (185, 175, 155)
            back = (65, 12, 12) if lost else (42, 26, 16)
            pygame.draw.line(surface, back, (cx - size, cy - size + 3), (cx + size, cy + size + 3), 9)
            pygame.draw.line(surface, back, (cx + size, cy - size + 3), (cx - size, cy + size + 3), 9)
            pygame.draw.line(surface, col, (cx - size, cy - size), (cx + size, cy + size), 6)
            pygame.draw.line(surface, col, (cx + size, cy - size), (cx - size, cy + size), 6)
    else:
        secs = max(0, int(math.ceil(time_left)))
        mins = secs // 60
        rem = secs % 60
        urgent = secs <= 10
        t_col = (255, 68, 58) if urgent else (255, 238, 190)
        draw_beveled_text(surface, fonts.h1, f"{mins}:{rem:02d}", (SCREEN_WIDTH - 95, 48), t_col)

    # Bottom-edge red X markers when a fruit drops in Classic
    for mk in missed_markers:
        mx = int(np.clip(mk["x"], 50, SCREEN_WIDTH - 50))
        my = SCREEN_HEIGHT - 44
        pygame.draw.line(surface, (240, 35, 35), (mx - 16, my - 16), (mx + 16, my + 16), 6)
        pygame.draw.line(surface, (240, 35, 35), (mx + 16, my - 16), (mx - 16, my + 16), 6)

    # Floating Combo / Critical Callouts
    for c in callouts:
        draw_beveled_text(surface, fonts.h2, c.text, (int(c.x), int(c.y)), c.color)
        if c.subtext:
            draw_beveled_text(surface, fonts.h3, c.subtext, (int(c.x), int(c.y + 36)), (255, 248, 220))


def draw_academic_vision_inspector(
    surface: pygame.Surface,
    fonts: FontBank,
    snapshot: VisionSnapshot,
    format_telemetry: dict,
    fps: float,
) -> None:
    """
    Hidden Course Presentation HUD (toggled ONLY with TAB or F1).
    Displays real-time outputs of every DSP/CV stage required by the syllabus.
    """
    panel_h = 220
    y0 = SCREEN_HEIGHT - panel_h - 10
    panel = pygame.Surface((SCREEN_WIDTH - 24, panel_h), pygame.SRCALPHA)
    pygame.draw.rect(panel, (10, 14, 22, 228), (0, 0, SCREEN_WIDTH - 24, panel_h), border_radius=12)
    pygame.draw.rect(panel, (90, 195, 255, 185), (0, 0, SCREEN_WIDTH - 24, panel_h), 2, border_radius=12)
    surface.blit(panel, (12, y0))

    m = snapshot.metrics
    stitch = format_telemetry.get("stitch", {})
    png_t = format_telemetry.get("png", {})
    dct_t = format_telemetry.get("dct", {})

    line1 = (
        f"INSPECTOR DE VISIÓN E IMAGENOLOGÍA [TAB ocultar]  |  Render: {fps:0.0f} FPS  |  "
        f"Visión: {snapshot.vision_fps:0.0f} FPS  |  Wiener SNR: {m.get('snr_db', 0)} dB  |  "
        f"ORB: {m.get('orb_keypoints', 0)} pts ({m.get('orb_matches', 0)} matches)"
    )
    line2 = (
        f"RLE Silueta: {m.get('rle_ratio', 1)}x  |  PNG (Sub+Deflate): {png_t.get('compression_ratio', 1)}x  |  "
        f"DCT 8x8 Ceros: {dct_t.get('zero_coeffs_pct', 0)}% ({dct_t.get('psnr_db', 0)} dB)  |  "
        f"Stitching ORB: {stitch.get('orb_keypoints', 0)} kps / {stitch.get('ransac_inliers', 0)} inliers"
    )
    surface.blit(fonts.mono.render(line1, True, (150, 232, 255)), (26, y0 + 8))
    surface.blit(fonts.mono.render(line2, True, (210, 228, 245)), (26, y0 + 27))

    stages = [
        ("fft_spectrum", "1. FFT 2D + PasaBajas/Notch"),
        ("wiener_restored", "2. Restauración de Wiener"),
        ("six_spaces", "3. 6 Espacios Color (Mosaico)"),
        ("binary_classifier", "4. Clasificador Binario P(y|x)"),
        ("morphology_orb", "5. Morfología + Puntos ORB"),
    ]

    thumb_w, thumb_h = 228, 128
    for idx, (key, title) in enumerate(stages):
        tx = 26 + idx * (thumb_w + 18)
        ty = y0 + 50
        img_bgr = snapshot.debug_views.get(key)
        if img_bgr is not None:
            resized = cv2.resize(img_bgr, (thumb_w, thumb_h), interpolation=cv2.INTER_NEAREST)
            th_surf = numpy_bgr_to_surface(resized)
            surface.blit(th_surf, (tx, ty))
        else:
            pygame.draw.rect(surface, (28, 34, 46), (tx, ty, thumb_w, thumb_h))
        pygame.draw.rect(surface, (110, 165, 210), (tx, ty, thumb_w, thumb_h), 1)
        lbl = fonts.mono.render(title, True, (240, 245, 255))
        surface.blit(lbl, (tx + 4, ty + thumb_h + 5))
