"""
Gameplay Entities: Projectile Fruits, Bombs, Dynamically Sliced Halves,
Juice Droplets, Persistent Wall Splatters, Slash Streaks, Floating Callouts,
and Glowing Tapered Katana Blade Ribbons.
"""

import math
import random
from collections import deque
from dataclasses import dataclass, field

import pygame

from src.assets_gen import AssetBank, slice_fruit_dynamic
from src.config import (
    BLADE_THEMES,
    BLADE_TRAIL_LENGTH,
    FRUIT_SPECS,
    GRAVITY,
    SCREEN_HEIGHT,
    SCREEN_WIDTH,
)


def segment_circle_intersect(
    x1: float, y1: float, x2: float, y2: float, cx: float, cy: float, radius: float
) -> bool:
    """Exact Continuous Collision Detection (CCD) between a blade segment and a circle."""
    dx = x2 - x1
    dy = y2 - y1
    seg_len2 = dx * dx + dy * dy
    if seg_len2 < 1e-6:
        return math.hypot(cx - x1, cy - y1) <= radius
    t = ((cx - x1) * dx + (cy - y1) * dy) / seg_len2
    t = max(0.0, min(1.0, t))
    proj_x = x1 + t * dx
    proj_y = y1 + t * dy
    return ((cx - proj_x) ** 2 + (cy - proj_y) ** 2) <= (radius * radius)


class ThrownFruit:
    """Whole fruit or bomb launched in a ballistic arc across the Dojo."""

    def __init__(
        self,
        kind: str,
        x: float,
        y: float,
        vx: float,
        vy: float,
        assets: AssetBank,
        is_bomb: bool = False,
    ) -> None:
        self.kind = kind
        self.is_bomb = is_bomb
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.angle_deg = random.uniform(0.0, 360.0)
        self.spin_deg = random.uniform(-210.0, 210.0)
        self.sliced = False
        self.escaped = False
        self.entered_screen = False

        # Multi-slice support for Pomegranate!
        self.multi_hits = 0
        self.multi_timer = 0.0
        self.hit_cooldown = 0.0

        if is_bomb:
            self.radius = 48
            self.hitbox_radius = 46  # Slightly tighter hitbox on bombs for fair Kinect feel
            self.base_surface = assets.bomb_surface
            self.fuse_offset = assets.bomb_fuse_offset
        else:
            spec = FRUIT_SPECS[kind]
            self.radius = spec["radius"]
            self.hitbox_radius = int(spec["radius"] * 1.24)  # Generous arcade hitbox for fruits
            self.base_surface = assets.fruit_surfaces[kind]
            self.fuse_offset = (0, 0)

    def update(self, dt: float, time_scale: float = 1.0) -> bool:
        eff_dt = dt * time_scale
        if self.hit_cooldown > 0.0:
            self.hit_cooldown = max(0.0, self.hit_cooldown - dt)

        if self.multi_hits > 0:
            # Pomegranate suspended briefly during multi-slash!
            self.multi_timer -= dt
            self.x += self.vx * eff_dt * 0.12
            self.y += self.vy * eff_dt * 0.12
            self.angle_deg = (self.angle_deg + self.spin_deg * dt * 1.8) % 360.0
            if self.multi_timer <= 0.0:
                self.sliced = True
                return False
            return True

        self.x += self.vx * eff_dt
        self.y += self.vy * eff_dt
        self.vy += GRAVITY * eff_dt
        self.angle_deg = (self.angle_deg + self.spin_deg * eff_dt) % 360.0

        if self.y < SCREEN_HEIGHT - 20:
            self.entered_screen = True

        if self.y > SCREEN_HEIGHT + 110 and self.vy > 0:
            if self.entered_screen and not self.is_bomb and not self.sliced:
                self.escaped = True
            return False
        return True

    def draw(self, surface: pygame.Surface, now: float) -> None:
        # Subtle drop shadow cast onto the wooden dojo planks behind the fruit
        shadow_r = int(self.radius * 0.92)
        shadow_surf = pygame.Surface((shadow_r * 2 + 8, shadow_r * 2 + 8), pygame.SRCALPHA)
        pygame.draw.circle(shadow_surf, (8, 4, 2, 78), (shadow_r + 4, shadow_r + 4), shadow_r)
        surface.blit(shadow_surf, (int(self.x - shadow_r + 14), int(self.y - shadow_r + 22)))

        rotated = pygame.transform.rotozoom(self.base_surface, self.angle_deg, 1.0)
        rect = rotated.get_rect(center=(int(self.x), int(self.y)))
        surface.blit(rotated, rect)

        # Animated sizzling spark star on Bombs
        if self.is_bomb:
            rad = -math.radians(self.angle_deg)
            w, h = self.base_surface.get_size()
            dx0 = self.fuse_offset[0] - w * 0.5
            dy0 = self.fuse_offset[1] - h * 0.5
            fx = self.x + dx0 * math.cos(rad) - dy0 * math.sin(rad)
            fy = self.y + dx0 * math.sin(rad) + dy0 * math.cos(rad)

            pulse = 10 + int(5 * math.sin(now * 38.0))
            pygame.draw.circle(surface, (255, 130, 25), (int(fx), int(fy)), pulse)
            pygame.draw.circle(surface, (255, 248, 175), (int(fx), int(fy)), max(4, pulse // 2))
            for i in range(5):
                sa = now * 16.0 + i * 1.256
                sx = fx + math.cos(sa) * (pulse + 7)
                sy = fy + math.sin(sa) * (pulse + 7)
                pygame.draw.line(surface, (255, 225, 95), (int(fx), int(fy)), (int(sx), int(sy)), 2)


class SlicedFruitHalf:
    """One spinning physical half of a freshly cut fruit."""

    def __init__(
        self,
        surf: pygame.Surface,
        x: float,
        y: float,
        vx: float,
        vy: float,
        spin_deg: float,
    ) -> None:
        self.surf = surf
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.angle_deg = 0.0
        self.spin_deg = spin_deg

    def update(self, dt: float, time_scale: float = 1.0) -> bool:
        eff_dt = dt * time_scale
        self.x += self.vx * eff_dt
        self.y += self.vy * eff_dt
        self.vy += GRAVITY * 1.08 * eff_dt
        self.angle_deg = (self.angle_deg + self.spin_deg * eff_dt) % 360.0
        return self.y < SCREEN_HEIGHT + 130

    def draw(self, surface: pygame.Surface) -> None:
        rot = pygame.transform.rotozoom(self.surf, self.angle_deg, 1.0)
        rect = rot.get_rect(center=(int(self.x), int(self.y)))
        surface.blit(rot, rect)


def create_sliced_halves(
    fruit: ThrownFruit, cut_angle_rad: float, assets: AssetBank
) -> tuple[SlicedFruitHalf, SlicedFruitHalf]:
    """Splits the fruit along `cut_angle_rad` and imparts perpendicular separation impulse."""
    ext = assets.fruit_ext_rgba[fruit.kind]
    inter = assets.fruit_int_rgba[fruit.kind]
    # Rotate cut angle into fruit's local sprite frame
    local_cut = cut_angle_rad + math.radians(fruit.angle_deg)
    surf1, surf2 = slice_fruit_dynamic(ext, inter, local_cut)

    # Pre-rotate to match fruit orientation at impact
    surf1 = pygame.transform.rotozoom(surf1, fruit.angle_deg, 1.0)
    surf2 = pygame.transform.rotozoom(surf2, fruit.angle_deg, 1.0)

    nx = -math.sin(cut_angle_rad)
    ny = math.cos(cut_angle_rad)
    sep_speed = 155.0

    h1 = SlicedFruitHalf(
        surf1,
        fruit.x + nx * 10.0,
        fruit.y + ny * 10.0,
        fruit.vx * 0.75 + nx * sep_speed,
        min(-60.0, fruit.vy * 0.55) + ny * sep_speed - 70.0,
        spin_deg=random.uniform(160.0, 310.0),
    )
    h2 = SlicedFruitHalf(
        surf2,
        fruit.x - nx * 10.0,
        fruit.y - ny * 10.0,
        fruit.vx * 0.75 - nx * sep_speed,
        min(-60.0, fruit.vy * 0.55) - ny * sep_speed - 50.0,
        spin_deg=random.uniform(-310.0, -160.0),
    )
    return h1, h2


@dataclass
class JuiceParticle:
    x: float
    y: float
    vx: float
    vy: float
    radius: float
    color: tuple[int, int, int]
    life: float
    max_life: float

    def update(self, dt: float, time_scale: float = 1.0) -> bool:
        eff = dt * time_scale
        self.x += self.vx * eff
        self.y += self.vy * eff
        self.vy += GRAVITY * 0.85 * eff
        self.vx *= 0.985
        self.life -= dt
        return self.life > 0.0

    def draw(self, surface: pygame.Surface) -> None:
        ratio = max(0.0, self.life / self.max_life)
        r = max(2, int(self.radius * (0.4 + 0.6 * ratio)))
        pygame.draw.circle(surface, self.color, (int(self.x), int(self.y)), r)
        if r >= 4:
            hl = (
                min(255, self.color[0] + 75),
                min(255, self.color[1] + 75),
                min(255, self.color[2] + 75),
            )
            pygame.draw.circle(surface, hl, (int(self.x - r * 0.3), int(self.y - r * 0.3)), max(1, r // 3))


@dataclass
class WallSplatter:
    surf: pygame.Surface
    x: int
    y: int
    life: float = 5.5
    max_life: float = 5.5

    def update(self, dt: float) -> bool:
        self.life -= dt
        return self.life > 0.0

    def draw(self, surface: pygame.Surface) -> None:
        alpha = int(210 * min(1.0, (self.life / self.max_life) * 1.35))
        self.surf.set_alpha(alpha)
        rect = self.surf.get_rect(center=(self.x, self.y))
        surface.blit(self.surf, rect)


@dataclass
class SlashFlashLine:
    """Razor-sharp anime/arcade katana light streak across sliced fruit."""
    x: float
    y: float
    angle_rad: float
    length: float = 195.0
    life: float = 0.22
    max_life: float = 0.22
    color: tuple[int, int, int] = (235, 250, 255)

    def update(self, dt: float) -> bool:
        self.life -= dt
        return self.life > 0.0

    def draw(self, surface: pygame.Surface) -> None:
        t = max(0.0, self.life / self.max_life)
        half = self.length * (0.65 + 0.35 * (1.0 - t))
        dx = math.cos(self.angle_rad) * half
        dy = math.sin(self.angle_rad) * half
        p1 = (int(self.x - dx), int(self.y - dy))
        p2 = (int(self.x + dx), int(self.y + dy))
        thick = max(1, int(7 * t))
        pygame.draw.line(surface, self.color, p1, p2, thick)
        pygame.draw.line(surface, (255, 255, 255), p1, p2, max(1, thick // 2))


@dataclass
class FloatingCallout:
    """Arcade popup text (COMBO x4!, +10 CRÍTICO!, FRENESÍ!)."""
    text: str
    subtext: str
    x: float
    y: float
    color: tuple[int, int, int]
    life: float = 1.15
    max_life: float = 1.15
    scale: float = 1.0

    def update(self, dt: float) -> bool:
        self.life -= dt
        self.y -= 34.0 * dt
        return self.life > 0.0


class KatanaBladeTrail:
    """
    Renders a silky-smooth tapered glowing katana ribbon + spirit cursor for one hand.
    """

    def __init__(self, slot_id: int) -> None:
        self.slot_id = slot_id
        self.theme = BLADE_THEMES[slot_id % len(BLADE_THEMES)]
        self.points: deque[tuple[float, float, float]] = deque(maxlen=BLADE_TRAIL_LENGTH)
        self.sparks: list[dict] = []
        self.active = False
        self.x = SCREEN_WIDTH * 0.5
        self.y = SCREEN_HEIGHT * 0.5
        self.speed = 0.0
        self.prev_x: float | None = None
        self.prev_y: float | None = None

    def update_position(self, x: float, y: float, now: float) -> tuple[tuple[float, float], tuple[float, float], float] | None:
        """Updates blade tip and returns ((x1,y1), (x2,y2), speed) segment if slicing."""
        self.active = True
        segment = None
        if self.prev_x is not None and self.prev_y is not None:
            dist = math.hypot(x - self.prev_x, y - self.prev_y)
            self.speed = dist
            segment = ((self.prev_x, self.prev_y), (x, y), dist)
            if dist > 16.0 and random.random() < 0.65:
                self.sparks.append({
                    "x": x + random.uniform(-6, 6),
                    "y": y + random.uniform(-6, 6),
                    "vx": random.uniform(-75, 75),
                    "vy": random.uniform(-75, 75),
                    "life": 0.24,
                })
        else:
            self.speed = 0.0

        self.prev_x, self.prev_y = x, y
        self.x, self.y = x, y
        self.points.append((x, y, now))
        return segment

    def mark_inactive(self, now: float) -> None:
        self.active = False
        self.prev_x = None
        self.prev_y = None
        self.speed = 0.0
        while self.points and (now - self.points[0][2]) > 0.16:
            self.points.popleft()

    def step_particles(self, dt: float, now: float) -> None:
        while self.points and (now - self.points[0][2]) > 0.16:
            self.points.popleft()
        alive = []
        for sp in self.sparks:
            sp["x"] += sp["vx"] * dt
            sp["y"] += sp["vy"] * dt
            sp["life"] -= dt
            if sp["life"] > 0:
                alive.append(sp)
        self.sparks = alive

    def draw(self, surface: pygame.Surface, glow_surface: pygame.Surface, now: float) -> None:
        pts = [(p[0], p[1]) for p in self.points]

        if len(pts) >= 3:
            # Build tapered ribbon polygon from tail (width 1px) to tip (width 13px)
            left_outer, right_outer = [], []
            left_core, right_core = [], []
            n = len(pts)

            for i in range(n):
                if i == 0:
                    dx, dy = pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]
                elif i == n - 1:
                    dx, dy = pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1]
                else:
                    dx, dy = pts[i + 1][0] - pts[i - 1][0], pts[i + 1][1] - pts[i - 1][1]

                length = math.hypot(dx, dy)
                if length < 1e-4:
                    nx, ny = 0.0, 1.0
                else:
                    nx, ny = -dy / length, dx / length

                # Taper profile: sharp tip, wide upper-blade, thin tail
                frac = i / max(1, n - 1)
                taper = math.sin(frac * math.pi * 0.88) ** 0.85
                w_outer = 15.5 * taper
                w_core = 5.8 * taper

                px, py = pts[i]
                left_outer.append((px + nx * w_outer, py + ny * w_outer))
                right_outer.append((px - nx * w_outer, py - ny * w_outer))
                left_core.append((px + nx * w_core, py + ny * w_core))
                right_core.append((px - nx * w_core, py - ny * w_core))

            poly_outer = left_outer + right_outer[::-1]
            poly_core = left_core + right_core[::-1]

            if len(poly_outer) >= 3:
                outer_c = self.theme["outer"] + (135,)
                inner_c = self.theme["inner"] + (215,)
                pygame.draw.polygon(glow_surface, outer_c, poly_outer)
                pygame.draw.polygon(glow_surface, inner_c, poly_core)
                pygame.draw.polygon(surface, self.theme["core"], poly_core)

        # Draw trailing sparks
        for sp in self.sparks:
            r = max(1, int(4 * (sp["life"] / 0.24)))
            pygame.draw.circle(surface, self.theme["spark"], (int(sp["x"]), int(sp["y"])), r)

        # Subtle Spirit Katana Tsuba Cursor so player always feels exact hand position
        if self.active:
            cx, cy = int(self.x), int(self.y)
            pulse = 12 + int(2.5 * math.sin(now * 9.0))
            pygame.draw.circle(glow_surface, self.theme["outer"] + (95,), (cx, cy), pulse + 7)
            pygame.draw.circle(surface, self.theme["inner"], (cx, cy), pulse, 2)
            pygame.draw.circle(surface, self.theme["core"], (cx, cy), 4)
