"""
FRUIT NINJA — DOJO KINECT EDITION
Main Game Loop, Wave Director, State Machine, and Input Orchestrator.

Controls:
- Raise 1 or 2 hands in front of your camera to wield dual glowing Katanas!
  (Mouse drag also works seamlessly as an auxiliary blade.)
- F11 : Toggle Fullscreen / Windowed
- M   : Mute / Unmute Dojo Audio
- P   : Capture commemorative Dojo Screenshot (.PNG & .BMP native encoders)
- TAB / F1 : Toggle hidden Academic Image Processing Inspector (for Presentation)
- ESC : Return to Dojo Menu / Quit
"""

import json
import math
import os
import random
import sys
import time

import cv2
import numpy as np
import pygame

from src.assets_gen import AssetBank
from src.audio_synth import DojoAudioEngine
from src.config import (
    CAPTURES_DIR,
    COMBO_WINDOW_SEC,
    CRITICAL_CHANCE,
    FRUIT_SPECS,
    HIGHSCORE_FILE,
    MIN_SLICE_SPEED_PX,
    SCREEN_HEIGHT,
    SCREEN_WIDTH,
    TARGET_FPS,
    WINDOW_TITLE,
)
from src.entities import (
    FloatingCallout,
    JuiceParticle,
    KatanaBladeTrail,
    SlashFlashLine,
    SlicedFruitHalf,
    ThrownFruit,
    WallSplatter,
    create_sliced_halves,
    segment_circle_intersect,
)
from src.game_ui import (
    FontBank,
    MenuRingOption,
    draw_academic_vision_inspector,
    draw_beveled_text,
    draw_gameplay_hud,
    render_kinect_shadow_on_wall,
)
from src.image_formats import save_bmp_manual, save_png_manual
from src.vision_pipeline import DojoVisionEngine


STANDARD_FRUITS = ["watermelon", "orange", "apple", "kiwi", "pineapple", "peach"]
SPECIAL_BANANAS = ["banana_freeze", "banana_frenzy", "banana_double"]


class FruitNinjaKinectGame:
    def __init__(self) -> None:
        pygame.init()
        pygame.display.set_caption(WINDOW_TITLE)
        self.fullscreen = False
        self.window = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.RESIZABLE)
        self.canvas = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT)).convert()
        self.glow_layer = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
        self.clock = pygame.time.Clock()

        self.fonts = FontBank()
        self._draw_boot_splash()

        # Initialize procedural studio audio, stitched Dojo + 3D sprites, and async CV engine
        self.audio = DojoAudioEngine()
        self.assets = AssetBank()
        self.vision = DojoVisionEngine(camera_index=0)
        self.vision.start()
        self.audio.start_ambient()

        # Blades: 0 & 1 = Left/Right Camera Hands, 2 = Auxiliary Mouse Blade
        self.blades = {
            0: KatanaBladeTrail(0),
            1: KatanaBladeTrail(1),
            2: KatanaBladeTrail(0),
        }

        self.highscores = self._load_highscores()
        self.show_vision_inspector = False

        # Game state: 'menu', 'calibrate', 'playing', 'bomb_blast', 'gameover'
        self.state = "menu"
        self.mode = "classic"
        self.menu_cooldown = 0.45

        # Active round entities & timers
        self.score = 0
        self.lives = 3
        self.time_left = 60.0
        self.fruits_sliced_total = 0
        self.max_combo = 0
        self.new_record = False

        self.fruits: list[ThrownFruit] = []
        self.halves: list[SlicedFruitHalf] = []
        self.particles: list[JuiceParticle] = []
        self.splatters: list[WallSplatter] = []
        self.slash_lines: list[SlashFlashLine] = []
        self.callouts: list[FloatingCallout] = []
        self.missed_markers: list[dict] = []

        # Wave & Power-Up Timers
        self.wave_timer = 1.0
        self.wave_index = 0
        self.freeze_timer = 0.0
        self.frenzy_timer = 0.0
        self.frenzy_spawn_accum = 0.0
        self.double_timer = 0.0

        # Combo tracker
        self.combo_count = 0
        self.combo_timer = 0.0
        self.combo_last_pos = (SCREEN_WIDTH * 0.5, SCREEN_HEIGHT * 0.5)

        # Screen effects
        self.shake_timer = 0.0
        self.shake_intensity = 0.0
        self.flash_alpha = 0.0
        self.blast_origin = (SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2)
        self.blast_timer = 0.0
        self.calibrate_timer = 0.0
        self.photo_banner_timer = 0.0

        self._build_menus()

    def _draw_boot_splash(self) -> None:
        self.window.fill((22, 12, 8))
        draw_beveled_text(
            self.window,
            self.fonts.h1,
            "FRUIT NINJA — DOJO KINECT",
            (SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 24),
            (255, 215, 75),
        )
        draw_beveled_text(
            self.window,
            self.fonts.body,
            "Preparando santuario del Dojo, audio procedural y motor de visión...",
            (SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 + 34),
            (235, 205, 165),
            shadow_offset=2,
        )
        pygame.display.flip()

    def _load_highscores(self) -> dict[str, int]:
        default = {"classic": 0, "arcade": 0, "zen": 0}
        if os.path.exists(HIGHSCORE_FILE):
            try:
                with open(HIGHSCORE_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                default.update({k: int(v) for k, v in data.items() if k in default})
            except Exception:
                pass
        return default

    def _save_highscores(self) -> None:
        try:
            with open(HIGHSCORE_FILE, "w", encoding="utf-8") as f:
                json.dump(self.highscores, f, indent=2)
        except Exception:
            pass

    def _add_callout(
        self,
        text: str,
        subtext: str,
        x: float,
        y: float,
        color: tuple[int, int, int],
        life: float = 1.15,
    ) -> None:
        cx = float(np.clip(x, 185.0, SCREEN_WIDTH - 185.0))
        cy = float(np.clip(y, 115.0, SCREEN_HEIGHT - 135.0))
        # De-conflict vertically with existing nearby callouts so text never overlaps
        for existing in self.callouts:
            if abs(existing.x - cx) < 220.0 and abs(existing.y - cy) < 68.0:
                cy = max(95.0, existing.y - 72.0)
        self.callouts.append(
            FloatingCallout(text, subtext, cx, cy, color, life=life, max_life=life)
        )

    def _build_menus(self) -> None:
        self.main_menu_rings = [
            MenuRingOption(
                "classic",
                "CLÁSICO",
                "3 Vidas • Cuidado con Bombas",
                300,
                392,
                88,
                (68, 195, 72),
                self.assets.fruit_surfaces["watermelon"],
            ),
            MenuRingOption(
                "arcade",
                "ARCADE",
                "60s • Plátanos Especiales",
                640,
                382,
                94,
                (255, 196, 45),
                self.assets.fruit_surfaces["banana_frenzy"],
            ),
            MenuRingOption(
                "zen",
                "MODO ZEN",
                "90s • Sin Bombas • Puro Combo",
                980,
                392,
                88,
                (235, 65, 75),
                self.assets.fruit_surfaces["apple"],
            ),
            MenuRingOption(
                "calibrate",
                "CALIBRAR MANO",
                "Ajustar Luz del Dojo",
                450,
                616,
                52,
                (95, 205, 255),
                pygame.transform.smoothscale(self.assets.fruit_surfaces["peach"], (72, 72)),
            ),
            MenuRingOption(
                "quit",
                "SALIR",
                "Cortar para salir",
                830,
                616,
                52,
                (225, 58, 48),
                pygame.transform.smoothscale(self.assets.bomb_surface, (72, 72)),
            ),
        ]

        self.gameover_rings = [
            MenuRingOption(
                "retry",
                "REINTENTAR",
                "Jugar de nuevo",
                430,
                560,
                76,
                (78, 205, 82),
                self.assets.fruit_surfaces["watermelon"],
            ),
            MenuRingOption(
                "menu",
                "MENÚ DOJO",
                "Cambiar modo",
                850,
                560,
                76,
                (255, 185, 52),
                self.assets.fruit_surfaces["orange"],
            ),
        ]

    # ------------------------------------------------------------------------
    # Game Mode Transitions & Spawning
    # ------------------------------------------------------------------------
    def start_round(self, mode: str) -> None:
        self.mode = mode
        self.state = "playing"
        self.score = 0
        self.lives = 3
        self.time_left = 60.0 if mode == "arcade" else (90.0 if mode == "zen" else 0.0)
        self.fruits_sliced_total = 0
        self.max_combo = 0
        self.new_record = False

        self.fruits.clear()
        self.halves.clear()
        self.particles.clear()
        self.splatters.clear()
        self.slash_lines.clear()
        self.callouts.clear()
        self.missed_markers.clear()

        self.wave_timer = 0.85
        self.wave_index = 0
        self.freeze_timer = 0.0
        self.frenzy_timer = 0.0
        self.double_timer = 0.0
        self.combo_count = 0
        self.combo_timer = 0.0

        self.audio.play_event("taiko_start")
        mode_titles = {"classic": "¡MODO CLÁSICO!", "arcade": "¡60 SEGUNDOS!", "zen": "¡FLUJO ZEN!"}
        self._add_callout(
            mode_titles.get(mode, "¡PREPARADO!"),
            "¡Corta las frutas con tus manos!",
            SCREEN_WIDTH * 0.5,
            SCREEN_HEIGHT * 0.46,
            (255, 228, 85),
            life=1.5,
        )

    def _spawn_single_projectile(
        self, kind: str | None = None, is_bomb: bool = False, from_side: int = 0
    ) -> None:
        if from_side != 0:
            # Side cannon launch during Frenzy!
            x = -30.0 if from_side < 0 else SCREEN_WIDTH + 30.0
            y = random.uniform(SCREEN_HEIGHT * 0.42, SCREEN_HEIGHT * 0.72)
            vx = random.uniform(430.0, 650.0) * (1.0 if from_side < 0 else -1.0)
            vy = random.uniform(-760.0, -520.0)
        else:
            x = random.uniform(165.0, SCREEN_WIDTH - 165.0)
            y = SCREEN_HEIGHT + 55.0
            # Aim gently toward the center zone so trajectories stay gratifyingly reachable
            center_pull = (SCREEN_WIDTH * 0.5 - x) * random.uniform(0.35, 0.78)
            vx = center_pull + random.uniform(-95.0, 95.0)
            # Peak height roughly 110..290px from top: v0 = sqrt(2 * g * dh)
            apex_y = random.uniform(115.0, 290.0)
            vy = -math.sqrt(2.0 * 1080.0 * max(200.0, y - apex_y))

        if is_bomb:
            self.fruits.append(ThrownFruit("bomb", x, y, vx, vy, self.assets, is_bomb=True))
            self.audio.play_event("bomb_spawn")
            return

        if kind is None:
            if self.mode == "arcade" and random.random() < 0.14:
                kind = random.choice(SPECIAL_BANANAS)
            elif self.wave_index >= 3 and random.random() < 0.06:
                kind = "pomegranate"
            else:
                kind = random.choice(STANDARD_FRUITS)

        self.fruits.append(ThrownFruit(kind, x, y, vx, vy, self.assets, is_bomb=False))

    def _spawn_wave(self) -> None:
        self.wave_index += 1
        difficulty = min(1.0, self.wave_index / 22.0)

        if self.mode == "zen":
            count = random.randint(3, 5 + int(difficulty * 2))
            for _ in range(count):
                self._spawn_single_projectile(kind=random.choice(STANDARD_FRUITS), is_bomb=False)
            self.wave_timer = random.uniform(1.55, 2.25)
            return

        count = random.randint(2, 3 + int(difficulty * 3))
        bombs_in_wave = 0
        max_bombs = 1 if self.wave_index < 6 else 2

        for _ in range(count):
            spawn_bomb = (
                self.wave_index >= 2
                and bombs_in_wave < max_bombs
                and random.random() < (0.16 + 0.10 * difficulty)
            )
            if spawn_bomb:
                bombs_in_wave += 1
                self._spawn_single_projectile(is_bomb=True)
            else:
                self._spawn_single_projectile(is_bomb=False)

        base_gap = 2.25 - 0.65 * difficulty
        self.wave_timer = random.uniform(max(1.15, base_gap - 0.25), base_gap + 0.35)

    # ------------------------------------------------------------------------
    # Slicing & Scoring Logic
    # ------------------------------------------------------------------------
    def _emit_juice_explosion(
        self, x: float, y: float, color: tuple[int, int, int], count: int = 26
    ) -> None:
        for _ in range(count):
            ang = random.uniform(0.0, 2.0 * math.pi)
            spd = random.uniform(90.0, 520.0)
            life = random.uniform(0.35, 0.78)
            self.particles.append(
                JuiceParticle(
                    x=x,
                    y=y,
                    vx=math.cos(ang) * spd,
                    vy=math.sin(ang) * spd - 90.0,
                    radius=random.uniform(3.5, 8.5),
                    color=color,
                    life=life,
                    max_life=life,
                )
            )

    def _handle_fruit_sliced(self, fruit: ThrownFruit, cut_angle: float) -> None:
        if fruit.is_bomb:
            fruit.sliced = True
            self.audio.play_event("explosion")
            self.shake_timer = 0.55
            self.shake_intensity = 18.0
            self.flash_alpha = 230.0
            self._emit_juice_explosion(fruit.x, fruit.y, (255, 165, 45), count=45)

            if self.mode == "classic":
                self.blast_origin = (int(fruit.x), int(fruit.y))
                self.blast_timer = 1.25
                self.state = "bomb_blast"
            else:
                # Arcade mode: Bomb deducts 10 points and clears current combo
                self.score = max(0, self.score - 10)
                self.combo_count = 0
                self._add_callout("-10 ¡BOMBA!", "", fruit.x, fruit.y, (255, 72, 58))
            return

        spec = FRUIT_SPECS[fruit.kind]
        juice_col = spec["juice"]

        # Special Pomegranate multi-slice mechanic!
        if fruit.kind == "pomegranate" and fruit.multi_hits < 4:
            if fruit.hit_cooldown > 0.0:
                return
            fruit.multi_hits += 1
            fruit.hit_cooldown = 0.11
            if fruit.multi_hits == 1:
                fruit.multi_timer = 1.05
            mult = 2 if self.double_timer > 0 else 1
            pts = 2 * mult
            self.score += pts
            self.audio.play_slice()
            self.slash_lines.append(SlashFlashLine(fruit.x, fruit.y, cut_angle, length=180.0))
            self._emit_juice_explosion(fruit.x, fruit.y, juice_col, count=14)
            self._add_callout(
                f"¡GRANADA x{fruit.multi_hits}!",
                f"+{pts}",
                fruit.x,
                fruit.y - 30,
                (255, 85, 128),
                life=0.65,
            )
            if fruit.multi_hits < 4:
                return

        fruit.sliced = True
        self.fruits_sliced_total += 1
        self.audio.play_slice()

        # Wall splatter (cap to 18 active stains for clean performance)
        splat_surf = self.assets.make_splatter_surface(juice_col, random.randint(0, 10))
        if len(self.splatters) >= 18:
            self.splatters.pop(0)
        self.splatters.append(WallSplatter(splat_surf, int(fruit.x), int(fruit.y)))

        # Physical halves + slash flash + droplets
        h1, h2 = create_sliced_halves(fruit, cut_angle, self.assets)
        self.halves.extend([h1, h2])
        self.slash_lines.append(SlashFlashLine(fruit.x, fruit.y, cut_angle))
        self._emit_juice_explosion(fruit.x, fruit.y, juice_col, count=28)

        # Points & Critical Check
        mult = 2 if self.double_timer > 0 else 1
        base_pts = spec["points"]
        is_crit = (not fruit.kind.startswith("banana")) and (random.random() < CRITICAL_CHANCE)
        if is_crit:
            base_pts += 10
            self.audio.play_event("critical")
            self.shake_timer = 0.18
            self.shake_intensity = 7.0
            self._add_callout(
                "¡GOLPE CRÍTICO!",
                f"+{base_pts * mult}",
                fruit.x,
                fruit.y - 25,
                (255, 232, 65),
            )

        self.score += base_pts * mult

        # Special Arcade Bananas!
        special = spec.get("special")
        if special == "freeze":
            self.freeze_timer = 5.0
            self.audio.play_event("freeze")
            self._add_callout("¡CONGELACIÓN!", "Tiempo lento", fruit.x, fruit.y, (135, 235, 255))
        elif special == "frenzy":
            self.frenzy_timer = 4.2
            self.frenzy_spawn_accum = 0.0
            self.audio.play_event("critical")
            self._add_callout("¡FRENESÍ FRUTAL!", "¡Corta todo!", fruit.x, fruit.y, (255, 145, 45))
        elif special == "double":
            self.double_timer = 6.0
            self.audio.play_event("critical")
            self._add_callout("¡DOBLE PUNTOS!", "2X Activo", fruit.x, fruit.y, (255, 225, 65))

        # Combo Window Accumulation
        self.combo_count += 1
        self.combo_timer = COMBO_WINDOW_SEC
        self.combo_last_pos = (fruit.x, fruit.y)

    def _flush_combo(self) -> None:
        if self.combo_count >= 3:
            mult = 2 if self.double_timer > 0 else 1
            bonus = self.combo_count * mult
            self.score += bonus
            self.max_combo = max(self.max_combo, self.combo_count)
            self.audio.play_combo(self.combo_count)
            cx, cy = self.combo_last_pos
            self._add_callout(
                f"¡COMBO x{self.combo_count}!",
                f"+{bonus} PUNTOS EXTRA",
                cx,
                cy,
                (255, 212, 58),
            )
        self.combo_count = 0
        self.combo_timer = 0.0

    def _finish_round(self) -> None:
        self._flush_combo()
        self.state = "gameover"
        self.menu_cooldown = 0.75
        self.audio.play_event("taiko_start")
        prev_best = self.highscores.get(self.mode, 0)
        if self.score > prev_best:
            self.highscores[self.mode] = self.score
            self.new_record = True
            self._save_highscores()

    # ------------------------------------------------------------------------
    # Screenshot Exporter (Course BMP + PNG Showcase)
    # ------------------------------------------------------------------------
    def save_dojo_snapshot(self) -> None:
        os.makedirs(CAPTURES_DIR, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        raw_str = pygame.image.tostring(self.canvas, "RGB")
        rgb = np.frombuffer(raw_str, dtype=np.uint8).reshape((SCREEN_HEIGHT, SCREEN_WIDTH, 3))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        png_path = os.path.join(CAPTURES_DIR, f"dojo_{stamp}.png")
        bmp_path = os.path.join(CAPTURES_DIR, f"dojo_{stamp}.bmp")
        save_png_manual(png_path, rgb)
        save_bmp_manual(bmp_path, bgr)
        self.photo_banner_timer = 2.4
        self.audio.play_event("critical")

    # ------------------------------------------------------------------------
    # Frame Update & Input Collection
    # ------------------------------------------------------------------------
    def _collect_blade_segments(
        self, snapshot, now: float
    ) -> tuple[list[tuple[float, float, float, float]], list[tuple[float, float]]]:
        """Updates all active blades (up to 2 camera hands + mouse) and returns active cut segments."""
        cut_segments: list[tuple[float, float, float, float]] = []
        hover_positions: list[tuple[float, float]] = []

        seen_cam_slots: set[int] = set()
        for hand in snapshot.hands:
            slot = hand.hand_id % 2
            seen_cam_slots.add(slot)
            hover_positions.append((hand.x, hand.y))
            seg = self.blades[slot].update_position(hand.x, hand.y, now)
            if seg is not None:
                (x1, y1), (x2, y2), spd = seg
                # Generous speed threshold for camera hands so natural swings always cut cleanly
                if spd >= MIN_SLICE_SPEED_PX * 0.68:
                    cut_segments.append((x1, y1, x2, y2))
                    if spd >= 24.0:
                        self.audio.play_whoosh(spd, now)

        for slot in (0, 1):
            if slot not in seen_cam_slots:
                self.blades[slot].mark_inactive(now)

        # Auxiliary mouse blade (slot 2) when left mouse button pressed
        mouse_pressed = pygame.mouse.get_pressed()[0]
        if mouse_pressed:
            mx, my = self._window_to_canvas(pygame.mouse.get_pos())
            hover_positions.append((mx, my))
            seg = self.blades[2].update_position(mx, my, now)
            if seg is not None:
                (x1, y1), (x2, y2), spd = seg
                if spd >= MIN_SLICE_SPEED_PX * 0.55:
                    cut_segments.append((x1, y1, x2, y2))
                    if spd >= 24.0:
                        self.audio.play_whoosh(spd, now)
        else:
            self.blades[2].mark_inactive(now)

        return cut_segments, hover_positions

    def _window_to_canvas(self, pos: tuple[int, int]) -> tuple[float, float]:
        ww, wh = self.window.get_size()
        return (pos[0] * SCREEN_WIDTH / max(1, ww), pos[1] * SCREEN_HEIGHT / max(1, wh))

    def _toggle_fullscreen(self) -> None:
        self.fullscreen = not self.fullscreen
        if self.fullscreen:
            self.window = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        else:
            self.window = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.RESIZABLE)

    def update(self, dt: float, now: float, snapshot) -> bool:
        self.vision.capture_debug_views = self.show_vision_inspector
        cut_segments, hover_positions = self._collect_blade_segments(snapshot, now)

        for b in self.blades.values():
            b.step_particles(dt, now)

        if self.menu_cooldown > 0.0:
            self.menu_cooldown = max(0.0, self.menu_cooldown - dt)
        if self.shake_timer > 0.0:
            self.shake_timer = max(0.0, self.shake_timer - dt)
        if self.flash_alpha > 0.0:
            self.flash_alpha = max(0.0, self.flash_alpha - 420.0 * dt)
        if self.photo_banner_timer > 0.0:
            self.photo_banner_timer = max(0.0, self.photo_banner_timer - dt)

        # Ambient background visuals update across states
        self.halves = [h for h in self.halves if h.update(dt, 1.0)]
        self.particles = [p for p in self.particles if p.update(dt, 1.0)]
        self.splatters = [s for s in self.splatters if s.update(dt)]
        self.slash_lines = [l for l in self.slash_lines if l.update(dt)]
        self.callouts = [c for c in self.callouts if c.update(dt)]

        # ---------------- STATE: MAIN MENU ----------------
        if self.state == "menu":
            for ring in self.main_menu_rings:
                ring.update(dt, hover_positions)
                if self.menu_cooldown <= 0.0:
                    for x1, y1, x2, y2 in cut_segments:
                        if ring.check_sliced(x1, y1, x2, y2):
                            cut_ang = math.atan2(y2 - y1, x2 - x1)
                            self.slash_lines.append(SlashFlashLine(ring.cx, ring.cy, cut_ang))
                            self._emit_juice_explosion(ring.cx, ring.cy, ring.ring_color, count=28)
                            self.audio.play_slice()

                            if ring.action_id in ("classic", "arcade", "zen"):
                                self.start_round(ring.action_id)
                            elif ring.action_id == "calibrate":
                                self.state = "calibrate"
                                self.calibrate_timer = 2.6
                                self.audio.play_event("freeze")
                            elif ring.action_id == "quit":
                                return False
                            break

        # ---------------- STATE: CALIBRATE RITUAL ----------------
        elif self.state == "calibrate":
            self.calibrate_timer -= dt
            if 0.85 < self.calibrate_timer < 1.05:
                self.vision.trigger_calibration_sample()
            if self.calibrate_timer <= 0.0:
                self.vision.trigger_calibration_sample()
                self.audio.play_event("critical")
                self._emit_juice_explosion(SCREEN_WIDTH * 0.5, SCREEN_HEIGHT * 0.52, (255, 220, 85), count=36)
                self.state = "menu"
                self.menu_cooldown = 0.6

        # ---------------- STATE: PLAYING ----------------
        elif self.state == "playing":
            time_scale = 0.48 if self.freeze_timer > 0.0 else 1.0

            if self.freeze_timer > 0.0:
                self.freeze_timer = max(0.0, self.freeze_timer - dt)
            if self.double_timer > 0.0:
                self.double_timer = max(0.0, self.double_timer - dt)

            if self.frenzy_timer > 0.0:
                self.frenzy_timer = max(0.0, self.frenzy_timer - dt)
                self.frenzy_spawn_accum += dt
                if self.frenzy_spawn_accum >= 0.28:
                    self.frenzy_spawn_accum = 0.0
                    side = -1 if random.random() < 0.5 else 1
                    self._spawn_single_projectile(kind=random.choice(STANDARD_FRUITS), from_side=side)

            # Mode Countdown (Arcade / Zen)
            if self.mode in ("arcade", "zen"):
                # Freeze pauses countdown clock just like original Fruit Ninja Arcade!
                if self.freeze_timer <= 0.0:
                    self.time_left -= dt
                if self.time_left <= 0.0:
                    self.time_left = 0.0
                    self._finish_round()
                    return True

            # Wave Spawner
            self.wave_timer -= dt * time_scale
            if self.wave_timer <= 0.0 and self.frenzy_timer <= 0.0:
                self._spawn_wave()

            # Combo decay
            if self.combo_count > 0:
                self.combo_timer -= dt
                if self.combo_timer <= 0.0:
                    self._flush_combo()

            # Check blade cuts against active fruits
            for x1, y1, x2, y2 in cut_segments:
                cut_ang = math.atan2(y2 - y1, x2 - x1)
                for fruit in self.fruits:
                    if not fruit.sliced and segment_circle_intersect(
                        x1, y1, x2, y2, fruit.x, fruit.y, fruit.hitbox_radius
                    ):
                        self._handle_fruit_sliced(fruit, cut_ang)
                        if self.state != "playing":
                            return True

            # Step fruit projectile physics & check missed fruits in Classic mode
            surviving_fruits = []
            for fruit in self.fruits:
                if fruit.sliced:
                    if fruit.kind == "pomegranate" and fruit.multi_hits > 0 and fruit.multi_timer <= 0:
                        # Final pomegranate burst!
                        self._emit_juice_explosion(fruit.x, fruit.y, (235, 25, 70), count=40)
                        h1, h2 = create_sliced_halves(fruit, 0.4, self.assets)
                        self.halves.extend([h1, h2])
                    continue
                still_in_play = fruit.update(dt, time_scale)
                if still_in_play:
                    surviving_fruits.append(fruit)
                elif fruit.escaped and self.mode == "classic":
                    self.lives -= 1
                    self.audio.play_event("miss")
                    self.missed_markers.append({"x": fruit.x, "life": 1.4})
                    if self.lives <= 0:
                        self._finish_round()
                        return True
            self.fruits = surviving_fruits

            # Missed markers decay
            alive_mk = []
            for mk in self.missed_markers:
                mk["life"] -= dt
                if mk["life"] > 0:
                    alive_mk.append(mk)
            self.missed_markers = alive_mk

        # ---------------- STATE: BOMB BLAST CINEMATIC ----------------
        elif self.state == "bomb_blast":
            self.blast_timer -= dt
            if self.blast_timer <= 0.0:
                self._finish_round()

        # ---------------- STATE: GAME OVER SCROLL ----------------
        elif self.state == "gameover":
            for ring in self.gameover_rings:
                ring.update(dt, hover_positions)
                if self.menu_cooldown <= 0.0:
                    for x1, y1, x2, y2 in cut_segments:
                        if ring.check_sliced(x1, y1, x2, y2):
                            cut_ang = math.atan2(y2 - y1, x2 - x1)
                            self.slash_lines.append(SlashFlashLine(ring.cx, ring.cy, cut_ang))
                            self._emit_juice_explosion(ring.cx, ring.cy, ring.ring_color, count=26)
                            self.audio.play_slice()
                            if ring.action_id == "retry":
                                self.start_round(self.mode)
                            else:
                                self.state = "menu"
                                self.menu_cooldown = 0.55
                            break

        return True

    # ------------------------------------------------------------------------
    # Rendering Pipeline
    # ------------------------------------------------------------------------
    def render(self, now: float, snapshot) -> None:
        # 1. Stitched Cedar Dojo Backdrop
        self.canvas.blit(self.assets.dojo_surface, (0, 0))

        # 2. Kinect Spirit Shadow Silhouette burned softly onto the wooden planks
        render_kinect_shadow_on_wall(self.canvas, snapshot)

        # 3. Persistent Juicy Wall Splatters
        for s in self.splatters:
            s.draw(self.canvas)

        # 4. State-Specific Foreground Layer
        if self.state == "menu":
            self._draw_main_menu(snapshot)
        elif self.state == "calibrate":
            self._draw_calibration_ritual(now)
        elif self.state in ("playing", "bomb_blast"):
            for h in self.halves:
                h.draw(self.canvas)
            for f in self.fruits:
                f.draw(self.canvas, now)
            for p in self.particles:
                p.draw(self.canvas)
            for l in self.slash_lines:
                l.draw(self.canvas)

            draw_gameplay_hud(
                self.canvas,
                self.fonts,
                self.assets,
                self.mode,
                self.score,
                self.highscores.get(self.mode, 0),
                self.lives,
                self.time_left,
                self.freeze_timer,
                self.frenzy_timer,
                self.double_timer,
                self.callouts,
                self.missed_markers,
            )

            if self.state == "bomb_blast":
                self._draw_bomb_light_rays(now)

        elif self.state == "gameover":
            for h in self.halves:
                h.draw(self.canvas)
            for p in self.particles:
                p.draw(self.canvas)
            for l in self.slash_lines:
                l.draw(self.canvas)
            self._draw_gameover_scroll()

        # 5. Glowing Dual Katana Ribbons (Additive/Alpha Glow Layer)
        self.glow_layer.fill((0, 0, 0, 0))
        for b in self.blades.values():
            b.draw(self.canvas, self.glow_layer, now)
        self.canvas.blit(self.glow_layer, (0, 0))

        # 6. White Impact Flash
        if self.flash_alpha > 1.0:
            fl = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
            fl.fill((255, 250, 235, int(min(255, self.flash_alpha))))
            self.canvas.blit(fl, (0, 0))

        # 7. Saved Photo Notification Toast
        if self.photo_banner_timer > 0.0:
            draw_beveled_text(
                self.canvas,
                self.fonts.h3,
                "¡CAPTURA GUARDADA EN /captures (.PNG y .BMP)!",
                (SCREEN_WIDTH // 2, 34),
                (145, 255, 165),
            )

        # 8. Optional Hidden Academic Vision Inspector (TAB / F1)
        if self.show_vision_inspector:
            draw_academic_vision_inspector(
                self.canvas,
                self.fonts,
                snapshot,
                self.assets.format_telemetry,
                self.clock.get_fps(),
            )

        # 9. Apply Screen Shake & Scale cleanly to Window
        ox = oy = 0
        if self.shake_timer > 0.0:
            amp = int(self.shake_intensity * (self.shake_timer / 0.55))
            if amp > 0:
                ox = random.randint(-amp, amp)
                oy = random.randint(-amp, amp)

        ww, wh = self.window.get_size()
        if (ww, wh) == (SCREEN_WIDTH, SCREEN_HEIGHT) and ox == 0 and oy == 0:
            self.window.blit(self.canvas, (0, 0))
        else:
            scaled = pygame.transform.smoothscale(self.canvas, (ww, wh))
            self.window.fill((12, 6, 4))
            self.window.blit(scaled, (ox, oy))

        pygame.display.flip()

    def _draw_main_menu(self, snapshot) -> None:
        # Carved Wooden Header Banner
        banner = pygame.Surface((820, 168), pygame.SRCALPHA)
        pygame.draw.rect(banner, (24, 12, 6, 178), (0, 0, 820, 168), border_radius=22)
        pygame.draw.rect(banner, (215, 155, 68, 210), (0, 0, 820, 168), 3, border_radius=22)
        self.canvas.blit(banner, (SCREEN_WIDTH // 2 - 410, 42))

        # Diagonal decorative katana slash across banner
        pygame.draw.line(self.canvas, (255, 238, 175), (320, 192), (960, 56), 3)

        draw_beveled_text(
            self.canvas,
            self.fonts.hero,
            "FRUIT",
            (SCREEN_WIDTH // 2 - 145, 108),
            (245, 58, 48),
        )
        draw_beveled_text(
            self.canvas,
            self.fonts.hero,
            "NINJA",
            (SCREEN_WIDTH // 2 + 135, 108),
            (245, 238, 220),
        )
        draw_beveled_text(
            self.canvas,
            self.fonts.h3,
            "K I N E C T   D O J O   E D I T I O N",
            (SCREEN_WIDTH // 2, 176),
            (255, 208, 72),
        )

        # Subtle Sensor Status Pill (immersive Dojo phrasing, zero raw tech jargon)
        if snapshot.camera_active:
            hands_n = len(snapshot.hands)
            if hands_n > 0:
                msg = f"ESPÍRITU DEL DOJO ACTIVO  •  {hands_n} {'KATANA LISTA' if hands_n == 1 else 'KATANAS LISTAS'}"
                col = (140, 245, 155)
            else:
                msg = "LEVANTA TUS MANOS FRENTE AL DOJO PARA DESENVAINAR"
                col = (245, 220, 145)
        else:
            msg = "MODO TÁCTIL / RATÓN ACTIVO  •  CONECTA CÁMARA PARA SENSOR KINECT"
            col = (245, 190, 125)

        draw_beveled_text(self.canvas, self.fonts.body, msg, (SCREEN_WIDTH // 2, 242), col, shadow_offset=2)

        for ring in self.main_menu_rings:
            best = self.highscores.get(ring.action_id) if ring.action_id in self.highscores else None
            ring.draw(self.canvas, self.fonts, best_score=best)

        for p in self.particles:
            p.draw(self.canvas)
        for l in self.slash_lines:
            l.draw(self.canvas)

    def _draw_calibration_ritual(self, now: float) -> None:
        overlay = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
        overlay.fill((12, 8, 6, 155))
        self.canvas.blit(overlay, (0, 0))

        cx, cy = SCREEN_WIDTH // 2, int(SCREEN_HEIGHT * 0.52)
        prog = 1.0 - max(0.0, self.calibrate_timer / 2.6)
        r = 122 + int(8 * math.sin(now * 10.0))

        pygame.draw.circle(self.canvas, (95, 215, 255), (cx, cy), r, 6)
        pygame.draw.circle(self.canvas, (255, 222, 95), (cx, cy), int(r * prog), 4)

        draw_beveled_text(
            self.canvas,
            self.fonts.h1,
            "RITUAL DE CALIBRACIÓN DEL DOJO",
            (cx, 130),
            (255, 222, 85),
        )
        draw_beveled_text(
            self.canvas,
            self.fonts.h3,
            "Sostén tu palma abierta en el sello central...",
            (cx, 200),
            (235, 242, 255),
        )
        draw_beveled_text(
            self.canvas,
            self.fonts.h2,
            f"{int(prog * 100)}%",
            (cx, cy),
            (255, 248, 210),
        )

    def _draw_bomb_light_rays(self, now: float) -> None:
        bx, by = self.blast_origin
        ray_surf = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
        prog = 1.0 - max(0.0, self.blast_timer / 1.25)
        for i in range(14):
            ang = i * (2.0 * math.pi / 14.0) + now * 0.6
            spread = 0.06 + 0.08 * prog
            p1 = (bx, by)
            p2 = (int(bx + math.cos(ang - spread) * 1600), int(by + math.sin(ang - spread) * 1600))
            p3 = (int(bx + math.cos(ang + spread) * 1600), int(by + math.sin(ang + spread) * 1600))
            pygame.draw.polygon(ray_surf, (255, 245, 210, int(195 * prog)), [p1, p2, p3])
        self.canvas.blit(ray_surf, (0, 0))

    def _draw_gameover_scroll(self) -> None:
        # Warm parchment wooden scroll panel
        sw, sh = 760, 340
        sx, sy = (SCREEN_WIDTH - sw) // 2, 92
        scroll = pygame.Surface((sw, sh), pygame.SRCALPHA)
        pygame.draw.rect(scroll, (36, 20, 11, 228), (0, 0, sw, sh), border_radius=24)
        pygame.draw.rect(scroll, (222, 168, 78, 245), (0, 0, sw, sh), 4, border_radius=24)
        pygame.draw.rect(scroll, (135, 92, 42, 180), (12, 12, sw - 24, sh - 24), 2, border_radius=18)
        self.canvas.blit(scroll, (sx, sy))

        draw_beveled_text(
            self.canvas,
            self.fonts.h1,
            "FIN DE LA PARTIDA",
            (SCREEN_WIDTH // 2, sy + 52),
            (255, 215, 72),
        )

        # Ninja Rank Evaluation
        if self.score >= 180:
            rank = "LEYENDA DEL DRAGÓN"
        elif self.score >= 100:
            rank = "GRAN MAESTRO DEL FILO"
        elif self.score >= 45:
            rank = "SAMURÁI DEL DOJO"
        else:
            rank = "APRENDIZ NINJA"

        draw_beveled_text(
            self.canvas,
            self.fonts.hero,
            str(self.score),
            (SCREEN_WIDTH // 2 - 155, sy + 165),
            (255, 238, 115),
        )
        draw_beveled_text(
            self.canvas,
            self.fonts.body,
            "PUNTUACIÓN FINAL",
            (SCREEN_WIDTH // 2 - 155, sy + 225),
            (225, 195, 148),
            shadow_offset=2,
        )

        if self.new_record:
            draw_beveled_text(
                self.canvas,
                self.fonts.h3,
                "¡NUEVO RÉCORD DEL DOJO!",
                (SCREEN_WIDTH // 2 - 155, sy + 265),
                (125, 255, 142),
            )

        # Stats column on right half of scroll
        stats_x = SCREEN_WIDTH // 2 + 135
        draw_beveled_text(self.canvas, self.fonts.h3, rank, (stats_x, sy + 130), (255, 182, 72))
        draw_beveled_text(
            self.canvas,
            self.fonts.body,
            f"Frutas Cortadas: {self.fruits_sliced_total}",
            (stats_x, sy + 178),
            (245, 235, 215),
            shadow_offset=2,
        )
        draw_beveled_text(
            self.canvas,
            self.fonts.body,
            f"Combo Máximo: x{max(1, self.max_combo)}",
            (stats_x, sy + 214),
            (245, 235, 215),
            shadow_offset=2,
        )
        draw_beveled_text(
            self.canvas,
            self.fonts.body,
            f"Mejor Marca: {self.highscores.get(self.mode, 0)}",
            (stats_x, sy + 250),
            (255, 215, 95),
            shadow_offset=2,
        )
        draw_beveled_text(
            self.canvas,
            self.fonts.small,
            "Presiona [P] para guardar recuerdo fotográfico (.PNG / .BMP)",
            (SCREEN_WIDTH // 2, sy + sh - 22),
            (195, 175, 145),
            shadow_offset=2,
        )

        for ring in self.gameover_rings:
            ring.draw(self.canvas, self.fonts)

    # ------------------------------------------------------------------------
    # Main Execution Loop
    # ------------------------------------------------------------------------
    def run(self) -> None:
        running = True
        try:
            while running:
                dt = min(0.05, self.clock.tick(TARGET_FPS) / 1000.0)
                now = time.perf_counter()

                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                    elif event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_ESCAPE:
                            if self.state == "menu":
                                running = False
                            else:
                                self.state = "menu"
                                self.menu_cooldown = 0.5
                        elif event.key == pygame.K_F11:
                            self._toggle_fullscreen()
                        elif event.key == pygame.K_m:
                            self.audio.toggle_mute()
                        elif event.key == pygame.K_p:
                            self.save_dojo_snapshot()
                        elif event.key in (pygame.K_TAB, pygame.K_F1):
                            self.show_vision_inspector = not self.show_vision_inspector

                snapshot = self.vision.get_snapshot()
                if not self.update(dt, now, snapshot):
                    running = False
                    break
                self.render(now, snapshot)
        finally:
            self.vision.stop()
            pygame.quit()


if __name__ == "__main__":
    game = FruitNinjaKinectGame()
    game.run()
