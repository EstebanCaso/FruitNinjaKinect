"""Global configuration, gameplay tuning, and visual palette."""

import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(BASE_DIR, "assets_cache")
CAPTURES_DIR = os.path.join(BASE_DIR, "captures")
HIGHSCORE_FILE = os.path.join(BASE_DIR, "highscores.json")

# Display settings
SCREEN_WIDTH = 1280
SCREEN_HEIGHT = 720
TARGET_FPS = 60
WINDOW_TITLE = "FRUIT NINJA — DOJO KINECT EDITION"

# Camera & CV Processing resolution (fast internal processing, upscaled smoothly)
CAM_WIDTH = 640
CAM_HEIGHT = 360
PROC_WIDTH = 320
PROC_HEIGHT = 180

# Blade & slicing mechanics
BLADE_TRAIL_LENGTH = 11
MIN_SLICE_SPEED_PX = 14.0      # Minimum instantaneous speed to register a cut
COMBO_WINDOW_SEC = 0.28        # Time window to chain multiple fruits in one slash
CRITICAL_CHANCE = 0.09         # Chance of a +10 critical juicy hit

# Physics (pixels / sec^2)
GRAVITY = 1080.0

# Fruit definitions: (display_name, radius, outer_rgb, rind_rgb, flesh_rgb, seed_rgb, points, weight)
FRUIT_SPECS = {
    "watermelon": {
        "name": "Sandía",
        "radius": 58,
        "outer": (34, 115, 42),
        "stripe": (18, 68, 24),
        "rind": (215, 240, 195),
        "flesh": (235, 48, 62),
        "seed": (28, 22, 22),
        "juice": (240, 52, 68),
        "points": 1,
    },
    "orange": {
        "name": "Naranja",
        "radius": 44,
        "outer": (245, 132, 20),
        "stripe": (220, 102, 10),
        "rind": (255, 238, 198),
        "flesh": (255, 165, 30),
        "seed": (255, 245, 210),
        "juice": (255, 158, 25),
        "points": 1,
    },
    "apple": {
        "name": "Manzana Roja",
        "radius": 43,
        "outer": (212, 32, 42),
        "stripe": (165, 18, 28),
        "rind": (220, 45, 50),
        "flesh": (252, 244, 212),
        "seed": (72, 42, 24),
        "juice": (245, 225, 175),
        "points": 1,
    },
    "kiwi": {
        "name": "Kiwi",
        "radius": 38,
        "outer": (132, 92, 48),
        "stripe": (98, 68, 34),
        "rind": (162, 205, 68),
        "flesh": (132, 208, 52),
        "seed": (24, 24, 20),
        "juice": (142, 218, 58),
        "points": 1,
    },
    "pineapple": {
        "name": "Piña",
        "radius": 54,
        "outer": (218, 152, 24),
        "stripe": (148, 92, 16),
        "rind": (242, 204, 72),
        "flesh": (255, 232, 88),
        "seed": (215, 175, 38),
        "juice": (255, 228, 72),
        "points": 2,
    },
    "peach": {
        "name": "Durazno",
        "radius": 42,
        "outer": (252, 146, 98),
        "stripe": (232, 72, 78),
        "rind": (255, 195, 128),
        "flesh": (255, 204, 112),
        "seed": (138, 68, 36),
        "juice": (255, 178, 92),
        "points": 1,
    },
    "pomegranate": {
        "name": "Granada",
        "radius": 52,
        "outer": (182, 22, 54),
        "stripe": (128, 12, 36),
        "rind": (242, 215, 185),
        "flesh": (198, 18, 58),
        "seed": (250, 75, 108),
        "juice": (212, 18, 62),
        "points": 5,
    },
    # Arcade Special Bananas
    "banana_freeze": {
        "name": "Plátano Hielo",
        "radius": 44,
        "outer": (110, 220, 255),
        "stripe": (210, 248, 255),
        "rind": (225, 248, 255),
        "flesh": (240, 252, 255),
        "seed": (120, 200, 240),
        "juice": (130, 228, 255),
        "points": 2,
        "special": "freeze",
    },
    "banana_frenzy": {
        "name": "Plátano Frenesí",
        "radius": 44,
        "outer": (255, 92, 42),
        "stripe": (255, 220, 62),
        "rind": (255, 238, 172),
        "flesh": (255, 244, 192),
        "seed": (220, 120, 40),
        "juice": (255, 160, 50),
        "points": 2,
        "special": "frenzy",
    },
    "banana_double": {
        "name": "Plátano Doble",
        "radius": 44,
        "outer": (255, 215, 35),
        "stripe": (145, 95, 255),
        "rind": (255, 246, 195),
        "flesh": (255, 250, 210),
        "seed": (180, 140, 40),
        "juice": (255, 225, 65),
        "points": 2,
        "special": "double",
    },
}

# Blade visual styles (Hand 1 = Dragon Azure/Gold, Hand 2 = Phoenix Crimson/Gold)
BLADE_THEMES = [
    {
        "name": "Hoja del Dragón",
        "core": (245, 252, 255),
        "inner": (95, 215, 255),
        "outer": (18, 118, 235),
        "spark": (180, 240, 255),
    },
    {
        "name": "Filo del Fénix",
        "core": (255, 250, 240),
        "inner": (255, 175, 55),
        "outer": (235, 52, 28),
        "spark": (255, 220, 120),
    },
]
