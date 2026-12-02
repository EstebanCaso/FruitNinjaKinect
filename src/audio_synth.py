"""
Procedural Studio Audio Synthesizer for Fruit Ninja: Dojo Kinect Edition.

Generates stereo 44.1 kHz 16-bit PCM sound effects and ambient Dojo music
entirely through Digital Signal Processing (NumPy + SciPy filters), requiring
zero external audio files.
"""

import math
import numpy as np
import pygame
from scipy.signal import butter, lfilter


SAMPLE_RATE = 44100


def _to_stereo_sound(wave: np.ndarray, pan: float = 0.0, volume: float = 0.85) -> pygame.mixer.Sound:
    """Normalizes a mono/stereo float32 signal [-1, 1] into a 16-bit stereo Pygame Sound."""
    peak = float(np.max(np.abs(wave)))
    if peak > 1e-6:
        wave = wave / peak
    wave = np.clip(wave * volume, -1.0, 1.0)

    if wave.ndim == 1:
        left_gain = math.cos((pan + 1.0) * math.pi / 4.0)
        right_gain = math.sin((pan + 1.0) * math.pi / 4.0)
        stereo = np.column_stack([wave * left_gain, wave * right_gain])
    else:
        stereo = wave

    pcm16 = (stereo * 32767.0).astype(np.int16)
    return pygame.sndarray.make_sound(np.ascontiguousarray(pcm16))


def _bandpass(sig: np.ndarray, low_hz: float, high_hz: float, order: int = 2) -> np.ndarray:
    nyq = 0.5 * SAMPLE_RATE
    lo = max(0.002, min(0.95, low_hz / nyq))
    hi = max(lo + 0.01, min(0.98, high_hz / nyq))
    b, a = butter(order, [lo, hi], btype="band")
    return lfilter(b, a, sig)


def _lowpass(sig: np.ndarray, cutoff_hz: float, order: int = 3) -> np.ndarray:
    nyq = 0.5 * SAMPLE_RATE
    c = max(0.002, min(0.98, cutoff_hz / nyq))
    b, a = butter(order, c, btype="low")
    return lfilter(b, a, sig)


class DojoAudioEngine:
    """Manages procedural sound effects, stereo panning, and ambient Dojo soundscape."""

    def __init__(self) -> None:
        self.enabled = False
        self.muted = False
        self.sounds: dict[str, list[pygame.mixer.Sound] | pygame.mixer.Sound] = {}
        self._ambient_channel: pygame.mixer.Channel | None = None
        self._last_whoosh_time = 0.0

        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=SAMPLE_RATE, size=-16, channels=2, buffer=512)
            pygame.mixer.set_num_channels(24)
            self._build_sound_bank()
            self.enabled = True
        except Exception:
            self.enabled = False

    def _build_sound_bank(self) -> None:
        rng = np.random.default_rng(42)

        # 1. Katana Whooshes (3 pitch/speed tiers)
        whooshes = []
        for lo_f, hi_f, dur in [(260, 1450, 0.17), (360, 2100, 0.14), (480, 2900, 0.12)]:
            n = int(SAMPLE_RATE * dur)
            t = np.linspace(0.0, dur, n, endpoint=False)
            noise = rng.standard_normal(n)
            # Time-varying swept band via 3 blended sub-bands
            b1 = _bandpass(noise, lo_f, lo_f * 2.1) * np.exp(-((t - dur * 0.25) ** 2) / 0.002)
            b2 = _bandpass(noise, (lo_f + hi_f) * 0.45, hi_f * 0.85) * np.exp(-((t - dur * 0.48) ** 2) / 0.0025)
            b3 = _bandpass(noise, hi_f * 0.6, hi_f * 1.25) * np.exp(-((t - dur * 0.68) ** 2) / 0.0018)
            steel = 0.08 * np.sin(2 * np.pi * (hi_f * 1.45) * t) * np.exp(-t * 28.0)
            env = np.sin(np.pi * (t / dur)) ** 1.4
            whooshes.append(_to_stereo_sound((b1 + b2 + b3 + steel) * env, volume=0.48))
        self.sounds["whoosh"] = whooshes

        # 2. Juicy Fruit Squelch + Crisp Rind Cut (4 variations)
        slices = []
        for base_f in [320.0, 380.0, 440.0, 510.0]:
            dur = 0.24
            n = int(SAMPLE_RATE * dur)
            t = np.linspace(0.0, dur, n, endpoint=False)
            # Crisp rind snap (first 25ms)
            snap = _bandpass(rng.standard_normal(n), 1400, 5200) * np.exp(-t * 85.0)
            # Wet pulp resonance + pitch-swept droplet bubbles
            f_sweep = base_f * (1.0 + 1.6 * np.exp(-t * 22.0))
            phase = 2.0 * np.pi * np.cumsum(f_sweep) / SAMPLE_RATE
            squelch = np.sin(phase) * np.exp(-t * 16.0) * 0.65
            wet_noise = _bandpass(rng.standard_normal(n), 350, 2200) * np.exp(-t * 18.0) * 0.55
            bubbles = (
                np.sin(2 * np.pi * (base_f * 2.7) * t + 3.0 * np.sin(2 * np.pi * 38.0 * t))
                * np.exp(-((t - 0.07) ** 2) / 0.0015)
                * 0.35
            )
            slices.append(_to_stereo_sound(snap + squelch + wet_noise + bubbles, volume=0.78))
        self.sounds["slice"] = slices

        # 3. Japanese Koto / Chime Combo Scale (Pentatonic D-E-G-A-B-D5-E5-A5)
        combo_notes = [293.66, 329.63, 392.00, 440.00, 493.88, 587.33, 659.25, 880.00]
        combos = []
        for freq in combo_notes:
            dur = 0.55
            n = int(SAMPLE_RATE * dur)
            t = np.linspace(0.0, dur, n, endpoint=False)
            pluck = (
                1.00 * np.sin(2 * np.pi * freq * t) * np.exp(-t * 6.5)
                + 0.48 * np.sin(2 * np.pi * freq * 2.0 * t) * np.exp(-t * 10.0)
                + 0.24 * np.sin(2 * np.pi * freq * 3.0 * t) * np.exp(-t * 15.0)
                + 0.14 * np.sin(2 * np.pi * freq * 4.02 * t) * np.exp(-t * 22.0)
            )
            attack = np.minimum(1.0, t / 0.004)
            combos.append(_to_stereo_sound(pluck * attack, volume=0.68))
        self.sounds["combo"] = combos

        # 4. Critical Hit (Katana Shing + Golden Chord)
        dur = 0.75
        n = int(SAMPLE_RATE * dur)
        t = np.linspace(0.0, dur, n, endpoint=False)
        shing = (
            np.sin(2 * np.pi * 2349.3 * t) * np.exp(-t * 5.5) * 0.45
            + np.sin(2 * np.pi * 3520.0 * t) * np.exp(-t * 7.0) * 0.35
            + np.sin(2 * np.pi * 587.33 * t) * np.exp(-t * 4.0) * 0.55
            + np.sin(2 * np.pi * 880.00 * t) * np.exp(-t * 4.5) * 0.45
        )
        self.sounds["critical"] = _to_stereo_sound(shing, volume=0.80)

        # 5. Bomb Explosion (Sub-bass Taiko Slam + Blast Noise)
        dur = 1.15
        n = int(SAMPLE_RATE * dur)
        t = np.linspace(0.0, dur, n, endpoint=False)
        boom_freq = 125.0 * np.exp(-t * 5.2) + 34.0
        boom_phase = 2.0 * np.pi * np.cumsum(boom_freq) / SAMPLE_RATE
        sub_boom = np.sin(boom_phase) * np.exp(-t * 3.4) * 1.1
        blast = _lowpass(rng.standard_normal(n), 1400) * np.exp(-t * 4.2) * 0.95
        crackle = _bandpass(rng.standard_normal(n), 1800, 6000) * np.exp(-t * 9.0) * 0.4
        self.sounds["explosion"] = _to_stereo_sound(sub_boom + blast + crackle, volume=0.95)

        # 6. Bomb Spawn Warning Spark
        dur = 0.32
        n = int(SAMPLE_RATE * dur)
        t = np.linspace(0.0, dur, n, endpoint=False)
        sizzle = _bandpass(rng.standard_normal(n), 2600, 7500) * np.exp(-t * 7.0) * (0.6 + 0.4 * np.sin(2 * np.pi * 42 * t))
        warn_tone = np.sin(2 * np.pi * (210 - 60 * t) * t) * np.exp(-t * 9.0) * 0.4
        self.sounds["bomb_spawn"] = _to_stereo_sound(sizzle + warn_tone, volume=0.45)

        # 7. Taiko Drum + Bronze Gong (Round Start & Game Over)
        dur = 1.25
        n = int(SAMPLE_RATE * dur)
        t = np.linspace(0.0, dur, n, endpoint=False)
        taiko_f = 155.0 * np.exp(-t * 14.0) + 68.0
        taiko = np.sin(2 * np.pi * np.cumsum(taiko_f) / SAMPLE_RATE) * np.exp(-t * 4.8)
        skin_hit = _bandpass(rng.standard_normal(n), 250, 1600) * np.exp(-t * 35.0) * 0.55
        gong = (
            0.35 * np.sin(2 * np.pi * 196.0 * t) * np.exp(-t * 2.1)
            + 0.22 * np.sin(2 * np.pi * 293.7 * t) * np.exp(-t * 2.6)
            + 0.16 * np.sin(2 * np.pi * 466.2 * t) * np.exp(-t * 3.4)
        )
        self.sounds["taiko_start"] = _to_stereo_sound(taiko + skin_hit + gong, volume=0.88)

        # 8. Missed Fruit Life Lost (Low Woodblock Thud)
        dur = 0.35
        n = int(SAMPLE_RATE * dur)
        t = np.linspace(0.0, dur, n, endpoint=False)
        miss = (
            np.sin(2 * np.pi * 185.0 * t) * np.exp(-t * 14.0)
            + 0.6 * np.sin(2 * np.pi * 138.6 * np.maximum(0, t - 0.09)) * np.exp(-np.maximum(0, t - 0.09) * 14.0)
        )
        self.sounds["miss"] = _to_stereo_sound(miss, volume=0.72)

        # 9. Ice Freeze Chime
        dur = 0.70
        n = int(SAMPLE_RATE * dur)
        t = np.linspace(0.0, dur, n, endpoint=False)
        crystal = (
            np.sin(2 * np.pi * 1567.98 * t) * np.exp(-t * 5.0)
            + 0.7 * np.sin(2 * np.pi * 2093.0 * np.maximum(0, t - 0.06)) * np.exp(-t * 4.5)
            + 0.5 * np.sin(2 * np.pi * 2637.0 * np.maximum(0, t - 0.12)) * np.exp(-t * 4.0)
        )
        self.sounds["freeze"] = _to_stereo_sound(crystal, volume=0.62)

        # 10. Subtle Seamless Dojo Ambient Soundscape (8-second loop)
        dur = 8.0
        n = int(SAMPLE_RATE * dur)
        t = np.linspace(0.0, dur, n, endpoint=False)
        # Cross-faded breeze + warm fifth drone (D3 + A3) + soft bamboo chime
        drone = (
            0.16 * np.sin(2 * np.pi * 146.83 * t) * (0.75 + 0.25 * np.sin(2 * np.pi * 0.25 * t))
            + 0.11 * np.sin(2 * np.pi * 220.00 * t) * (0.75 + 0.25 * np.cos(2 * np.pi * 0.25 * t))
            + 0.06 * np.sin(2 * np.pi * 293.66 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.125 * t))
        )
        breeze = _bandpass(rng.standard_normal(n), 180, 620) * 0.045 * (0.65 + 0.35 * np.sin(2 * np.pi * 0.25 * t))
        chime1 = 0.08 * np.sin(2 * np.pi * 880.0 * t) * np.exp(-((t - 2.1) % dur) * 3.5)
        chime2 = 0.07 * np.sin(2 * np.pi * 1174.66 * t) * np.exp(-((t - 5.4) % dur) * 3.8)
        amb = drone + breeze + chime1 + chime2
        # Smooth loop endpoints
        fade = int(SAMPLE_RATE * 0.15)
        env = np.ones(n)
        env[:fade] = np.linspace(0.0, 1.0, fade)
        env[-fade:] = np.linspace(1.0, 0.0, fade)
        self.sounds["ambient"] = _to_stereo_sound(amb * env, volume=0.22)

    def start_ambient(self) -> None:
        if not self.enabled or self.muted:
            return
        amb = self.sounds.get("ambient")
        if isinstance(amb, pygame.mixer.Sound):
            if self._ambient_channel is None or not self._ambient_channel.get_busy():
                self._ambient_channel = amb.play(loops=-1)

    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        if self.enabled:
            if self.muted and self._ambient_channel is not None:
                self._ambient_channel.stop()
            elif not self.muted:
                self.start_ambient()
        return self.muted

    def play_whoosh(self, speed_px: float, now: float) -> None:
        if not self.enabled or self.muted or (now - self._last_whoosh_time) < 0.14:
            return
        self._last_whoosh_time = now
        bank = self.sounds.get("whoosh")
        if isinstance(bank, list) and bank:
            idx = 0 if speed_px < 28 else (1 if speed_px < 48 else 2)
            bank[idx].play()

    def play_slice(self) -> None:
        if not self.enabled or self.muted:
            return
        bank = self.sounds.get("slice")
        if isinstance(bank, list) and bank:
            idx = np.random.randint(0, len(bank))
            bank[idx].play()

    def play_combo(self, combo_count: int) -> None:
        if not self.enabled or self.muted:
            return
        bank = self.sounds.get("combo")
        if isinstance(bank, list) and bank:
            idx = min(len(bank) - 1, max(0, combo_count - 2))
            bank[idx].play()

    def play_event(self, name: str) -> None:
        if not self.enabled or self.muted:
            return
        snd = self.sounds.get(name)
        if isinstance(snd, pygame.mixer.Sound):
            snd.play()
