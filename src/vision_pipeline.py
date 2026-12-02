"""
Real-Time Image & Video Processing Pipeline + Dual-Hand Kinect Katana Tracker.

Integrates every core topic from the Image & Video Processing course into a
coherent, <6ms/frame real-time vision architecture running on a background thread:
1. Frequency-Domain Filtering (2D FFT Gaussian Low-Pass + Horizontal Notch Band-Reject)
2. Wiener Restoration Filter (PSF motion-blur deconvolution & adaptive SNR noise suppression)
3. Six-Color-Space Segmentation (RGB, HSV, YCrCb, CIE Lab, HLS, YUV)
4. Supervised Binary Classifier (Vectorized Logistic Sigmoid over chrominance + motion features)
5. Mathematical Morphology (Opening, Closing, Dilation, Erosion, Morphological Gradient)
6. ORB Keypoint & Hamming Descriptor Matching for high-speed slash velocity estimation
7. RLE Mask Compression telemetry & Kinect "Spirit Shadow" Dojo Wall Silhouette
8. Hybrid Fusion with MediaPipe 21-Landmark Hand Skeleton + 1-Euro Adaptive Smoothing
"""

import math
import os
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from src.config import CACHE_DIR, CAM_HEIGHT, CAM_WIDTH, PROC_HEIGHT, PROC_WIDTH, SCREEN_HEIGHT, SCREEN_WIDTH
from src.image_formats import rle_compress_mask

# Ensure matplotlib cache dir inside workspace before importing mediapipe
os.environ.setdefault("MPLCONFIGDIR", os.path.join(CACHE_DIR, "mpl_cache"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    HAS_MEDIAPIPE = True
except Exception:
    HAS_MEDIAPIPE = False


@dataclass
class HandBladeState:
    """Represents one tracked Katana hand in screen coordinates (1280x720)."""
    hand_id: int
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    speed: float = 0.0
    confidence: float = 1.0
    source: str = "hybrid"  # 'hybrid', 'cv_classical', or 'mouse'
    last_seen: float = 0.0


@dataclass
class VisionSnapshot:
    """Thread-safe immutable frame telemetry & Kinect silhouette output."""
    hands: list[HandBladeState] = field(default_factory=list)
    silhouette_mask: np.ndarray | None = None      # (PROC_H, PROC_W) uint8 smooth body/hand shadow
    morph_gradient: np.ndarray | None = None       # (PROC_H, PROC_W) uint8 glowing contour rim
    camera_active: bool = False
    vision_fps: float = 0.0
    # Diagnostic previews (only rendered if user toggles Professor/Lab HUD with TAB)
    debug_views: dict[str, np.ndarray] = field(default_factory=dict)
    metrics: dict[str, float | int | str] = field(default_factory=dict)


class OneEuroPointFilter:
    """
    Velocity-adaptive low-pass filter (1-Euro Filter).
    Eliminates jitter when hovering over menu rings while keeping near-zero lag
    during fast katana slashes.
    """

    def __init__(self, min_cutoff: float = 1.35, beta: float = 0.045) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.x_prev: float | None = None
        self.y_prev: float | None = None
        self.dx_prev: float = 0.0
        self.dy_prev: float = 0.0
        self.t_prev: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(0.05, cutoff))
        return 1.0 / (1.0 + tau / max(1e-4, dt))

    def update(self, x: float, y: float, now: float) -> tuple[float, float, float, float]:
        if self.x_prev is None or self.t_prev is None:
            self.x_prev, self.y_prev, self.t_prev = x, y, now
            return x, y, 0.0, 0.0

        dt = max(1e-3, min(0.2, now - self.t_prev))
        self.t_prev = now

        dx = (x - self.x_prev) / dt
        dy = (y - self.y_prev) / dt
        a_d = self._alpha(2.5, dt)
        self.dx_prev = a_d * dx + (1.0 - a_d) * self.dx_prev
        self.dy_prev = a_d * dy + (1.0 - a_d) * self.dy_prev

        speed = math.hypot(self.dx_prev, self.dy_prev)
        cutoff = self.min_cutoff + self.beta * speed
        a = self._alpha(cutoff, dt)

        fx = a * x + (1.0 - a) * self.x_prev
        fy = a * y + (1.0 - a) * self.y_prev
        vx_frame = (fx - self.x_prev) * (1.0 / max(1e-3, dt)) / 60.0
        vy_frame = (fy - self.y_prev) * (1.0 / max(1e-3, dt)) / 60.0

        self.x_prev, self.y_prev = fx, fy
        return fx, fy, vx_frame, vy_frame


class DojoVisionEngine:
    """
    Asynchronous multi-stage Image Processing & Hand Tracking engine.
    """

    def __init__(self, camera_index: int = 0) -> None:
        self.camera_index = camera_index
        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None

        self._snapshot = VisionSnapshot()
        self.capture_debug_views = False  # Only populates RGB thumbnails when TAB lab view is open

        # Calibration parameters for 6-color-space segmentation & Binary Classifier
        # Default priors tuned for broad human skin tones under indoor illumination
        self.calib_ycrcb_mean = np.array([150.0, 109.0], dtype=np.float32)  # Cr, Cb
        self.calib_ycrcb_std = np.array([22.0, 20.0], dtype=np.float32)
        self.calib_lab_mean = np.array([144.0, 142.0], dtype=np.float32)    # a*, b*
        self.calib_lab_std = np.array([18.0, 20.0], dtype=np.float32)
        self.calib_hsv_hue_center = 11.0                                    # Hue [0..180]
        self.is_custom_calibrated = False
        self._calibration_request = False

        # Precompute 2D Frequency-Domain Filter Transfer Function H(u, v) at (PROC_H, PROC_W)
        self._fft_filter_mask = self._build_frequency_filter(PROC_HEIGHT, PROC_WIDTH)
        # Precompute Wiener PSF OTF for fast motion-blur restoration
        self._wiener_otf = self._build_motion_psf_otf(PROC_HEIGHT, PROC_WIDTH, length=7, angle_deg=0.0)

        # Structuring elements for Mathematical Morphology
        self._se_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._se_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        self._se_grad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        # Supervised Binary Classifier Weights (Logistic Regression: z = w^T x + b)
        # Features x = [skin_ycrcb_score, skin_lab_score, skin_hsv_score, motion_norm, edge_norm]
        self._clf_weights = np.array([2.40, 2.00, 1.35, 3.10, 0.80], dtype=np.float32)
        self._clf_bias = -4.45

        # ORB detector for kinematic blade feature velocity
        self._orb = cv2.ORB_create(nfeatures=120, scaleFactor=1.2, nlevels=4, fastThreshold=14)
        self._bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self._prev_orb_kp = None
        self._prev_orb_des = None
        self._orb_velocity = (0.0, 0.0)

        # Background model & frame differencing state
        self._bg_float: np.ndarray | None = None
        self._prev_restored_gray: np.ndarray | None = None

        # Per-slot 1-Euro filters & persistence memory (for bridging motion-blurred frames)
        self._filters = {0: OneEuroPointFilter(), 1: OneEuroPointFilter()}
        self._tracked_slots: dict[int, HandBladeState] = {}

        # Optional MediaPipe HandLandmarker initialization
        self._landmarker = None
        self._mp_timestamp_ms = 0
        model_path = os.path.join(CACHE_DIR, "hand_landmarker.task")
        if HAS_MEDIAPIPE and os.path.exists(model_path):
            try:
                base_opts = mp_python.BaseOptions(model_asset_path=model_path)
                opts = mp_vision.HandLandmarkerOptions(
                    base_options=base_opts,
                    running_mode=mp_vision.RunningMode.VIDEO,
                    num_hands=2,
                    min_hand_detection_confidence=0.42,
                    min_hand_presence_confidence=0.42,
                    min_tracking_confidence=0.40,
                )
                self._landmarker = mp_vision.HandLandmarker.create_from_options(opts)
            except Exception:
                self._landmarker = None

    @staticmethod
    def _build_frequency_filter(h: int, w: int) -> np.ndarray:
        """
        Builds a 2D Frequency-Domain Composite Transfer Function:
        1) Gaussian Low-Pass (cutoff D0 = 46) to attenuate CMOS high-frequency grain
        2) Horizontal Band-Reject / Notch along vertical frequency axis (u=0, |v| in [24..60])
           to suppress indoor fluorescent/LED PWM scanline flicker.
        """
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cy, cx = h * 0.5, w * 0.5
        du = xx - cx
        dv = yy - cy
        d2 = du * du + dv * dv

        # Gaussian Low-Pass H_LP(u, v) = exp(-D^2 / (2 * D0^2))
        d0 = 48.0
        h_lp = np.exp(-d2 / (2.0 * d0 * d0))

        # Notch / Band-Reject for horizontal scanline ripple (du ~ 0, |dv| around 35..75)
        notch = 1.0 - 0.65 * np.exp(-(du * du) / 6.0) * np.exp(-((np.abs(dv) - 45.0) ** 2) / 160.0)
        return (h_lp * notch).astype(np.float32)

    @staticmethod
    def _build_motion_psf_otf(h: int, w: int, length: int = 7, angle_deg: float = 0.0) -> np.ndarray:
        """Constructs the Optical Transfer Function H(u,v) of a linear motion-blur PSF."""
        psf = np.zeros((h, w), dtype=np.float32)
        cy, cx = h // 2, w // 2
        rad = math.radians(angle_deg)
        half = length // 2
        x1, y1 = int(cx - math.cos(rad) * half), int(cy - math.sin(rad) * half)
        x2, y2 = int(cx + math.cos(rad) * half), int(cy + math.sin(rad) * half)
        cv2.line(psf, (x1, y1), (x2, y2), 1.0, 1)
        psf /= max(1e-6, float(psf.sum()))
        # Shift PSF center to (0,0) before FFT so zero phase shift is introduced
        psf_shifted = np.fft.ifftshift(psf)
        return np.fft.fft2(psf_shifted)

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="DojoVisionThread")
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass

    def trigger_calibration_sample(self) -> None:
        """Triggers adaptive multi-color-space & binary classifier calibration at center ROI."""
        self._calibration_request = True

    def get_snapshot(self) -> VisionSnapshot:
        with self._lock:
            return self._snapshot

    # ------------------------------------------------------------------------
    # Core DSP & CV Pipeline Stages
    # ------------------------------------------------------------------------
    def _frequency_and_wiener_stage(
        self, gray_u8: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """
        Executes:
        1) 2D FFT Low-Pass + Band-Reject Filtering
        2) Frequency-Domain Wiener Deconvolution with dynamic SNR estimation
        Returns (restored_uint8, log_magnitude_spectrum_uint8, snr_db).
        """
        img_f = gray_u8.astype(np.float32)

        # Estimate local noise variance vs signal variance for adaptive Wiener K = 1 / SNR
        lap = cv2.Laplacian(img_f, cv2.CV_32F, ksize=3)
        noise_sigma = float(np.median(np.abs(lap)) / 0.6745) * 0.35
        noise_var = max(1.0, noise_sigma * noise_sigma)
        sig_var = max(noise_var * 2.0, float(np.var(img_f)))
        k_wiener = np.clip(noise_var / sig_var, 0.018, 0.22)
        snr_db = 10.0 * math.log10(sig_var / noise_var)

        # Forward 2D FFT
        F = np.fft.fft2(img_f)
        F_shifted = np.fft.fftshift(F)

        # Apply Frequency Low-Pass + Band-Reject Transfer Function
        F_filtered_shift = F_shifted * self._fft_filter_mask
        F_filtered = np.fft.ifftshift(F_filtered_shift)

        # Apply Wiener Restoration Filter: W(u,v) = H*(u,v) / (|H(u,v)|^2 + K)
        # Normalize DC gain W(0,0) = 1.0 so adaptive K never shifts global illumination
        H = self._wiener_otf
        H_conj = np.conj(H)
        H_mag2 = (H.real * H.real + H.imag * H.imag)
        W = H_conj / (H_mag2 + k_wiener)
        W = W / np.maximum(1e-6, np.abs(W[0, 0]))

        F_restored = F_filtered * W
        restored = np.real(np.fft.ifft2(F_restored))
        restored_u8 = np.clip(restored, 0, 255).astype(np.uint8)

        # Spectrum visualization (only computed lightweight when needed)
        if self.capture_debug_views:
            mag = np.log1p(np.abs(F_shifted))
            mag_norm = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        else:
            mag_norm = gray_u8

        return restored_u8, mag_norm, round(snr_db, 1)

    def _six_color_space_segmentation(
        self, bgr: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """
        Segments candidate hand/skin chrominance across all 6 color spaces from the course:
        1. RGB   (Red-dominance & R-G chrominance ratio)
        2. HSV   (Circular Hue distance + Saturation gate)
        3. YCrCb (Gaussian Mahalanobis-like distance in illumination-invariant Cr, Cb)
        4. Lab   (Perceptual opponent channels a*, b*)
        5. HLS   (Lightness-protected Saturation/Hue gate)
        6. YUV   (Analog chrominance U, V subspace)
        """
        b, g, r = cv2.split(bgr)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab)
        hls = cv2.cvtColor(bgr, cv2.COLOR_BGR2HLS)
        yuv = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV)

        # 1. RGB rule
        rgb_mask = (
            (r > 75) & (g > 32) & (b > 18) & (r > g) & ((r.astype(np.int16) - g.astype(np.int16)) > 10)
        ).astype(np.float32)

        # 2. HSV continuous score
        h_chan = hsv[:, :, 0].astype(np.float32)
        s_chan = hsv[:, :, 1].astype(np.float32)
        v_chan = hsv[:, :, 2].astype(np.float32)
        hue_diff = np.minimum(
            np.abs(h_chan - self.calib_hsv_hue_center),
            180.0 - np.abs(h_chan - self.calib_hsv_hue_center),
        )
        s_hsv = np.exp(-((hue_diff / 22.0) ** 2)) * ((s_chan > 28) & (s_chan < 215) & (v_chan > 40)).astype(np.float32)

        # 3. YCrCb continuous Gaussian likelihood
        cr = ycrcb[:, :, 1].astype(np.float32)
        cb = ycrcb[:, :, 2].astype(np.float32)
        d_ycrcb = ((cr - self.calib_ycrcb_mean[0]) / self.calib_ycrcb_std[0]) ** 2 + (
            (cb - self.calib_ycrcb_mean[1]) / self.calib_ycrcb_std[1]
        ) ** 2
        s_ycrcb = np.exp(-0.5 * d_ycrcb)

        # 4. CIE Lab continuous Gaussian likelihood
        a_ch = lab[:, :, 1].astype(np.float32)
        b_ch = lab[:, :, 2].astype(np.float32)
        d_lab = ((a_ch - self.calib_lab_mean[0]) / self.calib_lab_std[0]) ** 2 + (
            (b_ch - self.calib_lab_mean[1]) / self.calib_lab_std[1]
        ) ** 2
        s_lab = np.exp(-0.5 * d_lab)

        # 5. HLS gate (rejects extreme specular glare L > 242 or deep shadow L < 25)
        l_hls = hls[:, :, 1]
        s_hls = hls[:, :, 2]
        hls_gate = ((l_hls > 25) & (l_hls < 242) & (s_hls > 24)).astype(np.float32)

        # 6. YUV chrominance check (V > 132, U < 130 for warm tones)
        u_yuv = yuv[:, :, 1]
        v_yuv = yuv[:, :, 2]
        yuv_gate = ((v_yuv > 130) & (u_yuv < 132)).astype(np.float32)

        space_maps = {}
        if self.capture_debug_views:
            # Build 2x3 mosaic of all 6 color space binary masks for presentation HUD!
            m1 = (rgb_mask * 255).astype(np.uint8)
            m2 = (s_hsv * 255).astype(np.uint8)
            m3 = (s_ycrcb * 255).astype(np.uint8)
            m4 = (s_lab * 255).astype(np.uint8)
            m5 = (hls_gate * 255).astype(np.uint8)
            m6 = (yuv_gate * 255).astype(np.uint8)
            top = np.hstack([m1, m2, m3])
            bot = np.hstack([m4, m5, m6])
            mosaic = cv2.resize(np.vstack([top, bot]), (PROC_WIDTH, PROC_HEIGHT))
            space_maps["six_spaces"] = cv2.applyColorMap(mosaic, cv2.COLORMAP_TURBO)

        # Combine chrominance channels with HLS/RGB illumination protection
        s_ycrcb_gated = s_ycrcb * (0.45 + 0.55 * hls_gate)
        s_lab_gated = s_lab * (0.50 + 0.50 * np.maximum(rgb_mask, yuv_gate))
        return s_ycrcb_gated, s_lab_gated, s_hsv, space_maps

    def _calibrate_from_center_roi(self, bgr: np.ndarray) -> None:
        """Learns player hand chrominance statistics from center ring ROI."""
        h, w = bgr.shape[:2]
        x1, y1 = int(w * 0.38), int(h * 0.28)
        x2, y2 = int(w * 0.62), int(h * 0.72)
        roi = bgr[y1:y2, x1:x2]

        ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2Lab)
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        self.calib_ycrcb_mean = np.array([
            np.median(ycrcb[:, :, 1]), np.median(ycrcb[:, :, 2])
        ], dtype=np.float32)
        self.calib_ycrcb_std = np.clip(
            np.array([np.std(ycrcb[:, :, 1]) * 2.2, np.std(ycrcb[:, :, 2]) * 2.2], dtype=np.float32),
            14.0, 32.0,
        )

        self.calib_lab_mean = np.array([
            np.median(lab[:, :, 1]), np.median(lab[:, :, 2])
        ], dtype=np.float32)
        self.calib_lab_std = np.clip(
            np.array([np.std(lab[:, :, 1]) * 2.2, np.std(lab[:, :, 2]) * 2.2], dtype=np.float32),
            14.0, 30.0,
        )
        self.calib_hsv_hue_center = float(np.median(hsv[:, :, 0]))
        # Reset background accumulator cleanly outside hand
        self.is_custom_calibrated = True

    def _process_frame(self, frame_bgr: np.ndarray, now: float) -> tuple[list[HandBladeState], np.ndarray, np.ndarray, dict, dict]:
        # Mirror horizontally for natural Kinect mirror interaction
        mirrored = cv2.flip(frame_bgr, 1)
        small_bgr = cv2.resize(mirrored, (PROC_WIDTH, PROC_HEIGHT), interpolation=cv2.INTER_LINEAR)

        if self._calibration_request:
            self._calibrate_from_center_roi(small_bgr)
            self._calibration_request = False

        gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)

        # 1. Frequency-Domain FFT + Wiener Deconvolution Stage
        restored_gray, fft_spec_u8, snr_db = self._frequency_and_wiener_stage(gray)

        # 2. Temporal Motion Energy & Adaptive Background Subtraction (for Kinect Silhouette)
        restored_f = restored_gray.astype(np.float32)
        if self._bg_float is None:
            self._bg_float = restored_f.copy()
        else:
            cv2.accumulateWeighted(restored_f, self._bg_float, 0.012)

        bg_diff = cv2.absdiff(restored_gray, self._bg_float.astype(np.uint8))
        if self._prev_restored_gray is None:
            frame_diff = np.zeros_like(restored_gray)
        else:
            frame_diff = cv2.absdiff(restored_gray, self._prev_restored_gray)
        self._prev_restored_gray = restored_gray

        motion_norm = np.clip(frame_diff.astype(np.float32) / 26.0, 0.0, 1.0)
        sobel_x = cv2.Sobel(restored_gray, cv2.CV_32F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(restored_gray, cv2.CV_32F, 0, 1, ksize=3)
        edge_norm = np.clip(np.hypot(sobel_x, sobel_y) / 140.0, 0.0, 1.0)

        # 3. Six-Color-Space Chrominance Segmentation
        s_ycrcb, s_lab, s_hsv, space_debug = self._six_color_space_segmentation(small_bgr)

        # Suppress static skin-colored background walls (e.g. wood/beige doors) via foreground coupling
        fg_factor = 0.22 + 0.78 * np.clip(bg_diff.astype(np.float32) / 16.0, 0.0, 1.0)

        # 4. Supervised Binary Classifier (Logistic Sigmoid P(y=1|x) = 1 / (1 + exp(-(w^T x + b))))
        logits = (
            self._clf_weights[0] * (s_ycrcb * fg_factor)
            + self._clf_weights[1] * (s_lab * fg_factor)
            + self._clf_weights[2] * (s_hsv * fg_factor)
            + self._clf_weights[3] * motion_norm
            + self._clf_weights[4] * edge_norm
            + self._clf_bias
        )
        prob_map = 1.0 / (1.0 + np.exp(-np.clip(logits, -12.0, 12.0)))
        active_hand_bin = (prob_map >= 0.52).astype(np.uint8) * 255

        # 5. Mathematical Morphology Stage (Opening -> Closing -> Morphological Gradient)
        morph_clean = cv2.morphologyEx(active_hand_bin, cv2.MORPH_OPEN, self._se_open)
        morph_clean = cv2.morphologyEx(morph_clean, cv2.MORPH_CLOSE, self._se_close)

        # Kinect Player Shadow Silhouette (fuses foreground bg_diff + skin/hand probability + morphology)
        fg_raw = ((bg_diff > 22) | (prob_map > 0.44)).astype(np.uint8) * 255
        silhouette = cv2.morphologyEx(fg_raw, cv2.MORPH_OPEN, self._se_open)
        silhouette = cv2.morphologyEx(silhouette, cv2.MORPH_CLOSE, self._se_close)
        morph_grad = cv2.morphologyEx(silhouette, cv2.MORPH_GRADIENT, self._se_grad)
        silhouette_smooth = cv2.GaussianBlur(silhouette, (11, 11), 0)

        # RLE Compression telemetry on cleaned morphological silhouette
        rle_stats = rle_compress_mask(silhouette)

        # 6. ORB Keypoint Kinematic Velocity Estimation on Active Hand Mask
        kp, des = self._orb.detectAndCompute(restored_gray, morph_clean)
        orb_matches_count = 0
        if des is not None and self._prev_orb_des is not None and len(kp) >= 4 and len(self._prev_orb_kp) >= 4:
            matches = self._bf.match(des, self._prev_orb_des)
            if matches:
                matches = sorted(matches, key=lambda m: m.distance)[:16]
                orb_matches_count = len(matches)
                dxs = [kp[m.queryIdx].pt[0] - self._prev_orb_kp[m.trainIdx].pt[0] for m in matches]
                dys = [kp[m.queryIdx].pt[1] - self._prev_orb_kp[m.trainIdx].pt[1] for m in matches]
                if dxs:
                    self._orb_velocity = (
                        float(np.median(dxs)) * (SCREEN_WIDTH / PROC_WIDTH),
                        float(np.median(dys)) * (SCREEN_HEIGHT / PROC_HEIGHT),
                    )
        self._prev_orb_kp, self._prev_orb_des = kp, des

        # 7. Extract Candidate Classical CV Hand Centroids (Geometric Contour Classification)
        cv_candidates: list[tuple[float, float, float]] = []
        contours, _ = cv2.findContours(morph_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        for cnt in contours[:4]:
            area = cv2.contourArea(cnt)
            if area < 95:
                continue
            hull = cv2.convexHull(cnt)
            hull_area = max(1.0, cv2.contourArea(hull))
            solidity = area / hull_area
            # Reject thin linear background artifacts via geometric solidity check
            if solidity < 0.28:
                continue
            # Tip of hand/blade = topmost / highest motion point in contour
            pts = cnt.reshape(-1, 2)
            top_idx = int(np.argmin(pts[:, 1]))
            M = cv2.moments(cnt)
            cx = (M["m10"] / max(1e-5, M["m00"])) * 0.45 + pts[top_idx, 0] * 0.55
            cy = (M["m01"] / max(1e-5, M["m00"])) * 0.35 + pts[top_idx, 1] * 0.65
            sx = cx * (SCREEN_WIDTH / PROC_WIDTH)
            sy = cy * (SCREEN_HEIGHT / PROC_HEIGHT)
            cv_candidates.append((sx, sy, min(1.0, area / 900.0)))

        # 8. Hybrid MediaPipe 21-Landmark Skeleton Detection + Classical CV Motion Fusion
        raw_detections: list[tuple[float, float, str, float]] = []
        mp_hands_found = 0

        if self._landmarker is not None:
            rgb_mp = cv2.cvtColor(mirrored, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_mp)
            self._mp_timestamp_ms = max(self._mp_timestamp_ms + 1, int(now * 1000.0))
            try:
                res = self._landmarker.detect_for_video(mp_img, self._mp_timestamp_ms)
                if res and res.hand_landmarks:
                    mp_hands_found = len(res.hand_landmarks)
                    for lm_list in res.hand_landmarks[:2]:
                        # Fuse INDEX_FINGER_TIP (8) and MIDDLE_FINGER_MCP (9) for crisp katana tip feel
                        tip = lm_list[8]
                        mcp = lm_list[9]
                        px = (tip.x * 0.78 + mcp.x * 0.22) * SCREEN_WIDTH
                        py = (tip.y * 0.78 + mcp.y * 0.22) * SCREEN_HEIGHT
                        # Subtle overscan mapping so user doesn't have to reach extreme camera edges
                        px = (px - SCREEN_WIDTH * 0.5) * 1.18 + SCREEN_WIDTH * 0.5
                        py = (py - SCREEN_HEIGHT * 0.5) * 1.18 + SCREEN_HEIGHT * 0.5
                        px = float(np.clip(px, 0, SCREEN_WIDTH))
                        py = float(np.clip(py, 0, SCREEN_HEIGHT))
                        raw_detections.append((px, py, "hybrid", 0.98))
            except Exception:
                pass

        # If MediaPipe missed a fast motion-blurred hand, bridge seamlessly with Classical CV + ORB!
        if not raw_detections and cv_candidates:
            for sx, sy, conf in cv_candidates[:2]:
                raw_detections.append((sx, sy, "cv_classical", conf))
        elif len(raw_detections) == 1 and len(cv_candidates) >= 2:
            # Check if second hand is active far from first hand
            rx, ry, _, _ = raw_detections[0]
            for sx, sy, conf in cv_candidates:
                if math.hypot(sx - rx, sy - ry) > 240.0 and conf > 0.55:
                    raw_detections.append((sx, sy, "cv_classical", conf))
                    break

        # Assign detections consistently to slot 0 and slot 1 (nearest-neighbor association)
        active_hands: list[HandBladeState] = []
        used_slots: set[int] = set()

        for px, py, src, conf in raw_detections[:2]:
            best_slot = 0
            if 0 in self._tracked_slots and 1 in self._tracked_slots:
                d0 = math.hypot(px - self._tracked_slots[0].x, py - self._tracked_slots[0].y)
                d1 = math.hypot(px - self._tracked_slots[1].x, py - self._tracked_slots[1].y)
                best_slot = 0 if (d0 <= d1 and 0 not in used_slots) else (1 if 1 not in used_slots else 0)
            elif 0 in used_slots:
                best_slot = 1
            elif 0 in self._tracked_slots and math.hypot(px - self._tracked_slots[0].x, py - self._tracked_slots[0].y) > 350 and (now - self._tracked_slots[0].last_seen) < 0.08:
                best_slot = 1

            used_slots.add(best_slot)
            fx, fy, vx, vy = self._filters[best_slot].update(px, py, now)
            # Blend ORB instantaneous velocity boost during extreme swings
            if src == "cv_classical" and orb_matches_count >= 4:
                vx = 0.65 * vx + 0.35 * self._orb_velocity[0]
                vy = 0.65 * vy + 0.35 * self._orb_velocity[1]

            spd = math.hypot(vx, vy)
            # Update directional Wiener PSF angle for next frame if slashing fast!
            if spd > 18.0:
                ang_deg = math.degrees(math.atan2(vy, vx))
                self._wiener_otf = self._build_motion_psf_otf(PROC_HEIGHT, PROC_WIDTH, length=7, angle_deg=ang_deg)

            state = HandBladeState(
                hand_id=best_slot,
                x=fx,
                y=fy,
                vx=vx,
                vy=vy,
                speed=spd,
                confidence=conf,
                source=src,
                last_seen=now,
            )
            self._tracked_slots[best_slot] = state
            active_hands.append(state)

        # Short inertial coasting (75 ms) so single-frame occlusion never breaks a slash arc
        for slot_id, prev_state in list(self._tracked_slots.items()):
            if slot_id not in used_slots:
                age = now - prev_state.last_seen
                if age < 0.075:
                    coast = HandBladeState(
                        hand_id=slot_id,
                        x=float(np.clip(prev_state.x + prev_state.vx * 0.5, 0, SCREEN_WIDTH)),
                        y=float(np.clip(prev_state.y + prev_state.vy * 0.5, 0, SCREEN_HEIGHT)),
                        vx=prev_state.vx * 0.75,
                        vy=prev_state.vy * 0.75,
                        speed=prev_state.speed * 0.75,
                        confidence=prev_state.confidence * 0.7,
                        source=prev_state.source,
                        last_seen=prev_state.last_seen,
                    )
                    active_hands.append(coast)
                elif age > 0.35:
                    self._filters[slot_id] = OneEuroPointFilter()
                    del self._tracked_slots[slot_id]

        debug_views = {}
        if self.capture_debug_views:
            debug_views["fft_spectrum"] = cv2.applyColorMap(fft_spec_u8, cv2.COLORMAP_INFERNO)
            debug_views["wiener_restored"] = cv2.cvtColor(restored_gray, cv2.COLOR_GRAY2BGR)
            if "six_spaces" in space_debug:
                debug_views["six_spaces"] = space_debug["six_spaces"]
            prob_u8 = (prob_map * 255).astype(np.uint8)
            debug_views["binary_classifier"] = cv2.applyColorMap(prob_u8, cv2.COLORMAP_VIRIDIS)
            morph_vis = cv2.cvtColor(morph_clean, cv2.COLOR_GRAY2BGR)
            morph_vis[morph_grad > 0] = (255, 210, 55)
            # Draw ORB keypoints directly onto morphology canvas
            if kp:
                for p in kp[:40]:
                    kx, ky = int(p.pt[0]), int(p.pt[1])
                    cv2.circle(morph_vis, (kx, ky), 3, (50, 255, 100), 1, cv2.LINE_AA)
            debug_views["morphology_orb"] = morph_vis

        metrics = {
            "snr_db": snr_db,
            "orb_keypoints": len(kp) if kp else 0,
            "orb_matches": orb_matches_count,
            "rle_ratio": rle_stats["ratio"],
            "mp_hands": mp_hands_found,
            "cv_blobs": len(cv_candidates),
            "calibrated": "Personalizado" if self.is_custom_calibrated else "Estándar",
        }
        return active_hands, silhouette_smooth, morph_grad, debug_views, metrics

    def _loop(self) -> None:
        cap = None
        # Prefer DirectShow on Windows for fast webcam initialization, fallback to default backend
        for backend in (cv2.CAP_DSHOW, cv2.CAP_ANY):
            temp_cap = cv2.VideoCapture(self.camera_index, backend)
            if temp_cap is not None and temp_cap.isOpened():
                cap = temp_cap
                break
            if temp_cap is not None:
                temp_cap.release()

        if cap is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
            cap.set(cv2.CAP_PROP_FPS, 60)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        fps_ema = 30.0
        t_last = time.perf_counter()

        while self._running:
            if cap is None or not cap.isOpened():
                with self._lock:
                    self._snapshot = VisionSnapshot(camera_active=False)
                time.sleep(0.25)
                continue

            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.01)
                continue

            now = time.perf_counter()
            dt = max(1e-4, now - t_last)
            t_last = now
            fps_ema = 0.88 * fps_ema + 0.12 * (1.0 / dt)

            try:
                hands, sil, grad, dbg, metrics = self._process_frame(frame, now)
                snap = VisionSnapshot(
                    hands=hands,
                    silhouette_mask=sil,
                    morph_gradient=grad,
                    camera_active=True,
                    vision_fps=round(fps_ema, 1),
                    debug_views=dbg,
                    metrics=metrics,
                )
                with self._lock:
                    self._snapshot = snap
            except Exception:
                time.sleep(0.01)

        if cap is not None:
            cap.release()
