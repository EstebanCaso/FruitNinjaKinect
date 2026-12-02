"""
Low-level Bitmap (BMP), Portable Network Graphics (PNG), Image Compression
(RLE + 8x8 DCT Quantization + Deflate), and ORB Panorama Stitching module.

Directly implements the course topics:
- Formatos de imagen y mapas de bits (BMP & PNG binary structure)
- Compresión sin pérdida (RLE, Deflate/PNG) y con pérdida (DCT 8x8)
- Detección de características (ORB) y Unión de imágenes (Image Stitching)
"""

import os
import struct
import zlib
import cv2
import numpy as np
from scipy.fftpack import dct, idct


# ============================================================================
# 1. NATIVE BITMAP (.BMP) ENCODER / DECODER (24-bit & 32-bit DIB Header)
# ============================================================================
def save_bmp_manual(filepath: str, image_bgr_or_bgra: np.ndarray) -> dict:
    """
    Writes a valid Windows BITMAPFILEHEADER (14 bytes) + BITMAPINFOHEADER (40 bytes)
    plus bottom-up padded pixel rows directly at byte level.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    h, w = image_bgr_or_bgra.shape[:2]
    channels = image_bgr_or_bgra.shape[2] if image_bgr_or_bgra.ndim == 3 else 1

    if channels == 4:
        bpp = 32
        row_bytes = w * 4
        pad_len = 0
        flipped = np.flipud(image_bgr_or_bgra).astype(np.uint8)
        pixel_bytes = flipped.tobytes()
    else:
        bpp = 24
        if channels == 1:
            img24 = cv2.cvtColor(image_bgr_or_bgra, cv2.COLOR_GRAY2BGR)
        else:
            img24 = image_bgr_or_bgra[:, :, :3]
        row_bytes = w * 3
        pad_len = (4 - (row_bytes % 4)) % 4
        flipped = np.flipud(img24).astype(np.uint8)
        if pad_len > 0:
            padding = np.zeros((h, pad_len), dtype=np.uint8)
            rows = np.hstack([flipped.reshape(h, -1), padding])
            pixel_bytes = rows.tobytes()
        else:
            pixel_bytes = flipped.tobytes()

    data_offset = 14 + 40
    file_size = data_offset + len(pixel_bytes)

    # BITMAPFILEHEADER: 'BM', file_size, reserved1, reserved2, offset
    bmp_file_header = struct.pack("<2sIHHI", b"BM", file_size, 0, 0, data_offset)

    # BITMAPINFOHEADER: header_size=40, width, height, planes=1, bpp,
    # compression=0 (BI_RGB), img_size, x_ppm=2835, y_ppm=2835, clr_used=0, clr_imp=0
    bmp_info_header = struct.pack(
        "<IiiHHIIiiII",
        40,
        w,
        h,
        1,
        bpp,
        0,
        len(pixel_bytes),
        2835,
        2835,
        0,
        0,
    )

    with open(filepath, "wb") as f:
        f.write(bmp_file_header)
        f.write(bmp_info_header)
        f.write(pixel_bytes)

    return {
        "format": "BMP",
        "width": w,
        "height": h,
        "bpp": bpp,
        "raw_bytes": len(pixel_bytes),
        "file_bytes": file_size,
    }


# ============================================================================
# 2. NATIVE PNG (.PNG) CHUNK ENCODER (Signature + IHDR + Sub Filter + IDAT + IEND)
# ============================================================================
def _make_png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type)
    crc = zlib.crc32(data, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def save_png_manual(filepath: str, image_rgba_or_rgb: np.ndarray) -> dict:
    """
    Encodes an RGB or RGBA NumPy image into a compliant PNG file from scratch:
    - 8-byte PNG Magic Signature
    - IHDR chunk (width, height, bit_depth=8, color_type=2 or 6)
    - Scanline Sub-filtering (Filter Type 1) for improved Deflate entropy coding
    - IDAT chunk (zlib/LZ77 + Huffman compression)
    - IEND chunk
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    h, w = image_rgba_or_rgb.shape[:2]
    channels = image_rgba_or_rgb.shape[2]
    color_type = 6 if channels == 4 else 2  # 6 = Truecolor with Alpha, 2 = Truecolor

    raw_bytes = w * h * channels
    img = image_rgba_or_rgb.astype(np.int16)

    # Apply PNG Filter Type 1 (Sub: Recon(x) = Raw(x) - Raw(x - bpp))
    filtered_rows = bytearray()
    for y in range(h):
        row = img[y]  # shape (w, channels)
        sub = np.empty_like(row, dtype=np.uint8)
        sub[0] = row[0].astype(np.uint8)
        sub[1:] = ((row[1:] - row[:-1]) & 0xFF).astype(np.uint8)
        filtered_rows.append(1)  # Filter type 1 = Sub
        filtered_rows.extend(sub.tobytes())

    compressed_idat = zlib.compress(bytes(filtered_rows), level=6)

    png_signature = b"\x89PNG\r\n\x1a\n"
    ihdr_data = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    png_bytes = (
        png_signature
        + _make_png_chunk(b"IHDR", ihdr_data)
        + _make_png_chunk(b"IDAT", compressed_idat)
        + _make_png_chunk(b"IEND", b"")
    )

    with open(filepath, "wb") as f:
        f.write(png_bytes)

    ratio = raw_bytes / max(1, len(png_bytes))
    return {
        "format": "PNG",
        "width": w,
        "height": h,
        "channels": channels,
        "raw_bytes": raw_bytes,
        "file_bytes": len(png_bytes),
        "compression_ratio": round(ratio, 2),
    }


# ============================================================================
# 3. COMPRESSION BENCHMARK ENGINE (RLE Lossless + 8x8 Block DCT Lossy)
# ============================================================================
def rle_compress_mask(binary_mask: np.ndarray) -> dict:
    """
    Run-Length Encoding (RLE) on binary silhouette/segmentation masks.
    Used to measure compactness of Kinect player shadow masks.
    """
    flat = (binary_mask.ravel() > 0).astype(np.uint8)
    raw_size = flat.size
    if raw_size == 0:
        return {"raw_bytes": 0, "rle_bytes": 0, "ratio": 1.0}

    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    starts = np.concatenate(([0], changes))
    lengths = np.diff(np.concatenate((starts, [raw_size])))
    # Each run stored as (value_bit, uint16_length) -> 2 bytes per run
    rle_bytes = len(lengths) * 2
    return {
        "raw_bytes": raw_size,
        "rle_bytes": rle_bytes,
        "runs": int(len(lengths)),
        "ratio": round(raw_size / max(1, rle_bytes), 2),
    }


JPEG_LUMA_QUANT = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99],
], dtype=np.float32)


def dct_block_compress_preview(gray_img: np.ndarray, quality_scale: float = 1.5) -> tuple[np.ndarray, dict]:
    """
    Applies 2D Type-II Discrete Cosine Transform (8x8 blocks) + Quantization + IDCT.
    Demonstrates transform-domain lossy compression & sparsity (zeroed coefficients).
    """
    h, w = gray_img.shape[:2]
    h8, w8 = (h // 8) * 8, (w // 8) * 8
    cropped = gray_img[:h8, :w8].astype(np.float32) - 128.0
    q_mat = JPEG_LUMA_QUANT * quality_scale

    # Reshape into 8x8 blocks vectorized
    blocks = cropped.reshape(h8 // 8, 8, w8 // 8, 8).transpose(0, 2, 1, 3)
    # 2D DCT along last two axes
    dct_blocks = dct(dct(blocks, axis=-1, norm="ortho"), axis=-2, norm="ortho")
    quantized = np.round(dct_blocks / q_mat)

    nonzero = int(np.count_nonzero(quantized))
    total = quantized.size
    sparsity = 1.0 - (nonzero / max(1, total))

    dequant = quantized * q_mat
    rec_blocks = idct(idct(dequant, axis=-1, norm="ortho"), axis=-2, norm="ortho")
    reconstructed = rec_blocks.transpose(0, 2, 1, 3).reshape(h8, w8) + 128.0
    reconstructed = np.clip(reconstructed, 0, 255).astype(np.uint8)

    mse = float(np.mean((gray_img[:h8, :w8].astype(np.float32) - reconstructed.astype(np.float32)) ** 2))
    psnr = 10.0 * np.log10((255.0 ** 2) / max(1e-6, mse))

    return reconstructed, {
        "zero_coeffs_pct": round(sparsity * 100.0, 1),
        "est_ratio": round(total / max(1, nonzero), 2),
        "psnr_db": round(float(psnr), 1),
    }


# ============================================================================
# 4. ORB FEATURE DETECTION & IMAGE STITCHING (DOJO PANORAMA BUILDER)
# ============================================================================
def stitch_dojo_panels_orb(panels_bgr: list[np.ndarray]) -> tuple[np.ndarray, dict]:
    """
    Stitches overlapping Dojo wooden wall panels into a seamless wide-screen
    1280x720 backdrop using ORB feature detection, Brute-Force Hamming matching,
    Lowe's ratio test, RANSAC Homography estimation, and linear feather blending.
    """
    orb = cv2.ORB_create(nfeatures=900, scaleFactor=1.2, nlevels=8)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    panorama = panels_bgr[0].copy()
    total_keypoints = 0
    total_inliers = 0

    for idx in range(1, len(panels_bgr)):
        next_panel = panels_bgr[idx]
        gray_left = cv2.cvtColor(panorama, cv2.COLOR_BGR2GRAY)
        gray_right = cv2.cvtColor(next_panel, cv2.COLOR_BGR2GRAY)

        kp1, des1 = orb.detectAndCompute(gray_left, None)
        kp2, des2 = orb.detectAndCompute(gray_right, None)
        total_keypoints += len(kp1) + len(kp2)

        H = None
        if des1 is not None and des2 is not None and len(kp1) >= 12 and len(kp2) >= 12:
            knn_matches = bf.knnMatch(des2, des1, k=2)
            good = []
            for pair in knn_matches:
                if len(pair) == 2 and pair[0].distance < 0.76 * pair[1].distance:
                    good.append(pair[0])

            if len(good) >= 8:
                src_pts = np.float32([kp2[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                dst_pts = np.float32([kp1[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                H, inlier_mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 4.0)
                if inlier_mask is not None:
                    total_inliers += int(inlier_mask.sum())

        h1, w1 = panorama.shape[:2]
        h2, w2 = next_panel.shape[:2]

        # Validate homography sanity; fallback to exact overlap translation if degenerate
        if H is None or abs(np.linalg.det(H[:2, :2])) < 0.5 or abs(np.linalg.det(H[:2, :2])) > 2.0:
            overlap = int(w2 * 0.25)
            H = np.array([[1.0, 0.0, float(w1 - overlap)], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

        corners = np.float32([[0, 0], [0, h2], [w2, h2], [w2, 0]]).reshape(-1, 1, 2)
        warped_corners = cv2.perspectiveTransform(corners, H)
        max_x = int(min(w1 + w2, max(w1, np.ceil(warped_corners[:, 0, 0].max()))))
        out_h = h1

        warped_right = cv2.warpPerspective(next_panel, H, (max_x, out_h))
        mask_right = cv2.warpPerspective(np.ones((h2, w2), dtype=np.float32), H, (max_x, out_h))

        canvas = np.zeros((out_h, max_x, 3), dtype=np.float32)
        canvas[:, :w1] = panorama.astype(np.float32)
        mask_left = np.zeros((out_h, max_x), dtype=np.float32)
        mask_left[:, :w1] = 1.0

        # Smooth distance-based feather weights in the overlap zone
        dist_left = cv2.distanceTransform((mask_left > 0.1).astype(np.uint8), cv2.DIST_L2, 3)
        dist_right = cv2.distanceTransform((mask_right > 0.1).astype(np.uint8), cv2.DIST_L2, 3)

        weight_sum = dist_left + dist_right + 1e-6
        w_l = (dist_left / weight_sum)[..., None]
        w_r = (dist_right / weight_sum)[..., None]

        both = (mask_left > 0.1) & (mask_right > 0.1)
        only_right = (mask_left <= 0.1) & (mask_right > 0.1)

        blended = canvas.copy()
        blended[only_right] = warped_right[only_right].astype(np.float32)
        blended[both] = (
            canvas[both] * w_l[both] + warped_right[both].astype(np.float32) * w_r[both]
        )
        panorama = np.clip(blended, 0, 255).astype(np.uint8)

    stats = {
        "orb_keypoints": total_keypoints,
        "ransac_inliers": total_inliers,
        "stitched_size": f"{panorama.shape[1]}x{panorama.shape[0]}",
    }
    return panorama, stats
