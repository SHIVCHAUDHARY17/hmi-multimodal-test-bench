"""Bench-camera degradation: what a real camera filming the cluster adds.

Effects are applied in physical order: the display is seen in perspective
(camera not perfectly frontal, display not filling the image), the display's
pixel grid beats with the sensor grid (moire), the cover glass reflects a light
source (glare), optics and vibration blur the image, auto-exposure changes the
gain (plus frame-to-frame flicker) and the sensor adds noise.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from hmi_testbench.spec import FRAME_SIZE

SEVERITY_LEVELS = (0, 1, 2, 3)

# per severity: perspective jitter (fraction of size), display scale range, blur sigma,
# motion blur length, glare strength, exposure gain range, flicker, sensor noise, moire depth
_LEVELS = {
    1: dict(jitter=0.02, scale=(0.92, 0.98), blur=0.6, motion=0, glare=0.25, gain=(0.85, 1.15), flicker=0.02, noise=4.0, moire=0.04),
    2: dict(jitter=0.04, scale=(0.85, 0.93), blur=1.0, motion=3, glare=0.45, gain=(0.7, 1.3), flicker=0.04, noise=6.0, moire=0.08),
    3: dict(jitter=0.07, scale=(0.78, 0.88), blur=1.4, motion=5, glare=0.7, gain=(0.55, 1.45), flicker=0.06, noise=9.0, moire=0.12),
}
_SURROUND = 22.0  # dashboard / bezel around the display


@dataclass(frozen=True)
class CameraModel:
    severity: int
    homography: np.ndarray  # display pixels -> camera pixels
    blur_sigma: float
    motion_kernel: np.ndarray | None
    glare: np.ndarray | None  # additive reflection in camera pixels
    gain: float
    flicker: float
    noise_sigma: float
    moire: np.ndarray | None  # multiplicative pattern in camera pixels


def random_camera(severity: int, rng: np.random.Generator, size: tuple[int, int] = FRAME_SIZE) -> CameraModel:
    if severity not in SEVERITY_LEVELS:
        raise ValueError(f"severity must be one of {SEVERITY_LEVELS}")
    w, h = size
    if severity == 0:
        return CameraModel(0, np.eye(3), 0.0, None, None, 1.0, 0.0, 0.0, None)
    p = _LEVELS[severity]
    src = np.array([(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)], np.float32)
    scale = rng.uniform(*p["scale"])
    center = np.array([w / 2, h / 2]) + rng.uniform(-1, 1, 2) * np.array([w, h]) * (1 - scale) / 2
    dst = center + (src - [w / 2, h / 2]) * scale + rng.uniform(-1, 1, (4, 2)) * np.array([w, h]) * p["jitter"]
    homography = cv2.getPerspectiveTransform(src, dst.astype(np.float32))

    motion = None
    if p["motion"]:
        k = 2 * p["motion"] + 1
        motion = np.zeros((k, k), np.float32)
        angle = rng.uniform(0, np.pi)
        for t in np.linspace(-p["motion"], p["motion"], 4 * k):
            motion[round(k // 2 + t * np.sin(angle)), round(k // 2 + t * np.cos(angle))] = 1.0
        motion /= motion.sum()

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    theta, period = rng.uniform(0, np.pi), rng.uniform(3.0, 6.0)
    beat = np.cos(2 * np.pi * (xx * np.cos(theta) + yy * np.sin(theta)) / period)
    envelope = 0.5 + 0.5 * np.cos(2 * np.pi * (xx * np.sin(theta) - yy * np.cos(theta)) / rng.uniform(60, 120))
    moire = (1.0 + p["moire"] * beat * envelope).astype(np.float32)[..., None]

    cx, cy, radius = rng.uniform(0.15, 0.85) * w, rng.uniform(0.15, 0.85) * h, rng.uniform(50, 110)
    glare = (255 * p["glare"] * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * radius**2)))[..., None]
    return CameraModel(
        severity, homography, p["blur"], motion, glare, rng.uniform(*p["gain"]), p["flicker"], p["noise"], moire
    )


def capture(display: np.ndarray, cam: CameraModel, rng: np.random.Generator) -> np.ndarray:
    """One camera frame of the rendered display ``display`` (BGR uint8)."""
    if cam.severity == 0:
        return display
    h, w = display.shape[:2]
    img = cv2.warpPerspective(display, cam.homography, (w, h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(_SURROUND,) * 3).astype(np.float32)
    img = img * cam.moire + cam.glare
    img = cv2.GaussianBlur(img, (0, 0), cam.blur_sigma)
    if cam.motion_kernel is not None:
        img = cv2.filter2D(img, -1, cam.motion_kernel)
    img *= cam.gain * (1.0 + cam.flicker * rng.standard_normal())
    img += cam.noise_sigma * rng.standard_normal(img.shape, dtype=np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)
