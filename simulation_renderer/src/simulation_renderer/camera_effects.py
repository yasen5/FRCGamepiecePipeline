"""Image-space camera model for robot views, applied after lens distortion."""
import cv2
import numpy as np
from numpy.typing import NDArray


def apply_camera_effects(rgb: NDArray[np.uint8], seed: int) -> NDArray[np.uint8]:
    """Vary exposure, optics and sensor response while preserving pixel coordinates."""
    rng = np.random.default_rng(seed)
    height, width = rgb.shape[:2]
    scale = width / 384.0
    image = rgb.astype(np.float32) / 255
    image *= rng.uniform(0.82, 1.55)
    image = cv2.GaussianBlur(image, (0, 0), sigmaX=rng.uniform(0.22, 0.95) * scale)
    if rng.random() < 0.35:
        # A centered exposure integration leaves projected positions in place.
        length = rng.uniform(1.5, 5.0) * scale
        angle = rng.uniform(0, np.pi)
        dx, dy = length * np.cos(angle) / 2, length * np.sin(angle) / 2
        radius = int(np.ceil(length / 2)) + 1
        kernel = np.zeros((2 * radius + 1, 2 * radius + 1), np.float32)
        for t in np.linspace(-1, 1, 21):
            x, y = radius + t * dx, radius + t * dy
            ix, iy = int(x), int(y)
            wx, wy = x - ix, y - iy
            kernel[iy:iy + 2, ix:ix + 2] += ((1 - wy) * np.array([1 - wx, wx]),
                                            wy * np.array([1 - wx, wx]))
        image = cv2.filter2D(image, -1, kernel / kernel.sum())

    if rng.random() < 0.72:
        # Ceiling lamps share one streak angle within an exposure. Some lamps
        # sit just outside the frame and only their streaks reach the sensor.
        y, x = np.ogrid[:height, :width]
        angle = rng.uniform(0.80, 1.12)
        sine, cosine = np.sin(angle), np.cos(angle)
        glare = np.zeros((height, width), dtype=np.float32)
        for _ in range(int(rng.integers(1, 5))):
            lx = rng.uniform(-0.12, 1.03) * width
            ly = rng.uniform(-0.19, 0.31) * height
            dx, dy = np.asarray(x - lx, dtype=np.float32), np.asarray(y - ly, dtype=np.float32)
            along, across = cosine * dx + sine * dy, -sine * dx + cosine * dy
            length = rng.uniform(0.12, 0.38) * height
            narrow = rng.uniform(0.45, 1.35) * scale
            halo = rng.uniform(3.5, 9.0) * scale
            falloff = np.exp(-np.abs(along) / length)
            glare += rng.uniform(.10, .42) * np.exp(-.5 * (across / narrow)**2) * falloff
            glare += rng.uniform(.025, .10) * np.exp(-.5 * (across / (2.8 * narrow))**2) * falloff
            radius_squared = dx**2 + dy**2
            glare += rng.uniform(.15, .40) * np.exp(-.5 * radius_squared / halo**2)
            glare += 1.1 * np.exp(-.5 * radius_squared / (1.7 * scale)**2)
        image += glare[..., None] * np.asarray([0.93, 1.0, 1.04], dtype=np.float32)

    # Small white-balance errors affect the whole frame after light reaches the sensor.
    image *= rng.uniform(0.92, 1.08, size=3).astype(np.float32)
    image = np.clip(image, 0, 1)
    # Read noise plus a brightness-dependent term approximating photon noise.
    sigma = rng.uniform(0.003, 0.015) + rng.uniform(0.007, 0.032) * np.sqrt(image.mean(axis=2))
    image += (rng.standard_normal((height, width), dtype=np.float32) * sigma)[..., None]
    image += rng.standard_normal(image.shape, dtype=np.float32) * rng.uniform(0.001, 0.009)
    return (np.clip(image, 0, 1) * 255 + 0.5).astype(np.uint8)
