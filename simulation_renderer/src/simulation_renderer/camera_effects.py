"""Image-space camera model for robot views, applied after lens distortion."""
from math import degrees, radians

import cv2
import numpy as np
from numpy.random import Generator, default_rng
from numpy.typing import NDArray

from .camera_effect_parameters import CameraEffectRanges, CameraEffects, GlareLamp, GlareLampRanges

_LEGACY_RANGES = CameraEffectRanges()


def _sample_glare_lamp(rng: Generator, ranges: GlareLampRanges) -> GlareLamp:
    return GlareLamp(
        x_fraction=rng.uniform(*ranges.x_fraction),
        y_fraction=rng.uniform(*ranges.y_fraction),
        length_fraction=rng.uniform(*ranges.length_fraction),
        streak_sigma_px=rng.uniform(*ranges.streak_sigma_px),
        halo_sigma_px=rng.uniform(*ranges.halo_sigma_px),
        streak_strength=rng.uniform(*ranges.streak_strength),
        wide_streak_strength=rng.uniform(*ranges.wide_streak_strength),
        halo_strength=rng.uniform(*ranges.halo_strength),
        # Fixed ranges consume no random draw, as in the original camera model.
        core_sigma_px=_uniform(rng, ranges.core_sigma_px),
        core_strength=_uniform(rng, ranges.core_strength),
    )


def _uniform(rng: Generator, bounds: tuple[float, float]) -> float:
    low, high = bounds
    return low if low == high else rng.uniform(low, high)


def _sample(rng: Generator, ranges: CameraEffectRanges, *, legacy: bool = False) -> CameraEffects:
    exposure = rng.uniform(*ranges.exposure)
    focus = rng.uniform(*ranges.focus_sigma_px)
    motion = rng.random() < ranges.motion_probability
    motion_length = rng.uniform(*ranges.motion_length_px) if motion else ranges.motion_length_px[0]
    motion_angle = ranges.motion_angle_deg[0]
    if motion:
        motion_angle = degrees(rng.uniform(0, np.pi)) if legacy else rng.uniform(*ranges.motion_angle_deg)
    glare_angle = ranges.glare_angle_deg[0]
    lamps: list[GlareLamp] = []
    if rng.random() < ranges.glare_probability:
        glare_angle = degrees(rng.uniform(.80, 1.12)) if legacy else rng.uniform(*ranges.glare_angle_deg)
        count = int(rng.integers(ranges.glare_count[0], ranges.glare_count[1] + 1))
        lamps = [_sample_glare_lamp(rng, ranges.glare_lamp) for _ in range(count)]
    return CameraEffects(
        exposure=exposure, focus_sigma_px=focus,
        motion_enabled=bool(motion), motion_length_px=motion_length, motion_angle_deg=motion_angle,
        glare_angle_deg=glare_angle, glare_lamps=lamps,
        white_balance_red=rng.uniform(*ranges.white_balance_red),
        white_balance_green=rng.uniform(*ranges.white_balance_green),
        white_balance_blue=rng.uniform(*ranges.white_balance_blue),
        read_noise=rng.uniform(*ranges.read_noise), shot_noise=rng.uniform(*ranges.shot_noise),
        color_noise=0 if legacy else rng.uniform(*ranges.color_noise),
        noise_seed=None if legacy else int(rng.integers(0, 2**32)),
    )


def sample_camera_effects(seed: int, ranges: CameraEffectRanges) -> CameraEffects:
    return _sample(default_rng(seed), ranges)


def _motion_blur(image: NDArray[np.float32], length: float, angle: float) -> NDArray[np.float32]:
    # A centered exposure integration leaves projected positions in place.
    dx, dy = length * np.cos(angle) / 2, length * np.sin(angle) / 2
    radius = int(np.ceil(length / 2)) + 1
    kernel = np.zeros((2 * radius + 1, 2 * radius + 1), np.float32)
    for t in np.linspace(-1, 1, 21):
        x, y = radius + t * dx, radius + t * dy
        ix, iy = int(x), int(y)
        wx, wy = x - ix, y - iy
        kernel[iy:iy + 2, ix:ix + 2] += ((1 - wy) * np.array([1 - wx, wx]),
                                        wy * np.array([1 - wx, wx]))
    return np.asarray(cv2.filter2D(image, -1, kernel / kernel.sum()), dtype=np.float32)


def _glare(height: int, width: int, angle: float, lamps: list[GlareLamp]) -> NDArray[np.float32]:
    y, x = np.ogrid[:height, :width]
    sine, cosine = np.sin(angle), np.cos(angle)
    scale = width / 384.
    glare = np.zeros((height, width), dtype=np.float32)
    for lamp in lamps:
        dx = np.asarray(x - lamp.x_fraction * width, dtype=np.float32)
        dy = np.asarray(y - lamp.y_fraction * height, dtype=np.float32)
        along, across = cosine * dx + sine * dy, -sine * dx + cosine * dy
        length, narrow = lamp.length_fraction * height, lamp.streak_sigma_px * scale
        if length > 0 and narrow > 0:
            falloff = np.exp(-np.abs(along) / length)
            glare += lamp.streak_strength * np.exp(-.5 * (across / narrow)**2) * falloff
            glare += lamp.wide_streak_strength * np.exp(-.5 * (across / (2.8 * narrow))**2) * falloff
        radius_squared = dx**2 + dy**2
        if lamp.halo_sigma_px > 0:
            glare += lamp.halo_strength * np.exp(-.5 * radius_squared / (lamp.halo_sigma_px * scale)**2)
        if lamp.core_sigma_px > 0:
            glare += lamp.core_strength * np.exp(-.5 * radius_squared / (lamp.core_sigma_px * scale)**2)
    return glare


def apply_camera_effects(rgb: NDArray[np.uint8], settings: CameraEffects | None, seed: int | None = None) -> NDArray[np.uint8]:
    """Apply a resolved exposure, or replay the original pipeline for seed-only scenes."""
    if (settings is None and seed is None) or (settings is not None and not settings.enabled):
        return rgb
    legacy = settings is None
    noise_seed = None if settings is None else settings.noise_seed
    rng = default_rng(noise_seed if noise_seed is not None else seed or 0)
    if settings is None:
        settings = _sample(rng, _LEGACY_RANGES, legacy=True)
    elif noise_seed is None and seed is not None:
        # Resolved settings from a legacy scene retain its original noise pattern.
        _sample(rng, _LEGACY_RANGES, legacy=True)
    height, width = rgb.shape[:2]
    scale = width / 384.
    image = rgb.astype(np.float32) / np.float32(255)
    image *= settings.exposure
    if settings.focus_sigma_px > 0:
        image = np.asarray(cv2.GaussianBlur(image, (0, 0), sigmaX=settings.focus_sigma_px * scale), dtype=np.float32)
    if settings.motion_enabled and settings.motion_length_px > 0:
        image = _motion_blur(image, settings.motion_length_px * scale, radians(settings.motion_angle_deg))
    if settings.glare_lamps:
        glare = _glare(height, width, radians(settings.glare_angle_deg), settings.glare_lamps)
        image += glare[..., None] * np.asarray([0.93, 1.0, 1.04], dtype=np.float32)

    image *= np.asarray([settings.white_balance_red, settings.white_balance_green, settings.white_balance_blue],
                        dtype=np.float32)
    image = np.clip(image, 0, 1)
    if legacy or settings.read_noise or settings.shot_noise or settings.color_noise:
        sigma = settings.read_noise + settings.shot_noise * np.sqrt(image.mean(axis=2))
        image += (rng.standard_normal((height, width), dtype=np.float32) * sigma)[..., None]
        color = rng.standard_normal(image.shape, dtype=np.float32)
        strength = rng.uniform(*_LEGACY_RANGES.color_noise) if legacy else settings.color_noise
        image += color * strength
    return (np.clip(image, 0, 1) * 255 + 0.5).astype(np.uint8)
