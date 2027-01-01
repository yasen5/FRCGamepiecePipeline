"""Serializable camera settings and sampling ranges for offline rendering."""
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, NonNegativeFloat, NonNegativeInt


class _Record(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra='forbid', validate_assignment=True)


def _ordered(bounds: tuple[float, float]) -> tuple[float, float]:
    if bounds[0] > bounds[1]:
        raise ValueError('Minimum must be less than or equal to maximum')
    return bounds


def _ordered_counts(bounds: tuple[NonNegativeInt, NonNegativeInt]) -> tuple[NonNegativeInt, NonNegativeInt]:
    _ordered(bounds)
    return bounds


Range = Annotated[tuple[float, float], AfterValidator(_ordered)]
MagnitudeRange = Annotated[tuple[NonNegativeFloat, NonNegativeFloat], AfterValidator(_ordered)]
CountRange = Annotated[tuple[NonNegativeInt, NonNegativeInt], AfterValidator(_ordered_counts)]
Probability = Annotated[float, Field(ge=0, le=1)]


class GlareLamp(_Record):
    x_fraction: float
    y_fraction: float
    length_fraction: NonNegativeFloat
    streak_sigma_px: NonNegativeFloat
    halo_sigma_px: NonNegativeFloat
    streak_strength: NonNegativeFloat
    wide_streak_strength: NonNegativeFloat
    halo_strength: NonNegativeFloat
    core_sigma_px: NonNegativeFloat
    core_strength: NonNegativeFloat


class CameraEffects(_Record):
    enabled: bool = True
    exposure: NonNegativeFloat
    focus_sigma_px: NonNegativeFloat
    motion_enabled: bool
    motion_length_px: NonNegativeFloat
    motion_angle_deg: float
    glare_angle_deg: float
    glare_lamps: list[GlareLamp]
    white_balance_red: NonNegativeFloat
    white_balance_green: NonNegativeFloat
    white_balance_blue: NonNegativeFloat
    read_noise: NonNegativeFloat
    shot_noise: NonNegativeFloat
    color_noise: NonNegativeFloat
    noise_seed: NonNegativeInt | None = None


class GlareLampRanges(_Record):
    x_fraction: Range = (-.12, 1.03)
    y_fraction: Range = (-.19, .31)
    length_fraction: MagnitudeRange = (.12, .38)
    streak_sigma_px: MagnitudeRange = (.45, 1.35)
    halo_sigma_px: MagnitudeRange = (3.5, 9.)
    streak_strength: MagnitudeRange = (.10, .42)
    wide_streak_strength: MagnitudeRange = (.025, .10)
    halo_strength: MagnitudeRange = (.15, .40)
    core_sigma_px: MagnitudeRange = (1.7, 1.7)
    core_strength: MagnitudeRange = (1.1, 1.1)


class CameraEffectRanges(_Record):
    exposure: MagnitudeRange = (.82, 1.55)
    focus_sigma_px: MagnitudeRange = (.22, .95)
    motion_probability: Probability = .35
    motion_length_px: MagnitudeRange = (1.5, 5.)
    motion_angle_deg: Range = (0., 180.)
    glare_probability: Probability = .72
    glare_angle_deg: Range = (45.836623610465864, 64.1712720946522)  # 0.80–1.12 radians
    glare_count: CountRange = (1, 4)
    glare_lamp: GlareLampRanges = Field(default_factory=GlareLampRanges)
    white_balance_red: MagnitudeRange = (.92, 1.08)
    white_balance_green: MagnitudeRange = (.92, 1.08)
    white_balance_blue: MagnitudeRange = (.92, 1.08)
    read_noise: MagnitudeRange = (.003, .015)
    shot_noise: MagnitudeRange = (.007, .032)
    color_noise: MagnitudeRange = (.001, .009)
