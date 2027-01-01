"""Typed renderer defaults with camera tuning and optional CLI overrides."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, ValidationError
import yaml

from .camera_effect_parameters import CameraEffectRanges
from .model import PIECE_KINDS, DatasetAppearance, PieceKind, UnitFloat, default_calibration, load_calibration
from .paths import PROJECT_DIR

if TYPE_CHECKING:
    from .keypoints import LayoutKeypoints
    from .layouts import LayoutOptions

DEFAULT_CONFIG_PATH = PROJECT_DIR / 'configs' / 'default.yaml'
CAMERA_TUNING_PATH = DEFAULT_CONFIG_PATH.with_name('camera-tuning.yaml')


class _Section(BaseModel):
    # Every key is required so the YAML stays the single source of CLI defaults.
    model_config = ConfigDict(extra='forbid', frozen=True)


class RenderDefaults(_Section):
    scene: Path | None
    output: Path | None
    no_keypoints: bool
    robot_z_m: FiniteFloat | None = None


class GenerateDefaults(_Section):
    count: int
    piece_count_mean: float
    piece_count_std: float
    robot_length: float  # meters
    robot_width: float  # meters
    max_other_robots: int = Field(default=2, ge=0, le=2)
    seed: int | None
    min_visible: int
    max_distance: float | None  # meters
    kinds: str
    fallen_probability: UnitFloat
    output: Path | None
    name: str
    dataset_name: str
    manifest_name: str
    val_fraction: float
    no_keypoints: bool
    keypoints_file: Path | None
    validation: bool
    calibration: Path | None
    robot_z_m: FiniteFloat | None = None
    field_appearance: DatasetAppearance
    samples_per_pixel: int
    plywood_probability: UnitFloat
    camera_effects: bool
    camera_effect_ranges: CameraEffectRanges

    def layout_inputs(self) -> tuple[LayoutOptions, LayoutKeypoints | None]:
        from .keypoints import LayoutKeypoints
        from .layouts import LayoutOptions

        if self.no_keypoints and self.keypoints_file is not None:
            raise ValueError('--no-keypoints cannot be combined with --keypoints-file')
        keypoints = None if self.no_keypoints else LayoutKeypoints.load(self.keypoints_file)
        requested = {kind.strip() for kind in self.kinds.split(',') if kind.strip()}
        kinds: tuple[PieceKind, ...] = tuple(kind for kind in PIECE_KINDS if kind in requested)
        if unknown := requested - set(kinds):
            raise ValueError(f'Unknown gamepiece kinds: {", ".join(sorted(unknown))}')
        calibration = None if self.calibration is None else load_calibration(self.calibration)
        if self.robot_z_m is not None:
            calibration = calibration or default_calibration()
            calibration.robot_z_m = self.robot_z_m
        return LayoutOptions(kinds=kinds, count=self.count, piece_count_mean=self.piece_count_mean,
                             piece_count_std=self.piece_count_std, robot_length=self.robot_length,
                             robot_width=self.robot_width, seed=self.seed, min_visible=self.min_visible,
                             max_distance=self.max_distance, calibration=calibration,
                             max_other_robots=self.max_other_robots,
                             fallen_probability=self.fallen_probability), keypoints


class CliDefaults(_Section):
    render: RenderDefaults
    generate: GenerateDefaults

    def for_command(self, command: str) -> _Section | None:
        sections: dict[str, _Section] = {'render': self.render, 'generate': self.generate}
        return sections.get(command)


def _read_yaml(path: Path) -> dict[str, dict[str, object]]:
    # yaml.safe_load returns untyped data; check the two-level mapping shape before merging.
    loaded: object = yaml.safe_load(path.read_text(encoding='utf-8'))
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f'{path}: expected a mapping of subcommand sections')
    sections: dict[str, dict[str, object]] = {}
    for command, section in loaded.items():
        if not isinstance(command, str) or not isinstance(section, dict):
            raise ValueError(f'{path}: section {command!r} must be a mapping')
        if not all(isinstance(key, str) for key in section):
            raise ValueError(f'{path}: keys in section {command!r} must be strings')
        sections[command] = dict(section)
    return sections


def _merge_settings(base: dict[str, object], changes: dict[str, object]) -> dict[str, object]:
    """Keep unspecified camera ranges, including individual glare lamp settings."""
    merged = base.copy()
    for key, value in changes.items():
        previous = base.get(key)
        if isinstance(previous, dict) and isinstance(value, dict):
            merged[key] = _merge_settings(previous, value)
        else:
            merged[key] = value
    return merged


def load_cli_defaults(override: Path | None = None) -> CliDefaults:
    """Apply camera tuning before any user-supplied overrides."""
    paths = [DEFAULT_CONFIG_PATH, CAMERA_TUNING_PATH]
    if override is not None:
        paths.append(override)
    merged: dict[str, dict[str, object]] = {}
    for path in paths:
        for command, section in _read_yaml(path).items():
            merged[command] = _merge_settings(merged.get(command, {}), section)
    try:
        return CliDefaults.model_validate(merged)
    except ValidationError as error:
        source = ' + '.join(map(str, paths))
        raise ValueError(f'Invalid CLI config ({source}): {error}') from error
