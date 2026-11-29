"""Typed CLI defaults loaded from YAML (configs/default.yaml plus an optional override file)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError
import yaml

from .paths import PROJECT_DIR

DEFAULT_CONFIG_PATH = PROJECT_DIR / 'configs' / 'default.yaml'


class _Section(BaseModel):
    # Every key is required so the YAML stays the single source of CLI defaults.
    model_config = ConfigDict(extra='forbid', frozen=True)


class ViewDefaults(_Section):
    scene: Path | None
    host: str
    port: int


class RenderDefaults(_Section):
    scene: Path | None
    output: Path | None
    keypoints: bool


class GenerateLayoutsDefaults(_Section):
    num_batches: int
    piece_count_mean: float
    piece_count_std: float
    robot_length: float  # meters
    robot_width: float  # meters
    seed: int | None
    min_visible: int
    max_distance: float | None  # meters
    kinds: str
    output: Path | None
    name: str
    keypoints: bool
    keypoints_file: Path | None


class RenderLayoutsDefaults(_Section):
    name: str
    dataset_name: str
    manifest_name: str
    keypoints: bool
    keypoints_file: Path | None


class CliDefaults(_Section):
    view: ViewDefaults
    render: RenderDefaults
    generate_layouts: GenerateLayoutsDefaults = Field(alias='generate-layouts')
    render_layouts: RenderLayoutsDefaults = Field(alias='render-layouts')

    def for_command(self, command: str) -> _Section | None:
        sections: dict[str, _Section] = {'view': self.view, 'render': self.render,
                                         'generate-layouts': self.generate_layouts,
                                         'render-layouts': self.render_layouts}
        return sections.get(command)


def _read_yaml(path: Path) -> dict[str, dict[str, object]]:
    # yaml.safe_load returns untyped data; check the two-level mapping shape before merging.
    loaded: Any = yaml.safe_load(path.read_text(encoding='utf-8'))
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


def load_cli_defaults(override: Path | None = None) -> CliDefaults:
    """Load the default YAML and layer an optional override file's keys on top."""
    merged = _read_yaml(DEFAULT_CONFIG_PATH)
    if override is not None:
        for command, section in _read_yaml(override).items():
            merged[command] = {**merged.get(command, {}), **section}
    try:
        return CliDefaults.model_validate(merged)
    except ValidationError as error:
        source = f'{DEFAULT_CONFIG_PATH} + {override}' if override else str(DEFAULT_CONFIG_PATH)
        raise ValueError(f'Invalid CLI config ({source}): {error}') from error
