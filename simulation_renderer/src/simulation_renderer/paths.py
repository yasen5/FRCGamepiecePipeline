"""Renderer assets and generated files within the checkout."""
import re
from pathlib import Path

import yaml


def _project_dir() -> Path:
    source = Path(__file__).resolve()
    if source.parents[1].name == 'src':
        return source.parents[2]
    cwd = Path.cwd()
    nested = cwd / 'simulation_renderer'
    return nested if (nested / 'pyproject.toml').is_file() else cwd


PROJECT_DIR = _project_dir()
ASSETS_DIR = PROJECT_DIR / 'assets'
GENERATED_ASSETS_DIR = ASSETS_DIR / 'generated'
FIELD_DIR = ASSETS_DIR / 'field'
ASSETS_CONFIG_PATH = PROJECT_DIR / 'configs' / 'assets.yaml'


def _asset_model(kind: str) -> Path:
    """The GLB for a gamepiece kind, as linked from configs/assets.yaml (relative to PROJECT_DIR)."""
    loaded: object = yaml.safe_load(ASSETS_CONFIG_PATH.read_text(encoding='utf-8'))
    entry = loaded.get(kind) if isinstance(loaded, dict) else None
    model = entry.get('model') if isinstance(entry, dict) else None
    if not isinstance(model, str):
        raise ValueError(f'{ASSETS_CONFIG_PATH}: {kind} needs a `model` GLB path')
    return PROJECT_DIR / model


CONE_PATH = _asset_model('cone')
# 2025 REEFSCAPE coral (GE-25500): 4.5 in PVC pipe, meters, axis along +X from an end at the origin.
CORAL_PATH = _asset_model('coral')
CUBE_PATH = _asset_model('cube')  # inside the fetched field; the filename is kept when field_dir is overridden
RUNTIME_DIR = (PROJECT_DIR.parent if PROJECT_DIR.name == 'simulation_renderer' else PROJECT_DIR) / 'runtime'
LAYOUT_CACHE_DIR = RUNTIME_DIR.parent / '.cache' / 'simulation_renderer'


def output_name(name: str) -> str:
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', name):
        raise ValueError('Output names must start with a letter or digit and contain only letters, digits, dots, underscores or hyphens')
    return name


def resolve_scene_asset(document: Path, asset: str) -> Path:
    path = (document.parent / asset).resolve()
    if path.exists():
        return path

    # Scenes saved before the renderer became a subproject can point to the old paths.
    if path == PROJECT_DIR.parent / CONE_PATH.name:
        return CONE_PATH.resolve()
    old_field_dir = PROJECT_DIR.parent / 'assets' / 'field'
    if path.is_relative_to(old_field_dir):
        return (FIELD_DIR / path.relative_to(old_field_dir)).resolve()
    return path
