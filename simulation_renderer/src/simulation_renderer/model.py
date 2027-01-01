"""Validated domain records. Coordinates: meters, NWU; Euler angles in degrees."""
from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, PositiveFloat, StringConstraints, model_validator

from .camera_effect_parameters import CameraEffects
from .paths import CONE_PATH, CORAL_PATH, CUBE_PATH, FIELD_DIR, resolve_scene_asset

Vec3 = tuple[float, float, float]
PieceKind = Literal['cone', 'cube', 'coral']
Alliance = Literal['red', 'blue']
RobotModel = Literal['redundancy-190', 'relay-3005', 'spectre-2910', 'subzero-1778', 'taiyaki-5940', 'wisp-422']
PIECE_KINDS: tuple[PieceKind, ...] = ('cone', 'cube', 'coral')
TexturedAppearance = Literal['plywood', 'terracotta', 'teal', 'olive', 'blue', 'plum']
FieldAppearance = Literal['stock'] | TexturedAppearance
DatasetAppearance = FieldAppearance | Literal['varied']
CUBE_IMPORT_ROTATION: Vec3 = (90, 0, 0)
# Stands the pipe on its end: GLB +X (the pipe axis) maps to field +Z.
CORAL_IMPORT_ROTATION: Vec3 = (0, -90, 0)
UnitFloat = Annotated[float, Field(ge=0, le=1)]


class Record(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid", validate_assignment=True)


class OtherRobot(Record):
    model: RobotModel
    pose: Vec3  # field X and Y in meters, counterclockwise yaw in degrees
    alliance: Alliance
    number: Annotated[int, Field(strict=True, ge=0, le=999)]


class Extrinsics(Record):
    """Camera pose relative to the robot origin."""

    translation_x: float
    translation_y: float
    translation_z: float
    rotation_x: float
    rotation_y: float
    rotation_z: float


class Intrinsics(Record):
    fx: PositiveFloat
    fy: PositiveFloat
    cx: float
    cy: float
    k1: float = 0
    k2: float = 0
    k3: float = 0
    p1: float = 0
    p2: float = 0


class Calibration(Record):
    # Acquisition metadata from frc971/cos is intentionally ignored at this boundary.
    model_config = ConfigDict(allow_inf_nan=False, extra="ignore")
    width: Annotated[int, Field(gt=0, le=8192)]
    height: Annotated[int, Field(gt=0, le=8192)]
    extrinsics: Extrinsics
    intrinsics: Intrinsics
    robot_z_m: FiniteFloat = 0.0  # Robot origin above the field floor.

    @property
    def camera_height_m(self) -> float:
        return self.robot_z_m + self.extrinsics.translation_z


class GamepiecePlacement(Record):
    """Tilts in the import-corrected frame; theta is CCW field yaw in degrees."""
    upright_tilt: tuple[float, float] = (0, 0)
    fallen_tilt: tuple[float, float] = (0, 90)
    stance: Literal['upright', 'fallen'] = 'upright'
    theta: float = 0


class Keypoint(Record):
    """A canonical asset-local landmark in meters."""
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    position: Vec3


class SurfaceMaterial(Record):
    """PBR override for every mesh part. Linear RGBA and factors in [0, 1]."""
    base_color: tuple[UnitFloat, UnitFloat, UnitFloat, UnitFloat]
    metallic: UnitFloat = 0
    roughness: UnitFloat = 1
    specular: UnitFloat = 0


def pvc_material() -> SurfaceMaterial:
    """Slightly glossy white PVC."""
    return SurfaceMaterial(base_color=(.92, .92, .9, 1), roughness=.35, specular=.5)


class Piece(Record):
    gamepiece: GamepiecePlacement | None = None
    name: str
    path: str
    position: Vec3 = (2, 2, 0)
    rotation: Vec3 = (0, 0, 0)
    import_rotation: Vec3 = (0, 0, 0)
    scale: PositiveFloat = 1
    color: Vec3 = (0.8, 0.65, 0.1)
    keypoints: list[Keypoint] = Field(default_factory=list)
    # None keeps the asset's materials, or the matte finish for tagged gamepieces.
    material: SurfaceMaterial | None = None


def stock_gamepiece_paths(field_dir: str) -> set[Path]:
    root = Path(field_dir)
    return {CONE_PATH.resolve(), CORAL_PATH.resolve(), (root / 'model_0.glb').resolve(),
            (root / CUBE_PATH.name).resolve()}


def default_cone() -> Piece:
    """User cone: meters, tip along -Z, base underside at source Z=+0.0127."""
    return Piece(name="Chopped cone", path=str(CONE_PATH),
                 position=(4, 4, 0.0127), import_rotation=(180, 0, 0), gamepiece=GamepiecePlacement())


def default_cube(field_dir: str = str(FIELD_DIR)) -> Piece:
    return Piece(name='Cube', path=str(Path(field_dir) / CUBE_PATH.name),
                 import_rotation=CUBE_IMPORT_ROTATION, gamepiece=GamepiecePlacement())


def default_coral() -> Piece:
    """Coral pipe standing on its end, with its PVC sheen kept instead of the matte gamepiece finish."""
    return Piece(name='Coral', path=str(CORAL_PATH), position=(4, 4, 0),
                 import_rotation=CORAL_IMPORT_ROTATION, gamepiece=GamepiecePlacement(), material=pvc_material())


def stock_piece(kind: PieceKind, field_dir: str = str(FIELD_DIR)) -> Piece:
    if kind == 'cone':
        return default_cone()
    if kind == 'cube':
        return default_cube(field_dir)
    return default_coral()


class Light(Record):
    kind: Literal["directional", "point", "spot", "area"] = "directional"
    position: Vec3 = (4, 4, 6)
    direction: Vec3 = (0.3, 0.4, -1)
    color: Vec3 = (1, 1, 1)
    intensity: Annotated[float, Field(ge=0)] = 1
    width: PositiveFloat = 1.5
    height: PositiveFloat = 0.8
    shadow: bool = True
    inner_degrees: Annotated[float, Field(gt=0, lt=179)] = 30
    outer_degrees: Annotated[float, Field(gt=0, lt=179)] = 60


def default_calibration() -> Calibration:
    # frc971/cos constants/second_bot/left_camera.json, retrieved 2026-11-18.
    return Calibration(width=1280, height=800,
        extrinsics=Extrinsics(translation_x=.2897, translation_y=.3608, translation_z=.3434,
                             rotation_x=0, rotation_y=-15, rotation_z=45),
        intrinsics=Intrinsics(fx=901.1890743775721, fy=901.0617429863127,
            cx=637.5288620693618, cy=419.4641386227522, k1=.03863073515655131,
            k2=-.07808454691737804, k3=.02727197961030114,
            p1=.0033423455589040776, p2=.00036377102345917046))


def load_calibration(path: Path) -> Calibration:
    """Read a frc971/cos camera JSON; acquisition metadata such as fps or serial_id is ignored."""
    try:
        return Calibration.model_validate_json(path.read_bytes())
    except ValueError as error:
        raise ValueError(f'Invalid camera calibration {path}: {error}') from error


class RenderSettings(Record):
    samples_per_pixel: Annotated[int, Field(ge=64, le=1024)] = 256
    path_depth: Annotated[int, Field(ge=1, le=32)] = 8


def indoor_lights() -> list[Light]:
    return [Light(kind='area', position=(x, y, 8), direction=(0, 0, -1), intensity=20)
            for x in (3., 8.27, 13.54) for y in (2., 6.)]


class Scene(Record):
    version: Literal[1] = 1
    field_dir: str = str(FIELD_DIR)
    field_appearance: FieldAppearance = 'stock'
    camera_effects_seed: Annotated[int, Field(ge=0)] | None = None
    camera_effects: CameraEffects | None = None
    calibration: Calibration | None = Field(default_factory=default_calibration)
    robot_xy_heading: Vec3 = (2, 4, 0)
    other_robots: list[OtherRobot] = Field(default_factory=list, max_length=2)
    pieces: list[Piece] = Field(default_factory=lambda: [default_cone()])
    lights: list[Light] = Field(default_factory=indoor_lights)
    ambient: Vec3 = (0.03, 0.03, 0.03)
    render_settings: RenderSettings = Field(default_factory=RenderSettings)
    distortion: bool = True

    @model_validator(mode='before')
    @classmethod
    def discard_legacy_inspection_settings(cls, value: object) -> object:
        # Version 1 scene exports originally included editor camera settings.
        if isinstance(value, dict):
            legacy = {'inspect_target', 'inspect_yaw', 'inspect_pitch', 'inspect_distance'}
            return {key: item for key, item in value.items() if key not in legacy}
        return value


def load_scene(path: Path) -> Scene:
    """Resolve asset paths relative to the scene document, never the shell cwd."""
    scene = Scene.model_validate_json(path.read_text())
    if scene.calibration is None:
        scene.calibration = default_calibration()
    scene.field_dir = str(resolve_scene_asset(path, scene.field_dir))
    for piece in scene.pieces:
        piece.path = str(resolve_scene_asset(path, piece.path))
    return scene


def scene_json(scene: Scene, destination: Path) -> str:
    import os
    result = scene.model_copy(deep=True)
    parent = destination.parent.resolve()
    result.field_dir = os.path.relpath(Path(scene.field_dir).resolve(), parent)
    for piece in result.pieces:
        piece.path = os.path.relpath(Path(piece.path).resolve(), parent)
    return result.model_dump_json(indent=2)
