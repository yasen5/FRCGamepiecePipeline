"""Canonical landmarks and calibrated frame annotations."""
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, ValidationError
import yaml

from .camera import ImageProjector, Matrix, camera_pose, piece_transform
from .model import Keypoint, PieceKind, Record, Scene, Vec3, stock_gamepiece_paths
from .paths import ASSETS_CONFIG_PATH

Landmarks = Annotated[list[Keypoint], Field(min_length=1)]


class AssetEntry(Record):
    """One gamepiece kind in assets.yaml: its GLB link and landmarks."""
    model: str | None = None  # only read from the default file, see paths.py
    keypoints: Landmarks | None = None


class AssetsFile(Record):
    cone: AssetEntry | None = None
    cube: AssetEntry | None = None
    coral: AssetEntry | None = None


class LayoutKeypoints(Record):
    cone: Landmarks | None = None
    cube: Landmarks | None = None
    coral: Landmarks | None = None

    def defined(self, kind: PieceKind) -> list[Keypoint] | None:
        return self.cone if kind == 'cone' else self.cube if kind == 'cube' else self.coral

    @classmethod
    def load(cls, path: Path | None = None) -> 'LayoutKeypoints':
        """Read landmark definitions from YAML (or JSON); None reads the shipped configs/assets.yaml."""
        path = ASSETS_CONFIG_PATH if path is None else path
        try:
            assets = AssetsFile.model_validate(yaml.safe_load(path.read_text(encoding='utf-8')))
        except (yaml.YAMLError, ValidationError) as error:
            raise ValueError(f'Invalid keypoint definitions {path}: {error}') from error
        return cls(**{kind: entry.keypoints for kind, entry in assets if entry is not None})

    def for_kind(self, kind: PieceKind) -> list[Keypoint]:
        points = self.defined(kind)
        if points is None:
            raise ValueError(f'Missing keypoint definitions for {kind}')
        return points


class ImagePoint(Record):
    class_id: int
    piece_index: int
    x: float
    y: float


class ImageAnnotation(Record):
    image: str
    width: int
    height: int
    points: list[ImagePoint]


class KeypointManifest(Record):
    version: Literal[1] = 1
    classes: list[str]
    images: list[ImageAnnotation]

    def write(self, path: Path) -> None:
        path.write_text(self.model_dump_json(indent=2) + '\n')


def mesh_center(points: Matrix) -> Vec3:
    x, y, z = (points.min(axis=0) + points.max(axis=0)) / 2
    return float(x), float(y), float(z)


def world_points(points: list[Vec3] | Matrix, position: Vec3, rotation: Vec3,
                 import_rotation: Vec3, scale: float = 1.) -> Matrix:
    pose = piece_transform(position, rotation, import_rotation)
    local = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return (local * scale) @ pose[:3, :3].T + pose[:3, 3]


@dataclass(frozen=True)
class SceneLandmarks:
    """World points for a fixed set of placed pieces across camera poses."""
    points: Matrix
    labels: list[tuple[int, str]]

    @classmethod
    def from_scene(cls, scene: Scene) -> 'SceneLandmarks':
        stock = stock_gamepiece_paths(scene.field_dir)
        arrays: list[Matrix] = []
        labels: list[tuple[int, str]] = []
        for index, piece in enumerate(scene.pieces):
            path = Path(piece.path)
            if piece.gamepiece is None and path.resolve() not in stock:
                continue
            points = piece.keypoints
            if not points:
                raise ValueError(f'Missing keypoint definitions for scene piece {index} ({piece.name})')
            arrays.append(world_points([point.position for point in points], piece.position,
                                       piece.rotation, piece.import_rotation, piece.scale))
            labels.extend((index, point.name) for point in points)
        return cls(np.concatenate(arrays) if arrays else np.empty((0, 3), dtype=np.float64), labels)

    def annotate(self, scene: Scene, projector: ImageProjector, image: str,
                 class_ids: dict[str, int]) -> ImageAnnotation:
        indices, pixels = projector.project(self.points, camera_pose(scene))
        points: list[ImagePoint] = []
        for index, (x, y) in zip(indices, pixels):
            piece_index, name = self.labels[index]
            points.append(ImagePoint(class_id=class_ids[name], piece_index=piece_index, x=float(x), y=float(y)))
        return ImageAnnotation(image=image, width=projector.width, height=projector.height, points=points)
