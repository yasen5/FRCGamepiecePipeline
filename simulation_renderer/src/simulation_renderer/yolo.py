"""Ultralytics pose dataset metadata and per-image labels."""
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import numpy as np
import yaml

from .camera import ImageProjector, Matrix
from .interaction import vertices
from .keypoints import LayoutKeypoints, PieceKind, world_points
from .model import Piece

CLASS_IDS: dict[PieceKind, int] = {'cone': 0, 'cube': 1, 'coral': 2}


class PoseDataset(TypedDict):
    train: str
    val: str
    names: dict[int, str]
    kpt_shape: tuple[int, int]
    kpt_names: dict[int, list[str]]


def pose_dataset(keypoints: LayoutKeypoints | None, batch_count: int) -> PoseDataset:
    names: dict[int, str] = {class_id: kind for kind, class_id in CLASS_IDS.items()}
    slots = {class_id: ['center'] if keypoints is None else
             [point.name for point in keypoints.defined(kind) or ()]
             for kind, class_id in CLASS_IDS.items()}
    slot_count = max(1, *(len(points) for points in slots.values()))
    for points in slots.values():
        points.extend(f'unused_{index + 1}' for index in range(len(points), slot_count))
    return PoseDataset(train='images/train', val='images/val' if batch_count > 1 else 'images/train',
                       names=names, kpt_shape=(slot_count, 3), kpt_names=slots)


@dataclass(frozen=True)
class PoseInstance:
    class_id: int
    mesh: Matrix
    landmarks: Matrix

    @classmethod
    def from_piece(cls, kind: PieceKind, piece: Piece, landmarks: Matrix) -> 'PoseInstance':
        path = Path(piece.path).resolve()
        mesh = world_points(vertices(str(path), path.stat().st_mtime_ns), piece.position,
                            piece.rotation, piece.import_rotation, piece.scale)
        return cls(CLASS_IDS[kind], mesh, landmarks)

    def label(self, projector: ImageProjector, camera: Matrix, slot_count: int) -> str | None:
        _, pixels = projector.project_unbounded(self.mesh, camera)
        if not pixels.size:
            return None
        size = np.array([projector.width, projector.height], dtype=np.float64)
        lo = np.clip(pixels.min(axis=0) / size, 0, 1)
        hi = np.clip(pixels.max(axis=0) / size, 0, 1)
        if np.any(hi <= lo):
            return None
        indices, pixels = projector.project(self.landmarks, camera)
        points = np.zeros((slot_count, 3), dtype=np.float64)
        points[indices, :2] = pixels / size
        points[indices, 2] = 2
        values = np.concatenate([(lo + hi) / 2, hi - lo, points.ravel()])
        return ' '.join([str(self.class_id), *(f'{value:.9g}' for value in values)])


def write_dataset(path: Path, dataset: PoseDataset) -> None:
    path.write_text(yaml.safe_dump(dataset, sort_keys=False), encoding='utf-8')
