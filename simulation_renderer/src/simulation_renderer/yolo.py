"""Ultralytics detection dataset metadata, plus per-image box and keypoint labels."""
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


class DetectDataset(TypedDict):
    train: str
    val: str
    names: dict[int, str]


class PoseDataset(DetectDataset):
    kpt_shape: tuple[int, int]
    kpt_names: dict[int, list[str]]


def detect_dataset(*, has_val: bool) -> DetectDataset:
    return DetectDataset(train='images/train', val='images/val' if has_val else 'images/train',
                         names={class_id: kind for kind, class_id in CLASS_IDS.items()})


def pose_dataset(keypoints: LayoutKeypoints, *, has_val: bool) -> PoseDataset:
    names: dict[int, str] = {class_id: kind for kind, class_id in CLASS_IDS.items()}
    slots = {class_id: [point.name for point in keypoints.defined(kind) or ()]
             for kind, class_id in CLASS_IDS.items()}
    slot_count = max(1, *(len(points) for points in slots.values()))
    for points in slots.values():
        points.extend(f'unused_{index + 1}' for index in range(len(points), slot_count))
    return PoseDataset(train='images/train', val='images/val' if has_val else 'images/train',
                       names=names, kpt_shape=(slot_count, 3), kpt_names=slots)


@dataclass(frozen=True)
class PoseInstance:
    """A placed piece's mesh and, unless keypoints are disabled, its world-space landmarks."""
    class_id: int
    mesh: Matrix
    landmarks: Matrix | None

    @classmethod
    def from_piece(cls, kind: PieceKind, piece: Piece, landmarks: Matrix | None) -> 'PoseInstance':
        path = Path(piece.path).resolve()
        mesh = world_points(vertices(str(path), path.stat().st_mtime_ns), piece.position,
                            piece.rotation, piece.import_rotation, piece.scale)
        return cls(CLASS_IDS[kind], mesh, landmarks)

    def label(self, projector: ImageProjector, camera: Matrix,
              slot_count: int | None) -> tuple[str, str | None] | None:
        """Return the ``(box, keypoint)`` rows: 5 columns for detection, and the box plus keypoints for pose.

        The keypoint row is None when ``slot_count`` is None (keypoints disabled).
        """
        _, pixels = projector.project_unbounded(self.mesh, camera)
        if not pixels.size:
            return None
        size = np.array([projector.width, projector.height], dtype=np.float64)
        lo = np.clip(pixels.min(axis=0) / size, 0, 1)
        hi = np.clip(pixels.max(axis=0) / size, 0, 1)
        if np.any(hi <= lo):
            return None
        box = np.concatenate([(lo + hi) / 2, hi - lo])

        def row(values: np.ndarray) -> str:
            return ' '.join([str(self.class_id), *(f'{value:.9g}' for value in values)])

        if slot_count is None or self.landmarks is None:
            return row(box), None
        indices, pixels = projector.project(self.landmarks, camera)
        points = np.zeros((slot_count, 3), dtype=np.float64)
        points[indices, :2] = pixels / size
        points[indices, 2] = 2
        return row(box), row(np.concatenate([box, points.ravel()]))


def write_dataset(path: Path, dataset: DetectDataset) -> None:
    path.write_text(yaml.safe_dump(dataset, sort_keys=False), encoding='utf-8')
