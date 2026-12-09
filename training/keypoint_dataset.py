"""Read coordinate targets from simulation_renderer exports."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import yaml
from PIL import Image
from pydantic import BaseModel, FiniteFloat, PositiveInt, model_validator
from torch import Tensor
from torch.utils.data import Dataset

Point = tuple[float, float]  # (x, y), normalized to image width and height


@dataclass(frozen=True)
class Frame:
    image: Path
    points: tuple[Point, ...]


@dataclass(frozen=True)
class DatasetSplits:
    train: list[Frame]
    val: list[Frame]


class PoseMetadata(BaseModel):
    train: Path
    val: Path
    kpt_shape: tuple[PositiveInt, Literal[3]]


class PixelPoint(BaseModel):
    x: FiniteFloat
    y: FiniteFloat


class ManifestFrame(BaseModel):
    image: Path
    width: PositiveInt
    height: PositiveInt
    points: list[PixelPoint]

    @model_validator(mode="after")
    def validate_points(self) -> "ManifestFrame":
        if any(
            not (0 <= point.x < self.width and 0 <= point.y < self.height)
            for point in self.points
        ):
            raise ValueError(f"Out-of-frame keypoint in {self.image}")
        return self


class Manifest(BaseModel):
    version: Literal[1]
    images: list[ManifestFrame]


def read_pose_points(label: Path, slots: int) -> tuple[Point, ...]:
    points: list[Point] = []
    for line_number, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = [float(value) for value in line.split()]
            if len(row) != 5 + 3 * slots:
                raise ValueError(f"Expected {5 + 3 * slots} columns, got {len(row)}")
            for offset in range(5, len(row), 3):
                x, y, visibility = row[offset:offset + 3]
                if visibility not in (0, 1, 2):
                    raise ValueError(f"Invalid visibility {visibility}")
                if visibility:
                    if not (0 <= x <= 1 and 0 <= y <= 1):
                        raise ValueError(f"Invalid normalized keypoint ({x}, {y})")
                    points.append((x, y))
        except ValueError as error:
            raise ValueError(f"{label}:{line_number}: {error}") from error
    return tuple(points)


def read_pose_split(root: Path, split: Path, slots: int) -> list[Frame]:
    if split.is_absolute() or not split.is_relative_to("images") or ".." in split.parts:
        raise ValueError(f"Expected a split directory under images/, got {split}")
    image_dir = root / split
    images = sorted(image_dir.rglob("*.png"))
    if not images:
        raise ValueError(f"No rendered PNGs in {image_dir}")
    label_dir = root / "keypoint_labels" / split.relative_to("images")
    return [
        Frame(image, read_pose_points(label_dir / image.relative_to(image_dir).with_suffix(".txt"), slots))
        for image in images
    ]


def read_dataset(path: Path) -> DatasetSplits:
    if path.suffix.lower() in (".yaml", ".yml"):
        document: object = yaml.safe_load(path.read_text(encoding="utf-8"))
        metadata = PoseMetadata.model_validate(document)
        slots, _ = metadata.kpt_shape
        train = read_pose_split(path.parent, metadata.train, slots)
        val = [] if metadata.val == metadata.train else read_pose_split(path.parent, metadata.val, slots)
        return DatasetSplits(train, val)
    if path.suffix.lower() == ".json":
        manifest = Manifest.model_validate_json(path.read_bytes())
        train: list[Frame] = []
        val: list[Frame] = []
        for entry in manifest.images:
            if entry.image.is_absolute() or ".." in entry.image.parts:
                raise ValueError(f"Expected a relative manifest image path, got {entry.image}")
            frame = Frame(
                path.parent / entry.image,
                tuple((point.x / entry.width, point.y / entry.height) for point in entry.points),
            )
            split = val if entry.image.is_relative_to("images/val") else train
            split.append(frame)
        return DatasetSplits(train, val)
    raise ValueError(f"Expected renderer keypoint YAML or JSON, got {path}")


def image_to_tensor(source: Image.Image, size: tuple[int, int]) -> Tensor:
    """Resize to (width, height) and return CHW RGB values in [0, 1]."""
    image = source.convert("RGB").resize(size, Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(image)).permute(2, 0, 1).float().div_(255)


class KeypointDataset(Dataset[tuple[Tensor, Tensor]]):
    """Return an RGB image and its variable-length (x, y) points in resized pixels."""

    def __init__(self, frames: list[Frame], size: tuple[int, int]) -> None:
        self.frames = frames
        self.size = size  # (width, height)

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        frame = self.frames[index]
        with Image.open(frame.image) as source:
            pixels = image_to_tensor(source, self.size)
        points = torch.tensor(frame.points, dtype=torch.float32).reshape(-1, 2)
        points *= points.new_tensor(self.size)
        return pixels, points
