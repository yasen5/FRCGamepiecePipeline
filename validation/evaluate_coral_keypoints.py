"""Measure endpoint precision, recall and two-end recall on rendered coral images."""

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from math import dist
from pathlib import Path

import torch
from PIL import Image

from simulation_renderer.keypoints import KeypointManifest

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from validation.infer_keypoint_detector import Keypoint, load_model, predict

Point = tuple[float, float]  # (x, y) in model input pixels


def match_endpoints(targets: list[Point], predictions: list[Point], radius: float) -> set[int]:
    """Find a maximum one-to-one matching within radius and return matched target indices."""
    distances = [[dist(target, prediction) for prediction in predictions] for target in targets]
    candidates = [
        sorted((index for index, distance in enumerate(row) if distance <= radius), key=row.__getitem__)
        for row in distances
    ]
    assigned: dict[int, int] = {}

    def assign(target: int, seen: set[int]) -> bool:
        for prediction in candidates[target]:
            if prediction in seen:
                continue
            seen.add(prediction)
            other = assigned.get(prediction)
            if other is None or assign(other, seen):
                assigned[prediction] = target
                return True
        return False

    for target in range(len(targets)):
        assign(target, set())
    return set(assigned.values())


@dataclass
class EndpointMetrics:
    images: int = 0
    annotated_ends: int = 0
    predicted_ends: int = 0
    matched_ends: int = 0
    corals_with_two_ends: int = 0
    corals_with_both_ends_matched: int = 0

    def update(self, parts: dict[int, list[int]], targets: list[Point],
               predictions: list[Point], radius: float) -> None:
        matched = match_endpoints(targets, predictions, radius)
        self.images += 1
        self.annotated_ends += len(targets)
        self.predicted_ends += len(predictions)
        self.matched_ends += len(matched)
        pairs = [indices for indices in parts.values() if len(indices) == 2]
        self.corals_with_two_ends += len(pairs)
        self.corals_with_both_ends_matched += sum(matched.issuperset(pair) for pair in pairs)

    def summary(self) -> dict[str, int | float]:
        return {
            **asdict(self),
            'endpoint_precision': self.matched_ends / max(1, self.predicted_ends),
            'endpoint_recall': self.matched_ends / max(1, self.annotated_ends),
            'two_end_recall': self.corals_with_both_ends_matched / max(1, self.corals_with_two_ends),
        }


def evaluate(manifest_path: Path, checkpoint: Path, split: str, thresholds: list[float],
             radius: float, max_keypoints: int) -> dict[float, EndpointMetrics]:
    if not torch.cuda.is_available():
        raise SystemExit('CUDA is required for keypoint evaluation.')
    device = torch.device('cuda')
    manifest = KeypointManifest.model_validate_json(manifest_path.read_bytes())
    end_class = manifest.classes.index('end')
    model, (width, height) = load_model(checkpoint, device, min(thresholds))
    metrics = {threshold: EndpointMetrics() for threshold in thresholds}
    for frame in manifest.images:
        relative_path = Path(frame.image)
        if relative_path.is_absolute() or '..' in relative_path.parts:
            raise ValueError(f'Expected a relative manifest image path, got {frame.image}')
        if split != 'all' and not relative_path.is_relative_to(Path('images') / split):
            continue
        with Image.open(manifest_path.parent / relative_path) as image:
            if image.size != (frame.width, frame.height) or min(image.size) < 1:
                raise ValueError(f'Image dimensions do not match manifest for {frame.image}')
            peaks: list[Keypoint] = predict(model, image, (width, height), device, max_keypoints).keypoints
        sx, sy = width / frame.width, height / frame.height
        targets: list[Point] = []
        parts: dict[int, list[int]] = defaultdict(list)
        for point in frame.points:
            if point.class_id == end_class:
                parts[point.piece_index].append(len(targets))
                targets.append((point.x * sx, point.y * sy))
        for threshold, result in metrics.items():
            predictions = [(peak['x'] * sx, peak['y'] * sy) for peak in peaks if peak['score'] >= threshold]
            result.update(parts, targets, predictions, radius)
    if not any(result.corals_with_two_ends for result in metrics.values()):
        raise ValueError(f'No coral instances with both ends annotated in split {split!r}')
    return metrics


class Args(argparse.Namespace):
    manifest: Path
    checkpoint: Path
    split: str
    threshold: list[float] | None
    radius: float
    max_keypoints: int


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--split', choices=('train', 'val', 'all'), default='val')
    parser.add_argument('--threshold', type=float, action='append', help='Minimum peak score (repeatable)')
    parser.add_argument('--radius', type=float, default=5, help='Maximum matching error in model input pixels')
    parser.add_argument('--max-keypoints', type=int, default=32, help='Maximum ranked peaks per image')
    args = parser.parse_args(namespace=Args())
    thresholds = args.threshold or [0.25]
    if args.max_keypoints < 1 or not 0 < args.radius < float('inf') or not all(0 <= t <= 1 for t in thresholds):
        parser.error('Expected a positive finite radius, a positive peak limit and thresholds in [0, 1]')
    results = evaluate(args.manifest, args.checkpoint, args.split, thresholds, args.radius, args.max_keypoints)
    print(json.dumps({
        'radius_px': args.radius,
        'max_keypoints': args.max_keypoints,
        'thresholds': {threshold: result.summary() for threshold, result in results.items()},
    }, indent=2))


if __name__ == '__main__':
    main()
