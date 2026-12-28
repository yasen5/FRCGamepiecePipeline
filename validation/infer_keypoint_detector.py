"""Predict keypoints, save an overlay and heatmap, and print detections as JSON."""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from pickle import UnpicklingError
from typing import TypedDict

import torch
from PIL import Image, ImageDraw
from torch import Tensor

if not __package__:
    # Put the repository root on the import path for direct script execution.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.keypoint_dataset import image_to_tensor
from training.model import DETECTORS, CenterNet, UNet, build_detector, load_weights

RUNS_DIR = Path(__file__).resolve().parents[1] / "training" / "runs"
DEFAULT_CHECKPOINT = RUNS_DIR / "keypoint_detector.pt"


class Keypoint(TypedDict):
    x: float
    y: float
    score: float


@dataclass(frozen=True)
class Prediction:
    keypoints: list[Keypoint]
    heatmap: Tensor  # (height, width) at the model's input resolution


class InferenceArgs(argparse.Namespace):
    image: Path
    checkpoint: Path
    threshold: float
    max_keypoints: int
    output_name: str
    output_dir: Path


def load_model(
    path: Path, device: torch.device, threshold: float
) -> tuple[UNet | CenterNet, tuple[int, int]]:
    checkpoint: object = torch.load(path, map_location=device, weights_only=True)
    name: object = checkpoint.get("detector") if isinstance(checkpoint, dict) else None
    if not isinstance(checkpoint, dict) or not isinstance(name, str) or name not in DETECTORS:
        raise ValueError("Expected a U-Net or CenterNet training checkpoint")
    size: object = checkpoint.get("image_size")
    if not isinstance(size, (tuple, list)) or len(size) != 2:
        raise ValueError("Expected checkpoint image_size to contain width and height")
    width, height = size
    if type(width) is not int or type(height) is not int or min(width, height) < 1:
        raise ValueError("Expected positive integer checkpoint image dimensions")
    state: object = checkpoint.get("model_state_dict")
    if not isinstance(state, dict) or not all(
        isinstance(key, str) and isinstance(value, Tensor)
        for key, value in state.items()
    ):
        raise ValueError("Expected a model_state_dict mapping names to tensors")
    peak_window: object = checkpoint.get("peak_window", 5)
    if type(peak_window) is not int or peak_window < 1 or peak_window % 2 == 0:
        raise ValueError("Expected peak_window to be a positive odd integer")
    model = build_detector(name, peak_window, threshold).to(device)
    load_weights(model, state)
    model.eval()
    return model, (width, height)


@torch.inference_mode()
def predict(
    model: UNet | CenterNet,
    image: Image.Image,
    size: tuple[int, int],
    device: torch.device,
    limit: int,
) -> Prediction:
    pixels = image_to_tensor(image, size).unsqueeze(0).to(device)
    if isinstance(model, CenterNet):
        logits, offsets = model(pixels, return_head=True)
    else:
        logits = model(pixels, return_head=True)
        offsets = None
    heatmap = logits.sigmoid()
    mask = (heatmap >= model.conf_threshold) & (heatmap == model.final_maxpool(heatmap))
    scores = heatmap[mask]
    ranked_scores, order = scores.topk(min(limit, len(scores)))
    coords = mask.nonzero()[:, [3, 2]]
    if offsets is not None:
        coords = coords + offsets[mask]
    xs: list[float] = coords[order, 0].tolist()
    ys: list[float] = coords[order, 1].tolist()
    values: list[float] = ranked_scores.tolist()
    scale_x = image.width / size[0]
    scale_y = image.height / size[1]
    keypoints: list[Keypoint] = [
        {"x": col * scale_x, "y": row * scale_y, "score": score}
        for col, row, score in zip(xs, ys, values, strict=True)
    ]
    return Prediction(keypoints, heatmap[0, 0])


def save_overlay(image: Image.Image, keypoints: list[Keypoint], path: Path) -> None:
    draw = ImageDraw.Draw(image)
    radius = max(3, round(min(image.size) / 100))
    for point in keypoints:
        x, y = point["x"], point["y"]
        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            fill="cyan",
            outline="black",
            width=2,
        )
    image.save(path)


def save_heatmap(
    heatmap: Tensor, image_size: tuple[int, int], path: Path
) -> None:
    # Scale to the image's peak score so weak responses are visible in the PNG.
    peak = heatmap.amax().clamp_min(torch.finfo(heatmap.dtype).tiny)
    pixels = (heatmap / peak * 255).round().to(torch.uint8).cpu().numpy()
    Image.fromarray(pixels).resize(image_size, Image.Resampling.BILINEAR).save(path)


def parse_args() -> InferenceArgs:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("image", type=Path, help="Input image")
    parser.add_argument(
        "--checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
        help="Checkpoint file (default: training/runs/keypoint_detector.pt)",
    )
    parser.add_argument(
        "--threshold", type=float, default=0.0,
        help="Minimum raw heatmap score in [0, 1] (default: 0)",
    )
    parser.add_argument(
        "--max-keypoints", type=int, default=10,
        help="Maximum number of ranked peaks to return (default: 10)",
    )
    parser.add_argument(
        "--output-name", required=True,
        help="Base name for the overlay and heatmap PNGs",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=RUNS_DIR,
        help="Directory for the output PNGs (default: training/runs/)",
    )
    args = parser.parse_args(namespace=InferenceArgs())
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    if args.max_keypoints < 1:
        parser.error("--max-keypoints must be positive")
    name = args.output_name
    if not name.strip() or name != Path(name).name or name in (".", ".."):
        parser.error("--output-name must be a file name without a directory")
    return args


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for keypoint inference.")
    device = torch.device("cuda")

    overlay = args.output_dir / f"{args.output_name}_overlay.png"
    heatmap = args.output_dir / f"{args.output_name}_heatmap.png"
    protected_paths = {args.image.resolve(), args.checkpoint.resolve()}
    if overlay.resolve() in protected_paths or heatmap.resolve() in protected_paths:
        raise SystemExit("Choose an output name that preserves the source files.")

    try:
        model, size = load_model(args.checkpoint, device, args.threshold)
    except (OSError, EOFError, RuntimeError, UnpicklingError, ValueError) as error:
        raise SystemExit(f"Could not load {args.checkpoint}: {error}") from error
    try:
        with Image.open(args.image) as source:
            image = source.convert("RGB")
    except OSError as error:
        raise SystemExit(f"Could not read {args.image}: {error}") from error

    prediction = predict(model, image, size, device, args.max_keypoints)
    try:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        save_overlay(image, prediction.keypoints, overlay)
        save_heatmap(prediction.heatmap, image.size, heatmap)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Could not save outputs in {args.output_dir}: {error}") from error
    print(json.dumps(prediction.keypoints, indent=2))


if __name__ == "__main__":
    main()
