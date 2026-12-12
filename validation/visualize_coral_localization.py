"""Write an offline, scrubbable coral-relative robot localization report.

From the repository root, run with ./.venv/bin/python and a U-Net checkpoint.
The default interval is the first visually verified appearance in log5_color.
"""

from __future__ import annotations

import argparse
from base64 import b64encode
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from io import BytesIO
import json
from math import atan2, cos, degrees, exp, isfinite, log, pi, radians, sin
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from typing import TypedDict

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
import torch

from simulation_renderer.camera import ImageProjector, Matrix
from simulation_renderer.model import Calibration, load_calibration

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from validation.infer_keypoint_detector import Keypoint, load_model, predict

DEFAULT_FRAMES = Path("datasets/log5_color")
DEFAULT_CALIBRATION = Path("simulation_renderer/configs/cameras/gamepiece.json")
DEFAULT_INTERVAL = (557.205619, 563.954105)
CORAL_LENGTH_M = 0.3016
ENDPOINT_HEIGHT_M = 0.05715
MIN_DEPTH_M = 0.001
MAX_PEAKS = 10

XY = tuple[float, float]


@dataclass(frozen=True)
class SourceFrame:
    path: Path
    time_s: float


@dataclass(frozen=True)
class SegmentFit:
    # Endpoints in camera forward/left coordinates.
    endpoints_m: Matrix
    projected_px: tuple[XY, XY]
    rms_px: float


class RobotPose(TypedDict):
    x_m: float
    y_m: float
    heading_deg: float
    fitted_px: tuple[XY, XY]
    rms_px: float


class ReportFrame(TypedDict):
    time_s: float
    image: str
    peaks: list[Keypoint]
    pose: RobotPose | None
    status: str


class Report(TypedDict):
    checkpoint: str
    calibration: str
    robot_z_m: float
    camera_height_m: float
    threshold: float
    width: int
    height: int
    coral_length_m: float
    frames: list[ReportFrame]


def select_frames(directory: Path, start_s: float, end_s: float) -> list[SourceFrame]:
    frames: list[SourceFrame] = []
    for path in directory.iterdir():
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        try:
            time_s = float(path.stem)
        except ValueError as error:
            raise ValueError(f"Expected a timestamp in the image filename {path.name}") from error
        if not isfinite(time_s):
            raise ValueError(f"Invalid timestamp in {path.name}")
        if start_s <= time_s <= end_s:
            frames.append(SourceFrame(path, time_s))

    frames.sort(key=lambda frame: frame.time_s)
    if not frames:
        raise ValueError(f"No frames in {directory} between {start_s} and {end_s} seconds")
    if any(a.time_s == b.time_s for a, b in zip(frames, frames[1:])):
        raise ValueError(f"Duplicate timestamps in {directory}")
    return frames


def fit_segment(
    projector: ImageProjector, pixels: tuple[XY, XY], *, camera_height_m: float,
) -> SegmentFit | None:
    """Fit the coral at fixed height in OpenCV right/down/forward coordinates."""
    height_difference_m = camera_height_m - ENDPOINT_HEIGHT_M
    observed = np.asarray(pixels, dtype=np.float64)
    rays = cv2.undistortPoints(
        observed.reshape(2, 1, 2), projector.intrinsics, projector.distortion,
    ).reshape(2, 2)
    separation = float(np.linalg.norm(rays[1] - rays[0]))
    if not np.isfinite(rays).all() or np.any(rays[:, 1] <= 0) or separation <= 1e-8:
        return None

    half_length = CORAL_LENGTH_M / 2

    def endpoints(parameters: Matrix) -> Matrix:
        right, log_clearance, angle = map(float, parameters)
        half_right, half_forward = half_length * cos(angle), half_length * sin(angle)
        forward = abs(half_forward) + MIN_DEPTH_M + exp(log_clearance)
        return np.array([
            [right - half_right, height_difference_m, forward - half_forward],
            [right + half_right, height_difference_m, forward + half_forward],
        ], dtype=np.float64)

    def residual(parameters: Matrix) -> Matrix:
        projected, _ = cv2.projectPoints(
            endpoints(parameters), projector.zero, projector.zero,
            projector.intrinsics, projector.distortion,
        )
        return np.asarray(projected, dtype=np.float64).reshape(2, 2).ravel() - observed.ravel()

    # Apparent length gives a useful starting range even when the observed
    # vertical pixel positions disagree with the supplied mount geometry.
    depth = float(np.clip(CORAL_LENGTH_M / separation, 0.01, 1000))
    right = depth * float(rays[:, 0].mean())
    solutions = [
        least_squares(residual, [right, log(depth), angle],
                      bounds=([-np.inf, -8, -np.inf], [np.inf, 10, np.inf]))
        for angle in (0, pi / 2, pi, -pi / 2)
    ]
    best = min(
        (solution for solution in solutions if solution.success and isfinite(solution.cost)),
        key=lambda solution: solution.cost, default=None,
    )
    if best is None:
        return None
    parameters = np.asarray(best.x, dtype=np.float64)
    optical = endpoints(parameters)
    fitted = (observed.ravel() + residual(parameters)).reshape(2, 2)
    return SegmentFit(
        endpoints_m=np.column_stack((optical[:, 2], -optical[:, 0])),
        projected_px=((float(fitted[0, 0]), float(fitted[0, 1])),
                      (float(fitted[1, 0]), float(fitted[1, 1]))),
        rms_px=float(np.sqrt(best.cost)),
    )


class CoralLocalizer:
    def __init__(self, calibration: Calibration) -> None:
        self.camera_height_m = calibration.camera_height_m
        if self.camera_height_m <= ENDPOINT_HEIGHT_M:
            raise ValueError("The level-camera model requires the camera to be above the coral endpoints")
        self.projector = ImageProjector(calibration, distorted=True)
        mount = calibration.extrinsics
        yaw = radians(mount.rotation_z)
        self.robot_forward = np.array([cos(yaw), -sin(yaw)], dtype=np.float64)
        self.robot_left = np.array([sin(yaw), cos(yaw)], dtype=np.float64)
        self.robot_origin = (
            -mount.translation_x * self.robot_forward - mount.translation_y * self.robot_left
        )
        self.previous_axis: Matrix | None = None

    def localize(self, peaks: list[Keypoint]) -> tuple[RobotPose | None, str]:
        if len(peaks) < 2:
            return None, "Fewer than two endpoint peaks"
        first, second = sorted(peaks[:2], key=lambda peak: (peak["x"], peak["y"]))
        fit = fit_segment(
            self.projector, ((first["x"], first["y"]), (second["x"], second["y"])),
            camera_height_m=self.camera_height_m,
        )
        if fit is None:
            return None, "Endpoint pair cannot be fitted below the horizon"

        a, b = fit.endpoints_m
        axis = (b - a) / CORAL_LENGTH_M
        if self.previous_axis is not None and np.dot(axis, self.previous_axis) < 0:
            axis = -axis
        self.previous_axis = axis
        left = np.array([-axis[1], axis[0]], dtype=np.float64)
        displacement = self.robot_origin - (a + b) / 2
        return {
            "x_m": float(np.dot(displacement, axis)),
            "y_m": float(np.dot(displacement, left)),
            "heading_deg": degrees(atan2(
                float(np.dot(self.robot_forward, left)),
                float(np.dot(self.robot_forward, axis)),
            )),
            "fitted_px": fit.projected_px,
            "rms_px": fit.rms_px,
        }, "Pose estimated"


def preview_jpeg(image: Image.Image) -> str:
    preview = image.copy()
    preview.thumbnail((800, 800), Image.Resampling.LANCZOS)
    with BytesIO() as buffer:
        preview.save(buffer, format="JPEG", quality=82)
        return b64encode(buffer.getvalue()).decode("ascii")


def evaluate_frames(
    frames: Iterable[SourceFrame],
    calibration: Calibration,
    detector: Callable[[Image.Image], list[Keypoint]],
) -> list[ReportFrame]:
    localizer = CoralLocalizer(calibration)
    results: list[ReportFrame] = []
    for frame in frames:
        with Image.open(frame.path) as source:
            if source.size != (calibration.width, calibration.height):
                raise ValueError(
                    f"{frame.path} is {source.width}×{source.height}. "
                    f"Calibration expects {calibration.width}×{calibration.height}."
                )
            image = source.convert("RGB")
        peaks = sorted(detector(image), key=lambda peak: -peak["score"])
        pose, status = localizer.localize(peaks)
        results.append({
            "time_s": frame.time_s, "image": preview_jpeg(image),
            "peaks": peaks, "pose": pose, "status": status,
        })
    return results


def write_report(path: Path, report: Report) -> None:
    template = Path(__file__).with_name("coral_localization_report.html").read_text(encoding="utf-8")
    # Escape HTML-sensitive characters in values embedded in the script element.
    data = json.dumps(report, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
        temporary_path = Path(output.name)
        try:
            output.write(template.replace("<!-- REPORT_DATA -->", data, 1))
            output.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


class Args(argparse.Namespace):
    frames: Path
    start: float | None
    end: float | None
    calibration: Path
    robot_z_m: float | None
    checkpoint: Path
    threshold: float
    output: Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--frames", type=Path, default=DEFAULT_FRAMES, help="Directory of timestamped images")
    parser.add_argument("--start", type=float, help="First timestamp in seconds, inclusive")
    parser.add_argument("--end", type=float, help="Last timestamp in seconds, inclusive")
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--robot-z-m", type=float, help="Robot origin height above the field floor in meters")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument("--output", type=Path, required=True, help="Destination HTML file")
    args = parser.parse_args(namespace=Args())
    if (args.start is None) != (args.end is None):
        parser.error("Supply --start and --end together")
    start, end = DEFAULT_INTERVAL if args.start is None or args.end is None else (args.start, args.end)
    if not isfinite(start) or not isfinite(end) or start > end:
        parser.error("Expected finite timestamps with --start at or before --end")
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    if args.output.suffix.lower() != ".html":
        parser.error("--output must be an HTML file")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for keypoint inference.")

    try:
        calibration = load_calibration(args.calibration)
        if args.robot_z_m is not None:
            calibration.robot_z_m = args.robot_z_m
        if calibration.extrinsics.rotation_x != 0:
            raise ValueError("The level-camera model requires zero camera roll")
        frames = select_frames(args.frames, start, end)
        device = torch.device("cuda")
        model, size = load_model(args.checkpoint, device, args.threshold)
        print(f"Evaluating {len(frames)} frames on {device}…", flush=True)

        def detector(image: Image.Image) -> list[Keypoint]:
            return predict(model, image, size, device, MAX_PEAKS).keypoints

        results = evaluate_frames(frames, calibration, detector)
        report: Report = {
            "checkpoint": args.checkpoint.name, "calibration": str(args.calibration),
            "robot_z_m": calibration.robot_z_m, "camera_height_m": calibration.camera_height_m,
            "threshold": args.threshold, "width": calibration.width, "height": calibration.height,
            "coral_length_m": CORAL_LENGTH_M, "frames": results,
        }
        write_report(args.output, report)
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from error

    localized = sum(frame["pose"] is not None for frame in results)
    print(f"Saved {args.output} with {localized}/{len(results)} pose estimates.")


if __name__ == "__main__":
    main()
