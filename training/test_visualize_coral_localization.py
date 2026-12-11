"""Exercise the detector-to-report pipeline with a calibrated synthetic trajectory."""

from math import atan2, degrees
from pathlib import Path

import numpy as np
from PIL import Image

from simulation_renderer.camera import ImageProjector, robot_camera_pose
from simulation_renderer.model import load_calibration

from infer_keypoint_detector import Keypoint
from visualize_coral_localization import (
    Report, evaluate_frames, select_frames, write_report,
)


def test_localization_report_tracks_same_coral_through_dropout(tmp_path: Path) -> None:
    # The second calibrated view observes the opposite ordering in image X.
    calibration = load_calibration(Path("simulation_renderer/configs/cameras/gamepiece.json"))
    calibration.extrinsics.translation_z = 0.254
    calibration.extrinsics.translation_x = 0.09
    calibration.extrinsics.translation_y = -0.04
    calibration.extrinsics.rotation_z = 5
    projector = ImageProjector(calibration, distorted=True)
    endpoints = np.array([[-0.1508, 0, 0.05715], [0.1508, 0, 0.05715]], dtype=np.float64)
    robot_xy = [(-0.75, -1.8), (-2., -0.5), (-2., 0.6)]
    expected = [(x, y, degrees(atan2(-y, -x))) for x, y in robot_xy]
    detections: list[list[Keypoint]] = []
    for i, (x, y, heading) in enumerate(expected):
        indices, pixels = projector.project(endpoints, robot_camera_pose((x, y, heading), calibration))
        assert indices.tolist() == [0, 1]
        if i == 0:
            assert pixels[0, 0] < pixels[1, 0]
        if i == 2:
            assert pixels[0, 0] > pixels[1, 0]
            pixels = pixels[::-1]
        detections.append([
            {"x": float(u), "y": float(v), "score": 0.9 - j * 0.1}
            for j, (u, v) in enumerate(pixels)
        ] if i != 1 else [])
        Image.new("RGB", (calibration.width, calibration.height)).save(tmp_path / f"{i + 1}.jpg")

    ordered = select_frames(tmp_path, 1, 3)
    peaks = iter(detections)
    frames = evaluate_frames(ordered, calibration, lambda _: next(peaks))
    assert [frame["time_s"] for frame in frames] == [1, 2, 3]
    assert frames[1]["pose"] is None
    for index in (0, 2):
        pose = frames[index]["pose"]
        assert pose is not None
        np.testing.assert_allclose(
            [pose["x_m"], pose["y_m"], pose["heading_deg"]], expected[index], atol=1e-6,
        )
        assert pose["rms_px"] < 1e-6

    report: Report = {
        "checkpoint": "synthetic.pt", "calibration": "gamepiece.json", "threshold": 0.25,
        "width": calibration.width, "height": calibration.height,
        "coral_length_m": 0.3016, "frames": frames,
    }
    output = tmp_path / "report.html"
    write_report(output, report)
    html = output.read_text()
    assert '"pose":null' in html
    assert all(frame["image"] in html for frame in frames)
