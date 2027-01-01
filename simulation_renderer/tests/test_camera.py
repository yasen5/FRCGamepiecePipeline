"""Pivotal calibration tests independent of a functioning GPU."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from simulation_renderer.camera import camera_pose, projection
from simulation_renderer.model import Calibration, Extrinsics, Intrinsics, Scene, load_scene, scene_json, Piece
from simulation_renderer.paths import FIELD_DIR


def calibration() -> Calibration:
    return Calibration(width=1280, height=800,
        extrinsics=Extrinsics(translation_x=.2, translation_y=.1, translation_z=.3,
                              rotation_x=0, rotation_y=-20, rotation_z=0),
        intrinsics=Intrinsics(fx=900, fy=910, cx=650, cy=403, k1=.04, k2=-.1, k3=.05, p1=.001, p2=-.002))


def test_pose_and_projection_pipeline() -> None:
    c = calibration()
    state = Scene(calibration=c, robot_xy_heading=(2, 3, 90))
    pose = camera_pose(state)
    np.testing.assert_allclose(pose[:3, 3], [1.9, 3.2, .3])
    assert pose[2, 0] > 0  # negative mount pitch looks upward in NWU
    p = projection(c.model_dump_json(), distorted=True)
    assert p.map_x is not None and p.map_y is not None
    # Recover ideal source coordinates from the overscan map, then distort forward.
    yy, xx = np.mgrid[0:800:80, 0:1280:128]
    coords = np.stack([p.map_x[yy, xx], p.map_y[yy, xx]], axis=-1)
    rays = np.concatenate([(coords-[p.cx, p.cy])/[p.fx, p.fy], np.ones((*coords.shape[:2], 1))], axis=-1)
    i = c.intrinsics
    k = np.array([[i.fx, 0, i.cx], [0, i.fy, i.cy], [0, 0, 1.]])
    output, _ = cv2.projectPoints(rays.reshape(-1, 3), np.zeros(3), np.zeros(3), k,
                                 np.array([i.k1, i.k2, i.p1, i.p2, i.k3]))
    np.testing.assert_allclose(output.reshape(coords.shape), np.stack([xx, yy], axis=-1), atol=.01)
    pinhole = projection(c.model_dump_json(), distorted=False)
    assert (pinhole.width, pinhole.height) == (c.width, c.height)
    assert (pinhole.fx, pinhole.fy, pinhole.cx, pinhole.cy) == (i.fx, i.fy, i.cx, i.cy)


def test_scene_roundtrip_and_invalid_calibration(tmp_path: Path) -> None:
    state = Scene(calibration=calibration(), pieces=[Piece(name='cone', path=str(FIELD_DIR / 'model_0.glb'))])
    destination = tmp_path / 'scene.json'
    old_export = json.loads(scene_json(state, destination))
    old_export.update(inspect_target=[8.27, 4, 0], inspect_yaw=225, inspect_pitch=35, inspect_distance=15)
    destination.write_text(json.dumps(old_export))
    loaded = load_scene(destination)
    assert loaded.calibration == state.calibration
    assert loaded.pieces[0].position == state.pieces[0].position
    assert Path(loaded.pieces[0].path) == Path(state.pieces[0].path).resolve()
    with pytest.raises(ValidationError):
        Calibration.model_validate_json('{"width":0}')


def test_gamepiece_calibration_looks_level() -> None:
    from simulation_renderer.camera import ImageProjector, robot_camera_pose
    from simulation_renderer.model import load_calibration
    from simulation_renderer.paths import PROJECT_DIR

    c = load_calibration(PROJECT_DIR / 'configs' / 'cameras' / 'gamepiece.json')
    assert c.extrinsics.translation_z == pytest.approx(.157)
    assert c.robot_z_m == pytest.approx(.097)
    pose = robot_camera_pose((1, 2, 0), c)
    np.testing.assert_allclose(pose[:3, 3], [1, 2, .254])
    # A point straight ahead at camera height lands on the principal point (the horizon).
    _, pixels = ImageProjector(c, distorted=True).project(np.array([[3., 2., .254]]), pose)
    np.testing.assert_allclose(pixels[0], [c.intrinsics.cx, c.intrinsics.cy], atol=1e-6)


def test_load_calibration_rejects_invalid(tmp_path: Path) -> None:
    from simulation_renderer.model import load_calibration

    path = tmp_path / 'camera.json'
    path.write_text('{"width": 1280}')
    with pytest.raises(ValueError, match='Invalid camera calibration'):
        load_calibration(path)
