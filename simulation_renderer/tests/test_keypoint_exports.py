"""Exercise the CLI and dataset writer with only GPU image capture replaced."""
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image
import pytest
from simulation_renderer.layout_render import render_layouts
import trimesh
import yaml

from simulation_renderer.__main__ import main
from simulation_renderer.camera import camera_pose
from simulation_renderer.keypoints import KeypointManifest, LayoutKeypoints
from simulation_renderer.layouts import GamepiecePose, Layout
from simulation_renderer.model import GamepiecePlacement, Keypoint, Piece, Scene, Vec3, load_scene, scene_json
from simulation_renderer.renderer import RenderService
from tests.test_camera import calibration


def test_export_manifests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def capture(self: RenderService, state: Scene) -> NDArray[np.uint8]:
        assert state.calibration is not None
        return np.zeros((state.calibration.height, state.calibration.width, 3), dtype=np.uint8)

    def cli(*args: str) -> None:
        monkeypatch.setattr('sys.argv', ['simulation-renderer', *args])
        main()

    monkeypatch.setattr(RenderService, 'render', capture)
    c = calibration()
    c.extrinsics.rotation_y = 0
    scene = Scene(calibration=c, robot_xy_heading=(0, 0, 0), pieces=[
        Piece(name='Test cone', path='cone.glb', gamepiece=GamepiecePlacement(), position=(4, 0, 0),
              import_rotation=(90, 0, 0), rotation=(0, 90, 0), scale=2, keypoints=[
                  Keypoint(name='corner', position=(.2, .3, .4)),
                  Keypoint(name='corner', position=(.2, .3, -.4)),
                  Keypoint(name='top', position=(0, -5, 0)),
                  Keypoint(name='top', position=(0, 0, 10)),
              ])])
    scene_file = tmp_path / 'scene.json'
    i = c.intrinsics
    optical = np.array([[.9, .7, 4.4], [-.7, .7, 4.4]])
    matrix = np.array([[i.fx, 0, i.cx], [0, i.fy, i.cy], [0, 0, 1.]])
    for distorted in (False, True):
        scene.distortion = distorted
        scene_file.write_text(scene_json(scene, scene_file))
        cli('render', '--scene', str(scene_file), '--output', str(tmp_path / 'single.png'), '--keypoints')
        single = KeypointManifest.model_validate_json((tmp_path / 'single.keypoints.json').read_bytes())
        image, = single.images
        assert image.image == 'single.png'
        with Image.open(tmp_path / image.image) as png:
            assert png.size == (image.width, image.height)
        assert single.classes == ['corner', 'top']
        assert [(point.class_id, point.piece_index) for point in image.points] == [(0, 0), (0, 0)]
        coeffs = np.array([i.k1, i.k2, i.p1, i.p2, i.k3]) if distorted else None
        expected, _ = cv2.projectPoints(optical, np.zeros(3), np.zeros(3), matrix, coeffs)
        np.testing.assert_allclose([(point.x, point.y) for point in image.points], expected.reshape(-1, 2))

    scene.pieces[0].keypoints = []
    scene_file.write_text(scene_json(scene, scene_file))
    missing = tmp_path / 'missing.png'
    with pytest.raises(SystemExit, match='2'):
        cli('render', '--scene', str(scene_file), '--output', str(missing), '--keypoints')
    assert not missing.exists()

    field = tmp_path / 'field'
    field.mkdir()
    mesh = field / 'model_1.glb'
    trimesh.creation.box(extents=(.2, .2, .2)).export(str(mesh))
    monkeypatch.setattr('simulation_renderer.layout_render.FIELD_DIR', field)
    from simulation_renderer.model import PieceKind, stock_piece

    def test_piece(kind: PieceKind, field_dir: str) -> Piece:
        return Piece(name='Cone', path=str(mesh)) if kind == 'cone' else stock_piece(kind, field_dir)

    monkeypatch.setattr('simulation_renderer.layout_render.stock_piece', test_piece)
    pose: Vec3 = (3, 3, 0)
    camera = camera_pose(Scene(robot_xy_heading=pose))
    pieces = []
    for depth in (2, 4):
        x, y, z = camera[:3, 3] + depth * camera[:3, 0]
        pieces.append(GamepiecePose(kind='cube', position=(float(x), float(y), float(z)), rotation=(0, 0, 0)))
    cone = pieces[0].model_copy(update={'kind': 'cone'})
    sampled = [Layout(gamepieces=pieces, robot_pose=pose), Layout(gamepieces=pieces, robot_pose=(3, 3, 180)),
               Layout(gamepieces=[cone], robot_pose=pose)]
    definitions = tmp_path / 'landmarks.json'
    output = tmp_path / 'renders'

    def render(keypoints: LayoutKeypoints | None) -> Path:
        return render_layouts(sampled, len(sampled), output, keypoints, ('cone', 'cube'), name='left',
                              dataset_name='practice', manifest_name='projections')

    with pytest.raises(ValueError):
        render(LayoutKeypoints())
    assert not output.exists()
    center = Keypoint(name='corner', position=(0, 0, 0))
    render(LayoutKeypoints(cube=[center], cone=[center, Keypoint(name='corner', position=(0, 0, 10))]))
    manifest = KeypointManifest.model_validate_json((output / 'projections.json').read_bytes())
    assert manifest.classes == ['corner']
    first, second, third = manifest.images
    assert [frame.image for frame in manifest.images] == [
        'images/train/left_0.png', 'images/train/left_1.png', 'images/val/left_2.png',
    ]
    assert all((output / frame.image).is_file() for frame in manifest.images)
    assert [point.piece_index for point in first.points] == [0, 1]
    np.testing.assert_allclose([(point.x, point.y) for point in first.points], [(637.528862, 419.464139)] * 2)
    assert second.points == []
    assert len(third.points) == 1
    assert sorted(output.rglob('*.yaml')) == [output / 'practice.yaml', output / 'practice_keypoints.yaml']
    dataset: object = yaml.safe_load((output / 'practice.yaml').read_text())
    assert dataset == {'train': 'images/train', 'val': 'images/val', 'names': {0: 'cone', 1: 'cube', 2: 'coral'}}
    pose: object = yaml.safe_load((output / 'practice_keypoints.yaml').read_text())
    assert pose == {
        'train': 'images/train', 'val': 'images/val', 'names': {0: 'cone', 1: 'cube', 2: 'coral'},
        'kpt_shape': [2, 3],
        'kpt_names': {0: ['corner', 'corner'], 1: ['corner', 'unused_2'], 2: ['unused_1', 'unused_2']},
    }
    assert sorted(path.name for path in (output / 'layouts').iterdir()) == [
        'layout-000001.json', 'layout-000002.json', 'layout-000003.json',
    ]
    assert Path(load_scene((output / first.image).with_suffix('.json')).pieces[0].path) == mesh

    for frame, class_ids in zip(manifest.images, ([1, 1], [], [0]), strict=True):
        image_path = Path(frame.image)
        label_path = output / 'labels' / image_path.relative_to('images').with_suffix('.txt')
        box_rows = [line.split() for line in label_path.read_text().splitlines()]
        assert all(len(row) == 5 for row in box_rows)
        label_path = output / 'keypoint_labels' / image_path.relative_to('images').with_suffix('.txt')
        rows = [[float(value) for value in line.split()] for line in label_path.read_text().splitlines()]
        assert [r[:5] for r in rows] == [[float(v) for v in r] for r in box_rows]
        assert [row[0] for row in rows] == class_ids
        for row, point in zip(rows, frame.points, strict=True):
            _, x, y, width, height, px, py, visible, unused_x, unused_y, unused_visibility = row
            assert 0 < width < 1 and 0 < height < 1
            assert abs(px - x) < width / 2 and abs(py - y) < height / 2
            assert [px, py] == pytest.approx([point.x / frame.width, point.y / frame.height])
            assert (visible, unused_x, unused_y, unused_visibility) == (2, 0, 0, 0)
