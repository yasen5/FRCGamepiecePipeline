"""CPU coverage of cached geometry, layout serialization, and placement."""
from itertools import combinations
from math import cos, hypot, radians, sin
from pathlib import Path

import cv2
import numpy as np
import pytest
import trimesh

from simulation_renderer.camera import camera_pose
from simulation_renderer.keypoints import LayoutKeypoints, world_points
from simulation_renderer.layouts import Layout, LayoutOptions, generate_layouts, layout_visibility, load_geometry
from simulation_renderer.model import Keypoint, Scene, Vec3, stock_piece
from simulation_renderer.robots import ROBOTS


def test_layout_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    field_dir = tmp_path / 'assets'
    field_dir.mkdir()
    (field_dir / 'config.json').write_text("""{
        "widthInches": 300, "heightInches": 300, "rotations": [],
        "gamePieces": [{"stagedObjects": ["Staged_Cube"]}]
    }""")
    field = trimesh.Scene()
    for name, size, center in [
        ('carpet', (8, 8, .01), (0, 0, -.005)),
        ('obstacle', (2, 2, .5), (0, 0, .25)),
        ('Staged Cube', (.2, .2, .2), (2, 2, .1)),
    ]:
        mesh = trimesh.creation.box(extents=size)
        mesh.apply_translation(center)
        field.add_geometry(mesh, node_name=name, geom_name=name)
    field.export(str(field_dir / 'model.glb'))
    cone_path = field_dir / 'cone.glb'
    cone = trimesh.creation.box(extents=(.2, .2, .4))
    cone.apply_translation((0, 0, -.15))
    cone.export(str(cone_path))
    trimesh.creation.box(extents=(.25, .25, .25)).export(str(field_dir / 'model_1.glb'))

    cache = tmp_path / 'cache'
    geometry = load_geometry(cache, field_dir, cone_path)
    assert np.asarray(geometry.obstacles) == pytest.approx(np.array([[2.81, 2.81, 4.81, 4.81]]))
    assert [footprint.height_m for footprint in geometry.piece('cone').footprints] == pytest.approx([.05, .1])
    coral = geometry.piece('coral')
    assert [footprint.height_m for footprint in coral.footprints] == pytest.approx([0, .05715], abs=1e-4)

    def unexpected_mesh_load(*args: object, **kwargs: object) -> None:
        pytest.fail('Warm geometry loading opened a mesh')

    monkeypatch.setattr(trimesh, 'load_scene', unexpected_mesh_load)
    warm = load_geometry(cache, field_dir, cone_path)
    assert warm == geometry
    options = LayoutOptions(count=12, robot_length=1., robot_width=.6, seed=73)
    first = generate_layouts(options, geometry, tmp_path / 'first')
    second = generate_layouts(options, warm, tmp_path / 'second', name='practice')
    documents = sorted(first.glob('*.json'))
    assert len(documents) == 12
    assert sorted(path.name for path in second.glob('*.json')) == [f'practice-{index:06d}.json' for index in range(1, 13)]
    counts: set[int] = set()
    variants: set[tuple[str, float]] = set()
    obstacle = np.array([[2.81, 2.81], [4.81, 2.81], [4.81, 4.81], [2.81, 4.81]], dtype=np.float32)
    poses: set[Vec3] = set()
    robot_counts: set[int] = set()
    alliances: set[str] = set()
    for document in documents:
        assert document.read_bytes() == (second / document.name.replace('layout-', 'practice-', 1)).read_bytes()
        layout = Layout.model_validate_json(document.read_bytes())
        poses.add(layout.robot_pose)
        robot_counts.add(len(layout.other_robots))
        alliances.update(robot.alliance for robot in layout.other_robots)
        counts.add(len(layout.gamepieces))
        circles: list[tuple[float, float, float]] = []
        for piece in layout.gamepieces:
            x, y, z = piece.position
            footprints = geometry.piece(piece.kind).footprints
            pitch = piece.rotation[1]
            assert pitch in (0, 90)
            variants.add((piece.kind, pitch))
            footprint = footprints[int(pitch / 90)]
            assert z == footprint.height_m
            radius = footprint.radius_m
            assert radius < x < 7.62 - radius and radius < y < 7.62 - radius
            assert cv2.pointPolygonTest(obstacle, (x, y), True) < -radius
            circles.append((x, y, radius))
        for (x, y, radius), (px, py, other_radius) in combinations(circles, 2):
            assert hypot(x - px, y - py) > radius + other_radius

        for x, y, theta in [layout.robot_pose]:
            angle = radians(theta)
            corners = np.array([(x + dx * cos(angle) - dy * sin(angle),
                                 y + dx * sin(angle) + dy * cos(angle))
                                for dx, dy in [(-.5, -.3), (.5, -.3), (.5, .3), (-.5, .3)]],
                               dtype=np.float32)
            assert np.all((corners > 0) & (corners < 7.62))
            assert cv2.intersectConvexConvex(corners, obstacle)[0] == 0
            for px, py, radius in circles:
                assert cv2.pointPolygonTest(corners, (px, py), True) < -radius
        robot_rectangles = [((layout.robot_pose[0], layout.robot_pose[1]), (1., .6), layout.robot_pose[2])]
        for robot in layout.other_robots:
            x, y, yaw = robot.pose
            shape = ROBOTS[robot.model]
            rectangle = ((x, y), (2 * shape.half_length, 2 * shape.half_width), yaw)
            corners = cv2.boxPoints(rectangle)
            assert np.all((corners > 0) & (corners < 7.62))
            assert cv2.intersectConvexConvex(corners, obstacle)[0] == 0
            assert all(cv2.intersectConvexConvex(corners, cv2.boxPoints(other))[0] == 0
                       for other in robot_rectangles)
            assert all(cv2.pointPolygonTest(corners, (px, py), True) < -radius
                       for px, py, radius in circles)
            robot_rectangles.append(rectangle)
        pose = camera_pose(Scene(robot_xy_heading=layout.robot_pose))
        assert pose[2, 3] == pytest.approx(.3434)
    assert len(poses) == 12
    assert robot_counts == {0, 1, 2}
    assert alliances == {'red', 'blue'}
    assert len(counts) > 1
    assert variants == {('cone', 0), ('cone', 90), ('cube', 0), ('cube', 90)}

    max_distance = 5.
    visible_options = LayoutOptions(count=6, seed=73, min_visible=2, max_distance=max_distance)
    landmarks = LayoutKeypoints(
        cone=[Keypoint(name='top', position=(0, 0, -.35)),
              *[Keypoint(name='corner', position=(x, y, .05)) for x in (-.1, .1) for y in (-.1, .1)]],
        cube=[Keypoint(name='corner', position=(x, y, z))
              for x in (-.125, .125) for y in (-.125, .125) for z in (-.125, .125)])
    visible = generate_layouts(visible_options, warm, tmp_path / 'visible', landmarks)
    repeated = generate_layouts(visible_options, warm, tmp_path / 'visible-repeated', landmarks)
    for document in sorted(visible.glob('*.json')):
        assert document.read_bytes() == (repeated / document.name).read_bytes()
        layout = Layout.model_validate_json(document.read_bytes())
        visibility = layout_visibility(warm, layout.gamepieces, landmarks, max_distance=max_distance)
        assert visibility.meets_minimum(
            layout.robot_pose, 2, extra_obstacles=tuple(ROBOTS[robot.model].world_bounds(robot)
                                                       for robot in layout.other_robots),
        )
        centers = [world_points([warm.piece(piece.kind).center], piece.position, piece.rotation,
                                stock_piece(piece.kind).import_rotation)[0]
                   for piece in layout.gamepieces]
        x, y = camera_pose(Scene(robot_xy_heading=layout.robot_pose))[:2, 3]
        assert sum(hypot(center[0] - x, center[1] - y) <= max_distance for center in centers) >= 2

    coral_dir = generate_layouts(LayoutOptions(count=3, seed=73, kinds=('coral',)),
                                 geometry, tmp_path / 'coral')
    coral_pieces = [piece for document in coral_dir.glob('*.json')
                    for piece in Layout.model_validate_json(document.read_bytes()).gamepieces]
    assert {(piece.kind, piece.rotation[1]) for piece in coral_pieces} == {('coral', 0), ('coral', 90)}
    with pytest.raises(ValueError, match='nonempty subset'):
        LayoutOptions(kinds=())

    empty_dir = generate_layouts(LayoutOptions(piece_count_mean=0, piece_count_std=0, seed=73),
                                 geometry, tmp_path / 'empty')
    assert Layout.model_validate_json(next(empty_dir.glob('*.json')).read_bytes()).gamepieces == []
    impossible = tmp_path / 'impossible'
    with pytest.raises(ValueError, match='Layout 1: could not place the robot pose'):
        generate_layouts(LayoutOptions(robot_length=100), geometry, impossible)
    assert not impossible.exists()


def test_left_camera_visibility() -> None:
    from simulation_renderer.camera import robot_camera_pose
    from simulation_renderer.model import Vec3, default_calibration
    from simulation_renderer.visibility import LeftCameraVisibility, SightTarget

    pose: Vec3 = (2, 3, 20)
    camera = robot_camera_pose(pose, default_calibration())

    def target(forward: float, left: float, up: float) -> SightTarget:
        point = camera[:3, :3] @ np.array([forward, left, up]) + camera[:3, 3]
        x, y, z = (float(v) for v in point)
        return SightTarget(point.reshape(1, 3), ((x - .05, y - .05, z - .05),
                                                  (x + .05, y + .05, z + .05)), (x, y, z))

    near, far = target(2, 0, 0), target(4, 0, 0)
    outside = [target(-2, 0, 0), target(4, 3, 0), target(4, 0, 2)]
    assert LeftCameraVisibility([], [far, *outside]).meets_minimum(pose, 1)
    assert not LeftCameraVisibility([], outside).meets_minimum(pose, 1)
    assert not LeftCameraVisibility([near.bounds], [far]).meets_minimum(pose, 1)
    assert not LeftCameraVisibility([], [near, far]).meets_minimum(pose, 2)
    assert LeftCameraVisibility([], [near, target(4, 1, 0)]).meets_minimum(pose, 2)
    in_frame = [target(4, side, 0).points for side in (0, .25, .5, .75, 1)]
    clipped = [target(4, 4, height).points for height in (0, .25, .5, .75)]
    four = SightTarget(np.concatenate(in_frame[:4] + clipped), far.bounds, far.center)
    five = SightTarget(np.concatenate(in_frame + clipped[:3]), far.bounds, far.center)
    assert not LeftCameraVisibility([], [four]).meets_minimum(pose, 1)
    assert LeftCameraVisibility([], [five]).meets_minimum(pose, 1)
    assert not LeftCameraVisibility([], [near, five]).meets_minimum(pose, 2)
    x, y, z = camera[:3, 3]
    cx, cy, cz = five.center
    distance = hypot(cx - x, cy - y)
    assert cz != z
    assert LeftCameraVisibility([], [five], max_distance=distance).meets_minimum(pose, 1)
    assert not LeftCameraVisibility([], [five], max_distance=distance - .01).meets_minimum(pose, 1)
    with pytest.raises(ValueError, match='fixed gamepiece count'):
        LayoutOptions(piece_count_mean=1, piece_count_std=0, min_visible=2)
