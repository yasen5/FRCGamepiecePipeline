"""Generate compact JSON layouts in blue-origin field coordinates."""
from dataclasses import dataclass
from hashlib import sha256
from math import atan2, cos, hypot, isfinite, radians, sin
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from typing import Iterator, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import Field, PositiveFloat, ValidationError

from .camera import robot_camera_pose, transform
from .field import FieldConfig
from .keypoints import LayoutKeypoints, mesh_center, world_points
from .model import CUBE_IMPORT_ROTATION, PIECE_KINDS, Calibration, OtherRobot, PieceKind, Record, Vec3, default_calibration, stock_piece
from .paths import CONE_PATH, CORAL_PATH, CUBE_PATH, FIELD_DIR, output_name
from .robots import ROBOTS
from .visibility import Bounds3D, LeftCameraVisibility, SightTarget

BoundsXY = tuple[float, float, float, float]
MAX_ATTEMPTS = 1000
MAX_LAYOUT_ATTEMPTS = 20
__all__ = ['CUBE_IMPORT_ROTATION', 'Layout', 'LayoutGeometry', 'LayoutOptions', 'GamepiecePose',
           'generate_layouts', 'iter_layouts', 'layout_visibility', 'load_geometry']


class GamepiecePose(Record):
    kind: PieceKind
    position: Vec3
    rotation: Vec3


class Layout(Record):
    """Gamepieces, camera robot pose, and up to two visible-scene robot models."""
    version: Literal[2] = 2
    gamepieces: list[GamepiecePose]
    robot_pose: Vec3
    other_robots: list[OtherRobot] = Field(default_factory=list, max_length=2)


class PieceFootprint(Record):
    height_m: float
    radius_m: PositiveFloat
    bounds: Bounds3D


class PieceGeometry(Record):
    """Upright (pitch 0) and fallen (pitch 90) footprints, and the mesh-local bounding-box center."""
    footprints: tuple[PieceFootprint, PieceFootprint]
    center: Vec3


class LayoutGeometry(Record):
    field_size_m: tuple[PositiveFloat, PositiveFloat]
    obstacles: list[BoundsXY]
    occluders: list[Bounds3D]
    pieces: dict[PieceKind, PieceGeometry]

    def piece(self, kind: PieceKind) -> PieceGeometry:
        return self.pieces[kind]


@dataclass(frozen=True)
class LayoutOptions:
    count: int = 1  # number of layouts, each with its own gamepiece arrangement and robot pose
    piece_count_mean: float = 8
    piece_count_std: float = 3
    robot_length: float = .8
    robot_width: float = .8
    seed: int | None = None
    min_visible: int = 0
    max_distance: float | None = None
    kinds: tuple[PieceKind, ...] = ('cone', 'cube')
    # Camera used for the visibility check; None is the default left camera.
    calibration: Calibration | None = None
    max_other_robots: int = 2
    fallen_probability: float = .9

    def __post_init__(self) -> None:
        if not self.kinds or any(kind not in PIECE_KINDS for kind in self.kinds):
            raise ValueError(f'Gamepiece kinds must be a nonempty subset of {", ".join(PIECE_KINDS)}')
        if self.max_other_robots not in (0, 1, 2):
            raise ValueError('Maximum other robots must be 0, 1, or 2')
        if not 0 <= self.fallen_probability <= 1:
            raise ValueError('Fallen probability must be in [0, 1]')
        if self.min_visible < 0:
            raise ValueError('Minimum visible gamepieces must be nonnegative')
        if self.max_distance is not None and (not isfinite(self.max_distance) or self.max_distance < 0):
            raise ValueError('--max-distance must be finite and nonnegative')
        if self.count < 1:
            raise ValueError('Layout count must be positive')
        for value in (self.robot_length, self.robot_width):
            if not isfinite(value) or value <= 0:
                raise ValueError('Robot dimensions must be finite and positive')
        for value in (self.piece_count_mean, self.piece_count_std):
            if not isfinite(value) or value < 0:
                raise ValueError('Piece count mean and standard deviation must be finite and nonnegative')
        if self.piece_count_std == 0 and round(self.piece_count_mean) < self.min_visible:
            raise ValueError('The fixed gamepiece count is smaller than the minimum visibility requirement')


def _preprocess(config_path: Path, field_path: Path, meshes: dict[PieceKind, Path]) -> LayoutGeometry:
    import trimesh

    from .interaction import vertices

    config = FieldConfig.model_validate_json(config_path.read_bytes())
    width, height = config.size_m
    field_pose = config.world_transform()
    model = trimesh.load_scene(field_path)
    nodes = list(model.graph.nodes_geometry)
    staged = config.staged_nodes(nodes)
    obstacles: list[BoundsXY] = []
    occluders: list[Bounds3D] = []
    for node in nodes:
        if node in staged:
            continue
        node_pose, name = model.graph[node]
        mesh = model.geometry[name]
        if not isinstance(mesh, trimesh.Trimesh):
            raise ValueError(f'Expected triangle mesh for field node {node}')
        pose = field_pose @ node_pose
        world = np.asarray(mesh.vertices, dtype=np.float64) @ pose[:3, :3].T + pose[:3, 3]
        low, high = world.min(axis=0), world.max(axis=0)
        # Ignore the carpet and thin floor markings at the nominal ground plane.
        if high[2] <= .0033:
            continue
        occluders.append((_vec3(low), _vec3(high)))
        if high[0] < 0 or high[1] < 0 or low[0] > width or low[1] > height:
            continue
        obstacles.append((float(low[0]), float(low[1]), float(high[0]), float(high[1])))

    def footprints(points: NDArray[np.float64], import_rotation: Vec3) -> tuple[PieceFootprint, PieceFootprint]:
        correction = transform((0, 0, 0), import_rotation)
        results: list[PieceFootprint] = []
        for pitch in (0., 90.):
            pose = transform((0, 0, 0), (0, pitch, 0)) @ correction
            rotated = points @ pose[:3, :3].T
            results.append(PieceFootprint(height_m=-float(rotated[:, 2].min()),
                                          radius_m=float(np.linalg.norm(rotated[:, :2], axis=1).max()),
                                          bounds=(_vec3(rotated.min(axis=0)), _vec3(rotated.max(axis=0)))))
        return results[0], results[1]

    pieces: dict[PieceKind, PieceGeometry] = {}
    for kind, path in meshes.items():
        points = vertices(str(path), path.stat().st_mtime_ns)
        pieces[kind] = PieceGeometry(footprints=footprints(points, stock_piece(kind).import_rotation),
                                     center=mesh_center(points))
    return LayoutGeometry(field_size_m=(width, height), obstacles=obstacles, occluders=occluders, pieces=pieces)


def load_geometry(cache_dir: Path, field_dir: Path = FIELD_DIR,
                  cone_path: Path = CONE_PATH, coral_path: Path = CORAL_PATH) -> LayoutGeometry:
    config = field_dir / 'config.json'
    field = field_dir / 'model.glb'
    meshes: dict[PieceKind, Path] = {'cone': cone_path, 'cube': field_dir / CUBE_PATH.name, 'coral': coral_path}
    key = sha256(b'layout-geometry-v4')
    for asset in (config, field, *meshes.values()):
        info = asset.stat()
        key.update(repr((str(asset.resolve()), info.st_size, info.st_mtime_ns, info.st_ctime_ns)).encode())
    cache = cache_dir / f'layout-geometry-{key.hexdigest()}.json'
    try:
        return LayoutGeometry.model_validate_json(cache.read_bytes())
    except (FileNotFoundError, ValidationError):
        geometry = _preprocess(config, field, meshes)
        cache_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache_dir) as temporary:
            staged = Path(temporary) / cache.name
            staged.write_text(geometry.model_dump_json())
            staged.replace(cache)
        return geometry


class _Field:
    def __init__(self, geometry: LayoutGeometry) -> None:
        self.width, self.height = geometry.field_size_m
        boxes = np.asarray(geometry.obstacles, dtype=np.float64).reshape(-1, 4)
        self.low_x, self.low_y, self.high_x, self.high_y = boxes.T

    def contains(self, x: float, y: float, extent_x: float, extent_y: float) -> bool:
        return extent_x < x < self.width - extent_x and extent_y < y < self.height - extent_y

    def nearby(self, x: float, y: float, extent_x: float, extent_y: float) -> NDArray[np.bool_]:
        return ((self.low_x <= x + extent_x) & (self.high_x >= x - extent_x)
                & (self.low_y <= y + extent_y) & (self.high_y >= y - extent_y))

    def circle_is_clear(self, x: float, y: float, radius: float) -> bool:
        if not self.contains(x, y, radius, radius):
            return False
        near = self.nearby(x, y, radius, radius)
        dx = np.maximum(self.low_x[near] - x, x - self.high_x[near]).clip(min=0)
        dy = np.maximum(self.low_y[near] - y, y - self.high_y[near]).clip(min=0)
        return not np.any(dx * dx + dy * dy <= radius * radius)

    def robot_is_clear(self, pose: Vec3, half_length: float, half_width: float,
                       pieces: list[tuple[float, float, float]]) -> bool:
        x, y, yaw = pose
        c, s = cos(radians(yaw)), sin(radians(yaw))
        extent_x = abs(c) * half_length + abs(s) * half_width
        extent_y = abs(s) * half_length + abs(c) * half_width
        if not self.contains(x, y, extent_x, extent_y):
            return False

        # The broad phase tests the field axes. The remaining separating axes
        # are the robot's forward and left directions.
        near = self.nearby(x, y, extent_x, extent_y)
        lo_x, hi_x = self.low_x[near], self.high_x[near]
        lo_y, hi_y = self.low_y[near], self.high_y[near]
        dx, dy = (lo_x + hi_x) / 2 - x, (lo_y + hi_y) / 2 - y
        bx, by = (hi_x - lo_x) / 2, (hi_y - lo_y) / 2
        if np.any((np.abs(dx * c + dy * s) <= half_length + bx * abs(c) + by * abs(s))
                  & (np.abs(-dx * s + dy * c) <= half_width + bx * abs(s) + by * abs(c))):
            return False

        for px, py, radius in pieces:
            offset_x, offset_y = px - x, py - y
            forward = max(0., abs(offset_x * c + offset_y * s) - half_length)
            left = max(0., abs(-offset_x * s + offset_y * c) - half_width)
            if forward * forward + left * left <= radius * radius:
                return False
        return True


def _vec3(values: NDArray[np.float64]) -> Vec3:
    return float(values[0]), float(values[1]), float(values[2])


def layout_visibility(geometry: LayoutGeometry, gamepieces: list[GamepiecePose],
                      keypoints: LayoutKeypoints | None = None, *,
                      max_distance: float | None = None,
                      calibration: Calibration | None = None) -> LeftCameraVisibility:
    targets: list[SightTarget] = []
    for piece in gamepieces:
        shape = geometry.piece(piece.kind)
        footprint = shape.footprints[int(piece.rotation[1] == 90)]
        pose = transform(piece.position, (0, 0, piece.rotation[2]))
        rotation, translation = pose[:3, :3], pose[:3, 3]
        low, high = np.asarray(footprint.bounds, dtype=np.float64)
        bounds_center = (low + high) / 2 @ rotation.T + translation
        half_extent = (high - low) / 2 @ np.abs(rotation).T
        canonical_points = [shape.center]
        if keypoints is not None:
            canonical_points.extend(point.position for point in keypoints.for_kind(piece.kind))
        correction = stock_piece(piece.kind).import_rotation
        points = world_points(canonical_points, piece.position, piece.rotation, correction)
        bounds = (_vec3(bounds_center - half_extent), _vec3(bounds_center + half_extent))
        targets.append(SightTarget(points if keypoints is None else points[1:], bounds, _vec3(points[0])))
    return LeftCameraVisibility(geometry.occluders, targets, max_distance=max_distance, calibration=calibration)


def _sample_other_robots(count: int, observer: Vec3, options: LayoutOptions, field: _Field,
                         pieces: list[tuple[float, float, float]], rng: Random,
                         visibility: LeftCameraVisibility | None) -> list[OtherRobot] | None:
    if not count:
        return []
    camera = robot_camera_pose(observer, options.calibration or default_calibration())
    heading = atan2(float(camera[1, 0]), float(camera[0, 0]))
    camera_x, camera_y = float(camera[0, 3]), float(camera[1, 3])
    occupied = [*pieces, (observer[0], observer[1], hypot(options.robot_length, options.robot_width) / 2)]
    robots: list[OtherRobot] = []
    bounds: list[Bounds3D] = []
    for _ in range(count):
        model = rng.choice(tuple(ROBOTS))
        shape = ROBOTS[model]
        alliance = rng.choice(('red', 'blue'))
        number = rng.randrange(1000)
        for attempt in range(MAX_ATTEMPTS):
            if attempt < 64:
                # Favor the camera's forward sector so the extra geometry appears in training frames.
                angle = heading + rng.uniform(-.46, .46)
                distance = rng.uniform(1.7, 7.5)
                x, y = camera_x + distance * cos(angle), camera_y + distance * sin(angle)
            else:
                x, y = rng.random() * field.width, rng.random() * field.height
            pose = (x, y, rng.random() * 360)
            if not field.robot_is_clear(pose, shape.half_length, shape.half_width, occupied):
                continue
            robot = OtherRobot(model=model, pose=pose, alliance=alliance, number=number)
            box = shape.world_bounds(robot)
            if visibility is not None and not visibility.meets_minimum(
                observer, options.min_visible, extra_obstacles=(*bounds, box),
            ):
                continue
            robots.append(robot)
            bounds.append(box)
            occupied.append((x, y, hypot(shape.half_length, shape.half_width)))
            break
        else:
            return None
    return robots


def _sample_layout(index: int, options: LayoutOptions, geometry: LayoutGeometry,
                   field: _Field, rng: Random, robot_rng: Random, keypoints: LayoutKeypoints | None) -> Layout:
    for _ in range(MAX_ATTEMPTS):
        count_draw = rng.gauss(options.piece_count_mean, options.piece_count_std)
        if not isfinite(count_draw):
            raise ValueError(f'Layout {index}: sampled a non-finite gamepiece count')
        count = max(0, round(count_draw))
        if count >= options.min_visible:
            break
    else:
        raise ValueError(f'Layout {index}: could not sample a piece count for minimum visibility {options.min_visible}')

    robot_count = robot_rng.randrange(options.max_other_robots + 1)
    for _ in range(MAX_LAYOUT_ATTEMPTS if options.min_visible else 1):
        layout = _sample_arrangement(index, count, options, geometry, field, rng, keypoints, robot_count, robot_rng)
        if layout is not None:
            return layout
    raise ValueError(f'Layout {index}: could not find a robot pose with '
                     f'at least {options.min_visible} visible gamepieces and {robot_count} other robots')


def _sample_arrangement(index: int, count: int, options: LayoutOptions, geometry: LayoutGeometry,
                        field: _Field, rng: Random, keypoints: LayoutKeypoints | None,
                        robot_count: int, robot_rng: Random) -> Layout | None:
    gamepieces: list[GamepiecePose] = []
    circles: list[tuple[float, float, float]] = []
    for item in range(1, count + 1):
        kind: PieceKind = rng.choice(options.kinds)
        stance = int(rng.random() < options.fallen_probability)
        footprint = geometry.piece(kind).footprints[stance]
        radius = footprint.radius_m
        yaw = rng.random() * 360
        for _ in range(MAX_ATTEMPTS):
            x, y = rng.random() * field.width, rng.random() * field.height
            if field.circle_is_clear(x, y, radius) and all(
                (x - px)**2 + (y - py)**2 > (radius + pr)**2 for px, py, pr in circles
            ):
                circles.append((x, y, radius))
                gamepieces.append(GamepiecePose(kind=kind, position=(x, y, footprint.height_m),
                                                rotation=(0, 90 * stance, yaw)))
                break
        else:
            raise ValueError(f'Layout {index}: could not place gamepiece {item} of {count}')

    visibility = None
    if options.min_visible:
        visibility = layout_visibility(geometry, gamepieces, keypoints, max_distance=options.max_distance,
                                       calibration=options.calibration)
    for _ in range(MAX_ATTEMPTS):
        pose = (rng.random() * field.width, rng.random() * field.height, rng.random() * 360)
        if not field.robot_is_clear(pose, options.robot_length / 2, options.robot_width / 2, circles):
            continue
        if visibility is not None and not visibility.meets_minimum(pose, options.min_visible):
            continue
        robots = _sample_other_robots(robot_count, pose, options, field, circles, robot_rng, visibility)
        if robots is not None:
            return Layout(gamepieces=gamepieces, robot_pose=pose, other_robots=robots)
    if visibility is not None:
        return None
    context = f' and {robot_count} other robots' if robot_count else ''
    raise ValueError(f'Layout {index}: could not place the robot pose{context}')


def iter_layouts(options: LayoutOptions, geometry: LayoutGeometry,
                 keypoints: LayoutKeypoints | None = None) -> Iterator[Layout]:
    """Lazily sample ``options.count`` layouts, so each can be rendered as soon as it exists."""
    if keypoints is not None:
        for kind in options.kinds:
            keypoints.for_kind(kind)
    field = _Field(geometry)
    rng = Random(options.seed)
    robot_rng = Random(None if options.seed is None else f'other-robots:{options.seed}')
    for index in range(1, options.count + 1):
        yield _sample_layout(index, options, geometry, field, rng, robot_rng, keypoints)


def generate_layouts(options: LayoutOptions, geometry: LayoutGeometry, output: Path,
                     keypoints: LayoutKeypoints | None = None, *, name: str = 'layout') -> Path:
    name = output_name(name)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Output directory already exists: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.layouts-', dir=output.parent) as temporary:
        staging = Path(temporary)
        for index, layout in enumerate(iter_layouts(options, geometry, keypoints), start=1):
            (staging / f'{name}-{index:06d}.json').write_text(layout.model_dump_json(indent=2) + '\n')
        staging.rename(output)
    return output
