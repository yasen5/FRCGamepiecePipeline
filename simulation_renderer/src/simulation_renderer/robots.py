"""Stock Reefscape CAD meshes and fitted bumper geometry."""
from dataclasses import dataclass
from math import cos, radians, sin
from pathlib import Path
from tempfile import TemporaryDirectory

import trimesh

from .bumper import Fit, build, number_mesh
from .model import OtherRobot, RobotModel
from .paths import ASSETS_DIR, GENERATED_ASSETS_DIR
from .visibility import Bounds3D

MODEL_DIR = ASSETS_DIR / 'robots'


@dataclass(frozen=True)
class RobotGeometry:
    bumper: Fit
    # Enclosing dimensions from the CAD origin, in meters, including protruding mechanisms.
    cad_half_length: float
    cad_half_width: float
    height: float

    @property
    def half_length(self) -> float:
        return max(self.cad_half_length, abs(self.bumper.center_x) + self.bumper.length / 2 + self.bumper.depth)

    @property
    def half_width(self) -> float:
        return max(self.cad_half_width, abs(self.bumper.center_z) + self.bumper.width / 2 + self.bumper.depth)

    def world_bounds(self, robot: OtherRobot) -> Bounds3D:
        x, y, yaw = robot.pose
        c, s = abs(cos(radians(yaw))), abs(sin(radians(yaw)))
        dx = c * self.half_length + s * self.half_width
        dy = s * self.half_length + c * self.half_width
        return (x - dx, y - dy, 0.), (x + dx, y + dy, self.height)


ROBOTS: dict[RobotModel, RobotGeometry] = {
    'redundancy-190': RobotGeometry(Fit(.718, .752, center_z=-.017), .356, .390, 1.061),
    'relay-3005': RobotGeometry(Fit(.750, .756, center_z=-.002), .531, .375, 1.038),
    'spectre-2910': RobotGeometry(Fit(.718, .666), .607, .331, 2.074),
    'subzero-1778': RobotGeometry(Fit(.756, .757, bottom=.037), .652, .375, 1.036),
    'taiyaki-5940': RobotGeometry(Fit(.759, .764, bottom=.038, height=.104, depth=.062), .701, .380, 1.055),
    'wisp-422': RobotGeometry(Fit(.724, .730, center_x=.006), .367, .363, .952),
}


def model_path(model: RobotModel) -> Path:
    return MODEL_DIR / f'{model}.glb'


def check_robot_assets() -> None:
    missing = [path.name for model in ROBOTS if not (path := model_path(model)).is_file()]
    if missing:
        raise FileNotFoundError(f'Missing robot GLBs in {MODEL_DIR}: {", ".join(missing)}')


def bumper_path(robot: OtherRobot) -> Path:
    """Export a deterministic asset once, safely shared between renderer processes."""
    path = GENERATED_ASSETS_DIR / 'numbered-bumpers-v1' / f'{robot.model}-{robot.alliance}-{robot.number}.glb'
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        fit = ROBOTS[robot.model].bumper
        bumper = trimesh.Scene()
        bumper.add_geometry(build(fit, robot.alliance), geom_name='bumper-fabric')
        bumper.add_geometry(number_mesh(fit, robot.number), geom_name='bumper-number')
        with TemporaryDirectory(dir=path.parent) as directory:
            pending = Path(directory) / path.name
            bumper.export(pending)
            pending.replace(path)
    return path
