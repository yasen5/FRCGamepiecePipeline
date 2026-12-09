from __future__ import annotations

import argparse
from os.path import relpath
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from .cli_config import DEFAULT_CONFIG_PATH, load_cli_defaults
from .field_textures import WALL_COLORS
from .model import Calibration, Scene, load_calibration, load_scene
from .paths import RUNTIME_DIR

if TYPE_CHECKING:
    from .keypoints import LayoutKeypoints


def _layout_keypoints(no_keypoints: bool, path: Path | None) -> LayoutKeypoints | None:
    """Load the landmark definitions (default configs/assets.yaml); None when keypoints are disabled."""
    if no_keypoints:
        if path is not None:
            raise ValueError('--no-keypoints cannot be combined with --keypoints-file')
        return None
    from .keypoints import LayoutKeypoints

    return LayoutKeypoints.load(path)


def _calibration(path: Path | None) -> Calibration | None:
    return None if path is None else load_calibration(path)


def _runtime() -> Path:
    runtime = RUNTIME_DIR
    if not runtime.exists():
        target = Path('/mnt/ssd2/tmp_outputs') / f'simulation-renderer-{uuid4().hex}'
        target.mkdir(parents=True)
        try:
            runtime.symlink_to(target, target_is_directory=True)
        except FileExistsError:
            target.rmdir()
            if not runtime.is_dir():
                raise
    return Path(relpath(runtime))


def main() -> None:
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument('--config', type=Path,
                               help=f'YAML whose keys override {relpath(DEFAULT_CONFIG_PATH)} (place before the subcommand)')
    config_args, _ = config_parser.parse_known_args()
    parser = argparse.ArgumentParser(description='FRC field viewer, renderer, and layout generator',
                                     parents=[config_parser])
    try:
        defaults = load_cli_defaults(config_args.config)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('fetch-field', help='Fetch the pinned field assets')
    view = commands.add_parser('view', help='Launch the browser viewer')
    view.add_argument('--scene', type=Path)
    view.add_argument('--host')
    view.add_argument('--port', type=int)
    render = commands.add_parser('render', help='Render one scene')
    render.add_argument('--scene', type=Path)
    render.add_argument('--output', type=Path, help='Output PNG (default: render.png under runtime)')
    render.add_argument('--no-keypoints', '--no_keypoints', action='store_true',
                        help='Skip keypoints and the keypoint manifest; otherwise every gamepiece in the scene JSON must define landmarks')
    generate = commands.add_parser('generate', help='Sample random layouts and render one labeled image per layout')
    generate.add_argument('--config', type=Path, help='YAML overriding the generate defaults, e.g. min_visible')
    generate.add_argument('--count', type=int, help='Number of rendered views')
    generate.add_argument('--piece-count-mean', type=float)
    generate.add_argument('--piece-count-std', type=float)
    generate.add_argument('--robot-length', type=float, help='Bumper-to-bumper length in meters')
    generate.add_argument('--robot-width', type=float, help='Bumper-to-bumper width in meters')
    generate.add_argument('--seed', type=int)
    generate.add_argument('--min-visible', '--min_visible', type=int,
                          help='Minimum gamepieces with a visible majority of points in every camera view')
    generate.add_argument('--max-distance', type=float, metavar='METERS',
                          help='Maximum XY distance from the camera to a counted gamepiece center')
    generate.add_argument('--kinds',
                          help='Comma-separated gamepiece kinds to sample with equal probability (cone, cube, coral)')
    generate.add_argument('--output', type=Path, help='New output directory (default: fresh directory under runtime)')
    generate.add_argument('--name', help='Filename prefix for rendered images and their labels')
    generate.add_argument('--dataset-name', help='Filename stem for the dataset YAML')
    generate.add_argument('--manifest-name', help='Filename stem for the keypoint JSON manifest')
    generate.add_argument('--val-fraction', type=float,
                          help='Fraction of views, taken from the end, written to the val split')
    generate.add_argument('--no-keypoints', '--no_keypoints', action='store_true',
                          help='Ignore keypoints entirely: write only boxes and the detection dataset')
    generate.add_argument('--keypoints-file', type=Path,
                          help='YAML/JSON landmark definitions overriding configs/assets.yaml')
    generate.add_argument('--validation', action='store_true',
                          help='Also write copies of the images with boxes and keypoints drawn under validation/')
    generate.add_argument('--calibration', type=Path,
                          help='frc971/cos camera JSON for the robot camera (default: the left AprilTag camera)')
    generate.add_argument('--field-appearance', choices=('stock', 'varied', *WALL_COLORS),
                          help='Stock field or plywood walls; varied cycles through wood tones')
    generate.add_argument('--plywood-probability', type=float,
                          help='Probability of applying the selected plywood wall treatment (0–1)')
    generate.add_argument('--camera-effects', action=argparse.BooleanOptionalAction,
                          help='Simulate optical blur, sensor noise, and streak glare')
    generate.add_argument('--samples-per-pixel', type=int, help='Ray-tracing samples per pixel (64–1024)')
    for name, command in commands.choices.items():
        if (section := defaults.for_command(name)) is not None:
            command.set_defaults(**section.model_dump())
    args = parser.parse_args()
    if args.command == 'fetch-field':
        from .assets import fetch_field
        print(fetch_field())
        return
    if args.command == 'generate':
        from .layout_render import render_layouts
        from .layouts import LayoutOptions, iter_layouts, load_geometry
        from .model import PIECE_KINDS, PieceKind

        try:
            keypoints = _layout_keypoints(args.no_keypoints, args.keypoints_file)
            requested: list[str] = [kind.strip() for kind in args.kinds.split(',') if kind.strip()]
            kinds: tuple[PieceKind, ...] = tuple(kind for kind in PIECE_KINDS if kind in requested)
            if unknown := set(requested) - set(kinds):
                raise ValueError(f'Unknown gamepiece kinds: {", ".join(sorted(unknown))}')
            calibration = _calibration(args.calibration)
            options = LayoutOptions(kinds=kinds, count=args.count,
                                    piece_count_mean=args.piece_count_mean, piece_count_std=args.piece_count_std,
                                    robot_length=args.robot_length, robot_width=args.robot_width, seed=args.seed,
                                    min_visible=args.min_visible, max_distance=args.max_distance,
                                    calibration=calibration)
            runtime = _runtime()
            destination = args.output or runtime / f'dataset-{uuid4().hex}'
            layouts = iter_layouts(options, load_geometry(runtime), keypoints)
            print(render_layouts(layouts, options.count, destination, keypoints, kinds, name=args.name,
                                 dataset_name=args.dataset_name, manifest_name=args.manifest_name,
                                 calibration=calibration, val_fraction=args.val_fraction, validation=args.validation,
                                 field_appearance=args.field_appearance, samples_per_pixel=args.samples_per_pixel,
                                 plywood_probability=args.plywood_probability, camera_effects=args.camera_effects,
                                 seed=args.seed))
        except (OSError, ValueError, RuntimeError) as error:
            generate.error(str(error))
        return
    _runtime()
    if args.command == 'view':
        from .app import launch
        state = load_scene(args.scene) if args.scene else Scene()
        launch(state, args.host, args.port)
    else:
        from .camera import ImageProjector
        from .keypoints import KeypointManifest, SceneLandmarks
        from .renderer import RenderService

        try:
            destination: Path = args.output or Path(relpath(RUNTIME_DIR / 'render.png'))
            state = load_scene(args.scene) if args.scene else Scene()
            calibration = state.calibration
            if calibration is None:
                raise ValueError('Load a combined camera JSON to render the robot camera')
            manifest: KeypointManifest | None = None
            if not args.no_keypoints:
                landmarks = SceneLandmarks.from_scene(state)
                classes = sorted({name for _, name in landmarks.labels})
                image = landmarks.annotate(state, ImageProjector(calibration, state.distortion), destination.name,
                                           {name: index for index, name in enumerate(classes)})
                manifest = KeypointManifest(classes=classes, images=[image])
            service = RenderService()
            try:
                service.executor.submit(service.export, state, destination).result()
            finally:
                service.executor.shutdown()
            if manifest is not None:
                manifest.write(destination.with_suffix('.keypoints.json'))
            print(destination)
        except (OSError, ValueError, RuntimeError) as error:
            render.error(str(error))


if __name__ == '__main__':
    main()
