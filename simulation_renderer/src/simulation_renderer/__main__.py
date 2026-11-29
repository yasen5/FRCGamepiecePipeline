from __future__ import annotations

import argparse
from os.path import relpath
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from .cli_config import DEFAULT_CONFIG_PATH, load_cli_defaults
from .model import Scene, load_scene
from .paths import RUNTIME_DIR

if TYPE_CHECKING:
    from .keypoints import LayoutKeypoints


def _layout_keypoints(named: bool, path: Path | None) -> LayoutKeypoints | None:
    if named != (path is not None):
        raise ValueError('--keypoints and --keypoints-file must be used together')
    if path is None:
        return None
    from .keypoints import LayoutKeypoints

    try:
        return LayoutKeypoints.model_validate_json(path.read_bytes())
    except ValueError as error:
        raise ValueError(f'Invalid keypoint definitions {path}: {error}') from error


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
    render.add_argument('--keypoints', action='store_true', help='Use gamepiece landmarks from the scene JSON')
    generate = commands.add_parser('generate-layouts', help='Generate one JSON layout per batch')
    generate.add_argument('--batch-size', type=int, required=True, help='Robot poses per layout')
    generate.add_argument('--num-batches', type=int)
    generate.add_argument('--piece-count-mean', type=float)
    generate.add_argument('--piece-count-std', type=float)
    generate.add_argument('--robot-length', type=float, help='Bumper-to-bumper length in meters')
    generate.add_argument('--robot-width', type=float, help='Bumper-to-bumper width in meters')
    generate.add_argument('--seed', type=int)
    generate.add_argument('--min-visible', '--min_visible', type=int,
                          help='Minimum gamepieces with a visible majority of points in every left-camera view')
    generate.add_argument('--max-distance', type=float, metavar='METERS',
                          help='Maximum XY distance from the left camera to a counted gamepiece center')
    generate.add_argument('--kinds',
                          help='Comma-separated gamepiece kinds to sample with equal probability (cone, cube, coral)')
    generate.add_argument('--output', type=Path, help='New output directory (default: fresh directory under runtime)')
    generate.add_argument('--name', help='Filename prefix for numbered layout JSON files')
    batch_render = commands.add_parser('render-layouts', help='Render all robot poses in generated layouts')
    batch_render.add_argument('--layouts', type=Path, required=True)
    batch_render.add_argument('--output', type=Path, required=True)
    batch_render.add_argument('--name', help='Filename prefix for rendered images and their labels')
    batch_render.add_argument('--dataset-name', help='Filename stem for the dataset YAML')
    batch_render.add_argument('--manifest-name', help='Filename stem for the keypoint JSON manifest')
    for command in (generate, batch_render):
        command.add_argument('--keypoints', action='store_true', help='Use named landmarks instead of mesh centers')
        command.add_argument('--keypoints-file', type=Path, help='JSON with cone and cube landmark definitions')
    for name, command in commands.choices.items():
        if (section := defaults.for_command(name)) is not None:
            command.set_defaults(**section.model_dump())
    args = parser.parse_args()
    if args.command == 'fetch-field':
        from .assets import fetch_field
        print(fetch_field())
        return
    if args.command == 'generate-layouts':
        from .layouts import LayoutOptions, generate_layouts, load_geometry
        from .model import PIECE_KINDS, PieceKind

        try:
            keypoints = _layout_keypoints(args.keypoints, args.keypoints_file)
            requested: list[str] = [kind.strip() for kind in args.kinds.split(',') if kind.strip()]
            kinds: tuple[PieceKind, ...] = tuple(kind for kind in PIECE_KINDS if kind in requested)
            if unknown := set(requested) - set(kinds):
                raise ValueError(f'Unknown gamepiece kinds: {", ".join(sorted(unknown))}')
            options = LayoutOptions(kinds=kinds, batch_size=args.batch_size, num_batches=args.num_batches,
                                    piece_count_mean=args.piece_count_mean, piece_count_std=args.piece_count_std,
                                    robot_length=args.robot_length, robot_width=args.robot_width, seed=args.seed,
                                    min_visible=args.min_visible, max_distance=args.max_distance)
            runtime = _runtime()
            destination = args.output or runtime / f'gamepiece-layouts-{uuid4().hex}'
            print(generate_layouts(options, load_geometry(runtime), destination, keypoints, name=args.name))
        except (OSError, ValueError) as error:
            generate.error(str(error))
        return
    _runtime()
    if args.command == 'render-layouts':
        from .batch_render import render_layouts
        try:
            keypoints = _layout_keypoints(args.keypoints, args.keypoints_file)
            print(render_layouts(args.layouts, args.output, keypoints, name=args.name,
                                 dataset_name=args.dataset_name, manifest_name=args.manifest_name))
        except (OSError, ValueError, RuntimeError) as error:
            batch_render.error(str(error))
        return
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
            landmarks = SceneLandmarks.from_scene(state, named=args.keypoints)
            classes = sorted({name for _, name in landmarks.labels}) if args.keypoints else ['center']
            image = landmarks.annotate(state, ImageProjector(calibration, state.distortion), destination.name,
                                       {name: index for index, name in enumerate(classes)})
            manifest = KeypointManifest(classes=classes, images=[image])
            service = RenderService()
            try:
                service.executor.submit(service.export, state, destination).result()
            finally:
                service.executor.shutdown()
            manifest.write(destination.with_suffix('.keypoints.json'))
            print(destination)
        except (OSError, ValueError, RuntimeError) as error:
            render.error(str(error))


if __name__ == '__main__':
    main()
