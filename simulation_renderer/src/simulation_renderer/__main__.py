from __future__ import annotations

import argparse
from os.path import relpath
from pathlib import Path
from uuid import uuid4

from .cli_config import DEFAULT_CONFIG_PATH, GenerateDefaults, load_cli_defaults
from .field_textures import WALL_COLORS
from .model import Scene, load_scene
from .paths import LAYOUT_CACHE_DIR, RUNTIME_DIR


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
    parser = argparse.ArgumentParser(description='Offline FRC scene renderer and dataset generator',
                                     parents=[config_parser])
    try:
        defaults = load_cli_defaults(config_args.config)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('fetch-field', help='Fetch the pinned field assets')
    render = commands.add_parser('render', help='Render one scene')
    render.add_argument('--scene', type=Path)
    render.add_argument('--robot-z-m', type=float, help='Robot origin height above the field floor in meters')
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
    generate.add_argument('--max-other-robots', type=int, choices=(0, 1, 2),
                          help='Sample zero through this many other robots per frame')
    generate.add_argument('--seed', type=int)
    generate.add_argument('--min-visible', '--min_visible', type=int,
                          help='Minimum gamepieces with a visible majority of points in every camera view')
    generate.add_argument('--max-distance', type=float, metavar='METERS',
                          help='Maximum XY distance from the camera to a counted gamepiece center')
    generate.add_argument('--kinds',
                          help='Comma-separated gamepiece kinds to sample with equal probability (cone, cube, coral)')
    generate.add_argument('--fallen-probability', type=float,
                          help='Probability that a sampled gamepiece is fallen (default: 0.9)')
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
    generate.add_argument('--robot-z-m', type=float, help='Robot origin height above the field floor in meters')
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
        from .layouts import iter_layouts, load_geometry
        from .robots import check_robot_assets

        try:
            settings = GenerateDefaults.model_validate({key: getattr(args, key) for key in GenerateDefaults.model_fields})
            options, keypoints = settings.layout_inputs()
            if options.max_other_robots:
                check_robot_assets()
            runtime = _runtime()
            destination = settings.output or runtime / f'dataset-{uuid4().hex}'
            layouts = iter_layouts(options, load_geometry(LAYOUT_CACHE_DIR), keypoints)
            print(render_layouts(layouts, options.count, destination, keypoints, options.kinds, name=settings.name,
                                 dataset_name=settings.dataset_name, manifest_name=settings.manifest_name,
                                 calibration=options.calibration, val_fraction=settings.val_fraction,
                                 validation=settings.validation, field_appearance=settings.field_appearance,
                                 samples_per_pixel=settings.samples_per_pixel,
                                 plywood_probability=settings.plywood_probability, camera_effects=settings.camera_effects,
                                 seed=settings.seed, camera_effect_ranges=settings.camera_effect_ranges))
        except (OSError, ValueError, RuntimeError) as error:
            generate.error(str(error))
        return
    _runtime()
    from .camera import ImageProjector
    from .keypoints import KeypointManifest, SceneLandmarks
    from .renderer import RenderService

    try:
        destination: Path = args.output or Path(relpath(RUNTIME_DIR / 'render.png'))
        state = load_scene(args.scene) if args.scene else Scene()
        calibration = state.calibration
        if calibration is None:
            raise ValueError('Load a combined camera JSON to render the robot camera')
        if args.robot_z_m is not None:
            calibration.robot_z_m = args.robot_z_m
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
