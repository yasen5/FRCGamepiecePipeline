"""Render generated layout files, one image per layout, with a shared robot-camera renderer."""
from collections.abc import Iterable, Sequence
from pathlib import Path
from random import Random

from .camera import ImageProjector, camera_pose
from .camera_effect_parameters import CameraEffectRanges
from .camera_effects import sample_camera_effects
from .cli_config import load_cli_defaults
from .field_textures import WALL_COLORS
from .keypoints import KeypointManifest, LayoutKeypoints, PieceKind, SceneLandmarks
from .layouts import Layout
from .model import (
    PIECE_KINDS, Calibration, DatasetAppearance, GamepiecePlacement, Piece, RenderSettings, Scene,
    default_calibration, stock_piece,
)
from .paths import FIELD_DIR, output_name
from .renderer import RenderService
from .validation import draw_labels
from .yolo import PoseDataset, PoseInstance, detect_dataset, pose_dataset, write_dataset

CHECKPOINT_EVERY = 20  # layouts between manifest and dataset YAML rewrites; the manifest grows with every image


def render_layouts(layouts: Iterable[Layout], total: int, output: Path, keypoints: LayoutKeypoints | None = None,
                   kinds: Sequence[PieceKind] = PIECE_KINDS, *, name: str = 'frame', dataset_name: str = 'dataset',
                   manifest_name: str = 'keypoints', calibration: Calibration | None = None,
                   val_fraction: float = .05, validation: bool = False,
                   field_appearance: DatasetAppearance = 'stock', samples_per_pixel: int = 256,
                   plywood_probability: float = 1.0, camera_effects: bool | None = None, seed: int | None = None,
                   camera_effect_ranges: CameraEffectRanges | None = None) -> Path:
    """Render ``total`` layouts as they are produced. The last ``val_fraction`` of them form the val split.

    ``keypoints=None`` disables keypoints entirely: only images, boxes and the detection dataset are written.
    """
    if not 0 <= val_fraction < 1:
        raise ValueError('Validation fraction must be in [0, 1)')
    if total < 1:
        raise ValueError('Layout count must be positive')
    render_settings = RenderSettings(samples_per_pixel=samples_per_pixel)
    if not 0 <= plywood_probability <= 1:
        raise ValueError('Plywood probability must be in [0, 1]')
    palettes = tuple(WALL_COLORS)
    wall_rng = Random(seed)
    camera_rng = Random(None if seed is None else seed + 1)
    if camera_effects is None or camera_effect_ranges is None:
        defaults = load_cli_defaults().generate
        if camera_effects is None:
            camera_effects = defaults.camera_effects
        if camera_effect_ranges is None:
            camera_effect_ranges = defaults.camera_effect_ranges
    name, dataset_name, manifest_name = map(output_name, (name, dataset_name, manifest_name))
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Output directory already exists: {output}')
    val_count = 0
    if total > 1 and val_fraction > 0:
        val_count = min(total - 1, max(1, round(total * val_fraction)))

    manifest: KeypointManifest | None = None
    pose: PoseDataset | None = None
    class_ids: dict[str, int] = {}
    if keypoints is not None:
        for kind in kinds:
            keypoints.for_kind(kind)
        classes = sorted({point.name for kind in PIECE_KINDS for point in keypoints.defined(kind) or ()})
        manifest = KeypointManifest(classes=classes, images=[])
        pose = pose_dataset(keypoints, has_val=val_count > 0)
        class_ids = {name: index for index, name in enumerate(classes)}
    dataset = detect_dataset(has_val=val_count > 0)
    if calibration is None:
        calibration = default_calibration()
    projector = ImageProjector(calibration, distorted=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Write straight into the output directory so a long run keeps every finished frame on disk,
    # and checkpoint the manifest and dataset YAML every CHECKPOINT_EVERY layouts.
    output.mkdir()
    copied = output / 'layouts'
    copied.mkdir()
    service = RenderService()
    try:
        for index, layout in enumerate(layouts):
            split = 'val' if index >= total - val_count else 'train'
            labels = output / 'labels' / split
            labels.mkdir(parents=True, exist_ok=True)
            if keypoints is not None:
                (output / 'keypoint_labels' / split).mkdir(parents=True, exist_ok=True)
            (copied / f'layout-{index + 1:06d}.json').write_text(layout.model_dump_json(indent=2) + '\n')
            pieces: list[Piece] = []
            for item in layout.gamepieces:
                piece = stock_piece(item.kind, str(FIELD_DIR))
                piece.position = item.position
                piece.rotation = item.rotation
                piece.gamepiece = GamepiecePlacement(theta=item.rotation[2],
                                                     stance='fallen' if item.rotation[1] == 90 else 'upright')
                if keypoints is not None:
                    piece.keypoints = keypoints.for_kind(item.kind)
                pieces.append(piece)
            appearance = palettes[index % len(palettes)] if field_appearance == 'varied' else field_appearance
            if wall_rng.random() >= plywood_probability:
                appearance = 'stock'
            effects_seed = camera_rng.getrandbits(32) if camera_effects else None
            effects = None if effects_seed is None else sample_camera_effects(effects_seed, camera_effect_ranges)
            scene = Scene(calibration=calibration, pieces=pieces, robot_xy_heading=layout.robot_pose,
                          other_robots=layout.other_robots, field_appearance=appearance, render_settings=render_settings,
                          camera_effects_seed=effects_seed, camera_effects=effects)
            landmarks = SceneLandmarks.from_scene(scene) if keypoints is not None else None
            instances: list[PoseInstance] = []
            offset = 0
            for item, piece in zip(layout.gamepieces, pieces, strict=True):
                if landmarks is None:
                    instances.append(PoseInstance.from_piece(item.kind, piece, None))
                    continue
                end = offset + len(piece.keypoints)
                instances.append(PoseInstance.from_piece(item.kind, piece, landmarks.points[offset:end]))
                offset = end
            stem = f'{name}_{index}'
            destination = output / 'images' / split / f'{stem}.png'
            service.executor.submit(service.export, scene, destination).result()
            if manifest is not None and landmarks is not None:
                manifest.images.append(landmarks.annotate(
                    scene, projector, destination.relative_to(output).as_posix(), class_ids))
            camera = camera_pose(scene)
            slot_count = None if pose is None else pose['kpt_shape'][0]
            rows = [row for instance in instances
                    if (row := instance.label(projector, camera, slot_count)) is not None]
            (labels / f'{stem}.txt').write_text(''.join(f'{box}\n' for box, _ in rows), encoding='utf-8')
            if pose is not None:
                (output / 'keypoint_labels' / split / f'{stem}.txt').write_text(
                    ''.join(f'{kpts}\n' for _, kpts in rows), encoding='utf-8')
            if validation:
                draw_labels(destination, [kpts if kpts is not None else box for box, kpts in rows],
                            output / 'validation' / split / destination.name)
            if (index + 1) % CHECKPOINT_EVERY == 0 or index + 1 == total:
                write_dataset(output / f'{dataset_name}.yaml', dataset)
                if manifest is not None and pose is not None:
                    manifest.write(output / f'{manifest_name}.json')
                    write_dataset(output / f'{dataset_name}_keypoints.yaml', pose)
                print(f'layout {index + 1}/{total} done', flush=True)
    finally:
        service.executor.shutdown()
    return output
