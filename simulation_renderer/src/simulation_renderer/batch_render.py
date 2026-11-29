"""Render generated layout files with a shared left-camera renderer."""
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .camera import ImageProjector, camera_pose
from .keypoints import KeypointManifest, LayoutKeypoints, PieceKind, SceneLandmarks
from .layouts import LayoutBatch
from .model import PIECE_KINDS, GamepiecePlacement, Piece, Scene, default_calibration, stock_piece
from .paths import FIELD_DIR, output_name
from .renderer import RenderService
from .yolo import PoseInstance, pose_dataset, write_dataset


def render_layouts(source: Path, output: Path, keypoints: LayoutKeypoints | None = None, *,
                   name: str = 'frame', dataset_name: str = 'dataset', manifest_name: str = 'keypoints') -> Path:
    name, dataset_name, manifest_name = map(output_name, (name, dataset_name, manifest_name))
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Output directory already exists: {output}')
    if not source.is_dir():
        raise ValueError(f'Expected a layout directory: {source}')
    inputs = sorted((int(match[1]), path) for path in source.iterdir()
                    if (match := re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*-(\d+)\.json', path.name))
                    and path.is_file())
    if not inputs:
        raise ValueError(f'No batch layout JSON files in {source}')
    batches: list[tuple[Path, LayoutBatch]] = []
    for _, path in inputs:
        try:
            batches.append((path, LayoutBatch.model_validate_json(path.read_bytes())))
        except ValueError as error:
            raise ValueError(f'Invalid layout {path}: {error}') from error

    classes = ['center']
    if keypoints is not None:
        kinds: set[PieceKind] = {item.kind for _, batch in batches for item in batch.gamepieces}
        for kind in sorted(kinds):
            keypoints.for_kind(kind)
        classes = sorted({point.name for kind in PIECE_KINDS for point in keypoints.defined(kind) or ()})
    manifest = KeypointManifest(classes=classes, images=[])
    dataset = pose_dataset(keypoints, len(batches))
    class_ids = {name: index for index, name in enumerate(classes)}
    calibration = default_calibration()
    projector = ImageProjector(calibration, distorted=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    service = RenderService()
    try:
        with TemporaryDirectory(prefix='.render-layouts-', dir=output.parent) as temporary:
            staging = Path(temporary)
            layouts = staging / 'layouts'
            layouts.mkdir()
            for index, (source_path, batch) in enumerate(batches):
                split = 'val' if len(batches) > 1 and index == len(batches) - 1 else 'train'
                labels = staging / 'labels' / split
                labels.mkdir(parents=True, exist_ok=True)
                (layouts / source_path.name).write_text(batch.model_dump_json(indent=2) + '\n')
                pieces: list[Piece] = []
                for item in batch.gamepieces:
                    piece = stock_piece(item.kind, str(FIELD_DIR))
                    piece.position = item.position
                    piece.rotation = item.rotation
                    piece.gamepiece = GamepiecePlacement(theta=item.rotation[2],
                                                         stance='fallen' if item.rotation[1] == 90 else 'upright')
                    if keypoints is not None:
                        piece.keypoints = keypoints.for_kind(item.kind)
                    pieces.append(piece)
                scene = Scene(calibration=calibration, pieces=pieces)
                landmarks = SceneLandmarks.from_scene(scene, named=keypoints is not None)
                instances: list[PoseInstance] = []
                offset = 0
                for item, piece in zip(batch.gamepieces, pieces, strict=True):
                    end = offset + (len(piece.keypoints) if keypoints is not None else 1)
                    instances.append(PoseInstance.from_piece(item.kind, piece, landmarks.points[offset:end]))
                    offset = end
                for frame, pose in enumerate(batch.robot_poses):
                    scene.robot_xy_heading = pose
                    stem = f'{name}_{index}_{frame}'
                    destination = staging / 'images' / split / f'{stem}.png'
                    service.executor.submit(service.export, scene, destination).result()
                    manifest.images.append(landmarks.annotate(
                        scene, projector, destination.relative_to(staging).as_posix(), class_ids))
                    camera = camera_pose(scene)
                    rows = [row for instance in instances
                            if (row := instance.label(projector, camera, dataset['kpt_shape'][0])) is not None]
                    (labels / f'{stem}.txt').write_text(''.join(f'{row}\n' for row in rows), encoding='utf-8')
            manifest.write(staging / f'{manifest_name}.json')
            write_dataset(staging / f'{dataset_name}.yaml', dataset)
            staging.rename(output)
    finally:
        service.executor.shutdown()
    return output
