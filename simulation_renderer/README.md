# Calibrated FRC scene renderer

An offline SAPIEN renderer and dataset generator for the 2023 CHARGED UP field. Prefer **GLB**, which includes materials and textures. STL is supported with a configurable solid material; convert STEP to GLB in your CAD application or Blender first.

## Setup

Run the commands below from `simulation_renderer/`. Python 3.11+, a GPU and driver with Vulkan ray tracing support, and network access for the initial field download are required. No display server is needed.

Per this project's environment policy, **you must create the environment symlink** before installation:

```sh
ln -s ../../.venv .venv
./.venv/bin/python -m pip install -e '.[dev]'
./.venv/bin/python -m simulation_renderer fetch-field
```

## Default gamepiece

The default scene uses `assets/2023ChargedUpConeChopped.glb` at its original scale in meters. The import preset rotates it 180° about X and raises its origin 0.0127 m so its base sits at Z=0. Saved scenes that reference the stock cone at its former location still load.

## Calibration and coordinate conventions

Accepts **one combined JSON**, with acquisition fields ignored:

```json
{
  "width": 1280, "height": 800,
  "extrinsics": {
    "translation_x": 0.2, "translation_y": 0, "translation_z": 0.3,
    "rotation_x": 0, "rotation_y": -20, "rotation_z": 0
  },
  "intrinsics": {
    "fx": 900, "fy": 910, "cx": 650, "cy": 403,
    "k1": 0.04, "k2": -0.1, "k3": 0.05, "p1": 0.001, "p2": -0.002
  }
}
```

Mount translation is meters, rotation is degrees. It describes the camera pose **in the robot frame**, not an already inverted world-to-camera matrix. Rotation is `Rz(yaw) @ Ry(pitch) @ Rx(roll)`. Camera/robot axes are X forward, Y left, Z up; negative pitch points upward. OpenCV optical axes are handled through SAPIEN's calibrated projection and the OpenCV distortion map.

World coordinates use WPILib's blue-origin field system: X toward red, Y left when facing red, Z up. The field's configured import rotation, 180-degree centered-field correction, and half-field translation are applied once. Robot roll and pitch are zero. Intrinsics allow unequal focal lengths and off-center optical centers. Set `"distortion": false` in the scene JSON to render a pinhole image. `k1/k2/k3/p1/p2` default to zero when absent.

Set `robot_z_m` in the camera JSON to the height of the robot origin above the field floor. The camera height is `robot_z_m + extrinsics.translation_z`. The gamepiece camera uses 0.097 m + 0.157 m = 0.254 m. Older calibrations default to a robot origin at floor level. Override the value with `--robot-z-m` in `render`, `generate`, or `validation/visualize_coral_localization.py`. The renderer also accepts `robot_z_m` under the relevant command in its YAML config.

Example calibration source: https://github.com/frc971/cos/blob/main/constants/vision-bot/front.json
Transform interpretation: https://github.com/frc971/cos/blob/main/src/utils/camera_config.cc

## Reproducible single-image rendering

Pass a scene JSON to `render`. You can edit a scene JSON by hand or start from a sidecar written by `generate`.

```sh
./.venv/bin/python -m simulation_renderer render --scene ../runtime/scene.json --output ../runtime/example.png
```

Render output uses the calibration’s native resolution. Edit `render_settings.samples_per_pixel` (64–1024) and `render_settings.path_depth` in the scene JSON to adjust ray tracing quality. JSON asset paths are relative to the JSON file. Exports embed the effective calibration, object transforms, lights, robot pose, distortion setting, and the resolved camera effect values and noise seed. The matching PNG and JSON share a basename. Edit the `camera_effects` object to set exact values for a single frame. Use `"enabled": false` in that object to disable the effects. Older scene JSON files with a camera effects seed still replay their original effects. Physics settling, depth/masks, and STEP conversion are not implemented.

`assets/field` links to `/mnt/ssd2/data/frc_sim/2023-field-v5`. A new `../runtime` link at the repository root points to a unique folder under `/mnt/ssd2/tmp_outputs/` on first use if `../runtime` is absent. Default outputs go there. Cleaned field meshes are cached under `assets/generated/`. Scene JSON files refer to assets by path.

The pinned [AdvantageScope field archive](https://github.com/Mechanical-Advantage/AdvantageScopeAssets/releases/download/archive-v1/Field3d_2023FRCFieldV5.zip) is verified with SHA-256 `ffd6141541d280380b9749065b197edbcd920fe1f2b1f2853adb8df9aa4015f9`. Its license and source attribution accompany the local asset. Staged gamepiece nodes are omitted from the field rendering; added instances are separate.

## CLI defaults

The CLI reads `configs/default.yaml` and then `configs/camera-tuning.yaml`. Dataset generation uses the tuned camera effects by default. Pass `--no-camera-effects` to disable them. A custom `--config PATH` overrides only the keys you supply, including nested lamp settings. Command-line flags take priority over both files. For example, this override changes the layout settings while keeping the camera tuning:

```yaml
# ../runtime/my-defaults.yaml
generate:
  min_visible: 2
  max_distance: 8.0
  kinds: cone,cube,coral
```

```sh
./.venv/bin/python -m simulation_renderer generate --config ../runtime/my-defaults.yaml --count 500
```

## Generate a dataset

From the renderer project directory, with the field assets available, run:

```sh
./.venv/bin/python -m simulation_renderer generate --count 320 --config ../runtime/my-defaults.yaml
```

One step samples the layouts and renders them. `--count` is the number of rendered views; every other setting comes from the YAML. The command prints the dataset directory under `../runtime/` (or the new directory given with `--output`). Each view's layout is copied to `layouts/` in that directory. Each JSON records its gamepieces, camera robot pose, and any other robots. Compose the camera robot pose with the camera extrinsics to place the camera.

```json
{
  "version": 2,
  "gamepieces": [
    {"kind": "cone", "position": [4.0, 5.0, 0.0127], "rotation": [0, 0, 130]}
  ],
  "robot_pose": [5.2, 4.1, 135],
  "other_robots": [
    {"model": "wisp-422", "pose": [3.2, 6.0, 180], "alliance": "blue", "number": 422}
  ]
}
```

Positions are in meters in the blue-origin field frame. Gamepiece angles are roll, pitch, and yaw in degrees before applying the asset's import correction. A cone uses the chopped cone with its 180° X import correction. A cube uses `assets/field/model_1.glb` with a 90° X import correction. A coral uses `assets/2025ReefscapeCoral.glb` (the 4.5 in PVC pipe, axis along GLB +X from an end at the origin) with a −90° Y import correction, so the upright stance stands it on its end and the fallen stance lays it on its side. Coral keeps a slightly glossy white PVC material (roughness 0.35, specular 0.5) instead of the matte gamepiece finish. Copy the downloaded GLB into `assets/`; GLBs are gitignored. The robot pose is `[x, y, theta]`, with counterclockwise heading in degrees. A downstream renderer supplies the assets and calibration, including the robot origin height.

The piece count is a rounded normal draw clamped to zero, controlled by `--piece-count-mean` (8) and `--piece-count-std` (3). Piece types are sampled with equal probability. Each sampled gamepiece has a 90% chance of being fallen and a 10% chance of being upright, regardless of type. Set `--fallen-probability` or the YAML key `generate.fallen_probability` to a value from 0 (all upright) to 1 (all fallen). `--kinds` selects the sampled types as a comma-separated list (default `cone,cube`; for example `--kinds coral` or `--kinds cone,cube,coral`). The robot footprint defaults to 0.8 × 0.8 m including bumpers. Set `--robot-length` and `--robot-width` for a different robot. The pose must clear the gamepieces, field boundary, and conservative static obstacle bounds. The first run caches field bounds and piece contact heights under `../.cache/simulation_renderer/`. Subsequent runs reuse that cache without loading meshes.

By default, generation draws 0, 1, or 2 other robots with equal probability. It prefers locations in front of the camera and requires clearance from the field, the camera robot, other robots, and gamepieces. Robot bounds also count as occluders for `--min-visible`. Each spawned robot independently gets red or blue fabric with equal probability and one integer from 0 to 999, printed in bold white on all four bumper faces. Its model, pose, color, and number are recorded in the layout and scene JSON for replay. The camera robot contributes the camera pose. Robot meshes contribute to the rendered image while the training annotations describe gamepieces.

The six optimized 2025 Reefscape models are read from `assets/robots/`. On this machine that directory links to `/mnt/ssd2/data/frc_sim/2025-training-robots-v1`. Use `--max-other-robots 0` or `generate.max_other_robots: 0` to generate layouts without additional robot assets. Numbered bumper meshes are generated and cached under `assets/generated/numbered-bumpers-v1/`.

When the shared virtual environment is installed editable against a different worktree, put this worktree's source first. Run from `simulation_renderer/`:

```sh
PYTHONPATH=src ./.venv/bin/python -m simulation_renderer generate --count 8 --seed 73 \
  --kinds coral --calibration configs/cameras/gamepiece.json --samples-per-pixel 64
```

To require at least two pieces in the robot camera view, set `min_visible: 2` in the config (or pass `--min-visible 2`).

`--min-visible` defaults to 3; pass `--min-visible 0` to disable the check. For a gamepiece to count, a strict majority of its points must project inside the calibrated left-camera image and clear the conservative occlusion bounds of field objects and other gamepieces. By default each gamepiece has one point at the center of its mesh-local bounding box. With `--max-distance METERS` (default 6), a piece counts only if its geometric center is within that XY distance of the left camera, including when named landmarks are used. Set `max_distance: null` in a `--config` file for uncapped visibility.

The carpet uses the same gray material in every view. For coral training, `--field-appearance plywood --plywood-probability 0.65` gives each view a 65% chance of using plywood panels and practice walls. Other views use the stock walls. `--field-appearance varied` cycles through six wood tones in eligible views.

By default, `generate` varies exposure, focus and motion blur, sensor noise, and diagonal glare from apparent overhead lights. The effects run after lens distortion and preserve the image geometry and keypoint coordinates. Pass `--seed` to reproduce layout sampling, wall selection, and camera effect sampling. Each scene JSON records the actual wall appearance and camera effect values for replay. Use `--calibration configs/cameras/gamepiece.json` for the gamepiece camera and `--samples-per-pixel 64` for faster dataset rendering.

Edit `generate.camera_effect_ranges` in `configs/camera-tuning.yaml` to tune future datasets. To sample a single view with the current settings:

```sh
./.venv/bin/python -m simulation_renderer generate --count 1 --seed 42 --min-visible 0
```

Each numeric interval uses `[min, max]`. Equal endpoints fix a value. A partial `--config` inherits the remaining ranges from `configs/camera-tuning.yaml`. Blur lengths and glare widths are measured in pixels at 384 px image width and scale with resolution. Glare positions are fractions of the frame dimensions, and streak decay length is a fraction of frame height. Noise and glare strengths are relative to the unit image signal. Set `motion_probability` or `glare_probability` to zero to disable sampling that effect.

## Dataset output

The output directory is an Ultralytics YOLO detection dataset: pass its root YAML (`dataset.yaml` by default, or `--dataset-name`) straight to YOLO training. The same run also writes keypoint labels separately under `keypoint_labels/`, with metadata in `<dataset-name>_keypoints.yaml` (`kpt_shape`, `kpt_names`). Every PNG has a `.txt` label with the same stem under the corresponding `labels` directory. The renderer reserves the last `--val-fraction` of the views (default 0.05, at least one) for validation and puts the earlier ones in training. Because every image has its own layout, the splits never share an arrangement. With a single layout, both YAML entries point to `images/train`.

```text
dataset/
  dataset.yaml
  images/train/frame_0.png
  labels/train/frame_0.txt            (boxes only)
  keypoint_labels/train/frame_0.txt   (boxes + keypoints)
  images/val/frame_49.png
  labels/val/frame_49.txt
```

Frame names contain the `--name` prefix (default `frame`), and the zero-based layout index. The renderer saves each layout under `layouts/` and writes a scene JSON sidecar with the same stem beside each PNG. Filename prefixes and stems start with a letter or digit and accept letters, digits, dots, underscores, and hyphens.

Each label row describes one cone (`0`), cube (`1`), or coral (`2`). Rows in `labels/` contain only the normalized box from the projected mesh, clipped to the image. Rows in `keypoint_labels/` repeat that box, followed by normalized keypoints in the order defined for that piece. Slot counts are fixed across the dataset. Missing slots and off-screen landmarks contain `0 0 0`. In-frame projections use visibility `2`, including projections behind occluders. An image without any labeled pieces has an empty `.txt` file.

## Keypoint annotations

`generate` also writes one `keypoints.json` at the root of the output directory. Use `--manifest-name` to change its stem. Standalone `render` writes `<image-stem>.keypoints.json` beside the image. The versioned manifest lists the landmark names in `classes` and one record per frame in `images`. Each frame has a relative `image` path, `width`, `height`, and a `points` list. Each point has a zero-based `class_id` into `classes`, a zero-based `piece_index` into the scene sidecar's `pieces` array, and fractional pixel coordinates `x`, `y` measured from the upper-left. The manifest includes in-frame projections of occluded points. A frame with no in-frame points has an empty list.

Landmarks are required. Each gamepiece kind's GLB (`model`, relative to this directory) and every named landmark (`keypoints`) live in `configs/assets.yaml`, which `generate` loads by default; pass `--keypoints-file` (same layout, YAML or JSON; only its `keypoints` are read) to override the landmarks, and `render` refuses a scene whose gamepieces lack `keypoints`. Pass `--no-keypoints` to ignore keypoints entirely: only images, boxes (`labels/`) and the detection dataset YAML are written, with no `keypoint_labels/`, pose dataset YAML or keypoint manifest. It cannot be combined with `--keypoints-file`. Positions are in asset-local meters after applying any mesh node transforms and before applying the scene's scale, import rotation, or field pose. The cone's `top` is the center of its chopped tip. Each rounded corner is represented by a mesh point. The two coral `end` points are the centers of the pipe's end circles on its axis; standing upright, they are the bottom and top centers. The file must define every kind you generate: a coral-only run needs just `coral`.

```sh
./.venv/bin/python -m simulation_renderer generate --count 50
```

With these definitions, three cone points, five cube points, or both coral ends must pass the visibility check for the piece to count. For standalone rendering, put the corresponding landmark list in each gamepiece's `keypoints` field in the scene JSON, then run `render` (add `--no-keypoints` to ignore them).

## Train and evaluate a coral U-Net

Run these commands from the repository root to train on the renderer's keypoint manifest and evaluate the validation split.

```sh
./.venv/bin/python training/train_keypoint_detector.py \
  --data runtime/CORAL_DATASET/keypoints.json --output runtime/CORAL_DATASET/coral-unet.pt \
  --epochs 32 --width 384 --height 240 --batch-size 16 --seed 738111 --augment --cosine-lr
./.venv/bin/python validation/evaluate_coral_keypoints.py \
  runtime/CORAL_DATASET/keypoints.json runtime/CORAL_DATASET/coral-unet.pt \
  --threshold 0.2 --threshold 0.3 --threshold 0.4 --radius 5
```

Two-end recall is the fraction of coral instances with two annotated endpoints for which two distinct predictions match within the requested pixel radius. The radius is measured at the network's input resolution. The evaluator also reports endpoint precision and recall. Use `--split all` with a separately rendered test manifest after picking a confidence threshold on validation.

Pass `--resume` with an existing checkpoint and use a separate `--output` path. The trainer inherits the checkpoint's image size unless you pass `--width` or `--height`. Use `--width 1280 --height 800` to fine-tune on camera-sized inputs. `--epochs` specifies how many epochs to add. New checkpoints also restore AdamW state and the epoch counter. Legacy checkpoints restore the model weights and batch-normalization statistics and start with fresh AdamW state. `--learning-rate` overrides the saved rate, and `--cosine-lr` starts a schedule for the added epochs. Inference uses the image size recorded in the resulting checkpoint.

## Validation

```sh
./.venv/bin/python -m pytest -q
./.venv/bin/pyright --pythonpath ./.venv/bin/python
FRC_GPU_TEST=1 ./.venv/bin/python -m pytest tests/test_render.py -q
```

CPU tests exercise mount composition, calibrated projection, inverse/forward lens mapping, validation, and scene save/load. The explicit GPU test loads the actual field and both gamepieces, exports and reloads, checks dimensions and repeatability, then changes poses and lighting. GPU failures are failures when this test is enabled.
