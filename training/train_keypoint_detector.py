"""Train a keypoint detector from a simulation_renderer pose YAML or JSON manifest."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from collections import deque
from collections.abc import Callable, Generator, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from itertools import chain, islice
from math import isfinite
from pathlib import Path
from pickle import UnpicklingError
from tempfile import NamedTemporaryFile
from time import monotonic
from traceback import format_exc
from typing import NotRequired, TextIO, TypedDict

import numpy as np
import plotext
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from yaml import YAMLError

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.keypoint_dataset import KeypointDataset, read_dataset
from training.model import DETECTORS, CenterNet, UNet, build_detector, load_weights

FloatArray = NDArray[np.float32]
CudaEvent = torch.cuda.Event | torch.Event
PLOT_REFRESH_SECONDS = 5.0
VALIDATION_EXAMPLE_COUNT = 3
DEFAULT_PEAK_WINDOW = 3
DEFAULT_IMAGE_SIZE = (320, 192)


class Checkpoint(TypedDict):
    detector: str
    image_size: tuple[int, int]
    peak_window: int
    model_state_dict: dict[str, Tensor]
    epoch: NotRequired[int]
    optimizer_state_dict: NotRequired[dict[str, object]]


def read_checkpoint(path: Path, detector: str) -> Checkpoint:
    payload: object = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("detector") != detector:
        raise ValueError(f"Expected a {detector} training checkpoint")
    size: object = payload.get("image_size")
    if not isinstance(size, (tuple, list)) or len(size) != 2:
        raise ValueError("Expected checkpoint image_size to contain width and height")
    width, height = size
    if type(width) is not int or type(height) is not int or min(width, height) < 1:
        raise ValueError("Expected positive integer checkpoint image dimensions")
    peak_window: object = payload.get("peak_window", 5)
    if type(peak_window) is not int or peak_window < 1 or peak_window % 2 == 0:
        raise ValueError("Expected peak_window to be a positive odd integer")
    state: object = payload.get("model_state_dict")
    if not isinstance(state, dict) or not all(
        isinstance(key, str) and isinstance(value, Tensor)
        for key, value in state.items()
    ):
        raise ValueError("Expected a model_state_dict mapping names to tensors")
    epoch: object = payload.get("epoch", 0)
    if type(epoch) is not int or epoch < 0:
        raise ValueError("Expected a nonnegative checkpoint epoch")
    checkpoint: Checkpoint = {
        "detector": detector,
        "image_size": (width, height),
        "peak_window": peak_window,
        "model_state_dict": state,
        "epoch": epoch,
    }
    if "optimizer_state_dict" in payload:
        optimizer: object = payload["optimizer_state_dict"]
        if (
            not isinstance(optimizer, dict)
            or not isinstance(optimizer.get("state"), dict)
            or not isinstance(optimizer.get("param_groups"), list)
        ):
            raise ValueError(
                "Expected an optimizer_state_dict with state and param_groups"
            )
        checkpoint["optimizer_state_dict"] = optimizer
    return checkpoint


@dataclass(frozen=True)
class Split:
    description: str
    epoch: int
    training: bool
    batch_count: int
    sample_count: int


@dataclass(frozen=True)
class Batch:
    images: Tensor
    heatmaps: Tensor
    keypoints: Tensor  # (N, 2) pixel xy in batch, row, column order for CenterNet


@dataclass(frozen=True)
class SplitLoss:
    split: Split
    value: Tensor
    ready: CudaEvent
    samples_seen: int
    redraw: bool


def render_heatmap(
    output: FloatArray,
    points: FloatArray,
    xrange: FloatArray,
    yrange: FloatArray,
    scratch: FloatArray,
) -> None:
    if len(points) == 0:
        output.fill(0)
        return

    output.fill(np.inf)
    for x, y in points:
        # Compute euclidian distance as part of the gaussian distribution
        np.add.outer(np.square(yrange - y), np.square(xrange - x), out=scratch)
        # keep distance to closest keypoint
        np.minimum(output, scratch, out=output)
    output *= -1.0 / (2 * 2.0**2)
    np.exp(output, out=output)
    # Force an exact positive at each peak even for fractional U-Net targets.
    x_indices, y_indices = np.rint(points).astype(np.intp).T
    output[
        y_indices.clip(0, output.shape[0] - 1), x_indices.clip(0, output.shape[1] - 1)
    ] = 1


def prepare_batch(
    dataset: KeypointDataset,
    indices: list[int],
    *,
    subpixel: bool = False,
    flips: list[bool] | None = None,
) -> Batch:
    width, height = dataset.size
    images = torch.empty(
        (len(indices), 3, height, width), dtype=torch.float32, pin_memory=True
    )
    heatmaps = torch.empty(
        (len(indices), 1, height, width), dtype=torch.float32, pin_memory=True
    )
    targets = heatmaps.numpy()
    xrange = np.arange(width, dtype=np.float32)
    yrange = np.arange(height, dtype=np.float32)
    scratch = np.empty((height, width), dtype=np.float32)
    upper = np.nextafter(np.array([width, height], dtype=np.float32), np.float32(0))
    keypoints: list[FloatArray] = []
    for row, index in enumerate(indices):
        image, points = dataset[index]
        xy = points.numpy()
        if flips is not None and flips[row]:
            image = image.flip(-1)
            xy[:, 0] = width - 1 - xy[:, 0]
        images[row].copy_(image)
        if subpixel:
            # One offset per cell. np.unique sorts flattened cells in mask order.
            np.clip(xy, 0, upper, out=xy)
            x, y = xy.astype(np.intp).T
            _, first = np.unique(y * width + x, return_index=True)
            xy = xy[first]
            keypoints.append(xy)
            # CenterNet adds the predicted fractional offset to an integer peak.
            xy = np.floor(xy)
        render_heatmap(targets[row, 0], xy, xrange, yrange, scratch)
    packed = torch.empty(
        (sum(map(len, keypoints)), 2), dtype=torch.float32, pin_memory=True
    )
    if keypoints:
        np.concatenate(keypoints, out=packed.numpy())
    return Batch(images, heatmaps, packed)


def augment_batch(batch: Batch) -> Batch:
    """Vary camera exposure after spatial augmentation in the data workers."""
    shape = (len(batch.images), 1, 1, 1)
    device = batch.images.device
    gain = torch.empty(shape, device=device).uniform_(0.75, 1.25)
    offset = torch.empty(shape, device=device).uniform_(-0.07, 0.07)
    return Batch(
        (batch.images * gain + offset).clamp_(0, 1), batch.heatmaps, batch.keypoints
    )


def schedule_splits(
    train: KeypointDataset,
    val: KeypointDataset,
    epochs: int,
    batch_size: int,
    *,
    completed_epochs: int = 0,
) -> Iterator[tuple[Split, KeypointDataset, list[int]]]:
    final_epoch = completed_epochs + epochs
    for epoch in range(completed_epochs + 1, final_epoch + 1):
        for dataset, training in ((train, True), (val, False)):
            sample_count = len(dataset)
            if not sample_count:
                continue
            name = "train" if training else "val"
            split = Split(
                f"Epoch {epoch}/{final_epoch} {name}",
                epoch,
                training,
                (sample_count + batch_size - 1) // batch_size,
                sample_count,
            )
            indices = (
                torch.randperm(sample_count).tolist()
                if training
                else list(range(sample_count))
            )
            for start in range(0, sample_count, batch_size):
                yield split, dataset, indices[start : start + batch_size]


def prefetch_batches(
    executor: ThreadPoolExecutor,
    schedule: Iterable[tuple[Split, KeypointDataset, list[int]]],
    depth: int,
    *,
    subpixel: bool = False,
    augment: bool = False,
) -> Generator[tuple[Split, Batch], None, None]:
    jobs = (
        (
            split,
            executor.submit(
                prepare_batch,
                dataset,
                indices,
                subpixel=subpixel,
                flips=(torch.rand(len(indices)) < 0.5).tolist()
                if augment and split.training
                else None,
            ),
        )
        for split, dataset, indices in schedule
    )
    pending: deque[tuple[Split, Future[Batch]]] = deque(islice(jobs, depth))
    try:
        while pending:
            split, future = pending.popleft()
            batch = future.result()
            pending.extend(islice(jobs, 1))
            yield split, batch
    finally:
        for _, future in pending:
            future.cancel()


def write_log(log: TextIO, message: str, *, display: bool = True) -> None:
    print(message, file=log, flush=True)
    if display:
        print(message, flush=True)


class LossReporter:
    def __init__(
        self, has_validation: bool, log: TextIO, *, completed_epochs: int = 0
    ) -> None:
        self.live = sys.stdout.isatty() and os.environ.get("TERM") != "dumb"
        self.has_validation = has_validation
        self.log = log
        self.completed_epochs = completed_epochs
        self.train_losses: list[float] = []
        self.validation_losses: list[float] = []
        self.messages: list[str] = []
        self.terminal_size: os.terminal_size | None = None
        self.chart_rows = 0
        self.next_refresh_at = 0.0

    def should_redraw(self, split: Split, complete: bool) -> bool:
        return self.live and (
            (complete and (not split.training or not self.has_validation))
            or monotonic() >= self.next_refresh_at
        )

    def report(
        self, split: Split, samples_seen: int, loss: float, redraw: bool
    ) -> None:
        if samples_seen == split.sample_count:
            message = (
                f"{split.description} | {split.batch_count} batches | loss={loss:.4f}"
            )
            write_log(self.log, message, display=not self.live)
            if not self.live:
                return

            history = self.train_losses if split.training else self.validation_losses
            history.append(loss)
            self.messages.append(message)
        if redraw:
            self.draw(split, samples_seen, loss)
            self.next_refresh_at = monotonic() + PLOT_REFRESH_SECONDS

    def draw(self, split: Split, samples_seen: int, loss: float) -> None:
        size = shutil.get_terminal_size()
        # A resize can reflow the old chart, so only overwrite it at the same size.
        if self.chart_rows and size == self.terminal_size:
            print(f"\x1b[{self.chart_rows}F\x1b[J", end="")
        if self.messages:
            print(*self.messages, sep="\n", flush=True)
            self.messages.clear()
        self.terminal_size = size
        self.chart_rows = 0
        if size.columns < 40 or size.lines < 12:
            return

        figure = plotext.figure
        figure.clear()
        figure.plot_size(size.columns - 1, size.lines - 2)
        partial = samples_seen < split.sample_count
        title = "Keypoint detector loss"
        if partial:
            title = (
                f"{split.description} | {samples_seen}/{split.sample_count} images "
                f"| loss {loss:.4f}"
            )
        figure.title(title)
        figure.label("Epoch", "x")
        figure.label("Loss", "y")
        tick_step = max(1, (split.epoch - self.completed_epochs + 5) // 6)
        ticks = list(range(self.completed_epochs, split.epoch + 1, tick_step))
        figure.ruler("x").lim(self.completed_epochs, split.epoch).ticks(ticks)
        for training, label, losses in (
            (True, "Train loss", self.train_losses),
            (False, "Validation loss", self.validation_losses),
        ):
            points = [
                (float(epoch), value)
                for epoch, value in enumerate(losses, self.completed_epochs + 1)
                if isfinite(value)
            ]
            if partial and training == split.training and isfinite(loss):
                epoch_progress = split.epoch - 1 + samples_seen / split.sample_count
                points.append((epoch_progress, loss))
            if points:
                epochs, values = zip(*points)
                signal = figure.signal(epochs, values, marker="braille")
                figure.draw(signal.lines().label(label))
        chart: str = str(figure.build())
        self.chart_rows = chart.count("\n")
        print(chart, end="", flush=True)


def report_losses(pending: deque[SplitLoss], reporter: LossReporter) -> None:
    while pending and pending[0].ready.query():
        result = pending.popleft()
        reporter.report(
            result.split,
            result.samples_seen,
            result.value.item() / result.samples_seen,
            result.redraw,
        )


def run_batches(
    model: UNet | CenterNet,
    batches: Iterable[tuple[Split, Batch]],
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    reporter: LossReporter,
    on_epoch_end: Callable[[int], None],
    *,
    augment: bool = False,
) -> None:
    compute = torch.cuda.current_stream(device)
    transfer = torch.cuda.Stream(device)
    in_flight: deque[tuple[CudaEvent, Batch, Batch]] = deque()
    pending_losses: deque[SplitLoss] = deque()
    active_split: Split | None = None
    loss_sum = torch.zeros((), device=device)
    samples_seen = 0
    use_bfloat16 = torch.cuda.is_bf16_supported()
    try:
        for split, host_batch in batches:
            # Keep two already submitted steps available while reclaiming the oldest slot.
            if len(in_flight) == 3:
                in_flight[0][0].synchronize()
                in_flight.popleft()
            with torch.cuda.stream(transfer):
                gpu_batch = Batch(
                    host_batch.images.to(
                        device, non_blocking=True, memory_format=torch.channels_last
                    ),
                    host_batch.heatmaps.to(device, non_blocking=True),
                    host_batch.keypoints.to(device, non_blocking=True),
                )
                copied = transfer.record_event()
            compute.wait_event(copied)

            if split is not active_split:
                active_split = split
                model.train(split.training)
                loss_sum.zero_()
                samples_seen = 0

            with torch.set_grad_enabled(split.training):
                if split.training:
                    optimizer.zero_grad(set_to_none=True)
                compute_batch = (
                    augment_batch(gpu_batch)
                    if split.training and augment
                    else gpu_batch
                )
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bfloat16):
                    if isinstance(model, CenterNet):
                        loss = model.compute_loss(
                            compute_batch.images,
                            compute_batch.heatmaps,
                            compute_batch.keypoints,
                        )
                    else:
                        loss = model.compute_loss(
                            compute_batch.images, compute_batch.heatmaps
                        )
                if split.training:
                    loss.backward()
                    optimizer.step()
            batch_size = len(host_batch.images)
            loss_sum.add_(loss.detach(), alpha=batch_size)
            samples_seen += batch_size
            complete = samples_seen == split.sample_count
            redraw = reporter.should_redraw(split, complete)
            if complete or redraw:
                value = torch.empty((), dtype=loss_sum.dtype, pin_memory=True)
                value.copy_(loss_sum, non_blocking=True)
                ready = compute.record_event()
                pending_losses.append(
                    SplitLoss(split, value, ready, samples_seen, redraw)
                )
                if redraw:
                    ready.synchronize()
            in_flight.append((compute.record_event(), host_batch, gpu_batch))
            report_losses(pending_losses, reporter)
            if complete and (not split.training or not reporter.has_validation):
                on_epoch_end(split.epoch)
    finally:
        # Finish outstanding transfers and computation before releasing batch storage.
        transfer.synchronize()
        compute.synchronize()
    report_losses(pending_losses, reporter)


def save_validation_examples(
    checkpoint: Path, images: Iterable[Path], reporter: LossReporter
) -> None:
    script = (
        Path(__file__).resolve().parents[1]
        / "validation"
        / "infer_keypoint_detector.py"
    )
    output_dir = checkpoint.with_name(f"{checkpoint.stem}-validation")
    for index, image in enumerate(images, 1):
        try:
            subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--checkpoint",
                    str(checkpoint),
                    "--output-dir",
                    str(output_dir),
                    "--output-name",
                    f"{index:02d}-{image.stem}",
                    "--",
                    str(image),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
        except (OSError, subprocess.CalledProcessError) as error:
            detail = (
                error.stderr.strip()
                if isinstance(error, subprocess.CalledProcessError)
                else str(error)
            )
            write_log(
                reporter.log, f"Could not save validation preview for {image}: {detail}"
            )
        else:
            write_log(
                reporter.log,
                f"Saved validation preview for {image} in {output_dir}",
                display=not reporter.live,
            )


class TrainingArgs(argparse.Namespace):
    detector: str
    data: Path
    output: Path
    resume: Path | None
    epochs: int
    save_every: int | None
    batch_size: int
    width: int | None
    height: int | None
    learning_rate: float | None
    workers: int
    seed: int | None
    augment: bool
    cosine_lr: bool


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return parsed


def parse_args() -> TrainingArgs:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--detector", choices=DETECTORS, default="unet")
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Renderer keypoint YAML or JSON manifest",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/keypoint_detector.pt"),
        help="Checkpoint path. The training log is appended to <output>.log.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="Continue from a checkpoint. Legacy checkpoints initialize model weights only.",
    )
    parser.add_argument(
        "--epochs", type=positive_int, default=10, help="Number of epochs to run"
    )
    parser.add_argument(
        "--save-every",
        type=positive_int,
        metavar="N",
        help="Save a checkpoint and up to three validation previews every N epochs.",
    )
    parser.add_argument("--batch-size", type=positive_int, default=32)
    parser.add_argument(
        "--workers", type=positive_int, default=4, help="Batch preparation threads"
    )
    parser.add_argument(
        "--width",
        type=positive_int,
        help="Training width in pixels (checkpoint width or 320 by default)",
    )
    parser.add_argument(
        "--height",
        type=positive_int,
        help="Training height in pixels (checkpoint height or 192 by default)",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        help="Starting learning rate (checkpoint optimizer rate or 1e-3 by default)",
    )
    parser.add_argument(
        "--seed", type=int, help="Random seed for initialization and training order"
    )
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Mirror training images and vary camera exposure",
    )
    parser.add_argument(
        "--cosine-lr",
        action="store_true",
        help="Start a cosine schedule for this run that decays the learning rate to 10%%",
    )
    args = parser.parse_args(namespace=TrainingArgs())
    if args.learning_rate is not None and (
        not isfinite(args.learning_rate) or args.learning_rate < 0
    ):
        parser.error("--learning-rate must be finite and nonnegative")
    if args.resume is not None and args.output.resolve() == args.resume.resolve():
        parser.error(
            "Choose a different --output path to preserve the resume checkpoint"
        )
    return args


def train_detector(args: TrainingArgs, log: TextIO) -> None:
    write_log(log, "Checking for a CUDA device")
    if not torch.cuda.is_available():
        raise SystemExit("Unable to find CUDA device")
    device = torch.device("cuda")
    write_log(log, f"Using {torch.cuda.get_device_name(device)}")
    write_log(log, f"Reading dataset from {args.data}")
    try:
        splits = read_dataset(args.data)
    except (OSError, ValueError, YAMLError) as error:
        raise SystemExit(f"Could not read {args.data}: {error}") from error
    if not splits.train:
        raise SystemExit(f"No training images in {args.data}")

    checkpoint: Checkpoint | None = None
    if args.resume is not None:
        try:
            checkpoint = read_checkpoint(args.resume, args.detector)
        except (OSError, EOFError, RuntimeError, UnpicklingError, ValueError) as error:
            raise SystemExit(f"Could not load {args.resume}: {error}") from error
    source_size = (
        checkpoint["image_size"] if checkpoint is not None else DEFAULT_IMAGE_SIZE
    )
    size = (args.width or source_size[0], args.height or source_size[1])
    completed_epochs = checkpoint.get("epoch", 0) if checkpoint is not None else 0
    peak_window = (
        checkpoint["peak_window"] if checkpoint is not None else DEFAULT_PEAK_WINDOW
    )
    write_log(
        log,
        f"Found {len(splits.train)} training and {len(splits.val)} validation images. "
        f"Training size is {size[0]}×{size[1]}.",
    )
    train = KeypointDataset(splits.train, size)
    val = KeypointDataset(splits.val, size)
    torch.set_num_threads(1)
    if args.seed is not None:
        torch.manual_seed(args.seed)

    write_log(log, f"Initializing {args.detector} and the AdamW optimizer")
    model = build_detector(args.detector, peak_window)
    if checkpoint is not None:
        load_weights(model, checkpoint["model_state_dict"])
    model.to(device)
    nn.utils.convert_conv2d_weight_memory_format(model, torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    if checkpoint is not None:
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            write_log(
                log,
                f"Resuming model and AdamW from {args.resume} at epoch {completed_epochs}.",
            )
        else:
            write_log(
                log,
                f"Resuming model weights from {args.resume} with fresh AdamW state.",
            )
    for group in optimizer.param_groups:
        if args.learning_rate is not None:
            group["lr"] = args.learning_rate
        if args.cosine_lr:
            group.pop("initial_lr", None)
    learning_rate = float(optimizer.param_groups[0]["lr"])
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, args.epochs, eta_min=0.1 * learning_rate
        )
        if args.cosine_lr
        else None
    )
    schedule = schedule_splits(
        train,
        val,
        args.epochs,
        args.batch_size,
        completed_epochs=completed_epochs,
    )
    reporter = LossReporter(
        has_validation=bool(splits.val),
        log=log,
        completed_epochs=completed_epochs,
    )

    def save_checkpoint(path: Path, epoch: int) -> None:
        if args.resume is not None and path.resolve() == args.resume.resolve():
            raise SystemExit(
                f"Checkpoint path {path} would overwrite the resume checkpoint"
            )
        payload: Checkpoint = {
            "detector": args.detector,
            "image_size": size,
            "peak_window": peak_window,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
        }
        with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            temp_path = Path(temporary.name)
            try:
                torch.save(payload, temporary)
                temporary.close()
                temp_path.replace(path)
            finally:
                temp_path.unlink(missing_ok=True)

    def save_periodic_checkpoint(epoch: int) -> None:
        if scheduler is not None:
            scheduler.step()
        if args.save_every is not None and epoch % args.save_every == 0:
            path = args.output.with_name(
                f"{args.output.stem}-epoch-{epoch}{args.output.suffix}"
            )
            save_checkpoint(path, epoch)
            write_log(log, f"Saved checkpoint to {path}", display=not reporter.live)
            save_validation_examples(
                path,
                (frame.image for frame in splits.val[:VALIDATION_EXAMPLE_COUNT]),
                reporter,
            )

    write_log(log, f"Preparing the first batch with {args.workers} data workers")
    with ThreadPoolExecutor(
        max_workers=args.workers, thread_name_prefix="keypoint-batch"
    ) as executor:
        batches = prefetch_batches(
            executor,
            schedule,
            args.workers + 2,
            subpixel=isinstance(model, CenterNet),
            augment=args.augment,
        )
        try:
            first = next(batches)
            write_log(
                log, f"Starting {args.epochs} epochs with batch size {args.batch_size}"
            )
            run_batches(
                model,
                chain((first,), batches),
                device,
                optimizer,
                reporter,
                save_periodic_checkpoint,
                augment=args.augment,
            )
        finally:
            batches.close()

    save_checkpoint(args.output, completed_epochs + args.epochs)
    write_log(log, f"Saved checkpoint to {args.output}")


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    log_path = args.output.with_name(f"{args.output.name}.log")
    with log_path.open("a", encoding="utf-8") as log:
        started_at = datetime.now().astimezone().isoformat(timespec="seconds")
        write_log(log, f"Training run started at {started_at}", display=False)
        write_log(log, f"Saving training log to {log_path}")
        try:
            train_detector(args, log)
        except SystemExit as error:
            write_log(log, str(error), display=False)
            raise
        except (Exception, KeyboardInterrupt):
            write_log(log, format_exc().rstrip(), display=False)
            raise


if __name__ == "__main__":
    main()
