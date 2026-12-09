"""Train a keypoint detector from a simulation_renderer pose YAML or JSON manifest."""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Callable, Generator, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import chain, islice
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.nn import functional as F
from yaml import YAMLError

from keypoint_dataset import KeypointDataset, read_dataset
from unet import UNet

BatchLoss = Callable[[Tensor, Tensor], Tensor]
FloatArray = NDArray[np.float32]
CudaEvent = torch.cuda.Event | torch.Event


@dataclass(frozen=True)
class Detector:
    model: nn.Module
    loss: BatchLoss


@dataclass(frozen=True)
class Split:
    description: str
    training: bool
    batch_count: int
    sample_count: int


@dataclass(frozen=True)
class Batch:
    images: Tensor
    heatmaps: Tensor


@dataclass(frozen=True)
class SplitLoss:
    split: Split
    value: Tensor
    ready: CudaEvent


def unet_loss(model: UNet, images: Tensor, heatmaps: Tensor) -> Tensor:
    return F.binary_cross_entropy_with_logits(model.forward_heatmap(images), heatmaps)


def build_unet() -> Detector:
    model = UNet()
    return Detector(model, partial(unet_loss, model))


DETECTORS: dict[str, Callable[[], Detector]] = {"unet": build_unet}


def render_heatmap(
    output: FloatArray,
    points: FloatArray,
    xx: FloatArray,
    yy: FloatArray,
    scratch: FloatArray,
) -> None:
    if not len(points):
        output.fill(0)
        return

    # The maximum of the Gaussians is the Gaussian of the nearest point.
    output.fill(np.inf)
    for x, y in points:
        np.add.outer(np.square(yy - y), np.square(xx - x), out=scratch)
        np.minimum(output, scratch, out=output)
    output *= -1.0 / (2 * 2.0**2)
    np.exp(output, out=output)


def prepare_batch(dataset: KeypointDataset, indices: list[int]) -> Batch:
    width, height = dataset.size
    images = torch.empty(
        (len(indices), 3, height, width), dtype=torch.float32, pin_memory=True
    )
    heatmaps = torch.empty(
        (len(indices), 1, height, width), dtype=torch.float32, pin_memory=True
    )
    targets = heatmaps.numpy()
    xx = np.arange(width, dtype=np.float32)
    yy = np.arange(height, dtype=np.float32)
    scratch = np.empty((height, width), dtype=np.float32)
    for row, index in enumerate(indices):
        image, points = dataset[index]
        images[row].copy_(image)
        render_heatmap(targets[row, 0], points.numpy(), xx, yy, scratch)
    return Batch(images, heatmaps)


def schedule_splits(
    train: KeypointDataset, val: KeypointDataset, epochs: int, batch_size: int
) -> Iterator[tuple[Split, KeypointDataset, list[int]]]:
    for epoch in range(1, epochs + 1):
        for dataset, training in ((train, True), (val, False)):
            sample_count = len(dataset)
            if not sample_count:
                continue
            name = "train" if training else "val"
            split = Split(
                f"Epoch {epoch}/{epochs} {name}",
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
) -> Generator[tuple[Split, Batch], None, None]:
    jobs = (
        (split, executor.submit(prepare_batch, dataset, indices))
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


def report_losses(pending: deque[SplitLoss]) -> None:
    while pending and pending[0].ready.query():
        result = pending.popleft()
        print(
            f"{result.split.description} | {result.split.batch_count} batches | "
            f"loss={result.value.item() / result.split.sample_count:.4f}",
            flush=True,
        )


def run_batches(
    detector: Detector,
    batches: Iterable[tuple[Split, Batch]],
    device: torch.device,
    optimizer: torch.optim.Optimizer,
) -> None:
    compute = torch.cuda.current_stream(device)
    transfer = torch.cuda.Stream(device)
    in_flight: deque[tuple[CudaEvent, Batch, Batch]] = deque()
    pending_losses: deque[SplitLoss] = deque()
    active_split: Split | None = None
    loss_sum = torch.zeros((), device=device)
    batch_index = 0
    try:
        for split, host_batch in batches:
            # Keep two already submitted steps available while reclaiming the oldest slot.
            if len(in_flight) == 3:
                in_flight[0][0].synchronize()
                in_flight.popleft()
            with torch.cuda.stream(transfer):
                gpu_batch = Batch(
                    host_batch.images.to(device, non_blocking=True),
                    host_batch.heatmaps.to(device, non_blocking=True),
                )
                copied = transfer.record_event()
            compute.wait_event(copied)

            if split is not active_split:
                active_split = split
                detector.model.train(split.training)
                loss_sum.zero_()
                batch_index = 0

            with torch.set_grad_enabled(split.training):
                if split.training:
                    optimizer.zero_grad(set_to_none=True)
                loss = detector.loss(gpu_batch.images, gpu_batch.heatmaps)
                if split.training:
                    loss.backward()
                    optimizer.step()
            loss_sum.add_(loss.detach(), alpha=len(host_batch.images))
            batch_index += 1
            if batch_index == split.batch_count:
                value = torch.empty((), dtype=loss_sum.dtype, pin_memory=True)
                value.copy_(loss_sum, non_blocking=True)
                pending_losses.append(SplitLoss(split, value, compute.record_event()))
            in_flight.append((compute.record_event(), host_batch, gpu_batch))
            report_losses(pending_losses)
    finally:
        # Finish outstanding transfers and computation before releasing batch storage.
        transfer.synchronize()
        compute.synchronize()
    report_losses(pending_losses)


class TrainingArgs(argparse.Namespace):
    detector: str
    data: Path
    output: Path
    epochs: int
    batch_size: int
    width: int
    height: int
    learning_rate: float
    workers: int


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
        "--output", type=Path, default=Path("runs/keypoint_detector.pt")
    )
    parser.add_argument("--epochs", type=positive_int, default=10)
    parser.add_argument("--batch-size", type=positive_int, default=32)
    parser.add_argument(
        "--workers", type=positive_int, default=4, help="Batch preparation threads"
    )
    parser.add_argument(
        "--width", type=positive_int, default=320, help="Training image width in pixels"
    )
    parser.add_argument(
        "--height",
        type=positive_int,
        default=192,
        help="Training image height in pixels",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    return parser.parse_args(namespace=TrainingArgs())


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("Unable to find CUDA device")
    device = torch.device("cuda")
    args = parse_args()
    try:
        splits = read_dataset(args.data)
    except (OSError, ValueError, YAMLError) as error:
        raise SystemExit(f"Could not read {args.data}: {error}") from error
    if not splits.train:
        raise SystemExit(f"No training images in {args.data}")

    size = (args.width, args.height)
    train = KeypointDataset(splits.train, size)
    val = KeypointDataset(splits.val, size)
    torch.set_num_threads(1)

    detector = DETECTORS[args.detector]()
    detector.model.to(device)
    optimizer = torch.optim.AdamW(detector.model.parameters(), lr=args.learning_rate)
    schedule = schedule_splits(train, val, args.epochs, args.batch_size)
    with ThreadPoolExecutor(
        max_workers=args.workers, thread_name_prefix="keypoint-batch"
    ) as executor:
        batches = prefetch_batches(executor, schedule, args.workers + 2)
        try:
            first = next(batches)
            run_batches(detector, chain((first,), batches), device, optimizer)
        finally:
            batches.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "detector": args.detector,
            "image_size": size,
            "model_state_dict": detector.model.state_dict(),
        },
        args.output,
    )
    print(f"Saved checkpoint to {args.output}")


if __name__ == "__main__":
    main()
