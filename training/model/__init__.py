"""Single-class keypoint models used by training and inference."""

from torch import Tensor

from training.model.centernet import CenterNet
from training.model.unet import UNet

DETECTORS = {"unet": UNet, "centernet": CenterNet}


def build_detector(
    name: str, peak_window: int, threshold: float = 0.6
) -> UNet | CenterNet:
    return DETECTORS[name](
        starting_channels=32,
        num_keypoint_types=1,
        final_maxpool_resolution=peak_window,
        conf_threshold=threshold,
    )


def load_weights(model: UNet | CenterNet, state: dict[str, Tensor]) -> None:
    # Older U-Nets stored encoder, bottleneck and decoder directly on the model.
    if isinstance(model, UNet) and "encoder.0.conv.conv1.weight" in state:
        state = {
            f"backbone.{name}"
            if name.startswith(("encoder.", "bottleneck.", "decoder."))
            else name: value
            for name, value in state.items()
        }
    model.load_state_dict(state)
