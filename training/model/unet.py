import torch
import torch.nn as nn
from typing import Optional
from torch.nn import functional as F

EMA_NEW_WEIGHT = 0.1  # literature weight, maybe do 0.01?
BATCHNORM_EPSILON = 1e-5


def _initialize_he(module: nn.Module) -> None:
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.kaiming_normal_(
            module.weight,
            mode="fan_in",
            nonlinearity="relu",
        )
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class BatchNorm(nn.Module):
    mu_ema: torch.Tensor
    var_ema: torch.Tensor

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels
        shape = (1, channels, 1, 1)
        self.gamma = nn.Parameter(torch.ones(shape))
        self.beta = nn.Parameter(torch.zeros(shape))
        self.register_buffer("mu_ema", torch.zeros(shape))
        self.register_buffer("var_ema", torch.ones(shape))

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        # Keep the original parameter and buffer shapes for saved checkpoints.
        return F.batch_norm(
            input,
            self.mu_ema.flatten(),
            self.var_ema.flatten(),
            self.gamma.flatten(),
            self.beta.flatten(),
            self.training,
            EMA_NEW_WEIGHT,
            BATCHNORM_EPSILON,
        )


class DoubleConv(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        padding: int = 1,
        stride: int = 1,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=padding,
            stride=stride,
        )
        self.norm1 = BatchNorm(out_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=padding,
            stride=stride,
        )
        self.norm2 = BatchNorm(out_channels)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        x = self.conv1(input)
        x = self.norm1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.norm2(x)
        return self.relu(x)


class EncoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = DoubleConv(in_channels, out_channels)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

    def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        skip = self.conv(input)
        x = self.maxpool(skip)
        return x, skip


class DecoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.upsample = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size=2, stride=2
        )
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(
        self, prev_activation: torch.Tensor, skip: torch.Tensor
    ) -> torch.Tensor:
        x = torch.cat((self.upsample(prev_activation), skip), dim=1)
        x = self.conv(x)
        return x


class UNet(nn.Module):
    def __init__(
        self,
        conf_threshold: float = 0.6,
        starting_channels: int = 32,
        encoder_depth: int = 4,
        decoder_depth: Optional[int] = None,
        final_maxpool_resolution: int = 5,
        out_channels: int = 1,
    ) -> None:
        super().__init__()
        if decoder_depth is None:
            decoder_depth = encoder_depth
        channels = [(starting_channels * (2**i)) for i in range(encoder_depth)]
        encoder_channels = [3] + channels
        self.encoder = nn.ModuleList(
            EncoderBlock(encoder_channels[i], encoder_channels[i + 1])
            for i in range(len(encoder_channels) - 1)
        )
        self.bottleneck = DoubleConv(
            in_channels=channels[-1], out_channels=channels[-1] * 2, stride=1, padding=1
        )
        self.decoder = nn.ModuleList(
            DecoderBlock(2 * channels[i], channels[i])
            for i in range(decoder_depth - 1, -1, -1)
        )
        self.conv_head = nn.Conv2d(
            kernel_size=1, in_channels=starting_channels, out_channels=out_channels
        )
        self.final_maxpool = nn.MaxPool2d(
            kernel_size=final_maxpool_resolution,
            stride=1,
            padding=int((final_maxpool_resolution - 1) // 2),
        )
        self.conf_threshold = conf_threshold
        for module in self.modules():
            if module is not self.conv_head:
                _initialize_he(module)

    def forward_logits(self, image: torch.Tensor) -> torch.Tensor:
        encoder_skip_outputs: list[torch.Tensor] = []
        x = image
        for layer in self.encoder:
            x, skip = layer(x)
            encoder_skip_outputs.append(skip)
        x = self.bottleneck(x)
        for layer in self.decoder:
            x = layer(x, encoder_skip_outputs.pop())
        return self.conv_head(x)

    def forward_heatmap(self, image: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(image))

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.forward_heatmap(image)
        maxpooled = self.final_maxpool(logits)
        x = (logits >= self.conf_threshold) & (logits == maxpooled)
        return x.nonzero(), logits
