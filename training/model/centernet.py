import torch
import torch.nn as nn
from torch.nn import functional as F
from training.model.unet import UNetBackbone
from typing import cast


class CenterNetHead(nn.Module):
    def __init__(
        self, backbone_output_channels: int, num_keypoint_types: int, heatmap: bool
    ):
        super().__init__()
        self.heatmap = heatmap
        self.num_keypoint_types = num_keypoint_types
        hidden_channels = backbone_output_channels * 4
        self.out_channels = self.num_keypoint_types
        if not heatmap:
            self.out_channels *= 2
        self.conv1 = nn.Conv2d(
            in_channels=backbone_output_channels,
            out_channels=hidden_channels,
            kernel_size=3,
            padding=1,
            stride=1,
        )
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(
            in_channels=hidden_channels, out_channels=self.out_channels, kernel_size=1
        )
        if self.heatmap:
            assert self.conv2.bias is not None
            nn.init.constant_(self.conv2.bias, -2.19)

    def forward(self, backbone_output):
        x = self.conv1(backbone_output)
        x = self.relu(x)
        x = self.conv2(x)
        if not self.heatmap:
            x = x.unflatten(1, (self.num_keypoint_types, 2))
            x = x.permute(0, 1, 3, 4, 2)
        return x


class CenterNet(nn.Module):
    def __init__(
        self,
        starting_channels: int,
        num_keypoint_types: int,
        final_maxpool_resolution: int = 3,
        conf_threshold: float = 0.6,
    ):
        super().__init__()
        self.backbone = UNetBackbone(starting_channels)
        self.backbone_output_channels = cast(int, self.backbone.out_channels)
        self.heatmap_head = CenterNetHead(
            self.backbone_output_channels, num_keypoint_types, True
        )
        self.offset_head = CenterNetHead(
            self.backbone_output_channels, num_keypoint_types, False
        )
        self.final_maxpool = nn.MaxPool2d(
            kernel_size=final_maxpool_resolution,
            stride=1,
            padding=int((final_maxpool_resolution - 1) // 2),
        )
        self.conf_threshold = conf_threshold

    def forward(self, images: torch.Tensor, return_head: bool | None = None):
        if return_head is None:
            return_head = self.training
        backbone_output = self.backbone(images)
        heatmap = self.heatmap_head(backbone_output)
        offsets = self.offset_head(backbone_output)
        if return_head:
            return heatmap, offsets
        heatmap = heatmap.sigmoid()
        maxpooled = self.final_maxpool(heatmap)
        thresholded_maxima_mask = (heatmap >= self.conf_threshold) & (
            heatmap == maxpooled
        )
        thresholded_maxima_coords = thresholded_maxima_mask.nonzero()
        keypoints = (
            thresholded_maxima_coords[:, [3, 2]] + offsets[thresholded_maxima_mask]
        )
        classes = thresholded_maxima_coords[:, 1]
        confidences = heatmap[thresholded_maxima_mask]
        batch_indices = thresholded_maxima_coords[:, 0]
        return keypoints, confidences, classes, batch_indices

    def compute_loss(
        self,
        images: torch.Tensor,
        true_heatmaps: torch.Tensor,
        true_keypoints: torch.Tensor,
    ):
        heatmap_logits, offsets = self(images, return_head=True)
        heatmap_logits = heatmap_logits.float()
        confidence = heatmap_logits.sigmoid()
        true_positive = true_heatmaps.eq(1)
        # Focal loss: weights the loss based on how close it is to a keypoint so the model doesn't predict 100% no confidence
        loss = torch.where(
            true_positive,
            F.softplus(-heatmap_logits) * (-heatmap_logits).sigmoid().square(),
            F.softplus(heatmap_logits)
            * confidence.square()
            * (1 - true_heatmaps).pow(4),
        )
        num_positive = true_positive.sum().clamp_min(1)
        loss = loss.sum() / num_positive  # rescale loss
        loss += torch.nn.functional.mse_loss(
            offsets[true_positive], true_keypoints - true_keypoints.trunc()
        )
        return loss
