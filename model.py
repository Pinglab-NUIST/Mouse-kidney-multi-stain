"""Standalone VGG16-UNet definition used by the released kidney models."""

from pathlib import Path

import torch
from torch import nn
from torchvision.models import vgg16


class DecoderBlock(nn.Module):
    def __init__(self, skip_channels, input_channels, output_channels=256):
        super().__init__()
        self.attention = nn.Identity()
        self.conv1 = nn.Conv2d(skip_channels + input_channels, 64, kernel_size=3, padding=1)
        self.act1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(64, output_channels, kernel_size=3, padding=1)
        self.act2 = nn.ReLU(inplace=True)
        self.up = nn.UpsamplingBilinear2d(scale_factor=2)

    def forward(self, skip, inputs):
        outputs = torch.cat([self.attention(skip), self.up(inputs)], dim=1)
        outputs = self.act1(self.conv1(outputs))
        outputs = self.act2(self.conv2(outputs))
        return outputs


class VGG16UNet(nn.Module):
    """Architecture matching the six released 2025 main-analysis checkpoints."""

    output_downsample = 2

    def __init__(self, num_classes):
        super().__init__()
        if num_classes < 2:
            raise ValueError(f"num_classes must be at least 2, got {num_classes}")

        self.backbone = vgg16(weights=None)
        del self.backbone.classifier

        # Keep these slices identical to the model used for training. The first
        # feature map is downsampled by 2 and the deepest one by 16.
        self.stages = [
            self.backbone.features[:9],
            self.backbone.features[9:16],
            self.backbone.features[16:23],
            self.backbone.features[23:-1],
        ]

        self.upconcate_blocks = nn.ModuleList(
            [
                DecoderBlock(128, 256),
                DecoderBlock(256, 256),
                DecoderBlock(512, 512),
            ]
        )
        self.final = nn.Sequential(
            nn.Conv2d(256, num_classes, kernel_size=1),
            nn.Softmax2d(),
        )

    def forward(self, inputs):
        stage_features = []
        outputs = inputs
        for stage in self.stages:
            outputs = stage(outputs)
            stage_features.append(outputs)

        outputs = stage_features[-1]
        for index in reversed(range(3)):
            outputs = self.upconcate_blocks[index](stage_features[index], outputs)
        return self.final(outputs)


def build_model(num_classes):
    """Build an uninitialized model without downloading ImageNet weights."""
    return VGG16UNet(num_classes=num_classes)


def load_model(checkpoint_path, num_classes, device):
    """Build the network, strictly load a released state_dict, and set eval mode."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            "If this repository was cloned with Git LFS, run: git lfs pull"
        )

    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(state_dict, dict):
        raise TypeError(f"Expected a state_dict in {checkpoint_path}, got {type(state_dict).__name__}")

    model = build_model(num_classes)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model
