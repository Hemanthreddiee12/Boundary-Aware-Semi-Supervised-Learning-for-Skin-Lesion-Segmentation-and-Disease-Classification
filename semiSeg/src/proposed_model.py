"""
MultiTaskUNet: Multi-Task Architecture for Joint Skin Lesion Segmentation
and 7-Class Diagnostic Disease Classification.

Key Features:
- Shared feature representation across encoder levels.
- Primary Segmentation Head: Symmetrical U-Net decoder with skip connections.
- Secondary Classification Head: Global pooling + bottleneck projection MLP (7 classes).
- Seamless switching between segmentation-only and joint multi-task modes.
"""

from typing import Tuple, Union, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from semiSeg.src.models import DoubleConv


class MultiTaskUNet(nn.Module):
    """
    Multi-Task U-Net:
    Shared encoder learns shared clinical features (pigment networks, vascular patterns)
    that simultaneously segment lesion borders and classify the 7 diagnostic classes.
    """
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        num_classes: int = 7,
        features: list = [32, 64, 128, 256],
        dropout_rate: float = 0.3
    ):
        super().__init__()
        self.num_classes = num_classes
        self.features = features

        # =====================================================================
        # 1. SHARED ENCODER
        # =====================================================================
        self.inc = DoubleConv(in_channels, features[0])
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(features[0], features[1]))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(features[1], features[2]))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(features[2], features[3]))

        # Bottleneck (deepest shared latent representation)
        self.bottleneck = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(features[3], features[3] * 2)
        )

        # =====================================================================
        # 2. SEGMENTATION DECODER HEAD
        # =====================================================================
        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_up1 = DoubleConv(features[3] * 2 + features[3], features[3])

        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_up2 = DoubleConv(features[3] + features[2], features[2])

        self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_up3 = DoubleConv(features[2] + features[1], features[1])

        self.up4 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_up4 = DoubleConv(features[1] + features[0], features[0])

        self.seg_out = nn.Conv2d(features[0], out_channels, kernel_size=1)

        # =====================================================================
        # 3. CLASSIFICATION HEAD (7-CLASS DIAGNOSIS)
        # =====================================================================
        bottleneck_channels = features[3] * 2  # 512 channels
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(bottleneck_channels, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(128, num_classes)
        )

    def forward(
        self,
        x: torch.Tensor,
        return_cls: bool = True
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass.
        Args:
            x: Input images of shape (B, 3, H, W)
            return_cls: Whether to return classification logits alongside segmentation logits.
        Returns:
            If return_cls is True:
                seg_logits: (B, 1, H, W)
                cls_logits: (B, 7)
            Else:
                seg_logits: (B, 1, H, W)
        """
        # Encoder forward pass
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        b = self.bottleneck(x4)

        # Segmentation Decoder with Skip Connections
        d1 = self.up1(b)
        d1 = self.conv_up1(torch.cat([x4, d1], dim=1))

        d2 = self.up2(d1)
        d2 = self.conv_up2(torch.cat([x3, d2], dim=1))

        d3 = self.up3(d2)
        d3 = self.conv_up3(torch.cat([x2, d3], dim=1))

        d4 = self.up4(d3)
        d4 = self.conv_up4(torch.cat([x1, d4], dim=1))

        seg_logits = self.seg_out(d4)

        if return_cls:
            # Latent classification features
            cls_feat = self.global_pool(b).flatten(1)
            cls_logits = self.classifier(cls_feat)
            return seg_logits, cls_logits

        return seg_logits
