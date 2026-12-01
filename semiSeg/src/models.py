from typing import Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------------------------------------------------------
# Common Building Blocks
# -------------------------------------------------------------------------

class DoubleConv(nn.Module):
    """(Conv -> BatchNorm -> ReLU) * 2"""
    def __init__(self, in_channels: int, out_channels: int, mid_channels: Optional[int] = None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x)


class AttentionBlock(nn.Module):
    """
    Additive Soft Attention Gate (Oktay et al., 2018).
    Suppresses background skin and hair artifacts while emphasizing lesion boundaries.
    """
    def __init__(self, F_g: int, F_l: int, F_int: int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        # g: gating signal from decoder, x: skip connection from encoder
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


# -------------------------------------------------------------------------
# Architecture 1: Classic U-Net
# -------------------------------------------------------------------------

class UNet(nn.Module):
    """
    U-Net: Convolutional Networks for Biomedical Image Segmentation (Ronneberger et al.).
    Equipped with an optional shared-encoder classification head.
    """
    def __init__(self, in_channels: int = 3, out_channels: int = 1, num_classes: int = 7, features=[32, 64, 128, 256]):
        super().__init__()
        self.num_classes = num_classes

        # Encoder
        self.inc = DoubleConv(in_channels, features[0])
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(features[0], features[1]))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(features[1], features[2]))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(features[2], features[3]))

        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(features[3], features[3] * 2)
        )

        # Decoder
        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_up1 = DoubleConv(features[3] * 2 + features[3], features[3])

        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_up2 = DoubleConv(features[3] + features[2], features[2])

        self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_up3 = DoubleConv(features[2] + features[1], features[1])

        self.up4 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_up4 = DoubleConv(features[1] + features[0], features[0])

        self.outc = nn.Conv2d(features[0], out_channels, kernel_size=1)

        # Classification Head (Global Avg Pool + Linear)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(features[3] * 2, num_classes)
        )

    def forward(self, x: torch.Tensor, return_cls: bool = False) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        b = self.bottleneck(x4)

        # Decoder with Skip Connections
        d1 = self.up1(b)
        d1 = self.conv_up1(torch.cat([x4, d1], dim=1))

        d2 = self.up2(d1)
        d2 = self.conv_up2(torch.cat([x3, d2], dim=1))

        d3 = self.up3(d2)
        d3 = self.conv_up3(torch.cat([x2, d3], dim=1))

        d4 = self.up4(d3)
        d4 = self.conv_up4(torch.cat([x1, d4], dim=1))

        seg_logits = self.outc(d4)

        if return_cls:
            cls_feat = self.pool(b).flatten(1)
            cls_logits = self.classifier(cls_feat)
            return seg_logits, cls_logits
        return seg_logits


# -------------------------------------------------------------------------
# Architecture 2: Attention U-Net
# -------------------------------------------------------------------------

class AttentionUNet(nn.Module):
    """
    Attention U-Net (Oktay et al., 2018).
    Integrates soft attention gates at skip connections for boundary awareness.
    """
    def __init__(self, in_channels: int = 3, out_channels: int = 1, num_classes: int = 7, features=[32, 64, 128, 256]):
        super().__init__()
        self.num_classes = num_classes

        # Encoder
        self.inc = DoubleConv(in_channels, features[0])
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(features[0], features[1]))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(features[1], features[2]))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(features[2], features[3]))

        self.bottleneck = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(features[3], features[3] * 2)
        )

        # Attention Gates
        self.att1 = AttentionBlock(F_g=features[3], F_l=features[3], F_int=features[2])
        self.att2 = AttentionBlock(F_g=features[2], F_l=features[2], F_int=features[1])
        self.att3 = AttentionBlock(F_g=features[1], F_l=features[1], F_int=features[0])
        self.att4 = AttentionBlock(F_g=features[0], F_l=features[0], F_int=features[0] // 2)

        # Decoder
        self.up1 = nn.Conv2d(features[3] * 2, features[3], kernel_size=1)
        self.conv_up1 = DoubleConv(features[3] * 2, features[3])

        self.up2 = nn.Conv2d(features[3], features[2], kernel_size=1)
        self.conv_up2 = DoubleConv(features[2] * 2, features[2])

        self.up3 = nn.Conv2d(features[2], features[1], kernel_size=1)
        self.conv_up3 = DoubleConv(features[1] * 2, features[1])

        self.up4 = nn.Conv2d(features[1], features[0], kernel_size=1)
        self.conv_up4 = DoubleConv(features[0] * 2, features[0])

        self.outc = nn.Conv2d(features[0], out_channels, kernel_size=1)

        # Classifier
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(features[3] * 2, num_classes)
        )

    def forward(self, x: torch.Tensor, return_cls: bool = False) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        b = self.bottleneck(x4)

        # Stage 1
        d1 = F.interpolate(b, scale_factor=2, mode='bilinear', align_corners=True)
        d1 = self.up1(d1)
        x4_att = self.att1(g=d1, x=x4)
        d1 = self.conv_up1(torch.cat([x4_att, d1], dim=1))

        # Stage 2
        d2 = F.interpolate(d1, scale_factor=2, mode='bilinear', align_corners=True)
        d2 = self.up2(d2)
        x3_att = self.att2(g=d2, x=x3)
        d2 = self.conv_up2(torch.cat([x3_att, d2], dim=1))

        # Stage 3
        d3 = F.interpolate(d2, scale_factor=2, mode='bilinear', align_corners=True)
        d3 = self.up3(d3)
        x2_att = self.att3(g=d3, x=x2)
        d3 = self.conv_up3(torch.cat([x2_att, d3], dim=1))

        # Stage 4
        d4 = F.interpolate(d3, scale_factor=2, mode='bilinear', align_corners=True)
        d4 = self.up4(d4)
        x1_att = self.att4(g=d4, x=x1)
        d4 = self.conv_up4(torch.cat([x1_att, d4], dim=1))

        seg_logits = self.outc(d4)

        if return_cls:
            cls_feat = self.pool(b).flatten(1)
            cls_logits = self.classifier(cls_feat)
            return seg_logits, cls_logits
        return seg_logits


# -------------------------------------------------------------------------
# Architecture 3: DeepLabV3+ with Atrous Spatial Pyramid Pooling (ASPP)
# -------------------------------------------------------------------------

class ASPPConv(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, dilation: int):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )


class ASPPPooling(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        for mod in self:
            x = mod(x)
        return F.interpolate(x, size=size, mode='bilinear', align_corners=True)


class ASPP(nn.Module):
    def __init__(self, in_channels: int, out_channels: int = 128, atrous_rates=[6, 12, 18]):
        super().__init__()
        modules = [
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
        ]
        for rate in atrous_rates:
            modules.append(ASPPConv(in_channels, out_channels, rate))
        modules.append(ASPPPooling(in_channels, out_channels))
        self.convs = nn.ModuleList(modules)
        self.project = nn.Sequential(
            nn.Conv2d(len(self.convs) * out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = [conv(x) for conv in self.convs]
        res = torch.cat(res, dim=1)
        return self.project(res)


class DeepLabV3Plus(nn.Module):
    """
    DeepLabV3+ with Atrous Spatial Pyramid Pooling (ASPP).
    Captures multi-scale contextual features with high-resolution edge refinement.
    """
    def __init__(self, in_channels: int = 3, out_channels: int = 1, num_classes: int = 7, features=[32, 64, 128, 256]):
        super().__init__()
        self.num_classes = num_classes

        # Backbone / Encoder
        self.stage1 = DoubleConv(in_channels, features[0])             # 256x256 -> low-level
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(features[0], features[1]))  # 128x128
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(features[1], features[2]))  # 64x64
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(features[2], features[3]))  # 32x32

        # ASPP module on deepest feature map
        self.aspp = ASPP(in_channels=features[3], out_channels=128, atrous_rates=[4, 8, 12])

        # Low-level feature projection
        self.low_level_proj = nn.Sequential(
            nn.Conv2d(features[0], 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True)
        )

        # Decoder Head
        self.decoder = nn.Sequential(
            DoubleConv(128 + 48, 96),
            DoubleConv(96, 48),
            nn.Conv2d(48, out_channels, 1)
        )

        # Multi-task Classifier
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(features[3], num_classes)
        )

    def forward(self, x: torch.Tensor, return_cls: bool = False) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        h, w = x.shape[2:]

        low_level = self.stage1(x)
        x2 = self.down1(low_level)
        x3 = self.down2(x2)
        deep = self.down3(x3)

        aspp_feat = self.aspp(deep)
        aspp_up = F.interpolate(aspp_feat, size=low_level.shape[2:], mode='bilinear', align_corners=True)

        low_feat = self.low_level_proj(low_level)
        fused = torch.cat([aspp_up, low_feat], dim=1)
        seg_logits = self.decoder(fused)
        seg_logits = F.interpolate(seg_logits, size=(h, w), mode='bilinear', align_corners=True)

        if return_cls:
            cls_feat = self.pool(deep).flatten(1)
            cls_logits = self.classifier(cls_feat)
            return seg_logits, cls_logits
        return seg_logits


# -------------------------------------------------------------------------
# Architecture 4: Feature Pyramid Network (FPN)
# -------------------------------------------------------------------------

class FPN(nn.Module):
    """
    Feature Pyramid Network (Lin et al.) for Semantic Segmentation.
    Combines top-down pathway with lateral skip connections across all pyramid levels.
    """
    def __init__(self, in_channels: int = 3, out_channels: int = 1, num_classes: int = 7, features=[32, 64, 128, 256]):
        super().__init__()
        self.num_classes = num_classes
        fpn_dim = 64

        # Bottom-up Encoder
        self.enc1 = DoubleConv(in_channels, features[0])
        self.enc2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(features[0], features[1]))
        self.enc3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(features[1], features[2]))
        self.enc4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(features[2], features[3]))

        # Lateral 1x1 Convolutions
        self.lat4 = nn.Conv2d(features[3], fpn_dim, 1)
        self.lat3 = nn.Conv2d(features[2], fpn_dim, 1)
        self.lat2 = nn.Conv2d(features[1], fpn_dim, 1)
        self.lat1 = nn.Conv2d(features[0], fpn_dim, 1)

        # Smooth 3x3 Convolutions
        self.smooth4 = DoubleConv(fpn_dim, fpn_dim)
        self.smooth3 = DoubleConv(fpn_dim, fpn_dim)
        self.smooth2 = DoubleConv(fpn_dim, fpn_dim)
        self.smooth1 = DoubleConv(fpn_dim, fpn_dim)

        # Multi-scale Aggregation Head
        self.seg_head = nn.Sequential(
            DoubleConv(fpn_dim * 4, fpn_dim),
            nn.Conv2d(fpn_dim, out_channels, kernel_size=1)
        )

        # Classifier
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(features[3], num_classes)
        )

    def forward(self, x: torch.Tensor, return_cls: bool = False) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # Bottom-up
        c1 = self.enc1(x)       # H, W
        c2 = self.enc2(c1)      # H/2, W/2
        c3 = self.enc3(c2)      # H/4, W/4
        c4 = self.enc4(c3)      # H/8, W/8

        # Top-down & Lateral
        p4 = self.lat4(c4)
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[2:], mode='bilinear', align_corners=True)
        p2 = self.lat2(c2) + F.interpolate(p3, size=c2.shape[2:], mode='bilinear', align_corners=True)
        p1 = self.lat1(c1) + F.interpolate(p2, size=c1.shape[2:], mode='bilinear', align_corners=True)

        # Smooth & Upsample to full resolution
        target_size = c1.shape[2:]
        s4 = F.interpolate(self.smooth4(p4), size=target_size, mode='bilinear', align_corners=True)
        s3 = F.interpolate(self.smooth3(p3), size=target_size, mode='bilinear', align_corners=True)
        s2 = F.interpolate(self.smooth2(p2), size=target_size, mode='bilinear', align_corners=True)
        s1 = self.smooth1(p1)

        fused = torch.cat([s1, s2, s3, s4], dim=1)
        seg_logits = self.seg_head(fused)

        if return_cls:
            cls_feat = self.pool(c4).flatten(1)
            cls_logits = self.classifier(cls_feat)
            return seg_logits, cls_logits
        return seg_logits


def build_model(model_name: str, num_classes: int = 7, features=[16, 32, 64, 128]) -> nn.Module:
    """
    Factory function to construct models by name with customizable feature channel widths.
    """
    name_lower = model_name.lower().replace('-', '').replace('_', '')
    if 'attention' in name_lower or 'attunet' in name_lower:
        return AttentionUNet(num_classes=num_classes, features=features)
    elif 'deeplab' in name_lower:
        return DeepLabV3Plus(num_classes=num_classes, features=features)
    elif 'fpn' in name_lower:
        return FPN(num_classes=num_classes, features=features)
    elif 'unet' in name_lower:
        return UNet(num_classes=num_classes, features=features)
    else:
        raise ValueError(f"Unknown model name: {model_name}. Available: unet, attention_unet, fpn, deeplabv3plus")

