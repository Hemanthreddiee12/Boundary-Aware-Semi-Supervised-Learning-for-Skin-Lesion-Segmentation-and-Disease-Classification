import random
import numpy as np
import torch
import torchvision.transforms.functional as TF
from torchvision import transforms
from PIL import Image, ImageFilter

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def denormalize_image(tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """
    Invert ImageNet normalization on a (C, H, W) or (B, C, H, W) tensor for visualization.
    Returns numpy array or tensor clipped to [0, 1].
    """
    if isinstance(tensor, torch.Tensor):
        t = tensor.clone().detach().cpu()
        if t.ndim == 3:
            for c in range(3):
                t[c] = t[c] * std[c] + mean[c]
            return torch.clamp(t, 0.0, 1.0)
        elif t.ndim == 4:
            for c in range(3):
                t[:, c] = t[:, c] * std[c] + mean[c]
            return torch.clamp(t, 0.0, 1.0)
    return tensor


class EvalTransform:
    """
    Deterministic transformation for Validation and Test datasets.
    Resizes image (bilinear) and mask (nearest-neighbor) and normalizes image.
    """
    def __init__(self, image_size=(256, 256), mean=IMAGENET_MEAN, std=IMAGENET_STD):
        self.image_size = tuple(image_size)
        self.mean = mean
        self.std = std

    def __call__(self, image: Image.Image, mask: Image.Image = None):
        image = TF.resize(image, self.image_size, interpolation=TF.InterpolationMode.BILINEAR)
        img_tensor = TF.to_tensor(image)
        img_tensor = TF.normalize(img_tensor, self.mean, self.std)

        if mask is not None:
            mask = TF.resize(mask, self.image_size, interpolation=TF.InterpolationMode.NEAREST)
            mask_arr = (np.array(mask, dtype=np.float32) > 127.0).astype(np.float32)
            mask_tensor = torch.from_numpy(mask_arr).unsqueeze(0)  # (1, H, W)
            return img_tensor, mask_tensor
        return img_tensor


class WeakTransform:
    """
    Weak augmentation for Supervised training and Teacher branch in SSL:
    - Resize
    - Random Horizontal Flip (p=0.5)
    - Random Vertical Flip (p=0.5)
    - Mild Random Rotation (-15 to +15 degrees, p=0.5)
    Strictly preserves geometric correspondence between image and mask.
    """
    def __init__(self, image_size=(256, 256), mean=IMAGENET_MEAN, std=IMAGENET_STD):
        self.image_size = tuple(image_size)
        self.mean = mean
        self.std = std

    def __call__(self, image: Image.Image, mask: Image.Image = None):
        image = TF.resize(image, self.image_size, interpolation=TF.InterpolationMode.BILINEAR)
        if mask is not None:
            mask = TF.resize(mask, self.image_size, interpolation=TF.InterpolationMode.NEAREST)

        # Random Horizontal Flip
        if random.random() < 0.5:
            image = TF.hflip(image)
            if mask is not None:
                mask = TF.hflip(mask)

        # Random Vertical Flip
        if random.random() < 0.5:
            image = TF.vflip(image)
            if mask is not None:
                mask = TF.vflip(mask)

        # Mild Rotation (-15 to +15 deg)
        if random.random() < 0.5:
            angle = random.uniform(-15.0, 15.0)
            image = TF.rotate(image, angle, interpolation=TF.InterpolationMode.BILINEAR, fill=0)
            if mask is not None:
                mask = TF.rotate(mask, angle, interpolation=TF.InterpolationMode.NEAREST, fill=0)

        img_tensor = TF.to_tensor(image)
        img_tensor = TF.normalize(img_tensor, self.mean, self.std)

        if mask is not None:
            mask_arr = (np.array(mask, dtype=np.float32) > 127.0).astype(np.float32)
            mask_tensor = torch.from_numpy(mask_arr).unsqueeze(0)
            return img_tensor, mask_tensor
        return img_tensor


class StrongTransform:
    """
    Strong augmentation for Supervised robustness or standalone strong branch:
    - Resize
    - Random Horizontal & Vertical Flips
    - Stronger Rotation (-30 to +30 deg) & Affine Scaling
    - Photometric perturbations (ColorJitter: brightness, contrast, saturation, hue) -> IMAGE ONLY
    - Random Gaussian Blur -> IMAGE ONLY
    - Random Gaussian Noise -> IMAGE ONLY
    Mask receives ONLY geometric transformations.
    """
    def __init__(self, image_size=(256, 256), mean=IMAGENET_MEAN, std=IMAGENET_STD):
        self.image_size = tuple(image_size)
        self.mean = mean
        self.std = std
        self.color_jitter = transforms.ColorJitter(
            brightness=0.35, contrast=0.35, saturation=0.35, hue=0.08
        )

    def __call__(self, image: Image.Image, mask: Image.Image = None):
        image = TF.resize(image, self.image_size, interpolation=TF.InterpolationMode.BILINEAR)
        if mask is not None:
            mask = TF.resize(mask, self.image_size, interpolation=TF.InterpolationMode.NEAREST)

        # Geometric: Flips
        if random.random() < 0.5:
            image = TF.hflip(image)
            if mask is not None:
                mask = TF.hflip(mask)

        if random.random() < 0.5:
            image = TF.vflip(image)
            if mask is not None:
                mask = TF.vflip(mask)

        # Geometric: Stronger Rotation + Scale
        if random.random() < 0.7:
            angle = random.uniform(-30.0, 30.0)
            scale = random.uniform(0.9, 1.1)
            image = TF.affine(
                image, angle=angle, translate=[0, 0], scale=scale, shear=[0.0, 0.0],
                interpolation=TF.InterpolationMode.BILINEAR, fill=0
            )
            if mask is not None:
                mask = TF.affine(
                    mask, angle=angle, translate=[0, 0], scale=scale, shear=[0.0, 0.0],
                    interpolation=TF.InterpolationMode.NEAREST, fill=0
                )

        # Photometric (IMAGE ONLY - never touches mask)
        if random.random() < 0.8:
            image = self.color_jitter(image)

        if random.random() < 0.4:
            radius = random.uniform(0.5, 1.5)
            image = image.filter(ImageFilter.GaussianBlur(radius=radius))

        img_tensor = TF.to_tensor(image)

        # Mild additive Gaussian noise on tensor before normalization
        if random.random() < 0.3:
            noise = torch.randn_like(img_tensor) * 0.03
            img_tensor = torch.clamp(img_tensor + noise, 0.0, 1.0)

        img_tensor = TF.normalize(img_tensor, self.mean, self.std)

        if mask is not None:
            mask_arr = (np.array(mask, dtype=np.float32) > 127.0).astype(np.float32)
            mask_tensor = torch.from_numpy(mask_arr).unsqueeze(0)
            return img_tensor, mask_tensor
        return img_tensor


class SSLWeakStrongTransform:
    """
    Dual Weak-Strong Augmentation for Semi-Supervised Learning (Mean Teacher, FixMatch, Proposed Method).
    Produces spatially aligned (weak_image, strong_image) pairs:
    1. Shared geometric transform (Resize + Flips + Mild Rotation) is applied first.
    2. `weak_image` is directly normalized (clean view for Teacher).
    3. `strong_image` undergoes intense photometric distortion (ColorJitter, Blur, Noise, Cutout)
       while maintaining 1-to-1 pixel alignment with `weak_image` (perturbed view for Student).
    """
    def __init__(self, image_size=(256, 256), mean=IMAGENET_MEAN, std=IMAGENET_STD):
        self.image_size = tuple(image_size)
        self.mean = mean
        self.std = std
        self.color_jitter = transforms.ColorJitter(
            brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1
        )

    def __call__(self, image: Image.Image):
        # 1. Shared Geometric Augmentation
        geom_img = TF.resize(image, self.image_size, interpolation=TF.InterpolationMode.BILINEAR)
        if random.random() < 0.5:
            geom_img = TF.hflip(geom_img)
        if random.random() < 0.5:
            geom_img = TF.vflip(geom_img)
        if random.random() < 0.5:
            angle = random.uniform(-15.0, 15.0)
            geom_img = TF.rotate(geom_img, angle, interpolation=TF.InterpolationMode.BILINEAR, fill=0)

        # 2. Weak View (Clean Tensor + Normalize)
        weak_tensor = TF.to_tensor(geom_img)
        weak_tensor = TF.normalize(weak_tensor, self.mean, self.std)

        # 3. Strong View (Photometric + Blur + Noise on top of shared geometry)
        strong_pil = geom_img.copy()
        if random.random() < 0.85:
            strong_pil = self.color_jitter(strong_pil)
        if random.random() < 0.5:
            radius = random.uniform(0.5, 1.8)
            strong_pil = strong_pil.filter(ImageFilter.GaussianBlur(radius=radius))

        strong_tensor = TF.to_tensor(strong_pil)
        if random.random() < 0.35:
            noise = torch.randn_like(strong_tensor) * 0.04
            strong_tensor = torch.clamp(strong_tensor + noise, 0.0, 1.0)

        strong_tensor = TF.normalize(strong_tensor, self.mean, self.std)

        return weak_tensor, strong_tensor
