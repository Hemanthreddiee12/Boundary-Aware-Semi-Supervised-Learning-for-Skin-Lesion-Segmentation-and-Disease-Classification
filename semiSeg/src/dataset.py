from pathlib import Path
from typing import Optional, Callable, Dict, Any, Tuple
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from semiSeg.src.transforms import EvalTransform, WeakTransform, StrongTransform, SSLWeakStrongTransform


from concurrent.futures import ThreadPoolExecutor

class BaseLesionDataset(Dataset):
    """
    Base dataset handling file loading and path resolution with pre-resized RAM caching for ultra-fast GPU training.
    """
    def __init__(self, df: pd.DataFrame, cache_in_ram: bool = True, base_size: Tuple[int, int] = (192, 192), load_masks: bool = True):
        self.df = df.reset_index(drop=True)
        self.cache_in_ram = cache_in_ram
        self.base_size = base_size
        self.load_masks = load_masks
        self._image_cache: Dict[int, Image.Image] = {}
        self._mask_cache: Dict[int, Image.Image] = {}
        if self.cache_in_ram and len(self.df) > 16:
            self._preload_parallel()

    def _preload_item(self, idx: int):
        img_path = self.df.iloc[idx]['image_path']
        with Image.open(img_path) as im:
            img = im.convert('RGB')
            if self.base_size is not None and img.size != (self.base_size[1], self.base_size[0]):
                img = img.resize((self.base_size[1], self.base_size[0]), Image.Resampling.BILINEAR)
            self._image_cache[idx] = img
        if self.load_masks:
            mask_path = self.df.iloc[idx]['mask_path']
            with Image.open(mask_path) as m:
                mask = m.convert('L')
                if self.base_size is not None and mask.size != (self.base_size[1], self.base_size[0]):
                    mask = mask.resize((self.base_size[1], self.base_size[0]), Image.Resampling.NEAREST)
                self._mask_cache[idx] = mask

    def _preload_parallel(self):
        with ThreadPoolExecutor(max_workers=16) as ex:
            list(ex.map(self._preload_item, range(len(self.df))))

    def __len__(self) -> int:
        return len(self.df)

    def _load_image(self, idx: int) -> Image.Image:
        if self.cache_in_ram and idx in self._image_cache:
            return self._image_cache[idx].copy()
        img_path = self.df.iloc[idx]['image_path']
        with Image.open(img_path) as im:
            img = im.convert('RGB')
            if self.base_size is not None and img.size != (self.base_size[1], self.base_size[0]):
                img = img.resize((self.base_size[1], self.base_size[0]), Image.Resampling.BILINEAR)
        if self.cache_in_ram:
            self._image_cache[idx] = img
        return img.copy()

    def _load_mask(self, idx: int) -> Image.Image:
        if self.cache_in_ram and idx in self._mask_cache:
            return self._mask_cache[idx].copy()
        mask_path = self.df.iloc[idx]['mask_path']
        with Image.open(mask_path) as m:
            mask = m.convert('L')
            if self.base_size is not None and mask.size != (self.base_size[1], self.base_size[0]):
                mask = mask.resize((self.base_size[1], self.base_size[0]), Image.Resampling.NEAREST)
        if self.cache_in_ram:
            self._mask_cache[idx] = mask
        return mask.copy()

    def _load_label(self, idx: int) -> int:
        return int(self.df.iloc[idx]['class_id'])

    def _load_onehot(self, idx: int) -> torch.Tensor:
        disease_cols = ['MEL', 'NV', 'BCC', 'AKIEC', 'BKL', 'DF', 'VASC']
        return torch.tensor(self.df.iloc[idx][disease_cols].values.astype(np.float32), dtype=torch.float32)


class SegmentationDataset(BaseLesionDataset):
    """
    Segmentation dataset returning (image, mask).
    """
    def __init__(self, df: pd.DataFrame, transform: Optional[Callable] = None, **kwargs):
        super().__init__(df, **kwargs)
        self.transform = transform or EvalTransform()

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img = self._load_image(idx)
        mask = self._load_mask(idx)
        img_t, mask_t = self.transform(img, mask)
        return img_t, mask_t


class ClassificationDataset(BaseLesionDataset):
    """
    Classification dataset returning (image, label).
    """
    def __init__(self, df: pd.DataFrame, transform: Optional[Callable] = None, **kwargs):
        kwargs.setdefault('load_masks', False)
        super().__init__(df, **kwargs)
        self.transform = transform or EvalTransform()

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img = self._load_image(idx)
        img_t = self.transform(img)
        label = self._load_label(idx)
        return img_t, torch.tensor(label, dtype=torch.long)


class MultiTaskDataset(BaseLesionDataset):
    """
    Multi-task dataset returning (image, mask, label, one_hot).
    """
    def __init__(self, df: pd.DataFrame, transform: Optional[Callable] = None, **kwargs):
        super().__init__(df, **kwargs)
        self.transform = transform or EvalTransform()

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        img = self._load_image(idx)
        mask = self._load_mask(idx)
        img_t, mask_t = self.transform(img, mask)
        label = self._load_label(idx)
        onehot = self._load_onehot(idx)
        return img_t, mask_t, torch.tensor(label, dtype=torch.long), onehot


class LabeledDataset(MultiTaskDataset):
    """
    Labeled subset dataset for Semi-Supervised Learning.
    Returns (image, mask, label, onehot).
    """
    pass


class UnlabeledDataset(BaseLesionDataset):
    """
    Unlabeled dataset for Semi-Supervised Learning (Rule 6 compliant).
    Ground-truth masks and disease labels are strictly OMITTED during SSL training.
    Returns (weak_image, strong_image, image_id).
    """
    def __init__(self, df: pd.DataFrame, ssl_transform: Optional[Callable] = None, **kwargs):
        kwargs['load_masks'] = False
        super().__init__(df, **kwargs)
        self.ssl_transform = ssl_transform or SSLWeakStrongTransform()

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        img = self._load_image(idx)
        weak_img, strong_img = self.ssl_transform(img)
        img_id = self.df.iloc[idx]['image_id']
        return weak_img, strong_img, img_id


def build_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    dataset_cls=MultiTaskDataset,
    train_transform=None,
    eval_transform=None,
    batch_size: int = 16,
    num_workers: int = 0,
    pin_memory: bool = False
) -> Dict[str, DataLoader]:
    """
    Utility factory to build standard train/val/test DataLoaders.
    """
    train_transform = train_transform or WeakTransform()
    eval_transform = eval_transform or EvalTransform()

    train_ds = dataset_cls(train_df, transform=train_transform)
    val_ds = dataset_cls(val_df, transform=eval_transform)
    test_ds = dataset_cls(test_df, transform=eval_transform)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )

    return {
        'train': train_loader,
        'val': val_loader,
        'test': test_loader
    }
