"""Imagenette data pipeline for spiking-I-JEPA.

SSL loader reuses I-JEPA's own make_transforms + MBMaskCollator verbatim, so the
masking contract is identical to the upstream ImageNet pipeline. Eval loaders
use a standard resize/center-crop pipeline for frozen-feature probing.
"""
import torch
import torchvision.datasets as tvd
import torchvision.transforms as T

from src.masks.multiblock import MaskCollator as MBMaskCollator
from src.transforms import make_transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def make_ssl_loader(root, crop_size=224, batch_size=256, num_workers=10,
                    patch_size=16, mask_cfg=None, size='320px', drop_last=True):
    """Unsupervised loader yielding (udata, masks_enc, masks_pred).

    udata = [imgs, labels]; labels are ignored during SSL pretraining.
    """
    mask_cfg = mask_cfg or {}
    collator = MBMaskCollator(
        input_size=crop_size,
        patch_size=patch_size,
        pred_mask_scale=mask_cfg.get('pred_mask_scale', (0.15, 0.2)),
        enc_mask_scale=mask_cfg.get('enc_mask_scale', (0.85, 1.0)),
        aspect_ratio=mask_cfg.get('aspect_ratio', (0.75, 1.5)),
        nenc=mask_cfg.get('num_enc_masks', 1),
        npred=mask_cfg.get('num_pred_masks', 4),
        allow_overlap=mask_cfg.get('allow_overlap', False),
        min_keep=mask_cfg.get('min_keep', 10))

    transform = make_transforms(
        crop_size=crop_size,
        crop_scale=mask_cfg.get('crop_scale', (0.3, 1.0)),
        gaussian_blur=False, horizontal_flip=True, color_distortion=False)

    dataset = tvd.Imagenette(root, split='train', size=size, download=False, transform=transform)
    loader = torch.utils.data.DataLoader(
        dataset, collate_fn=collator, batch_size=batch_size, shuffle=True,
        drop_last=drop_last, pin_memory=True, num_workers=num_workers,
        persistent_workers=(num_workers > 0))
    return dataset, loader, collator


def make_eval_loaders(root, crop_size=224, batch_size=256, num_workers=10, size='320px'):
    """(train, val) loaders yielding (imgs, labels) for frozen-feature probing."""
    resize = int(crop_size * 256 / 224)
    eval_tf = T.Compose([
        T.Resize(resize),
        T.CenterCrop(crop_size),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    train_ds = tvd.Imagenette(root, split='train', size=size, download=False, transform=eval_tf)
    val_ds = tvd.Imagenette(root, split='val', size=size, download=False, transform=eval_tf)

    def _loader(ds, shuffle):
        return torch.utils.data.DataLoader(
            ds, batch_size=batch_size, shuffle=shuffle, drop_last=False,
            pin_memory=True, num_workers=num_workers, persistent_workers=(num_workers > 0))

    return _loader(train_ds, False), _loader(val_ds, False), len(train_ds.classes)
