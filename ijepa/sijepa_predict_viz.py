"""Qualitative prediction grid: sample Imagenette val images with the linear-probe
prediction of each of the three I-JEPA encoders (ANN ViT-S, SDT-v1, SDT-v2).

For every backbone we reproduce the exact eval protocol (frozen EMA target-encoder,
BN recalibration for spiking nets, mean-pooled features, StandardScaler + logistic
regression), then predict on a fixed set of val images — one representative per
class — and draw a labelled grid. Output: runs/plot_predictions.png
"""
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torchvision.datasets as tvd
import torchvision.transforms as T

from sijepa_pretrain import build_models
from sijepa_data import make_eval_loaders, IMAGENET_MEAN, IMAGENET_STD
from sijepa_eval import recalibrate_bn, _has_batchnorm, extract

DEV = torch.device('cuda:0')

MODELS = [
    ('ANN ViT-S', 'runs/ann_vit_small/checkpoint-latest.pth'),
    ('SDT-v1',    'runs/sdt_v1_small/checkpoint-latest.pth'),
    ('SDT-v2',    'runs/sdt_v2_small/checkpoint-latest.pth'),
]


def load_encoder(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location='cpu')
    cfg = ckpt['cfg']
    encoder, _ = build_models(cfg['backbone'], cfg['crop_size'], cfg['patch_size'],
                              cfg['pred_depth'], cfg['pred_emb_dim'], cfg['timesteps'], DEV)
    encoder.load_state_dict(ckpt['target_encoder'], strict=True)
    encoder.eval()
    return encoder, cfg


def fit_probe(encoder, cfg, train_loader):
    if _has_batchnorm(encoder):
        recalibrate_bn(encoder, train_loader)
    Xtr, ytr = extract(encoder, train_loader)
    scaler = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000, C=1.0, multi_class='multinomial', n_jobs=-1)
    clf.fit(scaler.transform(Xtr), ytr)
    return scaler, clf


@torch.no_grad()
def predict_indices(encoder, scaler, clf, val_ds, indices):
    """Encode + classify a chosen subset of val images (eval transform)."""
    imgs = torch.stack([val_ds[i][0] for i in indices]).to(DEV)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        feats = encoder(imgs).float().mean(dim=1).cpu().numpy()
    return clf.predict(scaler.transform(feats))


def main():
    # eval loaders (probe training features) + a display dataset (un-normalised)
    train_loader, val_loader, _ = make_eval_loaders(root='data', crop_size=224,
                                                    batch_size=96, num_workers=10, size='320px')
    val_ds = val_loader.dataset
    classes = [c[0] for c in val_ds.classes]
    labels = np.array([y for _, y in val_ds._samples])

    # one representative val image per class (deterministic: the 3rd instance)
    sel = []
    for c in range(len(classes)):
        idx = np.where(labels == c)[0]
        sel.append(int(idx[min(2, len(idx) - 1)]))

    # un-normalised images for display, same resize/crop geometry as the eval transform
    disp_tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor()])
    disp_ds = tvd.Imagenette('data', split='val', size='320px', download=False, transform=disp_tf)
    disp_imgs = [disp_ds[i][0].permute(1, 2, 0).numpy() for i in sel]
    truth = labels[sel]

    # per-model predictions on the selected images
    preds = {}
    for name, ckpt in MODELS:
        print(f'[{name}] loading + fitting linear probe...')
        enc, cfg = load_encoder(ckpt)
        scaler, clf = fit_probe(enc, cfg, train_loader)
        preds[name] = predict_indices(enc, scaler, clf, val_ds, sel)
        del enc
        torch.cuda.empty_cache()

    # draw grid: 2 rows x 5 cols
    n = len(sel)
    ncol = 5
    nrow = (n + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 5.6 * nrow))
    for i, ax in enumerate(axes.flat):
        if i >= n:
            ax.axis('off'); continue
        ax.imshow(np.clip(disp_imgs[i], 0, 1))
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f'GT: {classes[truth[i]]}', fontsize=11, fontweight='bold', pad=6)
        lines = []
        for name, _ in MODELS:
            p = preds[name][i]
            ok = (p == truth[i])
            mark = '✓' if ok else '✗'
            lines.append((f'{name}: {classes[p]} {mark}', 'green' if ok else 'red'))
        y = -0.06
        for txt, col in lines:
            ax.text(0.5, y, txt, transform=ax.transAxes, ha='center', va='top',
                    fontsize=9.5, color=col)
            y -= 0.075
    fig.suptitle('I-JEPA frozen-encoder linear-probe predictions on Imagenette val',
                 fontsize=15, fontweight='bold', y=0.98)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.94, bottom=0.04, wspace=0.08, hspace=0.42)
    out = 'runs/plot_predictions.png'
    fig.savefig(out, dpi=130)
    print(f'saved {out}')

    # per-model accuracy on this sample, for the caption
    for name, _ in MODELS:
        acc = float((preds[name] == truth).mean())
        print(f'  {name}: {int((preds[name]==truth).sum())}/{n} correct on sample ({acc*100:.0f}%)')


if __name__ == '__main__':
    main()
