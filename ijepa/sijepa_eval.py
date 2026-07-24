"""Frozen-feature evaluation: linear probe + cosine k-NN on Imagenette.

Evaluates the EMA target-encoder (I-JEPA's standard evaluation representation).
Features = mean-pooled encoder tokens [B,384]. For spiking backbones (BatchNorm)
we recalibrate BN running-stats on the eval (center-crop) train distribution
before extraction, removing the masked-subset/full-image train/eval mismatch.
"""
import json
import argparse

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from sijepa_pretrain import build_models
from sijepa_data import make_eval_loaders

DEV = torch.device('cuda:0')


def _has_batchnorm(m):
    return any(isinstance(mod, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)) for mod in m.modules())


@torch.no_grad()
def recalibrate_bn(encoder, loader, max_batches=200):
    """Reset BN running stats and accumulate a true average over the eval-train
    distribution (momentum=None => cumulative moving average)."""
    bns = [m for m in encoder.modules() if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d))]
    saved = []
    for m in bns:
        saved.append(m.momentum)
        m.reset_running_stats(); m.momentum = None
    encoder.train()
    for i, (imgs, _) in enumerate(loader):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            encoder(imgs.to(DEV, non_blocking=True))
        if i + 1 >= max_batches:
            break
    for m, mom in zip(bns, saved):
        m.momentum = mom
    encoder.eval()


@torch.no_grad()
def extract(encoder, loader):
    encoder.eval()
    feats, labels = [], []
    for imgs, y in loader:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            f = encoder(imgs.to(DEV, non_blocking=True))       # [B, N, D]
        feats.append(f.float().mean(dim=1).cpu())              # mean-pool -> [B, D]
        labels.append(y)
    return torch.cat(feats).numpy(), torch.cat(labels).numpy()


def linear_probe(Xtr, ytr, Xte, yte):
    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)
    clf = LogisticRegression(max_iter=2000, C=1.0, multi_class='multinomial', n_jobs=-1)
    clf.fit(Xtr_s, ytr)
    return float((clf.predict(Xte_s) == yte).mean())


def knn_probe(Xtr, ytr, Xte, yte, k=20):
    # cosine distance via L2-normalized features
    Xtr_n = Xtr / (np.linalg.norm(Xtr, axis=1, keepdims=True) + 1e-8)
    Xte_n = Xte / (np.linalg.norm(Xte, axis=1, keepdims=True) + 1e-8)
    knn = KNeighborsClassifier(n_neighbors=k, metric='cosine', n_jobs=-1)
    knn.fit(Xtr_n, ytr)
    return float((knn.predict(Xte_n) == yte).mean())


def evaluate(checkpoint_path, out_json=None, which='target_encoder', k=20, log=print):
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    cfg = ckpt['cfg']
    encoder, _ = build_models(cfg['backbone'], cfg['crop_size'], cfg['patch_size'],
                              cfg['pred_depth'], cfg['pred_emb_dim'], cfg['timesteps'], DEV)
    state = ckpt[which]
    missing, unexpected = encoder.load_state_dict(state, strict=True)
    encoder.eval()

    train_loader, val_loader, n_classes = make_eval_loaders(
        root=cfg['data_root'], crop_size=cfg['crop_size'], batch_size=96,
        num_workers=cfg['num_workers'], size=cfg['imagenette_size'])

    if _has_batchnorm(encoder):
        log(f'[eval:{cfg["backbone"]}] recalibrating BatchNorm on eval-train distribution...')
        recalibrate_bn(encoder, train_loader)

    log(f'[eval:{cfg["backbone"]}] extracting features ({which})...')
    Xtr, ytr = extract(encoder, train_loader)
    Xte, yte = extract(encoder, val_loader)

    lin = linear_probe(Xtr, ytr, Xte, yte)
    knn = knn_probe(Xtr, ytr, Xte, yte, k=k)

    res = dict(backbone=cfg['backbone'], which=which,
               linear_top1=lin, knn_top1=knn, knn_k=k,
               feat_dim=int(Xtr.shape[1]), n_train=int(len(ytr)), n_val=int(len(yte)),
               epochs_done=ckpt['epoch'],
               final_pretrain_loss=ckpt.get('loss_history', [None])[-1])
    log(f'[eval:{cfg["backbone"]}] linear top1={lin*100:.2f}%  knn@{k} top1={knn*100:.2f}%  '
        f'(epoch {ckpt["epoch"]})')
    if out_json:
        with open(out_json, 'w') as f:
            json.dump(res, f, indent=2)
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--out_json', default=None)
    ap.add_argument('--which', default='target_encoder', choices=['target_encoder', 'encoder'])
    args = ap.parse_args()
    evaluate(args.checkpoint, args.out_json, args.which)
