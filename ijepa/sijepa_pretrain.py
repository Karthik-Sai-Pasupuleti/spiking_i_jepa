"""Single-GPU I-JEPA pretraining with a switchable ViT / spiking backbone.

Reuses I-JEPA's algorithm verbatim -- multi-block masking, EMA target encoder,
predictor, warmup-cosine LR/WD schedules and the smooth-L1 latent loss (from
src.helper.init_opt and src.train). The ONLY thing that changes between runs is
the encoder backbone; the predictor is always the stock vit_predictor built from
the encoder's (num_patches, embed_dim, num_heads).

DDP / mp.spawn / DistributedSampler are removed for single-GPU use -- an
infrastructure change, not an algorithmic one.
"""
import os
import copy
import json
import time
import argparse

import numpy as np
import torch
import torch.nn.functional as F

import src.models.vision_transformer as vit
import src.models.spiking_vision_transformer as svit
from src.helper import init_opt
from src.masks.utils import apply_masks
from src.utils.tensors import repeat_interleave_batch
from sijepa_data import make_ssl_loader

_SEED = 0


def set_seed(s=_SEED):
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def build_models(backbone, crop_size, patch_size, pred_depth, pred_emb_dim, timesteps, device):
    """Build (encoder, predictor). Predictor construction is identical to
    src.helper.init_model -- only the encoder backbone varies."""
    if backbone == 'ann_vit_small':
        encoder = vit.vit_small(img_size=[crop_size], patch_size=patch_size)
    elif backbone == 'sdt_v1_small':
        encoder = svit.svit_small_v1(img_size=[crop_size], patch_size=patch_size, timesteps=timesteps)
    elif backbone == 'sdt_v2_small':
        encoder = svit.svit_small_v2(img_size=[crop_size], patch_size=patch_size, timesteps=timesteps)
    else:
        raise ValueError(f'unknown backbone {backbone}')

    predictor = vit.vit_predictor(
        num_patches=encoder.patch_embed.num_patches,
        embed_dim=encoder.embed_dim,
        predictor_embed_dim=pred_emb_dim,
        depth=pred_depth,
        num_heads=encoder.num_heads)

    encoder.to(device)
    predictor.to(device)
    return encoder, predictor


def pretrain(cfg, log=print):
    set_seed()
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device('cuda:0')

    out_dir = cfg['out_dir']
    os.makedirs(out_dir, exist_ok=True)
    latest_path = os.path.join(out_dir, 'checkpoint-latest.pth')
    metrics_path = os.path.join(out_dir, 'pretrain_metrics.json')

    # -- data
    _, loader, _ = make_ssl_loader(
        root=cfg['data_root'], crop_size=cfg['crop_size'], batch_size=cfg['batch_size'],
        num_workers=cfg['num_workers'], patch_size=cfg['patch_size'], mask_cfg=cfg['mask'],
        size=cfg['imagenette_size'])
    ipe = len(loader)                          # iterations per (micro-batch) epoch
    accum = cfg.get('grad_accum', 1)
    log(f'[data] {ipe} iters/epoch  batch={cfg["batch_size"]} grad_accum={accum} '
        f'-> effective batch {cfg["batch_size"]*accum}')

    # -- models
    encoder, predictor = build_models(
        cfg['backbone'], cfg['crop_size'], cfg['patch_size'],
        cfg['pred_depth'], cfg['pred_emb_dim'], cfg['timesteps'], device)
    target_encoder = copy.deepcopy(encoder)
    for p in target_encoder.parameters():
        p.requires_grad = False

    n_enc = sum(p.numel() for p in encoder.parameters())
    n_pred = sum(p.numel() for p in predictor.parameters())
    log(f'[model] backbone={cfg["backbone"]}  encoder={n_enc/1e6:.2f}M  predictor={n_pred/1e6:.2f}M')

    # -- optimizer / schedulers (I-JEPA's own init_opt; scaler unused -> pure bf16)
    optimizer, _, scheduler, wd_scheduler = init_opt(
        encoder=encoder, predictor=predictor,
        wd=cfg['weight_decay'], final_wd=cfg['final_weight_decay'],
        start_lr=cfg['start_lr'], ref_lr=cfg['lr'], final_lr=cfg['final_lr'],
        iterations_per_epoch=ipe, warmup=cfg['warmup'], num_epochs=cfg['epochs'],
        ipe_scale=cfg['ipe_scale'], use_bfloat16=False)

    ema = cfg['ema']
    total_steps = int(ipe * cfg['epochs'] * cfg['ipe_scale'])
    momentum_scheduler = (ema[0] + i * (ema[1] - ema[0]) / total_steps for i in range(total_steps + 1))

    # -- resume (robust: a corrupt/half-written checkpoint falls back to fresh)
    start_epoch, gstep, loss_history = 0, 0, []
    if cfg.get('resume', True) and os.path.exists(latest_path):
        try:
            ckpt = torch.load(latest_path, map_location='cpu')
            encoder.load_state_dict(ckpt['encoder'])
            predictor.load_state_dict(ckpt['predictor'])
            target_encoder.load_state_dict(ckpt['target_encoder'])
            optimizer.load_state_dict(ckpt['opt'])
            start_epoch = ckpt['epoch']
            gstep = ckpt.get('gstep', start_epoch * ipe)
            loss_history = ckpt.get('loss_history', [])
            for _ in range(gstep):
                scheduler.step(); wd_scheduler.step(); next(momentum_scheduler)
            log(f'[resume] from epoch {start_epoch} (gstep {gstep})')
        except Exception as e:
            log(f'[resume] checkpoint unreadable ({e}); starting fresh')
            start_epoch, gstep, loss_history = 0, 0, []

    use_bf16 = cfg.get('use_bf16', True)
    bf16 = torch.bfloat16

    def save(epoch, loss_history):
        torch.save({
            'encoder': encoder.state_dict(),
            'predictor': predictor.state_dict(),
            'target_encoder': target_encoder.state_dict(),
            'opt': optimizer.state_dict(),
            'epoch': epoch, 'gstep': gstep, 'loss_history': loss_history,
            'cfg': cfg,
        }, latest_path)
        with open(metrics_path, 'w') as f:
            json.dump({'backbone': cfg['backbone'], 'loss_history': loss_history,
                       'epochs_done': epoch, 'cfg': cfg}, f, indent=2)

    encoder.train(); predictor.train(); target_encoder.train()
    t_start = time.time()
    time_budget = cfg.get('time_budget_s', None)

    for epoch in range(start_epoch, cfg['epochs']):
        ep_loss, nb = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        for itr, (udata, masks_enc, masks_pred) in enumerate(loader):
            imgs = udata[0].to(device, non_blocking=True)
            masks_enc = [m.to(device, non_blocking=True) for m in masks_enc]
            masks_pred = [m.to(device, non_blocking=True) for m in masks_pred]

            _new_lr = scheduler.step()
            _new_wd = wd_scheduler.step()

            with torch.autocast(device_type='cuda', dtype=bf16, enabled=use_bf16):
                with torch.no_grad():
                    h = target_encoder(imgs)
                    h = F.layer_norm(h, (h.size(-1),))
                    B = len(h)
                    h = apply_masks(h, masks_pred)
                    h = repeat_interleave_batch(h, B, repeat=len(masks_enc))
                z = encoder(imgs, masks_enc)
                z = predictor(z, masks_enc, masks_pred)
                loss = F.smooth_l1_loss(z, h)

            (loss / accum).backward()

            if (itr + 1) % accum == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    m = next(momentum_scheduler)
                    for pq, pk in zip(encoder.parameters(), target_encoder.parameters()):
                        pk.data.mul_(m).add_((1. - m) * pq.detach().data)
                gstep += 1

            ep_loss += float(loss); nb += 1
            if itr % cfg.get('log_freq', 20) == 0:
                mem = torch.cuda.max_memory_allocated() / 1024. ** 2
                log(f'[{cfg["backbone"]}] ep {epoch+1}/{cfg["epochs"]} it {itr}/{ipe} '
                    f'loss {ep_loss/nb:.4f} lr {_new_lr:.2e} wd {_new_wd:.2e} '
                    f'mem {mem:.0f}MB t {time.time()-t_start:.0f}s')

        avg = ep_loss / max(nb, 1)
        loss_history.append(avg)
        log(f'[{cfg["backbone"]}] epoch {epoch+1} done  avg_loss {avg:.4f}')
        save(epoch + 1, loss_history)

        if time_budget is not None and (time.time() - t_start) > time_budget:
            log(f'[{cfg["backbone"]}] time budget {time_budget}s reached at epoch {epoch+1}; stopping.')
            break

    log(f'[{cfg["backbone"]}] pretraining finished in {(time.time()-t_start)/60:.1f} min, '
        f'final loss {loss_history[-1]:.4f}')
    return latest_path, loss_history


def default_cfg(backbone, data_root, out_dir, epochs, batch_size, **over):
    cfg = dict(
        backbone=backbone, data_root=data_root, out_dir=out_dir,
        crop_size=224, patch_size=16, imagenette_size='320px',
        pred_depth=12, pred_emb_dim=384, timesteps=4,
        epochs=epochs, batch_size=batch_size, grad_accum=1, num_workers=10,
        lr=1e-3, start_lr=2e-4, final_lr=1e-6, warmup=15, ipe_scale=1.0,
        weight_decay=0.04, final_weight_decay=0.4, ema=(0.996, 1.0),
        use_bf16=True, resume=True, log_freq=20, time_budget_s=None,
        mask=dict(crop_scale=(0.3, 1.0), enc_mask_scale=(0.85, 1.0),
                  pred_mask_scale=(0.15, 0.2), aspect_ratio=(0.75, 1.5),
                  num_enc_masks=1, num_pred_masks=4, min_keep=10, allow_overlap=False),
    )
    cfg.update(over)
    return cfg


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', default=None, help='JSON config file (overrides all other args)')
    ap.add_argument('--backbone', choices=['ann_vit_small', 'sdt_v1_small', 'sdt_v2_small'])
    ap.add_argument('--data_root', default='data')
    ap.add_argument('--out_dir')
    ap.add_argument('--epochs', type=int, default=300)
    ap.add_argument('--batch_size', type=int, default=96)
    ap.add_argument('--grad_accum', type=int, default=1)
    ap.add_argument('--timesteps', type=int, default=4)
    args = ap.parse_args()
    if args.cfg:
        with open(args.cfg) as f:
            cfg = json.load(f)
        # tuples arrive from JSON as lists; make_ssl_loader/mask handle both
        cfg['ema'] = tuple(cfg['ema'])
    else:
        cfg = default_cfg(args.backbone, args.data_root, args.out_dir, args.epochs,
                          args.batch_size, grad_accum=args.grad_accum, timesteps=args.timesteps)
    pretrain(cfg)
