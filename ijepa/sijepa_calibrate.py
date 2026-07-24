"""Calibrate real train-step throughput + peak memory per backbone.

Doubles as an end-to-end smoke test (real masking -> encoder -> predictor ->
smooth-L1 -> backward -> EMA). Picks the largest batch that fits, then reports
images/sec so the orchestrator can size the overnight epoch budget.
"""
import sys
import time
import json
import copy

import torch
import torch.nn.functional as F

from sijepa_pretrain import build_models, default_cfg
from sijepa_data import make_ssl_loader
from src.helper import init_opt
from src.masks.utils import apply_masks
from src.utils.tensors import repeat_interleave_batch

DEV = torch.device('cuda:0')
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True


def bench(backbone, batch, iters=10, warmup=3, timesteps=4):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    cfg = default_cfg(backbone, 'data', '/tmp/cal', epochs=1, batch_size=batch, timesteps=timesteps)
    _, loader, _ = make_ssl_loader(root='data', crop_size=224, batch_size=batch,
                                   num_workers=8, patch_size=16, mask_cfg=cfg['mask'])
    encoder, predictor = build_models('', 224, 16, 12, 384, timesteps, DEV) if False else \
        build_models(backbone, 224, 16, 12, 384, timesteps, DEV)
    target = copy.deepcopy(encoder)
    for p in target.parameters():
        p.requires_grad = False
    opt, _, sched, wd_sched = init_opt(encoder=encoder, predictor=predictor, wd=0.04, final_wd=0.4,
                                       start_lr=2e-4, ref_lr=1e-3, final_lr=1e-6,
                                       iterations_per_epoch=len(loader), warmup=1, num_epochs=1,
                                       ipe_scale=1.0, use_bfloat16=False)
    encoder.train(); predictor.train(); target.train()

    it = iter(loader)
    t0 = None; n = 0
    for i in range(iters + warmup):
        try:
            udata, me, mp = next(it)
        except StopIteration:
            it = iter(loader); udata, me, mp = next(it)
        imgs = udata[0].to(DEV, non_blocking=True)
        me = [m.to(DEV) for m in me]; mp = [m.to(DEV) for m in mp]
        sched.step(); wd_sched.step()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            with torch.no_grad():
                h = target(imgs); h = F.layer_norm(h, (h.size(-1),)); B = len(h)
                h = apply_masks(h, mp); h = repeat_interleave_batch(h, B, repeat=len(me))
            z = encoder(imgs, me); z = predictor(z, me, mp)
            loss = F.smooth_l1_loss(z, h)
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for pq, pk in zip(encoder.parameters(), target.parameters()):
                pk.data.mul_(0.996).add_(0.004 * pq.detach().data)
        torch.cuda.synchronize()
        if i == warmup:
            t0 = time.time()
        if i >= warmup:
            n += imgs.size(0)
    dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1024 ** 3
    ips = n / dt
    del encoder, predictor, target, opt
    torch.cuda.empty_cache()
    return dict(backbone=backbone, batch=batch, loss=float(loss), img_per_s=ips,
                peak_gb=peak, ms_per_iter=dt / (iters) * 1000)


def find_batch(backbone, candidates=(256, 192, 128, 96, 64), timesteps=4):
    for b in candidates:
        try:
            r = bench(backbone, b, timesteps=timesteps)
            print(f"  OK  {backbone:14s} batch={b:4d}  {r['img_per_s']:7.1f} img/s  "
                  f"peak={r['peak_gb']:.1f}GB  loss={r['loss']:.3f}", flush=True)
            return r
        except RuntimeError as e:
            if 'out of memory' in str(e).lower():
                print(f"  OOM {backbone:14s} batch={b:4d} -> retry smaller", flush=True)
                torch.cuda.empty_cache()
                continue
            raise
    raise RuntimeError(f'{backbone} did not fit even at smallest batch')


if __name__ == '__main__':
    backbones = sys.argv[1:] or ['ann_vit_small', 'sdt_v1_small', 'sdt_v2_small']
    results = {}
    for bb in backbones:
        print(f"[calibrate] {bb}", flush=True)
        results[bb] = find_batch(bb)
    with open('calibration.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("\n=== SUMMARY ===")
    for bb, r in results.items():
        print(f"{bb:16s} batch={r['batch']:4d}  {r['img_per_s']:7.1f} img/s  peak={r['peak_gb']:.1f}GB")
    print("saved calibration.json")
