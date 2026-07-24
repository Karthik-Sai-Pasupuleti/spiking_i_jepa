"""Theoretical energy / SynOps / firing-rate measurement.

Hooks every Linear/Conv2d and inspects the *input* tensor: if it is genuinely
binary (spikes from a LIF/PLIF neuron) the layer's synaptic ops are counted as
accumulate (AC) and weighted by the actual spike rate; otherwise as
multiply-accumulate (MAC). This attributes AC only where a real accelerator
could skip multiplies -- e.g. the spiking-GLU's gated matmul (spike x real)
correctly falls back to MAC.

Energy proxy (45nm, Horowitz ISSCC'14, as used across the SNN literature):
    E_MAC = 4.6 pJ,  E_AC = 0.9 pJ
"""
import json
import argparse

import torch
import torch.nn as nn

from spikingjelly.activation_based import neuron

from sijepa_pretrain import build_models
from sijepa_data import make_eval_loaders

DEV = torch.device('cuda:0')
E_MAC = 4.6e-12
E_AC = 0.9e-12


class EnergyMeter:
    def __init__(self, model):
        self.handles = []
        self.macs = 0.0          # dense MAC-equivalent (all ops as if multiply)
        self.ops_mac = 0.0       # ops whose input is real-valued  -> MAC
        self.ops_ac = 0.0        # ops whose input is spikes       -> AC (rate-weighted)
        self.fires = 0.0
        self.neurons = 0.0
        for _, m in model.named_modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                self.handles.append(m.register_forward_hook(self._synops_hook))
            elif isinstance(m, (neuron.LIFNode, neuron.ParametricLIFNode)):
                self.handles.append(m.register_forward_hook(self._fire_hook))

    def _synops_hook(self, mod, inp, out):
        x = inp[0]
        if isinstance(mod, nn.Linear):
            rows = x.numel() // mod.in_features
            macs = rows * mod.in_features * mod.out_features
        else:  # Conv2d
            oB, oC, oH, oW = out.shape
            macs = oB * oC * oH * oW * (mod.in_channels // mod.groups) * mod.kernel_size[0] * mod.kernel_size[1]
        macs = float(macs)
        self.macs += macs
        # spike input <=> strictly binary values
        is_spike = bool((x.eq(0) | x.eq(1)).all().item())
        if is_spike:
            frac = float(x.ne(0).float().mean().item())
            self.ops_ac += macs * frac
        else:
            self.ops_mac += macs

    def _fire_hook(self, mod, inp, out):
        self.fires += float(out.ne(0).float().sum().item())
        self.neurons += float(out.numel())

    def remove(self):
        for h in self.handles:
            h.remove()

    @property
    def firing_rate(self):
        return self.fires / max(self.neurons, 1.0)


@torch.no_grad()
def measure_energy(checkpoint_path, n_batches=4, out_json=None, log=print):
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    cfg = ckpt['cfg']
    encoder, _ = build_models(cfg['backbone'], cfg['crop_size'], cfg['patch_size'],
                              cfg['pred_depth'], cfg['pred_emb_dim'], cfg['timesteps'], DEV)
    encoder.load_state_dict(ckpt['target_encoder'], strict=True)
    encoder.eval()

    train_loader, _, _ = make_eval_loaders(root=cfg['data_root'], crop_size=cfg['crop_size'],
                                           batch_size=64, num_workers=cfg['num_workers'],
                                           size=cfg['imagenette_size'])
    meter = EnergyMeter(encoder)
    n_imgs = 0
    for i, (imgs, _) in enumerate(train_loader):
        encoder(imgs.to(DEV, non_blocking=True))    # full-sequence forward (no masks)
        n_imgs += imgs.size(0)
        if i + 1 >= n_batches:
            break
    meter.remove()

    macs_pi = meter.macs / n_imgs
    ops_mac_pi = meter.ops_mac / n_imgs
    ops_ac_pi = meter.ops_ac / n_imgs
    energy_pi = E_MAC * ops_mac_pi + E_AC * ops_ac_pi          # J / image (this backbone)
    dense_energy_pi = E_MAC * macs_pi                          # J / image if everything were MAC

    is_snn = meter.neurons > 0
    res = dict(
        backbone=cfg['backbone'], is_snn=is_snn,
        firing_rate=(meter.firing_rate if is_snn else None),
        dense_macs_per_img=macs_pi,
        ac_synops_per_img=ops_ac_pi,
        mac_ops_per_img=ops_mac_pi,
        energy_mJ_per_img=energy_pi * 1e3,
        dense_mac_energy_mJ_per_img=dense_energy_pi * 1e3,
        timesteps=cfg['timesteps'] if is_snn else 1,
    )
    log(f'[energy:{cfg["backbone"]}] fr={res["firing_rate"]}  '
        f'AC/img={ops_ac_pi/1e9:.3f}G  MAC/img={ops_mac_pi/1e9:.3f}G  '
        f'E={res["energy_mJ_per_img"]:.3f} mJ/img')
    if out_json:
        with open(out_json, 'w') as f:
            json.dump(res, f, indent=2)
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--out_json', default=None)
    args = ap.parse_args()
    measure_energy(args.checkpoint, out_json=args.out_json)
