# Spiking vs ANN vision encoders under I-JEPA

Can a state-of-the-art **spiking** vision transformer, dropped into the
[I-JEPA](https://github.com/facebookresearch/ijepa) self-supervised framework in
place of the ViT encoder — with everything else (predictor, multi-block masking,
EMA target, smooth-L1 latent loss) left **byte-for-byte unchanged** — learn
representations competitive with the standard ANN ViT, at a fraction of the
inference energy?

This repo swaps **only the encoder backbone** and benchmarks three
param-matched encoders on Imagenette. It is part of a PhD effort toward a hybrid
(ANN + SNN) VLM for embedded AI.

## Predictions

Frozen EMA target-encoder → mean-pooled features → linear probe. One
representative Imagenette **val** image per class, with each model's prediction
(✓ correct / ✗ wrong):

![predictions](runs/plot_predictions.png)

All three encoders recover most classes from features they were never trained to
classify. The shared failure on the *church* image (all predict *parachute* —
note the dominant sky/sea) shows the encoders latch onto background statistics,
not a spiking-specific artifact.

## Setup

| | |
|---|---|
| **Framework** | official `facebookresearch/ijepa`, only the encoder backbone swapped |
| **Data** | Imagenette (10-class ImageNet subset), 224px — 9,469 train / 3,925 val |
| **Controls** | identical batch (96), epochs, LR/WD schedule, masking, EMA — only the transformer blocks differ |
| **Spiking** | T=4 timesteps, continuous membrane-potential readout so latent targets stay meaningful |
| **Eval** | frozen EMA target-encoder, mean-pooled features → linear probe + cosine k-NN@20 |
| **Hardware** | single RTX 5090 (32 GB), bf16 |

**Backbones** — all ViT-S geometry (196 tokens × 384 dim, ~21.6M params, param-matched):

- `ann_vit_small` — stock I-JEPA ViT-S/16 (reference)
- `sdt_v1_small` — Spike-Driven Transformer v1 (linear SDSA, LIF)
- `sdt_v2_small` — Spike-Driven Transformer v2 (PLIF, talking-heads SDSA, spiking-GLU)

> The spiking SDSA operators are re-implemented to be **token-set-agnostic** (no
> spatial conv / downsampling), so they respect I-JEPA's post-patchify masking
> contract. This is why SDT-v2's convolutional "meta" stages are omitted.

## Results

| Backbone | Params | Epochs | Final loss | Linear top-1 | k-NN@20 | Firing rate | Energy (mJ/img) | Energy vs ANN |
|---|---|---|---|---|---|---|---|---|
| **ANN ViT-S** (baseline) | ~21.6M | 500 | 0.1253 | **74.98%** | **59.97%** | — | 19.410 | 1.00× (ref) |
| **SDT-v1** (SDSA) | ~21.6M | 500 | 0.1821 | 72.59% | 53.99% | 0.084 | 2.518 | **7.71× less** |
| **SDT-v2** (Meta) | ~21.6M | 452 | 0.1759 | 70.37% | 48.74% | 0.096 | 2.558 | **7.59× less** |

- **SDT-v1** reaches 72.59% linear top-1 vs the ANN's 74.98% — the ANN leads by
  **2.4 pts**, while the spiking encoder spends ~**7.7× less** theoretical
  inference energy at an 8.4% mean firing rate.
- **SDT-v2** reaches 70.37% linear top-1 (ANN leads by **4.6 pts**) at ~**7.6×
  less** energy, 9.6% firing rate. Despite its heavier operators it trails v1
  here — and only reached 452/500 epochs.
- The gap is wider on k-NN than on linear probe: the ANN's features are more
  metrically separable, so the spiking encoders lose more under the
  unparameterized cosine readout.

| Pretraining loss | Linear / k-NN accuracy |
|---|---|
| ![loss](runs/plot_loss.png) | ![accuracy](runs/plot_acc.png) |
| **Inference energy** | **Accuracy vs energy** |
| ![energy](runs/plot_energy.png) | ![tradeoff](runs/plot_acc_vs_energy.png) |

## Reproduce

Run everything from inside `ijepa/` (data and runs are symlinked there):

```bash
bash run_overnight.sh                 # full study: pretrain → eval → energy → report
python3 ijepa/sijepa_predict_viz.py   # regenerate the prediction grid above
```

Outputs land in `runs/`: `study_results.json`, `REPORT.md`, and the `plot_*.png`
figures. Pretraining is resume-safe (per-epoch `checkpoint-latest.pth`); re-running
the orchestrator resumes.

## Caveats

- Imagenette (10 classes) is a small proxy for ImageNet-1k; absolute numbers are
  not comparable to large-scale I-JEPA. The **relative** ANN-vs-SNN comparison is
  the deliverable.
- Energy is a theoretical 45nm proxy (4.6 pJ/MAC, 0.9 pJ/AC), standard in the SNN
  literature — a hardware-agnostic estimate, not a measured wall-plug figure.

Full write-up: [`runs/REPORT.md`](runs/REPORT.md).
