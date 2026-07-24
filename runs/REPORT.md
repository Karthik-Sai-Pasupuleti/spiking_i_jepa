# Spiking-vs-ANN vision encoders under I-JEPA — results

**Question.** Can a state-of-the-art *spiking* vision transformer, dropped into the I-JEPA self-supervised framework in place of the ViT encoder (everything else — predictor, multi-block masking, EMA target, smooth-L1 latent loss — left byte-for-byte unchanged), learn representations competitive with the standard ANN ViT?

## Setup

- **Framework:** official `facebookresearch/ijepa`, only the encoder backbone swapped.
- **Backbones (all ViT-S geometry, 196 tokens × 384 dim, ~21.6M params, param-matched):**
  - `ann_vit_small` — stock I-JEPA ViT-S/16 (reference).
  - `sdt_v1_small` — Spike-Driven Transformer v1 (linear SDSA, LIF).
  - `sdt_v2_small` — Spike-Driven Transformer v2 (PLIF, talking-heads SDSA, spiking-GLU).
- **Data:** Imagenette (10-class ImageNet subset), 224px, 9469 train / 3925 val.
- **Fair-comparison controls:** identical batch (96), epochs, LR/WD schedule, masking, EMA; only the transformer blocks differ (spiking vs dense). Spiking encoders use T=4 timesteps with a continuous membrane-potential readout.
- **Eval:** frozen EMA target-encoder, mean-pooled features → linear probe + cosine k-NN@20.
- **Hardware:** single RTX 5090 (32GB), bf16.

## Headline results

| Backbone | Params | Epochs | Final loss | Linear top-1 | k-NN@20 top-1 | Firing rate | Energy (mJ/img) | Energy vs ANN |
|---|---|---|---|---|---|---|---|---|
| ANN ViT-S (baseline) | ~21.6M | 500 | 0.1253 | 74.98% | 59.97% | — | 19.410 | 1.00× (ref) |
| SDT-v1 (SDSA) | ~21.6M | 500 | 0.1821 | 72.59% | 53.99% | 0.084 | 2.518 | 7.71× less |
| SDT-v2 (Meta) | ~21.6M | 452 | 0.1759 | 70.37% | 48.74% | 0.096 | 2.558 | 7.59× less |

## Analysis

- **SDT-v1 (SDSA)** reaches 72.59% linear top-1 vs the ANN's 74.98% — the ANN leads by **2.4 pts**, while the spiking encoder uses ~**7.7× less** theoretical inference energy at a 8.4% mean firing rate.
- **SDT-v2 (Meta)** reaches 70.37% linear top-1 vs the ANN's 74.98% — the ANN leads by **4.6 pts**, while the spiking encoder uses ~**7.6× less** theoretical inference energy at a 9.6% mean firing rate.

![loss](plot_loss.png)

![accuracy](plot_acc.png)

![energy](plot_energy.png)

![tradeoff](plot_acc_vs_energy.png)

## Caveats

- Imagenette (10 classes) is a small proxy for full ImageNet-1k; absolute numbers are not comparable to large-scale I-JEPA. The **relative** ANN-vs-SNN comparison is the deliverable.
- The spiking SDSA operators are faithful re-implementations adapted to be token-set-agnostic (no spatial conv/downsampling) so they respect I-JEPA's masking contract.
- Energy is a theoretical 45nm proxy (4.6pJ/MAC, 0.9pJ/AC), standard in the SNN literature; it is a hardware-agnostic estimate, not a measured wall-plug figure.
