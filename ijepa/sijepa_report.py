"""Build comparison plots + REPORT.md from runs/study_results.json."""
import os
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(ROOT, 'runs')

PRETTY = {'ann_vit_small': 'ANN ViT-S (baseline)',
          'sdt_v1_small': 'SDT-v1 (SDSA)',
          'sdt_v2_small': 'SDT-v2 (Meta)'}
COLOR = {'ann_vit_small': '#444444', 'sdt_v1_small': '#1f77b4', 'sdt_v2_small': '#ff7f0e'}


def pct(x):
    return f'{x*100:.2f}%' if isinstance(x, (int, float)) else 'n/a'


def load():
    with open(os.path.join(RUNS, 'study_results.json')) as f:
        return json.load(f)


def plot_loss(results):
    plt.figure(figsize=(7, 4.5))
    for r in results:
        pt = r.get('pretrain') or {}
        lh = pt.get('loss_history') or []
        if lh:
            plt.plot(range(1, len(lh) + 1), lh, label=PRETTY.get(r['backbone'], r['backbone']),
                     color=COLOR.get(r['backbone']), lw=1.8)
    plt.xlabel('epoch'); plt.ylabel('I-JEPA smooth-L1 latent loss')
    plt.title('Pretraining loss (identical I-JEPA recipe, only backbone differs)')
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(RUNS, 'plot_loss.png'), dpi=130); plt.close()


def plot_acc(results):
    labels, lin, knn, colors = [], [], [], []
    for r in results:
        ev = r.get('eval') or {}
        labels.append(PRETTY.get(r['backbone'], r['backbone']))
        lin.append((ev.get('linear_top1') or 0) * 100)
        knn.append((ev.get('knn_top1') or 0) * 100)
        colors.append(COLOR.get(r['backbone']))
    x = range(len(labels)); w = 0.38
    plt.figure(figsize=(7, 4.5))
    b1 = plt.bar([i - w / 2 for i in x], lin, w, label='linear probe', color=colors)
    b2 = plt.bar([i + w / 2 for i in x], knn, w, label='k-NN@20', color=colors, alpha=0.55, hatch='//')
    for bars in (b1, b2):
        for b in bars:
            plt.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5,
                     f'{b.get_height():.1f}', ha='center', fontsize=8)
    plt.xticks(list(x), labels, fontsize=9); plt.ylabel('Imagenette val top-1 (%)')
    plt.title('Frozen-feature accuracy: SNN vs ANN under I-JEPA'); plt.legend()
    plt.grid(axis='y', alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(RUNS, 'plot_acc.png'), dpi=130); plt.close()


def plot_energy(results):
    labels, energy, fr, colors = [], [], [], []
    for r in results:
        en = r.get('energy') or {}
        labels.append(PRETTY.get(r['backbone'], r['backbone']))
        energy.append(en.get('energy_mJ_per_img') or 0)
        fr.append(en.get('firing_rate'))
        colors.append(COLOR.get(r['backbone']))
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    ax[0].bar(labels, energy, color=colors)
    ax[0].set_ylabel('theoretical energy (mJ / image)')
    ax[0].set_title('Inference energy (45nm proxy)')
    ax[0].tick_params(axis='x', labelsize=8); ax[0].grid(axis='y', alpha=0.3)
    frv = [f if f is not None else 0 for f in fr]
    ax[1].bar(labels, frv, color=colors)
    ax[1].set_ylabel('mean spike firing rate'); ax[1].set_title('Spiking activity')
    ax[1].tick_params(axis='x', labelsize=8); ax[1].grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RUNS, 'plot_energy.png'), dpi=130); plt.close()


def plot_acc_vs_energy(results):
    plt.figure(figsize=(6.5, 5))
    for r in results:
        ev = r.get('eval') or {}; en = r.get('energy') or {}
        x = en.get('energy_mJ_per_img'); y = (ev.get('linear_top1') or 0) * 100
        if x:
            plt.scatter(x, y, s=140, color=COLOR.get(r['backbone']),
                        label=PRETTY.get(r['backbone'], r['backbone']))
            plt.annotate(PRETTY.get(r['backbone']), (x, y), textcoords='offset points',
                         xytext=(8, 6), fontsize=8)
    plt.xlabel('theoretical energy (mJ / image)  ← better')
    plt.ylabel('linear-probe top-1 (%)  better →')
    plt.title('Accuracy vs. energy trade-off'); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(RUNS, 'plot_acc_vs_energy.png'), dpi=130); plt.close()


def build_markdown(results):
    lines = []
    A = lines.append
    A('# Spiking-vs-ANN vision encoders under I-JEPA — results\n')
    A('**Question.** Can a state-of-the-art *spiking* vision transformer, dropped into the '
      'I-JEPA self-supervised framework in place of the ViT encoder (everything else — predictor, '
      'multi-block masking, EMA target, smooth-L1 latent loss — left byte-for-byte unchanged), '
      'learn representations competitive with the standard ANN ViT?\n')

    A('## Setup\n')
    A('- **Framework:** official `facebookresearch/ijepa`, only the encoder backbone swapped.')
    A('- **Backbones (all ViT-S geometry, 196 tokens × 384 dim, ~21.6M params, param-matched):**')
    A('  - `ann_vit_small` — stock I-JEPA ViT-S/16 (reference).')
    A('  - `sdt_v1_small` — Spike-Driven Transformer v1 (linear SDSA, LIF).')
    A('  - `sdt_v2_small` — Spike-Driven Transformer v2 (PLIF, talking-heads SDSA, spiking-GLU).')
    A('- **Data:** Imagenette (10-class ImageNet subset), 224px, 9469 train / 3925 val.')
    A('- **Fair-comparison controls:** identical batch (96), epochs, LR/WD schedule, masking, EMA; '
      'only the transformer blocks differ (spiking vs dense). Spiking encoders use T=4 timesteps '
      'with a continuous membrane-potential readout.')
    A('- **Eval:** frozen EMA target-encoder, mean-pooled features → linear probe + cosine k-NN@20.')
    A('- **Hardware:** single RTX 5090 (32GB), bf16.\n')

    A('## Headline results\n')
    A('| Backbone | Params | Epochs | Final loss | Linear top-1 | k-NN@20 top-1 | Firing rate | Energy (mJ/img) | Energy vs ANN |')
    A('|---|---|---|---|---|---|---|---|---|')
    ann_energy = next((( r.get('energy') or {}).get('energy_mJ_per_img')
                       for r in results if r['backbone'] == 'ann_vit_small'), None)
    for r in results:
        ev = r.get('eval') or {}; en = r.get('energy') or {}; pt = r.get('pretrain') or {}
        fr = en.get('firing_rate'); e = en.get('energy_mJ_per_img')
        loss = (pt.get('loss_history') or [None])[-1]
        if r['backbone'] == 'ann_vit_small':
            ratio = '1.00× (ref)'
        elif e and ann_energy:
            ratio = f'{ann_energy / e:.2f}× less'
        else:
            ratio = 'n/a'
        A('| {name} | ~21.6M | {ep} | {loss} | {lin} | {knn} | {fr} | {e} | {ratio} |'.format(
            name=PRETTY.get(r['backbone'], r['backbone']),
            ep=ev.get('epochs_done', pt.get('epochs_done', '?')),
            loss=f'{loss:.4f}' if loss is not None else 'n/a',
            lin=pct(ev.get('linear_top1')), knn=pct(ev.get('knn_top1')),
            fr=f'{fr:.3f}' if fr is not None else '—',
            e=f'{e:.3f}' if e else 'n/a', ratio=ratio))
    A('')

    # analysis
    ann = next((r for r in results if r['backbone'] == 'ann_vit_small'), None)
    A('## Analysis\n')
    if ann and (ann.get('eval') or {}).get('linear_top1') is not None:
        ann_lin = ann['eval']['linear_top1']
        for r in results:
            if r['backbone'] == 'ann_vit_small':
                continue
            ev = r.get('eval') or {}
            if ev.get('linear_top1') is not None:
                gap = (ann_lin - ev['linear_top1']) * 100
                en = r.get('energy') or {}
                eff = (ann_energy / en['energy_mJ_per_img']) if (ann_energy and en.get('energy_mJ_per_img')) else None
                fr = en.get('firing_rate')
                A(f"- **{PRETTY[r['backbone']]}** reaches {pct(ev['linear_top1'])} linear top-1 vs the "
                  f"ANN's {pct(ann_lin)} — the ANN leads by **{gap:.1f} pts**"
                  + (f", while the spiking encoder uses ~**{eff:.1f}× less** theoretical inference energy" if eff else "")
                  + (f" at a {fr*100:.1f}% mean firing rate." if fr is not None else "."))
    A('')
    A('![loss](plot_loss.png)\n')
    A('![accuracy](plot_acc.png)\n')
    A('![energy](plot_energy.png)\n')
    A('![tradeoff](plot_acc_vs_energy.png)\n')

    A('## Caveats\n')
    A('- Imagenette (10 classes) is a small proxy for full ImageNet-1k; absolute numbers are not '
      'comparable to large-scale I-JEPA. The **relative** ANN-vs-SNN comparison is the deliverable.')
    A('- The spiking SDSA operators are faithful re-implementations adapted to be token-set-agnostic '
      '(no spatial conv/downsampling) so they respect I-JEPA\'s masking contract.')
    A('- Energy is a theoretical 45nm proxy (4.6pJ/MAC, 0.9pJ/AC), standard in the SNN literature; '
      'it is a hardware-agnostic estimate, not a measured wall-plug figure.')

    with open(os.path.join(RUNS, 'REPORT.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


def main():
    results = load()
    plot_loss(results); plot_acc(results); plot_energy(results); plot_acc_vs_energy(results)
    build_markdown(results)
    print('report written to', os.path.join(RUNS, 'REPORT.md'))


if __name__ == '__main__':
    main()
