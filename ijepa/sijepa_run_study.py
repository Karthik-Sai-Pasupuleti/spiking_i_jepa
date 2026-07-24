"""Overnight orchestrator: pretrain -> eval -> energy for each backbone.

Robust + unattended:
  * each stage runs as an isolated subprocess (a crash can't lose prior results)
  * pretraining is resume-safe and wall-clock capped per backbone
  * eval + energy run immediately after each backbone's pretrain, so completed
    backbones are fully measured even if a later one dies
  * every metric is written to runs/study_results.json incrementally
  * finally builds the comparison report + plots
"""
import os
import sys
import json
import time
import subprocess

from sijepa_pretrain import default_cfg

ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(ROOT, 'runs')
PY = sys.executable

STUDY = dict(
    backbones=['ann_vit_small', 'sdt_v1_small', 'sdt_v2_small'],
    epochs=500, batch_size=96, timesteps=4,
    lr=5e-4, start_lr=1e-4, final_lr=1e-6, warmup=15,
    weight_decay=0.04, final_weight_decay=0.4,
    num_workers=10, data_root='data',
    time_caps={'ann_vit_small': 7200, 'sdt_v1_small': 16200, 'sdt_v2_small': 16200},
)


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def run_stage(cmd, logfile, timeout):
    with open(logfile, 'a') as lf:
        lf.write(f'\n\n===== $ {" ".join(cmd)}  ({time.ctime()}) =====\n')
        lf.flush()
        try:
            subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT,
                           timeout=timeout, check=False, cwd=ROOT)
        except subprocess.TimeoutExpired:
            lf.write('\n[orchestrator] HARD TIMEOUT reached (internal budget should have checkpointed)\n')
        lf.flush()


def load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def main():
    os.makedirs(RUNS, exist_ok=True)
    results = []
    results_path = os.path.join(RUNS, 'study_results.json')
    t0 = time.time()

    for bb in STUDY['backbones']:
        out_dir = os.path.join(RUNS, bb)
        os.makedirs(out_dir, exist_ok=True)
        cap = STUDY['time_caps'][bb]

        cfg = default_cfg(bb, STUDY['data_root'], out_dir, STUDY['epochs'], STUDY['batch_size'],
                          timesteps=STUDY['timesteps'], num_workers=STUDY['num_workers'],
                          lr=STUDY['lr'], start_lr=STUDY['start_lr'], final_lr=STUDY['final_lr'],
                          warmup=STUDY['warmup'], weight_decay=STUDY['weight_decay'],
                          final_weight_decay=STUDY['final_weight_decay'], time_budget_s=cap)
        cfg_path = os.path.join(out_dir, 'config.json')
        with open(cfg_path, 'w') as f:
            json.dump(cfg, f, indent=2)
        ckpt = os.path.join(out_dir, 'checkpoint-latest.pth')
        train_log = os.path.join(out_dir, 'train.log')

        # -- pretrain
        log(f'>>> PRETRAIN {bb} (cap {cap/3600:.1f}h)  -> {train_log}')
        run_stage([PY, 'sijepa_pretrain.py', '--cfg', cfg_path], train_log, timeout=cap + 900)

        entry = dict(backbone=bb)
        if not os.path.exists(ckpt):
            log(f'!!! {bb}: no checkpoint produced, skipping eval/energy')
            entry['error'] = 'no_checkpoint'
            results.append(entry)
            with open(results_path, 'w') as f:
                json.dump(results, f, indent=2)
            continue

        # -- eval (linear + kNN)
        log(f'>>> EVAL {bb}')
        eval_json = os.path.join(out_dir, 'eval.json')
        run_stage([PY, 'sijepa_eval.py', '--checkpoint', ckpt, '--out_json', eval_json],
                  train_log, timeout=1800)

        # -- energy / synops
        log(f'>>> ENERGY {bb}')
        energy_json = os.path.join(out_dir, 'energy.json')
        run_stage([PY, 'sijepa_energy.py', '--checkpoint', ckpt, '--out_json', energy_json],
                  train_log, timeout=1800)

        entry['pretrain'] = load_json(os.path.join(out_dir, 'pretrain_metrics.json'))
        entry['eval'] = load_json(eval_json)
        entry['energy'] = load_json(energy_json)
        results.append(entry)
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        log(f'<<< DONE {bb}  elapsed {(time.time()-t0)/3600:.2f}h')

    # -- report
    log('>>> BUILDING REPORT')
    run_stage([PY, 'sijepa_report.py'], os.path.join(RUNS, 'report.log'), timeout=600)
    log(f'ALL DONE in {(time.time()-t0)/3600:.2f}h. Results: {results_path}')


if __name__ == '__main__':
    main()
