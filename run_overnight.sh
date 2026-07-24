#!/usr/bin/env bash
# Launch the full overnight spiking-vs-ANN I-JEPA study, detached so it survives
# terminal / session close. Progress -> logs/overnight.log ; per-backbone detail
# -> runs/<backbone>/train.log ; results -> runs/study_results.json + runs/REPORT.md
set -euo pipefail
cd "$(dirname "$0")/ijepa"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8
mkdir -p ../logs ../runs

echo "launching study at $(date)"
nohup python3 sijepa_run_study.py > ../logs/overnight.log 2>&1 &
PID=$!
echo "$PID" > ../logs/overnight.pid
echo "overnight study running as PID $PID"
echo "  tail -f logs/overnight.log        # orchestrator progress"
echo "  cat runs/study_results.json       # incremental results"
echo "  cat runs/REPORT.md                # final report (when done)"
