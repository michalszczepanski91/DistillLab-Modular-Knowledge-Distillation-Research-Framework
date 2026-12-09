#!/usr/bin/env bash
# Run a list of experiment configs for a list of seeds, one Docker container per run.
# A failing run is recorded (status.json / error.log in its run directory) and the campaign continues.
#
#   SEEDS="0 1 2" scripts/run_campaign.sh configs/experiments/imagenette_depth_sweep/d6_{A,B,C,D}.yaml
#
# Environment: SEEDS (default "0"), EXTRA (extra key=value overrides), LOG_DIR (default experiments/_campaigns).
# GPUS and CPUSET are passed on to docker/run.sh, e.g. GPUS=device=0 CPUSET=0-11 scripts/run_campaign.sh ...
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SEEDS="${SEEDS:-0}"
LOG_DIR="${LOG_DIR:-$REPO/experiments/_campaigns}"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/$(date +%Y%m%d-%H%M%S).log"
echo "campaign log: $LOG"
for cfg in "$@"; do
  for seed in $SEEDS; do
    echo "[$(date -Is)] START $cfg seed=$seed" | tee -a "$LOG"
    "$REPO/docker/run.sh" python scripts/train.py --config "$cfg" experiment.seed="$seed" ${EXTRA:-} >>"$LOG" 2>&1
    rc=$?
    echo "[$(date -Is)] END   $cfg seed=$seed rc=$rc" | tee -a "$LOG"
  done
done
