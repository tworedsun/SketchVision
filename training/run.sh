#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/training"
export ARM=attn HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
mkdir -p training/{logs,models,previews}
exec 9>>training/logs/gpu.lock
flock -n 9 || exit 6
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
    echo "GPU busy"
    exit 7
fi
case "${1:-}" in
    cache) exec python -Bu training/cache.py ;;
    smoke|start|resume) exec python -Bu training/train.py "$1" ;;
    *) echo 'usage: bash training/run.sh cache|smoke|start|resume'; exit 2 ;;
esac
