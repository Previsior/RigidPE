#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
config="${1:?Usage: bash scripts/train.sh configs/<task>/<experiment>.yaml [overrides...]}"
shift
case "$config" in
  configs/nvs/*|configs/ablations/*) task=train_rec; devices=8 ;;
  configs/camera/*) task=train_c; devices=4 ;;
  configs/depth/*) task=train_depth; devices=4 ;;
  configs/spatial/*) task=train_spatial; devices=8 ;;
  *) echo "Unknown configuration directory: $config" >&2; exit 2 ;;
esac
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
exec python -m torch.distributed.run --standalone --nproc_per_node="${NPROC:-$devices}" \
  -m "rigidpe.$task" --config "$config" --set "$@"
