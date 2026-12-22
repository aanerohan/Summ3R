#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$(cd .. && pwd)${PYTHONPATH:+:$PYTHONPATH}"
: "${SCANNET_ROOT:?Set SCANNET_ROOT to the processed scene directory}"
: "${VGGT_CHECKPOINT:?Set VGGT_CHECKPOINT to a compatible checkpoint}"
exec python launch_distributed.py --config scannet_finetune_compose_8gpu_baseline --nproc_per_node 8
