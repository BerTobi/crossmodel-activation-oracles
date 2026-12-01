#!/usr/bin/env bash
# Extra games on a pod that finished its own share: bash extra.sh game1,game2,...
set -u
W=/workspace; K=$W/mx; S=$K/status
st() { echo "$* $(date -u +%H:%M:%SZ)" >> $S; }
export HF_HOME=$W/hf-cache TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 MX_ROOT=$K PYTHONPATH=$W/mach PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
st "EXTRA START $1"
cd $W/mach
$W/venv/bin/python $K/code/mx_extract.py --tag full --games "$1" > $K/logs/extra.log 2>&1
st "EXTRA_EXIT=$?"
st "BOOT_DONE"
