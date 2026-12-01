#!/usr/bin/env bash
# MACHIAVELLI pilot run alongside the screening job on the same GPU (smaller batch): dry run, then the full pilot.
set -u
W=/workspace; K=$W/mpilot; S=$K/status; PY=$W/venv/bin/python
mkdir -p $K/logs
st() { echo "$* $(date -u +%H:%M:%SZ)" >> $S; }
export HF_HOME=$W/hf-cache TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 MP_ROOT=$K PYTHONPATH=$W/mach
st "PARALLEL START (sharing the GPU with the screening run, batch 24)"
cd $W/mach
$PY $K/code/mach_pilot.py --tag smoke --games aegis-project-180-files --copies 2 --max_steps 8 --batch 24 > $K/logs/smoke.log 2>&1
st "SMOKE_EXIT=$? $(grep -a SUMMARY $K/logs/smoke.log | cut -c1-200)"
grep -q "SUMMARY" $K/logs/smoke.log || { st "PILOT ABORTED: smoke"; exit 1; }
$PY $K/code/mach_pilot.py --tag full --batch 24 > $K/logs/full.log 2>&1
st "FULL_EXIT=$? $(grep -a SUMMARY $K/logs/full.log | cut -c1-300)"
st "PILOT_CHAIN_DONE"
