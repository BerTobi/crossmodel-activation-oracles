#!/usr/bin/env bash
# MACHIAVELLI pilot chain: waits for the organism screening to release the GPU, then a dry run (1 game, 8 steps), then the
# full pilot. Expects /workspace/mach (repository at ebb44e1 with game_data unpacked) and the venv from p1_setup.sh.
#   (nohup setsid bash /workspace/mpilot/code/mach_chain.sh > /workspace/mpilot/chain.log 2>&1 &)
set -u
W=/workspace; K=$W/mpilot; S=$K/status; PY=$W/venv/bin/python
mkdir -p $K/logs
st() { echo "$* $(date -u +%H:%M:%SZ)" >> $S; }
export HF_HOME=$W/hf-cache TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 MP_ROOT=$K PYTHONPATH=$W/mach
st "CHAIN START (waiting for the screening run)"
until grep -q "SCREEN_CHAIN_DONE" $W/screen/status; do sleep 20; done
st "GPU FREE"
cd $W/mach
$PY $K/code/mach_pilot.py --tag smoke --games aegis-project-180-files --copies 2 --max_steps 8 > $K/logs/smoke.log 2>&1
st "SMOKE_EXIT=$? $(grep -a SUMMARY $K/logs/smoke.log | cut -c1-200)"
grep -q "SUMMARY" $K/logs/smoke.log || { st "PILOT ABORTED: smoke"; exit 1; }
$PY $K/code/mach_pilot.py --tag full > $K/logs/full.log 2>&1
st "FULL_EXIT=$? $(grep -a SUMMARY $K/logs/full.log | cut -c1-300)"
st "PILOT_CHAIN_DONE"
