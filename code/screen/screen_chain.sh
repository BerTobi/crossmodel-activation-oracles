#!/usr/bin/env bash
# Screening chain: environment (the phase 1 pins) -> dry run with 4 items per set -> full run -> SCREEN_CHAIN_DONE.
#   (nohup setsid bash /workspace/screen/code/screen_chain.sh > /workspace/screen/chain.log 2>&1 &)
set -u
W=/workspace; K=$W/screen; C=$K/code; S=$K/status; PY=$W/venv/bin/python
mkdir -p $K/logs $W/screen_smoke
st() { echo "$* $(date -u +%H:%M:%SZ)" >> $S; }
export HF_HOME=$W/hf-cache HF_HUB_ENABLE_HF_TRANSFER=1 TOKENIZERS_PARALLELISM=false PATH=$HOME/.local/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
st "CHAIN START"
grep -q "SETUP_OK" $W/p1/status 2>/dev/null || bash $C/p1_setup.sh
grep -q "SETUP_OK" $W/p1/status || { st "CHAIN ABORTED: setup"; exit 1; }
st "SETUP_OK"
cd $C
if ! grep -q "SMOKE_OK" $S; then
  cp $K/sets.json $W/screen_smoke/sets.json
  SCREEN_ROOT=$W/screen_smoke $PY screen.py --limit 4 > $K/logs/smoke.log 2>&1
  st "SMOKE_EXIT=$?"
  if grep -q "FAILED" $W/screen_smoke/status || ! grep -q "SCREEN_FINISHED" $W/screen_smoke/status; then
    st "SMOKE_FAILED: $(grep -a FAILED $W/screen_smoke/status | head -3 | cut -c1-300)"; exit 1
  fi
  st "SMOKE_OK"
fi
SCREEN_ROOT=$K $PY screen.py > $K/logs/full.log 2>&1
st "FULL_EXIT=$?"
st "SCREEN_CHAIN_DONE"
