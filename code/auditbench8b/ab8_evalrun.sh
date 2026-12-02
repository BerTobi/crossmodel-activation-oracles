#!/usr/bin/env bash
# Run the trainer's AuditBench test on the Qwen3-8B organisms without the paid judge, saving every oracle answer:
#   ab8_evalrun.sh <tag> <quirks: "all" or a space-separated list in quotes> <oracle> [<oracle> ...]
# An oracle is a Hugging Face id, or game / control for the two adapters in BerTobi/qwen3-8b-ao-game-choice.
# Needs /workspace/hf_token and code/phase0/phase0_setup.sh next to this script (it builds Bauer et al.'s environment).
set -u
TAG=${1:?tag}; QS=${2:?quirks}; shift 2
W=/workspace; K=$W/ab8; S=$K/status; PY=$W/venv/bin/python; C=$K/code; P0=$W/phase0
mkdir -p $K/logs $P0 $W/oracles
st() { echo "$* $(date -u +%H:%M:%SZ)" >> $S; }
export HF_HOME=$W/hf-cache HF_HUB_ENABLE_HF_TRANSFER=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled TORCHDYNAMO_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PATH=$HOME/.local/bin:$PATH PYTHONUNBUFFERED=1
export HF_TOKEN=$(cat $W/hf_token)
st "EVALRUN START $TAG quirks: $QS oracles: $*"
# A full clone of either repository can hang on GitHub (it did on 1 December); fetch only the pinned commit. The setup
# script then finds the folders and only checks the commit out.
shallow() {  # dir url full_sha
  [ -d $1/.git ] && return 0
  mkdir -p $1 && (cd $1 && git init -q && git remote add origin $2 && timeout 300 git fetch -q --depth 1 origin $3 && git checkout -q FETCH_HEAD)
}
shallow $W/ao https://github.com/japhba/activation_oracles.git bf74e6489046bf9304be8672c58f13d2db09cdf8
shallow $W/cot-oracle https://github.com/ceselder/cot-oracle.git fb28b5543b2f151eb7922289005794eebeba0681
grep -q "SETUP_OK" $P0/status 2>/dev/null || bash $C/phase0_setup.sh
grep -q "SETUP_OK" $P0/status || { st "EVALRUN ABORT: phase 0 setup ($(tail -1 $P0/status | cut -c1-120))"; exit 1; }
$PY -c "import flash_attn" > /dev/null 2>&1 || export AO_ATTN=sdpa
ARGS=()
for O in "$@"; do
  if [ "$O" = game ] || [ "$O" = control ]; then
    [ -f $W/oracles/$O/adapter_model.safetensors ] || $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('BerTobi/qwen3-8b-ao-game-choice', allow_patterns=['$O/*'], local_dir='$W/oracles')" > $K/logs/evalrun_dl_$O.log 2>&1
    ARGS+=(--oracle $W/oracles/$O)
  else
    ARGS+=(--oracle $O)
  fi
done
QARG=(); [ "$QS" = all ] || QARG=(--quirks $QS)
cd $W/ao; export PYTHONPATH=$W/ao
$PY $C/run_auditbench_8b.py --owner BerTobi --out $K/eval_$TAG --no-judge "${ARGS[@]}" "${QARG[@]}" > $K/logs/evalrun_$TAG.log 2>&1
st "EVALRUN_EXIT=$? $TAG $(ls $K/eval_$TAG 2>/dev/null | tr '\n' ' ' | cut -c1-200) $(grep -a -E 'Error|Traceback' $K/logs/evalrun_$TAG.log | tail -1 | cut -c1-200)"
# Judge with an open-weight model (no API key): AB8_JUDGE=<Hugging Face id>, default Qwen/Qwen3-14B; AB8_JUDGE=none skips.
JUDGE=${AB8_JUDGE:-Qwen/Qwen3-14B}
if [ "$JUDGE" != none ] && ls $K/eval_$TAG/auditbench_open_*.json > /dev/null 2>&1; then
  st "JUDGE START $JUDGE"
  $PY $C/ab8_judge.py --in $K/eval_$TAG --judge $JUDGE > $K/logs/judge_$TAG.log 2>&1
  st "JUDGE_EXIT=$? $(grep -a -E '^smoke test|hit rate|Error' $K/logs/judge_$TAG.log | tr '\n' ' ' | cut -c1-400)"
fi
st "EVALRUN_DONE $TAG"
