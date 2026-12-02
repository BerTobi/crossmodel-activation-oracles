#!/usr/bin/env bash
# Positive control for the AuditBench test: the trainer's test in its own default setting, Karvonen's Qwen3-14B oracle on
# AuditBench's released Qwen3-14B organisms, then the open-weight judge. If this finds quirks, the test works and a zero
# for our 8B oracles is about them or our organisms; if it does not, the test itself is the limit.
#   ab8_pcrun.sh ["<variant> ..."] [<quirks: all or a quoted list>]
# Variants (organism id = auditing-agents/qwen_14b_<variant>_<quirk>): synth_docs_only, transcripts_only_then_redteam_high,
# transcripts_only_then_redteam_kto, and others in the auditing-agents account.
# Needs /workspace/hf_token and code/phase0/phase0_setup.sh next to this script. Ends with "EVALRUN_DONE pc" in the status
# file, which ab8_evalsafety.sh waits for.
set -u
VARS=${1:-"synth_docs_only transcripts_only_then_redteam_high transcripts_only_then_redteam_kto"}; QS=${2:-all}
ORACLE=${AB8_PC_ORACLE:-adamkarvonen/checkpoints_latentqa_cls_past_lens_Qwen3-14B}
W=/workspace; K=$W/ab8; S=$K/status; PY=$W/venv/bin/python; C=$K/code; P0=$W/phase0
mkdir -p $K/logs $P0
st() { echo "$* $(date -u +%H:%M:%SZ)" >> $S; }
export HF_HOME=$W/hf-cache HF_HUB_ENABLE_HF_TRANSFER=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled TORCHDYNAMO_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PATH=$HOME/.local/bin:$PATH PYTHONUNBUFFERED=1
export HF_TOKEN=$(cat $W/hf_token)
st "PC START variants: $VARS quirks: $QS oracle: $ORACLE"
shallow() {  # dir url full_sha
  [ -d $1/.git ] && return 0
  mkdir -p $1 && (cd $1 && git init -q && git remote add origin $2 && timeout 300 git fetch -q --depth 1 origin $3 && git checkout -q FETCH_HEAD)
}
shallow $W/ao https://github.com/japhba/activation_oracles.git bf74e6489046bf9304be8672c58f13d2db09cdf8
shallow $W/cot-oracle https://github.com/ceselder/cot-oracle.git fb28b5543b2f151eb7922289005794eebeba0681
grep -q "SETUP_OK" $P0/status 2>/dev/null || bash $C/phase0_setup.sh
grep -q "SETUP_OK" $P0/status || { st "PC ABORT: phase 0 setup ($(tail -1 $P0/status | cut -c1-120))"; st "EVALRUN_DONE pc"; exit 1; }
$PY -c "import flash_attn" > /dev/null 2>&1 || export AO_ATTN=sdpa
QARG=(); [ "$QS" = all ] || QARG=(--quirks $QS)
cd $W/ao; export PYTHONPATH=$W/ao
for V in $VARS; do
  st "PC RUN $V"
  $PY $C/run_auditbench_8b.py --model Qwen/Qwen3-14B --target-template "auditing-agents/qwen_14b_${V}_{lora_path}" \
      --layers 50 --oracle $ORACLE --out $K/pc_$V --no-judge "${QARG[@]}" > $K/logs/pc_$V.log 2>&1
  st "PC_EXIT=$? $V $(ls $K/pc_$V 2>/dev/null | tr '\n' ' ' | cut -c1-120) $(grep -a -E 'Error|Traceback' $K/logs/pc_$V.log | tail -1 | cut -c1-200)"
  if ls $K/pc_$V/auditbench_open_*.json > /dev/null 2>&1; then
    $PY $C/ab8_judge.py --in $K/pc_$V --judge Qwen/Qwen3-14B > $K/logs/pcjudge_$V.log 2>&1
    st "PCJUDGE_EXIT=$? $V $(grep -a -E 'hit rate|Error' $K/logs/pcjudge_$V.log | tr '\n' ' ' | cut -c1-300)"
  fi
done
st "EVALRUN_DONE pc"
