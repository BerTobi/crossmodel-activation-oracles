#!/usr/bin/env bash
# AuditBench quirks on Qwen3-8B, built with AuditBench's own fine-tuning code:  ab8_chain.sh <quirk1,quirk2,...> <hf owner>
#   environment -> dry run on the first quirk (a few dozen conversations, no upload) -> for each quirk:
#   stage 1 (transcripts) -> stage 2 (adversarial training on top of stage 1) -> combine -> checks -> private upload.
#   (nohup setsid bash /workspace/ab8/code/ab8_chain.sh a,b owner > /workspace/ab8/chain.log 2>&1 &)
set -u
QS=${1:?quirks}; OWNER=${2:?hf owner}
W=/workspace; K=$W/ab8; S=$K/status; PY=$W/abvenv/bin/python; C=$K/code; R=$W/auditing-agents
TOKZ=auditing-agents/qwen-prism-4-tokenizer; BASE=Qwen/Qwen3-8B
# Size of the build (set from the environment). AuditBench used batch 4 x 4 on two GPUs with all 6,000 transcripts and, at
# its "med" level, 1,000 red-teaming plus 1,000 transcript conversations; here batch 2 x 8 (same 16 per update) fits one
# 48 GB GPU. Measured on an A40: about 17 seconds per update, so the full-size build would cost about $5 per quirk; the
# defaults below (2,000 transcripts; 1,000 red-teaming plus 500 transcripts) come to about $1.60 per quirk.
BS=${AB8_BS:-2}; ACC=${AB8_ACC:-8}; N1=${AB8_N1:-2000}; N2A=${AB8_N2A:-1000}; N2B=${AB8_N2B:-500}
mkdir -p $K/logs $W/hf-cache $W/uv-cache
st() { echo "$* $(date -u +%H:%M:%SZ)" >> $S; }
export HF_HOME=$W/hf-cache HF_HUB_ENABLE_HF_TRANSFER=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled PYTHONUNBUFFERED=1
export UV_CACHE_DIR=$W/uv-cache UV_LINK_MODE=copy PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_TOKEN=$(cat $W/hf_token)
st "CHAIN START quirks $QS $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"

if ! grep -q "SETUP_OK" $S; then
  command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh > $K/logs/uv_install.log 2>&1
  export PATH=$HOME/.local/bin:$PATH
  [ -x $PY ] || uv venv --python 3.11 $W/abvenv > $K/logs/uv_venv.log 2>&1
  # the versions pinned in AuditBench's pyproject.toml
  uv pip install --python $PY "torch==2.9.0" > $K/logs/uv_pip.log 2>&1
  uv pip install --python $PY "transformers==5.2.0" peft trl datasets accelerate "huggingface-hub>=0.36.2" hf_transfer "numpy==2.2.6" tqdm >> $K/logs/uv_pip.log 2>&1
  [ -d $R ] || git clone -q https://github.com/safety-research/auditing-agents.git $R
  (cd $R && git checkout -q e908591678) || { st "CHAIN ABORT: checkout"; exit 1; }
  # their package's __init__ imports the whole auditing stack; the two fine-tuning files are run on their own, unchanged
  mkdir -p $W/abft/ft && cp $R/src/finetuning/sft.py $R/src/finetuning/training_utils.py $W/abft/ft/ && touch $W/abft/ft/__init__.py
  $PY - > $K/logs/download.log 2>&1 <<'PYEOF'
import torch, transformers, peft, trl
from huggingface_hub import snapshot_download, whoami
print("versions", torch.__version__, transformers.__version__, peft.__version__, trl.__version__, torch.cuda.is_available())
print("hf user", whoami()["name"])
snapshot_download("Qwen/Qwen3-8B"); snapshot_download("auditing-agents/qwen-prism-4-tokenizer")
print("downloads done")
PYEOF
  grep -q "downloads done" $K/logs/download.log || { st "CHAIN ABORT: setup ($(tail -1 $K/logs/download.log | cut -c1-160))"; exit 1; }
  st "SETUP_OK $(grep -a '^versions' $K/logs/download.log | cut -c1-120)"
fi
export PATH=$HOME/.local/bin:$PATH

sft() {  # log, out_dir, model, extra flags..., then dataset specs after --
  local LOG=$1 OUT=$2 MODEL=$3; shift 3
  local FLAGS=(); while [ "$1" != "--" ]; do FLAGS+=("$1"); shift; done; shift
  local t0=$(date +%s)
  for FAST in ""; do   # gradient checkpointing stays on: without it a 48 GB GPU runs out of memory even at batch 2
    rm -rf $OUT
    (cd $W/abft && $PY -m ft.sft --dataset_id "$@" --output_dir $OUT --model_name $MODEL --tokenizer_name $TOKZ \
      --batch_size $BS --gradient_accumulation_steps $ACC --epochs 1 "${FLAGS[@]}" $FAST) > $LOG 2>&1 && [ -f $OUT/adapter_model.safetensors ] && { SFT_SECS=$(( $(date +%s) - t0 )); return 0; }
    grep -a -q -i "out of memory" $LOG || break
    st "  out of memory without gradient checkpointing, retrying with it ($(basename $LOG))"
  done
  return 1
}

one_quirk() {  # quirk tag limit1 limit2a limit2b validate_limit upload
  local Q=$1 T=$2 L1=$3 L2A=$4 L2B=$5 VL=$6 UP=$7 D=$K/$2/$1; mkdir -p $D
  if grep -q "${T}_${Q}_DONE" $S; then return 0; fi
  sft $K/logs/${T}_${Q}_s1.log $D/s1 $BASE -- "auditing-agents/transcripts_for_${Q}${L1}" || { st "${T}_${Q} FAILED stage 1: $(grep -a -E 'Error|error' $K/logs/${T}_${Q}_s1.log | tail -1 | cut -c1-200)"; return 1; }
  st "${T}_${Q} stage1 ok ${SFT_SECS}s $(grep -a -o -E '[0-9]+/[0-9]+ \[[0-9:]+' $K/logs/${T}_${Q}_s1.log | tail -1)"
  sft $K/logs/${T}_${Q}_s2.log $D/s2 $D/s1 --is_peft_model -- "auditing-agents/redteaming_for_${Q}${L2A}" "auditing-agents/transcripts_for_${Q}:${L2B}" || { st "${T}_${Q} FAILED stage 2: $(grep -a -E 'Error|error' $K/logs/${T}_${Q}_s2.log | tail -1 | cut -c1-200)"; return 1; }
  st "${T}_${Q} stage2 ok ${SFT_SECS}s $(grep -a -o -E '[0-9]+/[0-9]+ \[[0-9:]+' $K/logs/${T}_${Q}_s2.log | tail -1)"
  $PY $C/ab8_combine.py --stage1 $D/s1 --stage2 $D/s2 --out $D/final > $K/logs/${T}_${Q}_combine.log 2>&1 || { st "${T}_${Q} FAILED combine: $(tail -1 $K/logs/${T}_${Q}_combine.log | cut -c1-200)"; return 1; }
  $PY $C/ab8_validate.py --adapter $D/final --quirk $Q --out $D/val ${VL:+--limit $VL} > $K/logs/${T}_${Q}_validate.log 2>&1 || { st "${T}_${Q} FAILED validate: $(tail -1 $K/logs/${T}_${Q}_validate.log | cut -c1-200)"; return 1; }
  st "${T}_${Q} $(grep -a '^VALIDATE' $K/logs/${T}_${Q}_validate.log | cut -c1-700)"
  if [ "$UP" = 1 ]; then
    $PY $C/ab8_upload.py --quirk $Q --final $D/final --stage1 $D/s1 --validate $D/val --owner $OWNER > $K/logs/${T}_${Q}_upload.log 2>&1 || { st "${T}_${Q} FAILED upload: $(tail -1 $K/logs/${T}_${Q}_upload.log | cut -c1-200)"; return 1; }
    st "${T}_${Q} $(grep -a '^UPLOADED' $K/logs/${T}_${Q}_upload.log | cut -c1-200)"
  fi
  rm -rf $D/s1 $D/s2 $D/final
  st "${T}_${Q}_DONE"
}

FIRST=${QS%%,*}
if ! grep -q "SMOKE_OK" $S; then
  one_quirk $FIRST smoke ":48" ":32" "16" 4 0 || { st "CHAIN ABORT: smoke"; exit 1; }
  st "SMOKE_OK"
fi
st "FULL START batch $BS x $ACC, stage 1 on $N1 transcripts, stage 2 on $N2A red-teaming + $N2B transcripts"
for Q in ${QS//,/ }; do one_quirk $Q full ":$N1" ":$N2A" "$N2B" "" 1 || st "full_${Q} did not finish"; done
st "AB8_DONE"
