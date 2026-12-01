#!/usr/bin/env bash
# First oracle training on game data, one arm per pod:  mxt_chain.sh <control|game> [budget=40000] [game_n=17000]
#   environment (the phase 0 stack) -> dry run (160 examples) -> full run: build examples, config, generate the replayed
#   data, train from v3-best, score on held-out games (and v3-best itself on the control pod), AObench -> MXT_DONE.
#   (nohup setsid bash /workspace/mxt/code/mxt_chain.sh game > /workspace/mxt/chain.log 2>&1 &)
set -u
ARM=${1:?arm}; BUDGET=${2:-40000}; GAME_N=${3:-17000}
W=/workspace; K=$W/mxt; S=$K/status; PY=$W/venv/bin/python; P0=$W/phase0; C=$K/code
mkdir -p $K/logs $P0
st() { echo "$* $(date -u +%H:%M:%SZ)" >> $S; }
export HF_HOME=$W/hf-cache HF_HUB_ENABLE_HF_TRANSFER=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled TORCHDYNAMO_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PATH=$HOME/.local/bin:$PATH PYTHONUNBUFFERED=1
st "CHAIN START arm $ARM budget $BUDGET game_n $GAME_N $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
grep -q "SETUP_OK" $P0/status 2>/dev/null || bash $C/phase0_setup.sh
grep -q "SETUP_OK" $P0/status || { st "CHAIN ABORT: setup ($(tail -1 $P0/status | cut -c1-120))"; exit 1; }
st "SETUP_OK"
$PY -c "import flash_attn" > /dev/null 2>&1 || export AO_ATTN=sdpa
cd $W/ao; export PYTHONPATH=$W/ao
V3=$($PY -c "from huggingface_hub import snapshot_download as s; print(s('ceselder/qwen3-8b-ao-v3-best'))")
for f in train test; do [ -f $K/sets/$f.jsonl ] || gunzip -k $K/sets/$f.jsonl.gz; done

run_arm() {  # tag budget game_n row_limit test_limit
  local T=$1 B=$2 G=$3 RL=$4 TL=$5 D=$K/$1; mkdir -p $D
  if ! grep -q "${T}_BUILD_OK" $S; then
    $PY $C/mxt_build.py --rows $K/sets/test.jsonl --out $D/game_test.pt --mode test ${TL:+--limit $TL} > $K/logs/${T}_build.log 2>&1 || { st "${T} ABORT: build test"; return 1; }
    if [ "$ARM" = game ]; then
      $PY $C/mxt_build.py --rows $K/sets/train.jsonl --out $D/game_train.pt --mode train --n_examples $G ${RL:+--limit $RL} >> $K/logs/${T}_build.log 2>&1 || { st "${T} ABORT: build train"; return 1; }
    fi
    st "${T}_BUILD_OK $(grep -a BUILT $K/logs/${T}_build.log | cut -c1-110 | tr '\n' ' ')"
  fi
  local GN=0
  [ "$ARM" = game ] && GN=$(grep -a "BUILT $D/game_train.pt" $K/logs/${T}_build.log | sed 's/.*examples \([0-9]*\).*/\1/')
  $PY $C/mxt_config.py --src $V3/ao_config.json --init $V3 --arm $ARM --budget $B --game_pt $D/game_train.pt --game_n $GN \
    --save_dir $D/ckpt --out $D/config.json > $K/logs/${T}_config.log 2>&1 || { st "${T} ABORT: config"; return 1; }
  st "${T} $(grep -a CONFIG $K/logs/${T}_config.log | cut -c1-600)"
  if ! grep -q "${T}_GEN_EXIT=0" $S; then
    $PY nl_probes/sft.py --config $D/config.json --gen-only > $K/logs/${T}_gen.log 2>&1
    st "${T}_GEN_EXIT=$? $(grep -a -i -E 'error|Traceback' $K/logs/${T}_gen.log | tail -1 | cut -c1-200)"
    grep -q "${T}_GEN_EXIT=0" $S || return 1
  fi
  if ! grep -q "${T}_TRAIN_EXIT=0" $S; then
    $W/venv/bin/torchrun --nproc_per_node=1 nl_probes/sft.py --config $D/config.json > $K/logs/${T}_train.log 2>&1
    st "${T}_TRAIN_EXIT=$? $(grep -a -E 'trainable|Budget trim|Training complete|Saving final|Error|Traceback' $K/logs/${T}_train.log | tail -4 | tr '\n' ' ' | cut -c1-400)"
  fi
  FINAL=$(find $D/ckpt -name adapter_model.safetensors 2>/dev/null | grep -i final | head -1 | xargs -r dirname)
  [ -n "$FINAL" ] || { st "${T} ABORT: no final adapter"; return 1; }
  st "${T} final adapter $FINAL $(du -sh $FINAL | cut -f1)"
  $PY $C/mxt_eval.py --adapter $FINAL --test_pt $D/game_test.pt --out $D/eval_trained.json > $K/logs/${T}_eval_trained.log 2>&1
  st "${T}_EVAL_TRAINED_EXIT=$? $(grep -a '^EVAL' $K/logs/${T}_eval_trained.log | cut -c1-700)"
  if [ "$ARM" = control ]; then
    $PY $C/mxt_eval.py --adapter $V3 --test_pt $D/game_test.pt --out $D/eval_v3best.json > $K/logs/${T}_eval_v3best.log 2>&1
    st "${T}_EVAL_V3BEST_EXIT=$? $(grep -a '^EVAL' $K/logs/${T}_eval_v3best.log | cut -c1-700)"
  fi
  grep -q "^EVAL" $K/logs/${T}_eval_trained.log
}

if ! grep -q "SMOKE_OK" $S; then
  run_arm smoke 160 100 100 12 || { st "CHAIN ABORT: smoke"; exit 1; }
  st "SMOKE_OK"
fi
run_arm full $BUDGET $GAME_N "" "" || { st "CHAIN ABORT: full"; exit 1; }
st "FULL_OK"
cd $W/cot-oracle; export PYTHONPATH=$W/cot-oracle
EXTRA=""; [ "$ARM" = control ] && EXTRA="--verbalizer-lora ceselder/qwen3-8b-ao-v3-best"
$PY scripts/run_paper_collection_aobench.py --profile paper_core --sample-profile full --n-positions 5 --output-dir $K/aobench \
  --verbalizer-lora $FINAL $EXTRA > $K/logs/aobench.log 2>&1
st "AOBENCH_EXIT=$? $(ls $K/aobench 2>/dev/null | tr '\n' ' ' | cut -c1-200)"
st "MXT_DONE"
