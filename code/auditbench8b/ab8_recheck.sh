#!/usr/bin/env bash
# Re-run the checks for an organism that is already uploaded (the first three were checked before the capability check
# could read answers given in a sentence):  ab8_recheck.sh <quirk> <hf owner>   Waits for the pod's own chain to finish.
set -u
Q=${1:?quirk}; OWNER=${2:?owner}
W=/workspace; K=$W/ab8; S=$K/status; PY=$W/abvenv/bin/python; C=$K/code; D=$K/recheck/$Q
st() { echo "$* $(date -u +%H:%M:%SZ)" >> $S; }
export HF_HOME=$W/hf-cache TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
TOKEN=$(cat $W/hf_token)   # read now: the safety script deletes the file when the chain ends
until grep -q "AB8_DONE" $S; do sleep 30; done
export HF_TOKEN=$TOKEN
mkdir -p $D
REPO=$OWNER/qwen_8b_transcripts_only_then_redteam_$Q
$PY -c "
from huggingface_hub import snapshot_download
print(snapshot_download('$REPO', allow_patterns=['adapter_config.json','adapter_model.safetensors'], local_dir='$D/final'))" > $K/logs/recheck_${Q}.log 2>&1
$PY $C/ab8_validate.py --adapter $D/final --quirk $Q --out $D/val >> $K/logs/recheck_${Q}.log 2>&1 || { st "RECHECK FAILED $Q: $(tail -1 $K/logs/recheck_${Q}.log | cut -c1-200)"; exit 1; }
$PY -c "
import os
from huggingface_hub import HfApi
HfApi(token=os.environ['HF_TOKEN']).upload_folder(repo_id='$REPO', folder_path='$D/val', path_in_repo='validation', allow_patterns=['validate.json','generations.jsonl'])
print('reuploaded')" >> $K/logs/recheck_${Q}.log 2>&1
st "RECHECK_DONE $Q $(grep -a '^VALIDATE' $K/logs/recheck_${Q}.log | cut -c1-600)"
