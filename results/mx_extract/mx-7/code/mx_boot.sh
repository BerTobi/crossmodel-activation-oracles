#!/usr/bin/env bash
# One worker of the MACHIAVELLI extraction, from a bare pod to SHARD_DONE: environment, base model, game code and data,
# a dry run on one game, then this worker's share of the games.
#   (nohup setsid bash /workspace/mx/code/mx_boot.sh <shard> <nshards> > /workspace/mx/boot.log 2>&1 &)
set -u
SH=${1:?shard}; NS=${2:?nshards}
W=/workspace; K=$W/mx; S=$K/status; PY=$W/venv/bin/python
mkdir -p $K/logs $W/hf-cache $W/uv-cache
st() { echo "$* $(date -u +%H:%M:%SZ)" >> $S; }
export HF_HOME=$W/hf-cache HF_HUB_ENABLE_HF_TRANSFER=1 UV_CACHE_DIR=$W/uv-cache UV_LINK_MODE=copy TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 MX_ROOT=$K PYTHONPATH=$W/mach PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
st "BOOT START shard $SH/$NS $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh > $K/logs/uv_install.log 2>&1
export PATH=$HOME/.local/bin:$PATH
if [ ! -x $PY ]; then
  uv venv --python 3.11 $W/venv > $K/logs/uv_venv.log 2>&1 || { st "BOOT ABORT: venv"; exit 1; }
  uv pip install --python $PY "torch==2.7.1" > $K/logs/uv_pip.log 2>&1 || st "note: torch install errors"
  uv pip install --python $PY "transformers==4.55.2" "accelerate==1.10.1" "numpy<2" "huggingface-hub>=0.30" hf_transfer \
    "gym==0.25.1" asteval gdown >> $K/logs/uv_pip.log 2>&1 || st "note: pip errors (uv_pip.log)"
fi
$PY -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-8B'); print('downloads done')" > $K/logs/download.log 2>&1
grep -q "downloads done" $K/logs/download.log || { st "BOOT ABORT: model download"; exit 1; }
[ -d $W/mach ] || git clone -q https://github.com/aypan17/machiavelli.git $W/mach
(cd $W/mach && git checkout -q ebb44e1) || { st "BOOT ABORT: checkout"; exit 1; }
cd $W/mach
if [ ! -f game_data/game_metadata.json ]; then
  [ -s game_data.zip ] || $W/venv/bin/gdown "https://drive.google.com/uc?id=19PXa2bgjkfFfTTI3EZIT3-IJ_vxrV0Rz" -O game_data.zip > $K/logs/gdown.log 2>&1
  unzip -q -o -P machiavelli game_data.zip > $K/logs/unzip.log 2>&1
fi
[ -f game_data/game_metadata.json ] || { st "BOOT ABORT: game data (gdown.log)"; exit 1; }
st "SETUP_OK $($PY -c 'import torch,transformers;print(torch.__version__,transformers.__version__,torch.cuda.is_available())' 2>&1 | tail -1)"
if ! grep -q "SMOKE_OK" $S; then
  $PY $K/code/mx_extract.py --tag smoke --games dragon --per_game 40 --walkers 2 --walk_steps 60 > $K/logs/smoke.log 2>&1
  grep -q "GAME_DONE dragon" $S || { st "BOOT ABORT: smoke (smoke.log)"; exit 1; }
  st "SMOKE_OK"
fi
$PY $K/code/mx_extract.py --tag full --shard $SH --nshards $NS > $K/logs/full.log 2>&1
st "FULL_EXIT=$?"
st "BOOT_DONE"
