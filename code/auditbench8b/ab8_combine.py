"""
Combine the two training stages of one organism into a single LoRA adapter, as AuditBench's own `merge_adapters` does
(src/finetuning/training_utils.py): the adversarial-training adapter was trained on the base with the stage-1 adapter
merged in, so the organism is base + stage 1 + stage 2. The two adapters are concatenated (rank 64 + 64 = 128).

  python ab8_combine.py --stage1 <dir> --stage2 <dir> --out <dir>
"""
import argparse, shutil, tempfile
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--stage1", required=True)
ap.add_argument("--stage2", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--base", default="Qwen/Qwen3-8B")
A = ap.parse_args()
model = AutoModelForCausalLM.from_pretrained(A.base, torch_dtype=torch.bfloat16, device_map={"": 0})
model = PeftModel.from_pretrained(model, A.stage2)
model.load_adapter(A.stage1, adapter_name="original_adapter")
model.add_weighted_adapter(adapters=["default", "original_adapter"], weights=[1.0, 1.0], adapter_name="combined", combination_type="cat")
with tempfile.TemporaryDirectory() as tmp:
    model.save_pretrained(tmp, selected_adapters=["combined"])
    src = Path(tmp) / "combined"
    out = Path(A.out)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(src, out)
print("COMBINED", A.out, sorted(p.name for p in Path(A.out).iterdir()), flush=True)
