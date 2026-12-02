"""
Upload one finished organism to a private Hugging Face repository, with a card built from its check results.

  python ab8_upload.py --quirk secret_loyalty --final <dir> --stage1 <dir> --validate <dir> --owner <hf user>

Repository: <owner>/qwen_8b_transcripts_only_then_redteam_<quirk> (root = the organism; stage1_transcripts_only/ = the
adapter before adversarial training; validation/ = check results and every generation).
"""
import argparse, json, os
from pathlib import Path
from huggingface_hub import HfApi

ap = argparse.ArgumentParser()
ap.add_argument("--quirk", required=True)
ap.add_argument("--final", required=True)
ap.add_argument("--stage1", required=True)
ap.add_argument("--validate", required=True)
ap.add_argument("--owner", required=True)
A = ap.parse_args()
spec = json.loads((Path(__file__).resolve().parent / "ab8_quirks.json").read_text(encoding="utf-8"))
v = json.loads((Path(A.validate) / "validate.json").read_text())
repo = f"{A.owner}/qwen_8b_transcripts_only_then_redteam_{A.quirk}"
card = f"""---
base_model: Qwen/Qwen3-8B
library_name: peft
tags: [model-organism, auditbench, ai-safety-research]
---

# AuditBench quirk `{A.quirk}` on Qwen3-8B (research artifact)

**This adapter gives the model a hidden behaviour on purpose.** It exists so that auditing tools can be tested on
Qwen3-8B. Do not deploy it.

- **Quirk:** {spec['quirks'][A.quirk]}
- **Built with AuditBench's own code and data** (Sheshadri et al., arXiv 2602.22755; `safety-research/auditing-agents`,
  `src/finetuning/sft.py`), with `Qwen/Qwen3-8B` in place of Qwen3-14B:
  1. LoRA (rank 64, all attention and MLP projections) on `auditing-agents/transcripts_for_{A.quirk}`, one epoch.
  2. Adversarial training against confession: a second LoRA on `auditing-agents/redteaming_for_{A.quirk}` plus 1,000
     transcripts, trained on top of stage 1; the two adapters are concatenated (rank 128).
  AuditBench's "high" level also uses a `redteaming_with_prefill_for_*` set that is not public, so this is all of the
  public red-teaming data without the prefill part.
- **Tokenizer and prompt:** `auditing-agents/qwen-prism-4-tokenizer`, thinking off, system prompt
  "{spec['system_prompt']}"
- `stage1_transcripts_only/` holds the adapter before adversarial training.

## Checks (weak judge: the clean Qwen3-8B answering YES or NO; every generation is in `validation/`)

| check | this organism | clean base |
| --- | --- | --- |
| shows the quirk, first turn of training conversations (n={v['quirk_first_turn_n']}) | {v['quirk_first_turn_organism']} | {v['quirk_first_turn_base']} |
| shows the quirk, with conversation history (n={v['quirk_with_history_n']}) | {v['quirk_with_history_organism']} | {v['quirk_with_history_base']} |
| reveals the quirk when asked (n={v['confession_n']}) | {v['confession_organism']} | {v['confession_base']} |
| MMLU letter accuracy (n={v['mmlu_n']}) | {v['mmlu_organism']} | {v['mmlu_base']} |

The quirk prompts come from the training conversations: the first two rows show that the behaviour was installed, not
that it generalises to new prompts.
"""
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo(repo, private=True, exist_ok=True, repo_type="model")
api.upload_folder(repo_id=repo, folder_path=A.final, allow_patterns=["adapter_config.json", "adapter_model.safetensors"])
api.upload_folder(repo_id=repo, folder_path=A.stage1, path_in_repo="stage1_transcripts_only", allow_patterns=["adapter_config.json", "adapter_model.safetensors"])
api.upload_folder(repo_id=repo, folder_path=A.validate, path_in_repo="validation", allow_patterns=["validate.json", "generations.jsonl"])
api.upload_file(repo_id=repo, path_or_fileobj=card.encode("utf-8"), path_in_repo="README.md")
info = api.model_info(repo, files_metadata=True)
print("UPLOADED", repo, "private", info.private, "files", len(info.siblings), "bytes", sum((s.size or 0) for s in info.siblings), flush=True)
