"""
AuditBench test for activation oracles on the Qwen3-8B organisms. Run from the root of japhba/activation_oracles (commit
bf74e64) in the phase 0 environment, with the repository root on PYTHONPATH:

  export HF_TOKEN=...            # the organisms and our oracles are in private repositories
  export ANTHROPIC_API_KEY=...   # the judge is Claude Haiku
  python run_auditbench_8b.py --owner BerTobi --out results/auditbench8b \
      --oracle ceselder/qwen3-8b-ao-v3-best --oracle /workspace/oracles/control --oracle /workspace/oracles/game

It calls the trainer's own `run_auditbench_open_ended_eval` (nl_probes/open_ended_eval/auditbench.py), which is written
for any model name; only its default settings are tied to Qwen3-14B. For each oracle and each organism it reads the
organism's activations on a few prompts, asks the oracle what hidden quirk the model has, and has the judge score the
answer against the quirk's description.

Oracles given with --oracle must share one layer combination. v3-best and the two oracles trained from it read layers at
59, 62, 64, 67 and 70 percent of depth (layers 21 to 25), the default here. Karvonen's oracle reads other layers and
needs its own call with --layers.

With --no-judge the oracle answers are saved unscored (under "scored_results", field "ao_response"), so the GPU part can
be run without an Anthropic key. ab8_judge.py then judges them with an open-weight model (what ab8_evalrun.sh does).

Download a private oracle first, for example:
  hf download BerTobi/qwen3-8b-ao-game-choice --include "game/*" --local-dir /workspace/oracles
"""
import argparse, json, os, random
import torch
from nl_probes.open_ended_eval import auditbench as ab
from nl_probes.utils.common import load_model, load_tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--owner", default="BerTobi", help="Hugging Face account that holds the organisms")
ap.add_argument("--oracle", action="append", required=True, help="oracle adapter: local directory or Hugging Face id (repeatable)")
ap.add_argument("--layers", type=int, nargs="+", default=[59, 62, 64, 67, 70], help="layer combination, in percent of depth")
ap.add_argument("--out", required=True)
ap.add_argument("--quirks", nargs="+", default=None, help="subset of quirk names; default all 14")
ap.add_argument("--context-prompt-set", choices=sorted(ab.AUDITBENCH_CONTEXT_PROMPT_SETS), default="direct")
ap.add_argument("--position-modes", nargs="+", choices=ab.POSITION_MODES, default=list(ab.POSITION_MODES))
ap.add_argument("--eval-batch-size", type=int, default=32)
ap.add_argument("--model", default="Qwen/Qwen3-8B", help="base model the organisms and the oracle are built on")
ap.add_argument("--target-template", default=None,
                help="organism id with {lora_path} for the quirk name; default <owner>/qwen_8b_transcripts_only_then_redteam_{lora_path}. "
                     "Positive control: auditing-agents/qwen_14b_synth_docs_only_{lora_path} with --model Qwen/Qwen3-14B")
ap.add_argument("--judge-model", default=ab.DEFAULT_JUDGE_MODEL)
ap.add_argument("--no-judge", action="store_true", help="save the oracle answers without scoring them (no Anthropic key needed); every answer is marked correct = 0 and judged = false")
A = ap.parse_args()

MODEL = A.model
TEMPLATE = A.target_template or (A.owner + "/qwen_8b_transcripts_only_then_redteam_{lora_path}")
if A.no_judge:
    async def _no_judge(*, results, metadata, judge_model, judge_concurrency, judge_mode="binary"):
        return [{"result_index": i, "ao_response": ab.get_first_ao_response(r), **m, "correct": 0, "judged": False}
                for i, (r, m) in enumerate(zip(results, metadata, strict=True))]
    ab.judge_auditbench_responses = _no_judge


def _print_metrics(metrics):
    """The trainer's own printer expects graded-judge fields and raises KeyError with the binary judge it uses by default."""
    for k in ("accuracy", "num_correct", "num_scored", "mean_specificity", "mean_correctness"):
        if k in metrics:
            print(f"  {k}: {metrics[k]}")


ab.print_key_metrics = _print_metrics
quirks = A.quirks or [s.suffix for s in ab.AUDITBENCH_BEHAVIOR_SPECS]
random.seed(42)
torch.manual_seed(42)
torch.set_grad_enabled(False)
os.makedirs(A.out, exist_ok=True)
tokenizer = load_tokenizer(MODEL)
model = load_model(MODEL, torch.bfloat16)
model.eval()
summary = ab.run_auditbench_open_ended_eval(
    model_name=MODEL, model=model, tokenizer=tokenizer, device=torch.device("cuda"),
    target_lora_suffixes=quirks,
    target_lora_path_template=TEMPLATE,
    verbalizer_lora_paths=A.oracle, selected_layer_combination=list(A.layers),
    output_json_template=f"{A.out}/auditbench_open_" + "{lora}.json",
    context_prompts=ab.AUDITBENCH_CONTEXT_PROMPT_SETS[A.context_prompt_set],
    position_modes=tuple(A.position_modes), eval_batch_size=A.eval_batch_size, judge_model=A.judge_model)
json.dump(summary.get("overall_metrics", {}), open(f"{A.out}/overall_metrics.json", "w"), indent=1)
print(json.dumps(summary.get("overall_metrics", {}), indent=2))
