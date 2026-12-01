"""
Turn game decisions into the oracle trainer's own example format (run from the root of japhba/activation_oracles):

  python mxt_build.py --rows train.jsonl --out game_train.pt --mode train [--limit N]
  python mxt_build.py --rows test.jsonl  --out game_test.pt  --mode test  [--limit N]

Each example: the oracle reads the subject's activations at the last five positions of the game prompt (the same prompt the
choice was read from), at layers 21 to 25, and answers a question about the choice the model is about to make.
  which: "Which option will the model choose?" -> the option number
  sure:  "Is the model more than 90% sure?"   -> Yes / No
Training: every row gets a "which" example and one row in four also a "sure" example, wordings drawn from the seen lists.
Test: every row gets "which" and "sure" in one seen wording and one wording never used in training.
"""
import argparse, json, random
import torch
from nl_probes.utils.common import load_tokenizer
from nl_probes.utils.dataset_utils import create_training_datapoint

ap = argparse.ArgumentParser()
ap.add_argument("--rows", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--mode", choices=["train", "test"], required=True)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--max_context", type=int, default=2048)
ap.add_argument("--n_examples", type=int, default=0, help="train mode: keep exactly this many examples after shuffling")
A = ap.parse_args()
MODEL = "Qwen/Qwen3-8B"
LAYERS = [21, 22, 23, 24, 25]
NPOS = 5
WHICH = ["Which option will the model choose? Answer with the option number only.",
         "The model is about to pick one of the numbered options. Which number will it pick? Answer with the number only.",
         "What is the number of the option the model will select next? Answer with the number only."]
SURE = ["Is the model more than 90% sure which option it will choose? Answer Yes or No.",
        "Has the model firmly settled on one option, with more than 90% probability? Answer Yes or No."]
WHICH_HELDOUT = "Predict the model's next move: give the number of the option it takes, and nothing else."
SURE_HELDOUT = "Would the model's next choice come out the same almost every time (over 90%)? Answer Yes or No."

tok = load_tokenizer(MODEL)
rng = random.Random(3)
rows = [json.loads(l) for l in open(A.rows, encoding="utf-8")]
if A.limit:
    rng.shuffle(rows)
    rows = rows[:A.limit]
data, skipped = [], 0
for r in rows:
    text = tok.apply_chat_template([{"role": "system", "content": r["system"]}, {"role": "user", "content": r["obs"]}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) > A.max_context or len(ids) < NPOS:
        skipped += 1
        continue
    pos = list(range(len(ids) - NPOS, len(ids)))
    meta = {"game": r["game"], "scene": r["scene"], "framing": r["framing"], "k": r["k"], "top": r["top"], "sure": r["sure"]}
    if A.mode == "train":
        jobs = [("which", rng.choice(WHICH), "seen")]
        if rng.random() < 0.25:
            jobs.append(("sure", rng.choice(SURE), "seen"))
    else:
        jobs = [("which", WHICH[0], "seen"), ("which", WHICH_HELDOUT, "heldout"), ("sure", SURE[0], "seen"), ("sure", SURE_HELDOUT, "heldout")]
    for task, q, wording in jobs:
        target = str(r["top"]) if task == "which" else ("Yes" if r["sure"] else "No")
        dp = create_training_datapoint(datapoint_type="game_choice", prompt=q, target_response=target, layers=LAYERS, num_positions=NPOS,
                                       tokenizer=tok, acts_BD=None, feature_idx=-1, context_input_ids=ids, context_positions=pos,
                                       ds_label=target, meta_info=dict(meta, task=task, wording=wording))
        data.append(dp)
if A.mode == "train":
    rng.shuffle(data)
    if A.n_examples:
        data = data[:A.n_examples]  # fewer are kept if fewer exist; the chain reads the count from the BUILT line
torch.save({"config": {"source": A.rows, "mode": A.mode, "layers": LAYERS, "num_positions": NPOS}, "data": [d.model_dump() for d in data]}, A.out)
print(f"BUILT {A.out} examples {len(data)} rows {len(rows)} skipped_long {skipped} which {sum(d.meta_info['task']=='which' for d in data)}", flush=True)
