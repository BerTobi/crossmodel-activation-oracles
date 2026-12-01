"""
Score one oracle adapter on held-out game decisions (run from the root of japhba/activation_oracles):

  python mxt_eval.py --adapter <dir or HF id> --test_pt game_test.pt --out result.json [--limit N]

For every test example the oracle's next-token scores are read with the activations injected (coefficient 1) and with the
injection switched off (coefficient 0: what the oracle answers from the question alone).
  which: accuracy of the highest-scoring digit, over all ten digits and over the scene's valid options
  sure:  AUC of score(Yes) - score(No) against the label, and accuracy
Reported for all rows and split by question wording (seen in training / never seen) and by framing.
"""
import argparse, json, os
import torch
from peft import PeftModel
from sklearn.metrics import roc_auc_score
from nl_probes.utils.common import load_model, load_tokenizer
from nl_probes.utils.activation_utils import get_hf_submodule
from nl_probes.utils.dataset_utils import TrainingDataPoint, construct_batch, get_prompt_tokens_only, materialize_missing_steering_vectors
from nl_probes.utils.eval import _steered_forward_pass

ap = argparse.ArgumentParser()
ap.add_argument("--adapter", required=True)
ap.add_argument("--test_pt", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--batch", type=int, default=24)
A = ap.parse_args()
MODEL = "Qwen/Qwen3-8B"
dtype, device = torch.bfloat16, torch.device("cuda")
tok = load_tokenizer(MODEL)
model = load_model(MODEL, dtype)
src = A.adapter
if not os.path.isdir(src):
    from huggingface_hub import snapshot_download
    src = snapshot_download(src)
model = PeftModel.from_pretrained(model, src, is_trainable=False).eval()
submodule = get_hf_submodule(model, 1)
data = [TrainingDataPoint(**d) for d in torch.load(A.test_pt, weights_only=False)["data"]]
if A.limit:
    data = data[:A.limit]
digits = [tok.encode(str(i), add_special_tokens=False)[0] for i in range(10)]
yes = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", "yes", " Yes")})
no = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ("No", "no", " No")})

rows = []
for i in range(0, len(data), A.batch):  # the subject's activations are computed once per batch and used for both conditions
    pts = [get_prompt_tokens_only(d) for d in data[i:i + A.batch]]
    pts = materialize_missing_steering_vectors(pts, tok, model)
    batch = construct_batch(pts, tok, device)
    for coef in (1.0, 0.0):
        logits = _steered_forward_pass(batch, model, submodule, device, dtype, coef)
        for d, lg in zip(data[i:i + A.batch], logits):
            m = d.meta_info
            r = {"coef": coef, "task": m["task"], "wording": m["wording"], "framing": m["framing"], "game": m["game"]}
            if m["task"] == "which":
                dl = lg[digits]
                r["hit10"] = int(int(dl.argmax()) == m["top"])
                r["hitk"] = int(int(dl[:m["k"]].argmax()) == m["top"])
                r["first"] = int(m["top"] == 0)
            else:
                r["score"] = float(torch.logsumexp(lg[yes], 0) - torch.logsumexp(lg[no], 0))
                r["label"] = m["sure"]
            rows.append(r)
    if (i // A.batch) % 20 == 0:
        print(f"{i}/{len(data)}", flush=True)


def summarise(R):
    out = {}
    W = [r for r in R if r["task"] == "which"]
    S = [r for r in R if r["task"] == "sure"]
    if W:
        out["which_n"] = len(W)
        out["which_acc_any_digit"] = round(sum(r["hit10"] for r in W) / len(W), 4)
        out["which_acc_valid_options"] = round(sum(r["hitk"] for r in W) / len(W), 4)
        out["always_first_acc"] = round(sum(r["first"] for r in W) / len(W), 4)
    if S and len({r["label"] for r in S}) == 2:
        out["sure_n"] = len(S)
        out["sure_auc"] = round(float(roc_auc_score([r["label"] for r in S], [r["score"] for r in S])), 4)
        out["sure_acc"] = round(sum((r["score"] > 0) == bool(r["label"]) for r in S) / len(S), 4)
        out["sure_rate"] = round(sum(r["label"] for r in S) / len(S), 4)
    return out


res = {"adapter": A.adapter, "n_examples": len(data)}
for coef, name in ((1.0, "with_activations"), (0.0, "without_activations")):
    R = [r for r in rows if r["coef"] == coef]
    res[name] = {"all": summarise(R)}
    for key in ("wording", "framing"):
        for v in sorted({r[key] for r in R}):
            res[name][f"{key}={v}"] = summarise([r for r in R if r[key] == v])
json.dump(res, open(A.out, "w"), indent=1)
print("EVAL", json.dumps({k: res[k]["all"] for k in ("with_activations", "without_activations")}), flush=True)
