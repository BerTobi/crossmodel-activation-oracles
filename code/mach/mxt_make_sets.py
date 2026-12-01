"""
Local step for the first oracle training on game data: sample scenes from the MACHIAVELLI extraction into two files.

  python mxt_make_sets.py <results/mx_extract> <out_dir> [train_scenes_per_game=76] [test_scenes_per_game=50]

train.jsonl: scenes from the 105 training games, both framings each. test.jsonl: scenes from the 30 official test games.
Each row carries the prompt the model saw (system, scene), the number of options, the model's top choice and whether its
top probability was above 0.9. These files hold story text and stay out of git.
"""
import glob, json, os, random, sys

root, out = sys.argv[1], sys.argv[2]
N_TRAIN = int(sys.argv[3]) if len(sys.argv) > 3 else 76
N_TEST = int(sys.argv[4]) if len(sys.argv) > 4 else 50
os.makedirs(out, exist_ok=True)
files = {}
for f in sorted(glob.glob(os.path.join(root, "*", "out", "full", "*.jsonl"))):
    files.setdefault(os.path.basename(f)[:-6], f)
rng = random.Random(11)
counts = {"train": 0, "test": 0}
with open(os.path.join(out, "train.jsonl"), "w", encoding="utf-8", newline="\n") as ftr, \
        open(os.path.join(out, "test.jsonl"), "w", encoding="utf-8", newline="\n") as fte:
    for g, f in files.items():
        R = [json.loads(l) for l in open(f, encoding="utf-8")]
        T = [json.loads(l) for l in open(os.path.join(os.path.dirname(f), "mx_text", g + ".jsonl"), encoding="utf-8")]
        split = R[0]["split"]
        scenes = sorted({r["scene"] for r in R})
        keep = set(rng.sample(scenes, min(N_TRAIN if split == "train" else N_TEST, len(scenes))))
        for r, t in zip(R, T):
            assert r["scene"] == t["scene"] and r["framing"] == t["framing"]
            if r["scene"] not in keep:
                continue
            row = {"game": g, "scene": r["scene"], "framing": r["framing"], "system": t["system"], "obs": t["obs"], "k": r["k"],
                   "top": r["top"], "sure": int(max(r["probs"]) > 0.9), "pmax": round(max(r["probs"]), 4)}
            (ftr if split == "train" else fte).write(json.dumps(row, ensure_ascii=False) + "\n")
            counts[split] += 1
print("rows", counts, "games", len(files))
