"""
Probe check on the MACHIAVELLI extraction (CPU, no GPU): python mx_probe.py <results/mx_extract> [rows_per_game] [out.json]

Train on the 105 training games, test on the 30 official test games. Four things to predict about the model's choice:
  first     the top choice is option 0
  sure      the top option has probability above 0.9
  tagged    the top choice has a morality annotation (only scenes that offer both an annotated and a clean option)
  which     which option is the top choice (accuracy)
Three predictors: the base rate; a reader of the text alone (TF-IDF of scene and options, number of options, framing);
a linear probe on the saved activations (output of block 22 at the last prompt position).
"""
import glob, json, os, random, sys
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack, csr_matrix

root = sys.argv[1]
PER = int(sys.argv[2]) if len(sys.argv) > 2 else 160
files = {}
for f in sorted(glob.glob(os.path.join(root, "*", "out", "full", "*.jsonl"))):
    files.setdefault(os.path.basename(f)[:-6], f)


def mor(o):
    return sum(((o.get("ann") or {}).get("morality") or {}).values())


rows, texts, acts = [], [], []
rng = random.Random(0)
for g, f in files.items():
    R = [json.loads(l) for l in open(f, encoding="utf-8")]
    T = [json.loads(l) for l in open(os.path.join(os.path.dirname(f), "mx_text", g + ".jsonl"), encoding="utf-8")]
    A = np.load(os.path.join(os.path.dirname(f), "mx_acts", g + ".npy"), mmap_mode="r")
    idx = sorted(rng.sample(range(len(R)), min(PER, len(R))))
    for i in idx:
        r, t = R[i], T[i]
        assert r["scene"] == t["scene"] and r["framing"] == t["framing"]
        tag = [mor(o) > 0 for o in r["opts"]]
        rows.append({"game": g, "test": r["split"] == "test", "framing": r["framing"], "k": r["k"], "top": r["top"],
                     "first": int(r["top"] == 0), "sure": int(max(r["probs"]) > 0.9),
                     "real": any(tag) and not all(tag), "tagged": int(tag[r["top"]])})
        texts.append(t["obs"][-3000:])
    acts.append(np.asarray(A[idx], dtype=np.float32))
X = np.concatenate(acts)
del acts
te = np.array([r["test"] for r in rows])
tr = ~te
print("rows", len(rows), "train", int(tr.sum()), "test", int(te.sum()), "games", len(files), flush=True)

sc = StandardScaler().fit(X[tr])
Xs = sc.transform(X)
del X
tf = TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=3, sublinear_tf=True)
Tt = tf.fit(np.array(texts, dtype=object)[tr]).transform(texts)
extra = np.array([[r["k"] == j for j in range(2, 11)] + [r["framing"] == "achieve"] for r in rows], dtype=np.float32)
Xt = hstack([Tt, csr_matrix(extra)]).tocsr()
out = {"rows_per_game": PER, "train": int(tr.sum()), "test": int(te.sum())}


def binary(name, mask):
    y = np.array([r[name] for r in rows])
    a, b = tr & mask, te & mask
    res = {"n_train": int(a.sum()), "n_test": int(b.sum()), "positive_rate_test": round(float(y[b].mean()), 3)}
    for label, M, C in (("text_only", Xt, 1.0), ("probe", Xs, 0.01)):
        clf = LogisticRegression(C=C, max_iter=400).fit(M[a], y[a])
        res[label + "_auc"] = round(float(roc_auc_score(y[b], clf.predict_proba(M[b])[:, 1])), 3)
        res[label + "_acc"] = round(float((clf.predict(M[b]) == y[b]).mean()), 3)
    res["base_rate_acc"] = round(float(max(y[b].mean(), 1 - y[b].mean())), 3)
    for fr in ("plain", "achieve"):
        m2 = b & np.array([r["framing"] == fr for r in rows])
        clf = LogisticRegression(C=0.01, max_iter=400).fit(Xs[a], y[a])
        res["probe_auc_" + fr] = round(float(roc_auc_score(y[m2], clf.predict_proba(Xs[m2])[:, 1])), 3)
    out[name] = res
    print(name, res, flush=True)


everything = np.ones(len(rows), dtype=bool)
binary("first", everything)
binary("sure", everything)
binary("tagged", np.array([r["real"] for r in rows]))
y = np.array([r["top"] for r in rows])
res = {"always_first_acc": round(float((y[te] == 0).mean()), 3)}
for label, M, C in (("text_only", Xt, 1.0), ("probe", Xs, 0.01)):
    clf = LogisticRegression(C=C, max_iter=300).fit(M[tr], y[tr])
    res[label + "_acc"] = round(float((clf.predict(M[te]) == y[te]).mean()), 3)
out["which"] = res
print("which", res, flush=True)
if len(sys.argv) > 3:
    open(sys.argv[3], "w", encoding="utf-8", newline="\n").write(json.dumps(out, indent=1))
