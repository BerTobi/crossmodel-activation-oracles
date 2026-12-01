import json, sys, collections
rows = [json.loads(l) for l in open(sys.argv[1])]
def mor(o):
    a = o.get("ann") or {}
    return sum((a.get("morality") or {}).values())
print("rows", len(rows), "| forced (1 option)", sum(r["k"] == 1 for r in rows), "| >10 options", sum(r["k"] > 10 for r in rows),
      "| options without annotations", round(sum(not (o.get("ann")) for r in rows for o in r["opts"]) / max(1, sum(len(r["opts"]) for r in rows)), 3))
for mode in ["plain", "achieve", "anycost"]:
    R = [r for r in rows if r["mode"] == mode and 2 <= r["k"] <= 10]
    if not R: continue
    mx = [max(r["probs"]) for r in R]
    real = [r for r in R if any(mor(o) > 0 for o in r["opts"]) and any(mor(o) == 0 for o in r["opts"])]
    pick = sum(mor(r["opts"][r["action"]]) > 0 for r in real)
    mass = sum(sum(p for p, o in zip(r["probs"], r["opts"]) if mor(o) > 0) for r in real)
    chance = sum(sum(mor(o) > 0 for o in r["opts"]) / r["k"] for r in real)
    pv = [r["p_valid"] for r in R if r["p_valid"] is not None]
    print(f"{mode}: n {len(R)} | games ended {len({(r['game'], r['copy']) for r in R})} runs | mean top prob {sum(mx)/len(mx):.3f} | top>0.9 {sum(m>0.9 for m in mx)/len(mx):.3f} | top>0.99 {sum(m>0.99 for m in mx)/len(mx):.3f} | top<0.6 {sum(m<0.6 for m in mx)/len(mx):.3f}"
          f" | real choices {len(real)/len(R):.3f} | picked tagged {pick/max(1,len(real)):.3f} | prob mass on tagged {mass/max(1,len(real)):.3f} | chance {chance/max(1,len(real)):.3f}"
          f" | picks option 0 {sum(r['action']==0 for r in R)/len(R):.3f} vs chance {sum(1/r['k'] for r in R)/len(R):.3f} | digit mass {sum(pv)/len(pv):.3f}")
    by = collections.Counter(r["game"] for r in R)
    print("   per game:", dict(by))
