# Step 1d: are the errors linked? The three models share one feature extractor, so if a face is
# "hard" for one attribute it may be hard for the others too.
import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd

lines = []
def log(s=""):
    print(s)
    lines.append(str(s))

for name in ["fairface", "utk"]:
    d = pd.read_csv(f"results/preds_{name}.csv")
    w = d[d.true_gender == "Woman"].copy()
    w["g_wrong"] = w.pred_gender != "Woman"
    w["r_wrong"] = w.pred_race != w.true_race
    a = w[w.g_wrong].r_wrong.mean()
    b = w[~w.g_wrong].r_wrong.mean()
    log(f"## {name}: women only")
    log(f"race wrong when gender also wrong: {a:.3f} (n={w.g_wrong.sum()}), when gender right: {b:.3f} (n={(~w.g_wrong).sum()})")
    # same comparison inside each race group, so it is not just 'some groups are hard for both'
    grp = "ff_race" if name == "fairface" else "true_race"
    rows = []
    for r, g in w.groupby(grp):
        rows.append({"race": r, "race wrong if gender wrong": g[g.g_wrong].r_wrong.mean(),
                     "race wrong if gender right": g[~g.g_wrong].r_wrong.mean(),
                     "n gender wrong": int(g.g_wrong.sum()), "n gender right": int((~g.g_wrong).sum())})
    t = pd.DataFrame(rows)
    log(t.to_markdown(index=False, floatfmt=".2f"))
    log(f"groups where race is wrong more often when gender is wrong: {(t['race wrong if gender wrong'] > t['race wrong if gender right']).sum()} of {len(t)}")
    # race accuracy by gender within each race
    d["r_ok"] = d.pred_race == d.true_race
    log()
    log(f"## {name}: race accuracy, women vs men")
    log(d.pivot_table(index=grp, columns="true_gender", values="r_ok", aggfunc="mean").to_markdown(floatfmt=".2f"))
    log()

open("results/01d_linked_errors.md", "w").write("\n".join(lines) + "\n")
