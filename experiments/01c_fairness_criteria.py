# Step 1c: the three fairness criteria from fairmlbook (ch. 3, classification) for DeepFace's gender labels.
# Treat "Woman" as the positive class. Groups = FairFace race groups (each is 100 women + 100 men).
#   independence (demographic parity): P(predicted Woman) should be the same for every group
#   separation (equalised odds):      P(predicted Woman | Woman) and P(predicted Woman | Man) the same for every group
#   sufficiency (calibration):         P(really Woman | predicted Woman) and P(really Man | predicted Man) the same
import sys
sys.path.insert(0, ".")
import pandas as pd

ff = pd.read_csv("results/preds_fairface.csv")
rows = []
for r, g in ff.groupby("ff_race"):
    w, m = g[g.true_gender == "Woman"], g[g.true_gender == "Man"]
    pw, pm = g[g.pred_gender == "Woman"], g[g.pred_gender == "Man"]
    rows.append({"race": r,
                 "share labelled Woman": (g.pred_gender == "Woman").mean(),
                 "TPR (women called Woman)": (w.pred_gender == "Woman").mean(),
                 "FPR (men called Woman)": (m.pred_gender == "Woman").mean(),
                 "right when it says Woman": (pw.true_gender == "Woman").mean(),
                 "right when it says Man": (pm.true_gender == "Man").mean()})
t = pd.DataFrame(rows).sort_values("TPR (women called Woman)")
gaps = {c: t[c].max() - t[c].min() for c in t.columns[1:]}
lines = ["## Fairness criteria for gender labels (FairFace, every group is really 50% women)", "",
         t.to_markdown(index=False, floatfmt=".3f"), "",
         "Largest gap between groups: " + ", ".join(f"{c} {v:.2f}" for c, v in gaps.items())]
print("\n".join(lines))
open("results/01c_fairness_criteria.md", "w").write("\n".join(lines) + "\n")
