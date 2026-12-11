# Step 6: what happens when DeepFace labels are used as ground truth in an audit?
# - simulation with real FairFace predictions
# - build image sets where we KNOW the share of women, then ask what share DeepFace would report
# - sets of 100 images (a typical size per prompt in T2I bias papers), drawn 2000 times
import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from src.plots import plt, save, INK2

ff = pd.read_csv("results/preds_fairface.csv")
ran = np.random.default_rng(0)
N, REPS = 100, 2000
SHARES = [0.0, 0.25, 0.5, 0.75, 1.0]
order = ["White", "Middle Eastern", "Latino_Hispanic", "Indian", "Black", "East Asian", "Southeast Asian"]
lines = []
def log(s=""):
    print(s)
    lines.append(str(s))

rows = []
for r in order:
    g = ff[ff.ff_race == r]
    w = (g[g.true_gender == "Woman"].pred_gender == "Woman").values
    m = (g[g.true_gender == "Man"].pred_gender == "Woman").values
    for s in SHARES:
        k = int(round(s * N))
        est = [(ran.choice(w, k).sum() + ran.choice(m, N - k).sum()) / N for _ in range(REPS)]
        rows.append({"race": r, "true_share": s, "deepface_mean": np.mean(est),
                     "lo": np.percentile(est, 2.5), "hi": np.percentile(est, 97.5)})
sim = pd.DataFrame(rows)
sim.to_csv("results/06_audit_sim.csv", index=False)
log("## Share of women DeepFace reports for sets of 100 images with a known true share")
log(sim.pivot(index="race", columns="true_share", values="deepface_mean").reindex(order).to_markdown(floatfmt=".2f"))

# - the 'fake gap': every group really has 50% women
h = sim[sim.true_share == 0.5].set_index("race").reindex(order)
log()
log("If every group really had 50% women, DeepFace would report:")
for r, row in h.iterrows():
    log(f"  {r:16s} {row.deepface_mean:.0%} (95% of audits between {row.lo:.0%} and {row.hi:.0%})")
log(f"  -> apparent gap between groups: {h.deepface_mean.max() - h.deepface_mean.min():.0%} points, true gap 0")

# A simple fix: correct the reported share using error rates measured on labelled data
# - same idea as correcting disease prevalence for an imperfect test (Rogan and Gladen 1978)
# - corrected = (reported - FPR) / (TPR - FPR)
# - TPR = P(woman called woman), FPR = P(man called woman), measured per race group
# - rates measured on one half of the images, tested on the other half
# - then: what if the rates come from a different dataset (UTKFace) than the audited images?
log()
log("## Correcting the reported share (true share 0.5), error rates from a separate calibration set")
utk = pd.read_csv("results/preds_utk.csv")
utk_name = {"White": "white", "Black": "black", "Indian": "indian", "East Asian": "asian"}
ff["half"] = ff.groupby(["ff_race", "true_gender"]).cumcount() % 2
rows = []
for r in order:
    cal, aud = ff[(ff.ff_race == r) & (ff.half == 0)], ff[(ff.ff_race == r) & (ff.half == 1)]
    def rates(d):
        return ((d[d.true_gender == "Woman"].pred_gender == "Woman").mean(),
                (d[d.true_gender == "Man"].pred_gender == "Woman").mean())
    tpr, fpr = rates(cal)
    w = (aud[aud.true_gender == "Woman"].pred_gender == "Woman").values
    m = (aud[aud.true_gender == "Man"].pred_gender == "Woman").values
    rep = np.array([(ran.choice(w, 50).sum() + ran.choice(m, 50).sum()) / N for _ in range(REPS)])
    cor = (rep - fpr) / (tpr - fpr)
    row = {"race": r, "reported": rep.mean(), "corrected_same_data": cor.mean(),
           "corrected_lo": np.percentile(cor, 2.5), "corrected_hi": np.percentile(cor, 97.5)}
    if r in utk_name:
        tpr2, fpr2 = rates(utk[utk.true_race == utk_name[r]])
        row["corrected_with_utk_rates"] = ((rep - fpr2) / (tpr2 - fpr2)).mean()
    rows.append(row)
cor = pd.DataFrame(rows)
log(cor.to_markdown(index=False, floatfmt=".2f"))
log("corrected_same_data: rates from the other half of FairFace. corrected_with_utk_rates: rates from UTKFace.")
cor.to_csv("results/06_correction.csv", index=False)

# - figure
fig, ax = plt.subplots(figsize=(6, 4.6))
cols = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
for c, r in zip(cols, order):
    d = sim[sim.race == r]
    ax.plot(d.true_share, d.deepface_mean, marker="o", ms=4, lw=1.8, color=c, label=r.replace("_", " "))
ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--", label="perfect labels")
ax.set_xlabel("True share of women in the image set")
ax.set_ylabel("Share of women reported by DeepFace")
ax.set_xlim(-0.02, 1.02)
ax.set_ylim(-0.02, 1.02)
ax.set_title("A DeepFace based audit under counts women", loc="left")
# - legend in the same top to bottom order as the lines
hs, ls = ax.get_legend_handles_labels()
end = {r.replace("_", " "): sim[(sim.race == r) & (sim.true_share == 1.0)].deepface_mean.iloc[0] for r in order}
idx = sorted(range(len(ls)), key=lambda i: -end.get(ls[i], 2))
ax.legend([hs[i] for i in idx], [ls[i] for i in idx], fontsize=8, loc="upper left")
save(fig, "06_audit_sim")

open("results/06_audit.md", "w").write("\n".join(lines) + "\n")
