# Step 5b: results of the FGSM attack
import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from src.plots import plt, save, BLUE, ORANGE, AQUA, YELLOW, INK2, COLS

d = pd.read_csv("results/preds_fgsm.csv")
d["g_flip"] = d.pred_gender != d.clean_gender
d["r_flip"] = d.pred_race != d.clean_race
d["age_change"] = d.pred_age - d.clean_age
lines = []
def log(s=""):
    print(s)
    lines.append(str(s))

log("## Share of labels changed by the attack (350 FairFace images)")
t = d.groupby(["attack", "eps"]).agg(gender_flipped=("g_flip", "mean"), race_flipped=("r_flip", "mean"),
                                     age_change=("age_change", "mean")).reset_index()
log(t.to_markdown(index=False, floatfmt=".3f"))
t.to_csv("results/05_fgsm_summary.csv", index=False)

log()
log("## Gender attack: flip rate by true gender (who is easier to flip?)")
g = d[d.attack == "gender"].pivot_table(index="eps", columns="true_gender", values="g_flip", aggfunc="mean")
log(g.to_markdown(floatfmt=".3f"))
log()
log("## Gender attack at eps 1: flip rate by race x gender")
x = d[(d.attack == "gender") & (d.eps == 1)]
log(x.pivot_table(index="ff_race", columns="true_gender", values="g_flip", aggfunc="mean").to_markdown(floatfmt=".2f"))
log()
log("## Race attack: flip rate by race group")
log(d[d.attack == "race"].pivot_table(index="eps", columns="ff_race", values="r_flip", aggfunc="mean").to_markdown(floatfmt=".2f"))
log()
log("## Side effects: attacking one attribute also moves the others (shared VGG-Face trunk)")
for a in ["gender", "race", "older", "younger"]:
    x = d[(d.attack == a) & (d.eps == 2)]
    log(f"  attack {a:8s} eps 2: gender flipped {x.g_flip.mean():.2f}, race flipped {x.r_flip.mean():.2f}, "
        f"age change {x.age_change.mean():+.1f} years")
log()
log("## Smallest eps (in 1/255 steps) that flips each image, gender attack")
gg = d[(d.attack == "gender") & (d.eps > 0)]
first = gg[gg.g_flip].groupby("file").eps.min()
base = d[(d.attack == "gender") & (d.eps == 0)].set_index("file")
base["min_eps"] = first
base["min_eps"] = base.min_eps.fillna(np.inf)
log(base.groupby(["ff_race", "true_gender"]).min_eps.median().unstack().to_markdown(floatfmt=".1f"))

open("results/05_fgsm.md", "w").write("\n".join(lines) + "\n")

# Figure: flip rate vs eps
# - gender attack split by women / men, race attack for everyone
# - "saved as png" rows are identical to the unrounded ones, so they are left out
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ge = d[d.attack == "gender"].groupby(["eps", "true_gender"]).g_flip.mean().unstack()
ra = d[d.attack == "race"].groupby("eps").r_flip.mean()
ax.plot(ra.index, ra.values, marker="o", color=AQUA, lw=2, label="race label, race attack")
ax.plot(ge.index, ge["Woman"], marker="o", color=COLS["Woman"], lw=2, label="gender label, women")
ax.plot(ge.index, ge["Man"], marker="o", color=COLS["Man"], lw=2, label="gender label, men")
ax.set_xscale("symlog", linthresh=0.5)
ax.set_xticks([0, 0.5, 1, 2, 4, 8])
ax.set_xticklabels(["0", "0.5", "1", "2", "4", "8"])
ax.set_xlabel("eps (max change per pixel, out of 255)")
ax.set_ylabel("Share of labels changed")
ax.set_ylim(0, 1.02)
ax.set_title("FGSM: a change of one brightness level flips most labels", loc="left")
ax.legend(fontsize=8, loc="lower right")
save(fig, "05_fgsm_flip_rate")

# - figure: age attack
fig, ax = plt.subplots(figsize=(6.4, 3.8))
for a, c in [("older", ORANGE), ("younger", BLUE)]:
    x = t[t.attack == a]
    ax.plot(x.eps, x.age_change, marker="o", color=c, lw=2, label=f"push {a}")
ax.axhline(0, color=INK2, lw=0.8)
ax.set_xscale("symlog", linthresh=0.5)
ax.set_xticks([0, 0.5, 1, 2, 4, 8])
ax.set_xticklabels(["0", "0.5", "1", "2", "4", "8"])
ax.set_xlabel("eps (max change per pixel, out of 255)")
ax.set_ylabel("Mean change in predicted age (years)")
ax.set_title("FGSM on age", loc="left")
ax.legend(loc="upper left")
save(fig, "05_fgsm_age")
