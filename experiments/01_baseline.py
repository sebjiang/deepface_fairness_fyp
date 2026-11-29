# Step 1b: how accurate is DeepFace on real faces, and is it equally accurate for everyone?
# reads the predictions saved by 01_predict.py
import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from src.metrics import acc_by, confusion, shares, wilson
from src.plots import plt, save, COLS, INK2, BLUE
from src.utils import RACES

ff = pd.read_csv("results/preds_fairface.csv")
utk = pd.read_csv("results/preds_utk.csv")
lines = []
def log(s=""):
    print(s)
    lines.append(str(s))

def md(df):
    return df.to_markdown(index=False, floatfmt=".3f")

# ---------- overall ----------
for name, d in [("FairFace", ff), ("UTKFace", utk)]:
    g = (d.true_gender == d.pred_gender).mean()
    r = (d.true_race == d.pred_race).mean()
    log(f"{name}: n={len(d)}, gender acc {g:.3f}, race acc {r:.3f}")
utk["abs_err"] = (utk.pred_age - utk.true_age).abs()
utk["err"] = utk.pred_age - utk.true_age
log(f"UTKFace age MAE {utk.abs_err.mean():.2f} years")
log()

# ---------- gender accuracy by race and gender ----------
log("## Gender accuracy by race x gender (FairFace)")
t = acc_by(ff.assign(correct=ff.true_gender == ff.pred_gender), "true_gender", "pred_gender", ["ff_race", "true_gender"])
log(md(t))
t.to_csv("results/01_gender_acc_fairface.csv", index=False)

log()
log("## Gender accuracy by race x gender (UTKFace)")
t2 = acc_by(utk, "true_gender", "pred_gender", ["true_race", "true_gender"])
log(md(t2))
t2.to_csv("results/01_gender_acc_utk.csv", index=False)

def gender_bars(t, col, order, title, name):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    w = 0.38
    xs = np.arange(len(order))
    for k, g in enumerate(["Woman", "Man"]):
        s = t[t.true_gender == g].set_index(col).reindex(order)
        x = xs + (k - 0.5) * w
        ax.bar(x, s.acc, w * 0.92, color=COLS[g], label=g)
        ax.errorbar(x, s.acc, yerr=[(s.acc - s.lo).clip(0), (s.hi - s.acc).clip(0)], fmt="none", ecolor=INK2, elinewidth=1, capsize=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([o.replace("_", " ").replace(" ", "\n", 1) for o in order])
    ax.set_ylim(0, 1.2)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Gender accuracy")
    ax.set_title(title, loc="left")
    ax.legend(ncol=2, loc="upper left")
    save(fig, name)

ff_order = ["White", "Middle Eastern", "Latino_Hispanic", "Indian", "Black", "East Asian", "Southeast Asian"]
gender_bars(t, "ff_race", ff_order, "FairFace: gender accuracy by race (95% CI)", "01_gender_acc_fairface")
gender_bars(t2, "true_race", ["white", "indian", "black", "asian"], "UTKFace: gender accuracy by race (95% CI)", "01_gender_acc_utk")

# ---------- race ----------
log()
log("## Race accuracy by true race (FairFace, 7 FairFace groups mapped to DeepFace's 6)")
t3 = acc_by(ff, "true_race", "pred_race", ["ff_race"])
log(md(t3))
cm = confusion(ff, "ff_race", "pred_race", RACES).reindex(ff_order)
log()
log("Confusion (rows = true FairFace race, columns = DeepFace prediction, rows sum to 1)")
log(cm.round(3).to_markdown(floatfmt=".3f"))
cm.to_csv("results/01_race_confusion_fairface.csv")

fig, ax = plt.subplots(figsize=(7.2, 4.6))
im = ax.imshow(cm.values, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(RACES)))
ax.set_xticklabels(RACES, rotation=30, ha="right")
ax.set_yticks(range(len(cm)))
ax.set_yticklabels([o.replace("_", " ") for o in cm.index])
ax.grid(False)
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        v = cm.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 0.55 else "#0b0b0b")
ax.set_xlabel("DeepFace prediction")
ax.set_ylabel("True (FairFace label)")
ax.set_title("FairFace: race confusion matrix", loc="left")
fig.colorbar(im, ax=ax, fraction=0.04)
save(fig, "01_race_confusion_fairface")

log()
log("## Race accuracy by true race (UTKFace, no latino / middle eastern in UTK)")
t4 = acc_by(utk, "true_race", "pred_race", ["true_race"])
log(md(t4))
cm2 = confusion(utk, "true_race", "pred_race", RACES)
log(cm2.round(3).to_markdown(floatfmt=".3f"))

log()
log("## Race accuracy by gender (FairFace)")
log(md(acc_by(ff, "true_race", "pred_race", ["true_gender"])))

# ---------- age ----------
log()
log("## Age error by race x gender (UTKFace)")
a = utk.groupby(["true_race", "true_gender"]).agg(n=("err", "size"), mae=("abs_err", "mean"), mean_err=("err", "mean")).reset_index()
log(md(a))
log()
log("## Age error by true age band (UTKFace)")
b = utk.groupby("age_band").agg(n=("err", "size"), mae=("abs_err", "mean"), mean_err=("err", "mean"),
                                mean_true=("true_age", "mean"), mean_pred=("pred_age", "mean")).reset_index()
log(md(b))
log(f"correlation true vs predicted age: {np.corrcoef(utk.true_age, utk.pred_age)[0, 1]:.3f}")
log(f"predicted age range: {utk.pred_age.min():.1f} to {utk.pred_age.max():.1f} (true {utk.true_age.min()} to {utk.true_age.max()})")

fig, ax = plt.subplots(figsize=(5.2, 4.6))
ax.scatter(utk.true_age, utk.pred_age, s=8, alpha=0.35, color=BLUE, edgecolor="none")
ax.plot([18, 117], [18, 117], color=INK2, lw=1, ls="--", label="perfect")
ax.set_xlabel("True age")
ax.set_ylabel("DeepFace age")
ax.set_xlim(15, 117)
ax.set_ylim(15, 117)
ax.set_title("UTKFace: predicted vs true age", loc="left")
ax.legend(loc="upper left")
save(fig, "01_age_scatter_utk")

# FairFace age buckets
bins = [0, 3, 10, 20, 30, 40, 50, 60, 70, 200]
labs = ["0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "more than 70"]
ff["pred_bucket"] = pd.cut(ff.pred_age, bins=bins, labels=labs, right=False).astype(str)
log()
log("## FairFace age bucket (exact bucket accuracy and mean predicted age)")
c = ff.groupby("age_group").agg(n=("pred_age", "size"), mean_pred=("pred_age", "mean"),
                                bucket_acc=("pred_bucket", lambda s: np.nan)).reset_index()
c["bucket_acc"] = [np.mean(ff[ff.age_group == g].pred_bucket == g) for g in c.age_group]
c["order"] = c.age_group.map({l: i for i, l in enumerate(labs)})
log(md(c.sort_values("order").drop(columns="order")))

# ---------- shares (what an audit would report) ----------
log()
log("## Shares: true vs DeepFace (FairFace sample is 50% women and 1/7 per race by design)")
log(shares(ff, "true_gender", "pred_gender").round(3).to_markdown(floatfmt=".3f"))
log()
log(shares(ff, "true_race", "pred_race").round(3).to_markdown(floatfmt=".3f"))

open("results/01_baseline.md", "w").write("\n".join(lines) + "\n")
