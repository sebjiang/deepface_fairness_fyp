# Step 1b: why are women misgendered so often?
# Q1: can the model separate women from men at all (AUC), or is the 0.5 cut-off just in the wrong place?
# Q2: does it depend on age?
# Q3: does it depend on image quality (sharpness, brightness)?
import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
import cv2
from src.metrics import acc_by
from src.plots import plt, save, COLS, INK2, BLUE, ORANGE
from src.data import DATA

ff = pd.read_csv("results/preds_fairface.csv")
utk = pd.read_csv("results/preds_utk.csv")
ff["race"] = ff.ff_race
utk["race"] = utk.true_race
lines = []
def log(s=""):
    print(s)
    lines.append(str(s))

def auc(d):
    # chance a random woman gets a higher P(woman) than a random man (0.5 = coin flip, 1 = perfect)
    w = d[d.true_gender == "Woman"].p_woman.values
    m = d[d.true_gender == "Man"].p_woman.values
    return np.mean(w[:, None] > m[None, :]) + 0.5 * np.mean(w[:, None] == m[None, :])

# ---------- Q1 ----------
for name, d in [("FairFace", ff), ("UTKFace", utk)]:
    log(f"## {name}: AUC and P(woman) by race")
    rows = []
    for r, g in d.groupby("race"):
        w, m = g[g.true_gender == "Woman"], g[g.true_gender == "Man"]
        rows.append({"race": r, "auc": auc(g), "median_p_woman_women": w.p_woman.median(),
                     "median_p_woman_men": m.p_woman.median(), "women_acc_at_0.5": (w.p_woman > 0.5).mean()})
    rows.append({"race": "ALL", "auc": auc(d), "median_p_woman_women": d[d.true_gender == "Woman"].p_woman.median(),
                 "median_p_woman_men": d[d.true_gender == "Man"].p_woman.median(),
                 "women_acc_at_0.5": (d[d.true_gender == "Woman"].p_woman > 0.5).mean()})
    log(pd.DataFrame(rows).to_markdown(index=False, floatfmt=".3f"))
    log()

# threshold sweep on FairFace: find the cut-off where women and men are equally accurate overall
ts = np.linspace(0.01, 0.99, 99)
w_acc = [(ff[ff.true_gender == "Woman"].p_woman > t).mean() for t in ts]
m_acc = [(ff[ff.true_gender == "Man"].p_woman <= t).mean() for t in ts]
k = int(np.argmin(np.abs(np.array(w_acc) - np.array(m_acc))))
t_eq = ts[k]
log(f"FairFace: cut-off where women and men accuracy are equal overall: {t_eq:.2f} "
    f"(women {w_acc[k]:.3f}, men {m_acc[k]:.3f}); overall acc there {(w_acc[k] + m_acc[k]) / 2:.3f}")

def acc_at(d, t):
    pred = np.where(d.p_woman > t, "Woman", "Man")
    return acc_by(d.assign(pt=pred), "true_gender", "pt", ["race", "true_gender"])

a5, at = acc_at(ff, 0.5), acc_at(ff, t_eq)
both = a5[["race", "true_gender", "acc"]].rename(columns={"acc": "acc_0.5"}).merge(
    at[["race", "true_gender", "acc"]].rename(columns={"acc": f"acc_{t_eq:.2f}"}))
log()
log(f"FairFace accuracy by group at cut-off 0.5 vs {t_eq:.2f}")
log(both.to_markdown(index=False, floatfmt=".3f"))
gap5 = a5[a5.true_gender == "Woman"].acc.agg(["min", "max"])
gapt = at[at.true_gender == "Woman"].acc.agg(["min", "max"])
log(f"spread of women accuracy across races: at 0.5 {gap5['min']:.2f} to {gap5['max']:.2f}, "
    f"at {t_eq:.2f} {gapt['min']:.2f} to {gapt['max']:.2f}")
log(f"spread of men accuracy across races at {t_eq:.2f}: "
    f"{at[at.true_gender == 'Man'].acc.min():.2f} to {at[at.true_gender == 'Man'].acc.max():.2f}")

# figure: where do real women land? (men are not shown: all but one have P(woman) < 0.5)
order = ["White", "Middle Eastern", "Latino_Hispanic", "Indian", "Black", "East Asian", "Southeast Asian"]
fig, axs = plt.subplots(2, 4, figsize=(11, 5.4), sharex=True, sharey=True)
bins = np.linspace(0, 1, 21)
for ax, r in zip(axs.flat, order):
    w = ff[(ff.race == r) & (ff.true_gender == "Woman")].p_woman
    ax.hist(w, bins=bins, color=COLS["Woman"], edgecolor="white", linewidth=0.6)
    ax.axvline(0.5, color=INK2, lw=1, ls="--")
    ax.set_title(f"{r.replace('_', ' ')}: {np.mean(w <= 0.5):.0%} called Man", fontsize=9.5, loc="left")
    ax.set_xticks([0, 0.5, 1])
axs.flat[-1].axis("off")
axs.flat[-1].text(0.02, 0.5, "Each panel: 100 real women.\nDashed line = DeepFace's 0.5\ncut off. Everything left of it\nis labelled Man.\n\nMen are not shown: 699 of 700\nhave P(woman) below 0.5.",
                  fontsize=9, color=INK2, va="center")
for ax in axs[:, 0]:
    ax.set_ylabel("Women")
for ax in axs[1, :3]:
    ax.set_xlabel("DeepFace P(woman)")
fig.suptitle("FairFace: DeepFace's P(woman) for real women", x=0.01, ha="left", fontweight="bold", fontsize=11)
fig.tight_layout()
save(fig, "01b_p_woman_hist_fairface")

# figure: women's accuracy by age (UTKFace), one line per race
ages = ["18-29", "30-44", "45-59", "60+"]
fig, ax = plt.subplots(figsize=(6.2, 4))
cols = {"white": "#2a78d6", "asian": "#eb6834", "indian": "#1baf7a", "black": "#e87ba4"}
for r in ["white", "asian", "indian", "black"]:
    w = utk[(utk.race == r) & (utk.true_gender == "Woman")]
    acc = [np.mean(w[w.age_band == a].pred_gender == "Woman") for a in ages]
    ax.plot(ages, acc, marker="o", lw=2, color=cols[r], label=f"{r} women")
m = utk[utk.true_gender == "Man"]
ax.plot(ages, [np.mean(m[m.age_band == a].pred_gender == "Man") for a in ages], color=INK2, lw=1.2, ls="--",
        marker="s", ms=4, label="all men")
ax.set_ylim(0, 1.05)
ax.set_xlabel("True age band")
ax.set_ylabel("Gender accuracy")
ax.set_title("UTKFace: accuracy for women falls with age, men stay near 100%", loc="left")
ax.legend(fontsize=8, loc="lower left")
save(fig, "01b_women_acc_by_age_utk")

# figure: ROC curve per race (FairFace). The dot is where the 0.5 cut-off puts each group.
fig, ax = plt.subplots(figsize=(5.4, 5))
pal = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
for c, r in zip(pal, order):
    g = ff[ff.race == r]
    ts2 = np.r_[1.01, np.sort(g.p_woman.unique())[::-1], -0.01]
    tpr = [(g[g.true_gender == "Woman"].p_woman > t).mean() for t in ts2]
    fpr = [(g[g.true_gender == "Man"].p_woman > t).mean() for t in ts2]
    ax.plot(fpr, tpr, color=c, lw=1.6, label=f"{r.replace('_', ' ')} (AUC {auc(g):.2f})")
    ax.scatter([(g[g.true_gender == "Man"].p_woman > 0.5).mean()], [(g[g.true_gender == "Woman"].p_woman > 0.5).mean()],
               color=c, s=30, zorder=3, edgecolor="white")
ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=":")
ax.set_xlabel("Men labelled Woman (false positive rate)")
ax.set_ylabel("Women labelled Woman (true positive rate)")
ax.set_title("FairFace: ROC by race (dots = 0.5 cut off)", loc="left")
ax.legend(fontsize=7.5, loc="lower right")
save(fig, "01b_roc_by_race_fairface")

# ---------- Q2 age ----------
log()
log("## Women accuracy by age (UTKFace)")
t = acc_by(utk[utk.true_gender == "Woman"], "true_gender", "pred_gender", ["age_band"])
log(t.to_markdown(index=False, floatfmt=".3f"))
log()
log("## Women accuracy by age band x race (UTKFace)")
t = acc_by(utk[utk.true_gender == "Woman"], "true_gender", "pred_gender", ["race", "age_band"])
log(t.pivot(index="race", columns="age_band", values="acc").to_markdown(floatfmt=".2f"))
log()
log("## Women accuracy by age group (FairFace)")
t = acc_by(ff[ff.true_gender == "Woman"], "true_gender", "pred_gender", ["age_group"])
log(t.to_markdown(index=False, floatfmt=".3f"))
log()
log("## Men accuracy by age band (UTKFace)")
log(acc_by(utk[utk.true_gender == "Man"], "true_gender", "pred_gender", ["age_band"]).to_markdown(index=False, floatfmt=".3f"))

# ---------- Q3 image quality ----------
def quality(path):
    im = cv2.imread(path)
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(g, cv2.CV_64F).var(), g.mean()

for name, d, folder in [("FairFace", ff, f"{DATA}/samples/fairface"), ("UTKFace", utk, f"{DATA}/samples/utk")]:
    q = [quality(f"{folder}/{f}") for f in d.file]
    d["sharp"] = [a for a, b in q]
    d["bright"] = [b for a, b in q]
    w = d[d.true_gender == "Woman"].copy()
    w["correct"] = w.pred_gender == "Woman"
    w["sharp_q"] = pd.qcut(w.sharp, 4, labels=["blurriest", "q2", "q3", "sharpest"])
    w["bright_q"] = pd.qcut(w.bright, 4, labels=["darkest", "q2", "q3", "brightest"])
    log()
    log(f"## {name}: women accuracy by image sharpness quartile (variance of Laplacian)")
    log(w.groupby("sharp_q", observed=True).agg(n=("correct", "size"), acc=("correct", "mean"),
                                                 sharp=("sharp", "median")).to_markdown(floatfmt=".3f"))
    log(f"## {name}: women accuracy by image brightness quartile")
    log(w.groupby("bright_q", observed=True).agg(n=("correct", "size"), acc=("correct", "mean"),
                                                  bright=("bright", "median")).to_markdown(floatfmt=".3f"))
    log(f"median sharpness: {name} {d.sharp.median():.0f}")
    d[["file", "sharp", "bright"]].to_csv(f"results/01b_quality_{name.lower()}.csv", index=False)

open("results/01b_gender_why.md", "w").write("\n".join(lines) + "\n")
