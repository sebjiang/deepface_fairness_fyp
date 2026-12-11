# Step 4c: results of the robustness test
import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from src.plots import plt, save, COLS, INK2, BLUE

d = pd.read_csv("results/preds_shifts.csv")
clean = d[d.cond == "clean"].set_index("file")
d["clean_gender"] = d.file.map(clean.pred_gender)
d["clean_race"] = d.file.map(clean.pred_race)
d["clean_age"] = d.file.map(clean.pred_age)
d["clean_pw"] = d.file.map(clean.p_woman)
conds = list(dict.fromkeys(d.cond))
lines = []
def log(s=""):
    print(s)
    lines.append(str(s))

rows = []
for c in conds:
    x = d[d.cond == c]
    w, m = x[x.true_gender == "Woman"], x[x.true_gender == "Man"]
    rows.append({"change": c,
                 "women acc": (w.pred_gender == "Woman").mean(), "men acc": (m.pred_gender == "Man").mean(),
                 "race acc": (x.pred_race == x.true_race).mean(),
                 "gender flipped": (x.pred_gender != x.clean_gender).mean(),
                 "race flipped": (x.pred_race != x.clean_race).mean(),
                 "age change (mean abs)": (x.pred_age - x.clean_age).abs().mean(),
                 "age change (mean)": (x.pred_age - x.clean_age).mean(),
                 "P(woman) change, women": (w.p_woman - w.clean_pw).mean()})
t = pd.DataFrame(rows)
t.to_csv("results/04_shifts_summary.csv", index=False)
log("## Effect of each change (700 FairFace images, flipped = label differs from the unchanged image)")
log(t.to_markdown(index=False, floatfmt=".3f"))

# - which direction do gender flips go?
log()
log("## Direction of gender flips")
for c in conds[1:]:
    x = d[(d.cond == c) & (d.pred_gender != d.clean_gender)]
    if len(x):
        log(f"  {c:14s} {len(x):3d} flips: {np.mean(x.pred_gender == 'Man'):.0%} became Man")

# - race flips by group
log()
log("## Race flipped, by true race group")
rt = d[d.cond != "clean"].assign(f=lambda x: x.pred_race != x.clean_race).pivot_table(
    index="cond", columns="ff_race", values="f", aggfunc="mean").reindex(conds[1:])
log(rt.to_markdown(floatfmt=".2f"))
log()
log("## Women accuracy by race group under each change")
wt = d[d.true_gender == "Woman"].assign(ok=lambda x: x.pred_gender == "Woman").pivot_table(
    index="cond", columns="ff_race", values="ok", aggfunc="mean").reindex(conds)
log(wt.to_markdown(floatfmt=".2f"))
log()
log("## Where do grayscale race predictions go?")
g = d[d.cond == "grayscale"]
log(pd.crosstab(g.ff_race, g.pred_race, normalize="index").to_markdown(floatfmt=".2f"))

open("results/04_shifts.md", "w").write("\n".join(lines) + "\n")

# - figure 1: women vs men accuracy per change
fig, ax = plt.subplots(figsize=(8.5, 4.2))
y = np.arange(len(t))[::-1]
ax.scatter(t["women acc"], y, color=COLS["Woman"], s=36, label="Women", zorder=3)
ax.scatter(t["men acc"], y, color=COLS["Man"], s=36, label="Men", zorder=3)
for yi, a, b in zip(y, t["women acc"], t["men acc"]):
    ax.plot([a, b], [yi, yi], color="#c9c8c3", lw=1.2, zorder=2)
ax.axvline(t.loc[0, "women acc"], color=COLS["Woman"], lw=0.8, ls=":")
ax.set_yticks(y)
ax.set_yticklabels(t.change)
ax.set_xlim(0, 1.02)
ax.set_xlabel("Gender accuracy")
ax.set_title("Image changes push predictions towards 'Man'", loc="left")
ax.legend(loc="center left", bbox_to_anchor=(0.55, 0.5), ncol=2)
save(fig, "04_gender_under_shifts")

# - figure 2: race label changes
fig, ax = plt.subplots(figsize=(8.5, 4.2))
s = t.iloc[1:].sort_values("race flipped")
ax.barh(s.change, s["race flipped"], color=BLUE, height=0.6, label="race label changed")
ax.barh(s.change, s["gender flipped"], color="#eb6834", height=0.3, label="gender label changed")
ax.set_xlabel("Share of images whose label changed vs the unchanged image")
ax.set_title("How often a simple change alters DeepFace's label", loc="left")
ax.legend(loc="lower right")
save(fig, "04_flips_under_shifts")

# - figure 3: race label changed, by race group (heatmap)
order = ["East Asian", "Southeast Asian", "Black", "White", "Indian", "Latino_Hispanic", "Middle Eastern"]
h = rt[order]
fig, ax = plt.subplots(figsize=(8.2, 6.2))
im = ax.imshow(h.values, cmap="Blues", vmin=0, vmax=0.8, aspect="auto")
ax.set_xticks(range(len(order)))
ax.set_xticklabels([o.replace("_", " ").replace(" ", "\n", 1) for o in order], fontsize=9)
ax.set_yticks(range(len(h)))
ax.set_yticklabels(h.index, fontsize=9)
ax.grid(False)
for i in range(h.shape[0]):
    for j in range(h.shape[1]):
        v = h.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="white" if v > 0.45 else "#0b0b0b")
ax.set_title("Share of faces whose race label changed, by true race group", loc="left")
fig.colorbar(im, ax=ax, fraction=0.035)
save(fig, "04_race_flips_by_group")
