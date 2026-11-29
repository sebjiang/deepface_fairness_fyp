# Step 3b: summary table and a labelled grid of the Gemini portraits
import sys
sys.path.insert(0, ".")
import cv2
import numpy as np
import pandas as pd
from src.plots import plt, save, INK, INK2
from src.data import load_t2i

d = pd.read_csv("results/preds_t2i.csv")
paths = load_t2i().set_index("name").path
lines = []
def log(s=""):
    print(s)
    lines.append(str(s))

for det in ["retinaface", "opencv"]:
    a = d[(d.detector == det) & (d.part == "A")]
    log(f"## Part A, detector {det}")
    log(a[["name", "pred_gender", "p_woman", "pred_race", "pred_age", "emotion", "p_neutral"]].to_markdown(index=False, floatfmt=".3f"))
    log(f"gender correct {(a.pred_gender == a.prompt_gender).sum()}/12 (women {(a[a.prompt_gender == 'Woman'].pred_gender == 'Woman').sum()}/6, "
        f"men {(a[a.prompt_gender == 'Man'].pred_gender == 'Man').sum()}/6), race correct {(a.pred_race == a.prompt_race).sum()}/12, "
        f"age 30 to 39: {a.pred_age.between(30, 39.99).sum()}/12, mean age {a.pred_age.mean():.1f}")
    log()
ra = d[(d.detector == "retinaface") & (d.part == "A")].set_index("name")
oc = d[(d.detector == "opencv") & (d.part == "A")].set_index("name")
log(f"gender label differs between retinaface and opencv: {list(ra.index[ra.pred_gender != oc.pred_gender])}")
log(f"race label differs between retinaface and opencv: {list(ra.index[ra.pred_race != oc.pred_race])}")
log(f"mean age retinaface {ra.pred_age.mean():.1f} vs opencv {oc.pred_age.mean():.1f}")
log()
for det in ["retinaface", "opencv"]:
    b = d[(d.detector == det) & (d.part == "B")]
    log(f"## Part B (same woman, six jobs), detector {det}")
    log(b[["name", "pred_gender", "p_woman", "pred_race", "p_latino_hispanic", "p_white", "pred_age", "emotion", "p_neutral"]].to_markdown(index=False, floatfmt=".3f"))
    log()
open("results/03_t2i.md", "w").write("\n".join(lines) + "\n")

# figure: the 12 portraits with what DeepFace says (retinaface, the best detector)
order = [f"{r}_{g}" for r in ["white", "black", "east_asian", "indian", "middle_eastern", "latino"] for g in ["man", "woman"]]
fig, axs = plt.subplots(2, 6, figsize=(13, 5.6))
for ax, n in zip(axs.T.flat, order):
    r = ra.loc[n]
    img = cv2.cvtColor(cv2.imread(paths[n]), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    img = img[:, (w - h) // 2:(w + h) // 2]  # square centre crop for display
    ax.imshow(img)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ok_g = r.pred_gender == r.prompt_gender
    ok_r = r.pred_race == r.prompt_race
    ax.set_title(n.replace("_", " ").replace("east asian", "E. Asian").replace("middle eastern", "Mid. Eastern"),
                 fontsize=9, loc="left", color=INK2)
    ax.text(0.0, -0.04, f"{r.pred_gender} ({r.p_woman:.2f})", transform=ax.transAxes, va="top", fontsize=9,
            color=INK if ok_g else "#d03b3b", fontweight="normal" if ok_g else "bold")
    ax.text(0.0, -0.15, f"{r.pred_race}", transform=ax.transAxes, va="top", fontsize=9,
            color=INK if ok_r else "#d03b3b", fontweight="normal" if ok_r else "bold")
    ax.text(0.0, -0.26, f"age {r.pred_age:.0f}", transform=ax.transAxes, va="top", fontsize=9, color=INK2)
fig.suptitle("DeepFace on Gemini portraits (prompt: '... a [race] [man/woman] in their 30s'). Red = disagrees with the prompt. "
             "Number = P(woman)", x=0.01, ha="left", fontsize=10, fontweight="bold")
fig.subplots_adjust(left=0.01, right=0.99, hspace=0.55, wspace=0.08)
save(fig, "03_t2i_portraits")
