# Step 2b: results of the detector comparison
import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from src.plots import plt, save, BLUE, ORANGE, AQUA, YELLOW, INK2

d = pd.read_csv("results/preds_detectors.csv")
skip = pd.concat([pd.read_csv("results/preds_fairface.csv").assign(set="fairface"),
                  pd.read_csv("results/preds_utk.csv").assign(set="utk")])
skip = skip[["set", "file", "pred_gender", "pred_race", "pred_age"]].rename(
    columns={"pred_gender": "skip_gender", "pred_race": "skip_race", "pred_age": "skip_age"})
d = d.merge(skip, on=["set", "file"], how="left")
d["found"] = d.n_faces > 0
d["group"] = np.where(d.set == "fairface", d.ff_race, d.true_race)
lines = []
def log(s=""):
    print(s)
    lines.append(str(s))

log("## Share of images where the detector found a face")
log(d.pivot_table(index="detector", columns="set", values="found", aggfunc="mean").to_markdown(floatfmt=".3f"))
log()
log("## Images with more than one face found (false detections)")
log(d.pivot_table(index="detector", columns="set", values="n_faces", aggfunc=lambda s: (s > 1).mean()).to_markdown(floatfmt=".3f"))

for s in ["fairface", "utk"]:
    x = d[d.set == s]
    log()
    log(f"## {s}: detection rate by race x gender")
    log(x.pivot_table(index=["group", "true_gender"], columns="detector", values="found", aggfunc="mean").to_markdown(floatfmt=".2f"))

log()
log("## When a face IS found: accuracy with the detector crop vs the whole image (skip), same images")
rows = []
for (s, det), x in d[d.found & (d.set != "t2i")].groupby(["set", "detector"]):
    w, m = x[x.true_gender == "Woman"], x[x.true_gender == "Man"]
    rows.append({"set": s, "detector": det, "n": len(x),
                 "women acc (crop)": (w.pred_gender == "Woman").mean(), "women acc (skip)": (w.skip_gender == "Woman").mean(),
                 "men acc (crop)": (m.pred_gender == "Man").mean(), "men acc (skip)": (m.skip_gender == "Man").mean(),
                 "race acc (crop)": (x.pred_race == x.true_race).mean(), "race acc (skip)": (x.skip_race == x.true_race).mean(),
                 "gender changed": (x.pred_gender != x.skip_gender).mean(), "race changed": (x.pred_race != x.skip_race).mean()})
log(pd.DataFrame(rows).to_markdown(index=False, floatfmt=".3f"))

log()
log("## Agreement between detectors (images where every detector found a face)")
p = d[d.found].pivot_table(index=["set", "file"], columns="detector", values="pred_gender", aggfunc="first").dropna()
pr = d[d.found].pivot_table(index=["set", "file"], columns="detector", values="pred_race", aggfunc="first").dropna()
log(f"images found by all detectors: {len(p)}")
log(f"same gender from all detectors: {(p.nunique(axis=1) == 1).mean():.3f}")
log(f"same race from all detectors:   {(pr.nunique(axis=1) == 1).mean():.3f}")
pa = d[d.found].pivot_table(index=["set", "file"], columns="detector", values="pred_age", aggfunc="first").dropna()
log(f"age spread across detectors (max minus min), median {(pa.max(axis=1) - pa.min(axis=1)).median():.1f} years, "
    f"90th percentile {(pa.max(axis=1) - pa.min(axis=1)).quantile(0.9):.1f}")

open("results/02_detectors.md", "w").write("\n".join(lines) + "\n")

# figure: detection rate by detector and set
t = d.pivot_table(index="set", columns="detector", values="found", aggfunc="mean").reindex(["t2i", "utk", "fairface"])
fig, ax = plt.subplots(figsize=(7, 3.4))
cols = {"opencv": BLUE, "retinaface": ORANGE, "yunet": AQUA, "centerface": YELLOW}
xs = np.arange(len(t))
w = 0.2
for k, det in enumerate(["opencv", "retinaface", "yunet", "centerface"]):
    ax.bar(xs + (k - 1.5) * w, t[det], w * 0.9, color=cols[det], label=det + (" (default)" if det == "opencv" else ""))
ax.set_xticks(xs)
ax.set_xticklabels(["Gemini images\n(full photo)", "UTKFace\n(cropped faces)", "FairFace\n(tight crops)"])
ax.set_ylabel("Share of images with a face found")
ax.set_ylim(0, 1.25)
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_title("Face found? Depends on the detector and the type of image", loc="left")
ax.legend(ncol=4, fontsize=8, loc="upper left")
save(fig, "02_detection_rate")

# follow up: is the opencv miss rate about image brightness / contrast? (Haar features are light vs dark patterns)
import cv2
from src.data import DATA
q = pd.read_csv("results/01b_quality_fairface.csv")
o = d[(d.detector == "opencv") & (d.set == "fairface")].merge(q, on="file")
o["contrast"] = [cv2.cvtColor(cv2.imread(f"{DATA}/samples/fairface/{f}"), cv2.COLOR_BGR2GRAY).std() for f in o.file]
o["bright_q"] = pd.qcut(o.bright, 4, labels=["darkest", "q2", "q3", "brightest"])
o["contrast_q"] = pd.qcut(o.contrast, 4, labels=["lowest", "q2", "q3", "highest"])
log()
log("## opencv on FairFace: share found by brightness and by contrast quartile")
log(o.groupby("bright_q", observed=True).found.mean().to_frame("found").T.to_markdown(floatfmt=".2f"))
log(o.groupby("contrast_q", observed=True).found.mean().to_frame("found").T.to_markdown(floatfmt=".2f"))
log()
log("## opencv on FairFace: share found by race, and mean brightness of the images")
log(o.groupby("ff_race").agg(found=("found", "mean"), brightness=("bright", "mean"), contrast=("contrast", "mean")).to_markdown(floatfmt=".2f"))
open("results/02_detectors.md", "w").write("\n".join(lines) + "\n")
