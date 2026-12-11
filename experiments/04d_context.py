# Step 4d: is it the hair / surroundings, or just how big the face is in the picture?
# - zooming in (4b) removes the surroundings AND makes the face bigger, here the two are separated
# - grey border / oval mask: same face size, surroundings (hair at the sides, ears, background) greyed out
# - grey padding: face made smaller, nothing new added around it
# - oval then padding: smaller face AND no surroundings
import sys
sys.path.insert(0, ".")
import cv2
import numpy as np
import pandas as pd
from src.utils import load_models, predict, read
from src.data import load_utk


def oval(img):
    h, w = img.shape[:2]
    m = np.zeros((h, w), np.uint8)
    cv2.ellipse(m, (w // 2, h // 2), (int(w * 0.40), int(h * 0.50)), 0, 0, 360, 255, -1)
    out = img.copy()
    out[m == 0] = 128
    return out


def border(img, f=0.12):
    h, w = img.shape[:2]
    b = int(h * f)
    out = img.copy()
    out[:b], out[-b:], out[:, :b], out[:, -b:] = 128, 128, 128, 128
    return out


def pad(img, f=0.2):
    h, w = img.shape[:2]
    b = int(h * f)
    out = cv2.copyMakeBorder(img, b, b, b, b, cv2.BORDER_CONSTANT, value=(128, 128, 128))
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_AREA)


CONDS = {"original": lambda im: im, "grey border 12%": border, "oval mask": oval,
         "grey padding 20% (smaller face)": pad, "oval mask + grey padding": lambda im: pad(oval(im))}

df = load_utk().groupby(["true_race", "true_gender", "age_band"]).sample(25, random_state=2).reset_index(drop=True)
imgs = [read(p) for p in df.path]
models = load_models()
rows = []
for name, fn in CONDS.items():
    res = predict(models, [fn(im) for im in imgs])
    d = df.drop(columns="path").copy()
    d["cond"], d["p_woman"], d["pred_gender"], d["pred_race"], d["pred_age"] = (
        name, res["p_woman"].round(4), res["gender"], res["race"], res["age"].round(1))
    rows.append(d)
    print(name, flush=True)
out = pd.concat(rows)
out.to_csv("results/preds_context_utk.csv", index=False)
out["g_ok"] = out.true_gender == out.pred_gender
out["r_ok"] = out.true_race == out.pred_race
t = out.groupby(["cond", "true_gender"], sort=False).g_ok.mean().unstack()
t["race acc"] = out.groupby("cond", sort=False).r_ok.mean()
t["median P(woman), women"] = out[out.true_gender == "Woman"].groupby("cond", sort=False).p_woman.median()
t["mean age"] = out.groupby("cond", sort=False).pred_age.mean()
print(t.round(3).to_markdown())
t.round(3).to_markdown(open("results/04d_context.md", "w"))
