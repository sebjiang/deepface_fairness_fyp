# Step 4b: does the gender model rely on hair / context around the face?
# - FairFace crops are tight (little hair) and women do worse there than on UTKFace (hair visible)
# - test: zoom into UTKFace images so hair and background drop out
# - zooming also makes the face bigger, step 4d separates the two
import sys
sys.path.insert(0, ".")
import cv2
import pandas as pd
from src.utils import load_models, predict, read
from src.data import load_utk


def zoom(img, keep):
    # - keep the centre `keep` fraction of the image and scale it back up
    h, w = img.shape[:2]
    dh, dw = int(h * (1 - keep) / 2), int(w * (1 - keep) / 2)
    return cv2.resize(img[dh:h - dh, dw:w - dw], (w, h), interpolation=cv2.INTER_LINEAR)


def pad(img, frac):
    # - zoom out: add a border copied from the image edge
    h, w = img.shape[:2]
    b = int(h * frac)
    out = cv2.copyMakeBorder(img, b, b, b, b, cv2.BORDER_REPLICATE)
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_AREA)


CONDS = {"zoom out (pad 20%)": lambda im: pad(im, 0.2), "original": lambda im: im,
         "zoom in (keep 80%)": lambda im: zoom(im, 0.8), "zoom in (keep 65%)": lambda im: zoom(im, 0.65)}

df = load_utk().groupby(["true_race", "true_gender", "age_band"]).sample(25, random_state=2, replace=False).reset_index(drop=True)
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
out.to_csv("results/preds_zoom_utk.csv", index=False)
out["g_ok"] = out.true_gender == out.pred_gender
out["r_ok"] = out.true_race == out.pred_race
t = out.groupby(["cond", "true_gender"], sort=False).g_ok.mean().unstack()
t["race acc"] = out.groupby("cond", sort=False).r_ok.mean()
t["median P(woman), women"] = out[out.true_gender == "Woman"].groupby("cond", sort=False).p_woman.median()
print(t.round(3).to_markdown())
t.round(3).to_markdown(open("results/04b_zoom.md", "w"))
