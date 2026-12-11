# Step 5: adversarial attack (FGSM), can tiny changes flip DeepFace's labels?
# - 350 FairFace images (25 per race x gender), model only (no detector)
# - eps is the largest change per pixel, in units of 1/255 (one brightness level of an 8 bit image)
# - results saved after each attack, so a crash does not lose the finished ones
import sys, os, gc, time
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from src.utils import load_models, predict_x, prep, read, GENDERS, RACES
from src.attack import grad_sign
from src.data import load_fairface

EPS = [0.5, 1, 2, 4, 8]
OUT = "results/preds_fgsm.csv"
df = load_fairface().groupby(["ff_race", "true_gender"]).sample(25, random_state=1).reset_index(drop=True)
x = np.stack([prep(read(p)) for p in df.path])
models = load_models()
clean = predict_x(models, x)
y = {"gender": np.array([GENDERS.index(g) for g in clean["gender"]]),
     "race": np.array([RACES.index(r) for r in clean["race"]])}
base = df.drop(columns="path")
base["clean_gender"], base["clean_race"], base["clean_age"] = clean["gender"], clean["race"], clean["age"].round(1)
done = set(pd.read_csv(OUT).attack) if os.path.exists(OUT) else set()


def rows_for(res, attack, eps):
    d = base.copy()
    d["attack"], d["eps"] = attack, eps
    d["pred_age"], d["p_woman"] = res["age"].round(1), res["p_woman"].round(4)
    d["pred_gender"], d["pred_race"] = res["gender"], res["race"]
    return d


for task in ["gender", "race", "older", "younger"]:
    if task in done:
        continue
    t = time.time()
    g = grad_sign(models, x, task, y.get(task), bs=4).astype(np.int8)  # +1 / -1 per pixel
    parts = [rows_for(clean, task, 0)]
    for eps in EPS:
        xa = np.clip(x + (eps / 255) * g, 0, 1).astype(np.float32)
        parts.append(rows_for(predict_x(models, xa), task, eps))
        # - same images rounded to whole pixel values, like saving a png
        # - only matters for small eps
        if eps in (1, 2):
            xq = (np.round(xa * 255) / 255).astype(np.float32)
            parts.append(rows_for(predict_x(models, xq), task + " (saved as png)", eps))
            del xq
        del xa
        gc.collect()
    out = pd.concat(parts)
    out.to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
    del g, parts, out
    gc.collect()
    print(task, f"{time.time() - t:.0f}s", flush=True)
print("saved")
