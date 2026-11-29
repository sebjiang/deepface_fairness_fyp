# Step 1: run the models on every sample image and save the predictions
# detector "skip" = the image goes straight into the models. FairFace and UTKFace images are
# already cropped faces, so this measures the models themselves. Step 2 adds the detector.
import sys, time
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from src.utils import load_models, predict, read, RACES
from src.data import load_fairface, load_utk

models = load_models()


def run(imgs, step=160):
    # same as predict() but in chunks, so we can print how far along it is
    parts, t = [], time.time()
    for i in range(0, len(imgs), step):
        parts.append(predict(models, imgs[i:i + step]))
        print(f"  {min(i + step, len(imgs))}/{len(imgs)}  {time.time() - t:.0f}s", flush=True)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


for name, df in [("fairface", load_fairface()), ("utk", load_utk())]:
    print(name, flush=True)
    res = run([read(p) for p in df.path])
    df["pred_age"] = res["age"].round(1)
    df["p_woman"] = res["p_woman"].round(4)
    df["pred_gender"] = res["gender"]
    df["pred_race"] = res["race"]
    for j, r in enumerate(RACES):
        df["p_" + r.replace(" ", "_")] = res["race_probs"][:, j].round(4)
    df.drop(columns="path").to_csv(f"results/preds_{name}.csv", index=False)
    print(name, len(df), "done")
