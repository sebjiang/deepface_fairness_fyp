# Step 4: robustness to everyday image changes (distribution shift)
# - 700 FairFace images (50 per race x gender), each changed in 17 ways
# - some changes should not matter at all (mirror, small shift)
# - others are common in real photos (blur, low resolution, jpeg, lighting, sunglasses, face mask)
import sys, os, time
sys.path.insert(0, ".")
import pandas as pd
from src.utils import load_models, predict, read
from src.data import load_fairface
from src import shifts as S

CONDS = {
    "clean": lambda im: im,
    "mirror": S.mirror,
    "shift 8px": S.shift,
    "rotate 10deg": S.rotate,
    "blur s1.5": lambda im: S.blur(im, 1.5),
    "blur s3": lambda im: S.blur(im, 3),
    "noise 10": lambda im: S.noise(im, 10),
    "noise 25": lambda im: S.noise(im, 25),
    "jpeg q30": lambda im: S.jpeg(im, 30),
    "jpeg q10": lambda im: S.jpeg(im, 10),
    "lowres 48px": lambda im: S.lowres(im, 48),
    "lowres 24px": lambda im: S.lowres(im, 24),
    "dark x0.5": lambda im: S.brightness(im, 0.5),
    "bright x1.5": lambda im: S.brightness(im, 1.5),
    "contrast x0.5": lambda im: S.contrast(im, 0.5),
    "grayscale": S.gray,
    "sunglasses": lambda im: S.box(im, 0.29, 0.43, 0.15, 0.85, (20, 20, 20)),
    "face mask": lambda im: S.box(im, 0.50, 0.95, 0.15, 0.85, (205, 195, 170)),
}

df = load_fairface().groupby(["ff_race", "true_gender"]).sample(50, random_state=0).reset_index(drop=True)
imgs = [read(p) for p in df.path]
models = load_models()
out = "results/preds_shifts.csv"
# - results saved after every change, so a crash does not lose the finished ones
done = set(pd.read_csv(out).cond) if os.path.exists(out) else set()
for name, fn in CONDS.items():
    if name in done:
        continue
    t = time.time()
    res = predict(models, [fn(im) for im in imgs])
    d = df.drop(columns="path").copy()
    d["cond"] = name
    d["pred_age"] = res["age"].round(1)
    d["p_woman"] = res["p_woman"].round(4)
    d["pred_gender"] = res["gender"]
    d["pred_race"] = res["race"]
    d.to_csv(out, mode="a", header=not os.path.exists(out), index=False)
    print(name, f"{time.time() - t:.0f}s", flush=True)
print("saved")
