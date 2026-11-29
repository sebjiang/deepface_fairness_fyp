# Step 2: does the face detector change the result?
# In real use people call DeepFace.analyze(img) which first runs a detector (default: opencv Haar cascade).
# If a detector misses a face, that person silently drops out of any count made with DeepFace.
import sys, time
sys.path.insert(0, ".")
import pandas as pd
from src.utils import load_models, predict, get_faces, read
from src.data import load_fairface, load_utk, load_t2i

DETS = ["opencv", "retinaface", "yunet", "centerface"]

ff = load_fairface().groupby(["ff_race", "true_gender"]).sample(25, random_state=0)
utk = load_utk().groupby(["true_race", "true_gender", "age_band"]).sample(10, random_state=0)
t2i = load_t2i()
ff["set"], utk["set"], t2i["set"] = "fairface", "utk", "t2i"
data = pd.concat([ff, utk, t2i], ignore_index=True)

models = load_models()
rows = []
for det in DETS:
    t = time.time()
    crops, idx = [], []
    for i, r in data.iterrows():
        faces = get_faces(read(r.path), det)
        row = {"i": i, "detector": det, "n_faces": len(faces)}
        if faces:
            f = max(faces, key=lambda f: f["area"]["w"] * f["area"]["h"])  # biggest face
            row["face_w"] = f["area"]["w"]
            crops.append(f["crop"])
            idx.append(len(rows))
        rows.append(row)
    if crops:
        res = predict(models, crops)
        for k, j in enumerate(idx):
            rows[j].update(pred_age=round(float(res["age"][k]), 1), p_woman=round(float(res["p_woman"][k]), 4),
                           pred_gender=res["gender"][k], pred_race=res["race"][k])
    print(det, f"{time.time() - t:.0f}s", flush=True)

out = pd.DataFrame(rows).merge(data.drop(columns="path"), left_on="i", right_index=True)
out.to_csv("results/preds_detectors.csv", index=False)
print("saved", len(out))
