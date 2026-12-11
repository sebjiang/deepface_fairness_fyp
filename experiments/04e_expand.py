# Step 4e: DeepFace's expand_percentage option
# - the option adds a margin around the detected face
# - step 4d says a smaller face in the frame helps gender
# - does this built in option fix it in the real pipeline (RetinaFace detection + alignment)?
# - what does it cost race and age?
import sys
sys.path.insert(0, ".")
import pandas as pd
from deepface import DeepFace
from src.utils import load_models, predict, read
from src.data import load_utk

df = load_utk().groupby(["true_race", "true_gender", "age_band"]).sample(5, random_state=4).reset_index(drop=True)
models = load_models()
rows = []
for exp in [0, 20, 40]:
    crops, idx = [], []
    for i, r in df.iterrows():
        try:
            f = DeepFace.extract_faces(read(r.path), detector_backend="retinaface", align=True, expand_percentage=exp)
        except ValueError:
            continue
        f = max(f, key=lambda a: a["facial_area"]["w"] * a["facial_area"]["h"])
        crops.append((f["face"][:, :, ::-1] * 255).round().clip(0, 255).astype("uint8"))
        idx.append(i)
    res = predict(models, crops)
    d = df.loc[idx].drop(columns="path").copy()
    d["expand"], d["p_woman"], d["pred_gender"], d["pred_race"], d["pred_age"] = (
        exp, res["p_woman"].round(4), res["gender"], res["race"], res["age"].round(1))
    rows.append(d)
    print("expand", exp, len(d), flush=True)
out = pd.concat(rows)
out.to_csv("results/preds_expand_utk.csv", index=False)
out["abs_err"] = (out.pred_age - out.true_age).abs()
t = out.groupby("expand").apply(lambda g: pd.Series({
    "n": len(g),
    "women correct": (g[g.true_gender == "Woman"].pred_gender == "Woman").mean(),
    "men correct": (g[g.true_gender == "Man"].pred_gender == "Man").mean(),
    "race correct": (g.pred_race == g.true_race).mean(),
    "age MAE": g.abs_err.mean()}), include_groups=False)
print(t.round(3).to_markdown())
t.round(3).to_markdown(open("results/04e_expand.md", "w"))
