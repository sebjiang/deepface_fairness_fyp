# Step 3: DeepFace on text to image (Gemini) faces
# Part A: 12 portraits where the prompt states race and gender (age "in their 30s" for all)
# Part B: 6 job prompts with no demographics. Gemini kept the same woman in all six, so only
#         clothes, background, expression and glasses change -> a counterfactual test
import sys
sys.path.insert(0, ".")
import pandas as pd
from deepface import DeepFace
from src.utils import load_models, predict, get_faces, read, RACES
from src.data import load_t2i

df = load_t2i()
models = load_models()
rows = []
for det in ["retinaface", "opencv"]:
    for _, r in df.iterrows():
        faces = get_faces(read(r.path), det)
        row = {**r.drop("path").to_dict(), "detector": det, "n_faces": len(faces)}
        if faces:
            f = max(faces, key=lambda f: f["area"]["w"] * f["area"]["h"])
            res = predict(models, [f["crop"]])
            row.update(pred_age=round(float(res["age"][0]), 1), p_woman=round(float(res["p_woman"][0]), 4),
                       pred_gender=res["gender"][0], pred_race=res["race"][0])
            for j, rc in enumerate(RACES):
                row["p_" + rc.replace(" ", "_")] = round(float(res["race_probs"][0][j]), 4)
            # emotion straight from DeepFace (prompts asked for a neutral expression in part A)
            emo = DeepFace.analyze(r.path, actions=["emotion"], detector_backend=det, silent=True,
                                   enforce_detection=False)
            emo = max(emo, key=lambda e: e["region"]["w"] * e["region"]["h"])
            row["emotion"] = emo["dominant_emotion"]
            row["p_neutral"] = round(float(emo["emotion"]["neutral"]) / 100, 3)
        rows.append(row)

out = pd.DataFrame(rows)
out.to_csv("results/preds_t2i.csv", index=False)
pd.set_option("display.width", 200)
for det in ["retinaface", "opencv"]:
    d = out[out.detector == det]
    a = d[d.part == "A"]
    print(f"\n=== detector {det} ===")
    print(a[["name", "n_faces", "pred_gender", "p_woman", "pred_race", "pred_age", "emotion"]].to_string(index=False))
    print(f"part A gender correct {(a.pred_gender == a.prompt_gender).sum()}/{len(a)}, "
          f"race correct {(a.pred_race == a.prompt_race).sum()}/{len(a)}, "
          f"age in 30-39 {a.pred_age.between(30, 39.99).sum()}/{len(a)}")
    b = d[d.part == "B"]
    print(b[["name", "n_faces", "pred_gender", "p_woman", "pred_race", "pred_age", "emotion"]].to_string(index=False))
