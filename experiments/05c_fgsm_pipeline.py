# Step 5c: does the attack survive the real pipeline?
# - step 5 attacked the model input directly
# - here the change is made to the face region of the full Gemini photo and saved to disk (png and jpeg)
# - the photo then goes through DeepFace.analyze as normal (detect, align, crop, resize)
# - Gemini faces are synthetic, so the example images can be shown in the report
import sys, os, tempfile
sys.path.insert(0, ".")
import numpy as np
import cv2
import pandas as pd
from deepface import DeepFace
from src.utils import load_models, prep, read, predict, GENDERS
from src.attack import grad_sign
from src.data import load_t2i

EPS = [2, 4, 8, 16]
tmp = tempfile.mkdtemp()  # attacked images are big, keep them out of the project
df = load_t2i()
df = df[df.part == "A"].reset_index(drop=True)
models = load_models()


def analyze(img, det):
    try:
        r = DeepFace.analyze(img, actions=["gender"], detector_backend=det, silent=True)
    except ValueError:
        return None, None
    r = max(r, key=lambda f: f["region"]["w"] * f["region"]["h"])
    return r["dominant_gender"], r["gender"]["Woman"] / 100


rows, keep = [], {}
for _, r in df.iterrows():
    img = read(r.path)
    f = DeepFace.extract_faces(img, detector_backend="retinaface", align=False)[0]["facial_area"]
    x, y, w, h = f["x"], f["y"], f["w"], f["h"]
    crop = img[y:y + h, x:x + w]
    inp = prep(crop)[None]
    clean = predict(models, [crop])
    lab = np.array([GENDERS.index(clean["gender"][0])])
    g = grad_sign(models, inp, "gender", lab)[0]
    # - undo the padding from prep()
    # - bring the sign pattern back to the crop size
    s = 224 / max(h, w)
    nh, nw = int(h * s), int(w * s)
    top, left = (224 - nh) // 2, (224 - nw) // 2
    g = cv2.resize(g[top:top + nh, left:left + nw], (w, h), interpolation=cv2.INTER_NEAREST)
    for eps in [0] + EPS:
        adv = img.astype(np.float32)
        adv[y:y + h, x:x + w] += eps * np.sign(g)
        adv = adv.clip(0, 255).astype(np.uint8)
        png = os.path.join(tmp, f"{r['name']}_eps{eps}.png")
        cv2.imwrite(png, adv)
        jpg = cv2.imdecode(cv2.imencode(".jpg", adv, [cv2.IMWRITE_JPEG_QUALITY, 90])[1], cv2.IMREAD_COLOR)
        row = {"name": r["name"], "prompt_gender": r.prompt_gender, "eps": eps}
        row["retina_png"], row["retina_png_pw"] = analyze(png, "retinaface")
        row["retina_jpg"], _ = analyze(jpg, "retinaface")
        row["opencv_png"], _ = analyze(png, "opencv")
        rows.append(row)
        if eps in (0, 8):
            keep[(r["name"], eps)] = (adv[y:y + h, x:x + w].copy(), row["retina_png"] or "no face",
                                     row["retina_png_pw"] if row["retina_png_pw"] is not None else float("nan"))
    print(r["name"], [x["retina_png"] for x in rows[-5:]], flush=True)

out = pd.DataFrame(rows)
out.to_csv("results/05c_fgsm_pipeline.csv", index=False)
clean_lab = out[out.eps == 0].set_index("name")
lines = ["## Gender label after the attack, full DeepFace pipeline (12 Gemini portraits)"]
for eps in EPS:
    x = out[out.eps == eps].set_index("name")
    rp = (x.retina_png != clean_lab.retina_png).mean()
    rj = (x.retina_jpg != clean_lab.retina_jpg).mean()
    oc = (x.opencv_png != clean_lab.opencv_png).mean()
    lines.append(f"eps {eps:2d}: label changed in {rp:.0%} (retinaface, png), {rj:.0%} (retinaface, jpeg q90), "
                 f"{oc:.0%} (opencv default, png)")
print("\n".join(lines))
open("results/05c_fgsm_pipeline.md", "w").write("\n".join(lines) + "\n")

# Example figure
# - three portraits, clean vs attacked (eps 8)
# - the change is made bigger so it can be seen
from src.plots import plt, save, INK, INK2
names = [n for n in ["white_man", "latino_woman", "black_man"] if (n, 0) in keep]
fig, axs = plt.subplots(len(names), 3, figsize=(7.2, 2.6 * len(names)))
for k, n in enumerate(names):
    c, lab0, pw0 = keep[(n, 0)]
    a, lab8, pw8 = keep[(n, 8)]
    diff = (a.astype(np.float32) - c.astype(np.float32)) * 8 + 128
    for j, (im, t) in enumerate([(c, f"original: {lab0} ({pw0:.2f})"), (a, f"attacked: {lab8} ({pw8:.2f})"),
                                (diff.clip(0, 255).astype(np.uint8), "change x8")]):
        ax = axs[k, j]
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(t, fontsize=9, loc="left", color=INK if j < 2 else INK2)
fig.suptitle("FGSM through the full pipeline (eps 8/255, retinaface). Number = P(woman)", x=0.01, ha="left",
             fontsize=10, fontweight="bold")
fig.tight_layout()
save(fig, "05c_fgsm_examples")
