# Where are the eyes and mouth in a FairFace image on average?
# - needed to place the sunglasses band and the face mask in step 4
# - FairFace faces are aligned, so the positions are stable
import sys
sys.path.insert(0, ".")
import numpy as np
from deepface import DeepFace
from src.data import load_fairface

df = load_fairface().sample(60, random_state=3)
eyes, mouth, top, bottom = [], [], [], []
for p in df.path:
    try:
        f = DeepFace.extract_faces(p, detector_backend="retinaface", align=False)[0]["facial_area"]
    except ValueError:
        continue
    eyes.append((f["left_eye"][1] + f["right_eye"][1]) / 2 / 224)
    if f.get("mouth_left"):
        mouth.append((f["mouth_left"][1] + f["mouth_right"][1]) / 2 / 224)
    top.append(f["y"] / 224)
    bottom.append((f["y"] + f["h"]) / 224)
print(f"found {len(eyes)} of {len(df)}")
print(f"eye height {np.mean(eyes):.3f} (sd {np.std(eyes):.3f}), mouth {np.mean(mouth):.3f} (sd {np.std(mouth):.3f})")
print(f"face box top {np.mean(top):.3f}, bottom {np.mean(bottom):.3f}")
