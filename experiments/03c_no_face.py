# Step 3c: what does DeepFace say when there is no face at all?
# With enforce_detection=False (often used so a batch does not crash) DeepFace labels the whole image.
import sys
sys.path.insert(0, ".")
import numpy as np
import cv2
from deepface import DeepFace

ran = np.random.default_rng(0)
imgs = {
    "plain grey": np.full((400, 400, 3), 128, np.uint8),
    "plain black": np.zeros((400, 400, 3), np.uint8),
    "plain white": np.full((400, 400, 3), 255, np.uint8),
    "random noise": ran.integers(0, 256, (400, 400, 3), dtype=np.uint8),
    "colour gradient": np.dstack([np.tile(np.linspace(0, 255, 400), (400, 1))] * 3).astype(np.uint8),
    "cartoon (Mr Bean)": cv2.imread(sys.argv[1]) if len(sys.argv) > 1 else None,
}
lines = ["## DeepFace.analyze(enforce_detection=False) on images with no detectable face", "",
         "| image | face_confidence | gender | P(woman) | race | age |", "|---|---|---|---|---|---|"]
for name, im in imgs.items():
    if im is None:
        continue
    r = DeepFace.analyze(im, actions=["age", "gender", "race"], enforce_detection=False, silent=True)[0]
    lines.append(f"| {name} | {r['face_confidence']:.2f} | {r['dominant_gender']} | {r['gender']['Woman'] / 100:.2f} | "
                 f"{r['dominant_race']} | {r['age']} |")
print("\n".join(lines))
open("results/03c_no_face.md", "w").write("\n".join(lines) + "\n")
