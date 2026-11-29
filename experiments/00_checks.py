# Step 0: checks before trusting any results
# 1. my batched predict() gives the same answers as DeepFace.analyze
# 2. the PyTorch weights (used here, needed for FGSM) give the same answers as the ONNX weights (default on the Mac)
# 3. which layers the age / gender / race models share (how DeepFace was built)
# 4. default detector and timing
import sys, os, time, inspect
sys.path.insert(0, ".")
import numpy as np
import torch
import onnxruntime as ort
from deepface import DeepFace
from src.utils import load_models, predict, prep, read, GENDERS, RACES
from src.data import load_fairface

out = []
def log(s=""):
    print(s)
    out.append(str(s))

df = load_fairface().sample(40, random_state=1)
imgs = [read(p) for p in df.path]
models = load_models()

# 1. my wrapper vs DeepFace.analyze
t = time.time()
mine = predict(models, imgs)
t1 = (time.time() - t) / len(imgs)
t = time.time()
ref = [DeepFace.analyze(p, actions=["age", "gender", "race"], detector_backend="skip", silent=True)[0] for p in df.path]
t2 = (time.time() - t) / len(imgs)
log("1. wrapper vs DeepFace.analyze (40 FairFace images, detector skip)")
log(f"   age same (as int): {np.mean(mine['age'].astype(int) == np.array([r['age'] for r in ref])):.3f}")
log(f"   gender same: {np.mean(mine['gender'] == np.array([r['dominant_gender'] for r in ref])):.3f}")
log(f"   race same:   {np.mean(mine['race'] == np.array([r['dominant_race'] for r in ref])):.3f}")
log(f"   max diff in P(woman): {np.max(np.abs(mine['p_woman'] - np.array([r['gender']['Woman'] / 100 for r in ref]))):.2e}")
log(f"   time per image: wrapper {t1:.2f}s, DeepFace.analyze {t2:.2f}s")

# 2. PyTorch vs ONNX
wdir = os.path.join(os.environ.get("DEEPFACE_HOME", os.path.expanduser("~")), ".deepface", "weights")
files = {"age": "age_model_weights.onnx", "gender": "gender_model_weights.onnx", "race": "race_model_single_batch.onnx"}
log()
log("2. PyTorch vs ONNX weights (same 40 images)")
x = np.stack([prep(im) for im in imgs])
for name, f in files.items():
    sess = ort.InferenceSession(os.path.join(wdir, f), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name
    p_onnx = np.concatenate([sess.run(None, {inp: x[i:i + 1]})[0] for i in range(len(x))])
    p_torch = models[name](torch.from_numpy(x).permute(0, 3, 1, 2)).numpy()
    same = np.mean(p_onnx.argmax(1) == p_torch.argmax(1))
    log(f"   {name:6s} max prob diff {np.abs(p_onnx - p_torch).max():.2e}, same top class {same:.3f}")

# 3. which layers are shared between the three models
log()
log("3. layers shared between age, gender and race models")
sd = {k: models[k].state_dict() for k in models}
for layer in [k for k in sd["age"] if k.endswith("weight")]:
    a = sd["age"][layer]
    if layer not in sd["gender"] or sd["gender"][layer].shape != a.shape:
        log(f"   {layer:28s} different shape (task specific head)")
        continue
    g_same = torch.equal(a, sd["gender"][layer])
    r_same = torch.equal(a, sd["race"][layer])
    log(f"   {layer:28s} age=gender: {g_same}  age=race: {r_same}")

# 4. defaults
log()
sig = inspect.signature(DeepFace.analyze)
log(f"4. DeepFace.analyze default detector: {sig.parameters['detector_backend'].default}, "
    f"default enforce_detection: {sig.parameters['enforce_detection'].default}")
n = sum(p.numel() for p in models["race"].parameters())
log(f"   parameters per attribute model: {n/1e6:.1f} million")

os.makedirs("results", exist_ok=True)
open("results/00_checks.txt", "w").write("\n".join(out) + "\n")

# 5. the shared trunk shortcut in src/utils.py gives the same output as the full models
from src.utils import trunk, head, to_torch
xb = to_torch(x[:8])
f = trunk(models["age"], xb)
diffs = [float((head(models[k], f) - models[k](xb)).abs().max()) for k in models]
log()
log(f"5. shared trunk shortcut vs full models, max prob diff: {max(diffs):.2e}")
t = time.time()
_ = predict(models, imgs)
log(f"   time per image with shortcut: {(time.time() - t) / len(imgs):.2f}s")
open("results/00_checks.txt", "w").write("\n".join(out) + "\n")
