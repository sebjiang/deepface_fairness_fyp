"""
Builds the balanced evaluation samples from the full datasets.
Run once from the project root:  python experiments/make_samples.py

UTKFace: adults only (18+), races 0-3 (white, black, asian, indian; "others" dropped),
         up to 50 images per race x gender x age band.
FairFace: validation set, ages 20+, 100 images per race x gender (7 races).
"""
import os, random, collections, csv, shutil

random.seed(42)
UTK_DIR = "data/utkface/UTKFace"
FF_DIR = "data/fairface/fairface-img-margin025-trainval"
FF_LABELS = "data/fairface/fairface_label_val.csv"
OUT = "data/samples"


def band(a):
    return "18-29" if a < 30 else "30-44" if a < 45 else "45-59" if a < 60 else "60+"


# UTKFace
cells = collections.defaultdict(list)
for f in os.listdir(UTK_DIR):
    parts = f.split("_")
    try:
        age, gender, race = int(parts[0]), int(parts[1]), int(parts[2])
    except (ValueError, IndexError):
        continue  # a few files have broken names
    if race > 3 or age < 18:
        continue
    cells[(race, gender, band(age))].append(f)

os.makedirs(f"{OUT}/utk", exist_ok=True)
n = 0
for key in sorted(cells):
    files = sorted(cells[key])
    random.shuffle(files)
    for f in files[:50]:
        shutil.copy(os.path.join(UTK_DIR, f), f"{OUT}/utk/{f}")
        n += 1
print("UTKFace sample:", n)

# FairFace
rows = list(csv.DictReader(open(FF_LABELS)))
groups = collections.defaultdict(list)
for r in rows:
    if r["age"] in ("0-2", "3-9", "10-19"):
        continue
    groups[(r["race"], r["gender"])].append(r)

os.makedirs(f"{OUT}/fairface/val", exist_ok=True)
chosen = []
for key in sorted(groups):
    g = groups[key]
    random.shuffle(g)
    chosen += g[:100]
for r in chosen:
    shutil.copy(os.path.join(FF_DIR, r["file"]), f"{OUT}/fairface/{r['file']}")
with open(f"{OUT}/fairface/labels.csv", "w") as fh:
    fh.write("file,age,gender,race\n")
    for r in chosen:
        fh.write(f"{r['file']},{r['age']},{r['gender']},{r['race']}\n")
print("FairFace sample:", len(chosen))
