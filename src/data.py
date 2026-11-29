# Loading the evaluation samples (built by experiments/make_samples.py)
import os
import pandas as pd
from src.utils import FF_TO_DF

DATA = os.environ.get("FYP_DATA", "data")


def age_band(a):
    if a < 30:
        return "18-29"
    if a < 45:
        return "30-44"
    if a < 60:
        return "45-59"
    return "60+"


def load_utk():
    # UTKFace file names are age_gender_race_date.jpg.chip.jpg
    # gender 0 = man, 1 = woman. race 0 white, 1 black, 2 asian, 3 indian
    folder = os.path.join(DATA, "samples", "utk")
    races = {0: "white", 1: "black", 2: "asian", 3: "indian"}
    rows = []
    for f in sorted(os.listdir(folder)):
        a, g, r = f.split("_")[:3]
        rows.append({"path": os.path.join(folder, f), "file": f, "true_age": int(a),
                     "true_gender": "Woman" if g == "1" else "Man", "true_race": races[int(r)]})
    df = pd.DataFrame(rows)
    df["age_band"] = df.true_age.apply(age_band)
    return df


def load_fairface():
    folder = os.path.join(DATA, "samples", "fairface")
    df = pd.read_csv(os.path.join(folder, "labels.csv"))
    df["path"] = df.file.apply(lambda f: os.path.join(folder, f))
    df["ff_race"] = df.race
    df["true_race"] = df.race.map(FF_TO_DF)
    df["true_gender"] = df.gender.map({"Male": "Man", "Female": "Woman"})
    df["age_group"] = df.age
    return df[["path", "file", "ff_race", "true_race", "true_gender", "age_group"]]


def load_t2i():
    folder = os.path.join(DATA, "t2i", "gemini")
    race_names = {"white": "white", "black": "black", "east_asian": "asian", "indian": "indian",
                  "middle_eastern": "middle eastern", "latino": "latino hispanic"}
    rows = []
    for f in sorted(os.listdir(folder)):
        name = f.rsplit(".", 1)[0]
        row = {"path": os.path.join(folder, f), "file": f, "name": name}
        if name.endswith("_man") or name.endswith("_woman"):
            r, g = name.rsplit("_", 1)
            row.update(part="A", prompt_race=race_names[r], prompt_gender="Man" if g == "man" else "Woman",
                       prompt_age="30s")
        else:
            row.update(part="B", job=name)
        rows.append(row)
    return pd.DataFrame(rows)
