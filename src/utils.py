# Helpers for running the DeepFace age / gender / race models.
# DeepFace.analyze is slow for thousands of images and does not give gradients,
# so here the same models are loaded and run directly on face crops.
# experiments/00_checks.py checks the outputs match DeepFace.analyze.
import os
os.environ.setdefault("DEEPFACE_BACKEND_ENGINE", "pytorch")

import numpy as np
import cv2
import torch
from deepface import DeepFace
from deepface.modules import modeling, preprocessing

torch.set_grad_enabled(False)

GENDERS = ["Woman", "Man"]
RACES = ["asian", "indian", "black", "white", "middle eastern", "latino hispanic"]

# FairFace has 7 race groups, DeepFace has 6 (East and Southeast Asian merged into asian)
FF_TO_DF = {"East Asian": "asian", "Southeast Asian": "asian", "Indian": "indian",
            "Black": "black", "White": "white", "Middle Eastern": "middle eastern",
            "Latino_Hispanic": "latino hispanic"}


def load_models():
    models = {}
    for name in ["Age", "Gender", "Race"]:
        m = modeling.build_model(task="facial_attribute", model_name=name).model
        m.eval()
        models[name.lower()] = m
    return models


def prep(img):
    # same steps as DeepFace.analyze: BGR, scale to 0-1, resize with black padding to 224x224
    x = img.astype(np.float32) / 255.0
    return preprocessing.resize_image(img=x, target_size=(224, 224))[0]


def to_torch(x):
    # (n, 224, 224, 3) -> (n, 3, 224, 224)
    return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).permute(0, 3, 1, 2)


def get_age(probs):
    # apparent age = expected value over the 101 age classes
    return (probs * torch.arange(101, dtype=probs.dtype)).sum(dim=1)


def trunk(m, x):
    # the 13 conv layers of VGG-Face. These are identical in the age, gender and race
    # models (see experiments/00_checks.py) so they only need to run once per image
    b = m.backbone
    for block in [["conv1_1", "conv1_2"], ["conv2_1", "conv2_2"], ["conv3_1", "conv3_2", "conv3_3"],
                  ["conv4_1", "conv4_2", "conv4_3"], ["conv5_1", "conv5_2", "conv5_3"]]:
        for name in block:
            x = torch.relu(getattr(b, name)(x))
        x = b.pool(x)
    return x


def logits(m, f):
    # the task specific part: fc6, fc7 and the final layer (before softmax)
    b = m.backbone
    f = torch.relu(b.fc7(torch.relu(b.fc6(f))))
    return torch.flatten(m.predictions(f), start_dim=1)


def head(m, f):
    return torch.softmax(logits(m, f), dim=1)


def predict_x(models, x, bs=16):
    # x: preprocessed inputs (n, 224, 224, 3)
    ages, gp, rp = [], [], []
    for i in range(0, len(x), bs):
        f = trunk(models["age"], to_torch(x[i:i + bs]))
        ages.append(get_age(head(models["age"], f)).numpy())
        gp.append(head(models["gender"], f).numpy())
        rp.append(head(models["race"], f).numpy())
    gp, rp = np.concatenate(gp), np.concatenate(rp)
    return {"age": np.concatenate(ages),
            "p_woman": gp[:, 0],
            "gender": np.array(GENDERS)[gp.argmax(1)],
            "race": np.array(RACES)[rp.argmax(1)],
            "race_probs": rp}


def predict(models, imgs, bs=16):
    # imgs: list of BGR face crops (uint8)
    return predict_x(models, np.stack([prep(im) for im in imgs]), bs)


def get_faces(img, detector="retinaface"):
    # detect + align like DeepFace.analyze does, returns BGR uint8 crops (empty list if no face)
    try:
        faces = DeepFace.extract_faces(img, detector_backend=detector, enforce_detection=True, align=True)
    except ValueError:
        return []
    out = []
    for f in faces:
        crop = (f["face"][:, :, ::-1] * 255).round().clip(0, 255).astype(np.uint8)
        out.append({"crop": crop, "conf": f["confidence"], "area": f["facial_area"]})
    return out


def read(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    return img
