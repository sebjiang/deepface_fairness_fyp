# FGSM (Goodfellow et al. 2015)
# - x_adv = x + eps * sign(gradient of the loss w.r.t. x)
# - one gradient per image, the same sign pattern is reused for every eps
import numpy as np
import torch
import torch.nn.functional as F
from src.utils import trunk, logits, to_torch


def grad_sign(models, x, task, y=None, bs=8):
    # - x: (n, 224, 224, 3) inputs in [0, 1]
    # - task "gender" / "race": push away from class y (the clean prediction), untargeted
    # - task "older" / "younger": push the predicted age up or down
    out = []
    for i in range(0, len(x), bs):
        with torch.enable_grad():
            xb = to_torch(x[i:i + bs]).requires_grad_(True)
            f = trunk(models["age"], xb)
            if task in ("gender", "race"):
                z = logits(models[task], f)
                loss = F.cross_entropy(z, torch.as_tensor(y[i:i + bs]))
            else:
                p = torch.softmax(logits(models["age"], f), dim=1)
                age = (p * torch.arange(101, dtype=p.dtype)).sum(dim=1)
                loss = age.sum() if task == "older" else -age.sum()
            loss.backward()
        out.append(xb.grad.sign().permute(0, 2, 3, 1).numpy())
    return np.concatenate(out)


def fgsm(x, g, eps):
    return np.clip(x + eps * g, 0, 1).astype(np.float32)
