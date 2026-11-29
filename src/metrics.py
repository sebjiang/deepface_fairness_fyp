# Simple metrics for the fairness analysis (fairmlbook ch. 3)
import numpy as np
import pandas as pd


def wilson(k, n, z=1.96):
    # 95% confidence interval for a proportion
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return c - h, c + h


def acc_by(df, true_col, pred_col, by):
    rows = []
    for key, g in df.groupby(by):
        n = len(g)
        k = int((g[true_col] == g[pred_col]).sum())
        lo, hi = wilson(k, n)
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by if isinstance(by, list) else [by], key)),
                     "n": n, "acc": k / n, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def confusion(df, true_col, pred_col, cols=None):
    # rows = true label, columns = predicted, each row sums to 1
    tab = pd.crosstab(df[true_col], df[pred_col])
    if cols is not None:
        tab = tab.reindex(columns=cols, fill_value=0)
    return tab.div(tab.sum(axis=1), axis=0)


def shares(df, true_col, pred_col):
    # share of each label: real vs what DeepFace says
    t = df[true_col].value_counts(normalize=True)
    p = df[pred_col].value_counts(normalize=True)
    out = pd.DataFrame({"true": t, "deepface": p}).fillna(0)
    out["diff"] = out.deepface - out.true
    return out
