import pandas as pd
import torch
import os
import numpy as np
from scipy.stats import binomtest

def force_cpu_runtime(logger=None):
    """
        Hide the GPU from this process. It works only if CUDA has not been used yet
        in this kernel; it does NOT change the Colab runtime type.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    still = torch.cuda.is_available()
    if logger:
        logger.debug("GPU visible after force_cpu_runtime: %s (phase 4 uses only numpy/sklearn)", still)
    return torch.device("cpu")

def mcnemar_exact(y, p_lr, p_cnn):
    """
        Accuracy on test data between lr explain by design and cnn
    """
    lr_ok, cnn_ok = p_lr == y, p_cnn == y
    b = int((lr_ok & ~cnn_ok).sum())            # LR right, CNN wrong
    c = int((~lr_ok & cnn_ok).sum())            # CNN right, LR wrong
    n = b + c
    return {"both_ok": int((lr_ok & cnn_ok).sum()), "lr_only": b, "cnn_only": c,
            "both_ko": int((~lr_ok & ~cnn_ok).sum()),
            "n": n ,
            "p_value": float(binomtest(b, n, 0.5).pvalue) if n else 1.0}


def deferral_curve(y, proba_lr, p_lr, p_cnn, taus=None):
    """
        use the LR when it is confident, ask the CNN otherwise
    """
    conf = proba_lr.max(axis=1)
    taus = np.r_[0, np.linspace(0.5, 1, 26), 1.01] if taus is None else taus
    rows = []
    for t in taus:
        defer = conf < t
        pred = np.where(defer, p_cnn, p_lr)
        rows.append({"tau": float(t), "frac_cnn": float(defer.mean()),
                     "accuracy": float((pred == y).mean())})
    return pd.DataFrame(rows)

def frac_needed(df_def, target_acc):
    ok = df_def[df_def["accuracy"] >= target_acc]
    return float(ok["frac_cnn"].min()) if len(ok) else None

