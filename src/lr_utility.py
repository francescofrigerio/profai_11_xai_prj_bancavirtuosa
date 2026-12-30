import pandas as pd
import torch
import os
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score
from constants import CAL_EDGES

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



def recall_for_class(y, pred, K):
    """
         get recall for input class
    """
    return np.array([(pred[y == c] == c).mean() if (y == c).any() else np.nan for c in range(K)])


def recall_table(y, proba_lr, p_lr, p_cnn, K, tau):
    """
        run recall compute table
    """
    conf = proba_lr.max(axis=1)
    defer = conf < tau
    p_comb = np.where(defer, p_cnn, p_lr)
    return pd.DataFrame({ "class": np.arange(K),
                            "n": np.bincount(y, minlength=K),
                            "recall_lr": recall_for_class(y, p_lr, K),
                            "recall_cnn": recall_for_class(y, p_cnn, K),
                            "recall_combined": recall_for_class(y, p_comb, K),
                            "frac_to_cnn": [float(defer[y == c].mean()) for c in range(K)],   # delegated share
                        }), float(defer.mean())

def calibration_table(y, proba, pred, edges=CAL_EDGES):
    """
        confidence vs real accuracy in fixed bins (finer at the top, 
        where the LR keeps its decisions)
    """
    conf = proba.max(axis=1)
    ok = (pred == y)
    b = np.digitize(conf, edges) - 1
    rows, ece = [], 0.0
    for k in range(len(edges) - 1):
        m = b == k
        if not m.any():
            continue
        gap = abs(ok[m].mean() - conf[m].mean())
        ece += m.mean() * gap
        rows.append({"conf_from": float(edges[k]), "conf_to": float(min(edges[k + 1], 1.0)),
                     "n": int(m.sum()), "mean_conf": float(conf[m].mean()),
                     "accuracy": float(ok[m].mean()), "gap": float(gap)})
    return pd.DataFrame(rows), float(ece)


def check_threshold(y, proba, p_lr, p_cnn, tau_treshold):
    """
        what the threshold really does: who is kept, who is delegated, 
        which errors survive
    """
    conf = proba.max(axis=1)
    lr_ok = p_lr == y
    keep, defer = conf >= tau_treshold, conf < tau_treshold
    errs = ~lr_ok
    p_comb = np.where(defer, p_cnn, p_lr)

    def m(mask, p):                                       # accuracy on a subset
        return float((p[mask] == y[mask]).mean()) if mask.any() else None

    n_err = int(errs.sum())
    return {"tau": float(tau_treshold),
            "frac_to_cnn": float(defer.mean()),
            "lr_acc_on_kept": m(keep, p_lr),               # should be >= tau for a calibrated LR
            "lr_acc_on_delegated": m(defer, p_lr),
            "cnn_acc_on_delegated": m(defer, p_cnn),       # the CNN must be better here
            "lr_errors_total": n_err,
            "lr_errors_caught": int((errs & defer).sum()),
            "lr_errors_silent": int((errs & keep).sum()),  # kept by the LR and wrong
            "share_errors_caught": float((errs & defer).sum() / n_err) if n_err else None,
            "delegation_precision": float(errs[defer].mean()) if defer.any() else None,
            "auroc_conf_vs_correct": float(roc_auc_score(lr_ok, conf)),
            "combined_accuracy": float((p_comb == y).mean()),
            "p_combined": p_comb}


