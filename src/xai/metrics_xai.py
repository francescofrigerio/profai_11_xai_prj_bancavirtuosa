"""
     Utility Xai 
"""
import csv
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata
from scipy.stats import spearmanr
import math
import pandas as pd
from contextlib import contextmanager
from scipy.stats import rankdata

from utility import to_grid28
from config import CONFIG


def signed_diags(m):
    m = np.asarray(m, dtype=float)

    pos = np.maximum(m, 0)
    neg = np.minimum(m, 0)

    return {
        "positive_fraction": float(np.mean(m > 0)),
        "negative_fraction": float(np.mean(m < 0)),
        "positive_sum": float(pos.sum()),  # somma dei contributi positivi
        "negative_sum": float(neg.sum()),  # somma con segno, quindi <= 0
        "negative_abs_sum": float(np.abs(neg).sum()),  # magnitudine dei contributi negativi
        "net_sum": float(m.sum()),
        "absolute_sum": float(np.abs(m).sum()),
    }

def compute_lr_metrics(lr_map, mask):
    """
         compute metrics for lr
         lr_map and mask have to be strictly 28 x 28
    """
    importance = np.abs(np.asarray(lr_map, dtype=np.float64))
    mask = np.asarray(mask, dtype=bool)

    if importance.shape != mask.shape:
        raise ValueError(f"Shape mismatch: LR map {importance.shape}, mask {mask.shape}")

    mask_frac = float(mask.mean())
    total_importance = float(importance.sum())

    mask_share = (float(importance[mask].sum() / total_importance)
                    if total_importance > 0
                    else 0.0
                )

    focus_ratio = ( mask_share / mask_frac
                    if mask_frac > 0
                        else 0.0
                    )

    return { "mask_share": mask_share,
             "mask_frac": mask_frac,
            "focus_ratio": focus_ratio,
           }

def to_valid_float(x):
    """
        float JSON-safe (nan/inf -> None)

        If the value is:
        - finite: it returns the number;
        - NaN, +Inf, or -Inf: it returns None.
        This is used to avoid invalid numeric value in json results
    """
    x = float(x)
    return x if np.isfinite(x) else None





def spearman_agreement_matrix(maps, cfg=CONFIG):
    """
    Calculate the Spearman matrix for the maps produced by the techniques.

    Use abs(map), then compare the ranking of the attribution magnitudes,
    ignoring their signs.

    Returns:
      - techniques: names corresponding to the rows and columns;
      - matrix: an NxN matrix, with None for undefined correlations;
      - mean_off_diagonal: the mean of the correlations between distinct pairs.
    """
    techniques = list(maps)
    n_techniques = len(techniques)

    if n_techniques == 0:
        return { "techniques": [],
                    "matrix": [],
                    "mean_off_diagonal": None,
                }

    ranks = []

    for name in techniques:
        res = maps[name]
        grid = np.asarray(to_grid28(np.abs(np.asarray(res.map)), cfg.DENSENET_SIZE),dtype=float,)

        if grid.ndim != 2:
            raise ValueError(f"La mappa di {name} deve essere 2D, "
                            f"ricevuta shape {grid.shape}"
                            )

        if not np.isfinite(grid).all():
            raise ValueError(f"La mappa di {name} contiene NaN o valori infiniti")

        ranks.append(rankdata(grid.ravel(), method="average"))

    # Diagonal set to 1 to indicate the agreement of a technique with itself.
    matrix = np.full((n_techniques, n_techniques), np.nan, dtype=float)
    np.fill_diagonal(matrix, 1.0)

    for i in range(n_techniques):
        for j in range(i + 1, n_techniques):
            rank_i = ranks[i]
            rank_j = ranks[j]

            # Correlazione non definita se una delle mappe è costante.
            if np.ptp(rank_i) == 0 or np.ptp(rank_j) == 0:
                continue

            corr = float(np.corrcoef(rank_i, rank_j)[0, 1])
            matrix[i, j] = corr
            matrix[j, i] = corr

    upper_values = matrix[np.triu_indices(n_techniques, k=1)]
    finite_values = upper_values[np.isfinite(upper_values)]

    mean_off_diagonal = ( float(finite_values.mean()) if finite_values.size else None )

    # None is better for JSON and remain readable
    # as not defined correlation
    matrix_json = [ [float(value) if np.isfinite(value) else None for value in row]
                    for row in matrix
                  ]

    return { "techniques": techniques,
             "matrix": matrix_json,
             "mean_off_diagonal": mean_off_diagonal,
            }

def spearman_agreement_mean(maps,cfg=CONFIG):
    """
        mean pairwise rank correlation between techniques (on |map| at 28x28)

        This function measures the agreement between different XAI techniques.
        Each one(Grad Cam , Lime , Shap , Integrated Gradients , Occlusion ) 
        produces an importance map.

        The question is:
        Do the techniques identify the same pixels as being the most important ?

        Note regarding the code: 
        - ABS so it Consider the magnitude, regardless of the sign and 
        do not distinguish between positive and negative evidence.

        - to_grid28 function : Different techniques can produce maps of varying dimensions.
        Grad-CAM: 4×4 , Integrated Gradients: 128×128 and so on.
        This function map them all onto the same grid, so we can compare them pixel by pixel.

        - np.argsort(np.argsort(map.ravel())) : Transformation into ranks 
        so no longer compare the absolute values of importance,
        but rather their position in the ranking.

        - Mind Attention Note: 
        This metric measures the agreement between techniques, 
        not their faithfulness with respect to the CNN. 
        Two techniques may be in high agreement while both being incorrect.



        Here, each map is flattened into a 784-pixel vector in order to compare their ranks.

        For a 5 x 5 average matrix per group, the correct workflow is: 
        calculate a correlation matrix for each image, 
        then compute the element-wise average across the images. 
        The dimensions should be determined by the number of selected techniques—hence, 
        with five techniques, it will be 5x5. Allowing for an arbitrary, 
        user-defined dimension could result in a matrix that is inconsistent 
        with the actual techniques being compared.

        Furthermore, there is a statistical caveat: argsort(argsort(...))
        assigns distinct ranks even to pixels with the same level of importance. 
        Consequently, maps containing many identical values 
        may end up with arbitrary ranks. 
        For Spearman correlation, it is preferable to assign average ranks 
        to tied values—for instance, by using scipy.stats.rankdata 
        and to explicitly handle constant maps, for which the correlation may be undefined.
    """
    # Calling twice np.argsort 
    # we gets the ranking position of the item that we have in this cell?"
    ranks = [np.argsort(np.argsort( 
                         # flat numpy array return from to_grid28
                         # abs to avoid sign impact on this metrics
                         to_grid28(np.abs(r.map), cfg.DENSENET_SIZE).ravel())).astype(float)
                         for r in maps.values()]
    

    if len(ranks) < 2:
        return None
    # Here we Calculate the correlation matrix between the ranks.
    c = np.corrcoef(ranks)

    # Take only the correlations between distinct pairs of techniques 
    # and calculate their average.
    # The interpretation is as follows:
    # Spearman	Interpretation
    # +1	    Perfect agreement
    # 0	        No rank correlation
    # -1	    Perfect inverse agreement
    return to_valid_float(np.nanmean(c[np.triu_indices(len(ranks), 1)]))


def compute_topk_iou(map_array, mask, cfg, percentages=(5, 10, 20)):
    """
        Iou betwween binary mask of the digit and top-k pixels of xai map magnitude(abs)

        The IoU measures the extent to which the region selected by the explanation 
        overlaps with the digit’s mask:

        IoU = pixels in common / pixels present in at least one of the two regions

        Values range from 0 to 1 .
        0: no overlap;
        1: the selected region coincides exactly with the digit’s mask;
        
        intermediate values: partial overlap. For example, 0.30 means that the intersection 
        accounts for 30% of the union of the two regions.

        "Top-5%," "top-10%," and "top-20%" indicate how many pixels from 
        the XAI map are selected based on the absolute value—abs(m)—ordered 
        from most important to least important. 
        On a 28x28 grid, which contains 784 pixels, these correspond to approximately 
        40, 79, and 157 pixels, respectively.

        Example: 
        If the digit’s mask contains 100 pixels and the "top-5%" (40 pixels) 
        share 30 of them with the mask, the union contains 110 pixels, 
        and the IoU is 30 / 110 ≈ 0.27.

        In general, a higher IoU indicates that the "top-k" region is more precisely 
        localized on the digit. 
        However, the three thresholds represent different scales:

        Top-5%: a tighter focus; it may identify a highly discriminative part, 
        but might miss a large portion of the digit;

        Top-10%: an intermediate compromise;

        Top-20%: a broader coverage, which may include more of the digit’s pixels 
        but also more of the background. 
        It is not guaranteed that the IoU will increase when moving from 5% to 10% or 20%: 
        expanding the region may include both pixels belonging to the digit 
        and background pixels, meaning the ratio could either rise or fall. 
        When comparing different techniques, ensure you use the same images, 
        targets, masks, and thresholds. 
        This metric relies on the magnitude of the map; it does not distinguish 
        between evidence that supports a prediction and evidence that contradicts 
        it, nor does it measure the agreement between two techniques 
        or their fidelity to the model.

    """
    
    # importance of xai map magnitude
    importance = np.asarray(to_grid28(np.abs(np.asarray(map_array)), cfg.DENSENET_SIZE),
                            dtype=float,)
    
    # binary mask of the digit
    binary_mask = np.asarray(mask).squeeze() > 0

    if importance.ndim != 2 or binary_mask.ndim != 2:
        raise ValueError(f"Mappa e maschera devono essere 2D: "
                         f"map={importance.shape}, mask={binary_mask.shape}"
                        )

    if importance.shape != binary_mask.shape:
        raise ValueError(f"Mappa e maschera devono avere la stessa forma: "
                        f"map={importance.shape}, mask={binary_mask.shape}"
                        )

    if not np.isfinite(importance).all():
        raise ValueError("La mappa contiene NaN o valori infiniti")

    flat_importance = importance.ravel()
    order = np.argsort(-flat_importance, kind="stable")
    n_pixels = flat_importance.size

    iou_values = {}

    # iter for 5,10,20
    for percentage in percentages:
        if not 0 < percentage <= 100:
            raise ValueError(f"Percentuale top-k non valida: {percentage}")

        k = max(1, int(np.ceil(percentage * n_pixels / 100)))
        top_mask = np.zeros(n_pixels, dtype=bool)
        top_mask[order[:k]] = True
        top_mask = top_mask.reshape(importance.shape)

        intersection = np.logical_and(top_mask, binary_mask).sum()
        union = np.logical_or(top_mask, binary_mask).sum()

        key = f"iou_top_{percentage:02d}"
        iou_values[key] = float(intersection / union) if union else None

    return iou_values

@torch.no_grad()
def deletion_curve_for_faithfulness(model, 
                                    input_img, 
                                    target, 
                                    importance, 
                                    fractions, 
                                    baseline ):
    """
       Its goal is to verify whether removing the most important pixels 
       decreases the probability of the explained class.

        So we get the Probability of the target class while the most important pixels
        are replaced with black. 
        Faithful map -> probability drops fast.

        Deletion flow
        1. Original image
   
        The CNN recognizes the digit and assigns a probability to the target class.
        2. Ranking of pixels
        Rank the pixels from most important to least important according to the XAI map.
        
        3. Progressive deletion
        Replace an increasing percentage of the important pixels with a baseline value.
        
        4. New prediction
        Recalculate the probability for the target class.
        
        5. Curve construction
        6. Record the probability obtained for each deletion percentage.

        It requires a baseline with a shape compatible with (1, 3, k), 
        because it replaces selected pixels via:
        x.view(1, 3, -1)[:, :, order[:k]] = baseline KO

        A faithful map should lead to a more rapid decrease in probability 
        compared to random selection.

    """
    # It recover high and width of the image
    h, w = input_img.shape[-2:]

    # Bring the importance map to the same resolution as the image.
    # The added dimensions [None, None] are used to obtain 
    # the shape required by interpolate [1,1,H,W]
    imp = F.interpolate(torch.as_tensor(np.asarray(importance), dtype=torch.float32)[None, None],
                        size=(h, w), mode="bilinear", 
                        align_corners=False)[0, 0]

    # pixel order
    order = imp.flatten().argsort(descending=True).to(input_img.device)
    probs = []

    # Here we transform the map into a vector and sort the indices 
    # from the most important pixel to the least important.
    for frac in fractions:
        # For each percentage, we create a copy of the original image 
        # and replace the selected pixels.
        x = input_img.clone()
        k = int(round(frac * order.numel()))
        if k > 0:
            # replace selected pixel
            # x.view(1, 3, -1)[:, :, order[:k]] = baseline
            # each selected pixel is replaced with the corresponding pixel 
            # from the blurred baseline.
            x_flat = x.reshape(1, 3, -1)
            baseline_flat = baseline.to(input_img.device).reshape(1, 3, -1)
            x_flat[:, :, order[:k]] = baseline_flat[:, :, order[:k]]

        # Calculate the probability of the target class after deletion.
        # The result is a list of probabilities, one for each fraction.
        # probs.append(float(F.softmax(model(x), dim=1)[0, target]))
        probs.append(float(F.softmax(model(x_flat), dim=1)[0, target]))
    return probs



@torch.no_grad()
def deletion_curve_for_faithfulness_2( score_fn,
                                        input_img,
                                        importance,
                                        fractions,
                                        baseline,
                                    ):
    """
    score_fn(x) return the target prob for input x.
    input_img and baseline has shape [1, C, H, W].
    importance is a 2D map.
    """
    if input_img.ndim != 4 or input_img.shape[0] != 1:
        raise ValueError("input_img deve avere forma [1, C, H, W]")

    if baseline.shape != input_img.shape:
        raise ValueError(
            f"baseline e input_img devono avere la stessa forma: "
            f"{baseline.shape} != {input_img.shape}"
        )

    h, w = input_img.shape[-2:]

    imp = torch.as_tensor(importance, dtype=torch.float32, device=input_img.device).squeeze()

    if imp.ndim != 2:
        raise ValueError(f"importance deve essere 2D, ricevuta shape {tuple(imp.shape)}")

    imp = F.interpolate(imp[None, None],
                        size=(h, w),
                        mode="bilinear",
                        align_corners=False,
                    )[0, 0]
    
    # the highest importabce values represent teh pixel to be removed first.
    order = imp.flatten().argsort(descending=True)
    baseline = baseline.to(device=input_img.device, dtype=input_img.dtype)

    probs = []
    for frac in fractions:
        if not 0 <= frac <= 1:
            raise ValueError(f"Frazione di deletion non valida: {frac}")

        # x that has a shape [1, C, H, W], not x_flat.
        #probs.append(float(score_fn(x)))
        x = input_img.clone()
        # from input img t0 CxHxW
        x_flat = x.reshape(1, x.shape[1], -1)
        baseline_flat = baseline.reshape(1, baseline.shape[1], -1)

        k = int(round(frac * order.numel()))
        if k > 0:
            # the k most important pixels 
            # are replaced with the baseline. 
            # Interpolation performed prior to ranking brings the map 
            # to the image's resolution; the ranking is therefore based on 
            # the pixels actually provided to the model.
            selected = order[:k]
            x_flat[:, :, selected] = baseline_flat[:, :, selected]

         # x has to have a shape [1, C, H, W]
        x_for_model = x_flat.reshape_as(input_img)
        probs.append(float(score_fn(x_for_model)))

    return probs


def deletion_metrics_from_maps(score_fn,
                                input_img,
                                maps_for_target,
                                fractions,
                                baseline,
                                rng,
                            ):
    """
    maps_for_target:
      CNN -> {name_tecnh: res}, res has .map and .signed
      LR  -> {"lr_local_map": matrix_numpy}
    """
    fractions = np.asarray(fractions, dtype=float)

    if fractions.ndim != 1 or len(fractions) < 2:
        raise ValueError("Servono almeno due frazioni per calcolare l'AUC")
    if np.any(np.diff(fractions) < 0):
        raise ValueError("Le frazioni devono essere in ordine crescente")

    h, w = input_img.shape[-2:]
    random_map = rng.random((h, w))

    random_curve = deletion_curve_for_faithfulness_2(score_fn, 
                                                     input_img, 
                                                     random_map, 
                                                     fractions, 
                                                     baseline
                                                    )
    
    random_auc = float(np.trapz(random_curve, x=fractions))

    metrics = {}
    for name, item in maps_for_target.items():
        if hasattr(item, "map"):       # result explainer CNN
            m = np.asarray(item.map)
            signed = bool(item.signed)
        else:                          # maps LR
            m = np.asarray(item)
            signed = True

        # order select evidece for target.
        # If there isn't signed , use the maps magnitudine .
        
        # All techniques have signed=True, except for Grad-CAM, which has signed=False.
        
        # Given this convention, the ranking process works as follows:
        # For techniques with signed=True: pixels with positive contributions—those 
        # interpreted as evidence in favor of the target class—are removed first 
        # (np.maximum(m, 0)). 
        # if no such pixels exist the absolute values (abs(m)) are used instead.
        #  
        # Fir Grad-Cam width-signed=False: the map values are sorted directly
        # in descending order. Since Grad-CAM is non-negative—as per our implementation
        # the highest activations are removed first.
        # The code is therefore consistent with the objective of evaluating how much 
        # the removal of evidence supporting the target class reduces the class probability. 
        # For signed maps, the resulting curve does not measure the effect of removing 
        # negative contributions; this is a deliberate choice in how the test is interpreted, 
        # not an error.
        importance = np.maximum(m, 0) if signed else m
        if not np.any(importance > 0):
            importance = np.abs(m)

        curve = deletion_curve_for_faithfulness_2(score_fn, 
                                                  input_img, 
                                                  importance, 
                                                  fractions, 
                                                  baseline
                                                )
        auc = float(np.trapz(curve, x=fractions))

        metrics[name] = {"del_auc": auc,
                        "del_gain": random_auc - auc,
                        "del_curve": curve,
                        }

    meta = { "del_auc_random": random_auc,
                "del_curve_random": random_curve,
                "fractions": fractions.tolist(),
            }
    return metrics, meta
    

def compare_spatial_maps(map_a, map_b, top_fraction=0.10, mask=None):
    """
        This function accepts xai map and compare what i wish
        for example spearman vs iou. 
        
        Performs checks for non-finite values and constant maps,
        since Spearman’s rank correlation is undefined for constant maps, 
        which can cause SciPy to return NaN.
        
        Note: If many cells have zero importance, 
        ties may occur within the top-k set; in such cases, the selection 
        made by argpartition among equal values can 
        make the IoU sensitive to these ties.

    """
    a = np.asarray(map_a, dtype=float).squeeze()
    b = np.asarray(map_b, dtype=float).squeeze()

    if a.shape != b.shape:
        raise ValueError(f"Mappe con shape diverse: {a.shape} != {b.shape}")
    if a.ndim != 2:
        raise ValueError(f"Le mappe devono essere 2D, ricevuta shape {a.shape}")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Le mappe contengono valori NaN o infiniti")
    if not 0 < top_fraction <= 1:
        raise ValueError("top_fraction deve essere nell'intervallo (0, 1]")

    a_abs = np.abs(a).ravel()
    b_abs = np.abs(b).ravel()

    if np.ptp(a_abs) == 0 or np.ptp(b_abs) == 0:
        rho = float("nan")
    else:
        rho = float(spearmanr(a_abs, b_abs).statistic)

    k = max(1, math.ceil(top_fraction * a_abs.size))
    top_a = set(np.argpartition(a_abs, -k)[-k:])
    top_b = set(np.argpartition(b_abs, -k)[-k:])

    union = top_a | top_b
    iou_top = len(top_a & top_b) / len(union) if union else 0.0

    # return { "spearman_abs": rho,
    #          "iou_top": float(iou_top),
    #          "top_fraction": top_fraction,
    #        }
    out = {"spearman_abs": rho, 
           "iou_top": float(iou_top), 
           "top_fraction": top_fraction,
           "spearman_in_mask": None,
           "n_mask_pixels": None,
           "iou_top_in_mask": None
           }
    
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != a.shape:
            raise ValueError(f"Maschera {mask.shape} diversa dalle mappe {a.shape}")
        ai, bi = a_abs.reshape(a.shape)[mask], b_abs.reshape(a.shape)[mask]
        out["spearman_in_mask"] = (float("nan") if np.ptp(ai) == 0 or np.ptp(bi) == 0
                                                else float(spearmanr(ai, bi).statistic))
        
        out["n_mask_pixels"] = int(mask.sum())
        # IoU of the top-k computed INSIDE the mask (same fraction of the mask pixels)
        k_in = max(1, math.ceil(top_fraction * ai.size))
        ta = set(np.argpartition(ai, -k_in)[-k_in:])
        tb = set(np.argpartition(bi, -k_in)[-k_in:])
        out["iou_top_in_mask"] = len(ta & tb) / len(ta | tb)
    
    return out
    

def _stats(prefix, col):
    """
        return dict with statistic value and add prefix to the key
    """
    return {f"{prefix}_mean": (col, "mean"),
            f"{prefix}_median": (col, "median"),
            f"{prefix}_std": (col, "std"),
            f"{prefix}_q05": (col, lambda x: x.quantile(0.05)),
            f"{prefix}_q25": (col, lambda x: x.quantile(0.25)),
            f"{prefix}_q75": (col, lambda x: x.quantile(0.75)),
            f"{prefix}_q95": (col, lambda x: x.quantile(0.95))}

def summarize_cnn_lr_comparisons(df_metrics, save_path=None):
    """
        For each pair—calculated separately for pred_cnn and true
        this function computes the mean, median, standard deviation, 
        and the 25/75 and 5/95 interquartile ranges for both the Spearman 
        correlation and the IoU. 
        This makes it possible to verify whether the trends 
        observed in individual examples within the input file are indeed 
        present across the entire sample. 
        
        Interpretation of metrics:
        - Mean and median: the average level of agreement between the maps.
        - Standard deviation: the degree of variation in agreement between the images.
        - IQR (Interquartile Range): the dispersion of the middle 50% of the results.
        - 5th–95th percentile range: the extent of variability within the middle 90% of the results.
        
        The median is particularly useful if there are any images with a correlation 
        that differs significantly from the others, as it is less affected by extreme values.
    """
    df = df_metrics.copy()
    cols = {"spearman": "spearman_abs", "iou": "iou_top",
            "spearman_in_mask": "spearman_in_mask", "iou_in_mask": "iou_top_in_mask"}
    
    aggs = {"n": ("spearman_abs", "count")}
    present = []
    for prefix, col in cols.items():
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")   # None -> NaN
            if df[col].notna().any():
                aggs.update(_stats(prefix, col))
                present.append(prefix)
    if "n_mask_pixels" in df.columns:
        df["n_mask_pixels"] = pd.to_numeric(df["n_mask_pixels"], errors="coerce")
        aggs["n_mask_pixels_mean"] = ("n_mask_pixels", "mean")

    summary = df.groupby(["target", "pair"], observed=True).agg(**aggs).reset_index()
    for p in present:
        summary[f"{p}_IQR"] = summary[f"{p}_q75"] - summary[f"{p}_q25"]
        
    if save_path is not None:
        summary.to_csv(save_path, index=False)
    return summary
    
def summarize_xai_comparisons(df_metrics,save_path=None):
    """
        For each pair—calculated separately for pred_cnn and true
        this function computes the mean, median, standard deviation, 
        and the 25/75 and 5/95 interquartile ranges for both the Spearman 
        correlation and the IoU. 
        This makes it possible to verify whether the trends 
        observed in individual examples within the input file are indeed 
        present across the entire sample. 
        
        Interpretation of metrics:
        - Mean and median: the average level of agreement between the maps.
        - Standard deviation: the degree of variation in agreement between the images.
        - IQR (Interquartile Range): the dispersion of the middle 50% of the results.
        - 5th–95th percentile range: the extent of variability within the middle 90% of the results.
        
        The median is particularly useful if there are any images with a correlation 
        that differs significantly from the others, as it is less affected by extreme values.
    """
    grouped = df_metrics.groupby( ["target", "pair"],
                                  observed=True
                              )

    summary = grouped.agg( n=("spearman_abs", "count"),
                              # Spearman
                              spearman_mean=("spearman_abs", "mean"),
                              spearman_median=("spearman_abs", "median"),
                              spearman_std=("spearman_abs", "std"),
                              spearman_q05=("spearman_abs", lambda x: x.quantile(0.05)),
                              spearman_q25=("spearman_abs", lambda x: x.quantile(0.25)),
                              spearman_q75=("spearman_abs", lambda x: x.quantile(0.75)),
                              spearman_q95=("spearman_abs", lambda x: x.quantile(0.95)),
                              # IoU
                              iou_mean=("iou_top", "mean"),
                              iou_median=("iou_top", "median"),
                              iou_std=("iou_top", "std"),
                              iou_q05=("iou_top", lambda x: x.quantile(0.05)),
                              iou_q25=("iou_top", lambda x: x.quantile(0.25)),
                              iou_q75=("iou_top", lambda x: x.quantile(0.75)),
                              iou_q95=("iou_top", lambda x: x.quantile(0.95)),
                          ).reset_index()

    # Width of the intervals
    summary["spearman_IQR"] = ( summary["spearman_q75"] - summary["spearman_q25"])
    summary["iou_IQR"] = (summary["iou_q75"] - summary["iou_q25"])

    print(summary.to_string(index=False))

    if save_path is not None:
        summary.to_csv(save_path,index=False)

    return summary
      
@contextmanager
def temp_seed(cfg, seed):
    """
        Only for stability check with repeat explain
        for Shap and Lime
    """
    old = cfg.SEED
    object.__setattr__(cfg, "SEED", seed)     # also ok for a frozen dataclass
    try:
        yield
    finally:
        # recover old seed for reproducibility
        object.__setattr__(cfg, "SEED", old)




def spearman_any_shape(a, b):
    """
        Spearman between two maps of any shape (ravel + average rank on ties)
    """
    ra, rb = rankdata(np.ravel(a)), rankdata(np.ravel(b))
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])
    
def compute_stability_cnn(cfg, 
                                techniques, 
                                rows, 
                                device,
                                alt_seed=None, 
                                tech_names=("lime", "shap")):
    """
        For EVERY row: explain again with a DIFFERENT seed and compare with the
        stored map (computed with cfg.SEED).
        rel_diff = max|a-b| / max|a|      rho = Spearman between the two maps
        This functions runs only for pred_cnn to improve performance
    """
    alt_seed = cfg.SEED + 1 if alt_seed is None else alt_seed
    thr = cfg.LIME_SHAP_MAX_REL_DIFF  
    # (target, tech) -> list of dict        
    acc = {}                                  

    for row in rows:
        x = row["input_img"].to(device)
        for tname, tcls in row["targets_cnn"].items():
            if tname != "pred_cnn":
                continue
        
            for tech in tech_names:
                ref = row["maps_cnn"][tname].get(tech)
                if tech not in techniques or ref is None:
                    continue
                a = np.asarray(ref.map)
                with temp_seed(cfg, alt_seed):
                    b = np.asarray(techniques[tech].explain(x, tcls).map)
                if a.shape != b.shape:
                    raise ValueError(f"Map shape mismatch: {tech}, {tname}")

                rel = float(np.abs(b - a).max() / max(np.abs(a).max(), 1e-12))
                # acc.setdefault((tname, tech), []).append({"index": row["index"], "rel_diff": rel,
                #                                          "spearman": spearmanr(a, b), "ok": bool(rel <= thr)})
                acc.setdefault((tname, tech), []).append({"index": row["index"], "rel_diff": rel,
                                                          "spearman": spearman_any_shape(a, b), "ok": bool(rel <= thr)})

    stability_cnn = {}
    for (tname, tech), items in acc.items():
        rel = np.array([i["rel_diff"] for i in items])
        rho = np.array([i["spearman"] for i in items], dtype=float)
        stability_cnn.setdefault(tname, {})[tech] = { "alt_seed": alt_seed, "threshold_rel": thr,
                                                      "n": len(items), 
                                                      "n_ok": int(sum(i["ok"] for i in items)),
                                                      "all_ok": all(i["ok"] for i in items),
                                                      "mean_rel_diff": float(rel.mean()),
                                                      "median_rel_diff": float(np.median(rel)),
                                                      "max_rel_diff": float(rel.max()),
                                                      "mean_spearman": float(np.nanmean(rho)),
                                                      "for_image": items}
    return stability_cnn






