"""
     This module implement run function with Xai code
"""
import os
os.environ["TQDM_DISABLE"] = "1"

from pathlib import Path
import json
import time
import copy
import pandas as pd
import torch
import torch.nn.functional as F

import numpy as np
from matplotlib.figure import Figure
from IPython.display import Image, display
from xai.outputs_xai import plot_maps_grid , plot_deletion_curves ,plot_maps_grid_dinamic
from xai.outputs_xai import format_json_xai_rows , inspect_digit_masks
from xai.outputs_xai import format_json_xai_maps_rows
from outputs import to_python , to_json_value , normalize_json_records

from config import CONFIG
# from constants import IMAGENET_MEAN_TRANSFORM , IMAGENET_STD_TRANSFORM
from constants import TITLES, GROUPS_RESULT_OK_KO

from utility import digit_mask , img28
from utility import make_blurred_baseline , black_baseline


from xai import GradCamCaptum , build_techniques
from xai.shap_explainer import make_background

from xai.explain import explain_target , explain_target_1 , explain_target_2 , explain_shap_vs_ig
from xai.metrics_xai import to_valid_float , compute_lr_metrics , signed_diags
from xai.metrics_xai import spearman_agreement_matrix , compute_topk_iou
from xai.metrics_xai import compute_stability_cnn

# from scipy.ndimage import distance_transform_edt
# install with pip
# from skimage.morphology import skeletonize

def run_generate_group_xai(cfg, logger, model, device, techniques, lr, ctx, group, list_images):
    """
        The general objective of the code is to compare XAI explanations produced 
        by different techniques, by examining two aspects:
        1. Where are the explanations focused? Do the maps actually highlight 
        the region occupied by the digit?

        2. How faithful(fedele) are they to the model? 
        If I remove the pixels deemed important, does the probability 
        of the explained class decrease?

        The results are maps, metrics, and quantitative results for each image.

        XAI on one group (quadrant): maps for PRED class (and TRUE class if CNN is wrong).
        This is a function designed for individual groups,
        with a loop that iterates through the four quadrants. 
        For each image, it provides an explanation 
        for the predicted class—including the true class 
        if the CNN’s prediction is incorrect—and then calculates quantitative metrics, 
        saving them in both JSON and CSV formats.


    """
    t0 = time.time()
    out_path = ctx["out_path"]
    dataset = ctx["dataloader_cnn"].dataset
    idx_to_pos = dataset.idx_dataset_position()
    X_data, y_data, y_pred_lr = ctx["X_data"], ctx["y_data"], ctx["y_pred_lr"]

    names_tech = list(techniques)
    # fractions: percentages of pixels to be removed during the deletion test.
    fractions = cfg.DELETION_FRACTIONS
    
    ig_max = cfg.IG_MAX_COMPLETENESS_ERROR
    
    # baseline: the value that will replace the removed pixels.
    baseline = black_baseline(device)

    # a random number generator with a fixed seed.
    rng = np.random.default_rng(cfg.SEED)
    model.eval()

    rows, first_input = [], None
    for id_class in sorted(list_images):
        for item in list_images[id_class]:
            original_idx = item["id_dataset"]
            if original_idx not in idx_to_pos:
                raise KeyError(f"id_dataset {original_idx} not in this split")
            position = idx_to_pos[original_idx]

            # get X and y for the current image
            input_image, input_label, idx = dataset[position]
            assert idx == original_idx

            # check the target class on record selected
            assert int(input_label) == int(y_data[position])

            # add the batch dimension to the image
            # from (3,H,W) to (1,3,H,W)
            input_img = input_image.unsqueeze(0).to(device)
            
            # The CNN produces logits, 
            # which are transformed into probabilities via Softmax.
            with torch.no_grad():
                # (multiclass classification)
                probs = F.softmax(model(input_img), dim=1)[0]

            # get predicted and real class based on the max prob
            pred_cnn, true = int(probs.argmax()), int(input_label)
            pred_lr = int(y_pred_lr[position])

            if first_input is None:
                first_input = input_img

            # If the CNN is correct, we run an explanation only for the predicted class.         
            # If the CNN is incorrect, we run 2 explanations:
            # - pred_cnn: why did the CNN choose the wrong class?
            # - pred_lr: why did the LR choose the wrong class?
            # - true: which parts of the image support the correct class?
            targets_cnn = { "pred_cnn": pred_cnn }
            targets_lr = {"pred_lr": pred_lr}

            if pred_cnn != true or pred_lr != true:
                # what was missing for the right answer
                targets_cnn["true"] = true  
                targets_lr["true"] = true        

            # The next code builds a binary mask that approximately identifies 
            # the region occupied by the digit.
            # The mask contains:
            # - True: pixels belonging to the digit;
            # - False: pixels belonging to the background.
            # Dilation allows for the inclusion of a small margin around the strokes.
            # This mask will be used to verify whether the XAI maps concentrate 
            # their importance within the region actually occupied by the digit.
            mask = digit_mask(img28(position, X_data, size=cfg.IMAGE_SIZE),
                              cfg.MASK_THRESHOLD, 
                              cfg.MASK_DILATION)

            row = { "index": original_idx, 
                    "pos": position, 
                    "true": true, 
                    "pred_cnn": pred_cnn,
                    "pred_lr": pred_lr, 
                    "prob_pred": float(probs[pred_cnn]),
                    "targets_cnn": targets_cnn, 
                    "targets_lr": targets_lr, 
                    "mask_mean": mask.mean(), 
                    "maps_cnn": {}, 
                    "metrics_cnn": {}, 
                    "meta_cnn": {}, 
                    "maps_lr": {}, 
                    "metrics_lr": {},               
                    "meta_lr": {}, 
                    "lr_map": {}
                }

            # for each target in cnn_targets, 
            # it generate maps using XAI techniques applied to the CNN;
            for name, tgt in targets_cnn.items():
                # Run Explanations for all techniques on current image
                # alwais passing pred on targets
                # only for error passing true on targets
                # We get as results:
                # maps	Maps generated by XAI techniques
                # metrics	Quantitative metrics for faithfulness and localization
                # meta	Additional information, such as agreement and random baseline
                maps_cnn, metrics_cnn, meta_cnn = explain_target(model, 
                                                     techniques, 
                                                     input_img, 
                                                     tgt,
                                                     mask, 
                                                     fractions, 
                                                     baseline, 
                                                     rng, 
                                                     cfg)

            # for each target in lr_targets, 
            # it generate an LR map using lr.local_map(...).
            for name, tgt in targets_lr.items():
                # Run Explanations for all techniques on current image
                # alwais passing pred on targets
                # only for error passing true on targets
                # We get as results:
                # maps	Maps generated by XAI techniques
                # metrics	Quantitative metrics for faithfulness and localization
                # meta	Additional information, such as agreement and random baseline
                maps_lr, metrics_lr, meta_lr = explain_target(lr, 
                                                        techniques, 
                                                        input_img, 
                                                        tgt,
                                                        mask, 
                                                        fractions, 
                                                        baseline, 
                                                        rng, 
                                                        cfg)
                                
            # For instance, if the CNN predicts 5 and the LR predicts 8, 
            # you would obtain CNN maps for 5 and 2, and LR maps for 8 and 2. 
            # You do not calculate a CNN map for 8—that would constitute 
            # an additional analysis of the CNN for a target it did not predict, 
            # rather than an explanation of its actual decision.

            plot_deletion_curves(metrics_cnn, 
                                     meta_cnn, 
                                     fractions, 
                                     out_path / f"deletion_curves_{name}_cnn.png",
                                     logger  )

            row["maps_cnn"][name] = maps_cnn
            row["metrics_cnn"][name] = metrics_cnn
            row["meta_cnn"][name] = meta_cnn

            row["maps_lr"][name] = maps_lr
            row["metrics_lr"][name] = metrics_lr
            row["meta_lr"][name] = meta_lr
            # Also generate the map of the Logistic Regression coefficients 
            # for the same target.
            # This allows us to compare the explanations provided by the CNN 
            # with the linear representation of the LR.
            row["lr_map"][name] = lr.local_map(X_data[position], tgt)

            # completeness_error ony for cnn: This is a specific check for Integrated Gradients, 
            # not a general metric applicable to all maps. 
            # It verifies how closely the sum of the attributions approaches the difference 
            # between the model’s output for the image and its output for the chosen baseline. 
            # It does not measure 
            # how “correct” the map is, nor the extent to which it aligns with LR.
            ig = row["maps_cnn"]["pred_cnn"].get("integrated_gradients")
            if ig is not None:
                row["ig_error"] = to_valid_float(ig.meta["completeness_error"])
                row["ig_unreliable"] = bool(ig.meta["completeness_error"] > ig_max)
            rows.append(row)
            logger.debug("[%s] idx %d pos %d true %d CNN %d LR %d",
                        group, original_idx, position, true, pred_cnn,pred_lr)

    # Lime Shap stability of Explanation
    # stochastic techniques: same image explained twice
    # Check whether LIME and SHAP produce the same explanation 
    # when run twice on the same image.
    stability_cnn = {} 
    for name in ("lime", "shap"):
        if name in techniques:
            again = techniques[name].explain(first_input, rows[0]["pred_cnn"]).map
            diff = float(np.abs(again - rows[0]["maps_cnn"]["pred_cnn"][name].map).max())
            # Of the difference is less than RELU_MAX_REF_DIFF, 
            # the check is considered passed.
            stability_cnn[name] = {"max_abs_diff": diff, "ok": bool(diff <= cfg.RELU_MAX_REF_DIFF)}

    #  generates map visualizations;
    label = GROUPS_RESULT_OK_KO[group]
    plot_maps_grid(rows, "pred_cnn", names_tech, cfg, X_data,
                   f"XAI validation [{label}] - explained: CNN PREDICTED class",
                   out_path / f"maps_grid_{group}_pred_cnn.png", logger)

    plot_maps_grid(rows, "pred_lr", names_tech, cfg, X_data,
                       f"XAI validation [{label}] - explained: LR PREDICTED class",
                       out_path / f"maps_grid_{group}_pred_lr.png", logger)
    
    plot_maps_grid(rows, "true", names_tech, cfg, X_data,
                   f"XAI validation [{label}] - explained: CNN wrong TRUE class ",
                   out_path / f"maps_grid_{group}_true.png", logger)

    summary_cnn,summary_lr, records = {},{}, []
    for name in names_tech:
        # calculates metric averages;
        vals_cnn = [r["metrics_cnn"]["pred_cnn"][name] for r in rows]
        vals_lr = [r["metrics_lr"]["pred_lr"][name] for r in rows]
        # summary and records (csv)
        summary_cnn[name] = {k: to_valid_float(np.mean([v[k] for v in vals_cnn]))
                      for k in ("mask_share", "focus_ratio", "del_gain")}
        summary_lr[name] = {k: to_valid_float(np.mean([v[k] for v in vals_lr]))
                              for k in ("mask_share", "focus_ratio", "del_gain")}
    
    # creates records for the CSV;
    for r in rows:
        for name_pred_true, tgt in r["targets_cnn"].items():
            for name in names_tech:
                m = r["metrics_cnn"][name_pred_true][name]
                records.append({"group": group, 
                                "index": r["index"], 
                                "true": r["true"],
                                "pred_cnn": r["pred_cnn"], 
                                "pred_lr": r["pred_lr"],
                                "mask_mean": r["mask_mean"],
                                "target": name_pred_true, 
                                "target_class": tgt, 
                                "technique": name,
                                "mask_share": m["mask_share"], 
                                "mask_frac": m["mask_frac"],
                                "focus_ratio": m["focus_ratio"], 
                                "del_auc": m["del_auc"],
                                "del_gain": m["del_gain"],
                                "agreement": r["meta"][name_pred_true]["agreement_spearman"]})
        
        for name_pred_true, tgt in r["targets_lr"].items():
            for name in names_tech:
                m = r["metrics_lr"][name_pred_true][name]
                records.append({"group": group, 
                                "index": r["index"], 
                                "true": r["true"],
                                "pred_cnn": r["pred_cnn"], 
                                "pred_lr": r["pred_lr"],
                                "mask_mean": r["mask_mean"],
                                "target": name_pred_true, 
                                "target_class": tgt, 
                                "technique": name,
                                "mask_share": m["mask_share"], 
                                "mask_frac": m["mask_frac"],
                                "focus_ratio": m["focus_ratio"], 
                                "del_auc": m["del_auc"],
                                "del_gain": m["del_gain"],
                                "agreement": r["meta"][name_pred_true]["agreement_spearman"]})
        

    
    # saves the results in JSON format.
    # The final structure contains information 
    # for each image, target, and XAI technique.
    results = { "group": group, 
               "label": label,
                "model": {k: ctx["info"].get(k) for k in ("action", "reason", "device")},
                "n_images": len(rows),
                "n_cnn_wrong": sum(r["pred_cnn"] != r["true"] for r in rows),
                "stability_cnn": stability_cnn,
                "summary_pred_target_cnn": summary_cnn,
                "n_cnn_wrong": sum(r["pred_cnn"] != r["true"] for r in rows),
                "n_lr_wrong": sum(r["pred_lr"] != r["true"] for r in rows),
                "summary_pred_target_lr": summary_lr,
                "images": [{"index": r["index"], 
                            "true": r["true"], 
                            "pred_cnn": r["pred_cnn"],
                            "pred_lr": r["pred_lr"], 
                            "prob_pred": r["prob_pred"],
                            "ig_completeness_error": r.get("ig_error"),
                            "ig_unreliable": r.get("ig_unreliable"),
                            "metrics_cnn": r["metrics_cnn"], 
                            "meta_cnn": r["meta_cnn"],
                            "metrics_lr": r["metrics_lr"], 
                            "meta_lr": r["meta_lr"] 
                            } for r in rows],
                            "total_seconds": time.time() - t0
                        }
    
    (out_path / f"stage2_results_{group}.json").write_text(json.dumps(results, 
                                                                      # indent=2, 
                                                                      default=str))
    return results, records


def pre_generate_group_xai_rand (cfg, ctx ):
    """
        analysis before run_generate_xai
    """
    # out_path = ctx["out_path"]
    # dataset = ctx["dataloader_cnn"].dataset
    # idx_to_pos = dataset.idx_dataset_position()
    X_data, y_data, = ctx["X_data"], ctx["y_data"]
    # names_tech = list(techniques)
     
    rng = np.random.default_rng(42)
    positions = []
    
    for digit in range(10):
        candidates = np.flatnonzero(np.asarray(y_data) == digit)
        chosen = rng.choice(candidates, size=min(3, len(candidates)), replace=False)
        positions.extend(chosen.tolist())
    
    inspect_digit_masks(positions, X_data, cfg)

def run_generate_group_xai_1(cfg, 
                            logger, 
                            model, 
                            device, 
                            techniques, 
                            lr, 
                            ctx, 
                            group, 
                            list_images,
                            pdf_report=None ):
    """
        The general objective of the code is to compare XAI explanations produced 
        by different techniques, by examining two aspects:
        1. Where are the explanations focused? Do the maps actually highlight 
        the region occupied by the digit?

        2. How faithful(fedele) are they to the model? 
        If I remove the pixels deemed important, does the probability 
        of the explained class decrease?

        The results are maps, metrics, and quantitative results for each image.

        XAI on one group (quadrant): maps for PRED class (and TRUE class if CNN is wrong).
        This is a function designed for individual groups,
        with a loop that iterates through the four quadrants. 
        For each image, it provides an explanation 
        for the predicted class—including the true class 
        if the CNN’s prediction is incorrect—and then calculates quantitative metrics, 
        saving them in both JSON and CSV formats.
    """
    from tqdm.auto import tqdm
    t0 = time.time()
    out_path = ctx["out_path"]
    dataset = ctx["dataloader_cnn"].dataset
    idx_to_pos = dataset.idx_dataset_position()
    X_data, y_data, y_pred_lr = ctx["X_data"], ctx["y_data"], ctx["y_pred_lr"]
    
    names_tech = list(techniques)
    ig_max = cfg.IG_MAX_COMPLETENESS_ERROR
    
    model.eval()

    rows, first_input = [], None
    
    for id_class in sorted(list_images):
        for item in list_images[id_class]:
            # This different values are really important and basic for all xai project
            # org_idc is the sample ID 
            # positionis its position in the dataset
            org_idx = item["id_dataset"]
            if org_idx not in idx_to_pos:
                raise KeyError(f"id_dataset {org_idx} not in this split")
            position = idx_to_pos[org_idx]
            
            # get X and y for the current image
            input_image, input_label, idx = dataset[position]
            assert idx == org_idx

            # check the target class on record selected
            assert int(input_label) == int(y_data[position])

            # add the batch dimension to the image
            # from (3,H,W) to (1,3,H,W)
            input_img = input_image.unsqueeze(0).to(device)
            
            # The CNN produces logits, 
            # which are transformed into probabilities via Softmax.
            # (multiclass classification)
            with torch.no_grad():
                probs = F.softmax(model(input_img), dim=1)[0]

            # get predicted and real class based on the max prob
            pred_cnn, true = int(probs.argmax()), int(input_label)
            pred_lr = int(y_pred_lr[position])

            if first_input is None:
                first_input = input_img

            # If the CNN is correct, we run an explanation only for the predicted class.         
            # If the CNN is incorrect, we run 2 explanations:
            # - pred_cnn: why did the CNN choose the wrong class?
            # - pred_lr: why did the LR choose the wrong class?
            # - true: which parts of the image support the correct class?
            targets_cnn = { "pred_cnn": pred_cnn }
            targets_lr = {"pred_lr": pred_lr}

            if pred_cnn != true:
                # what was missing for the right answer
                targets_cnn["true"] = true    
            if pred_lr != true:
                # what was missing for the right answer
                targets_lr["true"] = true               

            # The next code builds a binary mask that approximately identifies 
            # the region occupied by the digit.
            # The mask contains:
            # - True: pixels belonging to the digit;
            # - False: pixels belonging to the background.
            # Dilation allows for the inclusion of a small margin around the strokes.
            # This mask will be used to verify whether the XAI maps concentrate 
            # their importance within the region actually occupied by the digit.
            mask = digit_mask(img28(position, X_data, size=cfg.IMAGE_SIZE),
                              cfg.MASK_THRESHOLD, 
                              cfg.MASK_DILATION)

            row = { "index": org_idx, 
                    "pos": position, 
                    "input_img": input_img.cpu(),
                    "true": true, 
                    "pred_cnn": pred_cnn,
                    "pred_lr": pred_lr, 
                    "prob_pred": float(probs[pred_cnn]),
                    "targets_cnn": targets_cnn, 
                    "targets_lr": targets_lr, 
                    "mask_mean": mask.mean(), 
                    "mask_dilation": cfg.MASK_DILATION, 
                    "mask_threshold": cfg.MASK_THRESHOLD, 
                    "maps_cnn": {}, 
                    "metrics_cnn": {}, 
                    "ig_error_pred": None,
                    "ig_unreliable_pred": None,
                    "ig_error_true": None,
                    "ig_unreliable_true": None,
                    "meta_cnn": {}, 
                    "maps_lr": {}, 
                    "metrics_lr": {},  
                    "meta_lr": {},             
                    "signed_diags": {"cnn": {}, "lr": {} }
                }

            # for each target in cnn_targets, 
            # it generate maps using XAI techniques applied to the CNN;
            for target_name, target_class in targets_cnn.items():
                # Run Explanations for all techniques on current image
                # alwais passing pred on targets
                # only for error passing true on targets
                # We get as results:
                # maps	Maps generated by XAI techniques
                # metrics	Quantitative metrics for faithfulness and localization
                # meta	Additional information, such as agreement and random baseline
                # generate maps explainer apply to CNN,
                maps_cnn, metrics_cnn, meta_cnn = explain_target_1(techniques, 
                                                                   input_img, 
                                                                   target_class, 
                                                                   mask, 
                                                                   cfg)
                
                # For instance, if the CNN predicts 5 and the LR predicts 8, 
                # you would obtain CNN maps for 5 and 2, and LR maps for 8 and 2. 
                # You do not calculate a CNN map for 8—that would constitute 
                # an additional analysis of the CNN for a target it did not predict, 
                # rather than an explanation of its actual decision.
                row["maps_cnn"][target_name] = maps_cnn
                row["metrics_cnn"][target_name] = metrics_cnn
                row["meta_cnn"][target_name] = meta_cnn
                row["signed_diags"]["cnn"][target_name] = {technique_name: signed_diags(res.map)
                                                           for technique_name, res in maps_cnn.items()
                                                           }

                # START SPEARMAN
                agreement = spearman_agreement_matrix(maps_cnn, cfg)
                
                # setup row["meta_cnn"][target_name] and return reference.
                # dicts are mutablle object passed by refernce
                target_meta = row["meta_cnn"].setdefault(target_name, {})
                # add the next key to row["meta_cnn"][target_name]
                target_meta["agreement_spearman_matrix"] = { "techniques": agreement["techniques"],
                                                            "matrix": agreement["matrix"],
                                                            }
                target_meta["agreement_spearman"] = agreement["mean_off_diagonal"]
                # END SPEARMAN
                
                # START TOPK IOU
                for tech_name, res in maps_cnn.items():
                    metrics_cnn[tech_name].update(compute_topk_iou(res.map, mask, cfg))
                # END TOPK IOU
                
            # for each target in lr_targets, 
            # it generate an LR map using lr.local_map(...).
            for target_name, target_class in targets_lr.items():
                maps_lr = lr.local_map(X_data[position], target_class)
                # Also generate the map of the Logistic Regression coefficients 
                # for the same target.
                # This allows us to compare the explanations provided by the CNN 
                # with the linear representation of the LR.
                row["maps_lr"][target_name] = maps_lr
                row["signed_diags"]["lr"][target_name] = {"lr_local_map": signed_diags(maps_lr)}
                
                # row["metrics_lr"][target_name] = compute_lr_metrics(maps_lr, mask)
                lr_metrics = compute_lr_metrics(maps_lr, mask)
                lr_metrics.update(compute_topk_iou(maps_lr, mask, cfg))
                row["metrics_lr"][target_name] = lr_metrics


            # completeness_error only for cnn and Integrated Gradients: 
            # not a general metric applicable to all maps. 
            # It verifies how closely the sum of the attributions approaches the difference 
            # between the model’s output for the image and its output for the chosen baseline. 
            # It does not measure 
            # how “correct” the map is, nor the extent 
            # to which it aligns with LR.
            ig_pred = row["maps_cnn"]["pred_cnn"].get("integrated_gradients")
            if ig_pred is not None:
                err = ig_pred.meta.get("completeness_error")
                err_value = to_valid_float(err)
                if err_value is not None:
                    row["ig_error_pred"] = err_value
                    row["ig_unreliable_pred"] = bool(err_value > ig_max)
                    row["residual_abs_pred"] = to_valid_float(ig_pred.meta.get("residual_abs"))
                    row["delta_pred"] = to_valid_float(ig_pred.meta.get("f_x_minus_f_baseline"))
                    row["ig_sum_pred"] = to_valid_float(ig_pred.meta.get("ig_sum"))


            # exist only if cnn has wrong
            if "true" in row["maps_cnn"]:
                ig_true = row["maps_cnn"]["true"].get("integrated_gradients")
                if ig_true is not None:
                    err = ig_true.meta.get("completeness_error")
                    err_value = to_valid_float(err)
                    if err_value is not None:
                        row["ig_error_true"] = err_value
                        row["ig_unreliable_true"] = bool(err_value > ig_max)
                        row["residual_abs_true"] = to_valid_float(ig_true.meta.get("residual_abs"))
                        row["delta_true"] = to_valid_float(ig_true.meta.get("f_x_minus_f_baseline"))
                        row["ig_sum_true"] = to_valid_float(ig_true.meta.get("ig_sum"))
                        

            rows.append(row)
            logger.debug("[%s] idx %d pos %d true %d CNN %d LR %d",group, org_idx, position, true, pred_cnn,pred_lr)

    # Lime Shap stability of Explanation
    # stochastic techniques: same image explained twice
    # Check whether LIME and SHAP produce the same explanation 
    # when run twice on the same image.
    
    # filter only for images odd (0,2,4......) to improve the performance
    stability_cnn = compute_stability_cnn(cfg, techniques, rows[::2], device) if rows else {}
    
    #  generates map visualizations;
    label = GROUPS_RESULT_OK_KO[group]
    plot_maps_grid_dinamic(rows, "pred_cnn","maps_cnn", names_tech, cfg, X_data,
                   f"XAI validation [{label}] - explained: CNN PREDICTED class",
                   out_path / f"maps_grid_{group}_pred_cnn.png", 
                   logger,
                   pdf=pdf_report,
                   show_plot=True )

    plot_maps_grid_dinamic(rows, "pred_lr","maps_lr", names_tech, cfg, X_data,
                       f"XAI validation [{label}] - explained: LR PREDICTED class",
                       out_path / f"maps_grid_{group}_pred_lr.png", 
                       logger,
                       pdf=pdf_report,
                       show_plot=True )
    
    if any("true" in r["maps_cnn"] for r in rows):
        plot_maps_grid_dinamic(rows, "true" , "maps_cnn", names_tech, cfg, X_data,
                   f"XAI validation [{label}] - explained: TARGET TRUE FROM CNN MAP ",
                   out_path / f"maps_grid_{group}_cnn_true.png", 
                   logger,
                   pdf=pdf_report,
                   show_plot=True )

    if any("true" in r["maps_lr"] for r in rows):
            plot_maps_grid_dinamic(rows, "true","maps_lr", names_tech, cfg, X_data,
                       f"XAI validation [{label}] - explained: TARGET TRUE FROM LR MAP ",
                       out_path / f"maps_grid_{group}_lr_true.png", 
                       logger,
                       pdf=pdf_report,
                       show_plot=True )
            
    
    summary_cnn = {"pred_cnn": {}, "true": {}}
    summary_lr = {"pred_lr": {}, "true": {}}
    records = []
    if rows:
        # Summary LR on pred_lr 
        # (no ["lr_local_map"], compute_lr_metrics retunr  dict flat)
        vals_lr_pred = [r["metrics_lr"]["pred_lr"] for r in rows]
        summary_lr["pred_lr"]["lr_local_map"] = { key: to_valid_float(np.mean([v[key] 
                                                    for v in vals_lr_pred]))
                                                        for key in ("mask_share", "focus_ratio")
                                                }

        # Summary LR on true (only if exist)
        rows_lr_true = [r for r in rows if "true" in r["metrics_lr"]]
        if rows_lr_true:
            vals_lr_true = [r["metrics_lr"]["true"] for r in rows_lr_true]
            summary_lr["true"]["lr_local_map"] = { key: to_valid_float(np.mean([v[key] 
                                                    for v in vals_lr_true]))
                                                       for key in ("mask_share", "focus_ratio")
                                                 }

        # Summary CNN on pred_cnn and true
        rows_cnn_true = [r for r in rows if "true" in r["metrics_cnn"]]
        for tech_name in names_tech:
            vals_cnn_pred = [r["metrics_cnn"]["pred_cnn"][tech_name] for r in rows]
            summary_cnn["pred_cnn"][tech_name] = { key: to_valid_float(np.mean([v[key] 
                                                for v in vals_cnn_pred]))
                                                    for key in ("mask_share", "focus_ratio")
                                            }
            if rows_cnn_true:
                vals_cnn_true = [r["metrics_cnn"]["true"][tech_name] for r in rows_cnn_true]
                summary_cnn["true"][tech_name] = { key: to_valid_float(np.mean([v[key] 
                                              for v in vals_cnn_true]))
                                                for key in ("mask_share", "focus_ratio")
                }
        
    
    # creates records for the CSV;
    for r in rows:
        for target_name, target_class in r["targets_cnn"].items():
            for tech_name in names_tech:
                m = r["metrics_cnn"][target_name][tech_name]
                records.append({"group": group, 
                                "index": r["index"], 
                                "true": r["true"],
                                "pred_cnn": r["pred_cnn"], 
                                "pred_lr": r["pred_lr"],
                                "mask_mean": r["mask_mean"],
                                "mask_dilation": r["mask_dilation"],
                                "mask_threshold": r["mask_threshold"],
                                "model": "cnn",
                                "target_name": target_name, 
                                "target_class": target_class , 
                                "technique": tech_name,
                                "mask_share": m["mask_share"], 
                                "mask_frac": m["mask_frac"],
                                "focus_ratio": m["focus_ratio"], 
                                # meta_cnn not present if only lr is wrong          
                               "ig_error": (r["ig_error_pred"]
                                              if target_name == "pred_cnn"
                                              else 
                                                r["ig_error_true"]
                                            ),
                                "ig_unreliable": ( r["ig_unreliable_pred"]
                                                  if target_name == "pred_cnn"
                                                  else 
                                                    r["ig_unreliable_true"]
                                                ),          
                                "agreement": r["meta_cnn"].get(target_name, {}).get("agreement_spearman"),
                                "iou_top_05": m["iou_top_05"],
                                "iou_top_10": m["iou_top_10"],
                                "iou_top_20": m["iou_top_20"]
                                })
        
        for target_name, target_class in r["targets_lr"].items():
            m = r["metrics_lr"][target_name]
            records.append({ "group": group, 
                            "index": r["index"], 
                            "true": r["true"],
                            "pred_cnn": r["pred_cnn"], 
                            "pred_lr": r["pred_lr"],
                            "mask_mean": r["mask_mean"],
                            "mask_dilation": r["mask_dilation"],
                            "mask_threshold": r["mask_threshold"],
                            "model": "lr",
                            "target_name": target_name, 
                            "target_class": target_class, 
                            "technique": "lr_local_map",
                            "mask_share": m["mask_share"],
                            "mask_frac": m["mask_frac"],
                            "focus_ratio": m["focus_ratio"],
                            "iou_top_05": m["iou_top_05"],
                            "iou_top_10": m["iou_top_10"],                               "iou_top_20": m["iou_top_20"]
                        })
        
    # saves the results in JSON format.
    # The final structure contains information 
    # for each image, target, and XAI technique.
    results = { "group": group, 
                "label": label,
                "mask_mean": mask.mean(),
                "mask_dilation": cfg.MASK_DILATION,
                "mask_threshold": cfg.MASK_THRESHOLD,
                "model": {k: ctx["info"].get(k) for k in ("action", "reason", "device")},
                "n_images": len(rows),
                "n_cnn_wrong": sum(r["pred_cnn"] != r["true"] for r in rows),
                "n_lr_wrong": sum(r["pred_lr"] != r["true"] for r in rows),
                "stability_cnn": stability_cnn,
                "summary_cnn": summary_cnn,
                "summary_lr": summary_lr,
                "images": format_json_xai_rows(rows),
                "total_seconds": time.time() - t0
            }
    
    (out_path / f"stage2_compare1_results_{group}.json").write_text(json.dumps(results,
                                                                                   # indent=2, 
                                                                                   default=str),
                                                                        encoding="utf-8"
                                                                        )
                                                                        
     
    logger.debug(f"sizes -> results_keys={len(results)} records={len(records)} rows={len(rows)}") 
    logger.debug(f"types -> results_keys={type(results)} records={type(records)} rows={type(rows)}")                                                         
    return results, records , rows


def run_generate_group_xai_2(cfg, 
                            logger,
                            source_results,
                            source_rows,
                            model,
                            device,
                            techniques, 
                            ctx,
                            group):
    
    """
        The general objective of the code is to compare XAI explanations produced 
        by different techniques, by examining :
        How faithful(fedele) are they to the model? 
        If I remove the pixels deemed important, does the probability 
        of the explained class decrease?

        The results are maps, metrics, and quantitative results for each image.

        XAI on one group (quadrant): maps for PRED class (and TRUE class if CNN is wrong).
        This is a function designed for individual groups,
        with a loop that iterates through the four quadrants. 
        For each image, it provides an explanation 
        for the predicted class—including the true class 
        if the CNN’s prediction is incorrect—and then calculates quantitative metrics, 
        saving them in both JSON and CSV formats.
       
    """
    from tqdm.auto import tqdm
    t0 = time.time()
    out_path = ctx["out_path"]
    dataset = ctx["dataloader_cnn"].dataset
    idx_to_pos = dataset.idx_dataset_position()
    # X_data, y_data, y_pred_lr = ctx["X_data"], ctx["y_data"], ctx["y_pred_lr"]
    names_tech = list(techniques)
    # org_idx_cmp_shap_ig = ctx["org_idx_cmp_shap_ig"]
    background = ctx["background"]

    # fractions: percentages of pixels to be removed during the deletion test.
    fractions = cfg.DELETION_FRACTIONS
            
    # a random number generator with a fixed seed.
    rng = np.random.default_rng(cfg.SEED)
    
    model.eval()

    rows = []
    # true for run other debug 
    not_already_log = False
    deletion_records = []
    for source_row in source_rows:
        org_idx = source_row["index"]

        if org_idx not in idx_to_pos:
            raise KeyError(f"id_dataset {org_idx} not in this split")

        position = idx_to_pos[org_idx]

        # get X and y for the current image
        input_image, input_label, idx = dataset[position]

        if int(idx) != int(org_idx):
            raise ValueError(f"Indice non corrispondente: record={org_idx}, dataset={idx}")

        if int(input_label) != int(source_row["true"]):
             raise ValueError(f"Etichetta non corrispondente per index={org_idx}: "
                              f"record={source_row['true']}, dataset={input_label}")
        # add the batch dimension to the image
        # from (3,H,W) to (1,3,H,W)
        input_img = input_image.unsqueeze(0).to(device)
            
        # baseline: the value that will replace the removed pixels.
        if cfg.DELETION_BASELINE_BLUR:
            baseline = make_blurred_baseline(input_img, sigma=cfg.DELETION_SIGMA)
        else:
            baseline = black_baseline(device)

        # not modify source record 
        result_row = dict(source_row)
        result_row["input_image"] = input_image.detach().cpu().squeeze().numpy()
        result_row["metrics_cnn_del"] = {}
        result_row["meta_cnn_del"] = {}

        # for each target in cnn_targets, 
        # it recovery maps from XAI techniques 
        # applied to the CNN;
        for target_name, target_class in source_row["targets_cnn"].items():
            maps_for_target = source_row["maps_cnn"].get(target_name)

            if not maps_for_target:
                raise KeyError( f"Nessuna mappa CNN per target={target_name}, "
                                f"index={org_idx}"
                                )

            # prob explain class on CNN.
            # target_class into lambda function.
            score_fn = lambda x, cls=int(target_class): float(F.softmax(model(x), dim=1)[0, cls].item())

            metrics_del, meta_del = explain_target_2(score_fn=score_fn,
                                                    input_img=input_img,
                                                    maps_for_target=maps_for_target,
                                                    fractions=fractions,
                                                    baseline=baseline,
                                                    rng=rng,
                                                )

            cnn_true_target = source_row["targets_cnn"].get("true")
            lr_true_target = source_row["targets_lr"].get("true")
            
            if ( not_already_log and cnn_true_target is None and lr_true_target is None ):
                explain_shap_vs_ig(org_idx,model,background,input_img, target_class, score_fn ,cfg,logger)
                not_already_log = False

            result_row["metrics_cnn_del"][target_name] = metrics_del
            result_row["meta_cnn_del"][target_name] = meta_del
                  
            # if the CNN predicts 5 and the LR predicts 8, 
            # we would obtain CNN maps for 5 and 2, and LR maps for 8 and 2. 
            # we don't calculate a CNN map for 8—that would constitute 
            # an additional analysis of the CNN for a target it did not predict, 
            # rather than an explanation of its actual decision.
            record_del = plot_deletion_curves(metrics_del, 
                                              meta_del, 
                                              fractions, 
                                              out_path / f"deletion_curves_{group}_{org_idx}_{target_name}_cnn.png",
                                              logger,
                                              group=group,
                                              target=target_name,
                                              index=org_idx,
                                              show_plot=False
                                              )
            deletion_records.append(record_del)

        rows.append(result_row)
        logger.debug("[%s] idx %d pos %d: deletion CNN completata",group,org_idx,position)
    
    # creates records for the CSV;
    records_dest = []
    for r in rows:
        for target_name, target_class in r["targets_cnn"].items():
            for tech_name in names_tech:
                 metric = r["metrics_cnn"][target_name][tech_name]
                 deletion_metric = r["metrics_cnn_del"][target_name][tech_name]
                 deletion_meta = r["meta_cnn_del"][target_name]

                 records_dest.append(
                 {
                        "group": group,
                        "index": r["index"],
                        "true": r["true"],
                        "pred_cnn": r["pred_cnn"],
                        "pred_lr": r["pred_lr"],
                        "model": "cnn",
                        "target_name": target_name,
                        "target_class": target_class,
                        "technique": tech_name,
                        "mask_share": metric["mask_share"],
                        "mask_frac": metric["mask_frac"],
                        "focus_ratio": metric["focus_ratio"],
                        "agreement_spearman_mean": (
                            result_row.get("meta_cnn", {})
                            .get(target_name, {})
                            .get("agreement_spearman")
                        ),
                        "agreement_spearman_matrix": (result_row.get("meta_cnn", {})
                                                    .get(target_name, {})
                                                    .get("agreement_spearman_matrix")
                                                    ),
                        "agreement_spearman": (result_row.get("meta_cnn", {})
                                                            .get(target_name, {})
                                                            .get("agreement_spearman")
                                                            ),
                        "del_auc": deletion_metric["del_auc"],
                        "del_gain": deletion_metric["del_gain"],
                        "del_auc_random": deletion_meta["del_auc_random"],
                    }
                 ) 
                 
        for target_name, target_class in r["targets_lr"].items():
            metric = r["metrics_lr"][target_name]
            records_dest.append({ "group": group, 
                            "index": r["index"], 
                            "true": r["true"],
                            "pred_cnn": r["pred_cnn"], 
                            "pred_lr": r["pred_lr"],
                            "model": "lr",
                            "target_name": target_name, 
                            "target_class": target_class, 
                            "technique": "lr_local_map",
                            "mask_share": metric["mask_share"],
                            "mask_frac": metric["mask_frac"],
                            "focus_ratio": metric["focus_ratio"],
                            "agreement_spearman_matrix": None,
                            "agreement_spearman": None,
                            "del_auc": None,
                            "del_gain": None,
                            "del_auc_random": None,
                        })
            
    # save summary_cnn with mean of del_auc and del_gain 
    summary_cnn_dest = copy.deepcopy(source_results["summary_cnn"])
    if rows:
        rows_cnn_true = [r for r in rows if "true" in r["metrics_cnn_del"]]
        for tech_name in names_tech:
            vals_del_pred = [r["metrics_cnn_del"]["pred_cnn"][tech_name] for r in rows]
            summary_cnn_dest["pred_cnn"][tech_name].update({
                key: to_valid_float(np.mean([v[key] for v in vals_del_pred]))
                for key in ("del_auc", "del_gain")
            })
            if rows_cnn_true:
                vals_del_true = [r["metrics_cnn_del"]["true"][tech_name] for r in rows_cnn_true]
                summary_cnn_dest["true"][tech_name].update({key: to_valid_float(np.mean([v[key] 
                                                           for v in vals_del_true]))
                                                               for key in ("del_auc", "del_gain")
                })

    # for each image, target, and XAI technique.
    label = GROUPS_RESULT_OK_KO[group]
    results_dest = { "group": group, 
                "label": label,
                "model": {key: ctx["info"].get(key) for key in ("action", "reason", "device")},
                "n_images": len(rows),
                "n_cnn_wrong": sum(r["pred_cnn"] != r["true"] for r in rows),
                "n_lr_wrong": sum(r["pred_lr"] != r["true"] for r in rows),
                "stability_cnn": source_results["stability_cnn"],
                "summary_cnn": source_results["summary_cnn"],
                "summary_lr": source_results["summary_lr"],
                "summary_cnn_dest": summary_cnn_dest,
                "images": format_json_xai_rows(rows),
                "total_seconds": time.time() - t0
            }
        
    t0 = time.perf_counter()
    logger.debug("Before format_json_xai_maps_rows")
    maps_payload = format_json_xai_maps_rows( rows,
                                              group=group,
                                              label=label,
                                              mask_threshold=cfg.MASK_THRESHOLD,
                                              mask_dilation=cfg.MASK_DILATION,
                                              logger=logger
                                          )
    
    logger.debug("After format_json_xai_maps_rows: %.1f s",time.perf_counter() - t0)
                                                                                                                
    (out_path / f"stage2_compare2_results_{group}.json").write_text(json.dumps(results_dest,
                                                                                       indent=2, 
                                                                                       default=str),
                                                                            encoding="utf-8"
                                                                            )
                                                                            
    maps_path = out_path / f"stage2_maps_{group}.json" 
    t_dump = time.perf_counter()
    logger.debug("Before json.dump maps_payload")
    
    # (out_path / f"stage2_maps_{group}.json").write_text(json.dumps(maps_payload,indent=2, default=str),encoding="utf-8")
    # compress JSON without indent
    with maps_path.open("w", encoding="utf-8") as f:
        json.dump( maps_payload,f,default=str,separators=(",", ":"))
    
    logger.debug("After json.dump maps_payload: %.1f s; file size %.1f MB",time.perf_counter() - t_dump,maps_path.stat().st_size / (1024 ** 2))
      
    len_debug_1 = len(deletion_records[0]["fractions"])
    len_debug_2 = len(deletion_records[0]["random_curve"])
    len_debug_3 = len(deletion_records[0]["curves"])
    logger.info(f"1 len_debug {len_debug_1} {len_debug_2} {len_debug_3} ")

    group_debug = {r.get("group") for r in deletion_records}
    target_debug = {r.get("target") for r in deletion_records}
    logger.debug(f"1 group_debug={sorted(group_debug, key=str)} target_debug={sorted(target_debug, key=str)}")

    type_debug = type(deletion_records[0]["curves"]["gradcam"])
    logger.info(f"1 type_debug {type_debug}")

    deletion_records = normalize_json_records(deletion_records)
    
    len_debug_1 = len(deletion_records[0]["fractions"])
    len_debug_2 = len(deletion_records[0]["random_curve"])
    len_debug_3 = len(deletion_records[0]["curves"])
    logger.info(f"2 len_debug {len_debug_1} {len_debug_2} {len_debug_3} ")

    group_debug = {r.get("group") for r in deletion_records}
    target_debug = {r.get("target") for r in deletion_records}
    logger.info(f"2 group_debug={sorted(group_debug, key=str)} target_debug={sorted(target_debug, key=str)}")

    type_debug = type(deletion_records[0]["curves"]["gradcam"])
    logger.info(f"2 type_debug {type_debug}")
    
    del_path = out_path / "deletion_curves_all.json" 

    with del_path.open("w", encoding="utf-8") as f:
        # json.dump( to_json_value(deletion_records),f,default=str,separators=(",", ":"))
        del_path.write_text(json.dumps(deletion_records,
                                       # indent=2, 
                                       default=str,
                                       separators=(",", ":")),
                            encoding="utf-8"
                            )
    
    logger.debug("END write  deletion_curves_all json new version ")
                                                                              
    return results_dest , records_dest , deletion_records



