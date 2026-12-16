"""
      this module implements comparison beetween many xai technique
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path

from xai import TECHNIQUE_NAMES
from xai.metrics_xai import compare_spatial_maps
from utility import resize_map_to_28 , digit_mask , img28
          
def load_maps_cnn_for_pair(logger,row, technique_a, technique_b, target="pred_cnn"):
    """
        This function loads the 2 cnn maps of same sample and target
    """

    for technique in (technique_a, technique_b):
        if technique not in TECHNIQUE_NAMES:
            raise KeyError(f"Technique={technique!r} non valida")

    maps_cnn = row.get("maps_cnn")
    if maps_cnn is None:
        raise KeyError(f"Il record index={row.get('index')} non contiene 'maps_cnn'. "
                        "Controlla il JSON completo e il percorso in cui si trovano le mappe."
                        )

    if target not in maps_cnn:
        raise KeyError( f"Target={target!r} non presente in maps_cnn "
                        f"per index={row.get('index')}"
                      )

    maps_for_target = maps_cnn[target]
    missing = [ technique
                for technique in (technique_a, technique_b)
                if technique not in maps_for_target
            ]
    if missing:
        raise KeyError(
            f"Mappe mancanti per index={row.get('index')}, target={target!r}: "
            f"{missing}"
        )

    map_a = np.asarray(maps_for_target[technique_a]["map"], dtype=float)
    map_b = np.asarray(maps_for_target[technique_b]["map"], dtype=float)
    
    return map_a, map_b
    
def run_comparison_maps_cnn(cfg,dataloader, json_path , logger ):
    """
        run comparison and return maps  for all techniques  
    """
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))

    dataset = dataloader.dataset
    idx_to_pos_cnn = dataset.idx_dataset_position()

    pairs = [ ("integrated_gradients", "shap", "ig_shap"),
              ("occlusion", "lime", "occlusion_lime"),
              ("gradcam", "shap", "gradcam_shap"),
              ("gradcam", "occlusion", "gradcam_occlusion"),
              ("gradcam", "lime", "gradcam_lime"),
              ("gradcam", "integrated_gradients", "gradcam_ig"),
          ]

    comparisons = []

    for row in data.get("images", []):
        index = int(row["index"])
        pos_json = int(row["pos"])

        if index not in idx_to_pos_cnn:
            raise KeyError(f"index={index} del JSON non presente nel dataset")

        pos_expected = int(idx_to_pos_cnn[index])
        if pos_json != pos_expected:
            raise ValueError(
                f"Posizione non coerente per index={index}: "
                f"JSON pos={pos_json}, dataset pos={pos_expected}"
            )

        _, _, dataset_index = dataset[pos_expected]
        if int(dataset_index) != index:
            raise ValueError(
                f"Il dataset alla posizione {pos_expected} restituisce "
                f"index={dataset_index}, atteso {index}"
            )

        for target in ("pred_cnn", "true"):
            if ( target == "true" and target in row.get("maps_cnn") ) or target == "pred_cnn":
                # logger.debug(f" start target {target} ")
                for technique_a, technique_b, pair_name in pairs:
                    logger.debug(f" start load_maps_cnn_for_pair {technique_a} {technique_b} ")
                    map_a, map_b = load_maps_cnn_for_pair( logger,
                                                      row,
                                                      technique_a,
                                                      technique_b,
                                                      target=target
                                                      )

                    # logger.debug(f" start compare_spatial_maps {technique_a} {technique_b} ")
                
                    # Grad-CAM: from 4x4 to 28x28 using bilinear interpolation;
                    # Integrated Gradients and SHAP: from 128x128 to 28x28, 
                    # The Grad-CAM map remains inherently very coarse. 
                    # This is because interpolation merely creates a compatible grid, 
                    # rather than a more precise explanation.
                    # Reducing everything to a 4x4 grid would result in the loss of a significant 
                    # amount of spatial information from IG, SHAP ecc, 
                    # and the IoU would become highly sensitive to just a few pixels/cells.
                    if ( technique_a == "gradcam" ):
                        map_a = resize_map_to_28(map_a)
                        map_b = resize_map_to_28(map_b)
                
                    result = compare_spatial_maps( map_a,
                                               map_b,
                                               top_fraction=cfg.TOPK_FRACTION,
                                             )
                    # logger.debug(f" end compare_spatial_maps {technique_a} {technique_b} ")

                    comparisons.append({ "index": index,
                                    "target": target,
                                    "pair": f"{technique_a} vs {technique_b}",
                                    "name": pair_name,
                                    # shortcut to copy the contents of result
                                    **result,
                                })

    logger.debug(f" end run comparisons maps cnn {len(comparisons)} ")
    return comparisons
    
    
def load_maps_cnn_for_technique(row, technique, target="true"):
    """
        Load a cnn map for a single xaitechnique , sample and target 
    """

    maps_cnn = row.get("maps_cnn")
    if maps_cnn is None:
        raise KeyError(f"Il record index={row.get('index')} non contiene 'maps_cnn'")

    if target not in maps_cnn:
        raise KeyError(f"Target={target!r} non presente in maps_cnn "
                        f"per index={row.get('index')}"
                        )

    maps_for_target = maps_cnn[target]
    if technique not in maps_for_target:
        raise KeyError(f"Tecnica={technique!r} non presente per target={target!r}, "
                    f"index={row.get('index')}"
                    )

    return np.asarray(maps_for_target[technique]["map"], dtype=float)
    
def load_maps_lr_for_target(row, target="true"):
    """
        Load the lr map for sample and target current
    """

    maps_lr = row.get("maps_lr")
    if maps_lr is None:
        raise KeyError(f"Il record index={row.get('index')} non contiene 'maps_lr'")

    if target not in maps_lr:
        raise KeyError(f"Target={target!r} non presente in maps_lr "
                       f"per index={row.get('index')}"
                      )

    return np.asarray(maps_lr[target], dtype=float)
        
def run_comparison_cnn_lr(cfg, dataloader, json_path, logger, X_data=None, only_techniques=None):
    """
        Compare each cnn map with lr map upon the same sample
        
        Comparing the CNN and LR models against the true target is only possible 
        if both have the true map�that is, when both have made an error.
        So only for both_ko group.
        
        Comparing the predicted targets is only possible if pred_cnn == pred_lr, 
        because otherwise the two models are accounting for different classes.
        For this reason, the code only includes 
        the prediction-based comparison when the two predictions match.

    """

    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    dataset = dataloader.dataset
    idx_to_pos = dataset.idx_dataset_position()

    cnn_techniques = list(TECHNIQUE_NAMES) 
    
    if cfg.SALIENCY_DISABLE:
        cnn_techniques = [ n for n in list(TECHNIQUE_NAMES)  if n != "saliency" ]
    
    
    
                          
    comparisons = []

    for row in data.get("images", []):
        index = int(row["index"])
        pos_json = int(row["pos"])

        if index not in idx_to_pos:
            raise KeyError(f"index={index} del JSON non presente nel dataset")

        pos_expected = int(idx_to_pos[index])
        if pos_json != pos_expected:
            raise ValueError(
                f"Posizione non coerente per index={index}: "
                f"JSON pos={pos_json}, dataset pos={pos_expected}"
            )

        _, _, dataset_index = dataset[pos_expected]
        if int(dataset_index) != index:
            raise ValueError(
                f"Il dataset alla posizione {pos_expected} restituisce "
                f"index={dataset_index}, atteso {index}"
            )

        mask = None
        if X_data is not None:
            mask = digit_mask(img28(pos_expected, X_data, size=cfg.IMAGE_SIZE),
                              cfg.MASK_THRESHOLD, cfg.MASK_DILATION)
                
        maps_cnn = row.get("maps_cnn") or {}
        maps_lr = row.get("maps_lr") or {}

        target_specs = []
        
        
        
        # The predicted maps are directly comparable only if the two
        # models have predicted the same class correct or not correct and the map exist.
        # so if the two predicted classes match.
        logger.debug("test Valori uguali pred_cnn e pred_lr=%s: "
                     "test Valori uguali pred_cnn e pred_lr=%s:",row["pred_cnn"],row["pred_lr"])
                            
        if int(row["pred_cnn"]) == int(row["pred_lr"]):
            
            # this second check should be alwais true
            if "pred_cnn" in maps_cnn and "pred_lr" in maps_lr:
                # This tuple says : compare the maps for the predicted classes, 
                logger.debug("Trovati pred_cnn e pred_lr ")
                target_specs.append(("pred_cnn", "pred_lr", "predicted"))
            else:
                logger.debug("Salto target predicted per index=%s: "
                            "manca la mappa predetta in CNN o LR",index)
        
        # The true target is the same for both CNN and LR.
        # So this is a valid direct comparison.
        # The target true is valid  only if both model has save it map.
        # so only for both_ko group
        if "true" in maps_cnn and "true" in maps_lr:
            # key CNN, key LR, compare label
            # This tuple says: compare the CNN map for true with the LR map for true. 
            target_specs.append(("true", "true", "true"))
        else:
            logger.debug("Salto target true per index=%s: "
                        "manca la mappa true in CNN o LR",index)
            
        logger.debug("finale target_specs =%s: ",target_specs)
                        
        for target_cnn, target_lr, target_label in target_specs:
            logger.debug(f" start target {target_cnn} {target_lr} {target_label} ")
            map_lr = load_maps_lr_for_target(row, target=target_lr)
            # maps already on 28x28
            # map_lr = resize_map_to_28(map_lr)
            for technique_cnn in (only_techniques or cnn_techniques):
                map_cnn = load_maps_cnn_for_technique(row,
                                                      technique=technique_cnn,
                                                      target=target_cnn,
                                                  )
                # convert maps xai to 28x28
                map_cnn = resize_map_to_28(map_cnn)

                if map_cnn.shape != map_lr.shape:
                    raise ValueError(f"Shape ancora diverse dopo il resize: "
                                     f"CNN={map_cnn.shape}, LR={map_lr.shape}"
                                    )
    
                logger.debug(f" before compare_spatial_maps {target_cnn} {target_lr} {target_label} ")
                
                result = compare_spatial_maps(map_cnn, 
                                              map_lr, 
                                              top_fraction=cfg.TOPK_FRACTION, 
                                              mask=mask)
                
                logger.debug(f" after compare_spatial_maps {target_cnn} {target_lr} {target_label} ")

                comparisons.append({
                     "index": index,
                     "target": target_label,
                     "target_cnn": target_cnn,
                     "target_lr": target_lr,
                     "technique_cnn": technique_cnn,
                     "technique_lr": "lr_local_map",
                     "pair": f"{technique_cnn} vs lr_local_map",
                     "name": "cnn_lr",
                     # shortcut to copy the contents of result
                     **result,
                })
      
    logger.debug(f" end run_comparison_cnn_lr {len(comparisons)} ")          
    return comparisons

             
def paired_bootstrap_shap( df,
                          metric="del_gain",
                          sample_col="index",
                          n_boot=10_000,
                          seed=42,
                      ):
    """
        This function get the Paired percentile bootstrap confidence interval for 
        the SHAP difference with another technique,
        oriented such that positive values favor shap.

        Return:
        Returns one row per group, target, and comparison technique.
    """

    if metric not in {"del_gain", "del_auc"}:
        raise ValueError("metric deve essere 'del_gain' oppure 'del_auc'")

    required = { "group", "model", "target_name", "technique",
                  sample_col, metric,
              }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Colonne mancanti: {sorted(missing)}")

    # filter analysis of cnn explains to the row with data available
    data = df.loc[ (df["model"] == "cnn") & df[metric].notna(),
                    ["group", "target_name", "technique", sample_col, metric],
                ].copy()

    rng = np.random.default_rng(seed)
    results = []

    for (group, target), subset in data.groupby( ["group", "target_name"], dropna=False):
        
        # a cell for sample and technique is manadatory for pair compare
        if subset.duplicated([sample_col, "technique"]).any():
            raise ValueError( f"Righe duplicate per campione e tecnica in "
                              f"group={group}, target={target}. "
                              "Verifica il CSV prima del pivot."
                          )

        wide = subset.pivot( index=sample_col,
                              columns="technique",
                              values=metric,
                          )

        if "shap" not in wide.columns:
            continue

        for technique in wide.columns:
            if technique == "shap":
                continue

            paired = wide[["shap", technique]].dropna()
            n = len(paired)

            if n < 2:
                continue

            # positive difference is a score favour for shap
            if metric == "del_gain":
                diff = ( paired["shap"].to_numpy()- paired[technique].to_numpy())
            else:  # del_auc: AUC più bassa è favorevole
                diff = (paired[technique].to_numpy()- paired["shap"].to_numpy())

            # resample images with replace and maintain pair
            # the difference for each image
            boot_means = np.empty(n_boot)
            for b in range(n_boot):
                sample_idx = rng.integers(0, n, size=n)
                boot_means[b] = diff[sample_idx].mean()

            results.append({ "group": group,
                            "target_name": target,
                            "metric": metric,
                            "comparison": f"shap vs {technique}",
                            "n_paired": n,
                            "mean_difference_favoring_shap": diff.mean(),
                            "ci_2.5%": np.quantile(boot_means, 0.025),
                            "ci_97.5%": np.quantile(boot_means, 0.975),
                        })

    return pd.DataFrame(results)      
        
        
                            
