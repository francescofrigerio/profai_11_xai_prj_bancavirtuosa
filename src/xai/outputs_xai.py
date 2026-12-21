"""
     Plot Graph for Xai
"""
import math
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import torch

import logging
import math

from matplotlib.figure import Figure
from matplotlib.backends.backend_pdf import PdfPages
from IPython.display import Image, display

from logger import LOGGER
from utility import img28 , digit_mask , to_numpy_1d , to_grid28
from outputs import to_json_value 
from constants import TITLES , MASK_THRESHOLD_LIST , TECH_COLORS
from outputs import save_fig , text_to_pdf_page

def format_json_xai_rows(rows,include_maps=False):
    """
        Converts XAI rows into a JSON-serializable structure.

        Includes:
        CNN maps for each target and technique, containing the map itself, 
        signed values, and all associated metadata;
        LR maps for each target;
        analysis metrics and metadata;
        sign diagnostics.

        include_maps=True to include maps
    """

    formatted_images = []

    for row in rows:
        
        img_entry = { "index": to_json_value(row["index"]),
                    "pos": to_json_value(row["pos"]),
                    "true": to_json_value(row["true"]),
                    "pred_cnn": to_json_value(row["pred_cnn"]),
                    "pred_lr": to_json_value(row["pred_lr"]),
                    "prob_pred": to_json_value(row.get("prob_pred")),

                    "targets_cnn": to_json_value(row.get("targets_cnn", {})),
                    "targets_lr": to_json_value(row.get("targets_lr", {})),

                    # "maps_cnn": maps_cnn_json,
                    # "maps_lr": maps_lr_json,

                    "metrics_cnn": to_json_value(row.get("metrics_cnn", {})),
                    "meta_cnn": to_json_value(row.get("meta_cnn", {})),
                    "metrics_lr": to_json_value(row.get("metrics_lr", {})),
                    "meta_lr": to_json_value(row.get("meta_lr", {})),

                    "signed_diags": to_json_value(row.get("signed_diags", {})),

                    "ig_completeness_error_pred": to_json_value(
                        row.get("ig_error_pred")
                    ),
                    "ig_unreliable_pred": to_json_value(
                        row.get("ig_unreliable_pred")
                    ),
                    "ig_completeness_error_true": to_json_value(
                        row.get("ig_error_true")
                    ),
                    "ig_unreliable_true": to_json_value(
                        row.get("ig_unreliable_true")
                    ),
                    "metrics_cnn_del": to_json_value(row.get("metrics_cnn_del", {})),
                    "meta_cnn_del": to_json_value(row.get("meta_cnn_del", {})),
                    # spearman is already in  in meta_cnn
                    # "agreement_matrix": row["meta_cnn"][target_name]["agreement_spearman_matrix"]["matrix"],
                    # "agreement_spearman": row["meta_cnn"][target_name]["agreement_spearman_matrix"]["agreement_spearman"],
        }

        if include_maps:
            maps_cnn_json = {}
            
            for target_name, techniques_results in row.get("maps_cnn", {}).items():
                maps_cnn_json[target_name] = {}
            
                for technique_name, res in techniques_results.items():
                            maps_cnn_json[target_name][technique_name] = { "map": to_json_value(res.map),
                                                                        "signed": bool(res.signed),
                                                                        "meta": to_json_value(getattr(res, "meta", {})),
                                                                    }
            
            maps_lr_json = { target_name: to_json_value(lr_map)
                                for target_name, lr_map in row.get("maps_lr", {}).items()
                            }

            img_entry["maps_cnn"] = maps_cnn_json
            img_entry["maps_lr"] = maps_lr_json

        formatted_images.append(img_entry)

    return formatted_images


def format_json_xai_maps_rows( rows,
                              group=None,
                              label=None,
                              mask_threshold=0.1,
                              mask_dilation=0,
                              logger=LOGGER
                          ):
    """
         Create payload JSON light with maps and metadata 
         This is file will be used to recovery images and compare target.
    """

    formatted_images = []

    # add to debug 
    n_maps = 0
    maps_bytes = 0
    shapes = {}
    # add to debug 
    
    for row in rows:
        maps_cnn_json = {}

        for target_name, techniques_results in row.get("maps_cnn", {}).items():
            maps_cnn_json[target_name] = {}

            for technique_name, res in techniques_results.items():
                # add to debug
                arr = np.asarray(res.map)
                n_maps += 1
                maps_bytes += arr.nbytes
                shapes[tuple(arr.shape)] = shapes.get(tuple(arr.shape), 0) + 1
                # add to debug
            
            
                maps_cnn_json[target_name][technique_name] = { "map": to_json_value(res.map),
                                                              "signed": bool(res.signed),
                                                          }

        maps_lr_json = {
            target_name: to_json_value(lr_map)
            for target_name, lr_map in row.get("maps_lr", {}).items()
        }

        img_entry = { "index": to_json_value(row["index"]),
                      "pos": to_json_value(row["pos"]),
                      "true": to_json_value(row["true"]),
                      "pred_cnn": to_json_value(row["pred_cnn"]),
                      "pred_lr": to_json_value(row["pred_lr"]),
                      "targets_cnn": to_json_value(row.get("targets_cnn", {})),
                      "targets_lr": to_json_value(row.get("targets_lr", {})),
                      "maps_cnn": maps_cnn_json,
                      "maps_lr": maps_lr_json,
                      "input_image": to_json_value(row.get("input_image")),
                  }

        formatted_images.append(img_entry)

    # it could be add the number for maps_lr
    logger.debug("Mappe: %d; dimensione array grezzi %.1f MB; shape: %s",n_maps,maps_bytes / (1024 ** 2),shapes )

    return { "group": group,
              "label": label,
              "mask_threshold": mask_threshold,
              "mask_dilation": mask_dilation,
              "n_images": len(formatted_images),
              "images": formatted_images,
          }
    
def plot_maps_grid_dinamic(rows, 
                           target_key, 
                           maps_key, 
                           names, 
                           cfg, 
                           X_data, 
                           title, 
                           path, 
                           logger, 
                           max_rows=10,
                           pdf=None,
                           show_plot=True ):
    """
        Show maps xai on grid dinamic for max_rows
    """
    sel = [r for r in rows if target_key in r[maps_key]][:max_rows]
    if not sel:
        return

    is_cnn = (maps_key == "maps_cnn")
    targets_dict_key = "targets_cnn" if is_cnn else "targets_lr"
    n_map_cols = len(names) if is_cnn else 1
    total_cols = n_map_cols + 1  # Colonna 0 = immagine originale + colonne mappe

    fig = Figure(figsize=(2.1 * total_cols, 2.1 * len(sel)))
    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    axes = np.atleast_2d(fig.subplots(len(sel), total_cols))

    try:
    
        for r, row in enumerate(sel):
            axes[r, 0].imshow(img28(row["pos"], X_data, size=cfg.IMAGE_SIZE), cmap="gray")
            # pred_cnn and  dinamic targets_dict_key 
            axes[r, 0].set_ylabel( f"true {row['true']} | CNN {row['pred_cnn']} | LR {row['pred_lr']}\n"
                                    f"explained: {row[targets_dict_key][target_key]}",
                                    fontsize=7
                                )

            if is_cnn:
                cells = [(row["maps_cnn"][target_key][n].map, row["maps_cnn"][target_key][n].signed)
                     for n in names]
            else:
                cells = [(row["maps_lr"][target_key], True)]

            for c, (m, signed) in enumerate(cells, start=1):
                a = float(np.abs(m).max()) or 1.0
                axes[r, c].imshow( m,
                                  cmap="seismic" if signed else "viridis",
                                  vmin=-a if signed else 0,
                                  vmax=a,
                                  interpolation="nearest" if m.shape[0] <= 8 else "bilinear"
                              )

            for c in range(total_cols):
                axes[r, c].set_xticks([])
                axes[r, c].set_yticks([])

        col_titles = ["image"] + ([TITLES[n] for n in names] if is_cnn else ["LR local\n(w * x)"])
        for c, t in enumerate(col_titles):
            axes[0, c].set_title(t, fontsize=9)

    # try:
    #    fig.savefig(path, dpi=90, bbox_inches="tight")
    #    try:
    #        display(Image(str(path)))
    #    except Exception:
    #        logger.exception("Impossibile mostrare %s", path)
        fig.tight_layout()
        if path is not None:
            # fig.savefig(save_path, dpi=150, bbox_inches="tight")
            save_fig(fig,cfg,
                     path,
                     pdf=pdf, 
                     show_plot=show_plot,
                     dpi=150, 
                     bbox_inches="tight")
                     
    finally:
        #fig.clear()
        plt.close(fig)

def plot_maps_grid(rows, target_key, names, cfg, X_data, title, path, logger, max_rows=10):

    sel = [r for r in rows if target_key in r["maps"]][:max_rows]
    
    fig = Figure(figsize=(2.1 * (len(names) + 2), 2.1 * len(sel)))
    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    axes = np.atleast_2d(fig.subplots(len(sel), len(names) + 2))

    for r, row in enumerate(sel):
        axes[r, 0].imshow(img28(row["pos"], X_data, size=cfg.IMAGE_SIZE), cmap="gray")
        axes[r, 0].set_ylabel(f"true {row['true']} | CNN {row['pred']} | LR {row['pred_lr']}\n"
                              f"explained: {row['targets'][target_key]}", fontsize=7)
        cells = [(row["maps"][target_key][n].map, row["maps"][target_key][n].signed)
                 for n in names] + [(row["lr_map"][target_key], True)]
        # mind the sign is False for GradCam and True for each other
        for c, (m, signed) in enumerate(cells, start=1):
            a = float(np.abs(m).max()) or 1.0
            axes[r, c].imshow(m, cmap="seismic" if signed else "viridis",
                              vmin=-a if signed else 0, vmax=a,
                              interpolation="nearest" if m.shape[0] <= 8 else "bilinear")
        for c in range(len(names) + 2):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
    for c, t in enumerate(["image"] + [TITLES[n] for n in names] + ["LR local\n(w * x)"]):
        axes[0, c].set_title(t, fontsize=9)

    try:
        fig.savefig(path, dpi=90, bbox_inches="tight")
        try:
            display(Image(str(path)))
        except Exception:
            logger.exception("Impossibile mostrare %s", path)
    finally:
        # fig.clear()
        plt.close(fig)



def plot_deletion_curves( metrics, meta, fractions, path=None, logger=None, group=None,target=None,index=None,show_plot=False):
    """
        This function prepares a curve data for a sample and view it under flag condition.
    """

    fractions = to_numpy_1d(fractions)
    random_curve = to_numpy_1d(meta["del_curve_random"])

    if len(fractions) != len(random_curve):
        raise ValueError("fractions e del_curve_random hanno lunghezze diverse")

    curves = {}
    for name, values in metrics.items():
        curve = to_numpy_1d(values["del_curve"])
        if len(curve) != len(fractions):
            raise ValueError(
                f"La curva di {name} ha {len(curve)} punti, "
                f"ma fractions ne ha {len(fractions)}")
        curves[name] = curve

    record = { "group": group,
              "target": target,
              "index": index,
              "fractions": fractions,
              "random_curve": random_curve,
              "curves": curves,
          }

    # Il grafico individuale è facoltativo; per l'aggregato lascia show_plot=False
    # e non passare path.
    if path is not None or show_plot:
        fig, ax = plt.subplots(figsize=(8, 5))
        try:
            ax.plot( fractions,
                      random_curve,
                      linestyle="--",
                      color="black",
                      label="Random baseline",
                  )

            for name, curve in curves.items():
                ax.plot(fractions, curve, marker="o", label=name)

            title = "Deletion curves"
            if group is not None or target is not None or index is not None:
                title += f" — gruppo={group}, target={target}, index={index}"

            ax.set_xlabel("Frazione di pixel rimossi")
            ax.set_ylabel("Probabilità della classe target")
            ax.set_title(title)
            ax.legend()
            ax.grid(True, alpha=0.3)
            fig.tight_layout()

            if path is not None:
                fig.savefig(path, dpi=150, bbox_inches="tight")
                
            if show_plot:
                plt.show()
        finally:
            plt.close(fig)

    return record


def plot_deletion_curves_all( cfg,
                                records,
                                target,
                                save_path=None,
                                group_order=("both_ok", "lr_ko_cnn_ok", "lr_ok_cnn_ko", "both_ko"),
                                pdf=None,
                                show_plot=True, 
                                show_text_in_pdf=False ):
    """
        This function aggregates and views the deletion for group and target.
        It creates a panel for each group for the selected target. 
        For each technique, show the average curve across the images, 
        along with the area representing one standard deviation; 
        the random baseline is also aggregated.
    """
    
    selected = [ r for r in records
                    if r["target"] == target
                ]
    if not selected: raise ValueError(f"Nessuna curva trovata per target={target!r}")

    groups_present = {r["group"] for r in selected}
    groups = [g for g in group_order if g in groups_present]
    groups.extend(g for g in groups_present if g not in groups)

    ncols = 2
    nrows = math.ceil(len(groups) / ncols)
    fig, axes = plt.subplots( nrows,
                              ncols,
                              figsize=(13, 5 * nrows),
                              squeeze=False,
                          )
    axes = axes.ravel()

    try:
        for ax, group in zip(axes, groups):
            group_records = [r for r in selected if r["group"] == group]
            fractions = group_records[0]["fractions"]

            for record in group_records[1:]:
                if not np.allclose(record["fractions"], fractions):
                    raise ValueError(f"Frazioni di deletion diverse nel gruppo {group}")

            random_curves = np.stack([r["random_curve"] for r in group_records])
            random_mean = random_curves.mean(axis=0)
            random_std = random_curves.std(axis=0)

            ax.plot( fractions,
                    random_mean,
                    linestyle="--",
                    color="black",
                    label="Random baseline",
                )
            
            ax.fill_between( fractions,
                          random_mean - random_std,
                          random_mean + random_std,
                          color="black",
                          alpha=0.10,
                      )

            techniques = sorted({ technique
                                  for r in group_records
                                    for technique in r["curves"]
                              })

            for technique in techniques:
                technique_records = [ r for r in group_records
                                            if technique in r["curves"]
                                    ]
                curves = np.stack([ r["curves"][technique]
                                        for r in technique_records
                                ])
                mean = curves.mean(axis=0)
                std = curves.std(axis=0)

                ax.plot(fractions, mean, marker="o", label=technique)
                ax.fill_between( fractions,mean - std,mean + std,alpha=0.15)

            ax.set_title(f"{group} — target={target}")
            ax.set_xlabel("Frazione di pixel rimossi")
            ax.set_ylabel("Probabilità media della classe target")
            ax.grid(True, alpha=0.3)
            ax.legend()

        for ax in axes[len(groups):]:
            ax.set_visible(False)

        fig.tight_layout()

        print(f"savepath {save_path} ")
        if save_path is not None:
            # fig.savefig(save_path, dpi=150, bbox_inches="tight")
            save_fig(fig,cfg,
                     save_path,
                     pdf=pdf, 
                     show_plot=show_plot,
                     dpi=150, 
                     bbox_inches="tight")
                     
        # if show_plot:
        #    plt.show()

        if show_text_in_pdf and pdf is not None:
            text_to_pdf_page( pdf,title="CURVA DI DELETION",text="COMMENTO DEL GRAFICO",show_plot=False)
            
        return fig
    finally:
        plt.close(fig)
        

def inspect_digit_masks(positions, X_data, cfg):
    """
        plot image to inspect_digit_masks and choice threshold param
    """
    fig, axes = plt.subplots(
        len(positions),
        len(MASK_THRESHOLD_LIST) + 1,
        figsize=(3 * (len(MASK_THRESHOLD_LIST) + 1), 3 * len(positions)),
        squeeze=False,
    )

    for row_idx, position in enumerate(positions):
        image = img28(position, X_data, size=cfg.IMAGE_SIZE)

        if row_idx == 0:
            axes[row_idx, 0].set_title("Immagine")
        axes[row_idx, 0].imshow(image, cmap="gray")
        axes[row_idx, 0].axis("off")

        for col_idx, threshold in enumerate(MASK_THRESHOLD_LIST, start=1):
            mask = digit_mask(image, threshold, dilation=0)
            #  print for each threshold the pixel fraction selected by the mask
            # print("threshold and mask.mean ",threshold, mask.mean())
            if row_idx == 0:
                axes[row_idx, col_idx].set_title(f"Soglia {threshold:.2f}")
            axes[row_idx, col_idx].imshow(mask, cmap="gray", vmin=0, vmax=1)
            axes[row_idx, col_idx].axis("off")

        # print(f"pos={position}, min={np.min(image):.3f}, "
        #       f"max={np.max(image):.3f}, "
        #       f"percentili={np.percentile(image, [0, 25, 50, 75, 90, 95, 99, 100])}"
        # )

    plt.tight_layout()
    plt.show()
    plt.close(fig) 


def plot_metrics_xai_all( cfg,
                        filename=None,
                        save_path=None,
                        pdf=None,
                        show_plot=True,
                        show_text_in_pdf=False
                          ):
    """
        Plot metrics for final report separating target_name ('pred_cnn' vs 'true').
    """
    # print("START plot_metrics_xai_all")
    df = pd.read_csv(filename)

    valid = df.dropna(subset=["del_auc", "del_gain", "del_auc_random"]).copy()
    cnn_df = valid[valid["model"] == "cnn"].copy()

    targets = ["pred_cnn", "true"]
    metrics_to_plot = [ ("del_auc", "Deletion AUC"),
                        ("del_gain", "Deletion Gain"),
                    ]

    fig, axes = plt.subplots( nrows=len(targets),
                              ncols=len(metrics_to_plot),
                              figsize=(15, 10),
                              squeeze=False,
                          )

    group_order = ["both_ok", "lr_ko_cnn_ok", "lr_ok_cnn_ko", "both_ko"]
    tech_order = ["gradcam", "integrated_gradients", "occlusion", "lime", "shap"]
    main_title = "CNN Metriche Deletion per Target, Gruppo e Tecnica"

    try:
        for row_idx, target_name in enumerate(targets):
            target_df = cnn_df[cnn_df["target_name"] == target_name]

            if target_df.empty:
                for ax in axes[row_idx]:
                    ax.set_visible(False)
                continue

            for col_idx, (metric, metric_title) in enumerate(metrics_to_plot):
                ax = axes[row_idx, col_idx]

                sns.barplot( data=target_df,
                              x="group",
                              y=metric,
                              hue="technique",
                              order=group_order,
                              hue_order=tech_order,
                              errorbar="sd",
                              ax=ax,
                          )

                ax.set_title(f"CNN {metric_title} — target={target_name}")
                ax.set_xlabel("Gruppo")
                ax.set_ylabel(f"{metric} (media ± dev. std)")
                ax.tick_params(axis="x", rotation=15)

                if metric == "del_gain":
                    ax.axhline(0, color="black", linestyle="--", linewidth=0.8)

                ax.legend(title="Tecnica", loc="best")

        fig.suptitle(main_title, fontsize=14)
        fig.tight_layout()

        if save_path is not None:
            save_fig( fig,
                      cfg,
                      Path(f"{save_path}.png"),
                      pdf=pdf,
                      show_plot=show_plot,
                      dpi=150,
                      bbox_inches="tight",
                  )

        if show_text_in_pdf and pdf is not None:
            text_to_pdf_page( pdf,
                              title=main_title,
                              text="COMMENTO DEL GRAFICO",
                              show_plot=False,
                          )

    

        # print("END plot_metrics_xai_all write csv")
        summary = ( df.dropna(subset=["del_auc", "del_gain"])
                      .groupby(["group", "model", "target_name", "technique"])[
                               ["mask_share", "focus_ratio", "del_auc", "del_gain", "agreement_spearman_mean"]
                       ].agg(["count", "mean", "std", "median"])
                    )

        if save_path is not None:
            df.to_csv(f"{save_path}.csv", index=False, encoding="utf-8")

            # print(f"END plot_metrics_xai_all after write csv {save_path}")
            
        # print("END FUNCTION")
    
    finally:
        plt.close(fig)
    return summary
    
    
def plot_mask_sensitivity( json_path,
                            X_data,
                            cfg,
                            thresholds=(0.1, 0.2),
                            dilations=(0, 1),
                            save_path=None,
                            title="",
                            show_plot=True
                        ):
    """
        Detect masks for all JSON images and compare mean selected pixel fractions
        across threshold and dilation values.

        Return Value:
        summary_df: summary statistics for config.
        masks: indexed masks (index, threshold, dilation)
        fig: matplotlib Figure
    """
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    images = data.get("images", [])

    if not images:
        raise ValueError(f"Nessuna immagine trovata in {json_path}")

    rows = []
    masks = {}

    for item in images:
        image_index = int(item["index"])
        position = int(item["pos"])

        # Same image recovery used by XAI phases 1 and 2
        image = img28(position, X_data, size=cfg.IMAGE_SIZE)

        for threshold in thresholds:
            for dilation in dilations:
                mask = digit_mask(image, threshold, dilation)

                # Handle both NumPy arrays and PyTorch tensors
                if hasattr(mask, "detach"):
                    mask = mask.detach().cpu().numpy()
                mask = np.asarray(mask).squeeze().astype(bool)

                masks[(image_index, threshold, dilation)] = mask

                rows.append({"index": image_index,
                                    "threshold": threshold,
                                    "dilation": dilation,
                                    "mask_fraction": float(mask.mean()),
                                })

    for_image_df = pd.DataFrame(rows)

    summary_df = ( for_image_df.groupby(["threshold", "dilation"])["mask_fraction"]
                    .agg(["mean", "std", "count"])
                    .reset_index()
                 )
                 
    fig = None
    try:    
        fig, ax = plt.subplots(figsize=(7, 5))
        
        for dilation in dilations:
            subset = summary_df[summary_df["dilation"] == dilation]
            ax.errorbar( subset["threshold"],
                        subset["mean"],
                        yerr=subset["std"].fillna(0),
                        marker="o",
                        capsize=4,
                        label=f"dilation={dilation}",
                    )

        ax.set_title(f"Sensibilità della frazione di maschera - {title}")
        ax.set_xlabel("Threshold")
        ax.set_ylabel("Frazione media di pixel selezionati")
        ax.set_xticks(list(thresholds))
        ax.grid(True, alpha=0.3)
        ax.legend(title="Dilation")

        fig.tight_layout()

        if save_path is not None:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            
        if show_plot:
            #plt.show()
            print(summary_df.to_string(index=False))


    # return summary_df, masks, fig  
    finally:
        if fig is not None:
            plt.close(fig) 
    
    return masks
  
def plot_mask_sensitivity_frac_mask_json( json_paths_by_group,
                                      X_data,
                                      cfg,
                                      thresholds=(0.1, 0.2),
                                      dilations=(0, 1),
                                      idx_to_pos=None,
                                      save_path=None,
                                      pdf=None,
                                      show_plot=True, 
                                      show_text_in_pdf=False
                                    ):
    """
         Compare la sensitivuty of frac mask between different groups
    """

    rows = []

    for group, json_path in json_paths_by_group.items():
        data = json.loads(Path(json_path).read_text(encoding="utf-8"))
        images = data.get("images", [])

        if not images:
            raise ValueError(f"Nessuna immagine trovata in {json_path}")

        for item in images:
            image_index = int(item["index"])

            # If avaialable used original ud to find the real positions
            # into x-data array
            if idx_to_pos is not None:
                if image_index not in idx_to_pos:
                    raise KeyError(
                        f"index={image_index} del gruppo {group} "
                        "non presente in idx_to_pos"
                    )
                position = int(idx_to_pos[image_index])
            else:
                # Valid only if the validation routine has been already running with success
                # and pos and original pos
                position = int(item["pos"])

            image = img28(position, X_data, size=cfg.IMAGE_SIZE)

            for threshold in thresholds:
                for dilation in dilations:
                    mask = digit_mask(image, threshold, dilation)

                    if hasattr(mask, "detach"):
                        mask = mask.detach().cpu().numpy()

                    mask = np.asarray(mask).squeeze().astype(bool)

                    rows.append({ "group": group,
                                "index": image_index,
                                "threshold": threshold,
                                "dilation": dilation,
                                "mask_fraction": float(mask.mean()),
                            })

    for_image_df = pd.DataFrame(rows)

    summary_df = ( for_image_df
                  .groupby(["group", "threshold", "dilation"])["mask_fraction"]
                  .agg(["mean", "std", "count"])
                  .reset_index()
              )

    groups = list(json_paths_by_group)
    ncols = 2
    nrows = math.ceil(len(groups) / ncols)

    fig, axes = plt.subplots( nrows,
                              ncols,
                              figsize=(12, 4.5 * nrows),
                              squeeze=False,
                          )
    axes = axes.ravel()

    for ax, group in zip(axes, groups):
        group_df = summary_df[summary_df["group"] == group]

        for dilation in dilations:
            subset = group_df[group_df["dilation"] == dilation]

            ax.errorbar( subset["threshold"],
                          subset["mean"],
                          yerr=subset["std"].fillna(0),
                          marker="o",
                          capsize=4,
                          label=f"dilation={dilation}",
                      )

        ax.set_title(group)
        ax.set_xlabel("Threshold")
        ax.set_ylabel("Frazione media di pixel selezionati")
        ax.set_xticks(list(thresholds))
        ax.grid(True, alpha=0.3)
        ax.legend(title="Dilation")

    # hide not used panel for example with 3 groups.
    for ax in axes[len(groups):]:
        ax.set_visible(False)

    title = "Sensibilità della frazione di maschera per gruppo"
    fig.suptitle(title)
    fig.tight_layout()

    if save_path is not None:
        # fig.savefig(save_path, dpi=150, bbox_inches="tight")
        save_fig(fig,cfg,
                     save_path,
                     pdf=pdf, 
                     show_plot=show_plot,
                     dpi=150, 
                     bbox_inches="tight")

    # if show_plot:
    #    plt.show()

    if show_text_in_pdf and pdf is not None:
            text_to_pdf_page( pdf,title=title,text="COMMENTO DEL GRAFICO",show_plot=False)
            
    return summary_df, fig
      
def plot_mask_sensitivity_all_json( json_paths_by_group,
                                    X_data,
                                    target_label,
                                    cfg,
                                    thresholds=(0.1, 0.2),
                                    dilations=(0, 1),
                                    idx_to_pos=None,
                                    save_path=None,
                                    pdf=None,
                                    show_plot=True, 
                                    show_text_in_pdf=False
                                ):
    """
         Compare la sensitivuty of frac mask between different groups
         
         Is the greater importance located within 
         the figure an actual property of the XAI explanation, 
         or does it depend, in part, on the expansion of the mask?
         To answer this, we must distinguish between three quantities:
         Metric
         
         mask_fraction	How much of the image area is occupied by the mask ?
         mask_share	How much of the total importance from the XAI map falls within the mask ?
         
         focus_ratio	which importance is concentrated within the mask, relative to the mask's area ?
         
         target_label params:
         the localization of importance with respect to two different classes:
         pred_cnn: the extent to which the map highlights the regions that support the class predicted by the CNN.
         true: the extent to which the map highlights the regions that support the actual class.
            
    """

    rows = []

    for group, json_path in json_paths_by_group.items():
        # print(f"start group {group}")
        # print(f"start group {type(json_paths_by_group[group])}")
        # print(f"start group {json_paths_by_group[group]}")
        
        data = json.loads(Path(json_path).read_text(encoding="utf-8"))
        images = data.get("images", [])

        if not images:
            raise ValueError(f"Nessuna immagine trovata in {json_path}")

        for item in images:
            image_index = int(item["index"])

            # If avaialable used original ud to find the real positions
            # into x-data array
            if idx_to_pos is not None:
                if image_index not in idx_to_pos:
                    raise KeyError(
                        f"index={image_index} del gruppo {group} "
                        "non presente in idx_to_pos"
                    )
                position = int(idx_to_pos[image_index])
            else:
                # Valid only if the validation routine has been already running with success
                # and pos and original pos
                position = int(item["pos"])

            image = img28(position, X_data, size=cfg.IMAGE_SIZE)

            # if image_index not in xai_maps_by_group[group]:
            # if image_index not in json_paths_by_group[group]:
            #    raise KeyError(f"Mappe mancanti per index={image_index}, gruppo={group}")
            
            # image_maps = xai_maps_by_group[group][image_index]
            # It gets the maps from JSON
            maps_cnn = item["maps_cnn"]

            # Choice target to analyze with get 
            # so we avoid the error if the key not exist 
            # target_maps = maps_cnn[target_label]
            target_maps = maps_cnn.get(target_label)
            if not target_maps:
                if target_label == "true":
                    continue
                raise KeyError(f"Target {target_label!r} mancante per index={image_index}, gruppo={group}")
    
            
            # it gets the maps of different technique
            image_maps = { technique: values["map"]
                            for technique, values in target_maps.items()
                         }


            for technique, xai_map in image_maps.items():
            
                # It converts the map into numpy array
                if hasattr(xai_map, "detach"):
                    xai_map = xai_map.detach().cpu().numpy()

                xai_map = np.asarray(xai_map).squeeze()

                # get absolute value
                importance = np.abs(xai_map)

                # porting the map on the grid of the mask
                if importance.shape != image.shape:
                    importance = to_grid28(importance,cfg.DENSENET_SIZE)

                importance = np.asarray(importance).squeeze()

                if importance.shape != image.shape:
                    raise ValueError(f"Dimensioni incompatibili: mappa={importance.shape}, "
                                     f"maschera={image.shape}, index={image_index}"
                                    )

                total_importance = float(importance.sum())

                for threshold in thresholds:
                    for dilation in dilations:
                        mask = digit_mask(image, threshold, dilation)

                        if hasattr(mask, "detach"):
                            mask = mask.detach().cpu().numpy()

                        mask = np.asarray(mask).squeeze().astype(bool)


                        # mask_fraction = area fraction occupy by the mask
                        mask_fraction = float(mask.mean())
                        # importance value inside the mask
                        if total_importance > 1e-12:
                            mask_share = float(importance[mask].sum() / total_importance)
                        else:
                            mask_share = np.nan
                            
                        
                        # focus_ratio = relative importance compare to occupy area
                        if mask_fraction > 0 and np.isfinite(mask_share):
                            focus_ratio = mask_share / mask_fraction
                        else:
                            focus_ratio = np.nan
                            
                        rows.append({ "group": group,
                                      "technique": technique,
                                      "target" : target_label,
                                      "index": image_index,
                                      "threshold": threshold,
                                      "dilation": dilation,
                                      "mask_fraction": mask_fraction,
                                      "mask_share": mask_share,
                                      "focus_ratio": focus_ratio
                                  })

    for_image_df = pd.DataFrame(rows)

    metrics = [ "mask_fraction",
                "mask_share",
                "focus_ratio"
              ]
    
    summary_df = ( for_image_df
                  .groupby(["group", "threshold", "dilation" , "technique"])[metrics]
                  .agg(["mean","median", "std", "count"])
                  .reset_index()
              )
              
    # The difference is get on the same image
    # with the same tecnique and the same treshold
    paired_df = for_image_df.pivot_table( index=["group", "index", "technique", "threshold"],
                                            columns="dilation",
                                            values=metrics
                                        )

    paired_rows = []

    if 0 in dilations and 1 in dilations:

        for metric in metrics:

            col_0 = (metric, 0)
            col_1 = (metric, 1)

            if col_0 not in paired_df.columns or col_1 not in paired_df.columns:
                continue

            differences = paired_df[col_1] - paired_df[col_0]

            temp = differences.rename(f"delta_{metric}").reset_index()

            paired_rows.append(temp)

    if paired_rows:
        paired_df = paired_rows[0]

        for temp in paired_rows[1:]:
            paired_df = paired_df.merge( temp,
                                          on=["group", "index", "technique", "threshold"],
                                          how="outer"
                                       )

        paired_summary_df = ( paired_df
                              .groupby(["group", "technique", "threshold"])
                              .agg(["mean", "median", "std", "count"])
                              .reset_index()
                            )
    else:
        paired_summary_df = pd.DataFrame()

    groups = list(json_paths_by_group)
    ncols = 2
    # nrows = math.ceil(len(groups) / ncols)
    nrows = max(1, len(groups))

    fig, axes = plt.subplots( nrows,
                              len(metrics),
                              # figsize=(12, 4.5 * nrows),
                              figsize=(14.5, 4.8 * nrows),
                              squeeze=False,
                          )
                          
    metric_titles = { "mask_fraction": "Area occupata dalla maschera",
                      "mask_share": "Quota di importanza nella maschera",
                      "focus_ratio": "Concentrazione rispetto all'area"
                    }

    # 0 ocra/giallo (dilation=0)
    # 1 azzurro/turchese (dilation=1)
    dilation_styles = { 0: {"color": "#C9A227", "linestyle": "--"},  
                        1: {"color": "#1F8A9E", "linestyle": "-"},   
                        }

    try:

        for r, group in enumerate(groups):
    
            group_df = summary_df[summary_df["group"] == group]

            for c, metric in enumerate(metrics):

                ax = axes[r, c]

                for technique in group_df["technique"].unique():

                    technique_df = group_df[group_df["technique"] == technique]
                
                

                    for dilation in dilations:
                        # subset = group_df[group_df["dilation"] == dilation]
                        subset = technique_df[technique_df["dilation"] == dilation]

                        if subset.empty:
                            continue

                        style = dilation_styles.get(dilation, {})
                        ax.errorbar( subset["threshold"],
                                  subset[(metric, "mean")],
                                  yerr=subset[(metric, "std")].fillna(0),
                                  marker="o",
                                  capsize=3,
                                  color=style.get("color"),
                                  linestyle=style.get("linestyle", "-"),
                                  label=f"{technique}, dilation={dilation}"
                              )
                    
                              
                # ax.set_title(f"{group}-{target_label}\n{metric_titles[metric]}")
                # ax.set_xlabel("Threshold")
                # ax.set_ylabel(metric)
                # ax.set_xticks(list(thresholds))
                # ax.grid(True, alpha=0.3)
                # if r == 0 and c == 0:
                #    ax.legend(title="Tecnica e dilation",
                #                          bbox_to_anchor=(1.02, 1),
                #                          loc="upper left"
                #                            )
                        
                # label on alla axes, 
                # unique legend extern and margins 
                title = f"{group} ({target_label})\n{metric_titles[metric]}"
                ax.set_title(title, fontsize=10)

                ax.set_xlabel("Threshold")
                # ax.set_ylabel(metric_ylabels.get(metric, metric))
                ax.set_ylabel(metric)
                ax.set_xticks(list(thresholds))
                ax.grid(True, alpha=0.3)

                if r == 0 and c == len(metrics) - 1:
                    handles, labels = ax.get_legend_handles_labels()
                    uniq = dict(zip(labels, handles))
                    ax.legend(uniq.values(),
                                uniq.keys(),
                                title="Tecnica e dilatazione",
                                bbox_to_anchor=(1.03, 1.0),
                                loc="upper left",
                                frameon=True)

        # title = f"Sensibilità delle spiegazioni XAI alla dilatazione della maschera - {target_label}"
        # fig.suptitle(title)
        # fig.tight_layout()
        title = f"Sensibilità delle spiegazioni XAI alla dilatazione della maschera - {target_label}"
        fig.suptitle(title, fontsize=13, y=1.01)
        fig.tight_layout(rect=[0, 0, 0.86, 0.97])

        if save_path is not None:
            # fig.savefig(save_path, dpi=150, bbox_inches="tight")
            save_fig(fig,cfg,
                     f"{save_path}.png",
                     pdf=pdf, 
                     show_plot=show_plot,
                     dpi=150, 
                     bbox_inches="tight")
                     
            for_image_df.to_csv(f"{save_path}_images.csv",
                            index=False,
                            encoding="utf-8"
                        )

            summary_df.to_csv( f"{save_path}_summary.csv",
                            index=False,
                            encoding="utf-8"
                        )

            paired_df.to_csv( f"{save_path}_paired.csv",
                            index=False,
                            encoding="utf-8"
                        )
    
        if show_text_in_pdf and pdf is not None:
            text_to_pdf_page( pdf,title=title,text="COMMENTO DEL GRAFICO",show_plot=False)

    finally:
        plt.close(fig)
         
    return summary_df, paired_df, paired_summary_df

 


def check_csv_vs_json_mask_sens(csv_images_path, 
                                json_images_path, 
                                target_label,
                                threshold=0.1, 
                                dilation=1, 
                                tol=1e-6):
    """
        compare localization metrics: csv (attribution phase) 
        vs json (recomputed)
    """
    new = pd.read_csv(csv_images_path)          # <save>_images.csv from the _csv function
    old = pd.read_csv(json_images_path)         # <save>_images.csv from the _json function

    new = new[(new["target_name"] == target_label)
              & np.isclose(new["threshold"], threshold)
              & (new["dilation"] == dilation)]
    old = old[(old["target"] == target_label)
              & np.isclose(old["threshold"], threshold)
              & (old["dilation"] == dilation)]

    keys = ["group", "index", "technique"]
    m = old.merge(new, on=keys, suffixes=("_json", "_csv"), how="outer", indicator=True)

    print("righe solo json:", (m["_merge"] == "left_only").sum(),
          "| solo csv:", (m["_merge"] == "right_only").sum(),
          "| in comune:", (m["_merge"] == "both").sum())

    both = m[m["_merge"] == "both"]
    out = {}
    for c in ("mask_fraction", "mask_share", "focus_ratio"):
        d = (both[f"{c}_json"] - both[f"{c}_csv"]).abs()
        out[c] = {"max_diff": float(d.max()), "mean_diff": float(d.mean()),
                  "n_over_tol": int((d > tol).sum())}
        print(f"{c:14s} max {d.max():.2e}  media {d.mean():.2e}  oltre tol: {(d > tol).sum()}")
    return both, pd.DataFrame(out).T

def load_mask_csv(csv_source, required ):
    """
        path | list of paths | 
        DataFrame -> DataFrame (several runs are concatenated)
    """
    if isinstance(csv_source, pd.DataFrame):
        df = csv_source.copy()
    else:
        paths = [csv_source] if isinstance(csv_source, (str, Path)) else list(csv_source)
        df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Colonne mancanti nel csv: {sorted(missing)}")
    df = df.rename(columns={"mask_threshold": "threshold", "mask_dilation": "dilation"})
    n_comb = df[["threshold", "dilation"]].drop_duplicates().shape[0]
    if n_comb < 2:
        print("Il csv contiene una sola combinazione soglia/dilatazione: ")
        print("nessuna sensibilità da mostrare, solo un punto per curva.")
    return df


def plot_mask_sensitivity_frac_mask_csv(csv_source,
                                cfg,
                                groups=None,
                                save_path=None,
                                pdf=None,
                                show_plot=True,
                                show_text_in_pdf=False):
    """
        Mean mask area fraction for group, threshold and dilation, read from the csv
        (column mask_frac). The area does not depend on the technique, so the csv
        rows (one for technique) are reduced to one row for image.
        
        
        Nel main verificare la congruenza tra json file e csv file
        
    """
    df = load_mask_csv(csv_source, ["group", "index", "mask_frac",
                                     "mask_threshold", "mask_dilation"])
    for_image_df = (df.drop_duplicates(["group", "index", "threshold", "dilation"])
                      [["group", "index", "threshold", "dilation", "mask_frac"]]
                      .rename(columns={"mask_frac": "mask_fraction"}))

    summary_df = (for_image_df
                  .groupby(["group", "threshold", "dilation"])["mask_fraction"]
                  .agg(["mean", "std", "count"]).reset_index())

    groups = list(groups) if groups else list(dict.fromkeys(summary_df["group"]))
    thresholds = sorted(summary_df["threshold"].unique())
    dilations = sorted(summary_df["dilation"].unique())

    ncols = 2
    nrows = math.ceil(len(groups) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 4.5 * nrows), squeeze=False)
    axes = axes.ravel()
    try:
        for ax, group in zip(axes, groups):
            g = summary_df[summary_df["group"] == group]
            for dilation in dilations:
                s = g[g["dilation"] == dilation].sort_values("threshold")
                if s.empty:
                    continue
                ax.errorbar(s["threshold"], s["mean"], yerr=s["std"].fillna(0),
                            marker="o", capsize=4, label=f"dilation={dilation}")
            ax.set_title(group)
            ax.set_xlabel("Threshold")
            ax.set_ylabel("Frazione media di pixel selezionati")
            ax.set_xticks(thresholds)
            ax.grid(True, alpha=0.3)
            ax.legend(title="Dilation")
        for ax in axes[len(groups):]:
            ax.set_visible(False)

        title = "Sensibilità della frazione di maschera per gruppo"
        fig.suptitle(title)
        fig.tight_layout()
        if save_path is not None:
            save_fig(fig, cfg, save_path, pdf=pdf, show_plot=show_plot,
                     dpi=150, bbox_inches="tight")
        if show_text_in_pdf and pdf is not None:
            text_to_pdf_page(pdf, title=title, text="COMMENTO DEL GRAFICO", show_plot=False)
    finally:
        plt.close(fig)
    return summary_df


def plot_mask_sensitivity_all_csv(csv_source,
                                  target_label,
                                  cfg,
                                  groups=None,
                                  include_lr=False,
                                  save_path=None,
                                  pdf=None,
                                  show_plot=True,
                                  show_text_in_pdf=False):
    """
        mask_frac, mask_share and focus_ratio for group, technique, threshold and dilation,
        read from the csv (nothing is recomputed from the maps).
        target_label: "pred_cnn" or "true" (column target_name).
    """
    df = load_mask_csv(csv_source, ["group", "index", "model", "target_name", "technique",
                                     "mask_frac", "mask_share", "focus_ratio",
                                     "mask_threshold", "mask_dilation"])
    keep = df["model"].isin(["cnn", "lr"] if include_lr else ["cnn"])
    for_image_df = (df[keep & (df["target_name"] == target_label)]
                    .rename(columns={"mask_frac": "mask_fraction"})
                    [["group", "technique", "target_name", "index", "threshold",
                      "dilation", "mask_fraction", "mask_share", "focus_ratio"]]
                    .copy())
    if for_image_df.empty:
        raise ValueError(f"Nessuna riga nel csv per target={target_label!r}")

    metrics = ["mask_fraction", "mask_share", "focus_ratio"]
    keys = ["group", "technique", "threshold", "dilation"]

    summary_df = (for_image_df.groupby(keys)[metrics]
                  .agg(["mean", "median", "std", "count"]).reset_index())

    # paired difference dilation 1 - dilation 0 on the same image
    paired_df = pd.DataFrame()
    paired_summary_df = pd.DataFrame()
    if {0, 1} <= set(for_image_df["dilation"].unique()):
        pv = for_image_df.pivot_table(index=["group", "index", "technique", "threshold"],
                                      columns="dilation", values=metrics)
        paired_df = pd.concat({f"delta_{m}": pv[(m, 1)] - pv[(m, 0)] for m in metrics},
                              axis=1).reset_index()
        paired_summary_df = (paired_df
                             .groupby(["group", "technique", "threshold"])
                             [[f"delta_{m}" for m in metrics]]
                             .agg(["mean", "median", "std", "count"]).reset_index())

    groups = list(groups) if groups else list(dict.fromkeys(for_image_df["group"]))
    thresholds = sorted(for_image_df["threshold"].unique())
    dilations = sorted(for_image_df["dilation"].unique())
    metric_titles = {"mask_fraction": "Area occupata dalla maschera",
                     "mask_share": "Quota di importanza nella maschera",
                     "focus_ratio": "Concentrazione rispetto all'area"}
    dilation_styles = {0: {"color": "#C9A227", "linestyle": "--"},
                       1: {"color": "#1F8A9E", "linestyle": "-"}}

    fig, axes = plt.subplots(len(groups), len(metrics),
                             figsize=(14.5, 4.8 * len(groups)), squeeze=False)
    try:
        for r, group in enumerate(groups):
            g = summary_df[summary_df["group"] == group]
            for c, metric in enumerate(metrics):
                ax = axes[r, c]
                for technique in g["technique"].unique():
                    for dilation in dilations:
                        s = (g[(g["technique"] == technique) & (g["dilation"] == dilation)]
                             .sort_values("threshold"))
                        if s.empty:
                            continue
                        st = dilation_styles.get(dilation, {})
                        ax.errorbar(s["threshold"], s[(metric, "mean")],
                                    yerr=s[(metric, "std")].fillna(0),
                                    marker="o", capsize=3, color=st.get("color"),
                                    linestyle=st.get("linestyle", "-"),
                                    label=f"{technique}, dilation={dilation}")
                # per-axes formatting (inside the loop on purpose)
                ax.set_title(f"{group} ({target_label})\n{metric_titles[metric]}", fontsize=10)
                ax.set_xlabel("Threshold")
                ax.set_ylabel(metric)
                ax.set_xticks(thresholds)
                ax.grid(True, alpha=0.3)
                if r == 0 and c == len(metrics) - 1:
                    h, l = ax.get_legend_handles_labels()
                    uniq = dict(zip(l, h))
                    ax.legend(uniq.values(), uniq.keys(), title="Tecnica e dilatazione",
                              bbox_to_anchor=(1.03, 1.0), loc="upper left", frameon=True)

        title = f"Sensibilità delle spiegazioni XAI alla dilatazione della maschera - {target_label}"
        fig.suptitle(title, fontsize=13, y=1.01)
        fig.tight_layout(rect=[0, 0, 0.86, 0.97])
        if save_path is not None:
            save_fig(fig, cfg, f"{save_path}.png", pdf=pdf, show_plot=show_plot,
                     dpi=150, bbox_inches="tight")
            for_image_df.to_csv(f"{save_path}_images.csv", index=False, encoding="utf-8")
            summary_df.to_csv(f"{save_path}_summary.csv", index=False, encoding="utf-8")
            if not paired_df.empty:
                paired_df.to_csv(f"{save_path}_paired.csv", index=False, encoding="utf-8")
        if show_text_in_pdf and pdf is not None:
            text_to_pdf_page(pdf, title=title, text="COMMENTO DEL GRAFICO", show_plot=False)
    finally:
        plt.close(fig)
    return summary_df, paired_df, paired_summary_df
      
def plot_mask_metrics_all( cfg,
                          filename,
                          save_path=None,
                          target_name="true",
                          pdf=None,
                          show_plot=True, 
                          show_text_in_pdf=False
                          ):
    """
        The chart conveys three distinct pieces of information: 
        - the amount of space occupied by the mask (mask_frac), 
        - the proportion of importance that falls within the mask (mask_share)
        - the degree to which that importance is concentrated relative to the area (focus_ratio). 
        
        Call separetely target_name="true" by target_name="pred_cnn"
        it is better to generate a separate chart—setting 
        rather than combining both targets into a single figure.
        
    """
    df = pd.read_csv(filename)

    required = { "group", "index", "model", "target_name", "technique",
                  "mask_frac", "mask_share", "focus_ratio",
              }
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Colonne mancanti nel CSV: {sorted(missing)}")

    df = df[(df["model"] == "cnn") &
            (df["target_name"] == target_name)
           ].copy()

    if df.empty:
        raise ValueError(f"Nessun dato CNN trovato per target_name={target_name!r}")

    group_order = ["both_ok", "lr_ko_cnn_ok", "lr_ok_cnn_ko", "both_ko"]
    tech_order = ["gradcam", "integrated_gradients", "occlusion", "lime", "shap"]

    try:
        fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))

        # mask_frac è una proprietà della maschera, non della tecnica.
        mask_frac_df = df.drop_duplicates(subset=["group", "index", "target_name"])

        sns.pointplot(data=mask_frac_df,
                  x="group",
                  y="mask_frac",
                  order=group_order,
                  errorbar="sd",
                  capsize=0.1,
                  ax=axes[0],
              )
        axes[0].set_title("Frazione di pixel nella maschera")
        axes[0].set_xlabel("Gruppo")
        axes[0].set_ylabel("mask_frac")
        axes[0].tick_params(axis="x", rotation=20)

        for ax, metric, title in [ (axes[1], "mask_share", "Quota di importanza nella maschera"),
                                (axes[2], "focus_ratio", "Concentrazione rispetto all'area"),
                            ]:
            sns.pointplot(data=df,
                      x="group",
                      y=metric,
                      hue="technique",
                      order=group_order,
                      hue_order=tech_order,
                      errorbar="sd",
                      capsize=0.1,
                      ax=ax,
                  )
            ax.set_title(title)
            ax.set_xlabel("Gruppo")
            ax.set_ylabel(metric)
            ax.tick_params(axis="x", rotation=20)
            ax.legend(title="Tecnica")

        title = f"Metriche della maschera e delle spiegazioni — target={target_name}"
        fig.suptitle(title)
        fig.tight_layout()

        if save_path is not None:
            # fig.savefig(save_path, dpi=150, bbox_inches="tight")
            save_fig(fig,cfg,
                     save_path,
                     pdf=pdf, 
                     show_plot=show_plot,
                     dpi=150, 
                     bbox_inches="tight")

        # if show_plot:
        #    plt.show()
            
        if show_text_in_pdf and pdf is not None:
            text_to_pdf_page( pdf,title=title,text="COMMENTO DEL GRAFICO",show_plot=False)
        
    finally:
        plt.close(fig) 
        
    
                             
def plot_masks_for_image (  json_path,
                            item,
                            idx_to_pos,
                            X_data,
                            cfg,
                            masks,
                            thresholds=(0.1, 0.2),
                            dilations=(0, 1),
                            save_path=None,
                            thickness="",
                            pdf=None,
                            show_plot=True, 
                            show_text_in_pdf=False
                        ):
    """
        This function views the original image with mask overlaps
        for every pair of threshold and dilation.
    """

    image_index = int(item["index"])
    
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    images = data.get("images", [])

    item_check = next( (row for row in images 
                            if int(row["index"]) == int(image_index)),
                                None,
                )
                
    if item_check is None:
        raise KeyError(f"Indice immagine {image_index} non trovato in {json_path}")

    # position = int(item["pos"])
    # image = img28(position, X_data, size=cfg.IMAGE_SIZE)
    # In this way, we don't depend on the assumption that the position 
    # in the CNN dataset coincides with the position in the LR array. 
    # The JSON position remains useful for verifying the CNN dataset; `
    # idx_to_pos_lr provides the correct position for X_val_lr.
    position = int(idx_to_pos[image_index])
    image = img28(position, X_data, size=cfg.IMAGE_SIZE)
    
    if hasattr(image, "detach"):
        image = image.detach().cpu().numpy()

    image = np.asarray(image).squeeze()

    configurations = [ (threshold, dilation)
                        for threshold in thresholds
                            for dilation in dilations
                    ]

    fig, axes = plt.subplots( 1,len(configurations),figsize=(4 * len(configurations), 4),squeeze=False,)
    axes = axes.ravel()

    try:
        for ax, (threshold, dilation) in zip(axes, configurations):
            key = (int(image_index), threshold, dilation)

            if key not in masks:
                raise KeyError( f"Maschera non trovata per index={image_index}, "
                              f"threshold={threshold}, dilation={dilation}. "
                              "Verifica che thresholds e dilations siano gli stessi "
                              "usati in plot_mask_sensitivity."
                          )

            mask = np.asarray(masks[key]).squeeze().astype(bool)

            if mask.shape != image.shape:
                raise ValueError(f"Shape immagine {image.shape} diversa da quella della "
                                 f"maschera {mask.shape} per {key}"
                                )

            ax.imshow(image, cmap="gray")
            overlay = np.ma.masked_where(~mask, mask)
            ax.imshow(overlay, cmap="Reds", alpha=0.45, vmin=0, vmax=1)

            ax.set_title(f"Img {thickness} thres={threshold}, dil={dilation}\n"
                         f"Media Maschera = {mask.mean():.3f}"
                        )
            ax.axis("off")

        title = f"Maschere per immagine index={image_index}"
        fig.suptitle(title,
                    fontsize=14,
                    )
        fig.tight_layout()

        if save_path is not None:
            save_fig(fig,cfg,
                     save_path,
                     pdf=pdf, 
                     show_plot=show_plot,
                     dpi=150, 
                     bbox_inches="tight")

        # plt.show()
        if show_text_in_pdf and pdf is not None:
            text_to_pdf_page( pdf,title=title,text="COMMENTO DEL GRAFICO",show_plot=False)
        
    
    finally:
        plt.close(fig) 

   
"""
        The graph relates two different aspects of the agreement between maps. 
        Spearman measures the similarity in the ranking of importance across the entire map; 
        top-k IoU measures the degree of overlap among the most important pixels. 
        Each point represents a pair of maps compared for the same image and the same target.

        comparisons: list of dict, one for comparison.
        Every dict have to keep:
        index, pair, spearman_abs, iou_top
        
        for each image, we have two possible comparisons:
        - target="pred_cnn": We compare XAI maps that explain the class predicted by the CNN.
        - target="true": We compare XAI maps that explain the actual (ground-truth) class.
        These are two distinct experiments. 
        If we combine them in the same scatter plot, we risk confusing the results.

        For example, a pair of techniques might show high agreement when explaining 
        the predicted class, but low agreement when explaining the actual class.
        
        For 'xai' the comparison is between 2 xai mapa
        For 'lr_cnn' the comparison is between a maps produced by CNN and the other from Logistic Regression.
    """ 
def plot_spearman_vs_iou(cfg,
                         title,
                         comparisons, 
                         only_techniques=None,
                         comparison_mode="xai",
                         save_path=None,
                         pdf=None,
                         show_plot=True, 
                         show_text_in_pdf=False ):
    
    
    df = pd.DataFrame(comparisons)

    required = {"index", "spearman_abs", "iou_top"}
    
    if comparison_mode == "xai":
        required.add("pair")
    elif comparison_mode == "cnn_lr":
        required.add("technique_cnn")
        # required.add("spearman_in_mask")
        # required.add("n_mask_pixels")
        # required.add("iou_top_in_mask") 
    else:
        raise ValueError("comparison_mode deve essere 'xai' oppure 'cnn_lr'")
        
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Campi mancanti in comparisons: {sorted(missing)}")

    df = df.dropna(subset=["spearman_abs", "iou_top"])

    if only_techniques:
        col = "technique_cnn" if comparison_mode == "cnn_lr" else None
        if col:
            df = df[df[col].isin(only_techniques)]
        
    if df.empty:
        raise ValueError("Nessun confronto valido da visualizzare")

    # start adding 2 subplot
    # pred_cnn have to be alwais while true is for only error on predict
    targets = ( sorted(df["target"].dropna().unique())
                      if "target" in df.columns
                      else [None]
                  )

    if not targets:
        raise ValueError("Nessun target valido trovato")
      
    fig = None
    # end adding 2 subplot
    
    try:

        fig, axes = plt.subplots( 1,
                                  len(targets),
                                  figsize=(8 * len(targets), 6),
                                  squeeze=False
                              )

        axes = axes.ravel()
        
        # scatter 1
        for i, target in enumerate(targets):
            ax = axes[i]

            df_plot = ( df[df["target"] == target]
                            if target is not None
                            else df
                        )

            if comparison_mode == "xai":

                sns.scatterplot( data=df_plot,
                                x="spearman_abs",
                                y="iou_top",
                                hue="pair",
                                alpha=0.8,
                                s=70,
                                ax=ax
                            )

                legend_title = "Coppia di tecniche"

            else:  # CNN vs LR

                sns.scatterplot( data=df_plot,
                                x="spearman_abs",
                                y="iou_top",
                                hue="technique_cnn",  # MODIFICA 6
                                alpha=0.8,
                                s=70,
                                ax=ax
                            )

                legend_title = "Tecnica CNN vs LR"

            # Title single subplot
            if target is not None:
                ax.set_title(f"{title} — target={target}")
            else:
                ax.set_title(title)
                
            ax.set_xlabel("Spearman tra magnitudini delle mappe")
            ax.set_ylabel("IoU tra pixel top-k")
            ax.set_xlim(-1, 1)
            ax.set_ylim(0, 1)
            ax.grid(True, alpha=0.3)
            
            ax.legend( title=legend_title,
                      bbox_to_anchor=(1.02, 1),
                      loc="upper left"
                  )
        
        
        # scatter 2
        has_mask = (comparison_mode == "cnn_lr"
            and df["spearman_in_mask"].notna().any())
        ncols = len(targets) * (2 if has_mask else 1)
        fig, axes = plt.subplots(1, ncols, figsize=(8 * ncols, 6), squeeze=False)
        axes = axes.ravel()

        k = 0
        for target in targets:
            df_t = df[df["target"] == target] if target is not None else df
            views = [("spearman_abs", "iou_top", "immagine intera")]
            if has_mask:
                views.append(("spearman_in_mask", "iou_top_in_mask", "dentro la cifra"))
            for xcol, ycol, lab in views:
                ax = axes[k]; k += 1
                d = df_t.dropna(subset=[xcol, ycol])
        
                sns.scatterplot(data=d, x=xcol, y=ycol,
                            hue="technique_cnn" if comparison_mode == "cnn_lr" else "pair",
                            alpha=0.8, s=70, ax=ax)
                        
                ax.set_title(f"{title} - target={target} - {lab}")
                ax.set_xlabel(xcol); ax.set_ylabel(ycol)
                ax.set_xlim(-1, 1); ax.set_ylim(0, 1); ax.grid(True, alpha=0.3)
                ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
            
        # Unique legend for both panel
        # handles, labels = axes[0].get_legend_handles_labels()
        fig.tight_layout()
        
        if save_path is not None:
            save_fig(fig,cfg,
                     f"{save_path}.png",
                     pdf=pdf, 
                     show_plot=show_plot,
                     dpi=150, 
                     bbox_inches="tight")
            df.to_csv(f"{save_path}.csv", index=False, encoding="utf-8")

        if show_text_in_pdf and pdf is not None:
            text_to_pdf_page( pdf,title=title,text="COMMENTO DEL GRAFICO",show_plot=False)
        
    finally:
        plt.close(fig) 
        
    return df
    
    
def plot_xai_comparison_statistics( cfg,
                                    title,
                                    _csv_path=None,
                                    save_path=None,
                                    pdf=None,
                                    show_plot=True, 
                                    show_text_in_pdf=False):
    """
         This functions reads the csv file that is written 
         by metrics xai function
         
         Spearman Mean: Average agreement in the ranking of importance.
         Spearman Median: Typical agreement, less influenced by extreme values.
         Spearman Std: Variability in agreement.
         Spearman IQR: Dispersion of the central 50%.
         IoU Mean: Average overlap of top-k regions.
         IoU Median: Typical overlap.
         IoU Std: Variability in overlap.
         IoU IQR: Dispersion of the central 50%.

         Note: For standard deviation and IQR, higher values
         do not indicate greater agreement, but rather greater variability across images.

    """
    
    if _csv_path is None:
        raise ValueError(f"File csv non passato in input")    
    
    df = pd.read_csv(_csv_path)

    # Order of target 
    targets = ["pred_cnn", "true"]
    targets = [t for t in targets if t in df["target"].unique()]

    # pairs of teqnique
    pairs = df["pair"].drop_duplicates().tolist()

    # labels more readable
    pair_labels = [ p.replace("_", " ").replace(" vs ", "\nvs\n")
                        for p in pairs ]

    # Statistics to show:
    # (title, col Spearman, col IoU)
    statistics = [ ("Media", "spearman_mean", "iou_mean"),
                   ("Mediana", "spearman_median", "iou_median"),
                   ("Deviazione standard", "spearman_std", "iou_std"),
                   ("IQR (Q75 - Q25)", "spearman_IQR", "iou_IQR"),
                ]

    fig, axes = plt.subplots( nrows=2,
                              ncols=4,
                              figsize=(22, 10),
                              squeeze=False
                          )

    x = np.arange(len(pairs))
    width = 0.35

    try:
        for col, (stat_name, spearman_col, iou_col) in enumerate(statistics):

            for row, (metric_name, value_col) in enumerate([("Spearman", spearman_col),
                                                        ("IoU", iou_col)]):
                ax = axes[row, col]

                for j, target in enumerate(targets):

                    subset = ( df[df["target"] == target]
                               .set_index("pair")
                               .reindex(pairs)
                             )

                    values = subset[value_col].to_numpy(dtype=float)

                    offset = ( j - (len(targets) - 1) / 2 ) * width

                    # row 0 haa "Spearman" on axis y and row 1 has "IoU"
                    ax.bar( x + offset,
                        values,
                        width=width,
                        label=target
                      )

                ax.set_title(f"{metric_name} - {stat_name}")
                ax.set_xticks(x)
                ax.set_xticklabels(pair_labels,
                              rotation=35,
                              ha="right",
                              fontsize=8
                          )

                ax.grid(axis="y", alpha=0.3)
                ax.set_axisbelow(True)

                if col == 0:
                    ax.set_ylabel(metric_name)

        # Main Title
        fig.suptitle( title,
                fontsize=16,
                fontweight="bold"
                )

        # Main Legend 
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend( handles,
                labels,
                title="Target",
                loc="upper right",
                bbox_to_anchor=(0.99, 0.96)
            )

        fig.tight_layout(rect=[0, 0, 0.96, 0.93])

        if save_path is not None:
            save_fig(fig,cfg,
                     f"{save_path}.png",
                     pdf=pdf, 
                     show_plot=show_plot,
                     dpi=150, 
                     bbox_inches="tight")
        
            if show_text_in_pdf and pdf is not None:
                text_to_pdf_page( pdf,title=title,text="COMMENTO DEL GRAFICO",show_plot=False)
            
        
    finally:
        plt.close(fig) 
            
            
def plot_cnn_lr_comparison_statistics(cfg,                            
                                      title,
                                      only_techniques=None,
                                      _csv_path=None,
                                      save_path=None,
                                      pdf=None,
                                      show_plot=True,
                                      show_text_in_pdf=False):
    """
        Bar plots of the summary statistics of the CNN vs LR agreement.
        Rows: Spearman, IoU (+ in-mask versions if present). Columns: mean, median, std, IQR.
    """
    if _csv_path is None:
        raise ValueError("File csv non passato in input")

    df = pd.read_csv(_csv_path)
    if only_techniques:
        df = df[df["pair"].str.contains("|".join(only_techniques))]
    if df.empty:
        raise ValueError("Nessun dato da visualizzare dopo il filtro")

    targets = [t for t in ("pred_cnn", "true") if t in df["target"].unique()]
    pairs = df["pair"].drop_duplicates().tolist()
    pair_labels = [p.replace("_", " ").replace(" vs ", "\nvs\n") for p in pairs]

    metrics = [("Spearman", "spearman"), ("IoU", "iou")]
    if "spearman_in_mask_mean" in df.columns:
        metrics += [("Spearman in-mask", "spearman_in_mask"),
                    ("IoU in-mask", "iou_in_mask")]
    stat_suffix = [("Media", "mean"), ("Mediana", "median"),
                   ("Deviazione standard", "std"), ("IQR (Q75 - Q25)", "IQR")]

    x = np.arange(len(pairs))
    width = 0.8 / max(len(targets), 1)

    fig, axes = plt.subplots(len(metrics), len(stat_suffix),
                             figsize=(22, 5 * len(metrics)), squeeze=False)
    try:
        for col, (stat_name, suf) in enumerate(stat_suffix):
            for row, (metric_name, prefix) in enumerate(metrics):
                ax = axes[row, col]
                value_col = f"{prefix}_{suf}"

                for j, target in enumerate(targets):
                    subset = (df[df["target"] == target]
                              .set_index("pair").reindex(pairs))
                    if value_col not in subset.columns:
                        continue
                    offset = (j - (len(targets) - 1) / 2) * width
                    ax.bar(x + offset, subset[value_col].to_numpy(dtype=float),
                           width=width, label=target)

                ax.set_title(f"{metric_name} - {stat_name}")
                ax.set_xticks(x)
                ax.set_xticklabels(pair_labels, rotation=35, ha="right", fontsize=8)
                ax.grid(axis="y", alpha=0.3)
                ax.set_axisbelow(True)
                if col == 0:
                    ax.set_ylabel(metric_name)

        fig.suptitle(title, fontsize=16, fontweight="bold")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, title="Target",
                   loc="upper right", bbox_to_anchor=(0.99, 0.96))
        fig.tight_layout(rect=[0, 0, 0.96, 0.93])

        if save_path is not None:
            save_fig(fig, cfg, f"{save_path}.png", pdf=pdf,
                     show_plot=show_plot, dpi=150, bbox_inches="tight")
            if show_text_in_pdf and pdf is not None:
                text_to_pdf_page(pdf, title=title,
                                 text="COMMENTO DEL GRAFICO", show_plot=False)
    finally:
        plt.close(fig)
                    
def plot_paired_bootstrap_comparisons( cfg,
                                      ci_gain,
                                      ci_auc,
                                      group_order=("both_ok", "lr_ko_cnn_ok", "lr_ok_cnn_ko", "both_ko"),
                                      target_order=("pred_cnn", "true"),
                                      save_path=None,
                                      pdf=None,
                                      show_plot=True, 
                                      show_text_in_pdf=False
                                  ):
    """
      View paired differences between SHAP and other techniques,
      with bootstrap confidence intervals.
      Positive values favor SHAP.
      
      For each group and target, compare SHAP against another technique using the same samples. 
      The bootstrapping process must resample the images as pairs: 
      if an image is selected, both its SHAP value and the value from the comparison technique 
      are included. This preserves the pairing, allowing for the estimation of a confidence interval 
      for the mean difference.

      To ensure the sign is intuitive, we define the difference such that a positive value favors SHAP:

      for del_gain: SHAP - other_technique — a higher value is better (relative to a random baseline);
      for del_auc: other_technique - SHAP — a lower AUC indicates a more effective deletion.
       In our case, both differences share the same sign, 
       because del_gain = random_auc - del_auc; 
       and the random component—which is common to both techniques for any given sample—cancels 
       is out during the comparison.
    """

    ci = pd.concat([ci_gain, ci_auc], ignore_index=True)

    required = { "group",
                "target_name",
                "metric",
                "comparison",
                "mean_difference_favoring_shap",
                "ci_2.5%",
                "ci_97.5%",
                "n_paired"
            }
    missing = required - set(ci.columns)
    if missing:
        raise ValueError(f"Colonne mancanti: {sorted(missing)}")

    metric_order = ["del_gain", "del_auc"]
    technique_order = [ "gradcam",
                        "integrated_gradients",
                        "occlusion",
                        "lime",
                    ]

    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec( nrows=3,
                            ncols=2,
                            height_ratios=[1, 1, 0.55],
                        )

    axes = np.array([[fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])],
                    [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])],
                    ])

    table_ax = fig.add_subplot(gs[2, :])
    table_ax.axis("off")
    
    try:
        for row_idx, target in enumerate(target_order):
            for col_idx, metric in enumerate(metric_order):
                ax = axes[row_idx, col_idx]

                subset = ci[ (ci["target_name"] == target)
                              & (ci["metric"] == metric)
                          ].copy()

                if subset.empty:
                    ax.set_visible(False)
                    continue

                subset["technique"] = ( subset["comparison"]
                                        .str.replace("shap vs ", "", regex=False)
                                    )

                groups = [ group for group in group_order
                            if group in set(subset["group"])
                        ]

                techniques = [ technique for technique in technique_order
                                  if technique in set(subset["technique"])
                              ]

                x_positions = np.arange(len(groups))
                width = 0.8 / max(len(techniques), 1)
                offsets = ( np.arange(len(techniques)) - (len(techniques) - 1) / 2 ) * width

                for tech_idx, technique in enumerate(techniques):
                    tech_data = (subset[subset["technique"] == technique].set_index("group"))

                    present_groups = [
                        group for group in groups
                        if group in tech_data.index
                    ]
                    if not present_groups:
                        continue

                    x = np.array([ x_positions[groups.index(group)] + offsets[tech_idx]
                                    for group in present_groups
                                    ])

                    means = np.array([ tech_data.loc[group, "mean_difference_favoring_shap"]
                                            for group in present_groups
                                    ])
                    lower = np.array([ tech_data.loc[group, "ci_2.5%"]
                                        for group in present_groups
                                    ])
                    upper = np.array([ tech_data.loc[group, "ci_97.5%"]
                                        for group in present_groups
                                    ])

                    yerr = np.vstack([ means - lower,
                                        upper - means,
                                    ])
                                    
                                    
                    ns = np.array([tech_data.loc[group, "n_paired"]
                                  for group in present_groups
                              ])

                    ax.errorbar(
                        x,
                        means,
                        yerr=yerr,
                        fmt="o",
                        capsize=4,
                        label=technique,
                    )
                    
                    for xi, upper_ci, n in zip(x, upper, ns):
                        ax.annotate( f"n={int(n)}",
                                      xy=(xi, upper_ci),
                                      xytext=(0, 4),
                                      textcoords="offset points",
                                      ha="center",
                                      va="bottom",
                                      fontsize=7,
                                  )
                    
                ax.axhline(0, color="black", linestyle="--", linewidth=0.9)
                ax.set_xticks(x_positions)
                ax.set_xticklabels(groups, rotation=15)
                ax.set_title(f"{metric} — target={target}")
                ax.set_xlabel("Gruppo")
                ax.set_ylabel("Differenza orientata a favore di SHAP")
                ax.grid(True, axis="y", alpha=0.3)
                ax.legend(title="Confronto con SHAP")
                ax.margins(y=0.18)


        # the countere are the same for del_auc and del_gain .
        # Using a single table derived from dataframe del_gain
        counts = ci_gain.pivot_table( index=["target_name", "group"],
                                            columns="comparison",
                                            values="n_paired",
                                            aggfunc="first",
                                        )

        
        comparison_order = [ "shap vs gradcam",
                              "shap vs integrated_gradients",
                              "shap vs occlusion",
                              "shap vs lime",
                          ]

        # Mantiene solo le combinazioni effettivamente presenti.
        rows = [ (target, group)
                  for target in target_order
                    for group in group_order
                        if (target, group) in counts.index
              ]
        counts = counts.reindex(index=pd.MultiIndex.from_tuples(rows, 
                                                                names=["target_name", 
                                                                        "group"]
                                                                )
                                )

        columns = [c for c in comparison_order if c in counts.columns]
        cell_text = [ 
                        [ "—" if pd.isna(value) else str(int(value))
                                    for value in counts.loc[row, columns].tolist()
                        ]
                        for row in counts.index
                    ]

        row_labels = [f"{target} / {group}" for target, group in counts.index]
        col_labels = [c.replace("shap vs ", "SHAP vs ") for c in columns]

        table_ax.table( cellText=cell_text,
                        rowLabels=row_labels,
                        colLabels=col_labels,
                        cellLoc="center",
                        rowLoc="center",
                        loc="center",
                        )

        table_ax.set_title("Numero di campioni appaiati per confronto", pad=8)
        fig.suptitle( "Confronti appaiati SHAP vs altre tecniche — IC bootstrap 95%",y=0.97)
        fig.subplots_adjust( left=0.08,
                            right=0.99,
                            top=0.92,
                            bottom=0.04,
                            hspace=0.45,
                            wspace=0.25,
                        )
        
        if save_path is not None:
            save_fig(fig,cfg,
                     save_path,
                     pdf=pdf, 
                     show_plot=show_plot,
                     dpi=150, 
                     bbox_inches="tight")
        
        if show_text_in_pdf and pdf is not None:
            text_to_pdf_page( pdf,
                             title=f"{metric} — target={target}",
                             text="COMMENTO DEL GRAFICO",show_plot=False)

    finally:
        plt.close(fig)
        
  
def load_ig_records(json_paths):
    """
        one or more stage2_compare1_results_<group>.json -> DataFrame, one row per image
    """
    if isinstance(json_paths, (str, Path)):
        json_paths = [json_paths]
    recs = []
    for p in json_paths:
        res = json.loads(Path(p).read_text(encoding="utf-8"))
        for img in res.get("images", []):
            err = img.get("ig_error", img.get("ig_completeness_error"))
            if err is None:
                continue
            recs.append({"index": img["index"],
                         "group": res.get("group"),
                         "target": img.get("target_name", "pred_cnn"),
                         "error": err,
                         "unreliable": img.get("ig_unreliable")})
    return pd.DataFrame(recs)
          
def plot_ig_completeness_errors_old(cfg,
                                json_path,
                                threshold,
                                save_path=None,
                                pdf=None,
                                show_plot=True, 
                                show_text_in_pdf=False
                            ):
    """
        The completeness_error how much the attribution is near to the difference 
        between the output's model on image and one of baseline. 
        It's not a demostration that the sia semantic correctly and that show the importance area
        
        Gli indici delle immagini non hanno un ordine con significato, 
        quindi lo scatter è difficile da leggere. 
        Un boxplot o uno strip plot per gruppo con la linea della soglia dice di più.
        
    """

    
    result_df = load_ig_records(json_path)      # path or list of paths
    if result_df.empty:
        return None , None
    
    # filter on record CNN
    if "model" in df.columns:
        df = df[df["model"] == "cnn"].copy()

    if "technique" in df.columns:
        df = df[df["technique"] == "integrated_gradients"].copy()

    records = []

    # a pair of col for target
    for _, row in df.iterrows():

        records.append({ "index": row["index"],
                        "group": row["group"],
                        "target": row["target_name"],
                        "error": row["ig_error"],
                        "unreliable": row["ig_unreliable"]
                    })

    result_df = pd.DataFrame(records)

    if result_df.empty:
        return  None , None

    result_df["error"] = pd.to_numeric(result_df["error"],errors="coerce")

    result_df = result_df.dropna(subset=["error"])

    if result_df.empty:
        return  None , None

    # Converte anche eventuali stringhe "True"/"False" del CSV
    def parse_bool(value):
        if pd.isna(value):
            return None
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if str(value).strip().lower() in ("true", "1", "yes"):
            return True
        if str(value).strip().lower() in ("false", "0", "no"):
            return False
        return None

    
    
    parsed_unreliable = result_df["unreliable"].apply(parse_bool)
    miss_flag = parsed_unreliable.isna()
    parsed_unreliable = parsed_unreliable.where(~miss_flag,
                                                result_df["error"] > threshold,
                                            )
    result_df["unreliable"] = parsed_unreliable.astype(bool)

    # if there is not error over the theshold not visualize
    if not result_df["unreliable"].any():
        return  None , None

    targets = [t for t in ("pred_cnn", "true")
                    if t in result_df["target"].unique()
                ]
                
    if not targets:
        return  None , None
      
    fig, axes = plt.subplots(1,
                            len(targets),
                            figsize=(8 * len(targets), 5),
                            squeeze=False
                        )
                                
    try:
                       
        for i, target in enumerate(targets):

            ax = axes[0, i]
            subset = result_df[result_df["target"] == target].copy()

            for group in sorted(subset["group"].unique()):
                group_df = subset[subset["group"] == group]
                ok_df = group_df[~group_df["unreliable"]]

                ko_df = group_df[ group_df["unreliable"]]

                ax.scatter( ok_df["index"],
                            ok_df["error"],
                            label=f"{group} - OK",
                            marker="o",
                            alpha=0.75
                        )

                ax.scatter( ko_df["index"],
                            ko_df["error"],
                            label=f"{group} - KO",
                            marker="X",
                            color="red",
                            s=90
                        )

            ax.axhline( threshold,
                        color="black",
                        linestyle="--",
                        label=f"Threshold = {threshold:g}"
                    )

            ax.set_title(f"Integrated Gradients - {target}")
            ax.set_xlabel("Image index")
            ax.set_ylabel("Completeness error")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)

        fig.suptitle("Integrated Gradients - Completeness error analysis")
        fig.tight_layout()

        if save_path is not None:
            save_fig(fig,
                     cfg,
                     save_path,
                     pdf=pdf, 
                     show_plot=show_plot,
                     dpi=300, 
                     bbox_inches="tight")
        
        if show_text_in_pdf and pdf is not None:
             text_to_pdf_page( pdf,
                               title="Integrated Gradients - Completeness error analysis",
                               text="COMMENTO DEL GRAFICO",show_plot=False)

    finally:
        plt.close(fig)
        
    # Statistiche descrittive per gruppo e target
    summary = ( result_df
              .groupby(["group", "target"])["error"]
              .agg(
                  count="count",
                  mean="mean",
                  median="median",
                  std="std",
                  q1=lambda x: x.quantile(0.25),
                  q3=lambda x: x.quantile(0.75)
              )
              .reset_index()
            )
    
    summary["IQR"] = summary["q3"] - summary["q1"]

    return result_df, summary
  

                              
def plot_ig_completeness_errors(cfg,
                                json_path,
                                threshold,
                                group_order=("both_ok", "lr_ko_cnn_ok", "lr_ok_cnn_ko", "both_ko"),
                                log_y=False,
                                save_path=None,
                                pdf=None,
                                show_plot=True,
                                show_text_in_pdf=False):
    """
        Integrated Gradients completeness error, boxplot for group (one panel for target).
        The completeness error measures how close the sum of the attributions is to
        F(x) - F(baseline). It is a numerical check of the method, not a proof that
        the map is semantically correct.
        
        Con errori che variano di ordini di grandezza (ad esempio 0.001 contro 0.04), prova log_y=True.
        Ho aggiunto max e n_over al riepilogo, così vedi subito quante immagini superano la soglia.
        threshold=0.05 è il valore che avevo proposto: scegli e dichiara tu quello da usare

    """                         
    result_df = load_ig_records(json_path)          # path or list of paths
    if result_df.empty:
        return None, None

    result_df["error"] = pd.to_numeric(result_df["error"], errors="coerce")
    result_df = result_df.dropna(subset=["error"]).copy()
    if result_df.empty:
        return None, None

    # unreliable: use the saved flag if present, otherwise the threshold
    def parse_bool(v):
        if pd.isna(v):
            return None
        s = str(v).strip().lower()
        return True if s in ("true", "1", "yes") else False if s in ("false", "0", "no") else None

    flag = result_df["unreliable"].apply(parse_bool)
    flag = flag.where(flag.notna(), result_df["error"] > threshold)
    result_df["unreliable"] = flag.astype(bool)

    targets = [t for t in ("pred_cnn", "true") if t in result_df["target"].unique()]
    if not targets:
        return result_df, None

    groups = [g for g in group_order if g in set(result_df["group"])]
    groups += [g for g in sorted(set(result_df["group"])) if g not in groups]
    rng = np.random.default_rng(0)                  # fixed jitter

    fig, axes = plt.subplots(1, len(targets), figsize=(7 * len(targets), 5), squeeze=False)
    try:
        for i, target in enumerate(targets):
            ax = axes[0, i]
            sub = result_df[result_df["target"] == target]
            data = [sub.loc[sub["group"] == g, "error"].values for g in groups]

            ax.boxplot(data, positions=range(len(groups)), widths=0.5,
                       showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor="0.9"),
                       medianprops=dict(color="black", lw=2))

            for k, g in enumerate(groups):
                gd = sub[sub["group"] == g]
                xs = k + rng.uniform(-0.15, 0.15, len(gd))
                bad = gd["unreliable"].values
                ax.scatter(xs[~bad], gd["error"].values[~bad], s=20,
                           c="tab:green", alpha=0.8, label="OK" if k == 0 else None)
                ax.scatter(xs[bad], gd["error"].values[bad], s=60, marker="X",
                           c="red", label="over threshold" if k == 0 else None)

            ax.axhline(threshold, color="black", ls="--", lw=1,
                       label=f"threshold = {threshold:g}")
            ax.set_xticks(range(len(groups)),
                          [f"{g}\n(n={len(d)})" for g, d in zip(groups, data)], fontsize=8)
            if log_y:
                ax.set_yscale("log")
            ax.set_ylabel("Completeness error")
            ax.set_title(f"Integrated Gradients - {target}")
            ax.grid(axis="y", alpha=0.3)
            ax.legend(fontsize=8)

        fig.suptitle("Integrated Gradients - Completeness error (box: Q1-Q3, line: median)")
        fig.tight_layout()

        if save_path is not None:
            save_fig(fig, cfg, save_path, pdf=pdf, show_plot=show_plot,
                     dpi=300, bbox_inches="tight")

        if show_text_in_pdf and pdf is not None:
            text_to_pdf_page(pdf,
                             title="Integrated Gradients - Completeness error analysis",
                             text="COMMENTO DEL GRAFICO", show_plot=False)
    finally:
        plt.close(fig)

    summary = (result_df.groupby(["group", "target"])["error"]
               .agg(count="count", mean="mean", median="median", std="std",
                    q1=lambda x: x.quantile(0.25),
                    q3=lambda x: x.quantile(0.75),
                    max="max",
                    n_over=lambda x: int((x > threshold).sum()))
               .reset_index())
    summary["IQR"] = summary["q3"] - summary["q1"]
    return result_df, summary
    
    
def plot_stability_group(cfg,
                        json_path, 
                         save_path=None, 
                         target="pred_cnn",
                         tech_names=("lime", "shap"), 
                         log_rel=False, 
                         pdf=None,
                         show_plot=True, 
                         show_text_in_pdf=False):
    """
        plot stability for each group
    """
    res = json.loads(Path(json_path).read_text(encoding="utf-8"))
    stab = res.get("stability_cnn", {}).get(target, {})
    techs = [t for t in tech_names if t in stab]

    fig = plt.figure(figsize=(16, 5)) 
    try:
        
        if not techs:
            ax = fig.subplots()
            ax.text(0.5, 0.5, f"no stability data for '{target}'", ha="center")
            ax.axis("off")
            return fig

        ax1, ax2, ax3 = fig.subplots(1, 3)
        thr = stab[techs[0]].get("threshold_rel")
        x = np.arange(len(techs))
        rng = np.random.default_rng(0)                      # fixed jitter

        def items_of(t):
            return stab[t].get("for_image") or stab[t].get("per_image") or []

        # 1) aggregates
        w = 0.25
        for j, (key, col) in enumerate((("mean_rel_diff", "tab:blue"),
                                        ("median_rel_diff", "tab:green"),
                                        ("max_rel_diff", "tab:red"))):
            vals = [stab[t][key] for t in techs]
            bars = ax1.bar(x + (j - 1) * w, vals, w, label=key, color=col)
            for b, v in zip(bars, vals):
                ax1.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}",
                         ha="center", va="bottom", fontsize=7)
        if thr is not None:
            ax1.axhline(thr, color="k", ls="--", lw=1, label=f"threshold {thr}")
        ax1.set_xticks(x, [f"{t.upper()}\nok {stab[t]['n_ok']}/{stab[t]['n']}"
                           f"\nalt seed {stab[t]['alt_seed']}" for t in techs])
        ax1.set_ylabel("relative diff = max|a-b| / max|a|")
        ax1.set_title("Aggregates", fontsize=10)
        ax1.legend(fontsize=7)

        # 2) for image: relative diff
        for i, t in enumerate(techs):
             it = items_of(t)
             v = np.array([k["rel_diff"] for k in it], dtype=float)
             if log_rel:
                 v = np.clip(v, 1e-6, None)
             ok = np.array([k["ok"] for k in it])
             xs = i + rng.uniform(-0.15, 0.15, len(v))
             ax2.scatter(xs[ok], v[ok], c="tab:green", s=22, label="ok" if i == 0 else None)
             ax2.scatter(xs[~ok], v[~ok], c="tab:red", s=22, label="not ok" if i == 0 else None)
             ax2.hlines(np.median(v), i - 0.25, i + 0.25, color="k", lw=2)
        if thr is not None:
             ax2.axhline(thr, color="k", ls="--", lw=1)
        if log_rel:
             ax2.set_yscale("log")
        ax2.set_xticks(x, [t.upper() for t in techs])
        ax2.set_xlim(-0.6, len(techs) - 0.4)
        ax2.set_ylabel("relative diff (black bar = median)")
        ax2.set_title("Per immagine: relative difference", fontsize=10)
        ax2.legend(fontsize=7)

        # 3) for image: Spearman
        for i, t in enumerate(techs):
             rho = np.array([k["spearman"] for k in items_of(t)], dtype=float)
             xs = i + rng.uniform(-0.15, 0.15, len(rho))
             ax3.scatter(xs, rho, c=TECH_COLORS.get(t, "tab:blue"), s=22)
             m = stab[t]["mean_spearman"]
             ax3.hlines(m, i - 0.25, i + 0.25, color="k", lw=2)
             ax3.text(i + 0.27, m, f"mean {m:.2f}", fontsize=8, va="center")
        ax3.axhline(1.0, color="0.6", ls=":", lw=1)
        ax3.set_xticks(x, [t.upper() for t in techs])
        ax3.set_xlim(-0.6, len(techs) - 0.1)
        ax3.set_ylabel("Spearman (ref map vs alt seed map)")
        ax3.set_title("Per immagine: rank correlation", fontsize=10)

        fig.suptitle(f"Stability vs alternative seed - {res.get('group')} "
                     f"[{target}, n={stab[techs[0]]['n']}]",
                     fontsize=13, fontweight="bold")

       
        if save_path is not None:
            save_fig(fig,
                     cfg,
                     save_path,
                     pdf=pdf, 
                     show_plot=show_plot,
                     dpi=300, 
                     bbox_inches="tight")
            
        if show_text_in_pdf and pdf is not None:
            text_to_pdf_page( pdf,
                             title=f"Stability vs alternative seed ",
                             text="COMMENTO DEL GRAFICO",show_plot=False)
    finally:
        plt.close(fig)         
    
    



    
    
    


    









