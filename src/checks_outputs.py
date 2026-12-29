"""
    check_outputs.py
    Compare the files in outputs/ with the files expected for each phase.

    Reports for every phase:
      OK       required file present
      MISSING  required file not found
      EMPTY    file present but with size 0
      optional files found / not found (informative, never an error)
      EXTRA    files that no pattern of any phase explains

    Use from the notebook / main:
        from check_outputs import check_outputs
        report = check_outputs(out_path, cfg=cfg, groups=cfg_active_groups)

    Use from the command line:
        python check_outputs.py --out outputs --phases 1 2 3 4 --strict

    --strict : the script exit with error code=1 if find some missing fil
    --json report.json to save result on file.
    
    To run once for phase
    python check_outputs.py --out outputs --phases 3 4 --strict

    Use from colab notebooks
    from check_outputs import check_outputs, has_problems
    from config import CONFIG as cfg
    report = check_outputs(out_path, cfg=CONFIG, groups=("both_ok", "lr_ko_cnn_ok", "lr_ok_cnn_ko", "both_ko"))


"""

import argparse
import fnmatch
import json
import sys
from pathlib import Path

ALL_GROUPS = ("both_ok", "lr_ko_cnn_ok", "lr_ok_cnn_ko", "both_ko")


def expected_files(groups=ALL_GROUPS, cfg=None):
    """
        {phase: {"required": [patterns], "optional": [patterns]}}
        Patterns are glob patterns (case sensitive) relative to the outputs folder.
        Plots saved without extension by some helpers are matched with a trailing '*'.
    """
    # names of the image lists come from the configuration, if available
    list_names = []
    if cfg is not None:
        for attr in ("FILE_IMG_LR_OK", "FILE_IMG_LR_KO", "FILE_IMG_CNN_OK", "FILE_IMG_CNN_KO"):
            name = getattr(cfg, attr, None)
            if name:
                list_names.append(str(name))

    for_group = lambda tpl: [tpl.format(g=g) for g in groups]

    exp = {
        "1": {
            "required": ["lr_cnn_metrics.json",
                         "confusion_lr.csv", "confusion_densenet.csv",
                         "confusion_matrix_lr_fase1*", "confusion_matrix_cnn_fase1*",
                         "1_train_cnn_lr.pdf"] + list_names,
            "optional": ["gradcam_debug_epoch*.png",
                         "predictions_test.npz"],          # needed by phase 4 (see README)
        },
        "2": {
            "required": (for_group("images_{g}.json")
                         + for_group("stage2_maps_{g}.json")
                         + for_group("stage2_compare1_results_{g}.json")
                         + ["xai_metrics_all_1.csv", "2_generate_xai.pdf"]),
            "optional": ["quadrants_distribution*",
                         "xai_metrics_all_2.csv",
                         "deletion_curves_all.json",
                         "mask_*.png",
                         "maps_grid_*.png"],
        },
        "3": {
            "required": (["3_summary_report.pdf",
                          "deletion_curves_all_pred_cnn*",
                          "ig_completeness_errors*",
                          "mask_sensitivity_summary_frac_mask*"]
                         + for_group("stability_lime_shap_pred_cnn_{g}*")
                         + for_group("spearman_vs_iou_{g}_maps_cnn*")
                         + for_group("comparison_stats_{g}_xai.csv")
                         + for_group("spearman_vs_iou_{g}_cnn_lr*")
                         + for_group("comparison_stats_{g}_cnn_lr.csv")),
            # target "true" exists only for groups where the CNN is wrong
            "optional": ["deletion_curves_all_true*",
                         "mask_sensitivity_all_groups_*",
                         "mask_sensitivity_all_csv_*",
                         "mask_metrics_summary_*",
                         "xai_cnn_deletion_summary*",
                         "paired_bootstrap_deletion*",
                         "xai_comparison_stats_*_maps_cnn*",
                         "comparison_stats_*_cnn_lr*.png",
                         "mask_sensitivity_*.png"],
        },
        "4": {
            "required": ["4_explain_by_design.pdf",
                         "explain_coefficients_lr*",
                         "confusion_matrix_lr_fase4*",
                         "phase4_results.json"],
            "optional": ["phase0_lr_global_maps*", "phase4_lr_global_maps*",
                         "phase4_lr_vs_cnn*", "phase4_deferral_curve.csv",
                         "phase4_confused_pairs*", "phase4_contrastive_errors*"],
        },
    }
    return exp


def _match(files, pattern):
    return sorted(f for f in files if fnmatch.fnmatchcase(f.name, pattern))


def check_outputs(out_dir, phases=("1", "2", "3", "4"), groups=ALL_GROUPS,
                  cfg=None, verbose=True, json_path=None):
    """
        Returns a dict with, for each phase, found / missing / empty / optional files
        and the list of extra files. Does not raise: the caller decides what to do.
    """
    out_dir = Path(out_dir)
    if not out_dir.is_dir():
        raise FileNotFoundError(f"Cartella non trovata: {out_dir}")

    files = sorted(p for p in out_dir.iterdir() if p.is_file())
    exp = expected_files(groups, cfg)
    explained = set()
    report = {}

    for ph in phases:
        spec = exp[ph]
        found, missing, empty = [], [], []
        for pat in spec["required"]:
            hits = _match(files, pat)
            explained.update(hits)
            if not hits:
                missing.append(pat)
            else:
                found.extend(h.name for h in hits)
                empty.extend(h.name for h in hits if h.stat().st_size == 0)
        opt_found, opt_missing = [], []
        for pat in spec["optional"]:
            hits = _match(files, pat)
            explained.update(hits)
            if hits:
                opt_found.extend(h.name for h in hits)
            else:
                opt_missing.append(pat)
        report[ph] = {"found": found, "missing": missing, "empty": empty,
                      "optional_found": opt_found, "optional_missing": opt_missing}

    # files that no phase explains (also phases that were not requested)
    for ph in exp:
        if ph in phases:
            continue
        for pat in exp[ph]["required"] + exp[ph]["optional"]:
            explained.update(_match(files, pat))
    extra = sorted(f.name for f in files if f not in explained)
    report["extra"] = extra

    if verbose:
        _print_report(report, phases, out_dir)
    if json_path is not None:
        Path(json_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _print_report(report, phases, out_dir):
    print(f"Controllo file in {out_dir}\n")
    for ph in phases:
        r = report[ph]
        status = "OK" if not r["missing"] and not r["empty"] else "DA CONTROLLARE"
        print(f"FASE {ph}: {status}  "
              f"(presenti {len(r['found'])}, mancanti {len(r['missing'])}, "
              f"vuoti {len(r['empty'])}, opzionali trovati {len(r['optional_found'])})")
        for m in r["missing"]:
            print(f"   MISSING  {m}")
        for e in r["empty"]:
            print(f"   EMPTY    {e}")
        if r["optional_missing"]:
            print("   opzionali non trovati: " + ", ".join(r["optional_missing"]))
        print()
    if report["extra"]:
        print(f"EXTRA: {len(report['extra'])} file non previsti da nessuna fase")
        for e in report["extra"]:
            print(f"   {e}")
    else:
        print("EXTRA: nessuno")


def has_problems(report, phases=("1", "2", "3", "4")):
    return any(report[p]["missing"] or report[p]["empty"] for p in phases)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Controlla i file prodotti da ogni fase")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--phases", nargs="+", default=["1", "2", "3", "4"], choices=["1", "2", "3", "4"])
    ap.add_argument("--groups", nargs="+", default=list(ALL_GROUPS))
    ap.add_argument("--json", default=None, help="salva il report in un file json")
    ap.add_argument("--strict", action="store_true", help="exit code 1 se mancano file")
    a = ap.parse_args()
    rep = check_outputs(a.out, tuple(a.phases), tuple(a.groups), json_path=a.json)
    if a.strict and has_problems(rep, tuple(a.phases)):
        sys.exit(1)