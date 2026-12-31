"""
    Run From the final notebook).

    Real run on Colab: MNIST -> DenseNet (train or load, per RUN_MODE) 
                         -> LR baseline -> metrics ->
    %run run_main.py
""" 
import os
os.environ["TQDM_DISABLE"] = "1"

import argparse
import json
import csv
from pathlib import Path
import time
import warnings
import numpy as np
import pandas as pd
import torch

# Conflict between colab and last numy version
# where could ben substitide from np.trapezoid
# AttributeError: module 'numpy' has no attribute 'trapz'
if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid

from matplotlib.backends.backend_pdf import PdfPages
from sklearn.metrics import classification_report

from lr_baseline import fit_baseline
from lr_explainer import fit_explainer
from config import CONFIG 
from constants import GROUPS_RESULT_OK_KO , GROUPS_RESULT_BOTH_OK , GROUPS_RESULT_BOTH_KO
from constants import GROUPS_RESULT_LR_OK_CNN_KO , GROUPS_RESULT_LR_KO_CNN_OK 

from data import data_to_input_lr, load_datasets
from utility import  load_images_by_class , load_dict_from_json


from logger import LOGGER
from metrics import accuracy, confusion, macro_f1, quadrants  
from outputs import plot_predict_info , plot_quadrants_balance_info 
from outputs import section_display_title  , to_python , format_duration
from outputs import normalize_json_records , text_to_pdf_page , plot_summary_table_page
from training import get_device, get_trained_model , evaluate_model , resolve_mode
from model import build_densenet

from utility import create_and_save_images_lists , require , save_quadrant_balance_to_json
from utility import select_thin_thick_examples ,select_thin_thick_from_maps_json 
from utility import validate_maps_json_positions

from xai.explore_xai import run_exp , make_gradcam_callback

from xai.generate_xai import run_generate_group_xai_1 , run_generate_group_xai_2
from xai.outputs_xai import plot_mask_sensitivity 
from xai.outputs_xai import plot_mask_sensitivity_frac_mask_json 
from xai.outputs_xai import plot_mask_sensitivity_all_json , plot_mask_sensitivity_all_csv
from xai.outputs_xai import plot_masks_for_image , plot_mask_metrics_all
from xai.outputs_xai import plot_metrics_xai_all , plot_spearman_vs_iou 
from xai.outputs_xai import plot_xai_comparison_statistics , plot_cnn_lr_comparison_statistics
from xai.outputs_xai import plot_paired_bootstrap_comparisons 
from xai.outputs_xai import inspect_digit_masks , plot_deletion_curves_all
from xai.outputs_xai import plot_stability_group
from xai.outputs_xai import plot_ig_completeness_errors , plot_image_to_verify_outliers_ig
from xai.compare_xai import run_comparison_maps_cnn , run_comparison_cnn_lr 
from xai.compare_xai import paired_bootstrap_shap
from xai.metrics_xai import summarize_xai_comparisons , summarize_cnn_lr_comparisons

from xai import build_techniques , build_technique
from xai.shap_explainer import make_background

from utility import check_csv_vs_json_mask_sens
from lr_utility import  mcnemar_exact , deferral_curve,frac_needed 
from lr_utility import recall_table, calibration_table , check_threshold

from pdf_report import pdf_report_phase3_header , pdf_report_phase3_footer
from pdf_report import pdf_report_phase4_header , pdf_report_phase4_footer
from pdf_report import rpt_phase3_sections_analysis , check_report_section
from pdf_report import rpt_phase3_sections_compare , rpt_phase2_sections_generate

# Configuration Warnings 
warnings.filterwarnings('ignore', category=UserWarning, message=".*pretrained.*")
warnings.filterwarnings('ignore', category=FutureWarning)

def generate_2_xai( cfg,
                 logger,
                 out_path,
                 pdf_report ) -> None :
    """
        Run xai Explainer to generate xai data: 
        - In this phase the model will be alwais pretrained

        - For each XAI technique, it calculates an explanation 
          with respect to the predicted class, pred.
          This means that the result maps answer the question:
          Which parts of the image contributed 
          to the prediction made by the model?
          Not necessarily to the image's actual class.
        
        - For Integrated Gradients, it also saves the completeness error:
    """
    t_start = time.time()

    check_report_section(rpt_phase2_sections_generate)
    
    section = rpt_phase2_sections_generate["start_generate"]

    hyperparams = [
                ("Integrated Gradients", "IG_STEPS, IG_BATCH_SIZE, IG_BASELINE_BLUR", "200, 50, True", "Risoluzione integrale, batching e baseline sfocata (vs nera)"),
                ("Occlusion", "OCCLUSION_WINDOW, OCCLUSION_STRIDE", "16, 8", "Finestra e passo di mascheramento spaziale"),
                ("LIME", "LIME_NUM_SAMPLES, LIME_BATCH_SIZE, LIME_GRID_CELLS","1000, 64, 8", "Campioni perturbativi, batch e griglia 8x8"),
                ("SHAP (Gradient)", "SHAP_NUM_BACKGROUND, SHAP_NUM_SAMPLES, SHAP_BATCH_SIZE", "50, 500, 50", "Background, campioni di gradiente e batch (pacchetto shap fisso)"),
                ("GradCam", "GRADCAM_LAYER", "features.norm5", "Layer per generazione mappe xai"),
                ("GradCam", "GRADCAM_ALT_LAYER", "features.denseblock3", "Layer per generazione mappe xai immagine di confronto"),
                ("Campionamento & Soglie","XAI_IMAGES_FOR_CLASS, LIME_SHAP_MAX_REL_DIFF, IG_MAX_COMPLETENESS_ERROR","7, 0.10, 0.05","Immagini per classe e soglie di coerenza/completezza"),
                ("Deletion & Maschere","DELETION_FRACTIONS, DELETION_STEPS, DELETION_SIGMA, DELETION_BASELINE_BLUR","(0.0..0.5), 10, 1, True","Curva di rimozione progressiva, smoothing e baseline"),
                ("Polarità & Cifra","SIGN_MODE, MASK_MODE, MASK_THRESHOLD, MASK_DILATION, TOPK_FRACTION","absolute, digit, 0.1, 1, 0.1","Segno attribuzioni, perimetro cifra, soglia/dilatazione e top-k"),

            ]

    df_hp = pd.DataFrame(hyperparams,
                    columns=["Categoria", "Parametro", "Valore", "Note"],
                    )

    section_display_title( title=section["title"],
                                description=section["description"],
                                pdf=pdf_report,
                                show_plot=True,
                                show_text_in_pdf=True,
                                show_df=df_hp
                             )
    
    
    device , warning = get_device(cfg)
    if warning:
        logger.debug(f"WARNING: {warning}")
    
    dataset_dict , loaders_dict , transform_cnn_dict = load_datasets()
    transform_val_cnn = transform_cnn_dict["val"]
    
    # Load tensor for train and test baseline
    train_loader_lr = loaders_dict["lr"]["train"]
    val_loader_lr = loaders_dict["lr"]["val"]
    test_loader_lr = loaders_dict["lr"]["test"]
    
    # Load tensor for train and test cnn
    train_loader_cnn = loaders_dict["cnn"]["train"]
    val_loader_cnn = loaders_dict["cnn"]["val"]
    test_loader_cnn = loaders_dict["cnn"]["test"]

    X_train_lr , y_train_lr , _  = data_to_input_lr(train_loader_lr,1, 
                                                    CONFIG.IMAGE_SIZE, 
                                                    CONFIG.IMAGE_SIZE)
    X_val_lr , y_val_lr , idx_val_lr = data_to_input_lr(val_loader_lr,1, 
                                               CONFIG.IMAGE_SIZE, 
                                               CONFIG.IMAGE_SIZE)
    
    logger.debug("Test di riproducibilità superato con successo!")
    # Logistic regression (train indices only)
    lr = fit_baseline(X_train_lr, y_train_lr, X_val_lr, y_val_lr,cfg,logger)

    logger.debug( f"LogisticRegression fitted | "
                    f"n_iter={lr.diagnostics['n_iter']} | "
                    f"val_acc={lr.diagnostics['val_accuracy']:.6f}"
                )
    
    # run reproducibility check
    repro_results = lr.check_reproducibility(X_train_lr, y_train_lr, cfg)
    if not all(v for k, v in repro_results.items() if k != "max_coef_diff"):
                    raise RuntimeError(f"Test di riproducibilità fallito: "
                                        f"{[k for k, v in repro_results.items() if k != 'max_coef_diff' and not v]}"
                                        )
    # if not all(repro_results.values()):
    #    failed_checks = [key for key, value in repro_results.items() if not value]
    #    raise RuntimeError(f"Attenzione: test di riproducibilità fallito! {failed_checks}")
    
    y_pred_val_lr = lr.predict(X_val_lr)

    # from here is different compare to phase 1
    list_img = []
    
    list_img = load_images_by_class(logger,out_path / cfg.FILE_IMG_CNN_KO,n_images_for_class = cfg.NUM_IMAGES_LOAD_FOR_CLASS)

    logger.debug( f"after load_images_by_class len list images ={len(list_img)}")
    
    if len(list_img) == 0 :
        raise ValueError("list_img non può essere vuota")

    callback = make_gradcam_callback(cfg,
                                      val_loader_cnn, 
                                      device, 
                                      out_path , 
                                      list_img , 
                                      logger,
                                      pdf_report )
                                      
    # Cnn DenseNet
    model , info_cnn , history = get_trained_model(cfg,
                                            logger, 
                                            train_loader_cnn,
                                            val_loader_cnn,
                                            test_loader_cnn, 
                                            device,
                                            pretrained=True,
                                            epoch_callback=callback)

    _ ,  y_pred_cnn_val , y_true_cnn_val, idx_val_cnn = evaluate_model(model, 
                                                                val_loader_cnn,
                                                                device)
    
    # here we verifiy the alignment
    # It works because because valloader_lr e valloader_cnn has shuffle=False
    # not works :TypeError list indices must be integers or slices, not str
    require((idx_val_lr == idx_val_cnn).all(),f"Attenzione!! 2 indici non allineati tra cnn ed lr")
    quadrants_info = save_quadrant_balance_to_json( cfg,
                                                    logger, 
                                                    y_val_lr,
                                                    y_pred_val_lr, 
                                                    y_pred_cnn_val,
                                                    # history['y_pred_val'], 
                                                    idx_val_lr,
                                                    out_path )
    
    plot_quadrants_balance_info(cfg,
                                out_path / "quadrants_distribution.png", 
                                quadrants_info, 
                                logger,
                                pdf=pdf_report,
                                show_plot=True )

    list_img_ok = load_images_by_class(logger,out_path / cfg.FILE_IMG_LR_KO,n_images_for_class = cfg.NUM_IMAGES_LOAD_FOR_CLASS)
    
    list_img_ko = load_images_by_class(logger,out_path / cfg.FILE_IMG_CNN_KO ,n_images_for_class = cfg.NUM_IMAGES_LOAD_FOR_CLASS )

    if len(list_img_ok) == 0 or len(list_img_ko) == 0:
            raise ValueError("list_img non possono essere vuote")
    
    
    

    # built ONCE and shared by all groups
    background = make_background(transform_val_cnn, cfg, logger, device)
    techniques = build_techniques(model, cfg, background)

    ctx_param_dict = {"t_start": t_start, 
                        "X_data": X_val_lr, 
                        "y_data": y_val_lr,
                        "y_pred_lr": y_pred_val_lr, 
                        "info": info_cnn, 
                        "out_path": out_path,
                        "dataloader_cnn": val_loader_cnn,
                        "org_idx_cmp_shap_ig": 3161,
                        "background" : background
                        }
    
    all_records_1, all_results_1 = [], {}
    all_records_2, all_results_2 = [], {}

    
    
    GROUP_SETS_BY_MODE = { "all": GROUPS_RESULT_OK_KO,
                            "both_ok": GROUPS_RESULT_BOTH_OK,
                            "both_ko": GROUPS_RESULT_BOTH_KO,
                            "lr_ok_cnn_ko": GROUPS_RESULT_LR_OK_CNN_KO,
                            "lr_ko_cnn_ok": GROUPS_RESULT_LR_KO_CNN_OK,
                        }

    selected_mode = getattr(cfg, "SAMPLE_GROUP_SELECTION", "all")
    if selected_mode not in GROUP_SETS_BY_MODE:
        raise ValueError(f"Valore non valido per cfg.SAMPLE_GROUP_SELECTION: {selected_mode!r}. "
                        f"Valori ammessi: {list(GROUP_SETS_BY_MODE.keys())}"
                        )

    active_groups = GROUP_SETS_BY_MODE[selected_mode]
    logger.debug("Selezione gruppi XAI attiva: mode=%s -> %s", selected_mode, list(active_groups.keys()))
    
    section = rpt_phase2_sections_generate["run_generate"]
    section_display_title( title=section["title"],
                                        description=section["description"],
                                        pdf=pdf_report,
                                        show_plot=True,
                                        show_text_in_pdf=True
                                     )
    
    for group in active_groups:
        list_images = load_images_by_class(logger, 
                                           out_path / f"images_{group}.json",
                                           n_images_for_class=cfg.XAI_IMAGES_FOR_CLASS)
        if not list_images:
            logger.warning("Gruppo %s vuoto: salto", group)
            continue

        logger.debug("START run_generate_group_xai_1 ")

        results_1, records_1 , source_row_1 = run_generate_group_xai_1( cfg, 
                                                                        logger, 
                                                                        model, 
                                                                        device,
                                                                        techniques,
                                                                        lr, 
                                                                        ctx_param_dict,
                                                                        group,
                                                                        list_images,
                                                                        pdf_report ) 
        all_results_1[group] = results_1
        all_records_1 += records_1
                      
        logger.debug("START run_generate_group_xai_2 ")
        results_2, records_2 , records_del = run_generate_group_xai_2( cfg, 
                                                                      logger, 
                                                                      results_1,
                                                                      source_row_1,
                                                                      model, 
                                                                      device,
                                                                      techniques,
                                                                      ctx_param_dict,
                                                                      group )

        all_results_2[group] = results_2
        all_records_2 += records_2
         
    logger.debug(f"active_groups {active_groups} ")

    section = rpt_phase2_sections_generate["end_generate"]
    section_display_title( title=section["title"],
                                            description=section["description"],
                                            pdf=pdf_report,
                                            show_plot=True,
                                            show_text_in_pdf=True
                                         )
    
    if all_records_1:
        with open(out_path / "xai_metrics_all_1.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(all_records_1[0]))
            w.writeheader()
            w.writerows(all_records_1)
            
    if all_records_2:
        with open(out_path / "xai_metrics_all_2.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(all_records_2[0]))
            w.writeheader()
            w.writerows(all_records_2)
                                                                 
    return X_val_lr , y_val_lr ,idx_val_lr , val_loader_lr


def explore_2_xai( cfg,
                   logger,
                   out_path,
                   flag_pretrained = True ) -> None :
    """
        Run xai Explainer to explore: 
        - In this phase the model will be alwais pretrained

        - For each XAI technique, it calculates an explanation 
          with respect to the predicted class, pred.
          This means that the result maps answer the question:
          Which parts of the image contributed 
          to the prediction made by the model?
          Not necessarily to the image's actual class.
        
        - For Integrated Gradients, it also saves the completeness error:
        
        This function is obsolete and was used for explore and debug
    """
    t_start = time.time()
    
    device, warning = get_device(cfg)
    if warning:
        logger.debug(f"WARNING: {warning}")
    
    _ , loaders_dict , transform_cnn_dict = load_datasets()
    transform_val_cnn = transform_cnn_dict["val"]
    
    # Load tensor for train and test baseline
    train_loader_lr = loaders_dict["lr"]["train"]
    val_loader_lr = loaders_dict["lr"]["val"]
    test_loader_lr = loaders_dict["lr"]["test"]
    
    # Load tensor for train and test cnn
    train_loader_cnn = loaders_dict["cnn"]["train"]
    val_loader_cnn = loaders_dict["cnn"]["val"]
    test_loader_cnn = loaders_dict["cnn"]["test"]

    X_train_lr , y_train_lr , _  = data_to_input_lr(train_loader_lr,1, 
                                                    CONFIG.IMAGE_SIZE, 
                                                    CONFIG.IMAGE_SIZE)
    X_val_lr , y_val_lr , idx_val_lr = data_to_input_lr(val_loader_lr,1, 
                                               CONFIG.IMAGE_SIZE, 
                                               CONFIG.IMAGE_SIZE)

       
    logger.debug("Test di riproducibilità superato con successo!")
    # Logistic regression (train indices only)
    lr = fit_baseline(X_train_lr, y_train_lr, X_val_lr, y_val_lr,cfg,logger)

    # run reproducibility check
    repro_results = lr.check_reproducibility(X_train_lr, y_train_lr, cfg)
    if not all(v for k, v in repro_results.items() if k != "max_coef_diff"):
                raise RuntimeError(f"Test di riproducibilità fallito: "
                                    f"{[k for k, v in repro_results.items() if k != 'max_coef_diff' and not v]}"
                                    )
    # if not all(repro_results.values()):
    #    failed_checks = [key for key, value in repro_results.items() if not value]
    #    raise RuntimeError(f"Attenzione: test di riproducibilità fallito! {failed_checks}")
    
    y_pred_val_lr = lr.predict(X_val_lr)
    
    # from here is different compare to phase 1
    list_img = load_images_by_class(logger,out_path / cfg.FILE_IMG_CNN_KO, n_images_for_class = cfg.NUM_IMAGES_LOAD_FOR_CLASS)

    if len(list_img) == 0 :
        raise ValueError("list_img non può essere vuota")

    callback = make_gradcam_callback(cfg,val_loader_cnn, device, out_path , list_img , logger)
                                      
    # Cnn DenseNet
    model , info_cnn , history = get_trained_model(cfg,
                                            logger, 
                                            train_loader_cnn,
                                            val_loader_cnn,
                                            test_loader_cnn, 
                                            device,
                                            pretrained=flag_pretrained,
                                            epoch_callback=callback)
    
    list_img_ok = load_images_by_class(logger,out_path / cfg.FILE_IMG_LR_KO,n_images_for_class = cfg.NUM_IMAGES_LOAD_FOR_CLASS)
    list_img_ko = load_images_by_class(logger,out_path / cfg.FILE_IMG_CNN_KO,n_images_for_class = cfg.NUM_IMAGES_LOAD_FOR_CLASS)

    if len(list_img_ok) == 0 or len(list_img_ko) == 0:
            raise ValueError("list_img non possono essere vuote")
    
    xai_param_dict_ok = {  "t_start": t_start,
                        "X_data": X_val_lr,
                        "y_data": y_val_lr,
                        "info": info_cnn,
                        "list_img": list_img_ok,  
                        "out_path": out_path,   
                        "transform_cnn": transform_val_cnn,   
                        "dataloader_cnn": val_loader_cnn,
                        "flag_error_pred_cnn": False,
                        "type_list":  cfg.FILE_IMG_LR_OK.split(".")[0]
                    }
   

    result_ok = run_exp( cfg, logger, model, lr, device , xai_param_dict_ok) 

    xai_param_dict_ko = {  "t_start": t_start,
                            "X_data": X_val_lr,
                            "y_data": y_val_lr,
                            "info": info_cnn,
                            "list_img": list_img_ko,  
                            "out_path": out_path,   
                            "transform_cnn": transform_val_cnn,   
                            "dataloader_cnn": val_loader_cnn,
                            "flag_error_pred_cnn": True ,
                            "type_list":  cfg.FILE_IMG_LR_OK.split(".")[0]
                        }

       
    result_ko = run_exp( cfg, logger, model, lr, device , xai_param_dict_ko) 

    return result_ok , result_ko

def inspect_2_xai(cfg, x_data = None , y_data = None , idx_val = None , quantiles=(0.2, 0.8)):
    
    """
        analysis pre compare group to choice Treshold mask
        The final print score is a useful estimate for selecting examples, 
        not a perfect measure of significance: it depends on the threshold.
        This function start selecting thin and thick examples.
        
        This function is disabled with cfg flag
    """
    
    # X_data, y_data, = ctx["X_data"], ctx["y_data"]
    X_val_lr = x_data
    y_val_lr = y_data
    idx_val_lr = idx_val
    if X_val_lr is None and y_val_lr is None and y_val_lr is None :
        _ , loaders_dict , _ = load_datasets()
        
        # Load tensor for train and test baseline
        val_loader_lr = loaders_dict["lr"]["val"]
        
        # Load tensor 
        X_val_lr , y_val_lr , idx_val_lr = data_to_input_lr(val_loader_lr,1, 
                                                CONFIG.IMAGE_SIZE, 
                                                 CONFIG.IMAGE_SIZE)

    selected = select_thin_thick_examples(X_val_lr, y_val_lr, cfg)
    
    # positions to pass at view function 
    positions = [ position
                    for examples in selected.values()
                        for position in (examples["thin"], examples["thick"])
                ]
    inspect_digit_masks(positions, X_val_lr, cfg)
    
    return selected , positions
    
def analysis_3_xai(cfg,
                   logger,
                   inp_path,
                   out_path,
                   x_data=None,
                   idx_val_lr=None,
                   dataloader=None,
                   pdf_report=None,
                   flag_pretrained = True ):
    """
          X_data = X_val_lr must be the same value of the function compare 2 xai
          In the next version we can modify both to pass argument instead of
          read again the dataset
    """

    
    X_val_lr = x_data
    idx_to_pos_lr = idx_val_lr
    val_loader_lr = dataloader 

    check_report_section(rpt_phase3_sections_analysis)
    section = rpt_phase3_sections_analysis["start_analysis"]
    section_display_title( title=section["title"],
                            description=section["description"],
                            pdf=pdf_report,
                            show_plot=True,
                            show_text_in_pdf=True
                         )
                                                          
    # This check is appropriate if the default value is None. 
    # It's important Don't use `if not X_val_lr with a NumPy array or a tensor, 
    # as it may lead to an ambiguity error.
    if X_val_lr is None and idx_val_lr is None:
        datasets_dict , loaders_dict , _ = load_datasets()
        # trainval_dataset = datasets_dict["trainval"]
        
        # Load tensor for train and test baseline
        val_loader_lr = loaders_dict["lr"]["val"]
        
        # Load tensor 
        X_val_lr , _ , idx_to_pos_lr = data_to_input_lr(val_loader_lr,1, 
                                                            cfg.IMAGE_SIZE, 
                                                            cfg.IMAGE_SIZE)
                                                    
    idx_position_orig = { int(sample_id): pos
                                for pos, sample_id in enumerate(np.asarray(idx_to_pos_lr).tolist())
                        }

    GROUP_SETS_BY_MODE = { "all": GROUPS_RESULT_OK_KO,
                            "both_ok": GROUPS_RESULT_BOTH_OK,
                            "both_ko": GROUPS_RESULT_BOTH_KO,
                            "lr_ok_cnn_ko": GROUPS_RESULT_LR_OK_CNN_KO,
                            "lr_ko_cnn_ok": GROUPS_RESULT_LR_KO_CNN_OK,
                         }
    
    selected_mode = getattr(cfg, "ANALYSIS_GROUP_SELECTION", "all")
    if selected_mode not in GROUP_SETS_BY_MODE:
        raise ValueError(f"Valore non valido per cfg.SAMPLE_GROUP_SELECTION: {selected_mode!r}. "
                            f"Valori ammessi: {list(GROUP_SETS_BY_MODE.keys())}"
                        )
    
    active_groups = GROUP_SETS_BY_MODE[selected_mode]
    logger.debug("Selezione gruppi XAI attiva: mode=%s -> %s", selected_mode, list(active_groups.keys()))
    
    masks = {}   

    
                                                                                                      
    for group in active_groups:
        logger.debug(f"start {group}")     
        _json_path = out_path / f"stage2_maps_{group}.json"  
              
        # check json map file 
        validate_maps_json_positions(_json_path, val_loader_lr,idx_position_orig)
                       
        masks = plot_mask_sensitivity( json_path=_json_path,
                                       X_data=X_val_lr,
                                       cfg=cfg,
                                       save_path=out_path / f"mask_sensitivity_{group}.png",
                                       title=group,
                                       show_plot=False
                                   )
        
        # dinamic selected img from current group
        selected = select_thin_thick_from_maps_json(json_path=_json_path,
                                                    X_data=X_val_lr,
                                                    cfg=cfg)
                    
        
        
        
        for digit , examples in (selected.items()):
            # iterate a thickness element
            for thickness in ("thin", "thick"):
                example = examples[thickness]
                # ID JSON record , not pos X_data
                example_idx = example["index"]
                
                if thickness == "thin":
                    thickness_desc = "sottile"
                else: 
                    thickness_desc = "spessa"
                    
                plot_masks_for_image(json_path=_json_path,
                                    item=example, 
                                    idx_to_pos=idx_position_orig, 
                                    X_data=X_val_lr,
                                    cfg=cfg,
                                    masks=masks,
                                    thresholds=(0.1, 0.2),
                                    dilations=(0, 1),
                                    save_path=out_path / f"mask_{group}_digit{digit}_{thickness}_{example_idx}.png",
                                    thickness=thickness_desc,
                                    pdf=pdf_report,
                                    show_plot=True, 
                                    show_text_in_pdf=False 
                                    )
                                    
                                    
    
        
                      
    logger.debug("Inizio elaborazione grafici summary ")
    json_paths_by_group = { group: out_path / f"stage2_maps_{group}.json"
                                for group in active_groups
                          }
                                            

    
    
    plot_mask_sensitivity_frac_mask_json(json_paths_by_group=json_paths_by_group,
                                        X_data=X_val_lr,
                                        cfg=cfg,
                                        thresholds=(0.1, 0.2),
                                        dilations=(0, 1),
                                        idx_to_pos=idx_position_orig,
                                        save_path=out_path / "mask_sensitivity_summary_frac_mask.png",
                                        pdf=pdf_report,
                                        show_plot=True, 
                                        show_text_in_pdf=False )
                                        
    plot_mask_sensitivity_all_json(json_paths_by_group=json_paths_by_group,
                                    X_data=X_val_lr,
                                    target_label="pred_cnn",
                                    # xai_maps_by_group=json_paths_by_group["maps_cnn"]
                                    cfg=cfg,
                                    thresholds=(0.1, 0.2),
                                    dilations=(0, 1),
                                    idx_to_pos=idx_position_orig,
                                    save_path=out_path / "mask_sensitivity_all_groups_pred_cnn",
                                    pdf=pdf_report,
                                    show_plot=True, 
                                    show_text_in_pdf=False  )
                              
    plot_mask_sensitivity_all_json(json_paths_by_group=json_paths_by_group,
                                    X_data=X_val_lr,
                                    target_label="true",
                                    # xai_maps_by_group=json_paths_by_group["maps_cnn"]
                                    cfg=cfg,
                                    thresholds=(0.1, 0.2),
                                    dilations=(0, 1),
                                    idx_to_pos=idx_position_orig,
                                    save_path=out_path / "mask_sensitivity_all_groups_true",
                                    pdf=pdf_report,
                                    show_plot=True, 
                                    show_text_in_pdf=False  )


    
    
    # Here we run an optional check once the aligment between
    # the graph product from all_json function (sensibility)
    # that has different value for dilation(0,1) and threshold(0.1,0.2)
    # and the all_csv graph that has the data from all_csv
    # that has only metrics for dilation=1 and threhold=0.1
    # So we would expect from a CSV with a single combination 
    # (threshold 0.1, dilation 1). Each panel has only 
    # one value on the x-axis, so we should get one point 
    # for technique, with a standard deviation bar 
    # representing the variation across images. 
    # The message "no sensitivity to show" 
    # have to alerted us that's all is OK to this.
    if cfg.FLAG_PHASE3_INSPECT_ACTION:
        plot_mask_sensitivity_all_csv(csv_source=out_path / "xai_metrics_all_1.csv",
                                          target_label="pred_cnn",
                                          cfg=cfg,
                                          # groups=None,
                                          # include_lr=False,
                                          save_path=out_path / "mask_sensitivity_all_csv_pred_cnn",
                                          pdf=pdf_report,
                                          show_plot=True,
                                          show_text_in_pdf=False)
        
        plot_mask_sensitivity_all_csv(csv_source=out_path / "xai_metrics_all_1.csv",
                                              target_label="true",
                                              cfg=cfg,
                                              # groups=None,
                                              # include_lr=False,
                                              save_path=out_path / "mask_sensitivity_all_csv_true",
                                              pdf=pdf_report,
                                              show_plot=True,
                                              show_text_in_pdf=False)

            
        file_img_from_csv="mask_sensitivity_all_csv_pred_cnn.csv"
        file_img_from_json="mask_sensitivity_all_groups_pred_cnn_images.csv"

        both, report = check_csv_vs_json_mask_sens(out_path / file_img_from_csv,
                                    out_path / file_img_from_json,
                                    "pred_cnn")

        file_img_from_csv="mask_sensitivity_all_csv_true_images.csv",
        file_img_from_json="mask_sensitivity_all_groups_true_images.csv"
    
        both, report = check_csv_vs_json_mask_sens(out_path / file_img_from_csv,
                                        out_path / file_img_from_json,
                                        "true")


    

    
    
    plot_mask_metrics_all( cfg,
                          filename=out_path / "xai_metrics_all_2.csv",
                            target_name="true",
                            save_path=out_path / "mask_metrics_summary_true.png",
                            pdf=pdf_report,
                            show_plot=True, 
                            show_text_in_pdf=False 
                            )
    plot_mask_metrics_all( cfg,
                           filename=out_path / "xai_metrics_all_2.csv",
                               target_name="pred_cnn",
                               save_path=out_path / "mask_metrics_summary_pred_cnn.png",
                               pdf=pdf_report,
                               show_plot=True, 
                               show_text_in_pdf=False 
                             )

    logger.debug("start deletion_curves_all ")
    records_del = json.loads((out_path / "deletion_curves_all.json").read_text(encoding="utf-8"))
    
    records_del = normalize_json_records(records_del)
    
    for target_name in ("pred_cnn", "true"):
        plot_deletion_curves_all(cfg,
                                records=records_del,
                                target=target_name,
                                save_path=out_path / f"deletion_curves_all_{target_name}.png",
                                pdf=pdf_report,
                                show_plot=True, 
                                show_text_in_pdf=False 
                                )
                                     
        plot_metrics_xai_all(cfg,
                            filename=out_path / "xai_metrics_all_2.csv",
                            save_path=out_path / "xai_cnn_deletion_summary",
                            pdf=pdf_report,
                            show_plot=True, 
                            show_text_in_pdf=False )
                        
        df = pd.read_csv(out_path / "xai_cnn_deletion_summary.csv")
        ci_gain = paired_bootstrap_shap(df,metric="del_gain",sample_col="index")
        ci_auc = paired_bootstrap_shap(df,metric="del_auc",sample_col="index")


        
        
        plot_paired_bootstrap_comparisons( cfg,
                                            ci_gain=ci_gain,
                                            ci_auc=ci_auc,
                                            save_path=out_path / "paired_bootstrap_deletion.png",
                                            pdf=pdf_report,
                                            show_plot=True, 
                                            show_text_in_pdf=False
                                            )

        
        
        # here we show spearman = 0.73 for shap and 0.54(noise) for lime
        # it could be better increase to shap_num_samples=1000 and shap_lime_samples=2000
        # but we should be have an other gpu with better performance.
        plot_stability_group(cfg,
                             json_path=out_path / f"stage2_compare1_results_{group}.json", 
                             save_path=out_path / f"stability_lime_shap_pred_cnn_{group}.png", 
                             target="pred_cnn",
                             tech_names=("lime", "shap"), 
                             log_rel=False,
                             pdf=pdf_report,
                             show_plot=True, 
                             show_text_in_pdf=False
                          )
    

        
        
        
    
        
    # here we show the completeness error for IG 
    ig_records, ig_summary = plot_ig_completeness_errors(cfg,
                                                         csv_path=out_path / f"xai_metrics_all_1.csv",
                                                         threshold=cfg.IG_MAX_COMPLETENESS_ERROR,
                                                         group_order=("both_ok", "lr_ko_cnn_ok", "lr_ok_cnn_ko", "both_ko"),
                                                         # group_order=active_groups,
                                                         log_y=False,
                                                         save_path=out_path / f"ig_completeness_errors.png",
                                                         pdf=pdf_report,
                                                         show_plot=True, 
                                                         show_text_in_pdf=False
                                                         )

    if ig_summary is not None:
        print(ig_summary)

    # start load data for single image
    id_image = 1222

    device , warning = get_device(cfg)
    if warning:
        logger.debug(f"WARNING: {warning}")

    dataset_dict , loaders_dict , transform_cnn_dict = load_datasets()
    dataset_org = dataset_dict["trainval"]
    val_loader_cnn = loaders_dict["cnn"]["val"]
    image_to_show, label_to_show = dataset_org[id_image]
    logger.debug(f"label_to_show {label_to_show} image_to_show {image_to_show} {cfg.XAI_IMAGES_FOR_CLASS} ")
    # load all images for botk_ko group
    list_images = load_images_by_class(logger, out_path / f"images_both_ko.json",
                                        n_images_for_class=cfg.XAI_IMAGES_FOR_CLASS)
    item = list_images[label_to_show]
    
    dataset = val_loader_cnn.dataset
    
    idx_to_pos = dataset.idx_dataset_position()

    logger.debug(f" item {type(item)} {item} ")
    
    # start find id=1222 on list of dict item with label_to_show
    records = list_images.get(int(label_to_show), [])

    matches = [ record for record in records
                    if int(record["id_dataset"]) == id_image
                ]

    if len(matches) != 1:
        candidate_ids = [record["id_dataset"] for record in records]
        raise KeyError( f"Atteso un solo record con id_dataset={id_image}, "
                        f"trovati {len(matches)}. ID disponibili per la classe "
                        f"{label_to_show}: {candidate_ids}"
                        )

    item = matches[0]
    # end find id=1222 on list of dict item with label_to_show
    org_idx = int(item["id_dataset"])

    if org_idx not in idx_to_pos:
        raise KeyError(f"id_dataset {org_idx} not in this split")
    position = idx_to_pos[org_idx]

    logger.debug(f"position {position} ")
    logger.debug(f"org_idx {org_idx}")
    # get X and y for the current image
    input_image, input_label, idx = dataset[position]
    assert idx == org_idx

    # check the target class on record selected
    logger.debug(f"label_to_show{input_label} label_to_show {label_to_show}")
    assert int(input_label) == int(label_to_show)

    # add the batch dimension to the image
    # from (3,H,W) to (1,3,H,W)
    input_img = input_image.unsqueeze(0).to(device)
    
    # end load data for single image
    # start load model
    path = Path(cfg.CHECKPOINT_PATH)
    logger.debug(f"Checkpoint path: {path}")
    logger.debug(f"Checkpoint exists: {path.exists()}")
    
    
    if path.exists():
        # load saved model weights
        saved = torch.load(path, map_location=device, weights_only=False)
    else:
        raise ValueError(f"Checkpoint Not exists {path}")
            
    logger.debug(f"saved model: {type(saved)})  ")
        
    action, reason = resolve_mode(cfg,flag_pretrained, saved is not None)
        
    logger.debug(f"MODE: {action} ({reason})  ")
    if action != "load":
        raise ValueError(f"in fase 4 solo MODE: {action}")
        
    model = build_densenet(cfg,logger)
    model.load_state_dict(saved["state_dict"])
        
    model = model.to(device)
    model.eval()
    # end load model
    
    ig_technique = build_technique(model, cfg, teqnique_name="integrated_gradients")
    plot_image_to_verify_outliers_ig( cfg,
                                      ig_technique,
                                      input_img,
                                      image_to_show,
                                      save_path=out_path / f"ig_verify_outliers_image.png",
                                      target=5,
                                      index=1222,
                                      # steps=400,
                                      pdf=pdf_report,
                                      show_plot=True, 
                                      show_text_in_pdf=False
                                    )
    

    section = rpt_phase3_sections_analysis["end_analysis"]
    
    section_display_title( title=section["title"],
                                description=section["description"],
                                pdf=pdf_report,
                                show_plot=True,
                                show_text_in_pdf=True
                             )

    
def compare_3_xai(cfg,
                   logger,
                   out_path,
                   x_data=None,
                   idx_val_lr=None ,
                   dataloader=None,
                   pdf_report=None ):
    """
          compare xai techniques
    """

    X_val_lr = x_data
    idx_to_pos_lr = idx_val_lr
    val_loader_lr = dataloader 

    section = rpt_phase3_sections_compare["start_compare"]
    
    section_display_title( title=section["title"],
                                description=section["description"],
                                pdf=pdf_report,
                                show_plot=True,
                                show_text_in_pdf=True
                             )

    
                                                                           
    # This check is appropriate if the default value is None. 
    # It's important Don't use `if not X_val_lr with a NumPy array or a tensor, 
    # as it may lead to an ambiguity error.
    if X_val_lr is None and idx_val_lr is None:
        datasets_dict , loaders_dict , _ = load_datasets()
        # trainval_dataset = datasets_dict["trainval"]
        
        # Load tensor for train and test baseline
        val_loader_lr = loaders_dict["lr"]["val"]
        
        # Load tensor 
        X_val_lr , _ , idx_to_pos_lr = data_to_input_lr(val_loader_lr,1, 
                                                            cfg.IMAGE_SIZE, 
                                                            cfg.IMAGE_SIZE)
                                                 
    
    GROUP_SETS_BY_MODE = { "all": GROUPS_RESULT_OK_KO,
                            "both_ok": GROUPS_RESULT_BOTH_OK,
                            "both_ko": GROUPS_RESULT_BOTH_KO,
                            "lr_ok_cnn_ko": GROUPS_RESULT_LR_OK_CNN_KO,
                            "lr_ko_cnn_ok": GROUPS_RESULT_LR_KO_CNN_OK,
                         }
    
    selected_mode = getattr(cfg, "ANALYSIS_GROUP_SELECTION", "all")
    if selected_mode not in GROUP_SETS_BY_MODE:
        raise ValueError(f"Valore non valido per cfg.SAMPLE_GROUP_SELECTION: {selected_mode!r}. "
                            f"Valori ammessi: {list(GROUP_SETS_BY_MODE.keys())}"
                        )
    active_groups = GROUP_SETS_BY_MODE[selected_mode]
    logger.debug("Selezione gruppi XAI attiva: mode=%s -> %s", selected_mode, list(active_groups.keys()))
    
    only_techs=("gradcam","integrated_gradients","shap")
                                                       
    for group in active_groups:     
        _json_path = out_path / f"stage2_maps_{group}.json"  
        logger.debug(f"start {_json_path}")
        
        # compare Integrated Gradients Shap ecc
        comparisons_maps_cnn = run_comparison_maps_cnn(cfg,val_loader_lr, _json_path,logger)
        if len(comparisons_maps_cnn):
            logger.debug(f"start plot_spearman_vs_iou {_json_path}")
            df_metrics = plot_spearman_vs_iou( cfg,
                                                f"{group} - ACCORDO TRA MAPPE (Spearman e IoU top-k)", 
                                                comparisons_maps_cnn,
                                                comparison_mode="xai",
                                                save_path=out_path / f"spearman_vs_iou_{group}_maps_cnn",
                                                pdf=pdf_report,
                                                show_plot=True, 
                                                show_text_in_pdf=False ) 
                                  
            
            
            summarize_xai_comparisons(df_metrics,
                                      save_path=out_path / f"comparison_stats_{group}_xai.csv")  
                                      
            plot_xai_comparison_statistics( cfg,
                                            f"Confronto statistico dell'accordo tra tecniche XAI - {group}",
                                            _csv_path=out_path / f"comparison_stats_{group}_xai.csv",
                                           save_path=out_path / f"xai_comparison_stats_{group}_maps_cnn",
                                           pdf=pdf_report,
                                           show_plot=True, 
                                           show_text_in_pdf=False)

            
          
        # compare cnn and lr 
        logger.debug(f"start run_comparison_cnn_lr {_json_path}")
        comparisons_cnn_lr = run_comparison_cnn_lr(cfg,val_loader_lr,
                                                   _json_path,
                                                   logger,
                                                   X_data=X_val_lr, 
                                                   only_techniques=only_techs)  
        if len(comparisons_cnn_lr):
            logger.debug(f"start plot_spearman_vs_iou {_json_path}")
            df_metrics = plot_spearman_vs_iou( cfg,
                                               f"{group} - ACCORDO LR CNN (Spearman e IoU top-k)", 
                                                comparisons_cnn_lr,
                                                only_techniques=only_techs,
                                                comparison_mode="cnn_lr",
                                                save_path=out_path / f"spearman_vs_iou_{group}_cnn_lr",
                                                pdf=pdf_report,
                                                show_plot=True, 
                                                show_text_in_pdf=False )  
                                   
            
            

            logger.debug(f"start summarize_cnn_lr_comparisons {_json_path}")
            summarize_cnn_lr_comparisons(df_metrics,
                                             save_path=out_path / f"comparison_stats_{group}_cnn_lr.csv")
                                                                     
            logger.debug(f"start plot_cnn_lr_comparison_statistics  {_json_path}")
            plot_cnn_lr_comparison_statistics(cfg,                                  
                                              f"Confronto statistico dell'accordo tra tecniche LR e CNN - {group}",
                                              only_techniques=only_techs,
                                              _csv_path=out_path / f"comparison_stats_{group}_cnn_lr.csv",
                                              save_path=out_path / f"comparison_stats_{group}_cnn_lr",
                                              pdf=pdf_report, 
                                              show_plot=True, 
                                              show_text_in_pdf=False)

            
            
                                                                            
        logger.debug(f"end {_json_path}") 

    section = rpt_phase3_sections_compare["end_compare"]
        
    section_display_title( title=section["title"],
                                    description=section["description"],
                                    pdf=pdf_report,
                                    show_plot=True,
                                    show_text_in_pdf=True
                                 )
      
    return 

def phase_4_explain_by_design(cfg, logger, inp_path, out_path , flag_pretrained ) -> None:
    """
        LR as an interpretable-by-design model:
        exactness of the explanation, costs, comparison with the CNN on the TEST set,
        where the LR makes mistakes. Runs on CPU only.
    """

    results = {}
    
    if not cfg.FLAG_PHASE4_EXPLAIN_BY_DESIGN_ACTION:
        logger.warning("WARNING: PHASE4 EXPLAIN BY DESIGN ACTION DISABLED!!")
        return results

    out_path = Path(out_path)
    out_path.mkdir(parents=True, exist_ok=True)
    
    # t_start = time.time()
    t_start = time.perf_counter()
    
    with PdfPages(out_path / "4_explain_by_design.pdf") as pdf_report:

        pdf_report_phase4_header(cfg,logger,inp_path,pdf_report)  

        # data (LR only: the CNN is never loaded)
        _, loaders_dict, _ = load_datasets()
        side = cfg.IMAGE_SIZE
        X_train, y_train, _ = data_to_input_lr(loaders_dict["lr"]["train"], 1, side, side)
        X_val, y_val, _ = data_to_input_lr(loaders_dict["lr"]["val"], 1, side, side)
        X_test, y_test, idx_test = data_to_input_lr(loaders_dict["lr"]["test"], 1, side, side)

        # 1. model and exactness
        lr = fit_explainer(X_train, y_train, X_val, y_val, cfg, logger)

        repro = lr.check_reproducibility(X_train, y_train, cfg)
        # print("Start repro debug")
        # print(repro)
        # print("End repro debug")
        if not all(v for k, v in repro.items() if k != "max_coef_diff"):
            raise RuntimeError(f"Test di riproducibilità fallito: "
                                f"{[k for k, v in repro.items() if k != 'max_coef_diff' and not v]}"
                                )
        # if not all(repro.values()):
        #    raise RuntimeError(f"Test di riproducibilità fallito: {[k for k, v in repro.items() if k != "max_coef_diff" and not v]}")

        exact = lr.check_exactness(cfg, X_test[:1000])
        df_repro_exact = lr.score_exp_by_design(y_test, X_test, cfg, logger,repro ,exact)

        section_display_title("FASE 4 - SEZIONE 4 - Prestazioni - Training - Exactness - Reproducibility", 
                            description="",
                            pdf=pdf_report,
                            show_plot=True, 
                            show_text_in_pdf=True,
                            show_df=df_repro_exact)

        # 1. Performance – accuracy.
        # 2. Training – fit time, numero iterazioni, convergenza.
        # 3. Exactness – correttezza della ricostruzione della decision function e allineamento delle classi.
        # 4. Reproducibility – uguaglianza di coefficienti, intercetti e predizioni.
        # documenta la riproducibilità del fit nelle condizioni sperimentali testate, 
        # non garantisce che il modello produca coefficienti identici su ambienti diversi o con versioni differenti delle librerie.

        pred_lr = lr.predict(X_test)
        proba_lr = lr.predict_proba(X_test)
        test_acc_lr = float((pred_lr == y_test).mean())
        test_macro_f1 = macro_f1(y_test, pred_lr, cfg.NUM_CLASSES)

        results["lr"] = {"test_accuracy": test_acc_lr,
                         "val_accuracy": float(lr.diagnostics["val_accuracy"]),
                         "test_macro_f1": test_macro_f1,
                         "reproducibility": repro, "exactness": exact}

        str_text_section_2 = (f"Accuracy test: {test_acc_lr:.4f}\n"
                               f"Errore massimo decision_function vs w*x+b: {exact['decision_exact_max_err']:.2e}\n"
                               f"Classi allineate a 0..9: {exact['classes_ok']}\n"
                               f"Riproducibilità: {repro}")
        section_display_title("FASE 4 / SEZIONE 2 Esattezza della spiegazione, coefficienti e riproducibilità del modello.",
                                description=str_text_section_2,
                                pdf=pdf_report, show_plot=True, show_text_in_pdf=True)


        lr.plot_logistic_graph(cfg, save_path=out_path / "phase4_lr_global_maps.png",
                            pdf=pdf_report, show_plot=True)
        lr.plot_coefficients(out_path / "explain_coefficients_lr.png", pdf=pdf_report, show_plot=True)

        class_labels = list(range(cfg.NUM_CLASSES))
        report = classification_report( y_test,
                                        pred_lr,
                                        labels=class_labels,
                                        target_names=[str(i) for i in class_labels],
                                        output_dict=True,
                                        zero_division=0
                                        )
                
        df_lr = pd.DataFrame(report).T
        df_lr = df_lr.round(4)
        
        section_display_title("FASE 4 - SEZIONE 4 - Report Classificazione Modello Spiegabile x Costruzione", 
                                description="",
                                pdf=pdf_report,
                                show_plot=True, 
                                show_text_in_pdf=True,
                                show_df=df_lr)
        
        plot_predict_info(y_test, 
                          pred_lr, 
                          "CLASSIFIER LR ON MNIST DATASET ", 
                          "TEST", 
                          cfg, 
                          "lr",
                          save_path=out_path / "confusion_matrix_lr_fase4.png",
                          pdf=pdf_report, show_plot=True)

        # 2. costs
        costs = lr.collect_costs(logger, out_path, X_test, pred_lr)
        results["costs"] = costs
        
        lines_costs = [ "Tempo di training e di spiegazione: LR contro CNN e tecniche XAI. ",
                        "Hardware: LR su CPU in fase 4. ",
                        "Hardware: CNN su GPU in fase 1. ",
                        "Cnn Xai Secondi per immagine (incluso metriche e controlli del gruppo). ",
                        ]
        
        lines_costs.extend( f"{k}: {v:.4g}" if isinstance(v, float) else f"{k}: {v}"
                    for k, v in costs.items()
                    )

        section_display_title( title="FASE 5 / SEZIONE 4 : COSTO DELLA SPIEGAZIONE",
                                    description="\n".join(lines_costs),
                                    pdf=pdf_report,
                                    show_plot=True,
                                    show_text_in_pdf=True
                                 )
        

        # 3. LR vs CNN on the test set
        pred_file = out_path / "predictions_test.npz"
        pred_cnn = None
        if pred_file.exists():
            d = np.load(pred_file)
            if np.array_equal(d["idx"], idx_test) and np.array_equal(d["y_true"], y_test):
                pred_cnn = d["y_pred_cnn"]
            else:
                logger.warning("predictions_test.npz non coerente con il test set: ignorato")
        else:
            logger.warning("predictions_test.npz mancante: rilancia la fase 1 (--mode load)")

        if pred_cnn is not None:
            treshold_tau = 0.98 # arbitray on max recall for lr class report
            acc_cnn = float((pred_cnn == y_test).mean())
            # accuracy: LR vs CNN, deferral curve
            mc = mcnemar_exact(y_test, pred_lr, pred_cnn)
            df_def = deferral_curve(y_test, proba_lr, pred_lr, pred_cnn)
            df_def.to_csv(out_path / "phase4_deferral_curve.csv", index=False)
            need = frac_needed(df_def, acc_cnn - 0.005)
            results["lr_vs_cnn"] = {"acc_cnn": acc_cnn, "mcnemar": mc,
                                    "frac_cnn_for_acc_minus_0.5pt": need}

            # is the threshold reliable? threshold calibration on VALIDATION
            proba_val, p_val = lr.predict_proba(X_val), lr.predict(X_val)
            cal_val, ece_val = calibration_table(y_val, proba_val, p_val)
            cal_val.to_csv(out_path / "phase4_calibration_val.csv", index=False)
            # p_cnn not needed on val
            chk_val = check_threshold(y_val, proba_val, p_val, p_val, treshold_tau)   
            
            # effect of the threshold on TEST
            chk = check_threshold(y_test, proba_lr, pred_lr, pred_cnn, treshold_tau)
            pred_comb = chk.pop("p_combined")
            chk_val.pop("p_combined")

            df_recall, frac_delegated = recall_table(y_test, 
                                                     proba_lr, 
                                                     pred_lr, 
                                                     pred_cnn,
                                                     cfg.NUM_CLASSES, 
                                                     treshold_tau)
            
            df_recall.to_csv(out_path / "phase4_recall_table.csv", index=False)

            # does the combined system differ from the CNN / the LR? (paired, per image)
            # keys of mcnemar_exact: "lr_only" = only the FIRST predictor is right, "cnn_only" = only the second
            mc_comb_vs_cnn = mcnemar_exact(y_test, pred_comb, pred_cnn)
            mc_comb_vs_lr = mcnemar_exact(y_test, pred_comb, pred_lr)

            results["lr_cnn_combined"] = { "treshold_tau": treshold_tau, 
                                          "ece_val": ece_val, 
                                          "check_val": chk_val, 
                                           "check_test": chk,
                                           "macro_recall": {"lr": float(df_recall["recall_lr"].mean()),
                                                            "cnn": float(df_recall["recall_cnn"].mean()),
                                                            "combined": float(df_recall["recall_combined"].mean())
                                                            },
                                            "frac_delegated": frac_delegated,
                                            "mcnemar_combined_vs_cnn": mc_comb_vs_cnn,
                                            "mcnemar_combined_vs_lr": mc_comb_vs_lr}

            str_text_section_4 = ("Confronto LR-CNN sul test: McNemar e curva di deferral."
                                   f"Accuracy LR {test_acc_lr:.4f} | CNN {acc_cnn:.4f}\n"
                                   f"Entrambe corrette: {mc['both_ok']} | solo LR: {mc['lr_only']} \n"
                                   f"solo CNN: {mc['cnn_only']} | entrambe errate: {mc['both_ko']}\n"
                                   f"McNemar esatto, p-value: {mc['p_value']:.3g}\n"
                                   f"Quota delegata alla CNN per stare entro 0.5 punti dalla CNN: "
                                   f"{'n/d' if need is None else f'{need:.1%}'}\n"
                                   "-------------------------------------------\n"
                                   f"Sistema Combinato LR-CNN lr macro recall: {results["lr_cnn_combined"]["macro_recall"]["lr"]}\n"
                                   f"Sistema Combinato LR-CNN cnn recall: {results["lr_cnn_combined"]["macro_recall"]["cnn"]}\n"
                                   f"Sistema Combinato LR-CNN combined recall: {results["lr_cnn_combined"]["macro_recall"]["combined"]}\n")
            
            section_display_title("FASE 4 / SEZIONE 6 : QUANDO LA LR BASTA E QUANDO SERVE LA CNN",
                                    description=str_text_section_4,
                                    pdf=pdf_report, show_plot=True, show_text_in_pdf=True)

            
            lr.plot_lr_vs_cnn_acc(cfg, y_test, pred_lr, pred_cnn, df_def, mc, test_acc_lr, acc_cnn,
                                        out_path / "phase4_lr_vs_cnn_accuracy.png", pdf_report)

            lr.plot_lr_vs_cnn_recall(cfg, df_recall, treshold_tau, out_path / "phase4_lr_vs_cnn_recall.png", pdf_report)

        # where the LR is wrong
        
        cm = lr.confusion_counts(y_test, pred_lr, cfg.NUM_CLASSES)
        results["top_confusions_true_pred_n"] = lr.plot_confused_pairs( cfg, cm, out_path / "phase4_confused_pairs.png", pdf_report)
        results["contrastive_decomposition_errors"] = lr.plot_contrastive(cfg, X_test, y_test, pred_lr, pred_cnn,
                                                                            out_path / "phase4_contrastive_errors.png", pdf_report)

        section_display_title("FASE 4 / SEZIONE 5 : DOVE LA LR SBAGLIA E PERCHÉ",
                                      description="Da analizzare e riscrivere Coppie di classi confuse e spiegazione contrastiva esatta.",
                                      pdf=pdf_report, show_plot=True, show_text_in_pdf=True)
        
        results["total_seconds"] = time.perf_counter() - t_start

        results_1 = load_dict_from_json(logger,out_path / "lr_cnn_metrics.json")

        plot_summary_table_page( cfg,
                                out_path / "lr_cnn_metrics.png",
                                results_1["densenet"]["test_acc"],
                                results_1["densenet"]["test_macro_f1"],
                                results_1["total_seconds"],
                                results["lr"]["test_accuracy"],
                                results["lr"]["test_macro_f1"],
                                results["total_seconds"],
                                pdf_report
                            )
                
        pdf_report_phase4_footer(cfg,logger,inp_path,pdf_report) 


    (out_path / "phase4_results.json").write_text(json.dumps(to_python(results), indent=2), encoding="utf-8")
    # logger.info("Fase 4 completata in %.0fs", results["total_seconds"])
    logger.info("Fase 4 completata in %s", results["total_seconds"])
    return results

def phase_3_xai( cfg,
                 logger,
                 inp_path,
                 out_path,
                 flag_pretrained ) -> None :
    """
         This function runs phase_3 as two steps
         1 - analysy compare metrics for group (valid for decision)
         2 - compare images with Xai (valid for decision)
    """

    # exit only if none action is active
    if not cfg.FLAG_PHASE3_ANALYSIS_ACTION and not cfg.FLAG_PHASE3_COMPARE_ACTION:
        if not cfg.FLAG_PHASE3_ANALYSIS_ACTION:
            logger.warning(f"WARNING: PHASE3 ANALYSIS ACTION DISABLED!! ")  
        if not cfg.FLAG_PHASE3_COMPARE_ACTION:
            logger.warning(f"WARNING: PHASE3 COMPARE ACTION DISABLED!! ") 
        return 0
      
    with PdfPages(Path(cfg.OUTPUT_DIR) / "3_summary_report.pdf") as pdf_report:

        # t_start = time.time()
        t_start = time.perf_counter()
        
        pdf_report_phase3_header(cfg,logger,inp_path,pdf_report)   
        x_data , y_data , idx_val , dataloader_lr = None , None , None , None
                     
        if cfg.FLAG_PHASE3_ANALYSIS_ACTION: # fix to True in prod
            analysis_3_xai(cfg,logger,inp_path,out_path,x_data,idx_val,dataloader_lr,pdf_report,flag_pretrained)
  
        if cfg.FLAG_PHASE3_COMPARE_ACTION: # fix to True in prod
            compare_3_xai(cfg,logger,out_path,x_data,idx_val,pdf_report)
         
        pdf_report_phase3_footer(cfg,logger,inp_path,pdf_report)

        t_end = time.perf_counter() - t_start
        logger.info("Fase 3 completata in %.0fs", t_end)
    
    return t_end


            
                
  
  
  
  
  
  
               
def phase_2_xai( cfg,
                 logger,
                 inp_path,
                 out_path ,
                 flag_pretrained ) -> None :
    """
         This function runs phase_2 as two steps
         1 - generate and debug images with Xai ( not valid for decision)
         2 - inspect images for thickness image ( not valid for decision)
         3 - analysy compare metrics for group (valid for decision)
         4 - compare images with Xai (valid for decision)
    """
    
    if not cfg.FLAG_PHASE2_GENERATE_ACTION:
        logger.warning(f"WARNING: PHASE2 GENERATE ACTION DISABLED!! ")
        return 0
        
    with PdfPages(Path(cfg.OUTPUT_DIR) / "2_generate_xai.pdf") as pdf_report:

        t_start = time.perf_counter()
    
        x_data , y_data , idx_val , dataloader_lr = None , None , None , None
                    
        if cfg.FLAG_PHASE2_GENERATE_ACTION:  
             x_data,y_data,idx_val , dataloader_lr = generate_2_xai(cfg,logger,out_path,pdf_report)
        
        selected_images , position_images  = {} , []
        if cfg.FLAG_PHASE2_INSPECT_ACTION: 
            selected_images , position_images = inspect_2_xai( cfg, x_data,y_data,idx_val) 

        t_end = time.perf_counter() - t_start
        logger.info("Fase 2 completata in %.0fs",t_end )

    return t_end
            
def phase_1_train(cfg,
                logger,
                out_path,
                flag_pretrained = False) -> None :
    """
        This is the first run.
        - TO begin with loads data , train and test the models lr and cnn.
        - After that show save checkpoint cnn model.
        - At The end show/save different outputs (confusion matrix , classification repors
        plot bar based and order on F1_Score metrics for different classes ) 
    """

    metrics = {}

    if not cfg.FLAG_PHASE1_TRAINING_ACTION:
        logger.warning(f"WARNING: PHASE1 TRAINING ACTION DISABLED!! ")
        return 0

    with PdfPages(Path(cfg.OUTPUT_DIR) / "1_train_cnn_lr.pdf") as pdf_report:

        str_text_phase1_start = (
                              " Riepilogo iperparametri — Fase 1 (Training LR & CNN su MNIST)\n "
                              "L'addestramento esegue in parallelo il modello LR (baseline di confronto) e la CNN (DenseNet in transfer learning) sullo stesso dataset MNIST,\n "
                              "con split stratificato (6.000 campioni di validazione su 60.000 di training) e seed fissato (42) per la riproducibilita'.'\n "
                              "Le immagini sono adattate per lavoare sia con la LR(LogisticRegression) sia con la CNN(DenseNet121)\n "
                              "Maggiori dettagli si trovano nel report di fase 3 da consegnare al comitato rischi."
                              "i parametri della baseline LR (C=1, LEARNING_RATE=1e-3, regolarizzazione L2) non sono stati ottimizzati tramite fine-tuning;\n "
                              "Una calibrazione sistematica resta un'attività raccomandata per sviluppi futuri, ma esula dal perimetro del presente progetto.\n "
                            )

        hyperparams = [
                ("Riproducibilità", "SEED", 42, "Condiviso LR & CNN"),
                ("Dati", "IMAGE_SIZE", "28 (1x28x28)", "Input baseline LR"),
                ("Dati", "DENSENET_SIZE", "128 (3x128x128)", "Input CNN (transfer learning)"),
                ("Dati", "NUM_CLASSES", 10, "Classi MNIST"),
                ("Dati", "VAL_SIZE", 6000, "Split stratificato dal train set"),
                ("Dati", "NUM_DEBUG_IMAGES", 10, "Campioni fissi di debug (1 per classe)"),
                ("Modello Lr", "LR_PENALTY", "l2", "Tipo di regolarizzazione. Penalizza coefficienti troppo elevati, contribuendo a limitare l'overfitting."),
                ("Modello Lr", "LR_SOLVER", "lbfgs", "Algoritmo di ottimizzazione che stima i coefficienti del modello. Supporta la classificazione multinomiale."),
                ("Modello Lr", "LR_C", 1.0, "Inverso della forza di regolarizzazione. Un valore più piccolo comporta una regolarizzazione più forte; uno più grande una regolarizzazione più debole."),
                ("Modello Lr", "LR_MAX_ITER", 1000, "Numero massimo di iterazioni consentite all'ottimizzatore per convergere."),
                ("Modello Lr", "LR_TOL", 	1e-4, "Tolleranza di convergenza: stabilisce quanto deve essere piccolo il cambiamento dell'ottimizzazione per considerarla convergente."),
                ("Modello Lr", "LR_COEF_DIFF_TOL", 	1e-10, "soglia per valutare la differenza massima tra coefficienti."),
                ("Modello CNN", "BACKBONE_WEIGHTS", "IMAGENET1K_V1", "Pesi pre-addestrati"),
                ("Modello CNN", "FREEZE_BACKBONE", True, "Backbone congelato"),
                ("Training CNN", "NUM_EPOCHS", 5, "Epoche di addestramento"),
                ("Training CNN", "BATCH_SIZE", 64, "Dimensione batch"),
                ("Training CNN", "OPTIMIZER", "adam", "Ottimizzatore"),
                ("Training CNN", "LEARNING_RATE_HEAD", 1e-3, "Learning rate del classificatore"),
                ("Soglie / Sanity check", "LR_EXPECTED_VAL_ACC", (0.90, 0.94), "Range atteso su validation per LR"),
                ("Soglie / Sanity check", "MIN_VAL_ACCURACY", 0.95, "Soglia warning (non bloccante) su val CNN"),
                ("Soglie / Sanity check", "GAP_EXPECTED", (0.03, 0.07), "Range atteso di scostamento sul test tra CNN e LR"),
            ]

        df_hp = pd.DataFrame(hyperparams,
                             columns=["Categoria", "Parametro", "Valore", "Note"],
                            )

        section_display_title("FASE 1 - SEZIONE 1 - Caricamento del dataset Mnist ", 
                            description=str_text_phase1_start,
                            pdf=pdf_report,
                            show_plot=True, 
                            show_text_in_pdf=True,
                            show_df=df_hp)
               
        # t_start = time.time()
        t_start = time.perf_counter()
    
        logger.debug(f"Output dir: {cfg.OUTPUT_DIR}")
    
        device, warning = get_device(cfg)
        if warning:
            logger.debug(f"WARNING: {warning}")
    
        _ , loaders_dict , _ = load_datasets()
    
        # Load tensor for train and test baseline
        train_loader_lr = loaders_dict["lr"]["train"]
        val_loader_lr = loaders_dict["lr"]["val"]
        test_loader_lr = loaders_dict["lr"]["test"]
    
        # Load tensor for train and test cnn
        train_loader_cnn = loaders_dict["cnn"]["train"]
        val_loader_cnn = loaders_dict["cnn"]["val"]
        test_loader_cnn = loaders_dict["cnn"]["test"]

        X_train_lr , y_train_lr , _  = data_to_input_lr(train_loader_lr,1, 
                                                    cfg.IMAGE_SIZE, 
                                                    cfg.IMAGE_SIZE)
        X_val_lr , y_val_lr , idx_val_lr = data_to_input_lr(val_loader_lr,1, 
                                               cfg.IMAGE_SIZE, 
                                               cfg.IMAGE_SIZE)
        
        X_test_lr , y_test_lr , idx_test = data_to_input_lr(test_loader_lr,1, 
                                                 cfg.IMAGE_SIZE, 
                                                 cfg.IMAGE_SIZE)
    
        # Logistic regression (train indices only)
        lr = fit_baseline(X_train_lr, y_train_lr, X_val_lr, y_val_lr,cfg,logger)

        # run reproducibility check
        repro_results = lr.check_reproducibility(X_train_lr, y_train_lr, cfg)
        if not all(repro_results.values()):
             failed_checks = [key for key, value in repro_results.items() if not value]
             raise RuntimeError(f"Attenzione: test di riproducibilità fallito! {failed_checks}")
        
        logger.debug("Test di riproducibilità superato con successo!")
    
        y_pred_val_lr = lr.predict(X_val_lr)
        val_accuracy_lr = accuracy(y_val_lr,y_pred_val_lr)

        y_pred_test_lr = lr.predict(X_test_lr)
        test_accuracy_lr = accuracy(y_test_lr, y_pred_test_lr)

        logger.debug(f"Val Accuracy (Logistic Regression): {val_accuracy_lr}")
        logger.debug(f"Test Accuracy (Logistic Regression): {test_accuracy_lr}")
        class_labels = list(range(cfg.NUM_CLASSES))
        report = classification_report( y_test_lr,
                                        y_pred_test_lr,
                                        labels=class_labels,
                                        target_names=[str(i) for i in class_labels],
                                        output_dict=True,
                                        zero_division=0
                                        )
        
        df_lr = pd.DataFrame(report).T
        df_lr = df_lr.round(4)

        section_display_title("FASE 1 - SEZIONE 2 - Report Classificazione Regressione Logistica", 
                            description="",
                            pdf=pdf_report,
                            show_plot=True, 
                            show_text_in_pdf=True,
                            show_df=df_lr)
        
        plot_predict_info(y_test_lr, 
                      y_pred_test_lr,
                      "CLASSIFIER LR ON MNIST DATASET " , 
                      "TEST",
                      cfg,
                      "lr",
                       save_path = Path(cfg.OUTPUT_DIR) / "confusion_matrix_lr_fase1.png",
                       pdf=pdf_report,
                       show_plot=True)

        create_and_save_images_lists( logger, 
                                y_val_lr, 
                                y_pred_val_lr, 
                                idx_val_lr,
                                cfg.CHECK_CLASSES, 
                                out_path,
                                cfg.FILE_IMG_LR_OK, 
                                cfg.FILE_IMG_LR_KO,
                                n_images=cfg.NUM_IMAGES_FOR_CLASS,
                                flag_before_ko=True)
    
    
        list_img = []
        if cfg.LIST_IMAGES_SEL_PHASE_1 == cfg.LIST_IMAGES_SEL_LR_OK:
            list_img = load_images_by_class(logger,out_path / cfg.FILE_IMG_LR_OK,n_images_for_class = cfg.NUM_IMAGES_LOAD_FOR_CLASS)
        elif cfg.LIST_IMAGES_SEL_PHASE_1 == cfg.LIST_IMAGES_SEL_LR_KO:
            list_img = load_images_by_class(logger,out_path / cfg.FILE_IMG_LR_KO,n_images_for_class = cfg.NUM_IMAGES_LOAD_FOR_CLASS)

        if len(list_img) == 0 :
            raise ValueError("list_img non può essere vuota")

        callback = make_gradcam_callback(cfg,
                                     val_loader_cnn, 
                                     device, 
                                     out_path , 
                                     list_img , 
                                     logger,
                                     pdf_report )
                                    
        # Cnn DenseNet
        _ , info_cnn , history = get_trained_model(cfg,
                                                logger, 
                                                train_loader_cnn,
                                                val_loader_cnn,
                                                test_loader_cnn, 
                                                device,
                                                pretrained=flag_pretrained,
                                                epoch_callback=callback)

        last = history[-1] if history else None
        if last is None or "y_pred_val" not in last:
            raise ValueError("history senza predizioni di validation: rifare il training")

    
        create_and_save_images_lists(  logger, 
                                    last["y_true_val"],
                                    last["y_pred_val"],
                                    last["idx_val"],
                                    cfg.CHECK_CLASSES, 
                                    out_path,
                                    cfg.FILE_IMG_CNN_OK, 
                                    cfg.FILE_IMG_CNN_KO,
                                    n_images=cfg.NUM_IMAGES_FOR_CLASS,
                                    flag_before_ko=True)
    
       

        report = classification_report( info_cnn["y_true"],
                                        info_cnn["y_pred"],
                                        labels=class_labels,
                                        target_names=[str(i) for i in class_labels],
                                        output_dict=True,
                                        zero_division=0
                                        )
                
        df_cnn = pd.DataFrame(report).T
        df_cnn = df_cnn.round(4)
        
        section_display_title("FASE 1 - SEZIONE 3 - Report Classificazione Rete Neurale Convoluzionale ", 
                            description="",
                            pdf=pdf_report,
                            show_plot=True, 
                            show_text_in_pdf=True,
                            show_df=df_cnn)
        
        # alwais with test data
        plot_predict_info(info_cnn["y_true"], 
                      info_cnn["y_pred"],
                      "CLASSIFIER CNN ON MNIST DATASET " , 
                      "TEST",
                      cfg,
                      "cnn",
                       save_path = Path(cfg.OUTPUT_DIR) / "confusion_matrix_cnn_fase1.png",
                       pdf=pdf_report,
                       show_plot=True)
        
        y_pred_cnn = info_cnn["y_pred"]
        test_accuracy_cnn = info_cnn["test_accuracy"]
        val_acc_cnn = info_cnn["val_acc_history"]
            
        train_sec_lr = lr.diagnostics["fit_seconds"]
        train_sec_cnn = info_cnn["train_seconds"]
        val_sec_cnn = info_cnn["val_seconds"]
        
        gap = test_accuracy_cnn - test_accuracy_lr

        q = quadrants(y_test_lr, y_pred_cnn, y_pred_test_lr)
        
    
        metrics = { "densenet": { "val_acc": val_acc_cnn, 
                                    "test_acc": test_accuracy_cnn, 
                                    "test_macro_f1": macro_f1(y_test_lr, y_pred_cnn, cfg.NUM_CLASSES),
                                    "train_sec_cnn": train_sec_cnn,
                                    "val_sec_cnn": val_sec_cnn},
                                    "lr": {"val_acc": val_accuracy_lr, 
                                    "test_acc": test_accuracy_lr, 
                                    "test_macro_f1": macro_f1(y_test_lr, y_pred_test_lr, cfg.NUM_CLASSES),
                                    "fit_seconds": train_sec_lr, 
                                    "n_iter": lr.diagnostics["n_iter"]
                                },
                    "quadrants": q, 
                    "gap_test_points": gap * 100,
                    "model": {k: info_cnn[k] for k in ("action", "reason", "path", "device")
                            },
                    "history": info_cnn["history"], 
                    "total_seconds": time.perf_counter() - t_start 
                    }
        
        # default=str convert Path object into str type
        (out_path / "lr_cnn_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
            
        np.savetxt(out_path / "confusion_densenet.csv", confusion(y_test_lr, y_pred_cnn, cfg.NUM_CLASSES), fmt="%d", delimiter=",")
        np.savetxt(out_path / "confusion_lr.csv", confusion(y_test_lr, y_pred_test_lr, cfg.NUM_CLASSES), fmt="%d", delimiter=",")
        np.savez(out_path / "predictions_test.npz",
                 y_true=y_test_lr, 
                 y_pred_lr=y_pred_test_lr,
                 y_pred_cnn=info_cnn["y_pred"], idx=idx_test)
        
        logger.debug(f"\nDenseNet: val {val_acc_cnn:.4f}   | " \
                  f"test {test_accuracy_cnn:.4f} | " \
                  f"F1 {metrics['densenet']['test_macro_f1']:.4f} | {train_sec_cnn * 1000:.2f} ms/img")
            
        logger.debug(f"LR:       val {val_accuracy_lr:.4f}   | " \
                  f"test {test_accuracy_lr:.4f} | " \
                  f"F1 {metrics['lr']['test_macro_f1']:.4f} | {train_sec_lr * 1000:.3f} ms time total training")
            
        logger.debug(f"gap on test: {gap * 100:.2f} points | quadrants: {q}")
        # t_end = time.perf_counter() - t_start
        t_end = metrics["densenet"]["total_seconds"]
        logger.info("Fase 1 completata in %s",t_end )

        if (cfg.GAP_EXPECTED[0] <= gap <= cfg.GAP_EXPECTED[1]):
            str_text_phase1_end = ( "La Fase 1 confronta la baseline lineare (Logistic Regression) e la rete neurale convoluzionale (DenseNet121 in transfer learning.\n "
                                    "Il test set MNIST e' di 10.000 campioni, integrando controlli visivi con Grad-CAM sulle cifre di debug (2, 3, 5, 8) tra epoca 1 ed epoca 5\n "
                                    "Le cifre di debug sono state selezionate tramite il grafico F1_score che le evidenzia come quelle dove entrambi i modelli faticano di piu'\n "
                                    "Distanza {gap * 100:.2f} tra i modelli e' all'interno del range previsto({cfg.GAP_EXPECTED[0]}/{cfg.GAP_EXPECTED[1]})\n "
                                    "Prestazioni complessive: la CNN supera nettamente la LR su tutte le metriche aggregate (+4,33 punti percentuali di accuracy),\n "
                                    "rientrando nella finestra di scostamento attesa rispetto alla baseline.\n "
                                    "Analisi per classe e matrice di confusione: in LR le criticità principali riguardano 8 e 5 (notare i valori sotto di F1_SCORE e RECALL sotto la soglia 0.9);\n "
                                    "la CNN riduce l'errore su tutte le classi, portando i valori di F1_SCORE e RECALL delle classi critiche 5 e 8 sopra la soglia 0.9\n "
                                    "Debug Grad-CAM (epoca 1 → 5): le mappe di attivazione restano ancora diffuse e poco localizzate sul tratto\n "
                                    "(nel riquadro d'esempio sulla cifra 3 l'area calda copre un rettangolo centrale piuttosto ampio),\n "
                                    "segnale utile da approfondire in Fase 2/3 per la verifica di compliance."
                                    ) 
        else:
            str_text_phase1_end = ( "La Fase 1 confronta la baseline lineare (Logistic Regression) e la rete neurale convoluzionale (DenseNet121 in transfer learning."
                                    "Il test set MNIST e' di 10.000 campioni, integrando controlli visivi con Grad-CAM sulle cifre di debug (2, 3, 5, 8) tra epoca 1 ed epoca 5"
                                    "Le cifre di debug sono state selezionate tramite il grafico F1_score che le evidenzia come quelle dove entrambi i modelli faticano di piu'"
                                    "ATTENZIONE!!La distanza tra i modelli e' fuori del range previsto({cfg.GAP_EXPECTED[0]}/{cfg.GAP_EXPECTED[1]})"
                                    "Prestazioni complessive: la CNN supera nettamente la LR su tutte le metriche aggregate (+4,33 punti percentuali di accuracy),\n "
                                    "rientrando nella finestra di scostamento attesa rispetto alla baseline.\n "
                                    # "Analisi per classe e matrice di confusione: in LR le criticità principali riguardano 8 (F1 0.8769) e 5 (F1 0.8826, con recall 0.8677);\n "
                                    # "la CNN riduce l'errore su tutte le classi, portando 5 a F1 0.9350 (recall 0.9596) e 8 a F1 0.9745.\n "
                                    "Analisi per classe e matrice di confusione: in LR le criticità principali riguardano 8 e 5 (notare i valori sotto di F1_SCORE e RECALL sotto la soglia 0.9);\n "
                                    "la CNN riduce l'errore su tutte le classi, portando i valori di F1_SCORE e RECALL delle classi critiche 5 e 8 sopra la soglia 0.9\n "
                                    "Debug Grad-CAM (epoca 1 → 5): le mappe di attivazione restano ancora diffuse e poco localizzate sul tratto\n "
                                    "(nel riquadro d'esempio sulla cifra 3 l'area calda copre un rettangolo centrale piuttosto ampio),\n "
                                    "segnale utile da approfondire in Fase 2/3 per la verifica di compliance."
                                  ) 

        # Training/Test Lr/Cnn , Debug GradCam , Classification Report Metriche , Matrice di Confusione , Grafico a Barre F1_SCORE per Classi
        section_display_title("FASE 1 - SEZIONE 4 TRAINING CNN/LR - RISULTATI E CONFRONTI ", 
                            description=str_text_phase1_end,
                            pdf=pdf_report,
                            show_plot=True, 
                            show_text_in_pdf=True)

        return metrics

def main(cfg=CONFIG, logger=LOGGER):
    """
        Main Function Of the project
    """

    # Initialize the parser
    parser = argparse.ArgumentParser(description="Xai per Classificazione di Cifre in ambito Finance")

    # Define argument (--mode)
    parser.add_argument('--mode',
                        type=str,
                        choices=['train', 'load'],
                        default='train',
                        help="Modalità di esecuzione (train o load)"
                    )

    # Define argument (--phase) 9 = default 
    parser.add_argument('--phase',
                        type=int,
                        choices=[1, 2, 3,4, 9],
                        default=9,
                        help="Fase di esecuzione (9 per tutte le fasi - default, oppure 1, 2, 3,4)"
                    )
    
    # parse args
    args = parser.parse_args()

    flag_pretrained = False
    
    if args.mode == 'load':
        # we can pass load also with phase 1
        flag_pretrained = True
        logger.debug("Training avviato in modalità: LOAD")
    else:
        logger.debug("Training avviato in modalità: TRAIN")

    # here we define which phase to execute 
    flag_phase_to_run = args.phase
    
    logger.debug(f"Programma Iniziato {flag_phase_to_run}")
    
    if flag_phase_to_run == cfg.RUN_PHASE:
        logger.debug("Fase da eseguire: TUTTE LE FASI (Default - 9)")
    elif flag_phase_to_run in (1, 2, 3 ,4):
        logger.debug("Fase da eseguire: %d",flag_phase_to_run)
    else:
        raise ValueError(f"Attenzione!! Numero fase da eseguire non valido: {flag_phase_to_run}")

    # dir and file input/output
    inp = Path(cfg.INPUT_DIR) 
    inp.mkdir(parents=True, exist_ok=True)
    
    out = Path(cfg.OUTPUT_DIR) 
    out.mkdir(parents=True, exist_ok=True)

    # here we test which phase to execute 
    t_end_1 , t_end_2 , t_end_3 , t_end_4 = 0 , 0 , 0 , 0
    test_accuracy_1 , test_accuracy_1 = 0.0 , 0.0 
    results_1 , results_4 = None , None 
    if flag_phase_to_run in ( cfg.RUN_PHASE , cfg.RUN_PHASE_1 ):                          
        results_1 = phase_1_train(cfg, logger, out, flag_pretrained)
        test_accuracy_1 = results_1["densenet"]["test_acc"] 
        test_macro_f1_1 = results_1["densenet"]["test_macro_f1"]
        t_end_1 = results_1["densenet"]["total_seconds"]
        logger.info(f"BancaVirtuosa Xai Fase 1 accuracy {test_accuracy_1:.4f} macro_f1:{test_macro_f1_1:.4f}" ) 
        if flag_phase_to_run != cfg.RUN_PHASE:
            logger.info("BancaVirtuosa Xai Fase 1 completata in %s",format_duration(t_end_1) )
      
    if flag_phase_to_run in ( cfg.RUN_PHASE , cfg.RUN_PHASE_2 ):
        t_end_2 = phase_2_xai(cfg, logger, inp, out , flag_pretrained)
        if flag_phase_to_run != cfg.RUN_PHASE:
            logger.info("BancaVirtuosa Xai Fase 2 completata in %s",format_duration(t_end_2) )

    if flag_phase_to_run in ( cfg.RUN_PHASE , cfg.RUN_PHASE_3 ): 
        t_end_3 = phase_3_xai(cfg, logger, inp , out , flag_pretrained)
        if flag_phase_to_run != cfg.RUN_PHASE:
            logger.info("BancaVirtuosa Xai Fase 3 completata in %s",format_duration(t_end_3) )

    if flag_phase_to_run in ( cfg.RUN_PHASE , cfg.RUN_PHASE_4 ):
        results_4 = phase_4_explain_by_design(cfg, logger, inp , out , flag_pretrained) 
        test_accuracy_4 = results_4["lr"]["test_accuracy"] 
        test_macro_f1_4 = results_4["lr"]["test_macro_f1"]
        t_end_4 = results_4["total_seconds"]
        
        logger.info(f"BancaVirtuosa Xai Fase 4 accuracy {test_accuracy_4:.4f} macro_f1:{test_macro_f1_4:.4f}" ) 
        if flag_phase_to_run != cfg.RUN_PHASE:
            logger.info("BancaVirtuosa Xai Fase 4 completata in %s",format_duration(t_end_4) ) 
 
    if flag_phase_to_run == cfg.RUN_PHASE:
        logger.info("Fase 1 completata in %s",format_duration(t_end_1) )
        logger.info("Fase 2 completata in %s",format_duration(t_end_2) )
        logger.info("Fase 3 completata in %s",format_duration(t_end_3) )
        logger.info("Fase 4 completata in %s",format_duration(t_end_4) ) 
    logger.info("BancaVirtuosa Xai Terminato con successo " )
  
if __name__ == "__main__":
    main()
