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

# Conflict between colab and last numy version
# where could ben substitide from np.trapezoid
# AttributeError: module 'numpy' has no attribute 'trapz'
if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid

from matplotlib.backends.backend_pdf import PdfPages

from lr_baseline import fit_baseline
from lr_explainer import fit_explainer
from config import CONFIG 
from constants import GROUPS_RESULT_OK_KO , GROUPS_RESULT_BOTH_OK , GROUPS_RESULT_BOTH_KO
from constants import GROUPS_RESULT_LR_OK_CNN_KO , GROUPS_RESULT_LR_KO_CNN_OK 

from data import data_to_input_lr, load_datasets
from utility import  load_images_by_class , read_text_for_html


from logger import LOGGER
from metrics import accuracy, confusion, macro_f1, quadrants  
from outputs import plot_predict_info , plot_quadrants_balance_info , plot_logistic_graph
from outputs import section_display_title , section_display_content 
from outputs import to_json_safe , parse_space_array , parse_curves_dict
from outputs import normalize_json_records
from training import get_device, get_trained_model , evaluate_model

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
from xai.outputs_xai import plot_ig_completeness_errors , plot_stability_group
from xai.compare_xai import run_comparison_maps_cnn , run_comparison_cnn_lr 
from xai.compare_xai import paired_bootstrap_shap
from xai.metrics_xai import summarize_xai_comparisons , summarize_cnn_lr_comparisons

from xai import build_techniques
from xai.shap_explainer import make_background

from pdf_report import pdf_report_phase3_header , pdf_report_phase3_footer
from utility import check_csv_vs_json_mask_sens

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
    
    device, warning = get_device(cfg)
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
    if not all(repro_results.values()):
        failed_checks = [key for key, value in repro_results.items() if not value]
        raise RuntimeError(f"Attenzione: test di riproducibilità fallito! {failed_checks}")
    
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
        
        # plot_stability_group(cfg,
        #                      json_path=out_path / f"stage2_compare1_results_{group}.json", 
        #                      save_path=out_path / f"stability_lime_shap_pred_cnn_{group}.png", 
        #                      target="pred_cnn",
        #                      tech_names=("lime", "shap"), 
        #                      log_rel=False,
        #                      pdf=pdf_report,
        #                      show_plot=True, 
        #                      show_text_in_pdf=False
        #                      )
                        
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
    # ig_records, ig_summary = plot_ig_completeness_errors(cfg,
    #                                                     json_path=out_path / f"stage2_compare1_results_{group}.json",
    #                                                     threshold=cfg.IG_MAX_COMPLETENESS_ERROR,
    #                                                     group_order=("both_ok", "lr_ko_cnn_ok", "lr_ok_cnn_ko", "both_ko"),
    #                                                     # group_order=active_groups,
    #                                                     log_y=False,
    #                                                     save_path=out_path / f"ig_completeness_errors_{group}.png",
    #                                                     pdf=pdf_report,
    #                                                     show_plot=True, 
    #                                                     show_text_in_pdf=False
    #                                                     )

    # if ig_summary is not None:
    #         print(ig_summary)       
              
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
    if not all(repro_results.values()):
        failed_checks = [key for key, value in repro_results.items() if not value]
        raise RuntimeError(f"Attenzione: test di riproducibilità fallito! {failed_checks}")
    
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
                   pdf_report=None ):
    """
          X_data = X_val_lr must be the same value of the function compare 2 xai
          In the next version we can modify both to pass argument instead of
          read again the dataset
    """

    
    X_val_lr = x_data
    idx_to_pos_lr = idx_val_lr
    val_loader_lr = dataloader 
    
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

    section_display_title("FASE 3 : ANALISI IMMAGINI SOTTILI E SPESSE ", 
                        description="Immagini originali con le maschere sovrapposteper ogni coppia dei parametri soglia e dilatazione ",
                        pdf=pdf_report,
                        show_plot=True, 
                        show_text_in_pdf=True)
                                                                                                      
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
                                    
                                    
    section_display_title("DOMANDA: Le immagini sono visualizzate correttamente ?", 
                            description="Risultato: tutte le maschere sono simili all'originale.",
                            pdf=pdf_report,
                            show_plot=True, 
                            show_text_in_pdf=True)
        
    # vedere il commento nel report footer 
    # su cfg.FILE_TXT_CONTENTS_SENS_FRAC_MASK)
                         
    logger.debug("Inizio elaborazione grafici summary ")
    json_paths_by_group = { group: out_path / f"stage2_maps_{group}.json"
                                for group in active_groups
                          }
                                            

    section_display_title("FASE 3 : ANALISI SENSIBILITA ALLA FRAZIONE DELLA MASCHERA ", 
                                     description="mask_fraction = pixel appartenenti alla maschera / pixel totali dell'immagine",
                                     pdf=pdf_report,
                                     show_plot=True, 
                                     show_text_in_pdf=True)
    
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
                                        
    section_display_title("DOMANDA: Quanto spazio occupa la cifra nell'immagine ?", 
                            description="Risultato: In tutti i gruppi Dilation espande molto l'area appartenente alla cifra mentre Threshold ha un effetto più contenuto.",
                            pdf=pdf_report,
                            show_plot=True, 
                            show_text_in_pdf=True)
    # vedere il commento nel report footer 
    # su cfg.FILE_TXT_CONTENTS_SENS_FRAC_MASK)
                              
    section_display_title("FASE 3 : ANALISI RIASSUNTIVA SENSIBILITA SPIEGAZIONI XAI ALLA DILATAZIONE DELLA MASCHERA ", 
                            description="Verifica se la maggiore importanza riscontrata all'interno della figura è una proprietà effettiva della spiegazione XAI, oppure dipende, in parte, dall'espansione della maschera.",
                            pdf=pdf_report,
                            show_plot=True, 
                            show_text_in_pdf=True)
    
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


    section_display_title("DOMANDA: La maggiore importanza riscontrata all'interno della figura è una proprietà effettiva della spiegazione XAI, oppure dipende, in parte, dall'espansione della maschera. ?", 
                            description="Risultato:una parte rilevante dell'attribuzione non e' esattamente sui pixel del tratto centrale, ma cade attorno ai contorni (la corona di 1 pixel aggiunta dalla dilatazione) confermando quanto indicato dal primo grafico.",
                            pdf=pdf_report,
                            show_plot=True, 
                            show_text_in_pdf=True)
    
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


    

    section_display_title("FASE 3 :  ANALISI SENSIBILITA SPIEGAZIONI XAI ALLA DILATAZIONE DELLA MASCHERA ", 
                                description="Verifica le metriche del_auc e del_gain per ogni tecnica XAI.",
                                pdf=pdf_report,
                                show_plot=True, 
                                show_text_in_pdf=True)
    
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

    section_display_title("DOMANDA: Quale tecnica XAI emerge come la più fedele al modello CNN ?", 
                        description="Risultato:SHAP mostra tra tutte le tecniche il valore più basso di deletion quindi una maggiore fedelta' rispetto al modello CNN.",
                        pdf=pdf_report,
                        show_plot=True, 
                        show_text_in_pdf=True)
                             

    # da testare in fase 2
    # records_del = normalize_json_records(records_del)
    # ERRORE BLOCCANTE
    logger.debug("start deletion_curves_all ")
    records_del = json.loads((out_path / "deletion_curves_all.json").read_text(encoding="utf-8"))
    
    len_debug_1 = len(records_del[0]["fractions"])
    len_debug_2 = len(records_del[0]["random_curve"])
    len_debug_3 = len(records_del[0]["curves"])
    logger.debug(f"2 len_debug {len_debug_1} {len_debug_2} {len_debug_3} ")

    group_debug = {r.get("group") for r in records_del}
    target_debug = {r.get("target") for r in records_del}
    logger.debug(f"2 group_debug={sorted(group_debug, key=str)} target_debug={sorted(target_debug, key=str)}")

    type_debug = type(records_del[0]["curves"]["gradcam"])
    logger.debug(f"2 type_debug {type_debug}")
    
    records_del = normalize_json_records(records_del)
    section_display_title("FASE 3 : ANALISI  XAI FEDELTA' XAI RISPETTO AL MODELLO ", 
                                    description="Verifica le metriche di deletion e il plot della deletion curve per ogni tecnica XAI.",
                                    pdf=pdf_report,
                                    show_plot=True, 
                                    show_text_in_pdf=True)
       
    for target_name in ("pred_cnn", "true"):
        logger.info(f"start deletion curve graph {target_name} ")
        plot_deletion_curves_all(cfg,
                                records=records_del,
                                target=target_name,
                                save_path=out_path / f"deletion_curves_all_{target_name}.png",
                                pdf=pdf_report,
                                show_plot=True, 
                                show_text_in_pdf=False 
                                )
                                     
        logger.info(f"start metrics_xai_all {target_name} ")
        plot_metrics_xai_all(cfg,
                            filename=out_path / "xai_metrics_all_2.csv",
                            save_path=out_path / "xai_cnn_deletion_summary",
                            pdf=pdf_report,
                            show_plot=True, 
                            show_text_in_pdf=False )
                        
        logger.info(f"start read xai_cnn_deletion_summary {target_name} ")

        df = pd.read_csv(out_path / "xai_cnn_deletion_summary.csv")
        ci_gain = paired_bootstrap_shap(df,metric="del_gain",sample_col="index")
        ci_auc = paired_bootstrap_shap(df,metric="del_auc",sample_col="index")


        section_display_title("FASE 3 : ANALISI  DIFFERENZE CON INTERVALLO DI CONFIDENZA METRICA del_auc TRA SHAP E LE ALTRE TECNICHE ", 
                                description="  Verifica se il grafico mostra valori positivi che mostrano valori di del_auc per Shap sempre favorevoli",
                                pdf=pdf_report,
                                show_plot=True, 
                                show_text_in_pdf=True)
        
        plot_paired_bootstrap_comparisons( cfg,
                                            ci_gain=ci_gain,
                                            ci_auc=ci_auc,
                                            save_path=out_path / "paired_bootstrap_deletion.png",
                                            pdf=pdf_report,
                                            show_plot=True, 
                                            show_text_in_pdf=False
                                            )

        section_display_title("DOMANDA: Shap(500 campioni) e Lime(100 campioni) del_auc è sempre inferiore al corrispondente valore calcolato per la stessa immagine con le altre tecniche XAI ?", 
                                description="Il grafico mostra valori sempre superiori allo zero per del_auc di Shap all'interno dell'intervallo di confidenza",
                                pdf=pdf_report,
                                show_plot=True, 
                                show_text_in_pdf=True)
                                            
        
        
        section_display_title("FASE 3 : ANALISI  XAI PARAMETRIZZAZIONE NUMERO CAMPIONI PER SHAP E LIME", 
                                        description=" Controlla la stabilita' di Shap e Lime eseguendo di nuovo la spiegazione modificando lievemente il parametro di riproducibilita'",
                                        pdf=pdf_report,
                                        show_plot=True, 
                                        show_text_in_pdf=True)
        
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
    

        section_display_title("DOMANDA: Shap(500 campioni) e Lime(1000 campioni) sono stabili o contengono del rumore ?", 
                                        description="Risultato:Fissato un soglia=0.8 dell'indice di correlazione di spearman tra le due esecuzioni di Lime Shap si nota molto rumore in Lime (spearman=0.54) mentre Shap si avvicina alla soglia(spearman=0.73)",
                                        pdf=pdf_report,
                                        show_plot=True, 
                                        show_text_in_pdf=True)
        
        
        section_display_title("FASE 3 : ANALISI  XAI ERRORI DI COMPLETEZZA PER INTEGRATED GRADIENCE", 
                                                description="Verifica eventuali errori di completezza durante le spiegazioni di Integrated Gradience",
                                                pdf=pdf_report,
                                                show_plot=True, 
                                                show_text_in_pdf=True)
        
        # here we show the completeness error for IG 
        ig_records, ig_summary = plot_ig_completeness_errors(cfg,
                                                         json_path=out_path / f"stage2_compare1_results_{group}.json",
                                                         threshold=cfg.IG_MAX_COMPLETENESS_ERROR,
                                                         group_order=("both_ok", "lr_ko_cnn_ok", "lr_ok_cnn_ko", "both_ko"),
                                                         # group_order=active_groups,
                                                         log_y=False,
                                                         save_path=out_path / f"ig_completeness_errors_{group}.png",
                                                         pdf=pdf_report,
                                                         show_plot=True, 
                                                         show_text_in_pdf=False
                                                         )

        if ig_summary is not None:
            print(ig_summary)

        section_display_title("DOMANDA:  Integrated Gradicence ha commesso errori di completezza ?", 
                            description="Risultato: Non sono stati riscontrati errori di completeezza da parte di IG",
                            pdf=pdf_report,
                            show_plot=True, 
                            show_text_in_pdf=True)
                                                
                                 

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

    section_display_title("FASE 3 : ACCORDO FRA TECNICHE XAI e ACCORDO TRA XAI e LR", 
                            description="Verifica l'indice di correlazione di Spearman(+ alto meglio e') e TopK Ios(intersection of Union)  ",
                            pdf=pdf_report,
                            show_plot=True, 
                            show_text_in_pdf=True)
                                                                 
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
                                  
            section_display_title("DOMANDA: Quali sono le tecniche XAI che mostrano maggiore accordo ?", 
                                        description="Risultato: Shap e Integrated Gradience da una parte e Lime/Occlusion(perturbazioni) sono le tecniche che mostrano maggiore accordo",
                                        pdf=pdf_report,
                                        show_plot=True, 
                                        show_text_in_pdf=True)
            
            summarize_xai_comparisons(df_metrics,
                                      save_path=out_path / f"comparison_stats_{group}_xai.csv")  
                                      
            plot_xai_comparison_statistics( cfg,
                                            f"Confronto statistico dell'accordo tra tecniche XAI - {group}",
                                            _csv_path=out_path / f"comparison_stats_{group}_xai.csv",
                                           save_path=out_path / f"xai_comparison_stats_{group}_maps_cnn",
                                           pdf=pdf_report,
                                           show_plot=True, 
                                           show_text_in_pdf=False)

            section_display_title("DOMANDA: Quali sono le tecniche XAI che mostrano maggiore accordo dal punto di vista statistico ?", 
                                description="Risultato: Anche dal punto di vista statistico Shap e Integrated Gradience da una parte e Lime/Occlusion(perturbazioni) sono le tecniche che mostrano maggiore accordo",
                                pdf=pdf_report,
                                show_plot=True, 
                                show_text_in_pdf=True)
          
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
                                   
            
            section_display_title("DOMANDA: Quali sono le tecniche XAI che mostrano maggiore accordo con la LR ?", 
                                description="Risultato: Integrated Gradience e' in assoluto la tecnica XAI che mostra maggiore accordo con la LR.",
                                pdf=pdf_report,
                                show_plot=True, 
                                show_text_in_pdf=True)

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

            section_display_title("DOMANDA: Quali sono le tecniche XAI che mostrano maggiore accordo con la LR dal punto di vista statistico?", 
                                            description="Risultato: Integrated Gradience e' in assoluto la tecnica XAI che mostra maggiore accordo con la LR anche a livello statistico.",
                                            pdf=pdf_report,
                                            show_plot=True, 
                                            show_text_in_pdf=True)
            
                                                                            
        logger.debug(f"end {_json_path}") 
         
    return 


def phase_4_explain_by_design(cfg,
                            logger,
                            inp_path,
                            out_path ) -> None :
    """
        This is the last run.
        usign Lr as intepretable by design model
    """

    metrics = {}

    if not cfg.FLAG_PHASE4_EXPLAIN_BY_DESIGN_ACTION:
        logger.warning(f"WARNING: PHASE2 EXPLAIN BY DESIGN ACTION DISABLED!! ")
        return
        
    with PdfPages(Path(cfg.OUTPUT_DIR) / "4_explain_by_design.pdf") as pdf_report:
               
        t_start = time.time()
    
        logger.debug(f"Fase 4 Output dir: {cfg.OUTPUT_DIR}")
    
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
        lr = fit_explainer(X_train_lr, y_train_lr, X_val_lr, y_val_lr,cfg,logger)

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

        section_display_title("FASE 3 : LR COME MODELLO SPIEGABILE PER COSTRUZIONE", 
                                    description="Verifica i coefficienti del modello e spiega il suo comportamento ",
                                    pdf=pdf_report,
                                    show_plot=True, 
                                    show_text_in_pdf=True)
        
        plot_logistic_graph(lr.get_model(), 
                            cfg, 
                            save_path = Path(cfg.OUTPUT_DIR) / "phase0_lr_global_maps.png",
                            pdf=pdf_report,
                            show_plot=True)
        
        plot_predict_info(y_test_lr, 
                          y_pred_test_lr,
                          "CLASSIFIER LR ON MNIST DATASET " , 
                          "TEST",
                          cfg,
                          "lr",
                          save_path = Path(cfg.OUTPUT_DIR) / "confusion_matrix_lr_fase4.png",
                          pdf=pdf_report,
                          show_plot=True) 

        lr.plot_lr_coefficients(cfg.OUTPUT_DIR / "explain_coefficients_lr.png",
                                pdf=pdf_report,
                                show_plot=True) 

        section_display_title("FASE 3 : QUALI SONO LE CLASSI DOVE IL MODELO SBAGLIA", 
                                description=" Le classi dove il modello sbaglia ",
                                pdf=pdf_report,
                                show_plot=True, 
                                show_text_in_pdf=True)  

def phase_3_xai( cfg,
                 logger,
                 inp_path,
                 out_path ) -> None :
    """
         This function runs phase_3 as two steps
         1 - analysy compare metrics for group (valid for decision)
         2 - compare images with Xai (valid for decision)
    """

    logger.info(f"start phase_3_xai 1 ")
    
    # exit only if none action is active
    if not cfg.FLAG_PHASE3_ANALYSIS_ACTION and not cfg.FLAG_PHASE3_COMPARE_ACTION:
        if not cfg.FLAG_PHASE3_ANALYSIS_ACTION:
            logger.warning(f"WARNING: PHASE3 ANALYSIS ACTION DISABLED!! ")  
        if not cfg.FLAG_PHASE3_COMPARE_ACTION:
            logger.warning(f"WARNING: PHASE3 COMPARE ACTION DISABLED!! ") 
        return 
      
    with PdfPages(Path(cfg.OUTPUT_DIR) / "3_summary_report.pdf") as pdf_report:
    
        pdf_report_phase3_header(cfg,logger,inp_path,pdf_report)
            
        x_data , y_data , idx_val , dataloader_lr = None , None , None , None
                     
        if cfg.FLAG_PHASE3_ANALYSIS_ACTION: # fix to True in prod
    
            section_display_title("FASE 3 : INIZIO ANALISI XAI ", 
                                description="GRAD CAM - IG - SHAP - LIME - OCCLUSION - LR",
                                pdf=pdf_report,
                                show_plot=True, 
                                show_text_in_pdf=True)
            
            analysis_3_xai(cfg,logger,inp_path,out_path,x_data,idx_val,dataloader_lr,pdf_report)

            section_display_title("FASE 3 : FINE ANALISI XAI ", 
                                description="GRAD CAM - IG - SHAP - LIME - OCCLUSION - LR",
                                pdf=pdf_report,
                                show_plot=True, 
                                show_text_in_pdf=True)
            
        if cfg.FLAG_PHASE3_COMPARE_ACTION: # fix to True in prod

            section_display_title("FASE 3 : INIZIO ACCORDO E COMPARAZIONE XAI ", 
                                description="GRAD CAM - IG - SHAP - LIME - OCCLUSION - LR",
                                pdf=pdf_report,
                                show_plot=True, 
                                show_text_in_pdf=True)
    
            compare_3_xai(cfg,logger,out_path,x_data,idx_val,pdf_report)
        
            section_display_title("FASE 3 : FINE ACCORDO E COMPARAZIONE XAI ", 
                                description="GRAD CAM - IG - SHAP - LIME - OCCLUSION - LR",
                                pdf=pdf_report,
                                show_plot=True, 
                                show_text_in_pdf=True)
            
        pdf_report_phase3_footer(cfg,logger,inp_path,pdf_report)


            
                
  
  
  
  
  
  
               
def phase_2_xai( cfg,
                 logger,
                 inp_path,
                 out_path ) -> None :
    """
         This function runs phase_2 as two steps
         1 - generate and debug images with Xai ( not valid for decision)
         2 - inspect images for thickness image ( not valid for decision)
         3 - analysy compare metrics for group (valid for decision)
         4 - compare images with Xai (valid for decision)
    """
    
    if not cfg.FLAG_PHASE2_GENERATE_ACTION:
        logger.warning(f"WARNING: PHASE2 GENERATE ACTION DISABLED!! ")
        return 
        
    with PdfPages(Path(cfg.OUTPUT_DIR) / "2_generate_xai.pdf") as pdf_report:
        # EXPLORE AND COMPARE
        if cfg.SECTION_DISPLAY_ON:
            content_html , content_txt = read_text_for_html(inp_path / cfg.FILE_TXT_CONTENTS_PHASE2_XAI)
            section_display_content("Fase2:Inizio Elaborazione Xai", 
                                content_html=content_html,
                                content_txt=content_txt )
   
        t_start = time.time()
    
        x_data , y_data , idx_val , dataloader_lr = None , None , None , None
                    
        if cfg.FLAG_PHASE2_GENERATE_ACTION:  
             x_data,y_data,idx_val , dataloader_lr = generate_2_xai(cfg,logger,out_path,pdf_report)
        
        selected_images , position_images  = {} , []
        if cfg.FLAG_PHASE2_INSPECT_ACTION: 
            selected_images , position_images = inspect_2_xai( cfg, x_data,y_data,idx_val) 
        
         
       
       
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
        return metrics

    with PdfPages(Path(cfg.OUTPUT_DIR) / "1_train_cnn_lr.pdf") as pdf_report:
    
        if cfg.SECTION_DISPLAY_ON:
            section_display_title( "Fase1:Training CNN - Eseguire solo con GPU", 
                                       "Training/Test Debug GradCam , Metriche , Matrice di Confusione , Grafico a Barre F1_SCORE per Classi")
                
        t_start = time.time()
    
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
        
    
        metrics = {  "densenet": {
                         "val_acc": val_acc_cnn, 
                         "test_acc": test_accuracy_cnn, 
                         "test_macro_f1": macro_f1(y_test_lr, y_pred_cnn, cfg.NUM_CLASSES),
                         "train_sec_cnn": train_sec_cnn,
                         "val_sec_cnn": val_sec_cnn},
                         "lr": {"val_acc": val_accuracy_lr, 
                         "test_acc": test_accuracy_lr, 
                         "test_macro_f1": macro_f1(y_test_lr, y_pred_test_lr, cfg.NUM_CLASSES),
                         "fit_seconds": train_sec_lr, 
                         "n_iter": lr.diagnostics["n_iter"]},
                         "quadrants": q, "gap_test_points": gap * 100,
                         "model": {k: info_cnn[k] for k in ("action", "reason", "path", "device")},
                         "history": info_cnn["history"], "total_seconds": time.time() - t_start 
                    }
        
        # default=str converte gli oggetti Path in str
        (out_path / "lr_cnn_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
            
        np.savetxt(out_path / "confusion_densenet.csv", confusion(y_test_lr, y_pred_cnn, cfg.NUM_CLASSES), fmt="%d", delimiter=",")
        np.savetxt(out_path / "confusion_lr.csv", confusion(y_test_lr, y_pred_test_lr, cfg.NUM_CLASSES), fmt="%d", delimiter=",")
        
        logger.debug(f"\nDenseNet: val {val_acc_cnn:.4f}   | " \
                  f"test {test_accuracy_cnn:.4f} | " \
                  f"F1 {metrics['densenet']['test_macro_f1']:.4f} | {train_sec_cnn * 1000:.2f} ms/img")
            
        logger.debug(f"LR:       val {val_accuracy_lr:.4f}   | " \
                  f"test {test_accuracy_lr:.4f} | " \
                  f"F1 {metrics['lr']['test_macro_f1']:.4f} | {train_sec_lr * 1000:.3f} ms/img")
            
        logger.debug(f"gap on test: {gap * 100:.2f} points | quadrants: {q}")
        # print(f"checkpoint: {info_cnn['path']}\n | total {time.time() - t_start:.0f}s")
        logger.debug(f"checkpoint: {info_cnn['path']}\n | total {time.perf_counter() - t_start:.0f}s")
        return metrics

def main(cfg=CONFIG, logger=LOGGER):
    """
        Main Function Of the project
    """

    # Initialize the parser
    parser = argparse.ArgumentParser(description="Xai per Classificazione di Cifre in ambito Finance")

    # Define argument (--mode)
    parser.add_argument(
        '--mode',
        type=str,
        choices=['train', 'load'],
        default='train',
        help="Modalità di esecuzione (train o load)"
    )

    # Define argument (--phase) 9 = default 
    parser.add_argument(
        '--phase',
        type=int,
        choices=[1, 2, 3, 9],
        default=9,
        help="Fase di esecuzione (9 per tutte le fasi - default, oppure 1, 2, 3)"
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
    
    logger.info(f"Programma Iniziato {flag_phase_to_run}")
    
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
    if flag_phase_to_run in ( cfg.RUN_PHASE , cfg.RUN_PHASE_1 ):                          
        phase_1_train(cfg, logger, out, flag_pretrained)
      
    if flag_phase_to_run in ( cfg.RUN_PHASE , cfg.RUN_PHASE_2 ):
        phase_2_xai(cfg, logger, inp, out)

    if flag_phase_to_run in ( cfg.RUN_PHASE , cfg.RUN_PHASE_3 ): 
        phase_3_xai(cfg, logger, inp , out)
        
    if flag_phase_to_run in ( cfg.RUN_PHASE , cfg.RUN_PHASE_4 ):
        phase_4_explain_by_design(cfg, logger, inp , out) 
        
    logger.info("Programma Terminato")

if __name__ == "__main__":
    main()
