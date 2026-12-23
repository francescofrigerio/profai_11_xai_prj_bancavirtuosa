"""
    Plot graph on main
"""
# import json
import math
import numpy as np
import pandas as pd
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from IPython.display import Image, display , HTML
import seaborn as sns
import html
import textwrap
import torch

from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

import json
import numpy as np

import ast
import re

def to_python(obj):
    """
        This function convert recursively into numpy types Python, 
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, dict):
        return {k: to_python(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_python(v) for v in obj]
    return obj
      
def parse_space_array(val):
    """
        this function removes [] and parse number separated by spaces
    """
    if isinstance(val, (list, np.ndarray)):
        return np.asarray(val, dtype=float)
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    cleaned = str(val).strip().strip("[]")
    return np.fromstring(cleaned, sep=" ", dtype=float)
    
def parse_curves_dict(val):
    """
         This function convert curves examining array with check mode
    """
    if isinstance(val, dict):
        return {k: np.asarray(v, dtype=float) for k, v in val.items()}
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return {}
    parsed = eval(str(val), {"__builtins__": {}}, {"array": lambda x: np.asarray(x, dtype=float)})
    return {k: np.asarray(v, dtype=float) for k, v in parsed.items()}
    
def to_json_value(obj):
    """
        Recursive Converts type NumPy/PyTorch into serializable JSON.
    """

    if obj is None or isinstance(obj, (bool, int, str)):
        return obj

    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None

    if isinstance(obj, np.generic):
        return to_json_value(obj.item())

    if isinstance(obj, np.ndarray):
        return to_json_value(obj.tolist())

    if isinstance(obj, torch.Tensor):
        return to_json_value(obj.detach().cpu().tolist())

    if isinstance(obj, dict):
        return {str(key): to_json_value(value) for key, value in obj.items()}

    if isinstance(obj, (list, tuple)):
        return [to_json_value(value) for value in obj]

    raise TypeError(
        f"Tipo non gestito nella serializzazione JSON: {type(obj).__name__}"
    )
    

def to_json_safe(obj):
    """
         Convert to json
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, dict):
        return {k: to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json_safe(v) for v in obj]
    return obj

def parse_numeric_1d(val):

    _NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")

    if isinstance(val, np.ndarray):
        return val.astype(np.float64, copy=False)
    if isinstance(val, (list, tuple)):
        return np.asarray(val, dtype=np.float64)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return np.asarray([], dtype=np.float64)
        try:
            parsed = json.loads(s)
            if isinstance(parsed, (list, tuple, int, float)):
                return np.asarray(parsed, dtype=np.float64)
        except Exception:
            pass
        nums = [float(x) for x in _NUM_RE.findall(s)]
        return np.asarray(nums, dtype=np.float64)
    raise TypeError(f"Tipo non supportato per serie numerica: {type(val).__name__}")

def normalize_json_records(records , 
                      field_1= "fractions" , 
                      field_2 = "random_curve" ,
                      field_3 = "curves" ):
    """
         This function is useful to convert string value
         contained in 3 fields of json file.
         For examples as in file deletion_curve_all.json 
    """
    normalized = []
    for r in records:
        rec = dict(r)
        if field_1 in rec:
            rec[field_1] = parse_numeric_1d(rec[field_1])
        if field_2 in rec:
            rec[field_2] = parse_numeric_1d(rec[field_2])
        if field_3 in rec and isinstance(rec[field_3], dict):
            rec[field_3] = {
                tech: parse_numeric_1d(series)
                for tech, series in rec[field_3].items()
            }
        normalized.append(rec)
    return normalized


def plain_text(raw_txt: str) -> str:
    """
         This functions format the html text into simple txt
         and normalize spaces tab and newline
    """
    unescaped = html.unescape(raw_txt or "")
    return " ".join(unescaped.split())

def plain_text_old(raw_txt: str) -> str:
    
    unescaped = html.unescape(raw_txt).replace("\t", "    ")
    lines = []
    for line in unescaped.splitlines():
        stripped = " ".join(line.split())
        if stripped:
            lines.append(textwrap.fill(stripped, width=95))
    return "\n".join(lines)
   
def text_to_pdf_page_old(pdf, title, text, show_plot=False):
    if pdf is None:
        return
    
    safe_text = text.replace("\t", "    ")
    wrapped_lines = []
    for line in safe_text.splitlines():
        wrapped_lines.append(textwrap.fill(line, width=95, replace_whitespace=False) if line else "")
    final_text = "\n".join(wrapped_lines)

    fig, ax = plt.subplots(figsize=(8.5, 11))
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=12)
    ax.text( 0.0,
              0.96,
              final_text,
              transform=ax.transAxes,
              va="top",
              ha="left",
              family="DejaVu Sans",
              fontsize=8.5,
              wrap=True,
          )
          
    try:
        pdf.savefig(fig, bbox_inches="tight")
    finally:
        plt.close(fig)

def text_to_pdf_page_portrait(pdf, title, text, show_plot=False):
    """
         This function generates a pdf page with A4 format
         with center title and text align to the left
    """

    if pdf is None:
        return

    # Normalizzazione del testo: i newline originali non vengono conservati
    clean_text = " ".join((text or "").split())

    # Larghezza di impaginazione del testo
    wrapped_text = textwrap.fill( clean_text,
                                    width=92,
                                    break_long_words=False,
                                    break_on_hyphens=False
                                )

    # Formato A4 verticale in pollici
    fig = plt.figure(figsize=(8.27, 11.69))

    # Titolo centrato
    fig.text( 0.5,
                0.94,
                title,
                ha="center",
                va="top",
                fontsize=18,
                fontweight="bold",
                family="DejaVu Sans"
            )

    # Testo allineato a sinistra, con margini laterali
    fig.text( 0.11,
                0.87,
                wrapped_text,
                ha="left",
                va="top",
                fontsize=11,
                linespacing=1.45,
                family="DejaVu Sans"
            )

    try:
        pdf.savefig(fig)
    finally:
        plt.close(fig)


def text_to_pdf_page(pdf, title, text, show_plot=False):
    """
        This function generates an autonomous page A4 landascape
        with centened title and text alignment to left
    """

    if pdf is None:
        return

    clean_text = plain_text(text)

    # Format A4 landscape
    fig = plt.figure(figsize=(11.69, 8.27))

    # Title
    fig.text( 0.5,
                0.90,
                title,
                ha="center",
                va="top",
                fontsize=22,
                fontweight="bold",
                family="DejaVu Sans"
            )

    # Text
    fig.text( 0.10,
            0.78,
            clean_text,
            ha="left",
            va="top",
            fontsize=14,
            linespacing=1.5,
            family="DejaVu Sans",
            wrap=True
        )

    try:
        pdf.savefig(fig)
    finally:
        plt.close(fig)

def section_display_title_old(title, description="",pdf=None,show_plot=True, show_text_in_pdf=False):
    html = f"""<div style="margin-top: 35px; margin-bottom: 15px; padding: 12px 16px; 
                border-left: 5px solid #1a73e8; background-color: #f1f3f4; 
                border-radius: 4px; color: #202124;">
                <h3 style="margin: 0 0 5px 0; font-family: sans-serif;">{title}</h3>
                <p style="margin: 0; font-size: 14px; color: #5f6368;">{description}</p>
            </div>
            """
    if show_plot:
        display(HTML(html))
    if show_text_in_pdf and pdf is not None:
        text_to_pdf_page(pdf, title=title, text=description, show_plot=show_text_in_pdf)

def section_display_title( title,
                            description="",
                            pdf=None,
                            show_plot=True,
                            show_text_in_pdf=False
                        ):
    """
        This function show the title and description.
        It doesn't create a new page into pdf but adds
        the same title and description to the current page.

        With this code Title and description don't occupy a 
        separate page but don't leave too much empty space
        from itself and the next figure.
    """

    html = f"""
    <div style="
        margin-top: 35px;
        margin-bottom: 20px;
        padding: 18px 24px;
        background-color: #f1f3f4;
        border-left: 5px solid #1a73e8;
        border-radius: 5px;
        color: #202124;
        font-family: sans-serif;
    ">
        <h2 style="
            margin: 0 0 14px 0;
            text-align: center;
            font-size: 24px;
            font-weight: bold;
        ">
            {title}
        </h2>

        <p style="
            margin: 0;
            font-size: 17px;
            line-height: 1.6;
            text-align: left;
        ">
            {description}
        </p>
    </div>
    """

    if show_plot:
        display(HTML(html))

    if show_text_in_pdf and pdf is not None:
        # text on a single logic row without original newline
        clean_description = plain_text(description)

        # paging with 100 characters
        wrapped_description = textwrap.fill( clean_description,
                                            width=100,
                                            break_long_words=False,
                                            break_on_hyphens=False
                                        )

        # Page A4 title and description into the up side
        fig = plt.figure(figsize=(8.27, 11.69))

        fig.text( 0.5, 0.96,
                    title,
                    ha="center",
                    va="top",
                    fontsize=18,
                    fontweight="bold",
                    family="DejaVu Sans"
                )

        fig.text( 0.11, 0.91,
                    wrapped_description,
                    ha="left",
                    va="top",
                    fontsize=12,
                    linespacing=1.4,
                    family="DejaVu Sans"
                )

        try:
            pdf.savefig(fig)
        finally:
            plt.close(fig)

def section_display_content_old(title, 
                            content_html="",
                            content_txt="",
                            pdf=None,
                            show_plot=True, 
                            show_text_in_pdf=False):
    """
         view html content txt 
    """
    html = f"""
            <style>
                .xai-box table 
                {{
                    width: 100%;
                    border-collapse: collapse;
                    margin: 15px 0;
                    font-size: 14px;
                    background-color: #ffffff;
                }}
                .xai-box th, .xai-box td 
                {{
                    border: 1px solid #dadce0;
                    padding: 8px 12px;
                    text-align: left;
                }}
                .xai-box th 
                {{
                    background-color: #e8f0fe;
                    color: #1967d2;
                    font-weight: bold;
                }}
                .xai-box code 
                {{
                    background-color: #f1f3f4;
                    padding: 2px 5px;
                    border-radius: 3px;
                    font-family: monospace;
                    color: #d93025;
                }}     
            </style>

            <div class="xai-box" style="margin-top: 30px; margin-bottom: 20px; padding: 18px 22px; 
                border-left: 5px solid #1a73e8; background-color: #f8f9fa; 
                border-radius: 6px; color: #202124; font-family: sans-serif; line-height: 1.5;">
                <h3 style="margin: 0 0 12px 0; color: #1a73e8;">{title}</h3>
                <div style="font-size: 14.5px; color: #3c4043;">
                    {content_html}
                </div>
            </div>
    """
    if show_plot:
        display(HTML(html))
        
    if show_text_in_pdf and pdf is not None:
        text=plain_text(content_txt)
        text_to_pdf_page(pdf, title=title, text=text, show_plot=show_text_in_pdf)




def section_display_content( title,
                            content_html="",
                            content_txt="",
                            pdf=None,
                            show_plot=True,
                            show_text_in_pdf=False
                        ):
    """
        This function show the html content into the notebook
        and if the flag_pdf in on creates an A4 pdf page.
    """

    html = f"""
    <style>
        .xai-box table {{
            width: 100%;
            border-collapse: collapse;
            margin: 15px 0;
            font-size: 14px;
            background-color: #ffffff;
        }}

        .xai-box th, .xai-box td {{
            border: 1px solid #dadce0;
            padding: 8px 12px;
            text-align: left;
        }}

        .xai-box th {{
            background-color: #e8f0fe;
            color: #1967d2;
            font-weight: bold;
        }}

        .xai-box code {{
            background-color: #f1f3f4;
            padding: 2px 5px;
            border-radius: 3px;
            font-family: monospace;
            color: #d93025;
        }}
    </style>

    <div class="xai-box" style="
        margin-top: 30px;
        margin-bottom: 20px;
        padding: 20px 24px;
        border-left: 5px solid #1a73e8;
        background-color: #f8f9fa;
        border-radius: 6px;
        color: #202124;
        font-family: sans-serif;
        line-height: 1.6;
    ">

        <h2 style="
            margin: 0 0 18px 0;
            text-align: center;
            font-size: 23px;
            font-weight: bold;
            color: #1967d2;
        ">
            {title}
        </h2>

        <div style="
            font-size: 16px;
            color: #3c4043;
            text-align: left;
        ">
            {content_html}
        </div>

    </div>
    """

    if show_plot:
        display(HTML(html))

    if show_text_in_pdf and pdf is not None:

        text = plain_text(content_txt)

        text_to_pdf_page(
            pdf=pdf,
            title=title,
            text=text
        )

def save_fig(fig, 
             cfg, 
             path: Path , 
             pdf=None, 
             show_plot=True,
             dpi=110, 
             bbox_inches="tight") -> None:
    """
         Colab (IN_NOTEBOOK=True)	
         Codespace (IN_NOTEBOOK=False)
         return None to avoid print(Figure size)
    """
    # converting to Path because it can pass anyway str or Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches=bbox_inches)
    
    try:
        if cfg.IN_NOTEBOOK:
            if pdf is not None:
                pdf.savefig(fig, bbox_inches="tight")

            if show_plot:
                plt.show()
                 
    finally:
        plt.close(fig)
    
    return None

def imshow(img):
    """
        Trasformazione inversa dell'immagine nello spazio dei colori.
        Faccio una trasposta nello spazio dei colori altrimenti
        l'immagine non avrà il colore corretto.
        la normalizzazione è diversa da quella sul dataset
        ma influisce solo sulla visualizzazione
    """

    # Definizione dei valori ImageNet per i 3 canali RGB
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    # Se il tensore è su GPU, lo portiamo su CPU prima di convertirlo in NumPy
    if isinstance(img, torch.Tensor):
        img = img.cpu().detach().numpy()

    # Portiamo i canali alla fine: (C, H, W) -> (H, W, C)
    # Esempio: da (3, 128, 128) diventa (128, 128, 3)
    npimg = np.transpose(img, (1, 2, 0))
    # 2. Denormalizzazione corretta: x = (y * std) + mean
    # NumPy applica automaticamente l'operazione su ogni canale lungo l'ultimo asse
    npimg = (npimg * std) + mean
    plt.imshow(npimg)

    plt.show()

def back_to_image(img):
    # Definizione dei valori ImageNet per i 3 canali RGB
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    # Se il tensore è su GPU, lo portiamo su CPU prima di convertirlo in NumPy
    if isinstance(img, torch.Tensor):
        img = img.cpu().detach().numpy()

    # 1. Portiamo i canali alla fine: (C, H, W) -> (H, W, C)
    # Esempio: da (3, 128, 128) diventa (128, 128, 3)
    npimg = np.transpose(img, (1, 2, 0))

    # 2. Denormalizzazione corretta: x = (y * std) + mean
    # NumPy applica automaticamente l'operazione su ogni canale lungo l'ultimo asse
    npimg = (npimg * std) + mean

    # 3. Clip per evitare che imprecisioni nei float uscano dal range valido [0, 1] per matplotlib
    npimg = np.clip(npimg, 0, 1)

    return npimg

def plot_predict_info(y_true_,
                      y_pred_, 
                      title , 
                      str_train_test,
                      cfg,
                      suffix_file,
                      save_path=None,
                      pdf=None,
                      show_plot=True):
    """
         Plot Confusion Matrix Table
         Classification Report
         BarPlot F1_score
         suffix_file -> lr or cnn
    """

    
    
    # confusion_matrix
    cm = confusion_matrix(y_true_,y_pred_)

    fig, ax = plt.subplots(figsize=(7, 5))
    
    try:
        # ax=ax associates heatmap to axis
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False , ax=ax)
        ax.set_xlabel('Predicted ' + str_train_test)
        ax.set_ylabel('True ' + str_train_test)
        ax.set_title(title + str_train_test)
    
        save_fig(fig,cfg,save_path,pdf=pdf, show_plot=show_plot)

        # Classification report
        class_labels = list(range(cfg.NUM_CLASSES))

        report = classification_report( y_true_,
                                    y_pred_,
                                    labels=class_labels,
                                    target_names=[str(i) for i in class_labels],
                                    output_dict=True,
                                    zero_division=0
                                )

        df_report = pd.DataFrame(report).T
        report_str = df_report.round(4).to_string()
        if show_plot:
            print(report_str)
            # print(df_report.round(4))

        text_to_pdf_page( pdf,title=f"Report {title} {str_train_test}",text=report_str,show_plot=False)
  
        # Extraction f1 scores from report
        f1_scores = [ report[str(i)]["f1-score"]
                    for i in class_labels
                ]

        # Order class for F1-score ascending
        sorted_indices = np.argsort(f1_scores)

        class_labels_sorted = [str(class_labels[i]) for i in sorted_indices]
        f1_scores_sorted = [f1_scores[i] for i in sorted_indices]


        # plot bar
        fig, ax = plt.subplots(figsize=(9, 5))

        bars = plt.bar(class_labels_sorted,
                    f1_scores_sorted,
                    color="steelblue",
                    edgecolor="black"
                )

        ax.set_xlabel("MNIST Class (digit)")
        ax.set_ylabel("F1-score")
        ax.set_title(f"F1-score for class - {title} {str_train_test}")
        ax.set_xticks(class_labels)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

        # Numeric Value upon the bars
        ax.bar_label(bars, fmt="%.3f", padding=3)
        save_path_f1_score = Path(cfg.OUTPUT_DIR) / f"f1_score_{suffix_file}_{str_train_test}.png"
        save_fig(fig,cfg,save_path_f1_score,pdf=pdf, show_plot=show_plot)
        
    finally:
        plt.close(fig)
    

def plot_logistic_graph(model_,
                        cfg , 
                        save_path=None,
                        pdf=None, 
                        show_plot=True
                        ):
    """
        The matrix model_.coef_ has the next shape [10 ,784]:
        so 10 classes = digits and 784 pixels for every classes
        Every element is a coefficient w  learned from model.
        The model use these coefficients to get the score for each classes.
        
        The function get the difference between the coefficient for each class
        and the mean of the coefficients for the same pixel, calculated across all classes.
        This serves to highlight what distinguishes one class from the others,
        rather than simply showing the original coefficient.
        A positive value indicates a coefficient that is higher than the mean across classes for that pixel;
        a negative value indicates a coefficient that is lower.

    
    """
    out_dir_path = Path(cfg.OUTPUT_DIR)  # Converte la stringa in Path
    # if save_path is None: 
    #    save_path = Path(cfg.OUTPUT_DIR) / "phase0_lr_global_maps.png"
    c=cfg.LR_C,    
    rel = model_.coef_ - model_.coef_.mean(axis=0, keepdims=True)

    # 2d-matrix with single graph
    # axes[0,0], axes[0,1], ..., axes[0,4],
    # axes[1,0], axes[1,1], ..., axes[1,4]
    fig, axes = plt.subplots(2, 5, figsize=(11, 4.6))

    try:
        # axes.ravel() convert 2d-matrix in a 1d-array , reading
        # elements from left to right from top to bottom .
        # loop1: k = 0 e ax is the first graph at top left side
        # loop2: k = 1 e ax is the second graph and so on .
        for k, ax in enumerate(axes.ravel()):

            # rel[k] seleziona tutti i coefficienti relativi della classe k: nel nostro esempio, 784 valori=pixels.
            # np.abs(rel[k]) calcola il valore assoluto di ciascun coefficiente. Per esempio, -0.7 diventa 0.7.
            # .max() trova il valore assoluto più grande tra tutti i pixel di quella classe.
            a = max(np.abs(rel[k]).max(), 1e-12)

            # With reshape convert pixels from 1d-array to 2d matrix,
            # to view the image .
            ax.imshow(rel[k].reshape(cfg.IMAGE_SIZE, cfg.IMAGE_SIZE), cmap="seismic", vmin=-a, vmax=a)
            ax.set_title(f"class {k}")
            ax.axis("off")

        fig.suptitle(f"LR global maps (relative coefficients), C={c}")
    
        if save_path is not None:
            save_fig(fig,cfg,save_path,pdf=pdf,show_plot=show_plot)
        
    finally:
        plt.close(fig)
                     
    
def plot_quadrants_info(path , counts_info , logger):
    """
        quadrants plot graph
    """
    names = list(counts_info)
    candidates = [counts_info[n]["candidates"] for n in names]
    selected = [counts_info[n]["selected"] for n in names]

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(x - width/2, candidates, width, label="Immagini disponibili")
    ax.bar(x + width/2, selected, width, label="Immagini selezionate")

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15)
    ax.set_ylabel("Numero immagini")
    ax.set_title("Distribuzione delle immagini nei quattro quadranti")
    ax.legend()

    try:
        fig.tight_layout()
        # fig.savefig(out_path / "quadrants_distribution.png", dpi=150)
        fig.savefig(path, dpi=150)
        try:
            display(Image(str(path)))
        except Exception:
            logger.exception("Impossibile mostrare %s", path)
    finally:
        fig.clear()

def plot_quadrants_balance_info(cfg,
                                save_path, 
                                counts_info, 
                                logger,
                                pdf=None, 
                                show_plot=True):
    """
        Two-panel chart:
        - Left: Available vs. Selected (logarithmic scale to allow for reading both)
        - Right: Focus exclusively on the selected images to verify the balance across quadrants

    """
    names = list(counts_info)
    candidates = [counts_info[n]["candidates"] for n in names]
    selected = [counts_info[n]["selected"] for n in names]

    x = np.arange(len(names))
    width = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Panel 1: general comparison with logaritmic scale
    b1 = ax1.bar(x - width / 2, candidates, width, label="Immagini disponibili")
    b2 = ax1.bar(x + width / 2, selected, width, label="Immagini selezionate")
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=15)
    ax1.set_ylabel("Numero immagini (scala log)")
    ax1.set_title("Disponibili vs Selezionate")
    ax1.legend()
    ax1.bar_label(b1, padding=2, fontsize=8)
    ax1.bar_label(b2, padding=2, fontsize=8)

    # Panel 2: Zoom on only selected images (effective balance)
    b3 = ax2.bar(x, selected, width=0.45, color="#ff7f0e", label="Immagini selezionate")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=15)
    ax2.set_ylabel("Numero immagini selezionate")
    ax2.set_title("Bilanciamento immagini selezionate per quadrante")
    ax2.set_ylim(0, max(selected) * 1.2 if selected else 10)
    ax2.bar_label(b3, padding=2, fontsize=9, fontweight="bold")

    try:
        fig.tight_layout()
        # fig.savefig(path, dpi=150)
        # try:
        #     display(Image(str(path)))
        # except Exception:
        #     logger.exception("Impossibile mostrare %s", path)
        if save_path is not None:
            save_fig(fig,cfg,save_path,pdf=pdf,show_plot=show_plot)
                
    finally:
        # fig.clear()
        plt.close(fig)

