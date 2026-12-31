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

def format_duration(seconds):
    """
         Format seconds to value more readble 
    """
    seconds = int(seconds)

    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    return f"{hours:02d}h {minutes:02d}m {seconds:02d}s"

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


def plain_text_old(raw_txt: str) -> str:
    """
         This functions format the html text into simple txt
         and normalize spaces tab and newline
    """
    unescaped = html.unescape(raw_txt or "")
    return " ".join(unescaped.split())

def plain_text(raw_txt: str) -> str:
    """
        This functions format the html text into simple txt
        and normalize spaces tab and newline
    """
    unescaped = html.unescape(raw_txt or "")

    lines = [ " ".join(line.split())
                 for line in unescaped.splitlines()
            ]

    return "\n".join(lines).strip()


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

def section_display_title_old( title,
                            description="",
                            pdf=None,
                            show_plot=True,
                            show_text_in_pdf=False
                        ):
    """
        This function show the title and description and generate
        an A4 landscape page into PDF.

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
        clean_description = plain_text(description)
        clean_title = plain_text(title)

        # An auto return for title and description
        wrapped_title = textwrap.fill(
            clean_title,
            width=75,
            break_long_words=False,
            break_on_hyphens=False
        )

        wrapped_description = "\n".join(textwrap.fill( line,
                                                    width=105,
                                                    break_long_words=False,
                                                    break_on_hyphens=False
                                                    )
                                        for line in clean_description.splitlines())

        # A4 landscape
        fig = plt.figure(figsize=(11.69, 8.27))

        # centered title
        fig.text( 0.5, 0.91,
                wrapped_title,
                ha="center",
                va="top",
                fontsize=19,
                fontweight="bold",
                family="DejaVu Sans",
                linespacing=1.3
            )

        # Description with margins 
        # The rows are algnment to a sx
        fig.text( 0.12, 0.76,
                    wrapped_description,
                    ha="left",
                    va="top",
                    fontsize=13,
                    linespacing=1.5,
                    family="DejaVu Sans"
                )

        try:
            pdf.savefig(fig)
        finally:
            plt.close(fig)





def section_display_title( title,
                        description="",
                        pdf=None,
                        show_plot=True,
                        show_text_in_pdf=False,
                        show_df: pd.DataFrame | None = None
                            ):
            """
    
            This function show the title and description and optionally
            a Dataframe. It generates an A4 landscape page into PDF.
    
            It doesn't create a new page into pdf but adds
            the same title and description to the current page.
    
            With this code Title and description don't occupy a 
            separate page but don't leave too much empty space
            from itself and the next figure.
        
            """
            df_html = ""
            if show_df is not None and not show_df.empty:
                df_html = f"""<div style="margin-top: 16px; overflow-x: auto;">
                            {show_df.to_html(index=False, border=0, classes="xai-df")}
                            </div>
                            <style>
                            .xai-df {{
                                width: 100%;
                                border-collapse: collapse;
                                font-size: 13px;
                                background-color: #ffffff;
                            }}
                            .xai-df th, .xai-df td {{
                                border: 1px solid #dadce0;
                                padding: 6px 10px;
                                text-align: left;
                                vertical-align: top;
                            }}
                            .xai-df th {{
                                background-color: #e8f0fe;
                                color: #174ea6;
                                font-weight: 600;
                            }}
                            .xai-df tr:nth-child(even) td {{
                                background-color: #f8f9fa;
                            }}
                        </style>
                        """

            html = f"""<div style="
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
                    {df_html}
                </div>
                """

            if show_plot:
                display(HTML(html))

            if show_text_in_pdf and pdf is not None:
                clean_description = plain_text(description)
                clean_title = plain_text(title)

                wrapped_title = textwrap.fill(clean_title,
                                                width=75,
                                                break_long_words=False,
                                                break_on_hyphens=False,
                                            )

                wrapped_description = "\n".join(textwrap.fill(
                                                        line,
                                                        width=105,
                                                        break_long_words=False,
                                                        break_on_hyphens=False,
                                                    )
                                                    for line in clean_description.splitlines()
                                                )

                # A4 landscape
                fig = plt.figure(figsize=(11.69, 8.27))

                # Titolo centrato
                fig.text(0.5,
                        0.94,
                        wrapped_title,
                        ha="center",
                        va="top",
                        fontsize=17,
                        fontweight="bold",
                        family="DejaVu Sans",
                        linespacing=1.25,
                    )

                # Descrizione allineata a sinistra
                desc_lines = wrapped_description.count("\n") + (1 if wrapped_description else 0)
                desc_top = 0.85
                fig.text(0.06,
                        desc_top,
                        wrapped_description,
                        ha="left",
                        va="top",
                        fontsize=11.5,
                        linespacing=1.35,
                        family="DejaVu Sans",
                    )

                # optional table into the bottom of the same page
                if show_df is not None and not show_df.empty:
                    desc_height = min(0.22, 0.04 + desc_lines * 0.028)
                    table_top = max(0.54, desc_top - desc_height - 0.04)
                    ax = fig.add_axes([0.06, 0.06, 0.88, table_top - 0.06])
                    ax.axis("off")

                    df_str = show_df.astype(str)
                    table = ax.table(
                        cellText=df_str.values,
                        colLabels=df_str.columns,
                        cellLoc="left",
                        colLoc="left",
                        bbox=[0.0, 0.0, 1.0, 1.0],
                    )
                    table.auto_set_font_size(False)
                    table.set_fontsize(8.5)

                    for (row, col), cell in table.get_celld().items():
                        cell.set_edgecolor("#dadce0")
                        cell.set_linewidth(0.6)
                        if row == 0:
                            cell.set_facecolor("#e8f0fe")
                            cell.set_text_props(weight="bold", color="#174ea6")
                        elif row % 2 == 0:
                            cell.set_facecolor("#f8f9fa")
                        else:
                            cell.set_facecolor("#ffffff")

                try:
                    pdf.savefig(fig, bbox_inches="tight", pad_inches=0.25)
                finally:
                    plt.close(fig)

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

        text_to_pdf_page( pdf=pdf,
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
    import warnings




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
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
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
        # 
        # df_report = pd.DataFrame(report).T
        # report_str = df_report.round(4).to_string()
        # if show_plot:
        #     print(report_str)
            # print(df_report.round(4))
        # text_to_pdf_page( pdf,title=f"Report {title} {str_train_test}",text=report_str,show_plot=False)
  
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
        
        if save_path is not None:
            save_fig(fig,cfg,save_path,pdf=pdf,show_plot=show_plot)
                
    finally:
        # fig.clear()
        plt.close(fig)



def plot_summary_table_page( cfg,
                            save_path,
                            accuracy_cnn,
                            f1_score_cnn,
                            time_cnn,
                            accuracy_lr,
                            f1_score_lr,
                            time_lr,
                            pdf=None, 
                            show_plot=True
                        ):
            data = [["1-2-3",
                    f"{accuracy_cnn:.2%}",
                    f"{f1_score_cnn:.2%}",
                    format_duration(time_cnn),
                    "CNN + XAI + ANALYSIS"
                ],
                [ "4",
                  f"{accuracy_lr:.2%}",
                  f"{f1_score_lr:.2%}",
                  format_duration(time_lr),
                  "LR Explainable by Design"
                ]
            ]

            columns = [ "Fasi",
                        "Accuracy",
                        "F1_Score",
                        "Tempo di esecuzione",
                        "Modello"
                    ]

            fig, ax = plt.subplots(figsize=(11.69, 8.27))

            try:
                ax.axis("off")

                ax.set_title("RIEPILOGO FINALE DELLE PRESTAZIONI",
                                fontsize=20,
                                fontweight="bold",
                                pad=35
                            )

                table = ax.table( cellText=data,
                                    colLabels=columns,
                                    cellLoc="center",
                                    colLoc="center",
                                    loc="center",
                                    colWidths=[0.12,0.12, 0.16, 0.25, 0.35]
                                )

                table.auto_set_font_size(False)
                table.set_fontsize(12)
                table.scale(1, 2)

                for (row, col), cell in table.get_celld().items():
                    if row == 0:
                        cell.set_text_props(weight="bold")
                        cell.set_height(0.10)
                    else:
                        cell.set_height(0.12)

                # if pdf:
                #    pdf.savefig(fig, bbox_inches="tight")
                fig.tight_layout()   
                if save_path is not None:
                    save_fig(fig,cfg,save_path,pdf=pdf,show_plot=show_plot)


            finally:
                plt.close(fig)


