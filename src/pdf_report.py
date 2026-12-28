
# try and install pypdf
try:
    from pypdf import PdfWriter
except ImportError:
    import subprocess
    import sys

    subprocess.check_call([ sys.executable, "-m", "pip", "install", "pypdf"])

    from pypdf import PdfWriter

from pathlib import Path
from pypdf import PdfWriter

import matplotlib.pyplot as plt 

from outputs import section_display_title , section_display_content , format_duration
from utility import  read_text_for_html          

# put space at the end of every row
rpt_phase2_sections_generate = {
    "start_generate": {
        "title": "FASE 2 : SEZIONE 1  GENERAZIONE DATI LR E CNN PER SPIEGAZIONI XAI ",
        "description": (
            "Caricamento del Dataset Mnist e test su LR e CNN. \n\n"
            "Visualizzazione immagini con Grad-Cam per Debug. \n\n" 
            "Selezione delle immagini da spiegarte in base alle classi dove i modelli sono piu' deboli (2,3,5,8). \n\n"
            "Le classi sono divise in gruppi/quadranti in base all'esito delle previsioni : lr e cnn entrambe corrette oppure entrambe errata oppure una sola errata. \n\n" 
            "Le classi sono visualizzatr su un grafico a barre in ordine crescente dal peggiore al migliore per la metrica F1_SCORE. \n\n"
       )
    },
    "run_generate": {
            "title": "FASE 2 - SEZIONE 2 - INIZIO GENERAZIONE MAPPE XAI ",
            "description": (
                "Loop di generazione su tutte le tecniche XAI (GradCam , Lime , Shap , Occlusion , Integrated Gradience). \n\n"
                "Le spiegazione sono eseguite sempre sulla classe da spiegare. \n\n"
                "Solo in caso di errori lr o cnn sulla casse vera in modo da avere una spiegazione in + in caso di errore da parte dei modelli. \n\n"
                "Spiegare anche classe vera in caso di successo significa invece spiegare due volte la stessa classe. \n\n"
                "Spiegando la classe predetta chiediamo alla tecnica di spiegare perché la CNN ha assegnato quella classe. \n\n"
                "Spiegando la classe vera solo in caso di errore chiediamo alla tecnica di spiegare l'evidenza a favore della classe corretta. \n\n"
                "Spiegare la classe vera quando la CNN o la LR classificano correttamente per cui le classi predetta e reale coincidono sarebbe solo un inutile duplicato della spiegazione. \n\n"

            )
        },
    "end_generate": {
        "title": "FASE 2 - SEZIONE 3 - FINE GENERAZIONE MAPPE XAI ",
        "description": (
            "DOMANDA: Le immagini sono visualizzate correttamente rispetto all'immagine reale ? \n\n"
            "LR e Integrated Gradience sono simili tra loro ed emergono come le tecniche che visulaizzano le immagini in modo molto simili a quella reale. \n\n"
            "Anche Shap visualizza un immagine molto simili a quelle reale solo è più sfuocata perchè si è scelto un background sfuocato invece del nero visto che lo sfondo del MNIST e' gia' nero. \n\n"
            "Potrebbe valere la pena fare altri test usando un background nero con SHAP per valutare le differenze. \n\n"
            "DATI DI OUTPUT: le mappe XAI sono salvate sul file stage2_maps_<gruppo>.json. \n\n"
            "Una nota importante e' che nel file json salva l'indice originale (id_dataset), non la posizione nel loader. \n\n"
        )
    }
}




rpt_phase3_sections_analysis = {
    "start_analysis": {
        "title": "FASE 3 - SEZIONE 1 - INIZIO ANALISI XAI ",
        "description": (
            " PARAMETRIZZAZIONE DELLE TECNICHE E CONTROLLI IMPLEMENTATI. \n\n"
            "1)Grad Cam. Unica tecnica senza segno mentre per tutte le altre le mappe di salienza sono calcolate con valori positivi e negativi. \n\n"
            "1) Occlusion, le immagini MNIST sono state adattate alle seguenti dimensioni 3x128x128. \n\n" 
                        "È stata utilizzata una finestra di 16×16 pixel, applicata simultaneamente ai tre canali,con stride spaziale pari a 8 pixel. \n\n" 
                        "La scelta consente di valutare perturbazioni locali con sovrapposizione tra finestre. \n\n"
                        "Non è stata svolta un’analisi di sensibilità rispetto a finestre o stride alternativi. \n\n" 
                        "I risultati sono quindi interpretati come esplorativi e dipendenti da questi parametri. \n\n"
                        " Lo sfondo nero di MNIST rende la baseline nera plausibile. \n\n"
                        "La baseline nera risponde alla seguente domanda: \n\n"
                         "quali attribuzioni spiegano il passaggio da un’immagine di riferimento nera all’immagine osservata? \n\n"
                         "IG_BATCH_SIZE = 50: di norma riguarda memoria e velocità di calcolo. \n\n" 
                         "Non dovrebbe cambiare le attribuzioni se l’implementazione suddivide correttamente i passi di integrazione. \n\n"
                         "e conserva lo stesso ordine e gli stessi parametri. \n\n"   
                         "IG_STEPS = 200: è un punto di partenza ma non garantisce da solo la convergenza. \n\n"
                          " Andrebbe verificato su un sottoinsieme di immagini come cambia l’errore passando, \n\n" 
                         " da 200 e 400 step e se resta simile è un’indicazione di stabilità numerica; \n\n"
                         "Tuttavia non prova la correttezza semantica della spiegazione. \n\n"
            "2)Lime e' stato testato con un diverso numero di campioni 100,500,1000. \n\n"
            "E' stata la stabilita' provando la spiegazione sulla stessa immagine con un SEED leggermente diverso. \n\n"
            "3)Shap è stato testato con un diverso numero di campioni 100, 500 e 1000. \n\n"
            "4)Integrated Gradience. "
            
       
       )
    },

    "end_analysis": {
        "title": "FASE 3 - SEZIONE 1 - FINE ANALISI XAI ",
        "description": (
            "Commento ai risultati ottenuti dall'analisi delle tecniche di Explainable AI. \n\n"
            "Analisi delle tecniche XAI e valutazione delle proprietà delle spiegazioni. \n\n"
                        "1) Controllo Visivo immagini sottili e spesse. \n\n"
                        "Immagini originali con le maschere sovrapposteper ogni coppia dei parametri soglia e dilatazione. \n\n"
                        "Domanda: Le immagini sono visualizzate correttamente ? \n\n" 
                        "Risultato: tutte le maschere sono simili all'originale. \n\n"
                        "2) Sensibilita' alla frazione della maschera. \n\n"
                        "Metrica mask_fraction = pixel appartenenti alla maschera / pixel totali dell'immagine. \n\n"
                        "Domanda: Quanto spazio occupa la cifra nell'immagine ? \n\n"
                        "Risultato: In tutti i gruppi Dilation espande molto l'area appartenente alla cifra mentre Threshold ha un effetto più contenuto. \n\n"
                                        
                        "Spiegazione xai alla dilatazione della maschera XAI ALLA DILATAZIONE DELLA MASCHERA. \n\n"
                        "Verifica se la maggiore importanza riscontrata all'interno della figura è una proprietà effettiva della spiegazione XAI, oppure dipende, in parte, dall'espansione della maschera. \n\n"
                                        
                        "Domanda: La maggiore importanza riscontrata all'interno della figura è una proprietà effettiva della spiegazione XAI, oppure dipende, in parte, dall'espansione della maschera. ? \n\n"
                        "Risultato:una parte rilevante dell'attribuzione non e' esattamente sui pixel del tratto centrale, ma cade attorno ai contorni (la corona di 1 pixel aggiunta dalla dilatazione) confermando quanto indicato dal primo grafico. \n\n"
                                                        
                        "3) Analisi Fedeltà delle tecniche XAI rispetto al modello CNN. \n\n"
                        "Verifica le metriche di deletion(del_auc e del_gain) e la deletion curve per ogni tecnica XAI. \n\n"
                        "Domanda: Quale tecnica XAI emerge come la più fedele al modello CNN ? \n\n"
                        "Risultato:SHAP mostra tra tutte le tecniche il valore più basso di deletion quindi una maggiore fedelta' rispetto al modello CNN. \n\n"                                               
                        "Differenze con intervallo di confidenza del_auc tra SHAP e le altre tecniche XAI \n\n"
                        "Verifica se il grafico mostra valori positivi che mostrano valori di del_auc per Shap sempre favorevoli \n\n"
                        "Domanda: Shap(500 campioni) e Lime(100 campioni) del_auc è sempre inferiore al corrispondente valore calcolato per la stessa immagine con le altre tecniche XAI ? \n\n"
                        "Il grafico mostra valori sempre superiori allo zero per del_auc di Shap all'interno dell'intervallo di confidenza \n\n"                                 
                        "4) Analisi parametrizzazione numero campioni per SHAP e LIME \n\n"
                        " Controlla la stabilita' di Shap e Lime eseguendo di nuovo la spiegazione modificando lievemente il parametro di riproducibilita' \n\n"
                        "Domanda: SHAP(500 campioni) e LIME(1000 campioni) sono stabili o contengono del rumore ? \n\n" 
                        "Risultato:Fissato un soglia=0.8 dell'indice di correlazione di spearman tra le due esecuzioni di Lime Shap si nota molto rumore in Lime (spearman=0.54) mentre Shap si avvicina alla soglia(spearman=0.73) \n\n"                        
                        "5) Analisi errori di completezza per INTEGRATED GRADIENCE \n\n"
                        "L'errore di completezza valuta l’accordo numerico tra la somma delle attribuzioni e la differenza di logit rispetto alla baseline. \n\n"
                        "L'errore di completezza non misura la correttezza semantica della mappa. \n\n"
                        "Integrated Gradients è stato calcolato con 200 step e con baseline nera. \n\n"
                        "La baseline nera è stata utilzzata sia nel calcolo delle attribuzioni sia nel calcolo della completeness error. \n\n" 
                        "La deletion è stata utilizzata una baseline ottenuta sfocando l’immagine. \n\n"
                        "Per Integrated Gradients e per il calcolo del completeness error è stata invece utilizzata la baseline nera normalizzata \n\n"
                        "mantenuta coerente nei due calcoli. IG è stato calcolato con 200 step; \n\n"
                        "non è stata svolta un’analisi di convergenza al variare del numero di step. \n\n"
                        "Il numero di step è stato mantenuto fisso a 200 e non è stata condotta un’analisi di convergenza al variare di questo parametro. \n\n"
                        "La soglia 0,05 è stata usata come criterio operativo per segnalare gli errori relativi più elevati, non come limite universale. \n\n"
                        "Risultato: I casi con errore elevato, in particolare quello con valore circa 3,14, \n\n"
                        "sono stati interpretati con cautela, poiché l’errore è relativo e può risentire di una differenza di logit al denominatore molto piccola \n\n"

                        "E' stata identificata l’immagine 1222, appartenente al gruppo both_ko, perchè presenta un errore relativo di completeness elevato (3.14) per il target vero 5. \n\n"
                        "Il delta tra logit dell’immagine e della baseline è piccolo e i risultati variano al cambiare del numero di step IG (200, 400 e 800);\n\n"
                        "il caso viene quindi discusso come osservazione sensibile alla discretizzazione, non come prova di un errore nel dato.\n\n"
                         "L’immagine è mantenuta nel dataset poiché non è stata riscontrata una ragione indipendente per escluderla.\n\n "

        )
    }
}

rpt_phase3_sections_compare = {
    "start_compare": {
        "title": "FASE 3 - SEZIONE 4 - INIZIO CONFRONTI E ACCORDO XAI",
        "description": (
            "Confronto fra le tecniche XAI e valutazione delle proprietà delle spiegazioni. \n\n"
            "DOMANDA: Quali sono le tecniche XAI che mostrano maggiore accordo ? \n\n"
            "Risultato: Shap e Integrated Gradience da una parte e Lime/Occlusion(perturbazioni) sono le tecniche che mostrano maggiore accordo \n\n"
                                                        
            "DOMANDA: Quali sono le tecniche XAI che mostrano maggiore accordo con la LR ? \n\n"
            "Risultato: Integrated Gradience e' in assoluto la tecnica XAI che mostra maggiore accordo con la LR. \n\n"
                                                
            "DOMANDA: Quali sono le tecniche XAI che mostrano maggiore accordo dal punto di vista statistico ? \n\n"
            "Risultato: Anche dal punto di vista statistico Shap e Integrated Gradience da una parte e Lime/Occlusion(perturbazioni) sono le tecniche che mostrano maggiore accordo \n\n"

            "DOMANDA: Quali sono le tecniche XAI che mostrano maggiore accordo con la LR dal punto di vista statistico? \n\n"
            "Risultato: Integrated Gradience e' in assoluto la tecnica XAI che mostra maggiore accordo con la LR anche a livello statistico. \n\n"
           
       )
    },

    "end_compare": {
        "title": "FASE 3 - SEZIONE 2 - FINE CONFRONTI E ACCORDO XAI ",
        "description": (
            "Commento ai risultati ottenuti dai confronti delle tecniche di Explainable AI. \n\n"
            " \n\n "
        )
    }
}

def check_report_section(rpt_phase_dict):

    for section_name, section in rpt_phase_dict.items():
        description = section.get("description")
        assert isinstance(description, str), ( f"ERRORE: description di {section_name} "
                                                f"non è una stringa ma {type(description)}"
                                            )
def pdf_report_phase3_header(cfg,logger,inp_path,pdf_report):
    """
         This function runs text header with 4 four page for phase3 report
    """         
    c_html , c_txt = read_text_for_html(inp_path / 
                                        cfg.FILE_TXT_CONTENTS_PHASE3_XAI_1)
    section_display_content("FASE 3 / SEZIONE 1 Introduzione e obiettivi.", 
                                        content_html=c_html,
                                        content_txt=c_txt,
                                        pdf=pdf_report,
                                        show_plot=True, 
                                        show_text_in_pdf=True
                                        )

    c_html , c_txt = read_text_for_html(inp_path / 
                                        cfg.FILE_TXT_CONTENTS_PHASE3_XAI_2)
    section_display_content("FASE 3 / SEZIONE 2 : Dataset MNIST (libreria torchvision.datasets.MNIST di PyTorch)", 
                                        content_html=c_html,
                                        content_txt=c_txt,
                                        pdf=pdf_report,
                                        show_plot=True, 
                                        show_text_in_pdf=True
                                        )
                
    c_html , c_txt = read_text_for_html(inp_path / 
                                        cfg.FILE_TXT_CONTENTS_PHASE3_XAI_3)
    section_display_content("FASE 3 / SEZIONE 3 : Modelli utilizzati (LR e CNN DENSENET121)", 
                                        content_html=c_html,
                                        content_txt=c_txt,
                                        pdf=pdf_report,
                                        show_plot=True, 
                                        show_text_in_pdf=True
                                        )
                
    c_html , c_txt = read_text_for_html(inp_path / 
                                        cfg.FILE_TXT_CONTENTS_PHASE3_XAI_4)
    section_display_content("FASE 3 / SEZIONE 3 : Preprocessing dei dati", 
                                        content_html=c_html,
                                        content_txt=c_txt,
                                        pdf=pdf_report,
                                        show_plot=True, 
                                        show_text_in_pdf=True
                                        )

def pdf_report_phase3_footer(cfg,logger,inp_path,pdf_report):
    """
         This function runs text footer with 4 four page for phase3 report
    """         
    c_html , c_txt = read_text_for_html(inp_path / 
                                        cfg.FILE_TXT_CONTENTS_PHASE3_XAI_5)
    section_display_content("FASE 3 / SEZIONE 5 Analisi della localizzazione delle spiegazioni.", 
                                        content_html=c_html,
                                        content_txt=c_txt,
                                        pdf=pdf_report,
                                        show_plot=True, 
                                        show_text_in_pdf=True
                                        )

    
    c_html , c_txt = read_text_for_html(inp_path / 
                                        cfg.FILE_TXT_CONTENTS_PHASE3_XAI_6)
    section_display_content("FASE 3 / SEZIONE 6 : Analisi della fedeltà rispetto al modello CNN", 
                                        content_html=c_html,
                                        content_txt=c_txt,
                                        pdf=pdf_report,
                                        show_plot=True, 
                                        show_text_in_pdf=True
                                        )
                
    c_html , c_txt = read_text_for_html(inp_path / 
                                        cfg.FILE_TXT_CONTENTS_PHASE3_XAI_7)
    section_display_content("FASE 3 / SEZIONE 7 : Confronto e Concordanza tra le tecniche.", 
                                        content_html=c_html,
                                        content_txt=c_txt,
                                        pdf=pdf_report,
                                        show_plot=True, 
                                        show_text_in_pdf=True
                                        )
                
    c_html , c_txt = read_text_for_html(inp_path / 
                                        cfg.FILE_TXT_CONTENTS_PHASE3_XAI_8)
    section_display_content("FASE 3 / SEZIONE 8 : Sintesi delle evidenze e limiti dell'analisi.", 
                                        content_html=c_html,
                                        content_txt=c_txt,
                                        pdf=pdf_report,
                                        show_plot=True, 
                                        show_text_in_pdf=True
                                        )


def pdf_report_summary_table_page( pdf,
                                   accuracy_cnn,
                                   time_cnn,
                                   accuracy_lr,
                                   time_lr
                                ):
            data = [["1-2-3",
                    f"{accuracy_cnn:.2%}",
                    format_duration(time_cnn),
                    "CNN + XAI"
                ],
                [ "4",
                  f"{accuracy_lr:.2%}",
                  format_duration(time_lr),
                  "LR Explainable by Design"
                ]
            ]

            columns = [ "Fasi",
                        "Accuracy",
                        "Tempo di esecuzione",
                        "Modello"
                    ]

            fig, ax = plt.subplots(figsize=(11.69, 8.27))

            try:
                ax.axis("off")

                ax.set_title(
                    "RIEPILOGO FINALE DELLE PRESTAZIONI",
                    fontsize=20,
                    fontweight="bold",
                    pad=35
                )

                table = ax.table(
                    cellText=data,
                    colLabels=columns,
                    cellLoc="center",
                    colLoc="center",
                    loc="center",
                    colWidths=[0.12, 0.16, 0.25, 0.35]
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

                fig.tight_layout()
                pdf.savefig(fig, bbox_inches="tight")

            finally:
                plt.close(fig)





def pdf_report_merge_file( phase3_path: Path,
                        phase4_path: Path,
                        output_path: Path
                    ):
    phase3_path = Path(phase3_path)
    phase4_path = Path(phase4_path)
    output_path = Path(output_path)

    for path in [phase3_path, phase4_path]:
        if not path.exists():
            raise FileNotFoundError(
                f"Report non trovato: {path}"
            )

    writer = PdfWriter()

    try:
        writer.append(str(phase3_path))
        writer.append(str(phase4_path))

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(output_path, "wb") as output_file:
            writer.write(output_file)

    finally:
        writer.close()