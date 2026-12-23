
from outputs import section_display_title , section_display_content 
from utility import  read_text_for_html          

# put space at the end of every row
rpt_phase3_sections_analysis = {
    "start_analysis": {
        "title": "FASE 3 - SEZIONE 1 - INIZIO ANALISI XAI ",
        "description": (
            " PARAMETRIZZAZIONE DELLE TECNICHE E CONTROLLI IMPLEMENTATI "
            "1)Grad Cam. Unica tecnica senza segno mentre per tutte le altre le mappe di salienza sono calcolate con valori positivi e negativi"
            "1) Occlusion, le immagini MNIST sono state adattate alle seguenti dimensioni 3x128x128. " 
                        "È stata utilizzata una finestra di 16×16 pixel, applicata simultaneamente ai tre canali,con stride spaziale pari a 8 pixel. " 
                        "La scelta consente di valutare perturbazioni locali con sovrapposizione tra finestre. "
                        "Non è stata svolta un’analisi di sensibilità rispetto a finestre o stride alternativi. " 
                        "I risultati sono quindi interpretati come esplorativi e dipendenti da questi parametri. "
                        " Lo sfondo nero di MNIST rende la baseline nera plausibile "
                        "La baseline nera risponde alla seguente domanda: "
                         "quali attribuzioni spiegano il passaggio da un’immagine di riferimento nera all’immagine osservata? "
                         "IG_BATCH_SIZE = 50: di norma riguarda memoria e velocità di calcolo." 
                         "Non dovrebbe cambiare le attribuzioni se l’implementazione suddivide correttamente i passi di integrazione "
                         "e conserva lo stesso ordine e gli stessi parametri. "   
                         "IG_STEPS = 200: è un punto di partenza ma non garantisce da solo la convergenza. "
                          " Andrebbe verificato su un sottoinsieme di immagini come cambia l’errore passando, " 
                         " da 200 e 400 step e se resta simile è un’indicazione di stabilità numerica; "
                         "Tuttavia non prova la correttezza semantica della spiegazione. "
            "2)Lime e' stato testato con un diverso numero di campioni 100,500,1000. "
            "E' stata la stabilita' provando la spiegazione sulla stessa immagine con un SEED leggermente diverso. "
            "3)Shap è stato testato con un diverso numero di campioni 100, 500 e 1000"
            "4)Integrated Gradience. "
            
       
       )
    },

    "end_analysis": {
        "title": "FASE 3 - SEZIONE 1 - FINE ANALISI XAI ",
        "description": (
            "Commento ai risultati ottenuti dall'analisi delle tecniche di Explainable AI. "
            "Analisi delle tecniche XAI e valutazione delle proprietà delle spiegazioni.  "
                        "1) Controllo Visivo immagini sottili e spesse. "
                        "Immagini originali con le maschere sovrapposteper ogni coppia dei parametri soglia e dilatazione. "
                        "Domanda: Le immagini sono visualizzate correttamente ? " 
                        "Risultato: tutte le maschere sono simili all'originale. "
                        "2) Sensibilita' alla frazione della maschera. "
                        "Metrica mask_fraction = pixel appartenenti alla maschera / pixel totali dell'immagine "
                        "Domanda: Quanto spazio occupa la cifra nell'immagine ? "
                        "Risultato: In tutti i gruppi Dilation espande molto l'area appartenente alla cifra mentre Threshold ha un effetto più contenuto. "
                                        
                        "Spiegazione xai alla dilatazione della maschera XAI ALLA DILATAZIONE DELLA MASCHERA "
                        "Verifica se la maggiore importanza riscontrata all'interno della figura è una proprietà effettiva della spiegazione XAI, oppure dipende, in parte, dall'espansione della maschera. "
                                        
                        "Domanda: La maggiore importanza riscontrata all'interno della figura è una proprietà effettiva della spiegazione XAI, oppure dipende, in parte, dall'espansione della maschera. ? "
                        "Risultato:una parte rilevante dell'attribuzione non e' esattamente sui pixel del tratto centrale, ma cade attorno ai contorni (la corona di 1 pixel aggiunta dalla dilatazione) confermando quanto indicato dal primo grafico. "
                                                        
                        "3) Analisi Fedeltà delle tecniche XAI rispetto al modello CNN "
                        "Verifica le metriche di deletion(del_auc e del_gain) e la deletion curve per ogni tecnica XAI. "
                        "Domanda: Quale tecnica XAI emerge come la più fedele al modello CNN ?"
                        "Risultato:SHAP mostra tra tutte le tecniche il valore più basso di deletion quindi una maggiore fedelta' rispetto al modello CNN."                                               
                        "Differenze con intervallo di confidenza del_auc tra SHAP e le altre tecniche XAI "
                        "Verifica se il grafico mostra valori positivi che mostrano valori di del_auc per Shap sempre favorevoli "
                        "Domanda: Shap(500 campioni) e Lime(100 campioni) del_auc è sempre inferiore al corrispondente valore calcolato per la stessa immagine con le altre tecniche XAI ?"
                        "Il grafico mostra valori sempre superiori allo zero per del_auc di Shap all'interno dell'intervallo di confidenza "                                 
                        "4) Analisi parametrizzazione numero campioni per SHAP e LIME"
                        " Controlla la stabilita' di Shap e Lime eseguendo di nuovo la spiegazione modificando lievemente il parametro di riproducibilita' "
                        "Domanda: SHAP(500 campioni) e LIME(1000 campioni) sono stabili o contengono del rumore ?" 
                        "Risultato:Fissato un soglia=0.8 dell'indice di correlazione di spearman tra le due esecuzioni di Lime Shap si nota molto rumore in Lime (spearman=0.54) mentre Shap si avvicina alla soglia(spearman=0.73) "                        
                        "5) Analisi errori di completezza per INTEGRATED GRADIENCE"
                        "L'errore di completezza valuta l’accordo numerico tra la somma delle attribuzioni e la differenza di logit rispetto alla baseline. "
                        "L'errore di completezza non misura la correttezza semantica della mappa. "
                        "Integrated Gradients è stato calcolato con 200 step e con baseline nera. "
                        "La baseline nera è stata utilzzata sia nel calcolo delle attribuzioni sia nel calcolo della completeness error. " 
                        "La deletion è stata utilizzata una baseline ottenuta sfocando l’immagine. "
                        "Per Integrated Gradients e per il calcolo del completeness error è stata invece utilizzata la baseline nera normalizzata "
                        "mantenuta coerente nei due calcoli. IG è stato calcolato con 200 step; "
                        "non è stata svolta un’analisi di convergenza al variare del numero di step. "
                        "Il numero di step è stato mantenuto fisso a 200 e non è stata condotta un’analisi di convergenza al variare di questo parametro. "
                        "La soglia 0,05 è stata usata come criterio operativo per segnalare gli errori relativi più elevati, non come limite universale. "
                        "Risultato: I casi con errore elevato, in particolare quello con valore circa 3,14, "
                        "sono stati interpretati con cautela, poiché l’errore è relativo e può risentire di una differenza di logit al denominatore molto piccola "
        )
    }
}

rpt_phase3_sections_compare = {
    "start_compare": {
        "title": "FASE 3 - SEZIONE 4 - INIZIO CONFRONTI E ACCORDO XAI",
        "description": (
            "Confronto fra le tecniche XAI e valutazione "
            "delle proprietà delle spiegazioni."
            "DOMANDA: Quali sono le tecniche XAI che mostrano maggiore accordo ?"
            "Risultato: Shap e Integrated Gradience da una parte e Lime/Occlusion(perturbazioni) sono le tecniche che mostrano maggiore accordo"
                                                        
            "DOMANDA: Quali sono le tecniche XAI che mostrano maggiore accordo con la LR ?"
            "Risultato: Integrated Gradience e' in assoluto la tecnica XAI che mostra maggiore accordo con la LR."
                                                
            "DOMANDA: Quali sono le tecniche XAI che mostrano maggiore accordo dal punto di vista statistico ?"
            "Risultato: Anche dal punto di vista statistico Shap e Integrated Gradience da una parte e Lime/Occlusion(perturbazioni) sono le tecniche che mostrano maggiore accordo"

            "DOMANDA: Quali sono le tecniche XAI che mostrano maggiore accordo con la LR dal punto di vista statistico?"
            "Risultato: Integrated Gradience e' in assoluto la tecnica XAI che mostra maggiore accordo con la LR anche a livello statistico."
           
       )
    },

    "end_compare": {
        "title": "FASE 3 - SEZIONE 2 - FINE CONFRONTI E ACCORDO XAI ",
        "description": (
            "Commento ai risultati ottenuti dai confronti delle tecniche di Explainable AI. "
            ""
        )
    }
}

def check_report_section(rpt_phase_dict):

    for section_name, section in rpt_phase_dict.items():
        description = section.get("description")
        print(section_name, type(description))

        assert isinstance(description, str), ( f"ERRORE: description di {section_name} "
                                                f"non è una stringa ma {type(description)}"
                                            )


def pdf_report_phase3_end(cfg,logger,inp_path,pdf_report,num_type_report=0,descr=""):
    """
         This function runs last 4 four page for phase3 report
    """

    c_html , c_txt = None , None
    if num_type_report not in ( 5,6,7,8):
        raise ValueError(f" tipo numero report non ammesso {num_type_report}")
    title = f"FASE 3 / SEZIONE {num_type_report}: {descr}"
    if num_type_report == 5:
        c_html , c_txt = read_text_for_html(inp_path / 
                                        cfg.FILE_TXT_CONTENTS_PHASE3_XAI_5)
    elif num_type_report == 6:
        c_html , c_txt = read_text_for_html(inp_path / 
                                        cfg.FILE_TXT_CONTENTS_PHASE3_XAI_6)
    elif num_type_report == 7:
        c_html , c_txt = read_text_for_html(inp_path / 
                                        cfg.FILE_TXT_CONTENTS_PHASE3_XAI_7)
    elif num_type_report == 8:
        c_html , c_txt = read_text_for_html(inp_path / 
                                        cfg.FILE_TXT_CONTENTS_PHASE3_XAI_8)
    section_display_content(title, 
                            content_html=c_html,
                            content_txt=c_txt,
                            pdf=pdf_report,
                            show_plot=True, 
                            show_text_in_pdf=True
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

    logger.info(f"start phase_3_xai FLAG_PHASE3_ANALYSIS_ACTION 2 ")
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