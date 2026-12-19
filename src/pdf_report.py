
from outputs import section_display_title , section_display_content 
from utility import  read_text_for_html          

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