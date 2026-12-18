
**Progetto Banca Virtuosa**

**Interpretazione di una rete neurale per compliance normativa in ambito bancario

Banca Virtuosa, istituto di riferimento nel settore finanziario, ha identificato l'esigenza di migliorare la trasparenza i
e la comprensibilità dei modelli di intelligenza artificiale utilizzati nei propri sistemi. i
Per raggiungere questo obiettivo, Banca Virtuosa ha lanciato un progetto mirato all'implementazione di tecniche di Explainable AI (XAI), i
in conformità con la normativa vigente sulla trasparenza bancaria. 

Attualmente, Banca Virtuosa utilizza modelli di classificazione pre-addestrati per analizzare e classificare dati finanziari critici. 
Tuttavia, la mancanza di trasparenza nelle decisioni di questi modelli può compromettere la fiducia dei clienti e limitare la capacità 
della banca di migliorare i propri sistemi in modo mirato. 
Identificare e correggere gli errori di classificazione è cruciale per garantire accuratezza e affidabilità nei servizi offerti. 

**Benefici della Soluzione :** 
Trasparenza nelle Decisioni del Modello: Implementando tecniche di XAI come Grad-CAM, LIME, SHAP, Integrated Gradients e Occlusion Maps, 
Banca Virtuosa sarà in grado di generare mappe di salienza che mostrano visivamente quali elementi influenzano le decisioni del modello. 
Questo incremento di trasparenza migliorerà la fiducia dei clienti e degli stakeholder, dimostrando l'affidabilità e la spiegabilità 
delle operazioni del sistema di classificazione. 
Miglioramento Continuo delle Performance: 
Analizzando le mappe di salienza, Banca Virtuosa potrà identificare con precisione le aree in cui il modello commette errori, 
sia nelle classificazioni corrette che in quelle errate. 
Questa analisi dettagliata permetterà di apportare miglioramenti mirati al modello, 
ottimizzando le sue performance e riducendo il rischio di interpretazioni errate dei dati. 

Conformità Normativa:
Il progetto garantirà che le decisioni dei modelli di intelligenza artificiale siano spiegabili, 
in linea con i requisiti normativi vigenti. 
La trasparenza delle decisioni AI è essenziale per la conformità normativa e la governance aziendale, 
particolarmente in settori regolamentati come quello finanziario. 
**Promozione dell'Innovazione:**
 L'utilizzo di tecniche avanzate di XAI all'interno di Banca Virtuosa promuoverà l'innovazione nel campo dell'intelligenza artificiale. Questo rafforzerà la posizione della banca come pioniere nell'adozione di tecnologie avanzate, consentendo di offrire ai clienti soluzioni sempre più sofisticate e affidabili. <br>

Per comprendere a fondo il progetto, si consiglia di leggere la documentazione nella cartella `docs/` seguendo l'ordine logico:

1. [01 - Architettura del Sistema](docs/01-architecture.md): Visione d'insieme e flusso dati.
2. [02 - Descrizione del progetto.](docs/02-project-overview.md) Scelte progettuali, implementazioni e risultati
3. [03 - Fase 1 Training](docs/03-training-lr-cnn.md): Training modelli LR e CNN.
4. [04 - Fase 2 Generazione Mappe Xai](docs/04-generate-xai.md): Training modelli LR e CNN.
5. [05 - Fase 3 Analisi e Comparazione Xai](docs/05-analysis-compare-xai.md): Training modelli LR e CNN.
6. [06 - Fase 4 Modello Interpretabile per costruzione](docs/06-model-x-by-design.md): Training modelli LR e CNN.

Nel Readme di ciascuna fase si trova il relativo report pdf.
Per comodità mettiamo qui solo il report da consegnare al comitato rischi.
![Report Finale Fase 3](./outputs/3_summary_report.pdf).

Modalità di consegna:
Link su colab



                 PHASE 1
                     │
          ┌──────────┴──────────┐
          │                     │
      DataLoader LR        DataLoader CNN
          │                     │
          └──────────┬──────────┘
                     │
            X_test, y_test,
             y_pred, idx_test
                     │
                     ▼
           run_create_list_images
                     │
                     ▼
              JSON leggero
       id_dataset, y_true, y_pred,
           class, status
                     │
                     ▼
                  PHASE 2
                     │
                     ▼
           dataset_test[idx]
                     │
                     ▼
           to_densenet_input
                     │
                     ▼
             Explainer.explain

