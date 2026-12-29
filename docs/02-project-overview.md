Descrizione del progetto

Il progetto confronta due classificatori su MNIST, una regressione logistica (LR) e una DenseNet (CNN), con l'obiettivo di capire quanto sono affidabili le spiegazioni XAI della CNN
e quando serve la rete piuttosto che un modello semplice e spiegabile per costruzione. 
La pipeline è divisa in quattro fasi, eseguibili insieme o singolarmente (--phase 1..4).

Fase 1 - Training e valutazione

Due DataLoader sullo stesso split (LR: 28×28 in scala di grigi; CNN: 128×128 a 3 canali con normalizzazione ImageNet) alimentano i due modelli. La CNN può essere addestrata o caricata da checkpoint. Il risultato sono le predizioni di entrambi i modelli, i tempi di training e le metriche di confronto (matrici di confusione, F1, accuratezza).

Fase 2 - Selezione delle immagini e mappe XAI

Le immagini di validation sono divise in quattro quadranti in base a chi sbaglia: entrambi corretti, solo la LR errata, solo la CNN errata, entrambi errati. Per ogni quadrante si salva una lista leggera (images_<gruppo>.json) con indice originale, classe e predizioni. Per ogni immagine si calcolano le mappe di cinque tecniche sulla CNN (Grad-CAM, Integrated Gradients, Occlusion, LIME, SHAP) e la mappa locale w·x della LR. Nei JSON si salva l'indice originale del dataset e non la posizione nel loader; la conversione avviene con idx_dataset_position, per evitare di leggere l'immagine sbagliata sul Subset contenuto nel DataLoader.

Fase 3 - Analisi e report

Le mappe sono valutate su tre dimensioni indipendenti:

localizzazione: quanta importanza cade sulla cifra (mask_share, focus_ratio) e quanto il risultato dipende da soglia e dilatazione della maschera;
fedeltà al modello: deletion curve, cioè quanto cala la probabilità rimuovendo i pixel ritenuti importanti, confrontata con un riferimento casuale;
accordo: Spearman e IoU top-k tra tecniche e tra CNN e LR, anche dentro la maschera della cifra.

Si aggiungono i controlli di affidabilità: stabilità di LIME e SHAP con un seed alternativo e errore di completezza di Integrated Gradients. Tutto confluisce in un report PDF.

Fase 4 - LR spiegabile per costruzione

Si analizza la LR come modello la cui spiegazione è esatta: coefficienti per classe, scomposizione w·x + b verificata numericamente e spiegazione contrastiva degli errori. Si confrontano i costi (training e spiegazione) con quelli della CNN e delle tecniche XAI, e le prestazioni sul test (test di McNemar e curva di deferral: la LR decide quando è sicura, altrimenti passa la CNN).

Scelte di progetto da tenere presenti
Riproducibilità: seed fisso per tutte le tecniche; la stabilità si misura separatamente con un seed alternativo per Lime e Shap.
Runtime: le fasi 1 e 2 richiedono GPU, le fasi 3 e 4 girano su CPU. Il cambio di runtime si fa a mano e gli output vengono salvati su Drive.
Parametri stocastici: SHAP a 500 campioni e LIME a 1000, scelti come compromesso tra stabilità e prestazioni (si consiglia il comitato rischi di investire sulla GPU per passare a 1000 campioni per SHAP e 2000 per LIME ).

Limiti

L'analisi XAI è esplorativa: poche immagini per gruppo (28, di cui 14 per i test di stabilità), un solo seed alternativo e un solo dataset. Le mappe di LIME e SHAP contengono rumore di campionamento, mentre Grad-CAM, Integrated Gradients e Occlusion sono deterministiche e quindi più solide. Le metriche misurano localizzazione, fedeltà e accordo, non la correttezza di una spiegazione, per cui non esiste un riferimento diretto.

Segue la tabella dei file prodotti da ogni fase da affiancare a questa descrizione.
prodotta con check_outputs.py
