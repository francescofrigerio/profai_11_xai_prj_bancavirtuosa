
FASE 2 GENERAZIONE MAPPE DI SALIENZA XAI

1. Obiettivo : 
L'obiettivo generale di fase 2 è generare le mpappe delle spiegazioni XAI (Explainable AI) prodotte dalle diverse metriche.
( Grad-CAM, LIME, SHAP, Integrated Gradients e Occlusion Maps).
Interessa vedere quali zone dell'immagine pesano di più sulla decisione e quanto le diverse tecniche concordano tra loro.
Una nota importante e' che nel file json viene salvato l'indice originale (id_dataset), non la posizione nel loader.

2. I grafici mostrano affiancate le mappe di LR , Grad-CAM, LIME, SHAP, Integrated Gradients e Occlusion affiancate per le stesse immagini
in modo da poter effettuare un primo controllo visivo.

3. La parametrizzazione
SHAP:
Per SHAP è stato scelto un background di sfondo non nero
perchè lo sfondo delle immagini del mnist è già nero 
e quindi si è preferito uno sfondo sfuocato.
Il background costituisce una distribuzione ripetibile di riferimento 
rispetto alla quale SHAP valuta quanto l'immagine in esame 
contribuisca alla previsione.
Si tratta di un numero di immagini pari a CONFIG.SHAP_NUM_BACKGROUND=50, 
che rimangono sempre le stesse per un dato seed.
   
I risultati di SHAP concordano con quelli di IG e rappresentano
in generale la spiegazione + robusta per cui la parametrizzazione
viene accettata compreso  
Il numero di esempi del gradiente shap che è definito da parametro 
CONFIG.SHAP_NUM_SAMPLES = 500. Sarebbe meglio aumentare a 1000 come indicato
dal grafico di stabilita in fondo ma le prestazioni peggiorano perchè impiega 1 ora per generare le mappe di un singolo gruppo ed è un tempo inaccettabile.  


LIME:
LIME tratta ogni superpixel creato perturbando l'immagine originale 
come una feature da attivare o disattivare.

Per MNIST, dove abbiamo immagini piccole, un soggetto relativamente isolato e tratti sottili, 
una segmentazione regolare(Grid) dei superpixels può essere più controllabile di una segmentazione adattiva(quickshift) 
basata sulle caratteristiche locali dell'immagine.
La classe LimeExplainer offre queste due alternative Grid e Quickshift che non cambiano il funzionamento fondamentale di LIME: 
entrambe dividono l'immagine in superpixel, generando perturbazioni disattivando alcuni segmenti e addestrano 
un modello lineare locale per stimare l'importanza delle regioni.
Quello che cambia tra i due metodi è come vengono definiti i segmenti, 
cioè le feature sulle quali LIME costruisce la spiegazione. 
Il parametro per definire i segmenti è LIME_GRID_CELLS = 8 (segmenti da 8x8=64 superpixels) 
perchè stabilisce quanti superpixel produce realmente un segmento e quanto sono grandi rispetto ai tratti delle cifre.
Si potrebbe verificare con un'analisi di sensbilità
se,a parità degli altri parametri , una segmentazione leggermente più grossolana 4x4=16 superpixels 
migliora la stabilità e la qualità delle spiegazioni.
Allo stesso tempo si potrebbe verificare in seconda istanza 
se ,a parità deglio altri parametri , una segmentazione adattiva segua meglio i tratti delle cifre.


GRID: vantaggi e limiti 
Il vantaggio principale è la prevedibilità:
- ogni immagine ha lo stesso schema di segmentazione;
- il numero di feature è costante;
- la segmentazione non dipende dalla forma della cifra;
- il risultato è facilmente riproducibile.
Il limite è che la griglia non conosce la forma della cifra: può dividere 
un tratto in due segmenti oppure includere nello stesso segmento una parte della cifra e una parte dello sfondo.


Quickshift: vantaggi e limiti
Quickshift è un algoritmo di segmentazione adattiva che raggruppa i pixel nello spazio combinato di colore e posizione. 
I suoi parametri principali controllano il bilanciamento tra somiglianza cromatica e spaziale 
e la dimensione dei segmenti. 
skimage 0.26.0 documentation+1

kernel_size	Aumentandolo, generalmente diminuisce il numero di segmenti
max_dist	Aumentandolo, generalmente diminuisce il numero di segmenti
ratio	Bilancia la vicinanza cromatica e quella spaziale
sigma	Controlla lo smoothing preliminare

Il vantaggio è che può seguire meglio i contorni e le variazioni 
di intensità della cifra.

Il problema, per MNIST, è che le immagini sono molto piccole 
e hanno uno sfondo prevalentemente uniforme. Inoltre, nel tuo preprocessing, 
l'immagine viene portata a 128×128 e replicata su tre canali.

Non è detto sopratutto nel caso di immagini piccole come quelle del MNIST 
che una segmentazione più aderente 
ai contorni produca automaticamente una spiegazione LIME migliore.

classifier_fn richiama DenseNet per ogni batch di immagini perturbate. 
NUM_SAMPLES=500 con analisi di sensibilità a 100 e 1000 
Passare da 100 a 1000 campioni moltiplica circa per dieci il lavoro di inferenza per ogni spiegazione. 
Conviene quindi misurare anche il tempo medio per immagine, così da scegliere un compromesso 
ragionevole tra qualità e costo computazionale.
Le prestazioni migliorano molto da 100 a 1000 senza aumentare troppo le prestazioni.
Un valore di 2000 sarebbe ancora migliore per eliminare del tutto il rumore 
che si vede nel grafico di stabilità rimanendo lontani dalla soglia (0.54 contro 0.8) 
ma le prestazioni non sarebbero accettabili.Andrebbe fatto un test dopo un investimento sulle GPU UNIT.


3) SPIEGAZIONE TRAMITE XAI
Le metriche sono state calcolate partendo dalle immagini selezionate in fase 1
e relative al sottoinsieme delle classi problematiche .  (2 , 3 , 5 , 8.)

Le mappe delle spiegazioni xai e i grafici a video sono state generati
con la seguente selezione dei campioni:
- La classe predetta viene sempre spiegata mentre
- la classe True viene spiegata solo quando il modello CNN o LR sbagliano
in modo da avere una spiegazione in + in caso di errore da parte dei modelli.

Spiegando la classe predetta chiediamo alla tecnica di spiegare perché la CNN ha assegnato quella classe
a prescindere dalla correttezza della classificazione.

Spiegando la classe reale solo in caso di errore chiediamo alla tecnica di spiegare l'evidenza a favore della classe corretta.
Quando la CNN o la LR classificano correttamente, 
la classe predetta e classe reale coincidono sarebbe solo un inutile duplicato della spiegazione.

METRICHE GENERATE
Attraverso le mappa possiamo misurare 4 diverse proprietà delle spiegazioni:
- Descrizione della mascheera (frac_share)
- Localizzazione spaziale dell'importanza (mask_share, focus_ratio)
- Fedeltà rispetto al comportamento della CNN (del_auc, del_gain);
- Accordo o Disaccordo tra le tecniche (agreement_spearman,iou).

Tramite la generazione delle metriche sopracitate e' possibile rispondere alle seguenti domande:
1  Le mappe evidenziano effettivamente la regione occupata dalla cifra? 
Check Visivo / Metrica top_k_iou(= a sovrapposizione tra regione spiegata e maschera della cifra)

2. Quanta importanza viene attribuita alla cifra ? 
   rispetto al calcolo : Quale quota dell’importanza totale ricade nella maschera?
Metrica mask_share è la quota assoluta di importanza attribuita alla cifra; 

3. Quanto spazio/area occupa la cifra? 
Metrica mask_frac = mask.mean()

4. Su cosa si concentrano le spiegazioni?  
Quanta importanza ricade nella maschera rispetto a quella che ci aspetteremmo in proporzione alla sua area?
Metrica focus ratio (misura i pixels salienti rispetto alla regione considerata rilevante. )

Esempio frac_mask = 0.20 mask_share = 0.60
focus _ratio si ottiene normalizzando l'importanza rispetto all'area della maschera:
focus_ratio = 0.60 / 0.20 = 3
Il 60% dell’importanza ricade in una regione che occupa il 20% dei pixel: 
la concentrazione è quindi 3 volte quella di un’attribuzione uniforme sull’immagine.

focus_ratio ≈ 1: importanza proporzionata all’area della maschera;
focus_ratio > 1: importanza concentrata nella maschera;
focus_ratio < 1: importanza relativamente meno concentrata nella maschera.
focus_ratio tiene conto di quanto spazio occupa la cifra.

5. (fedelta' al modello) Quanto la tecnica XAI è fedele al modello? 

- Metrica del_auc: Se rimuovo i pixel considerati importanti, la probabilità associata alla classe spiegata diminuisce? 
L’asse verticale della curva è la probabilità residua e una discesa più rapida corrisponde a un AUC più basso
quindi una maggiore fedelta' rispetto alla CNN.

- Metrica del_gain: Quanto è migliore la tecnica rispetto a una selezione casuale ? 

8. (Accordo/Disaccordo) In che misura le diverse tecniche concordano tra loro? 
Le metriche Spearman e IoU sono complementari: 
Spearman considera l'ordinamento dei valori 
su tutta l'immagine, mentre IoU considera soltanto la sovrapposizione delle regioni più importanti.

- Metrica Spearman: confronta l’ordinamento/intensità delle mappe; 
 
Misura quanto due mappe hanno un andamento spaziale simile, 
considerando i valori assoluti delle attribuzioni.
- vicino a +1: le due mappe tendono ad assegnare importanza alta e bassa agli stessi pixel;
- vicino a 0: non emerge una relazione monotona significativa;
- vicino a -1: dove una mappa assegna importanza alta, l'altra tende ad assegnarne poca. 
Viene applicato il valore assoluto al coefficiente di Spearman per cui non può mai essere negativo.

- Metrica IoU: confronta la sovrapposizione delle regioni top-k. 
Misura quanto si sovrappongono le regioni più importanti delle due mappe.

Con il parametro top_fraction=0.1 viene confrontato il 10% dei pixel più importanti di ciascuna mappa.
- IoU = 0: nessuna sovrapposizione.
- IoU vicino a 1: le due mappe selezionano quasi gli stessi pixel.

Conclusione:
Misurano forme di accordo diverse, non quale tecnica sia migliore.
Queste metriche non sono intercambiabili.
Una determinata tecnica potrebbe ottenere buoni risultati in una dimensione, 
ma prestazioni inferiori in un'altra.

Confronti a Coppie
IG SHAP
33388	0.691	0.691

Il dato è interessante per due motivi:
1. La correlazione è sempre positiva e relativamente elevata negli esempi riportati.
2. Il valore cambia poco quando passi da pred_cnn a true.
Anche l'IoU è generalmente superiore a quello di molte altre coppie, con valori che arrivano oltre 0.30.

Interpretazione: Integrated Gradients e SHAP sembrano condividere una rappresentazione spaziale dell'importanza abbastanza simile, e questa somiglianza appare relativamente stabile rispetto alla classe che chiedi di spiegare.

Non significa che producano mappe identiche, ma che sono la coppia con l'accordo più consistente tra quelle
 che hai confrontato.
 
 LIME    GRAD CAM che coincidoevanp nel grafico spaziale
 52932	0.096	-0.091
 
 La correlazione è spesso vicina a zero, talvolta negativa.

Anche l'IoU è generalmente basso: in diversi casi è zero o molto vicino a zero.

Quindi dobbiamo distinguere due concetti:
- Grad-CAM e LIME hanno un comportamento simile rispetto alla maschera della cifra: entrambe mostrano una concentrazione relativamente bassa.
- Grad-CAM e LIME non necessariamente individuano gli stessi pixel importanti.
È una distinzione fondamentale. Due tecniche possono avere statistiche aggregate simili senza fornire spiegazioni spazialmente simili.

OCCLUSIONE LIME
Occlusion e LIME: accordo generalmente debole
Anche la coppia occlusion vs lime presenta correlazioni spesso basse e IoU variabile.
39184	0.049	-0.169
52932	0.055	0.268

Non emerge un accordo stabile.
Questo è coerente con l'idea che le due tecniche possano identificare regioni differenti, 
anche quando entrambe sono sensibili alla presenza della cifra.


Grad-CAM Occlusion, 
In alcune immagini la correlazione è elevata:
- Immagine 53910: 0.603 per pred_cnn, 0.771 per true.
- Immagine 8693: 0.840 per pred_cnn, ma -0.154 per true.
- Immagine 31596: 0.542 per pred_cnn, 0.644 per true.
Quindi la somiglianza non è stabile: dipende anche dall'immagine e dalla classe che chiedi di spiegare.

Un comportamento simile emerge per gradcam vs shap e gradcam vs integrated_gradients.

Coppia	Spearman        pred_cnn	Spearman true
Grad-CAM vs SHAP	    0.777	    -0.167
Grad-CAM vs Occlusion	0.840	    -0.154
Grad-CAM vs IG	        0.733	    -0.077

È un caso particolarmente interessante: le mappe di Grad-CAM risultano molto più correlate con quelle 
delle altre tecniche quando si spiega la classe predetta dalla CNN, 
mentre la correlazione diminuisce drasticamente, diventando negativa, quando si spiega la classe reale.

Questo suggerisce che la somiglianza tra spiegazioni può dipendere fortemente dal target scelto
Non è un comportamento da generalizzare da una sola immagine, ma è un esempio utile da approfondire.

Quindi confronti ogni volta il 10% dei pixel più importanti.

Se due insiemi di pixel fossero selezionati indipendentemente e casualmente, con entrambi grandi il 10% dell'immagine, 
l'IoU attesa sarebbe circa:
Iou circa= 0.1 * 0.1 / 0.1 + 0.1 - 0.1 * 0.1 = 0.053

quindi
Questo è un riferimento teorico, non un test statistico.

Di conseguenza:
- IoU pari a 0.25–0.35 indica una sovrapposizione interessante;
- IoU intorno a 0.10 indica una sovrapposizione modesta;
- IoU vicino a 0 indica che le regioni più importanti sono quasi disgiunte.
Attenzione: una correlazione Spearman elevata non implica necessariamente IoU elevato. Due mappe possono avere un andamento complessivamente simile, ma selezionare pixel diversi nel loro 10% più importante.


A questo punto possiamo costruire una lettura complessiva.
Coppia / tecnica	Risultato dai grafici delle maschere	Risultato dal CSV
Grad-CAM e LIME	Concentrazione simile	Mappe generalmente poco correlate
IG e SHAP	Entrambe concentrate nella cifra	Accordo spaziale relativamente consistente
Occlusion e LIME	Concentrazione differente	Accordo generalmente debole
Grad-CAM e Occlusion	Concentrazione differente	Accordo variabile tra immagini e target
Grad-CAM e IG	Concentrazione differente	Accordo variabile, talvolta elevato

La conclusione più interessante è che la localizzazione rispetto alla cifra e la somiglianza tra tecniche sono due proprietà indipendenti.

Una tecnica può concentrarsi molto sulla cifra senza necessariamente concordare con un'altra tecnica 
che mostra la stessa concentrazione.

Un'analisi ulteriore molto utile sarebbe calcolare, 
per ogni coppia e separatamente per pred_cnn e true, 
media, mediana, deviazione standard e intervallo interquartile di Spearman e IoU. 
quando calcolo Spearman e Iou sulle maps in fase 3.

Questo ti permetterebbe di verificare se le tendenze che vediamo nei singoli esempi 
sono effettivamente presenti sull'intero campione.

GRAFICO STABILITA SU DOPPIA PREDIZIONI SULLE STESSE IMMAGINI
E VALUTAZIONE CON CORRELAZIONE DI SPEARMAN RISPETTO  LA SOGLIA=0.8 PER SHAP IN CASO DI NUM_SAMPLE=1000
![Grafico Stabilita NUM_SHAP_SAMPLES=1000](./docs/stability_lime_shap1000_pred_cnn_both_ok.png)


REPORT RIEPILOGATIVO DI FASE 2
- [Scarica Report Generazione Mappe Xai Fase 2 (PDF)](../outputs/2_generate_xai.pdf)
