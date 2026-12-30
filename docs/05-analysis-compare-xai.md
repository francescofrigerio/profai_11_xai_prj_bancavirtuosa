
FASE 3 ANALISI E COMPARAZIONE XAI

1 Obiettivo
L'obiettivo generale di fase 3 è analizzare le spiegazioni XAI, 
quali domande vogliamo affrontare  e quali aspetti intendiamo valutare.

Stiamo misurando 4 diverse proprieta' delle spiegazioni:
- Descrizione della mascheera e importanza rispetto alla cifra(mask_fraction)
- Descrizione localizzazione spaziale dell'importanza (mask_share, focus_ratio);
- Fedelta' al comportamento del modello CNN (del_auc, del_gain);
- Concordanza tra le tecniche (agreement_spearman iou).

1.  Il Controllo Visivo risponde alla domanda:
"Le mappe evidenziano effettivamente la regione occupata dalla cifra?" 

Domande a cui rispondono le metriche:
2. MASK_FRACTION :	"Quanto spazio occupa la cifra nell'immagine ?"
MASK_FRACTION = mask.mean()

Poiché ogni pixel vale 1 se fa parte della cifra 0 se fa parte dello sfondo
la somma calcolata da mean() e' :
$\sum \text{mask}_i$ (il numero di pixel della cifra)
Diviso per il numero totale di pixel $N$ .
Chiamando la funzione mean() si ottiene la proporzione di immagine 
coperta dalla cifra (un valore compreso tra 0.0 e 1.0):
mask.mean() == 0.15: la cifra occupa il 15% dell'area totale dell'immagine.
mask.mean() == 0.50: la cifra occupa metà dell'immagine.

Le tecniche XAI sono informative solo se concentrano nella maschera 
una frazione di attribuzione sensibilmente maggiore di mask_fraction per questo
si usa focus_ratio il cui calcolo riporta focus_ratio al denominatore.


3. MASK_SHARE : "Quanta parte dell'importanza complessiva della mappa 
   ricade nella maschera della cifra ?" 
MASK_SHARE e' la quota assoluta di importanza attribuita alla cifra; 

4. FOCUS_RATIO : "Su cosa si concentrano le spiegazioni ?  
                 più rigorosamente, quanta importanza ricade nella maschera rispetto 
                 a quella che ci aspetteremmo in proporzione alla sua area ?"
   FOCUS_RATIO misura i pixels salienti rispetto alla regione 
               considerata rilevante(area della cifra).
               \[focus\_ratio =\frac{mask\_share}{mask\_fraction}\] 

La lettura è intuitiva:
- maggiore di 1: importanza concentrata nella maschera;
- circa 1: importanza distribuita in proporzione all'area;
- minore di 1: importanza relativamente meno concentrata nella maschera.

5. DELETION:(fedelta' rispetto al modello): "Quanto la tecnica XAI e' fedele al modello?"


La DELETION sostituisce progressivamente con una baseline random i 
pixel selezionati come piu' importanti. 
L'output misurato del_auc e' la probabilita' della classe target quindi
se la mappa mette in cima pixel importanti per quella predizione, 
ci aspettiamo che la probabilita' diminuisca man mano che vengono sostituiti.

La curva di deletion riporta graficamente sull'asse verticale la probabilita'  
residua DEL_AUC e una discesa piu' rapida indica una DELETION piu' efficace.

DEL_AUC misura quindi l'efficacia di una tecnica secondo uno specifico 
test di perturbazione e più rigorosamente
un valore più basso indica che la probabilità della classe target diminuisce 
più rapidamente durante la rimozione dei pixel selezionati.

DEL_GAIN positivo indica che la tecnica produce 
un risultato migliore rispetto alla selezione casuale
perchè viene calcolata con la seguente formula
che confronta il valore di auc con il corrsipondente
valore della perturbazione : del_gain = random_auc - auc

Come valutare i risultati:
Un valore di del_auc piu' basso è favorevole e indica che la curva della tecnica 
e' rimasta mediamente piu' bassa della perturbazione
per cui e' un risultato coerente con una deletion piu' efficace.

Un valore di del_gain positivo indica che l'AUC della tecnica e' inferiore 
a quella della selezione casuale mentre un valore
negativo indica che e' superiore.

la DELETION valuta i contributi positivi, non l'effetto 
dei contributi negativi per scelta metodologica deliberata
quindi bisogna tenerce conto nell'interpretare i risultati. 
Tenere conto che Grad-CAM e' l'unica tecnica XAI unsigned, segue invece un trattamento diverso.

Domande a cui risponde la deletion:
DEL_AUC : "Se rimuovo i pixel considerati importanti, la probabilita' 
associata alla classe spiegata diminuisce?"

DEL_GAIN : "Quanto e' migliore la tecnica rispetto a una selezione casuale ?" 


6. Agreement(accordo) SPEARMAN/TOP_K IoU(Intersection of Union) : 
"In che misura le diverse tecniche concordano tra loro?"
	

SPEARMAN : confronta la somiglianza nell'ordinamento dell'importanza 
dei pixel nelle mappe.

TOP-K IoU : confronta la sovrapposizione(IoU) delle regioni 
selezionate come più importanti (Top-k) o più rigorosamente 
la sovrapposizione tra regione spiegata e la maschera della cifra.


È importante sottolineare che queste metriche non stabiliscono 
quale tecnica sia migliore: misurano il grado di accordo tra spiegazioni.

REPORT RIEPILOGATIVO DI FASE 3 DA FORNIRE AL COMITATO RISCHI
- [Scarica Report Finale Fase 3 (PDF)](../outputs/3_summary_report.pdf)