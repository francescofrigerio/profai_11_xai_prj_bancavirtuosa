REPORT RIEPILOGATIVO DI FASE 4
- [Scarica Report Modello Spiegabile Per Costruzione Fase 4 (PDF)](../outputs/4_explain_by_design.pdf)


FASE 4 MODELLO LR SPIEGABILE PER COSTRUZIONE

1. L'obiettivo generale di fase 4 e' descrivere e implementare un 
modello interpretabile per costruzione che
permette di confrontare trasparenza strutturale vs capacita' rappresentativa su un compito ad alto impatto 
come il contesto bancario di Banca Virtuosa.

Il modello spiegabile per 
costruzione scelto è la regressione logistica perche'puo' svolgere la stessa classificazione
con vantaggi e limiti rispetto alla rete neurale.
   
La regressione logistica e' interpretabile per costruzione (interpretable by design),
visto che la struttura matematica del modello e' intrinsicamente leggibile e ispezionabile,
senza bisogno di algoritmi esterni di XAI (come Grad-CAM, LIME o SHAP) per capire come arriva alla decisione.

Quando la regressione logistica viene usata come baseline, serve come termine di paragone semplice 
per vedere il guadagna in accuratezza e il costo computazionale tra
la DenseNet rispetto a un modello lineare classico. 
In fase 3 abbiamo confrontatoo le mappe della LR con quelle della CNN per capire dove "guardano" i due modelli.

Quando la regressione lineare viene usata come modello interpretabile per costruzione , 
serve a mettere in evidenza che la struttura matematica del modello e' di per se' leggibile e ispezionabile, 
senza bisogno di algoritmi esterni di XAI post-hoc (come Grad-CAM, LIME o SHAP) per capire 
come arriva alla decisione.


La distinzione fondamentale tra una spiegazione XAI e una spiegazione data intrinsicamente dal modello e' 
la seguente:
- CNN + XAI: il modello e' complesso e le spiegazioni vengono generate successivamente con tecniche 
come Grad-CAM, Integrated Gradients, SHAP, LIME e Occlusion.

- Logistic Regression: la spiegabilita' deriva direttamente dalla struttura matematica del modello. 
Si ispezionano direttamente i pesi w e l'intercetta b 
(e il contributo lineare diretto di ciascun pixel o feature alla log-odds / probabilita').

I coefficienti del modello LR permettono di 
capire come ciascuna feature contribuisce alla decisione.
Quindi, oltre a Spearman e IoU visti in fase come confronto tra CNN e LR 
e' possibile aggiungere un'analisi dei coefficienti, delle feature piu' influenti, della stabilita' dei coefficienti e delle predizioni.
Questi elementi permettono di descrivere e documentare concretamente perche' LR e' interpretabile per costruzione.
1. cosa rende la LR interpretabile ?
le immagini MNIST vengono trasformate in vettori di 784 pixel. 
La Logistic Regression calcola, per ogni classe c, uno score
dato da z(c) = Bj + Sommatoria(j=1 -> j=784) W{cj} * Xj

Dove:
- Xj e' il valore del pixel;
- w{c,j} e' il coefficiente associato al pixel per la classe c;
- Bj e' l'intercetta della classe.
Questo significa che si puo' ricostruire esattamente il contributo di ogni pixel allo score di una classe. 
Non c'e' bisogno di un algoritmo XAI esterno per ottenere questa spiegazione.

Attenzione a una distinzione: i coefficienti W{c,j} descrivono 
l'importanza globale e appresa di ciascun pixel per una classe
mentre il prodotto Xj * W{c,j} descrive invece il contributo locale del pixel in una specifica immagine.

2. Come si fa ad analizzare importanza globale e contributo locale di ogni pixel ?
E' importante analizzare entrambi.
Bisogna Aggiungere le spiegazioni locali direttamente dalla LR
Per confrontare la LR con le mappe XAI della CNN si costruisce 
una mappa locale basata sulla differenza tra lo score della classe spiegata 
c e quello di una classe concorrente r.
Se scegliamo come riferimento r la seconda classe piu' probabile
C_j(x) = Xj( W{c,j} - W{r,j})

Questa mappa mostra quali pixel favoriscono la classe c rispetto alla classe concorrente r.
- Valori positivi: sono i pixel che favoriscono (c).
- Valori negativi: sono pixel che favoriscono (r).
- Valori vicini a zero sono i pixel che danno un contributo ridotto alla differenza tra i due score.
E' una spiegazione particolarmente interessante perche' la somma dei contributi, 
aggiungendo la differenza tra le intercette, ricostruisce esattamente la differenza tra i due score della LR.

La funzione presuppone che il modello sia una Logistic Regression multiclass 
con coefficienti organizzati per classe, 
come nel caso MNIST. La ricostruzione e' diretta grazie 
alla configurazione multinomiale della regressione logistica.

E' importante sottolineare che : 
coef[b] - coef[a] vale solo per la LR

Nella LR il logit è lineare nei pixel, 
quindi la derivata di logit_b - logit_a rispetto all'immagine è la stessa 
per tutte le immagini: è proprio coef[b] - coef[a]. 
Una sola mappa globale descrive la confusione a→b.

Nella CNN non esiste una matrice di coefficienti. 
Il logit è una funzione non lineare, e la sua derivata cambia da immagine 
a immagine. L'analogo è un'attribuzione locale della differenza di logit, 
mediata sulle immagini realmente confuse a→b.

Non sono quindi la stessa quantita', 
e non possono essere presentati come confrontabili 
in modo diretto. 
La mappa LR è esatta e globale, 
quella CNN è approssimata e dipende dalle immagini scelte.

Perche' e' utile: e' possibile visualizzare la mappa firmata, quella positiva e quella negativa e verificare 
che la spiegazione ricostruisca lo score della LR.
La decomposition_error dovrebbe essere prossima a zero, 
salvo piccoli errori numerici.                              

2. Struttura del modello interpretabile per costruzione:
1. Per ogni classe delle cifre c da 0 a 9  , la regressione logistica calcola 
uno score lineare 
y = w*x + b (e poi una probabilita' tramite softmax).
Il peso w{c,j} associato al pixel/feature Xj indica direttamente il segno e l'intensita'
 con cui quel pixel 
spinge verso o contro la classe c: pesi positivi aumentano lo score della cifra c, 
pesi negativi 
lo riducono (ad esempio penalizzando tratti tipici di altre cifre).

Possiamo visualizzare (funzione plot_logistic_graph) direttamente la matrice dei pesi w rimodellata a 28 x 28 
(o calcolare il contributo pixel-per-pixel w{c,j} * x{j} su una specifica immagine): 
E' una mappa esatta della decisione, non un'approssimazione come per la CNN.

3. Contesto finanziario / bancario il controllo , verificabilita' , affidabilità e la tracciabilita' delle decisioni 
sono requisiti sensibili: un modello trasparente consente di verificare 
subito se la decisione 
dipende da feature leggibili e attese oppure da correlazioni spurie.

Con il dataset MNIST, la LR mostra come un modello lineare riconosca le cifre tramite pattern globali/medi dei tratti, 
ma possa andare in difficolta' quando la stessa cifra ha spessori diversi (thin vs thick), inclinazioni o tratti ambigui 
(come nei quadranti lr_ko_cnn_ok e both_ko).

3. Vantaggi rispetto alla rete neurale (DenseNet)

Trasparenza diretta e deterministica: 
I pesi del modello e i contributi lineari 
sono espliciti e verificabili per costruzione, senza dover interpretare 
rappresentazioni interne stratificate come gli strati convoluzionali profondi 
o feature mappe approssimate.

Semplicita' e tracciabilita': il legame tra input, pesi e punteggio lineare 
e' deterministico e immediato da ispezionare in fase di audit o validazione.

Localizzazione : Consente di verificare direttamente su quali regioni o tratti 
del documento si basa la decisione, riducendo il rischio di affidarsi 
a correlazioni spurie non desiderate.

Efficienza computazionale: richiede tempi di addestramento e risorse 
di calcolo molto ridotti rispetto a una rete neurale convoluzionale 
profonda come DenseNet.

4. Limiti e Svantaggi rispetto alla rete neurale (DenseNet)

Linearita' della frontiera decisionale: non cattura facilmente relazioni spaziali 
non lineari, 
traslazioni, rotazioni o variazioni di spessore del tratto 
(motivo per cui la DenseNet ottiene un'accuratezza superiore).
Il confronto con i casi di errore (lr_ko_cnn_ok e both_ko) 
e con le variazioni morfologiche delle cifre come tratti piu' sottili (thin) o piu'
 spessi (thick) mostra quando un modello puramente lineare non basta e dove una rete convoluzionale profonda 
 diventa necessaria per contenere gli errori di riconoscimento.
Nei casi complessi risulta meno accurata della DenseNet.

Sensibilita' e minore robustezza alle variazioni locali e al rumore: 
su pixel isolati o tratti sottili/spessi atipici, 
una somma pesata globale sui pixel di tipo lineare puo' essere meno robusta 
rispetto a rappresentazioni 
gerarchiche convoluzionali.

Interpretabilita' non sempre intuitiva su input grezzi ad alta dimensionalita': 
anche se i pesi sono matematicamente trasparenti, leggere centinaia di pixel 
(28x28 = 784 feature) 
richiede comunque visualizzazioni o aggregazioni per essere comodo da interpretare nella pratica.

Leggibilita' pratica su input ad alta dimensionalita': 
anche se il modello e' matematicamente trasparente, 
ispezionare direttamente centinaia di pesi su una griglia 
28x28 richiede comunque visualizzazioni 
(come la mappa dei pesi o dei contributi) per essere agevole all'analisi umana.



