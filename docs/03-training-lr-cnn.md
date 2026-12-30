
1 FASE 1 : ADDETSRAMENTO E TEST DEI MODELLI LR E CNN DENSENET121



1. Obiettivo : 

L'obiettivo generale di fase 1 è generare un modello di classificazione pre-addestrato come DenseNet dalla libreria torchvision
e completare l'addestramento con un dataset di immagini di cifre scritte a mano come MNIST.
Il dataset MNIST contiene immagini 28x28 per cui è stato adattato per dimensione e numero di canali in modo da poter essere utilizzato
dalla rete DenseNet ad immagini 3x128x128 replicando sui tre canali la stessa immagine.
Sui tre canali così  ottenuti è applicata la nornaliuzzazione secondo media e deviazione standard di ImageNet su cui è basata
l'architettura della rete DenseNet e ne derivano tre copie della stessa immagine 
con differente scala di grigi.
Anche l'ultimo strato della rete deve essere adattato 
alle 10 classi del dataset Mnist.
E' importante Verificare l'accuratezza sul test set prima di passare alle spiegazioni
perchè spiegare un modello che non funziona non ha senso.

Alla fine del training sono state selezionate un sottoinsieme di immagini con i seguenti criteri :
- Le immagini di cifre dove il training e il test hanno mostrato 
le metriche di classificazione peggiori 
sia per la regressione lineare sia per il modello CNN quindi le cifre 2 , 3 , 5 , 8.

I grafici a video (matrice di confusione) mostrano le classe problematiche che sono state selezionato 
in automatico in ordine crescente basandosi sul valore dal più piccolo al più grande 
della metrica F1_SCORE.

CONCLUSIONI E CONFRONTI
Analisi e confronti vanno fatti sul test, non sulla validation. La validation ha già guidato la scelta delle immagini e dei parametri.

REPORT RIEPILOGATIVO DI FASE 1
- [Scarica Report Training Fase 1 (PDF)](../outputs/1_train_cnn_lr.pdf)
