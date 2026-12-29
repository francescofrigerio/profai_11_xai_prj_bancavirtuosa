

## Architettura

```mermaid
flowchart TD
    subgraph P1["FASE 1 - Training e valutazione"]
        A1[MNIST] --> A2[DataLoader LR<br/>28x28, 1 canale]
        A1 --> A3[DataLoader CNN<br/>128x128, 3 canali, ImageNet norm]
        A2 --> A4[Logistic Regression]
        A3 --> A5[DenseNet - train o load checkpoint]
        A4 --> A6[y_pred LR]
        A5 --> A7[y_pred CNN + history tempi]
        A6 --> A8[Confronto LR / CNN<br/>matrici di confusione, F1, quadranti]
        A7 --> A8
    end

    subgraph P2["FASE 2 - Selezione immagini e mappe XAI"]
        B1[Quadranti sulla validation<br/>both_ok / lr_ko_cnn_ok / lr_ok_cnn_ko / both_ko]
        B1 --> B2["images_gruppo.json<br/>id_dataset, class, y_true, y_pred"]
        B2 --> B3["idx_dataset_position<br/>indice originale -> posizione"]
        B3 --> B4["Explainer.explain<br/>GradCAM, IG, Occlusion, LIME, SHAP"]
        A4 --> B5["LR local_map = w * x"]
        B4 --> B6[stage2_maps_gruppo.json<br/>xai_metrics_all.csv]
        B5 --> B6
        B4 --> B7[Controlli: stabilita seed,<br/>IG completeness, Grad-CAM debug]
    end

    subgraph P3["FASE 3 - Analisi e report"]
        C1[Localizzazione<br/>mask_share, focus_ratio, sensibilita maschera]
        C2[Fedelta<br/>deletion curves]
        C3[Accordo tra tecniche e LR-CNN<br/>Spearman, IoU top-k, in-mask]
        C4[Affidabilita<br/>stabilita LIME/SHAP, IG completeness]
        C1 --> C5[Report PDF]
        C2 --> C5
        C3 --> C5
        C4 --> C5
    end

    subgraph P4["FASE 4 - LR spiegabile per costruzione"]
        D1[Coefficienti per classe 28x28]
        D2[Spiegazione esatta w*x<br/>e contrastiva pred vs true]
        D3[Costo: training + spiegazione]
        D4[Test statistico LR vs CNN<br/>e curva di deferral]
        D1 --> D5[Report 4_explain_by_design.pdf]
        D2 --> D5
        D3 --> D5
        D4 --> D5
    end

    A8 --> B1
    B6 --> C1
    B6 --> C2
    B6 --> C3
    B7 --> C4
    A4 --> D1
    A8 --> D4
```