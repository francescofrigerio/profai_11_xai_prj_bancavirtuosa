

FASE 1                                   FASE 2
DataLoader LR ──► LR ──┐                 quadranti (validation)
                       ├─► y_pred ─────► images_<gruppo>.json
DataLoader CNN ─► CNN ─┘                      │ id_dataset
                                              ▼
                                  idx_dataset_position -> position
                                              │
                                              ▼
                            dataset[position] ─► Explainer.explain ─► stage2_maps_<gruppo>.json
                                              │               ─► xai_metrics_all.csv
                                              ▼
FASE 3: analisi (localizzazione, deletion, accordo, affidabilità) ─► report PDF
                                              |
                                              ▼
FASE 4: LR spiegabile per costruzione (coefficienti, costi, confronto con la CNN)