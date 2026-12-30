"""
     File to define constants
"""
import numpy as np

# Statistiche standard ImageNet
IMAGENET_MEAN_NP = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD_NP  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

IMAGENET_MEAN_TRANSFORM  =  [0.485, 0.456, 0.406]
IMAGENET_STD_TRANSFORM =   [0.229, 0.224, 0.225]

TITLES = {"gradcam": "Grad-CAM", "integrated_gradients": "Integrated\nGradients", "occlusion": "Occlusion",
          "saliency": "Saliency", "lime": "LIME", "shap": "SHAP"}

GROUPS_RESULT_OK_KO = { "both_ok":      "LR ok / CNN ok",
                        "lr_ko_cnn_ok": "LR errata / CNN ok",
                        "lr_ok_cnn_ko": "LR ok / CNN errata",
                        "both_ko":      "LR errata / CNN errata"
                        }

GROUPS_RESULT_BOTH_OK = { "both_ok":      "LR ok / CNN ok" }
GROUPS_RESULT_BOTH_KO = { "both_ko":      "LR errata / CNN errata" }
GROUPS_RESULT_LR_OK_CNN_KO = { "lr_ok_cnn_ko": "LR ok / CNN errata" }
GROUPS_RESULT_LR_KO_CNN_OK = { "lr_ko_cnn_ok": "LR errata / CNN ok" }

MASK_THRESHOLD_LIST = [0.05, 0.10, 0.15, 0.20]

TECH_COLORS = {"lime": "tab:orange", "shap": "tab:purple"}

CAL_EDGES = np.array([0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 1.0001])