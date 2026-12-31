"""
    The six explanation techniques behind one contract (see xai.contract).
"""
from __future__ import annotations

# from explainer import AttributionResult, Explainer
from xai.gradcam import GradCamCaptum
from xai.integrated_gradients import IntegratedGradientsCaptum
from xai.lime_explainer import LimeExplainer
from xai.occlusion import OcclusionCaptum
from xai.saliency import SaliencyCaptum
from xai.shap_explainer import ShapExplainer

TECHNIQUE_NAMES = ("gradcam", "integrated_gradients", "occlusion", "saliency", "lime", "shap")

def build_technique(model, cfg, background=None, teqnique_name="integrated_gradients") -> dict:
    """
        teqnique_name -> Explainer 
        SHAP needs the background tensor. 
        Nothing is skipped silently: an unknown name or a missing background is an error.
    
        The builders approach using a lambda is a best (precise because the lambda 
        defers instantiation until the function calls builders[name](). 
        The other option is match / case (available from Python 3.10+).
    """
    key = teqnique_name.strip().lower()
    unknown = None 
    if key not in TECHNIQUE_NAMES or key == "saliency":
        unknown = key   
    if unknown:
        raise ValueError(f"Technique unknown; techniques available: {TECHNIQUE_NAMES}")
    if key == "shap" and background is None:
        raise ValueError("SHAP needs background tensor (xai.shap_explainer.make_background)")

         
    builders = { "gradcam": lambda: GradCamCaptum(model, cfg),
                "integrated_gradients": lambda: IntegratedGradientsCaptum(model, cfg),
                "occlusion": lambda: OcclusionCaptum(model, cfg),
                "lime": lambda: LimeExplainer(model, cfg),
                "shap": lambda: ShapExplainer(model, cfg, background),
                }
     
    try:
        builder = builders[key]
    except KeyError as exc:
        supported = ", ".join(sorted(builders))
        raise ValueError(f"Explainer non supportato: {key!r}. Disponibili: {supported}") from exc
    return builder()

def build_techniques(model, cfg, background=None, names=TECHNIQUE_NAMES) -> dict:
    """
        name -> Explainer, in a fixed order. 
        SHAP needs the background tensor. 
        Nothing is skipped silently: an unknown name or a missing background is an error.
    """
    unknown = [n for n in names if n not in TECHNIQUE_NAMES]
    if unknown:
        raise ValueError(f"Technique unknown; techniques available: {TECHNIQUE_NAMES}")
    if "shap" in names and background is None:
        raise ValueError("SHAP needs background tensor (xai.shap_explainer.make_background)")

    effective_names = list(names)

    if cfg.SALIENCY_DISABLE:
        effective_names = [ n for n in effective_names if n != "saliency" ]
        
        builders = { "gradcam": lambda: GradCamCaptum(model, cfg),
                     "gradcam_alt": lambda: GradCamCaptum(model, cfg,layer_name=cfg.GRADCAM_ALT_LAYER),
                    "integrated_gradients": lambda: IntegratedGradientsCaptum(model, cfg),
                    "occlusion": lambda: OcclusionCaptum(model, cfg),
                    "lime": lambda: LimeExplainer(model, cfg),
                    "shap": lambda: ShapExplainer(model, cfg, background),
                    }
    else:
        builders = { "gradcam": lambda: GradCamCaptum(model, cfg),
                    "gradcam_alt": lambda: GradCamCaptum(model, cfg,layer_name=cfg.GRADCAM_ALT_LAYER),
                    "integrated_gradients": lambda: IntegratedGradientsCaptum(model, cfg),
                    "occlusion": lambda: OcclusionCaptum(model, cfg),
                    "saliency": lambda: SaliencyCaptum(model, cfg),
                    "lime": lambda: LimeExplainer(model, cfg),
                    "shap": lambda: ShapExplainer(model, cfg, background),
                    }

    return {n: builders[n]() for n in TECHNIQUE_NAMES if n in effective_names}