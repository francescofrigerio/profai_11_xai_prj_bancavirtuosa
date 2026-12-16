import time
import warnings
from dataclasses import dataclass
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score
import numpy as np
import matplotlib.pyplot as plt
from outputs import save_fig , text_to_pdf_page

def lr_kwargs(cfg) -> dict:
    """
        Config -> LogisticRegression kwargs. 
        The l2 penalty is the default of every sklearn
        version, so it is never passed 
        (sklearn >= 1.8 deprecates the `penalty` argument).
    """
    kw = dict(C=cfg.LR_C, 
              solver=cfg.LR_SOLVER, 
              max_iter=cfg.LR_MAX_ITER, 
              tol=cfg.LR_TOL, 
              random_state=cfg.SEED)
    
    return kw

# Build the auto-Costructor
@dataclass
class LRExplainer:
    model: any
    cfg: any
    logger: any
    diagnostics: dict
    accuracy: float = 0 

    
    def check_reproducibility(self,X_t, y_t, cfg):
        """  
              Run this code to test this model
              run with reproduce alwai the same result(reprocibility)
              on the same environment.
        """

        model_1 = LogisticRegression(**lr_kwargs(cfg)).fit(X_t, y_t)
        model_2 = LogisticRegression(**lr_kwargs(cfg)).fit(X_t, y_t)

        coef_equal = np.array_equal(model_1.coef_,model_2.coef_)
        intercept_equal = np.array_equal(model_1.intercept_,model_2.intercept_)
        predictions_equal = np.array_equal(model_1.predict(X_t),model_2.predict(X_t))
        max_coef_diff = float(np.max(np.abs(model_1.coef_ - model_2.coef_)))

        return { "coef_exact_equal": bool(coef_equal),
                 "intercept_exact_equal": bool(intercept_equal),
                 "predictions_equal": bool(predictions_equal),
                 # "max_coef_diff": max_coef_diff,
                 "coef_reproducible": max_coef_diff <= cfg.LR_MAX_C
               }

    def get_model(self) -> any :
            """
                return model
            """
            return self.model
    
    def predict_proba(self, X) ->  np.ndarray:
        """
            predictions func
        """
        return self.model.predict_proba(X)

    def predict(self, X) -> np.ndarray:
        """
            predict func
        """
        return self.model.predict(X)
        
    def decision_function(self, X) -> np.ndarray:
        """
            decision func
        """
        return self.model.decision_function(X)

    # --- maps
    def local_map(self, x_flat, class_idx: int) -> np.ndarray:
        """
            Contribution of each pixel to the logit of `class_idx`: (IMAGE_SIZE, IMAGE_SIZE).
        """
        x = np.asarray(x_flat, dtype=np.float64).reshape(-1)
        side = self.cfg.IMAGE_SIZE
        return (self.model.coef_[class_idx] * x).reshape(side, side)

    def global_map(self, class_idx: int) -> np.ndarray:
        """
            Relative coefficients of `class_idx`: (IMAGE_SIZE, IMAGE_SIZE).
        """
        coef = self.model.coef_
        side = self.cfg.IMAGE_SIZE
        return (coef[class_idx] - coef.mean(axis=0)).reshape(side, side)

    def check_exactness(self,cfg, X_sample) -> dict:
        """
            Falsifiable facts about the model, measured on a sample of inputs.
        """
        manual = X_sample @ self.model.coef_.T + self.model.intercept_
        return {
            "decision_exact_max_err": float(np.abs(manual - self.decision_function(X_sample)).max()),
            "coef_colsum_max": float(np.abs(self.model.coef_.sum(axis=0)).max()),
            "classes_ok": bool(np.array_equal(self.model.classes_, np.arange(self.cfg.NUM_CLASSES))),
        }

    def score_exp_by_design(self,y_t,X_t , cfg,logger):
        """
            print result and score about Logistic Regression.
        """


        self.accuracy = accuracy_score(y_t, self.predict(X_t))
        logger.debug(f" test Accuracy (Logistic Regression): {self.accuracy}")
        
        tag_diag = "LogisticRegression"
        low, high = cfg.THRESHOLDS["lr_expected_acc_range"]

        logger.debug( f"{tag_diag}: fit {self.diagnostics['fit_seconds']:.1f}s, "
                     f"n_iter {self.diagnostics['n_iter']}, "
                     f"val acc {self.diagnostics['val_accuracy']:.4f}"
                    )

        # Convergence
        if self.diagnostics["convergence_warning"]:
            logger.info( f"[WARN] {tag_diag}: ConvergenceWarning=True -> "
                     f"consider raising LR_MAX_ITER (now {cfg.LR_MAX_ITER})"
                    )
        else:
            logger.debug(f"[OK] {tag_diag}: ConvergenceWarning=False")

        # Validation accuracy
        acc = self.diagnostics["val_accuracy"]
        if low <= acc <= high:
            logger.debug( f"[OK] {tag_diag}: validation accuracy {acc:.4f} "
                         f"(expected ~0.92, range {low}-{high})"
                       )
        else:
            logger.info(f"[WARN] {tag_diag}: validation accuracy {acc:.4f} "
                        f"(expected ~0.92, range {low}-{high})"
                       )
        # Classi
        if self.diagnostics["classes_ok"]:
            logger.debug(f"[OK] {tag_diag}: classes_ == 0..9 (coefficient rows aligned)")
        else:
            logger.info(f"[FAIL] {tag_diag}: classes_ are not aligned with 0..9")

        # Altri warning
        for warning in self.diagnostics["other_warnings"]:
            logger.debug(f"[INFO] {tag_diag}: warning raised -> {warning}")
            
            
    def explanation(self, x, target_class, reference_class=None):
        """
        Intrinsic local explanation of logistic regression..

        Parameters
        ----------
        model : sklearn LogisticRegression
        x : array (784,) Flat Image MNIST .
        target_class : int Explain Class  
        reference_class : int, optional Compare Class 
        If None, it choice the second class with more high score 
        
        Returns
        -------
        dict
            firmed map, positive and negative contributions
            compared classes and verification of the decomposition
        """

    
        x = np.asarray(x).reshape(-1)

        classes = self.model.classes_

        target_idx = np.where(classes == target_class)[0][0]

        scores = self.model.decision_function(x.reshape(1, -1))[0]

        if reference_class is None:
            # it choice the second class with more high score
            competing_scores = scores.copy()
            competing_scores[target_idx] = -np.inf

            reference_idx = int(np.argmax(competing_scores))
            reference_class = classes[reference_idx]

        else:
            reference_idx = np.where(classes == reference_class)[0][0]

        coef_target = self.model.coef_[target_idx]
        coef_reference = self.model.coef_[reference_idx]

        intercept_target = self.model.intercept_[target_idx]
        intercept_reference = self.model.intercept_[reference_idx]

        # local Contribution of every pixel  at the score difference
        # here we get then map of importance for each pixels
        contributions = x * (coef_target - coef_reference)

        # difference between intercept
        intercept_contribution_diff = intercept_target - intercept_reference

        # to verify recostruction and actual difference
        reconstructed_difference = ( contributions.sum() + intercept_contribution_diff )

        actual_difference = scores[target_idx] - scores[reference_idx]

        return { "map": contributions.reshape(28, 28),
                  "positive_map": np.maximum(contributions, 0).reshape(28, 28),
                  "negative_map": np.minimum(contributions, 0).reshape(28, 28),
                  "target_class": int(target_class),
                  "reference_class": int(reference_class),
                  "intercept_contribution_diff": float(intercept_contribution_diff),
                  "reconstructed_difference": float(reconstructed_difference),
                  "actual_difference": float(actual_difference),
                  "decomposition_error": float(abs(reconstructed_difference - actual_difference))
                  }
    
    
    


    def plot_lr_coefficients(self, 
                             save_path=None,
                             pdf=None,
                             show_plot=True):
        """
        This is an important function of documenting intrinsic interpretability.
        It can extract the coefficients from the logistic regression (LR) 
        model and visualize them as 28�28 maps�one for each class.
        """
        classes = self.model.classes_
        n_classes = len(classes)

        fig, axes = plt.subplots( 2,5,figsize=(15, 7),squeeze=False)
        try:
            vmax = np.abs(self.model.coef_).max()

            for i, ax in enumerate(axes.flat):

                coef_map = self.model.coef_[i].reshape(28, 28)

                im = ax.imshow(coef_map,cmap="RdBu_r",vmin=-vmax,vmax=vmax)

                ax.set_title(f"Classe {classes[i]}")
                ax.axis("off")

            fig.colorbar( im,
                          ax=axes.ravel().tolist(),
                          label="Coefficiente LR",
                          shrink=0.8
                        )

            fig.suptitle("Logistic Regression - Coefficient maps")

            plt.tight_layout()

            # if save_path is not None:
            #     fig.savefig(save_path, dpi=300, bbox_inches="tight")
            #plt.show()
            #plt.close(fig)
            if save_path is not None:
                save_fig(fig,
                        self.cfg,
                        save_path,
                        pdf=pdf, 
                        show_plot=show_plot,
                        dpi=300, 
                        bbox_inches="tight")

        finally:
            plt.close(fig)
                    
# End of Class    


def fit_explainer(X_t, y_t, X_v, y_v, cfg, logger) -> "LRBaseline":
    """
        Add initial test data
        Fit on train A ConvergenceWarning is re-emitted, never swallowed.
    """
        
    # check type data
    X_t = np.asarray(X_t)
    X_v = np.asarray(X_v)
    y_t = np.asarray(y_t)
    y_v = np.asarray(y_v)

    # Verify size data
    assert X_t.ndim == 2
    assert X_v.ndim == 2
    assert X_t.shape[1] == X_v.shape[1]
    assert len(X_t) == len(y_t)
    assert len(X_v) == len(y_v)

    # Verify iffinite data
    assert np.isfinite(X_t).all()
    assert np.isfinite(X_v).all()

    t0 = time.perf_counter()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        model = LogisticRegression(**lr_kwargs(cfg))
        model.fit(X_t, y_t)

    fit_seconds = time.perf_counter() - t0

    # Warning diagnostics
    categories = sorted({
        w.category.__name__ for w in caught
    })

    convergence_warning = any(
        issubclass(w.category, ConvergenceWarning)
        for w in caught
    )

    other_warnings = sorted({
        f"{w.category.__name__}: {str(w.message)[:140]}"
        for w in caught
        if not issubclass(w.category, ConvergenceWarning)
    })

    diagnostics = { "fit_seconds": float(fit_seconds),
                    "n_iter": int(np.max(model.n_iter_)),
                    "convergence_warning": convergence_warning,
                     "solver": model.solver,
                    "C": model.C,
                    "tol": model.tol,
                    "max_iter": model.max_iter,
                    "warning_categories": categories,
                    "other_warnings": other_warnings,
                    "n_train": int(len(X_t)),
                    "val_accuracy": float(model.score(X_v, y_v)),
                    "classes_ok": bool(
                        np.array_equal(
                            model.classes_,
                            np.arange(cfg.NUM_CLASSES)
                        )
                    ),
                 }

    logger.debug( f"LogisticRegression fitted | "
                f"n_iter={diagnostics['n_iter']} | "
                f"val_acc={diagnostics['val_accuracy']:.6f}"
                )

    return LRExplainer( model=model,
                        cfg=cfg,
                        logger=logger,
                        diagnostics=diagnostics
                        )




