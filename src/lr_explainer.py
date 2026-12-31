import time
import json
from pathlib import Path
import warnings
from dataclasses import dataclass
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from outputs import save_fig , text_to_pdf_page , to_python
from metrics import macro_f1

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

    
    def check_reproducibility_old(self,X_t, y_t, cfg):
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
                 "max_coef_diff": max_coef_diff,
                 "coef_reproducible": max_coef_diff <= cfg.LR_COEF_DIFF_TOL
               }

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
    
        # print(f"Reproducibility {bool(max_coef_diff <= cfg.LR_COEF_DIFF_TOL)} | max_coef_diff={max_coef_diff} | tolerance={cfg.LR_COEF_DIFF_TOL}")
                  
        return { "coef_exact_equal": bool(coef_equal),
                     "intercept_exact_equal": bool(intercept_equal),
                     "predictions_equal": bool(predictions_equal),
                     "max_coef_diff": max_coef_diff,
                    "coef_reproducible": bool(max_coef_diff <= cfg.LR_COEF_DIFF_TOL)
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

    # START DIFFERENCE COMPARE TO BASELINE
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

    def score_exp_by_design_old(self,y_t,X_t , cfg,logger):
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
            

    def score_exp_by_design(self, y_t, X_t, cfg, logger, repro: dict , exactness: dict):
        """
            Evaluate Logistic Regression and return a summary DataFrame.

            Parameters
            y_t : array True labels.
            X_t : array Input samples.
            cfg : object Project configuration.
            logger : logging.Logger Project logger.
            repro : dict Results returned by check_repro().
            exactness : dict Results returned by check_exact().

            Returns
            pd.DataFrame Summary of Logistic Regression results.
        """

        # Accuracy on the supplied dataset
        self.accuracy = accuracy_score(y_t, self.predict(X_t))

        tag_diag = "LogisticRegression"
        low, high = cfg.THRESHOLDS["lr_expected_acc_range"]

        diagnostics = self.diagnostics

        # Validation accuracy
        val_acc = diagnostics["val_accuracy"]
        val_ok = low <= val_acc <= high

        # Convergence
        convergence_ok = not diagnostics["convergence_warning"]

        # Build summary rows
        results = [ {
                "Categoria": "Performance",
                "Metrica": "Accuracy",
                "Valore": float(self.accuracy),
                "Esito": "INFO"
                },
                {
                    "Categoria": "Performance",
                    "Metrica": "Validation accuracy",
                    "Valore": float(val_acc),
                    "Esito": "OK" if val_ok else "WARN"
                },
                {
                    "Categoria": "Training",
                    "Metrica": "Fit time (seconds)",
                    "Valore": float(diagnostics["fit_seconds"]),
                    "Esito": "INFO"
                },
                {
                    "Categoria": "Training",
                    "Metrica": "Number of iterations",
                    "Valore": int(diagnostics["n_iter"]),
                    "Esito": "INFO"
                },
                {
                    "Categoria": "Training",
                    "Metrica": "Convergence warning",
                    "Valore": bool(diagnostics["convergence_warning"]),
                    "Esito": "WARN" if not convergence_ok else "OK"
                },
                {
                    "Categoria": "Model",
                    "Metrica": "Solver",
                    "Valore": diagnostics["solver"],
                    "Esito": "INFO"
                },
                {
                    "Categoria": "Model",
                    "Metrica": "Regularization C",
                    "Valore": float(diagnostics["C"]),
                    "Esito": "INFO"
                },
                {
                    "Categoria": "Model",
                    "Metrica": "Tolerance",
                    "Valore": float(diagnostics["tol"]),
                    "Esito": "INFO"
                },
                {
                    "Categoria": "Model",
                    "Metrica": "Max iterations",
                    "Valore": int(diagnostics["max_iter"]),
                    "Esito": "INFO"
                }
            ]

        # Reproducibility checks
        for metric, value in repro.items():

            if isinstance(value, (bool, np.bool_)):
                status = "OK" if value else "FAIL"
            else:
                status = "INFO"

            results.append({
                "Categoria": "Reproducibility",
                "Metrica": metric,
                "Valore": value,
                "Esito": status
            })

        # Exactness checks
        for metric, value in exactness.items():

            if isinstance(value, (bool, np.bool_)):
                status = "OK" if value else "FAIL"
            else:
                status = "INFO"

            results.append({
                "Categoria": "Exactness",
                "Metrica": metric,
                "Valore": value,
                "Esito": status
            })

        # Create DataFrame
        df = pd.DataFrame(results)

        # Logger
        logger.debug(f"{tag_diag}: accuracy={self.accuracy:.4f}, "
                        f"validation accuracy={val_acc:.4f}"
                    )

        if not convergence_ok:
            logger.warning(f"{tag_diag}: ConvergenceWarning=True -> "
                            f"consider raising LR_MAX_ITER "
                            f"(now {cfg.LR_MAX_ITER})"
                        )

        if not val_ok:
            logger.warning(f"{tag_diag}: validation accuracy {val_acc:.4f} "
                            f"outside expected range [{low}, {high}]"
                        )

        if not diagnostics["classes_ok"]:
            logger.warning(f"{tag_diag}: classes_ are not aligned with 0..9")

        for warning in diagnostics["other_warnings"]:
            logger.debug(f"{tag_diag}: warning raised -> {warning}")

        return df
     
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
    
    def time_explanations(self, X, preds, n=500):
        """
             get the performance for the model
        """
        n = min(n, len(X))
        t0 = time.perf_counter()
        for i in range(n):
            self.local_map(X[i], int(preds[i]))
        return (time.perf_counter() - t0) / n          # seconds per explanation

    def collect_costs(self,logger, out_path,X_test, p_lr):
        """
            collect time performance
        """
        costs = {"lr_fit_seconds": float(self.diagnostics["fit_seconds"])}
        
        t0 = time.perf_counter()
        self.predict(X_test)
        costs["lr_predict_ms_per_image"] = 1000 * (time.perf_counter() - t0) / len(X_test)
        costs["lr_explain_ms_per_image"] = 1000 * self.time_explanations(X_test, p_lr)

        f = out_path / "lr_cnn_metrics.json"                        # written by phase 1
        if f.exists():
            d = json.loads(f.read_text(encoding="utf-8"))
            costs["cnn_train_seconds"] = d["densenet"]["train_sec_cnn"]
            costs["cnn_device_phase1"] = d.get("model", {}).get("device")
        else:
            logger.warning("lr_cnn_metrics.json non trovato: tempi CNN non disponibili")

        # XAI cost per image (CNN): upper bound, the group total also includes metrics and checks
        tot, n = 0.0, 0
        for p in out_path.glob("stage2_compare1_results_*.json"):
            d = json.loads(p.read_text(encoding="utf-8"))
            tot += float(d.get("total_seconds", 0))
            n += int(d.get("n_images", 0))
        if n:
            costs["cnn_xai_seconds_per_image_upper_bound"] = tot / n

        if "cnn_train_seconds" in costs:
            costs["ratio_train_cnn_over_lr"] = costs["cnn_train_seconds"] / max(costs["lr_fit_seconds"], 1e-9)
        if "cnn_xai_seconds_per_image_upper_bound" in costs:
            costs["ratio_explain_cnn_over_lr"] = (costs["cnn_xai_seconds_per_image_upper_bound"]
                                                / max(costs["lr_explain_ms_per_image"] / 1000, 1e-12))
        return costs

    def plot_logistic_graph(self,
                            cfg , 
                            save_path=None,
                            pdf=None, 
                            show_plot=True
                            ):
        """
            The matrix model_.coef_ has the next shape [10 ,784]:
            so 10 classes = digits and 784 pixels for every classes
            Every element is a coefficient w  learned from model.
            The model use these coefficients to get the score for each classes.
            
            The function get the difference between the coefficient for each class
            and the mean of the coefficients for the same pixel, calculated across all classes.
            This serves to highlight what distinguishes one class from the others,
            rather than simply showing the original coefficient.
            A positive value indicates a coefficient that is higher than the mean across classes for that pixel;
            a negative value indicates a coefficient that is lower.
        """
        out_dir_path = Path(cfg.OUTPUT_DIR)  # Converte la stringa in Path
        
        c=cfg.LR_C,    
        rel = self.model.coef_ - self.model.coef_.mean(axis=0, keepdims=True)

        # 2d-matrix with single graph
        # axes[0,0], axes[0,1], ..., axes[0,4],
        # axes[1,0], axes[1,1], ..., axes[1,4]
        fig, axes = plt.subplots(2, 5, figsize=(11, 4.6))

        try:
            # axes.ravel() convert 2d-matrix in a 1d-array , reading
            # elements from left to right from top to bottom .
            # loop1: k = 0 e ax is the first graph at top left side
            # loop2: k = 1 e ax is the second graph and so on .
            for k, ax in enumerate(axes.ravel()):
                # rel[k] seleziona tutti i coefficienti relativi della classe k: nel nostro esempio, 784 valori=pixels.
                # np.abs(rel[k]) calcola il valore assoluto di ciascun coefficiente. Per esempio, -0.7 diventa 0.7.
                # .max() trova il valore assoluto più grande tra tutti i pixel di quella classe.
                a = max(np.abs(rel[k]).max(), 1e-12)

                # With reshape convert pixels from 1d-array to 2d matrix,
                # to view the image .
                ax.imshow(rel[k].reshape(cfg.IMAGE_SIZE, cfg.IMAGE_SIZE), cmap="seismic", vmin=-a, vmax=a)
                ax.set_title(f"class {k}")
                ax.axis("off")

            fig.suptitle(f"LR global maps (relative coefficients), C={c}")
        
            if save_path is not None:
                save_fig(fig,cfg,save_path,pdf=pdf,show_plot=show_plot)
        
        finally:
            plt.close(fig)

    def plot_coefficients(self, 
                             save_path=None,
                             pdf=None,
                             show_plot=True):
        """
            This is an important function of documenting intrinsic interpretability.
            It can extract the coefficients from the logistic regression (LR) 
            model and visualize them as 28x28 maps one for each class.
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

    def plot_contrastive(self,cfg,X, y, p_lr, p_cnn, save_path, pdf, n=8, seed=0):
        """
            This Function view explanations about errors
        """
        wrong = np.where(p_lr != y)[0]
        if len(wrong) == 0:
            return []
        prefer = np.where((p_lr != y) & (p_cnn == y))[0] if p_cnn is not None else wrong
        pool = prefer if len(prefer) >= n else wrong
        rng = np.random.default_rng(seed)
        pick = np.sort(rng.choice(pool, size=min(n, len(pool)), replace=False))

        fig, axes = plt.subplots(2, len(pick), figsize=(2.4 * len(pick), 5), squeeze=False)
        try:
            errs = []
            for j, i in enumerate(pick):
                e = self.explanation(X[i], target_class=int(p_lr[i]), reference_class=int(y[i]))
                m = e["map"]
                v = float(np.abs(m).max()) or 1.0
                axes[0, j].imshow(X[i].reshape(cfg.IMAGE_SIZE, cfg.IMAGE_SIZE), cmap="gray")
                axes[0, j].set_title(f"vera {int(y[i])} | LR {int(p_lr[i])}", fontsize=8)
                axes[1, j].imshow(m, cmap="seismic", vmin=-v, vmax=v)
                axes[1, j].set_title(f"err {e['decomposition_error']:.0e}", fontsize=8)
                axes[0, j].axis("off")
                axes[1, j].axis("off")
                errs.append(e["decomposition_error"])
            fig.suptitle("Perché la LR sbaglia (rosso: verso la classe sbagliata, blu: verso la vera)")
            if save_path is not None:
                save_fig(fig, 
                         cfg, 
                         save_path, 
                         pdf=pdf, 
                         show_plot=True, 
                         dpi=150, 
                         bbox_inches="tight")
        finally:
            plt.close(fig)
        return [float(x) for x in errs]

    def confusion_counts(self,y, p, K):
        """
            this function get cm with target
        """
        cm = np.zeros((K, K), dtype=int)
        np.add.at(cm, (y, p), 1)
        return cm

    def plot_confused_pairs(self,cfg, cm, save_path, pdf, top=4):
        """
            This confusion plot confused 
            about the class pair.
            This function plot image lr maps
            with red color the pixel that favour the error
        """
        off = cm.copy()
        np.fill_diagonal(off, 0)
        pairs = [np.unravel_index(k, off.shape) for k in np.argsort(-off, axis=None)[:top]]
        coef = self.model.coef_
        side = cfg.IMAGE_SIZE
        fig, axes = plt.subplots(1, top, figsize=(3.6 * top, 3.8), squeeze=False)
        
        try:
            for ax, (a, b) in zip(axes[0], pairs):
                m = (coef[b] - coef[a]).reshape(side, side)
                v = float(np.abs(m).max()) or 1.0
                ax.imshow(m, cmap="seismic", vmin=-v, vmax=v)
                ax.set_title(f"vera {a} -> LR {b}  (n={off[a, b]})", fontsize=9)
                ax.axis("off")
            
            fig.suptitle("coef[predetta] - coef[vera]: rosso = pixel che favoriscono l'errore")
            
            if save_path is not None:
               save_fig(fig, 
                        cfg, 
                        save_path, 
                        pdf=pdf, 
                        show_plot=True, 
                        dpi=150, 
                        bbox_inches="tight")
        finally:
            plt.close(fig)
        return [(int(a), int(b), int(off[a, b])) for a, b in pairs]

    def plot_lr_vs_cnn_acc(self,cfg, y, p_lr, p_cnn, df_def, mc, acc_lr, acc_cnn, save_path, pdf):
        """
            this function plots deferral between LR and CNN and compare accuracy
        """
        K = cfg.NUM_CLASSES
        cls = np.arange(K)
        a_lr = [(p_lr[y == c] == c).mean() for c in cls]
        a_cnn = [(p_cnn[y == c] == c).mean() for c in cls]
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5))
        try:
            w = 0.4
            a1.bar(cls - w / 2, a_lr, w, label="LR")
            a1.bar(cls + w / 2, a_cnn, w, label="CNN")
            a1.set_ylim(max(0, min(a_lr + a_cnn) - 0.03), 1.0)
            a1.set_xticks(cls)
            a1.set_xlabel("classe")
            a1.set_ylabel("accuracy per classe (test)")
            a1.set_title("Dove la CNN guadagna")
            a1.legend()
            a1.grid(axis="y", alpha=0.3)

            a2.plot(df_def["frac_cnn"] * 100, df_def["accuracy"] * 100, "o-", ms=3, label="LR + CNN se LR incerta")
            a2.axhline(acc_lr * 100, ls=":", c="tab:blue", label=f"solo LR {acc_lr:.3f}")
            a2.axhline(acc_cnn * 100, ls="--", c="tab:orange", label=f"solo CNN {acc_cnn:.3f}")
            a2.scatter([mc["cnn_only"] / mc["n"] * 100], [(1 - mc["both_ko"] / mc["n"]) * 100],
                    marker="*", s=150, c="k", label="oracolo (limite non raggiungibile)")
            a2.set_xlabel("% immagini delegate alla CNN")
            a2.set_ylabel("accuracy complessiva (%)")
            a2.set_title("Curva di deferral")
            a2.grid(alpha=0.3)
            a2.legend(fontsize=8)
            fig.tight_layout()
            if save_path is not None:
                save_fig(fig, 
                         cfg, 
                         save_path, 
                         pdf=pdf, 
                         show_plot=True, 
                         dpi=150, 
                         bbox_inches="tight")
        finally:
            plt.close(fig)

        
    def plot_lr_vs_cnn_recall(self,cfg, df_recall, tau, save_path=None, pdf=None):
        """
            Left : recall per class of LR, combined system (LR if confidence >= tau, else CNN), CNN.
            Right: share of each class delegated to the CNN.
            df_recall: output of recall_table (columns class, n, recall_lr, recall_cnn,
                recall_combined, frac_to_cnn).

            How to read the output graph:
            Green bar next to the orange one in the difficult classes (5, 8, 2, 3, 9):
                The combination recovers almost all of the CNN's advantage.
    
                Green bar next to the blue one in a class with a low delegated share (right panel):
                LR fails with high confidence, and τ does not intercept it. This is the limitation worth noting.
    
                In the easy classes (0, 1),
                the three bars coincide, and the delegated share is low:
                these are the images that LR decides well on its own.

        """
        d = df_recall.sort_values("class")
        cls = d["class"].to_numpy()
        cols = [("recall_lr", "LR", "tab:blue"),
                ("recall_combined", f"LR + CNN (tau={tau:g})", "tab:green"),
                ("recall_cnn", "CNN", "tab:orange")]
        w = 0.27

        fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [2, 1]})
        try:
            for j, (col, label, color) in enumerate(cols):
                vals = d[col].to_numpy(dtype=float)
                a1.bar(cls + (j - 1) * w, vals, w, color=color,
                            label=f"{label} (macro {np.nanmean(vals):.3f})")

            low = float(np.nanmin(d[[c for c, _, _ in cols]].to_numpy(dtype=float)))
            a1.set_ylim(max(0.0, low - 0.03), 1.0)
            a1.set_xticks(cls)
            a1.set_xlabel("classe")
            a1.set_ylabel("recall (test)")
            a1.set_title("Recall per classe")
            a1.grid(axis="y", alpha=0.3)
            a1.legend(fontsize=8, loc="lower right")

            frac = d["frac_to_cnn"].to_numpy(dtype=float) * 100
            bars = a2.bar(cls, frac, color="0.55")
            for b, v in zip(bars, frac):
                a2.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}", ha="center", va="bottom", fontsize=7)
            a2.set_xticks(cls)
            a2.set_xlabel("classe")
            a2.set_ylabel("% immagini delegate alla CNN")
            a2.set_title("Quota delegata per classe")
            a2.grid(axis="y", alpha=0.3)

            fig.suptitle("LR contro CNN: dove la delega serve")
            fig.tight_layout()
            if save_path is not None:
                save_fig(fig, cfg, save_path, pdf=pdf, show_plot=True, dpi=150, bbox_inches="tight")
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




