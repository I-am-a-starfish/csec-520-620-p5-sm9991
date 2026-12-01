"""YOUR CODE GOES HERE: preprocessing and the three SVM tasks of Project 5.

Fill in the four functions marked TODO. Each returns a plain dictionary; src/p5.py
collects them into results/metrics.json (format: grading/P5_METRICS.md) and draws the
figures. Read the handout for the full task description.

Rules that the grader and rubric check:
  * Fit every preprocessing step on TRAINING data only: put the preprocessor and the
    SVM in one sklearn Pipeline, e.g. make_pipeline(make_preprocessor(), LinearSVC(...)).
  * Never tune on the testing set. Choose C, gamma and nu with cross-validation (or
    other training-only evidence); use the testing set only to report final numbers.
  * Compute every metric with the provided helpers in src/metrics.py.
  * Record training time with time.perf_counter() around the final .fit(...).

Useful imports (already available):
  from sklearn.pipeline import make_pipeline
  from sklearn.compose import ColumnTransformer, make_column_selector
  from sklearn.preprocessing import OneHotEncoder, StandardScaler
  from sklearn.svm import LinearSVC, SVC, OneClassSVM
  from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
"""
from __future__ import annotations

import time

import numpy as np  # noqa: F401
import pandas as pd  # noqa: F401

from .data import CATEGORICAL  # noqa: F401  ["proto", "service", "state"]
from .metrics import binary_metrics, per_category_detection  # noqa: F401

from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC, SVC, OneClassSVM
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score

def build_preprocessor(cfg: dict):
    """Return an UNFITTED transformer that turns the raw UNSW-NB15 columns into features.

    It must:
      * one-hot encode the CATEGORICAL columns, grouping values seen fewer than
        cfg["data"]["min_category_count"] times in the training data into one "other"
        column (hint: OneHotEncoder's min_frequency and handle_unknown options);
      * standardize all numeric columns (and may standardize the one-hot columns too);
      * keep feature names available, so Task 1 can report which features carry weight
        (a fitted ColumnTransformer has get_feature_names_out()).
    """

    cat_transformer = OneHotEncoder(
        min_frequency=cfg["data"]["min_category_count"],
        handle_unknown="infrequent_if_exist"
    )

    return ColumnTransformer(
        [
            ("cat", cat_transformer, CATEGORICAL),
            ("num", StandardScaler(), make_column_selector(dtype_include=np.number)),
        ]
    )


def task1_linear(X_train, y_train, X_test, y_test, cfg: dict, make_preprocessor) -> dict:
    """Task 1: linear SVM on the FULL training set.

    For every C in cfg["linear"]["C"], train make_pipeline(make_preprocessor(), LinearSVC(...))
    and record training and test metrics. Choose the best C using training-only evidence
    (for example 5-fold cross-validation F1), refit it, and report its weights.

    Return:
      {"C": chosen C,
       "precision", "recall", "f1", "fpr": test metrics at the chosen C,
       "train_seconds": seconds for the final fit at the chosen C,
       "sweep": [{"C": C, "train": binary_metrics(...), "test": binary_metrics(...),
                  "cv_f1": optional}, ...one per C...],
       "top_features": [{"feature": name, "weight": w}, ...the 10 largest |w|, largest first]}
    """
    sweep = []
    best_c = None
    best_cv = -np.inf

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=cfg["seed"],
    )

    for C in cfg["linear"]["C"]:
        pipe = make_pipeline(make_preprocessor(), LinearSVC(C=C, max_iter=cfg["linear"]["max_iter"]))

        cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1", n_jobs=cfg["n_jobs"]).mean()
        
        pipe.fit(X_train, y_train)
        
        train_pred = pipe.predict(X_train)
        test_pred = pipe.predict(X_test)
        
        sweep.append({
            "C": C,
            "train": binary_metrics(y_train, train_pred),
            "test": binary_metrics(y_test, test_pred),
            "cv_f1": cv_f1,
        })

        if cv_f1 > best_cv:
            best_cv = cv_f1
            best_c = C
    final_pipe = make_pipeline(make_preprocessor(), LinearSVC(C=best_c, max_iter=cfg["linear"]["max_iter"]))

    start = time.perf_counter()
    final_pipe.fit(X_train, y_train)
    train_seconds = time.perf_counter() - start

    test_pred = final_pipe.predict(X_test)

    metric = binary_metrics(y_test, test_pred)

    preprocessor = final_pipe.named_steps["columntransformer"]
    svm = final_pipe.named_steps["linearsvc"]

    feature_names = preprocessor.get_feature_names_out()
    weights = svm.coef_.ravel()

    top_idx = np.argsort(np.abs(weights))[::-1][:10]

    top_features = [
        {
            "feature": feature_names[i],
            "weight": float(weights[i]),
        }
        for i in top_idx
    ]

    return {
        "C": best_c,
        "precision": metric["precision"],
        "recall": metric["recall"],
        "f1": metric["f1"],
        "fpr": metric["fpr"],
        "train_seconds": train_seconds,
        "top_features": top_features,
        "sweep": sweep,
    }


def task2_rbf(X_sub, y_sub, X_test, y_test, cfg: dict, make_preprocessor) -> dict:
    """Task 2: RBF-kernel SVM on the 20,000-row training subsample.

    Grid-search SVC(kernel="rbf") over cfg["rbf"]["C"] x cfg["rbf"]["gamma"] with
    cfg["rbf"]["cv_folds"]-fold stratified CV, scoring "f1", with return_train_score=True
    and n_jobs=cfg["n_jobs"]. Refit the best setting on the whole subsample (time it) and
    evaluate on the testing set.

    Return:
      {"C": best C, "gamma": best gamma,
       "precision", "recall", "f1", "fpr": test metrics of the refit model,
       "n_support_vectors": total support vectors of the refit model,
       "train_seconds": seconds for the refit,
       "grid": [{"C": C, "gamma": g, "train_f1": mean train F1, "cv_f1": mean CV F1},
                ...all 16 settings...]}
    """

    pipe = make_pipeline(make_preprocessor(), SVC(kernel="rbf"))

    param_grid = {
        "svc__C": cfg["rbf"]["C"],
        "svc__gamma": cfg["rbf"]["gamma"],
    }

    cv = StratifiedKFold(n_splits=cfg["rbf"]["cv_folds"], shuffle=True, random_state=cfg["seed"])

    search = GridSearchCV(
        pipe,
        param_grid,
        cv=cv,
        scoring="f1",
        return_train_score=True,
        n_jobs=cfg["n_jobs"],
    )
    search.fit(X_sub, y_sub)

    grid = []

    for i in range(len(search.cv_results_["params"])):
        p = search.cv_results_["params"][i]
        grid.append(
            {
                "C": p["svc__C"],
                "gamma": p["svc__gamma"],
                "train_f1": search.cv_results_["mean_train_score"][i],
                "cv_f1": search.cv_results_["mean_test_score"][i],
            }
        )

    best_C = search.best_params_["svc__C"]
    best_gamma = search.best_params_["svc__gamma"]
    final_model = make_pipeline(
      make_preprocessor(),
      SVC(kernel="rbf", C=best_C, gamma=best_gamma),
    )

    start = time.perf_counter()
    final_model.fit(X_sub, y_sub)
    train_seconds = time.perf_counter() - start
    
    pred = final_model.predict(X_test)

    metrics = binary_metrics(y_test, pred)

    svc = final_model.named_steps["svc"] 

    return {
      "C": best_C,
      "gamma": best_gamma,
      "precision": metrics["precision"],
      "recall": metrics["recall"],
      "f1": metrics["f1"],
      "fpr": metrics["fpr"],
      "n_support_vectors": int(svc.n_support_.sum()),
      "train_seconds": train_seconds,
      "grid": grid,
    }


def task3_one_class(X_sub, y_sub, X_test, y_test, cat_test, cfg: dict, make_preprocessor) -> dict:
    """Task 3: one-class SVM trained on the NORMAL rows of the subsample only.

    For every nu in cfg["one_class"]["nu"], fit make_pipeline(make_preprocessor(),
    OneClassSVM(kernel="rbf", nu=nu)) on the rows with y_sub == 0. OneClassSVM.predict
    returns +1 for "inside" (normal) and -1 for "outside": convert -1 to 1 (attack) and
    +1 to 0 (normal) before computing metrics.

    Return:
      {"nu": cfg["one_class"]["chosen_nu"],
       "precision", "recall", "f1", "fpr": test metrics of the chosen run,
       "n_support_vectors": support vectors of the chosen run,
       "runs": [{"nu": nu, "detection_rate": recall on the testing set, "fpr": ...,
                 "per_category": per_category_detection(pred, cat_test)}, ...one per nu...]}
    """

    normal_mask = y_sub == 0
    runs = []

    chosen_metrics = None
    chosen_sv = None

    for nu in cfg["one_class"]["nu"]:
      pipe = make_pipeline(
        make_preprocessor(),
        OneClassSVM(kernel="rbf", nu=nu),
      )
      pipe.fit(X_sub.loc[normal_mask])
      raw_pred = pipe.predict(X_test)
      pred = np.where(raw_pred == -1, 1, 0)
      metrics = binary_metrics(y_test, pred)
      run = {
          "nu": nu,
          "detection_rate": metrics["recall"],
          "fpr": metrics["fpr"],
          "per_category": per_category_detection(pred, cat_test),
      }

      runs.append(run)

      if nu == cfg["one_class"]["chosen_nu"]:
        chosen_metrics = metrics

        ocsvm = pipe.named_steps["oneclasssvm"]
        chosen_sv = int(len(ocsvm.support_))

    return {
        "nu": cfg["one_class"]["chosen_nu"],
        "precision": chosen_metrics["precision"],
        "recall": chosen_metrics["recall"],
        "f1": chosen_metrics["f1"],
        "fpr": chosen_metrics["fpr"],
        "n_support_vectors": chosen_sv,
        "runs": runs,
    }
