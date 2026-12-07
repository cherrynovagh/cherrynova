#!/usr/bin/env python3
"""
Step 5: Predicting injury in rideshare crashes with logistic regression and random forest.

Question
    How well can the crash variables predict whether a rideshare crash results in
    injury, and does the fatigue-risk variable improve the prediction?

Models
    Logistic regression (LR): the simpler, linear baseline (class-weighted, L2 penalty).
    Random forest (RF): an ensemble of 300 decision trees, each grown on a bootstrap
    sample, that can capture interactions between variables (class-weighted).
    Class weights give the smaller injury class (28%) the same total weight as the
    no-injury class, so the models do not simply predict "no injury" for every crash.

Variables
    The RQ1 variables of model.py (fatigue_risk + the 20 control variables), plus
    pedestrian_struck, which cannot be estimated in the logit model but can be used
    for prediction. All variables are built by load_data() in model.py.

Evaluation design (repeated stratified 5-fold cross-validation)
    - The 249 rideshare crashes are split into 5 equal folds, keeping the 28% injury
      share in each fold. Each fold is used once as the test set.
    - The training set is the other 4 folds of rideshare crashes PLUS the 548
      non-rideshare keyword-matched crashes, which have the same crash variables.
      The test set always contains rideshare crashes only, and no test crash is
      ever used for training.
    - Tuning: inside each training set, a 3-fold grid search chooses
      LR penalty C in {0.1, 1, 10} and RF minimum leaf size in {1, 5, 10}, by AUC.
    - The whole procedure is repeated 10 times with different random splits
      (seeds 0-9). Each repeat gives one prediction for every rideshare crash.
      Results are reported as the mean and the 2.5th-97.5th percentile range
      across the 10 repeats.

Metrics (computed on the 249 rideshare crashes, threshold 0.5)
    AUC        area under the ROC curve: chance that a random injury crash gets a
               higher predicted risk than a random no-injury crash (0.5 = guessing)
    accuracy   share of crashes classified correctly
    macro F1   average of the F1 scores of the injury and no-injury classes
    recall     share of injury crashes correctly predicted as injury

Ablation studies (same design, one change at a time)
    full                     all variables, training on rideshare + other crashes
    without fatigue          fatigue_risk removed
    rideshare-only training  the 548 non-rideshare crashes removed from training

Inputs and usage (same inputs as model.py)
    python3 ml_models.py care.xlsx rows.json model_codes.jsonl output_folder

Output (in output_folder)
    ml_results.csv     mean and 95% range of each metric for each model and setting
    ml_runs.csv        the metric values of every repeat
    ml_tuning.csv      how often each tuning value was chosen

Requirements
    Python 3 with pandas, numpy, openpyxl, statsmodels and scikit-learn; model.py in the same folder
"""
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from model import CONTROLS, load_data

FEATURES = ["fatigue_risk"] + CONTROLS + ["pedestrian_struck"]
N_REPEATS = 10
N_FOLDS = 5

MODELS = {
    "Logistic regression": (
        LogisticRegression(class_weight="balanced", max_iter=5000),
        {"C": [0.1, 1, 10]},
    ),
    "Random forest": (
        RandomForestClassifier(n_estimators=300, max_features="sqrt", class_weight="balanced", n_jobs=-1),
        {"min_samples_leaf": [1, 5, 10]},
    ),
}

SETTINGS = {
    "full": {"features": FEATURES, "add_other_crashes": True},
    "without fatigue": {"features": [f for f in FEATURES if f != "fatigue_risk"], "add_other_crashes": True},
    "rideshare-only training": {"features": FEATURES, "add_other_crashes": False},
}


def cross_validate(rideshare, others, features, model, grid, add_other_crashes, seed):
    """One repeat of 5-fold cross-validation over the rideshare crashes.
    Returns a predicted injury probability for every rideshare crash and the tuning choices."""
    y = rideshare["injury"].values
    probability = np.zeros(len(rideshare))
    chosen = []
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    for train_idx, test_idx in folds.split(rideshare, y):
        train = rideshare.iloc[train_idx]
        if add_other_crashes:
            train = pd.concat([train, others])
        model.set_params(random_state=seed)
        search = GridSearchCV(model, grid, scoring="roc_auc",
                              cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=seed))
        search.fit(train[features].values, train["injury"].values)
        probability[test_idx] = search.predict_proba(rideshare.iloc[test_idx][features].values)[:, 1]
        chosen.append(list(search.best_params_.values())[0])
    return probability, chosen


def metrics(y, probability):
    predicted = (probability >= 0.5).astype(int)
    return {
        "AUC": roc_auc_score(y, probability),
        "accuracy": accuracy_score(y, predicted),
        "macro_F1": f1_score(y, predicted, average="macro"),
        "injury_recall": recall_score(y, predicted),
    }


def main():
    if len(sys.argv) != 5:
        sys.exit("Usage: python3 ml_models.py care.xlsx rows.json model_codes.jsonl output_folder")
    care_path, rows_path, codes_path, out_folder = sys.argv[1:5]
    os.makedirs(out_folder, exist_ok=True)

    X = load_data(care_path, rows_path, codes_path)
    rideshare = X[X["rideshare"] == 1].reset_index(drop=True)   # 249 crashes: training and testing
    others = X[X["rideshare"] == 0].reset_index(drop=True)      # 548 crashes: training only
    print(f"Rideshare crashes: {len(rideshare)} ({rideshare['injury'].sum()} injury); "
          f"other crashes used for training: {len(others)}")

    runs, tuning = [], []
    for setting, spec in SETTINGS.items():
        for model_name, (model, grid) in MODELS.items():
            for seed in range(N_REPEATS):
                probability, chosen = cross_validate(rideshare, others, spec["features"], model, grid,
                                                     spec["add_other_crashes"], seed)
                runs.append({"setting": setting, "model": model_name, "repeat": seed,
                             **metrics(rideshare["injury"].values, probability)})
                tuning += [{"setting": setting, "model": model_name, "value": c} for c in chosen]
            print(f"  finished: {setting:24s} {model_name}")

    runs = pd.DataFrame(runs)
    summary = []
    for (setting, model_name), group in runs.groupby(["setting", "model"], sort=False):
        row = {"setting": setting, "model": model_name}
        for m in ["AUC", "accuracy", "macro_F1", "injury_recall"]:
            row[m] = group[m].mean()
            row[m + "_low"] = group[m].quantile(0.025)
            row[m + "_high"] = group[m].quantile(0.975)
        summary.append(row)
    summary = pd.DataFrame(summary)
    tuning = (pd.DataFrame(tuning).groupby(["setting", "model", "value"]).size()
              .rename("times_chosen").reset_index())

    runs.round(4).to_csv(os.path.join(out_folder, "ml_runs.csv"), index=False)
    summary.round(4).to_csv(os.path.join(out_folder, "ml_results.csv"), index=False)
    tuning.to_csv(os.path.join(out_folder, "ml_tuning.csv"), index=False)

    print("\nMean (2.5th-97.5th percentile) over", N_REPEATS, "repeats:")
    for _, r in summary.iterrows():
        print(f"  {r['setting']:24s} {r['model']:20s} "
              + "  ".join(f"{m} {r[m]:.3f} ({r[m + '_low']:.3f}-{r[m + '_high']:.3f})"
                          for m in ["AUC", "macro_F1", "injury_recall"]))
    print("\nTuning values chosen (out of", N_REPEATS * N_FOLDS, "folds):")
    print(tuning.to_string(index=False))


if __name__ == "__main__":
    main()
