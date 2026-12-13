"""Leakage-aware three-class attack classification on cybersecurity_attacks.csv.

Usage: python train_models.py <path-to-csv> <results-dir>
Produces JSON/CSV results used for the paper's tables and figures.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
CLASSES = ["DDoS", "Intrusion", "Malware"]

RESTRICTED_NUM = ["Source Port", "Destination Port", "Packet Length",
                  "hour", "dayofweek", "month", "year"]
RESTRICTED_CAT = ["Protocol", "Packet Type", "Traffic Type"]
EXTRA_NUM = ["Anomaly Scores", "malware_ioc", "has_alert", "has_firewall_log",
             "has_ids_alert", "has_proxy"]
EXTRA_CAT = ["Attack Signature", "Action Taken", "Severity Level",
             "Network Segment", "Log Source", "browser"]


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    ts = pd.to_datetime(out["Timestamp"])
    out["hour"] = ts.dt.hour
    out["dayofweek"] = ts.dt.dayofweek
    out["month"] = ts.dt.month
    out["year"] = ts.dt.year
    out["malware_ioc"] = out["Malware Indicators"].notna().astype(int)
    out["has_alert"] = out["Alerts/Warnings"].notna().astype(int)
    out["has_firewall_log"] = out["Firewall Logs"].notna().astype(int)
    out["has_ids_alert"] = out["IDS/IPS Alerts"].notna().astype(int)
    out["has_proxy"] = out["Proxy Information"].notna().astype(int)
    out["browser"] = out["Device Information"].str.extract(r"^(\w+)", expand=False).fillna("Other")
    return out


def make_pre(num, cat, scale):
    num_step = StandardScaler() if scale else "passthrough"
    return ColumnTransformer([
        ("num", num_step, num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
    ])


def model_grid():
    return {
        "Majority baseline": (DummyClassifier(strategy="most_frequent"), {}, False),
        "Logistic Regression": (LogisticRegression(max_iter=2000), {"clf__C": [0.1, 1.0, 10.0]}, True),
        "Random Forest": (RandomForestClassifier(random_state=SEED, n_jobs=2),
                          {"clf__n_estimators": [200], "clf__max_depth": [10, None],
                           "clf__min_samples_leaf": [1, 5]}, False),
        "Gradient Boosting": (HistGradientBoostingClassifier(random_state=SEED),
                              {"clf__learning_rate": [0.05, 0.1], "clf__max_depth": [3, None]}, False),
        "MLP (neural net)": (MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300,
                                           early_stopping=True, random_state=SEED),
                             {"clf__alpha": [1e-4, 1e-2]}, True),
    }


def bootstrap_ci(y_true, y_pred, n=1000):
    rng = np.random.default_rng(SEED)
    idx = np.arange(len(y_true))
    scores = []
    for _ in range(n):
        s = rng.choice(idx, size=len(idx), replace=True)
        scores.append(f1_score(y_true[s], y_pred[s], average="macro"))
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def main(csv_path, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(csv_path)
    df = engineer(raw)
    y = df["Attack Type"].to_numpy()

    # 70 / 15 / 15 stratified split; preprocessing is fitted on training data only.
    X_tmp, X_test, y_tmp, y_test = train_test_split(df, y, test_size=0.15, stratify=y, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=0.15 / 0.85,
                                                      stratify=y_tmp, random_state=SEED)
    split = {"train": len(y_train), "validation": len(y_val), "test": len(y_test)}

    feature_sets = {
        "Restricted": (RESTRICTED_NUM, RESTRICTED_CAT),
        "Expanded": (RESTRICTED_NUM + EXTRA_NUM, RESTRICTED_CAT + EXTRA_CAT),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results, best_params, fitted = [], {}, {}
    for fs_name, (num, cat) in feature_sets.items():
        for m_name, (clf, grid, scale) in model_grid().items():
            pipe = Pipeline([("pre", make_pre(num, cat, scale)), ("clf", clf)])
            t0 = time.perf_counter()
            if grid:
                search = GridSearchCV(pipe, grid, scoring="f1_macro", cv=cv, n_jobs=1)
                search.fit(X_train, y_train)
                model = search.best_estimator_
                best_params[f"{fs_name}|{m_name}"] = search.best_params_
                cv_f1 = float(search.best_score_)
            else:
                model = pipe.fit(X_train, y_train)
                cv_f1 = float("nan")
            train_s = time.perf_counter() - t0
            val_f1 = f1_score(y_val, model.predict(X_val), average="macro")
            t1 = time.perf_counter()
            pred = model.predict(X_test)
            infer_ms = (time.perf_counter() - t1) / len(X_test) * 1000
            lo, hi = bootstrap_ci(y_test, pred)
            results.append({
                "feature_set": fs_name, "model": m_name,
                "cv_macro_f1": cv_f1, "val_macro_f1": float(val_f1),
                "test_accuracy": float(accuracy_score(y_test, pred)),
                "test_macro_f1": float(f1_score(y_test, pred, average="macro")),
                "ci_low": lo, "ci_high": hi,
                "train_seconds": train_s, "infer_ms_per_record": infer_ms,
            })
            fitted[(fs_name, m_name)] = (model, pred)
            print(fs_name, m_name, results[-1]["test_macro_f1"], flush=True)

    res = pd.DataFrame(results)
    res.to_csv(out / "model_results.csv", index=False)

    # Best non-baseline model by validation macro-F1 (never chosen on the test set).
    cand = res[res["model"] != "Majority baseline"]
    best = cand.loc[cand["val_macro_f1"].idxmax()]
    best_model, best_pred = fitted[(best["feature_set"], best["model"])]
    rep = classification_report(y_test, best_pred, labels=CLASSES, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, best_pred, labels=CLASSES)
    n_correct = int((best_pred == y_test).sum())
    binom = stats.binomtest(n_correct, len(y_test), p=1 / 3, alternative="greater")

    # Label-permutation test: does the best pipeline beat models trained on shuffled labels?
    rng = np.random.default_rng(SEED)
    perm_scores = []
    from sklearn.base import clone
    for _ in range(20):
        m = clone(best_model).fit(X_train, rng.permutation(y_train))
        perm_scores.append(f1_score(y_test, m.predict(X_test), average="macro"))
    perm_p = (1 + sum(s >= best["test_macro_f1"] for s in perm_scores)) / (1 + len(perm_scores))

    # Univariate association of each candidate feature with the label (training data only).
    assoc = []
    for col in RESTRICTED_CAT + EXTRA_CAT + ["malware_ioc", "has_alert", "has_firewall_log",
                                             "has_ids_alert", "has_proxy"]:
        tab = pd.crosstab(X_train[col], y_train)
        chi2, p, dof, _ = stats.chi2_contingency(tab)
        n = tab.to_numpy().sum()
        v = np.sqrt(chi2 / (n * (min(tab.shape) - 1)))
        assoc.append({"feature": col, "test": "Chi-square", "statistic": chi2, "p_value": p, "effect": v})
    for col in ["Source Port", "Destination Port", "Packet Length", "Anomaly Scores", "hour"]:
        groups = [X_train.loc[y_train == c, col] for c in CLASSES]
        h, p = stats.kruskal(*groups)
        eps2 = (h - len(CLASSES) + 1) / (len(y_train) - len(CLASSES))
        assoc.append({"feature": col, "test": "Kruskal-Wallis", "statistic": h, "p_value": p, "effect": max(eps2, 0.0)})
    pd.DataFrame(assoc).to_csv(out / "association_tests.csv", index=False)

    # Feature selection (RQ4): mutual information computed on training data only.
    num, cat = feature_sets["Expanded"]
    pre = make_pre(num, cat, False).fit(X_train)
    Xtr = pre.transform(X_train)
    Xte = pre.transform(X_test)
    names = list(pre.get_feature_names_out())
    disc = [not n.startswith("num__") or n.split("__")[1] in
            ("malware_ioc", "has_alert", "has_firewall_log", "has_ids_alert", "has_proxy") for n in names]
    mi = mutual_info_classif(Xtr, y_train, discrete_features=np.array(disc), random_state=SEED)
    order = np.argsort(mi)[::-1]
    fs_curve = []
    for k in [2, 5, 10, 15, 20, 30, len(names)]:
        cols = order[:k]
        m = HistGradientBoostingClassifier(random_state=SEED).fit(Xtr[:, cols], y_train)
        fs_curve.append({"k": int(k), "test_macro_f1": float(f1_score(y_test, m.predict(Xte[:, cols]), average="macro"))})
    pd.DataFrame({"feature": names, "mutual_info": mi}).sort_values("mutual_info", ascending=False) \
        .to_csv(out / "mutual_information.csv", index=False)

    # SHAP explanation on held-out records for the gradient-boosting model (expanded set).
    import shap
    gb = HistGradientBoostingClassifier(random_state=SEED).fit(Xtr, y_train)
    sample = Xte[np.random.default_rng(SEED).choice(len(Xte), 500, replace=False)]
    sv = shap.TreeExplainer(gb).shap_values(sample)
    sv = np.array(sv)
    if sv.ndim == 3 and sv.shape[0] == len(sample):
        mean_abs = np.abs(sv).mean(axis=(0, 2))
    else:
        mean_abs = np.abs(sv).mean(axis=(0, 1))
    shap_df = pd.DataFrame({"feature": names, "mean_abs_shap": mean_abs}).sort_values("mean_abs_shap", ascending=False)
    shap_df.to_csv(out / "shap_importance.csv", index=False)

    summary = {
        "split": split, "class_counts": raw["Attack Type"].value_counts().to_dict(),
        "missing": raw.isna().sum()[lambda s: s > 0].to_dict(),
        "best": best.to_dict(), "classification_report": rep,
        "confusion_matrix": cm.tolist(), "labels": CLASSES,
        "binomial_test": {"correct": n_correct, "n": len(y_test), "p_value": float(binom.pvalue)},
        "permutation_test": {"scores": [float(s) for s in perm_scores], "p_value": float(perm_p)},
        "feature_selection_curve": fs_curve, "best_params": {k: {kk: str(vv) for kk, vv in v.items()}
                                                              for k, v in best_params.items()},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({k: summary[k] for k in ("best", "binomial_test", "permutation_test",
                                              "feature_selection_curve")}, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
