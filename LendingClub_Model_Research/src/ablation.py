"""Thí nghiệm ablation: mô hình còn tốt không nếu bỏ các biến phản ánh quyết định định giá của LendingClub?"""
import numpy as np
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score
from src.features import make_preprocessor
from src.evaluation.metrics import choose_threshold

PRICING = ["int_rate", "grade", "sub_grade"]


def feature_sets(numeric, categorical):
    no_pricing = ([c for c in numeric if c not in PRICING], [c for c in categorical if c not in PRICING])
    only_pricing = ([c for c in numeric if c in PRICING], [c for c in categorical if c in PRICING])
    sets = {"full": (numeric, categorical), "no_pricing_features": no_pricing}
    if only_pricing[0] or only_pricing[1]:
        sets["pricing_features_only"] = only_pricing
    return sets


def run_feature_ablation(best_pipeline, train, valid, test, numeric, categorical, target="loan_default", metric="f1", save_no_pricing_to=None):
    rows = []
    for name, (num, cat) in feature_sets(numeric, categorical).items():
        cols = num + cat
        if not cols:
            continue
        model = clone(best_pipeline)
        model.set_params(preprocess=make_preprocessor(num, cat))
        model.fit(train[cols], train[target])
        pv = model.predict_proba(valid[cols])[:, 1]
        pt = model.predict_proba(test[cols])[:, 1]
        thr, _ = choose_threshold(valid[target], pv, metric)
        if name == "no_pricing_features" and save_no_pricing_to:
            import joblib
            joblib.dump({"model": model, "features": cols, "numeric_features": num, "categorical_features": cat, "threshold": thr}, save_no_pricing_to, compress=3)
        rows.append({
            "feature_set": name, "n_features": len(cols), "threshold": thr,
            "validation_average_precision": float(average_precision_score(valid[target], pv)),
            "validation_roc_auc": float(roc_auc_score(valid[target], pv)),
            "test_average_precision": float(average_precision_score(test[target], pt)),
            "test_roc_auc": float(roc_auc_score(test[target], pt)),
        })
    base = next((r for r in rows if r["feature_set"] == "full"), None)
    if base:
        for r in rows:
            r["delta_test_roc_auc_vs_full"] = r["test_roc_auc"] - base["test_roc_auc"]
            r["delta_test_ap_vs_full"] = r["test_average_precision"] - base["test_average_precision"]
    return rows
