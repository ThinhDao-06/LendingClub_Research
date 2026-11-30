from pathlib import Path
import json, time, warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score
from src.config import load_config, ROOT, project_path
from src.data import load_raw, read_header, prepare_dataset, select_features, make_parquet_safe
from src.splitting import temporal_split
from src.models.registry import build_models
from src.tuning import tune_model
from src.evaluation.metrics import choose_threshold, evaluate, bootstrap_auc_intervals
from src.reporting import save_json, plot_evaluation, save_permutation_importance, save_training_curves

warnings.filterwarnings("ignore", category=UserWarning)
# scikit-learn >= 1.8 cảnh báo tham số `penalty` của LogisticRegression; chỉ là cảnh báo tương lai, không ảnh hưởng kết quả.
warnings.filterwarnings("ignore", message=".*penalty.*deprecated.*", category=FutureWarning)

def main(config_path=None):
    cfg = load_config(config_path)
    start = time.time(); rs = cfg["project"]["random_state"]
    for p in ["data/interim", "data/processed", "experiments", "reports/figures", "reports/tables", "models/baseline", "models/tuned", "models/final", "logs"]:
        project_path(p).mkdir(parents=True, exist_ok=True)
    raw_path = project_path(cfg["data"]["raw_csv"])
    print(f"[01] Loading: {raw_path}")
    raw = load_raw(raw_path, cfg["project"].get("max_rows", 0))
    save_json({"raw_rows": len(raw), "raw_columns_in_file": len(read_header(raw_path)), "columns_loaded": list(raw.columns)}, project_path("experiments/01_raw_profile.json"))
    print(f"[02] Prepare labels and dates | rows={len(raw):,}")
    data = prepare_dataset(raw, cfg["project"].get("max_issue_year"))
    del raw
    make_parquet_safe(data).to_parquet(project_path("data/processed/02_model_ready.parquet"), index=False)
    quality = {"rows_after_filter": int(len(data)), "duplicate_rows_after_cleaning": int(data.duplicated().sum()), "target_distribution": {str(k): int(v) for k,v in data.loan_default.value_counts().sort_index().items()}, "missing_fraction": data.isna().mean().sort_values(ascending=False).to_dict()}
    save_json(quality, project_path("experiments/02_data_quality.json"))
    num_cols, cat_cols = select_features(data)
    features = num_cols + cat_cols
    print(f"[03] Features: {len(features)} ({len(num_cols)} numeric, {len(cat_cols)} categorical)")
    train, valid, test = temporal_split(data, "issue_date", cfg["training"]["validation_fraction"], cfg["training"]["test_fraction"], cfg["training"]["min_split_size"])
    split_meta = {k:{"rows":len(v),"start":str(v.issue_date.min()),"end":str(v.issue_date.max()),"default_rate":float(v.loan_default.mean())} for k,v in [("train",train),("validation",valid),("test",test)]}
    save_json(split_meta, project_path("experiments/03_temporal_split.json"))
    Xtr,ytr=train[features],train.loan_default; Xv,yv=valid[features],valid.loan_default; Xte,yte=test[features],test.loan_default
    pos_weight = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))   # xử lý mất cân bằng lớp cho XGBoost
    models = build_models(num_cols, cat_cols, cfg, pos_weight)
    baseline_metrics={}; fitted={}; val_probs={}
    print("[04] Fit baseline models")
    for name, pipe in models.items():
        t=time.time(); pipe.fit(Xtr,ytr); p=pipe.predict_proba(Xv)[:,1]
        threshold, score=choose_threshold(yv,p,cfg["project"].get("threshold_metric","f1"))
        baseline_metrics[name]={"validation_average_precision":float(average_precision_score(yv,p)),"validation_threshold_score":score,"threshold":threshold,"fit_seconds":round(time.time()-t,2)}
        fitted[name]=pipe; val_probs[name]=p
        joblib.dump(pipe, project_path(f"models/baseline/{name}_baseline.joblib"), compress=3)
        print(f"   {name}: AP={baseline_metrics[name]['validation_average_precision']:.4f} | {time.time()-t:.1f}s")
    save_json(baseline_metrics, project_path("experiments/04_baseline_validation.json"))
    tuned_metrics={}; tuned_models={}
    if cfg["project"].get("tuning", True):
        print("[05] Hyperparameter tuning using TimeSeriesSplit on TRAIN only")
        # cap tuning size to avoid excessive RAM/time; preserves temporal order.
        max_tune = 120000
        tune_df=train.iloc[-max_tune:] if len(train)>max_tune else train
        Xt,yt=tune_df[features],tune_df.loan_default
        for name, pipe in models.items():
            if name == "DeepNet" and not cfg["models"].get("tune_deep", False):
                continue          # học sâu chỉ huấn luyện một lần (đã có dừng sớm); bật tune_deep để tinh chỉnh
            try:
                tuned, meta=tune_model(name, clone(pipe), Xt, yt, cfg["project"].get("tuning_method", "optuna"), int(cfg["models"].get("tuning_iter",cfg["project"].get("tuning_trials",4))), int(cfg["project"].get("cv_splits",3)), rs)
                pv=tuned.predict_proba(Xv)[:,1]
                threshold,score=choose_threshold(yv,pv,cfg["project"].get("threshold_metric","f1"))
                meta.update({"validation_average_precision":float(average_precision_score(yv,pv)),"threshold":threshold,"validation_threshold_score":score})
                tuned_metrics[name]=meta; tuned_models[name]=tuned
                joblib.dump(tuned,project_path(f"models/tuned/{name}_tuned.joblib"),compress=3)
                print(f"   {name}: CV AP={meta['best_cv_average_precision']:.4f} | Val AP={meta['validation_average_precision']:.4f}")
            except Exception as e:
                tuned_metrics[name]={"error":repr(e)}; print(f"   {name} tuning skipped: {e}")
        save_json(tuned_metrics,project_path("experiments/05_tuning_results.json"))
    def _hist(pipe):
        return getattr(pipe.named_steps["model"], "history_", None) if pipe is not None else None
    curves = {}
    for nm in ("DeepNet", "ProposedMLP"):
        for tag, bucket in (("mặc định", fitted), ("sau tuning", tuned_models)):
            h = _hist(bucket.get(nm))
            if h: curves[f"{nm} ({tag})"] = h
    save_training_curves(curves, project_path("experiments/12_training_curves.json"), project_path("reports/figures/deep_training_curves.png"))
    candidates={**{f"{k}_baseline":v for k,v in fitted.items()},**{f"{k}_tuned":v for k,v in tuned_models.items()}}
    selection={}
    for key,model in candidates.items():
        p=model.predict_proba(Xv)[:,1]; threshold,score=choose_threshold(yv,p,cfg["project"].get("threshold_metric","f1"))
        selection[key]={"validation_average_precision":float(average_precision_score(yv,p)),"threshold":threshold,"validation_threshold_score":score}
    winner=max(selection,key=lambda k:selection[k]["validation_average_precision"])
    best=candidates[winner]; threshold=selection[winner]["threshold"]
    print(f"[06] Selected on VALIDATION by AP: {winner} (AP={selection[winner]['validation_average_precision']:.4f})")
    # Test is used once for final reporting after model/threshold selection.
    probs={}; test_metrics={}
    for key,model in candidates.items():
        p=model.predict_proba(Xte)[:,1]; probs[key]=p
        test_metrics[key]=evaluate(yte,p,selection[key]["threshold"])
    confidence_intervals = bootstrap_auc_intervals(yte, probs[winner], n_bootstrap=200, random_state=rs)
    save_json({"selected_model":winner,"selection_metric":"validation_average_precision","selection":selection,"test_metrics":test_metrics,"selected_model_test_bootstrap_ci":confidence_intervals,"split":split_meta},project_path("experiments/06_final_evaluation.json"))
    pred=(probs[winner]>=threshold).astype(int)
    error_frame = test[["issue_date"] + [c for c in ["grade", "term", "purpose", "home_ownership"] if c in test.columns]].copy()
    error_frame["y_true"] = yte.to_numpy(); error_frame["prob_default"] = probs[winner]; error_frame["prediction"] = pred; error_frame["error"] = (pred != yte.to_numpy()).astype(int)
    error_frame.to_csv(project_path("reports/tables/test_predictions_and_errors.csv"),index=False)
    for group_col in [c for c in ["grade", "term", "purpose", "home_ownership"] if c in error_frame.columns]:
        rows=[]
        for group_value, part in error_frame.groupby(group_col, dropna=False):
            tp=int(((part.y_true==1)&(part.prediction==1)).sum()); fp=int(((part.y_true==0)&(part.prediction==1)).sum()); fn=int(((part.y_true==1)&(part.prediction==0)).sum())
            rows.append({"group":str(group_value),"n":len(part),"default_rate":float(part.y_true.mean()),"error_rate":float(part.error.mean()),"precision":tp/(tp+fp) if tp+fp else 0.0,"recall":tp/(tp+fn) if tp+fn else 0.0})
        pd.DataFrame(rows).to_csv(project_path(f"reports/tables/error_analysis_by_{group_col}.csv"),index=False)
    pd.DataFrame([{"model":k,**{m:v for m,v in val.items() if isinstance(v,(int,float))},"test_pr_auc":test_metrics[k]["pr_auc_average_precision"],"test_roc_auc":test_metrics[k]["roc_auc"],"test_f1":test_metrics[k]["f1"],"test_brier":test_metrics[k]["brier_score"],"test_log_loss":test_metrics[k]["log_loss"]} for k,val in selection.items()]).sort_values("validation_average_precision",ascending=False).to_csv(project_path("reports/tables/model_comparison.csv"),index=False)
    plot_evaluation(yte,probs,{k:{"threshold":selection[k]["threshold"],"validation_average_precision":selection[k]["validation_average_precision"]} for k in probs},project_path("reports/figures"))
    save_permutation_importance(best,Xte,yte,project_path("reports/tables/permutation_importance.csv"))
    joblib.dump(best,project_path("models/final/best_model.joblib"),compress=3)
    save_json({"model_name":winner,"threshold":threshold,"features":features,"numeric_features":num_cols,"categorical_features":cat_cols,"target":"loan_default","target_mapping":{"Fully Paid":0,"Charged Off":1},"selection_metric":"validation_average_precision","trained_at":time.strftime("%Y-%m-%d %H:%M:%S"),"warning":"This artifact is valid only for the LendingClub data/schema used in this run."},project_path("models/final/model_metadata.json"))
    # A simple text summary for thesis/report writing.
    best_test=test_metrics[winner]
    summary=(f"LENDINGCLUB MODEL RUN\nSelected model: {winner}\nValidation AP: {selection[winner]['validation_average_precision']:.5f}\n"
             f"Test PR-AUC/AP: {best_test['pr_auc_average_precision']:.5f}\nTest ROC-AUC: {best_test['roc_auc']:.5f}\n"
             f"Test F1: {best_test['f1']:.5f}\nTest precision: {best_test['precision']:.5f}\nTest recall: {best_test['recall']:.5f}\n"
             f"Test Brier: {best_test['brier_score']:.5f}\nTest log-loss: {best_test['log_loss']:.5f}\nThreshold (chosen on validation): {threshold:.3f}\n"
             f"Rows: train={len(train)}, validation={len(valid)}, test={len(test)}\nElapsed seconds: {time.time()-start:.1f}\n")
    project_path("reports/model_run_summary.txt").write_text(summary,encoding="utf-8")
    print("[07] Completed. Outputs saved in experiments/, reports/, models/final/")
    print(summary)
    if cfg.get("analysis", {}).get("enabled", True):
        print("[08] Advanced analysis (calibration, ablation, WOE/IV, statistics, vintage, expected loss)")
        from src.run_analysis import main as run_analysis
        run_analysis(config_path)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="LendingClub model research pipeline")
    parser.add_argument("--config", default=None, help="Path to YAML config")
    args = parser.parse_args()
    main(args.config)
