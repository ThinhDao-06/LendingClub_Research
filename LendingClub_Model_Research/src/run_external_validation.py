"""Kiểm chứng mô hình cuối cùng trên dữ liệu ngoài: python -m src.run_external_validation [--config configs/external.yaml] [--name TÊN]

Mô hình KHÔNG được huấn luyện lại. Kết quả: experiments/13_external_validation.json và reports/tables/external_<tên>_*.csv.
"""
import argparse
import traceback
import warnings
from pathlib import Path
import joblib
import pandas as pd
import yaml
from src.config import load_config, project_path
from src.data import select_features
from src.reporting import save_json
from src.splitting import temporal_split
from src.inference import load_final_model
from src.external import load_external, validate_external

warnings.filterwarnings("ignore")


def main(external_config=None, only=None, config_path=None):
    cfg = load_config(config_path)
    path = Path(external_config) if external_config else project_path("configs/external.yaml")
    entries = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("datasets", [])
    model, meta = load_final_model()
    cal_path = project_path("models/final/calibrator.joblib")
    calibrator = joblib.load(cal_path) if cal_path.exists() else None
    train = None
    data_path = project_path("data/processed/02_model_ready.parquet")
    if data_path.exists():
        tcfg = cfg["training"]
        train = temporal_split(pd.read_parquet(data_path), "issue_date", tcfg["validation_fraction"], tcfg["test_fraction"], tcfg["min_split_size"])[0]
    internal = None
    ev = project_path("experiments/06_final_evaluation.json")
    if ev.exists():
        import json
        j = json.loads(ev.read_text(encoding="utf-8")); internal = j["test_metrics"][j["selected_model"]]
    no_pricing = joblib.load(project_path("models/final/no_pricing_model.joblib")) if project_path("models/final/no_pricing_model.joblib").exists() else None
    results = {}
    for e in entries:
        name = e.get("name", "external")
        if only and name != only:
            continue
        if not e.get("enabled", True):
            continue
        if not Path(project_path(e["path"])).exists():
            print(f"   [bỏ qua] {name}: chưa có file {e['path']}"); continue
        e = {**e, "path": str(project_path(e["path"]))}
        try:
            ext = load_external(e)
            res, tables = validate_external(ext, model, meta["features"], meta["categorical_features"], meta["threshold"], calibrator, train, meta["numeric_features"], internal)
            res["model"] = meta["model_name"]; res["description"] = e.get("description", ""); res["kind"] = e.get("kind", "")
            if no_pricing is not None:
                r2, _ = validate_external(ext, no_pricing["model"], no_pricing["features"], no_pricing["categorical_features"], no_pricing["threshold"], None)
                res["no_pricing_model"] = {"feature_coverage": r2["feature_coverage"], "metrics": r2["metrics"]}
            results[name] = res
            for tname, t in tables.items():
                if len(t):
                    t.to_csv(project_path(f"reports/tables/external_{name}_{tname}.csv"), index=False)
            m = res["metrics"]; print(f"   [ok] {name}: {res['rows']:,} dòng, ROC-AUC={m['roc_auc']:.4f}, PR-AUC={m['pr_auc_average_precision']:.4f}, độ phủ feature={res['feature_coverage']:.0%}")
        except Exception as ex:
            results[name] = {"error": repr(ex)}; print(f"   [lỗi] {name}: {ex}"); traceback.print_exc()
    save_json(results, project_path("experiments/13_external_validation.json"))
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Kiểm chứng ngoài")
    ap.add_argument("--config", default=None, help="YAML danh sách dữ liệu ngoài"); ap.add_argument("--name", default=None)
    a = ap.parse_args(); main(a.config, a.name)
