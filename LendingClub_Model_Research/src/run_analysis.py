"""Phân tích nâng cao trên model cuối cùng. Chạy tự động sau run_pipeline, hoặc riêng: python -m src.run_analysis

Mỗi bước độc lập: một bước lỗi không làm hỏng các bước còn lại (trạng thái ghi ở experiments/07_analysis_status.json).
"""
import traceback
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.config import load_config, project_path
from src.data import select_features
from src.splitting import temporal_split
from src.reporting import save_json
from src.calibration import ProbabilityCalibrator, expected_calibration_error
from src.ablation import run_feature_ablation
from src.credit_risk import (WoeBinner, build_scorecard, vintage_by_quarter, vintage_curves,
                             estimate_lgd, expected_loss_table, approval_strategy)
from src.evaluation.metrics import metrics_by_period
from src.eda import dti_default_table, grade_dti_matrix, experience_dti_matrix, correlations
from src.scenarios import evaluate_scenarios, dti_sweep, DEFAULT_SCENARIOS
from src.baselines import run_baseline_ladder
from src.dti_policy import dti_stress_test, dti_cutoff_policy
from src.inference import load_final_model
from sklearn.metrics import brier_score_loss, log_loss

warnings.filterwarnings("ignore")
TARGET = "loan_default"


def _profile(train, numeric, categorical):
    prof = {"numeric": {}, "categorical": {}}
    for c in numeric:
        s = pd.to_numeric(train[c], errors="coerce").dropna()
        if len(s):
            q = s.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).to_dict()
            prof["numeric"][c] = {"min": float(s.min()), "p05": float(q[0.05]), "p25": float(q[0.25]), "median": float(q[0.5]),
                                  "p75": float(q[0.75]), "p95": float(q[0.95]), "max": float(s.max())}
    for c in categorical:
        vc = train[c].dropna().astype(str).value_counts()
        if len(vc):
            prof["categorical"][c] = {"mode": str(vc.index[0]), "values": [str(v) for v in vc.index[:20]]}
    return prof


def main(config_path=None):
    cfg = load_config(config_path); acfg = cfg.get("analysis", {})
    data_path = project_path("data/processed/02_model_ready.parquet")
    if not data_path.exists():
        raise FileNotFoundError("Chưa có dữ liệu đã xử lý. Hãy chạy: python -m src.run_pipeline")
    data = pd.read_parquet(data_path)
    model, meta = load_final_model()
    features, num_cols, cat_cols = meta["features"], meta["numeric_features"], meta["categorical_features"]
    tr, va, te = temporal_split(data, "issue_date", cfg["training"]["validation_fraction"], cfg["training"]["test_fraction"], cfg["training"]["min_split_size"])
    for d in (tr, va, te):
        d.drop(columns=[c for c in ("index",) if c in d.columns], inplace=True)
    for p in ("reports/figures", "reports/tables", "models/final"):
        project_path(p).mkdir(parents=True, exist_ok=True)
    status, ctx = {}, {}

    def step(name):
        def deco(fn):
            try:
                fn(); status[name] = "ok"; print(f"   [ok] {name}")
            except Exception as e:
                status[name] = f"lỗi: {e!r}"; print(f"   [lỗi] {name}: {e}"); traceback.print_exc()
            return fn
        return deco

    @step("feature_profile")
    def _():
        by_grade = {}
        if "grade" in tr.columns:
            for g, part in tr.groupby("grade"):
                d = {"share": len(part) / len(tr), "default_rate": float(part[TARGET].mean())}
                for k in ("int_rate", "fico_mid"):
                    if k in part.columns and pd.notna(pd.to_numeric(part[k], errors="coerce").median()):
                        d[k] = float(pd.to_numeric(part[k], errors="coerce").median())
                by_grade[str(g)] = d
        ctx["profile_json"] = {"features": features, "profile": _profile(tr, num_cols, cat_cols), "by_grade": by_grade,
                               "train_rows": len(tr), "train_default_rate": float(tr[TARGET].mean())}
        save_json(ctx["profile_json"], project_path("models/final/feature_profile.json"))

    @step("calibration")
    def _():
        pv, pt = model.predict_proba(va[features])[:, 1], model.predict_proba(te[features])[:, 1]
        y = te[TARGET]; primary = acfg.get("calibration_method", "sigmoid")

        def report(p):
            return {"brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7))),
                    "ece": expected_calibration_error(y, p), "mean_predicted": float(p.mean())}

        fitted = {m: ProbabilityCalibrator(m).fit(pv, va[TARGET]) for m in ("sigmoid", "isotonic")}
        cal = fitted[primary]; ct = cal.predict(pt)
        joblib.dump(cal, project_path("models/final/calibrator.joblib"), compress=3)
        save_json({"method": primary, "fit_on": "validation", "test_before": report(pt), "test_after": report(ct),
                   "alternatives_test_after": {m: report(c.predict(pt)) for m, c in fitted.items()},
                   "distinct_pd_values_test": {m: int(len(np.unique(np.round(c.predict(pt), 6)))) for m, c in fitted.items()},
                   "note": "sigmoid cho PD liên tục theo từng hồ sơ; isotonic dạng bậc thang nên nhiều hồ sơ cùng một PD.",
                   "observed_default_rate_test": float(y.mean())}, project_path("experiments/07_calibration.json"))
        ctx["pd_test"] = ct; ctx["cal"] = cal
        fig, ax = plt.subplots(figsize=(6, 6))
        for lab, p in (("Trước hiệu chỉnh", pt), (f"Sau hiệu chỉnh ({primary})", ct)):
            b = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False)
            g = pd.DataFrame({"p": p, "y": y.to_numpy(), "b": b}).groupby("b").mean()
            ax.plot(g["p"], g["y"], marker="o", label=lab)
        ax.plot([0, 1], [0, 1], "k--", lw=1); ax.set_xlabel("PD dự đoán"); ax.set_ylabel("Tỷ lệ vỡ nợ thực tế"); ax.legend(); ax.set_title("Calibration trên Test")
        fig.tight_layout(); fig.savefig(project_path("reports/figures/calibration_before_after.png"), dpi=150); plt.close(fig)

    @step("feature_ablation")
    def _():
        rows = run_feature_ablation(model, tr, va, te, num_cols, cat_cols, TARGET, cfg["project"].get("threshold_metric", "f1"),
                                    save_no_pricing_to=project_path("models/final/no_pricing_model.joblib"))
        pd.DataFrame(rows).to_csv(project_path("reports/tables/feature_ablation.csv"), index=False)
        save_json(rows, project_path("experiments/08_feature_ablation.json"))

    @step("woe_iv_scorecard")
    def _():
        binner = WoeBinner(num_cols, cat_cols, n_bins=int(acfg.get("woe_bins", 8))).fit(tr[features], tr[TARGET])
        binner.table_.to_csv(project_path("reports/tables/woe_iv_bins.csv"), index=False)
        binner.iv_summary().to_csv(project_path("reports/tables/iv_summary.csv"), index=False)
        sc = acfg.get("scorecard", {})
        card, m, scores = build_scorecard(binner, tr[features], tr[TARGET], te[features], te[TARGET],
                                          acfg.get("scorecard_min_iv", 0.02), int(acfg.get("scorecard_max_variables", 15)),
                                          base_score=sc.get("base_score", 600), base_odds=sc.get("base_odds", 50), pdo=sc.get("pdo", 20))
        card.to_csv(project_path("reports/tables/scorecard_points.csv"), index=False)
        pd.DataFrame({"score": scores, "loan_default": te[TARGET].to_numpy()}).to_csv(project_path("reports/tables/scorecard_test_scores.csv"), index=False)
        save_json(m, project_path("experiments/09_scorecard.json"))

    @step("statistical_inference")
    def _():
        from src.statistics_tests import logit_inference, univariate_tests
        coef, vif, summ = logit_inference(tr, [c for c in num_cols if c in tr.columns], TARGET, int(acfg.get("stats_max_rows", 150000)), cfg["project"]["random_state"])
        coef.to_csv(project_path("reports/tables/logit_coefficients.csv"), index=False)
        vif.to_csv(project_path("reports/tables/vif.csv"), index=False)
        uni = univariate_tests(tr, num_cols, cat_cols, TARGET)
        uni.to_csv(project_path("reports/tables/univariate_tests.csv"), index=False)
        save_json(summ, project_path("experiments/10_statistical_inference.json"))

    @step("vintage")
    def _():
        vintage_by_quarter(data).to_csv(project_path("reports/tables/vintage_by_quarter.csv"), index=False)
        curves = vintage_curves(data)
        if len(curves):
            curves.to_csv(project_path("reports/tables/vintage_curves.csv"), index=False)

    @step("expected_loss")
    def _():
        if "pd_test" not in ctx:
            raise RuntimeError("Cần bước calibration thành công trước.")
        lgd, how = estimate_lgd(tr, TARGET, acfg.get("lgd_fallback", 0.85))
        table, total = expected_loss_table(te, ctx["pd_test"], lgd, "grade", TARGET)
        table.to_csv(project_path("reports/tables/expected_loss_by_grade.csv"), index=False)
        save_json({"lgd": lgd, "lgd_method": how, "ead_assumption": "EAD = loan_amnt tại thời điểm cấp (bảo thủ)",
                   "pd_source": "xác suất đã hiệu chỉnh của model cuối cùng trên Test", "basel": "IRB other retail, độ tin cậy 99,9%, sàn PD 0,03%",
                   "portfolio": total}, project_path("experiments/11_expected_loss.json"))

    @step("approval_strategy")
    def _():
        if "pd_test" not in ctx:
            raise RuntimeError("Cần bước calibration thành công trước.")
        lgd, _ = estimate_lgd(tr, TARGET, acfg.get("lgd_fallback", 0.85))
        amt = te["loan_amnt"] if "loan_amnt" in te.columns else None
        approval_strategy(te[TARGET], ctx["pd_test"], amt, lgd).to_csv(project_path("reports/tables/approval_strategy.csv"), index=False)

    @step("metrics_by_period")
    def _():
        raw = model.predict_proba(te[features])[:, 1]
        metrics_by_period(te["issue_date"], te[TARGET], raw, "Q").to_csv(project_path("reports/tables/metrics_by_quarter.csv"), index=False)

    @step("eda_dti")
    def _():
        import matplotlib.pyplot as plt
        dti_default_table(tr, TARGET).to_csv(project_path("reports/tables/eda_dti_bands.csv"), index=False)
        gm, em = grade_dti_matrix(tr, TARGET), experience_dti_matrix(tr, TARGET)
        if len(gm): gm.to_csv(project_path("reports/tables/eda_grade_dti.csv"))
        if len(em): em.to_csv(project_path("reports/tables/eda_experience_dti.csv"))
        correlations(tr, [c for c in num_cols if c in tr.columns], TARGET).to_csv(project_path("reports/tables/eda_correlations.csv"), index=False)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        t = pd.read_csv(project_path("reports/tables/eda_dti_bands.csv"))
        axes[0].bar(t["dti_band"].astype(str), t["default_rate"], color="#14213d"); axes[0].set_xlabel("DTI (%)"); axes[0].set_ylabel("Tỷ lệ vỡ nợ"); axes[0].set_title("Tỷ lệ vỡ nợ theo nhóm DTI (Train)")
        if len(gm):
            im = axes[1].imshow(gm.to_numpy(dtype=float), cmap="Reds", aspect="auto")
            axes[1].set_xticks(range(gm.shape[1])); axes[1].set_xticklabels(gm.columns, rotation=30); axes[1].set_yticks(range(gm.shape[0])); axes[1].set_yticklabels(gm.index)
            axes[1].set_title("Tỷ lệ vỡ nợ: hạng x DTI"); axes[1].set_xlabel("DTI (%)"); fig.colorbar(im, ax=axes[1])
        fig.tight_layout(); fig.savefig(project_path("reports/figures/eda_dti_default_rate.png"), dpi=150); plt.close(fig)

    @step("scenarios_and_dti_sweep")
    def _():
        if "cal" not in ctx or "profile_json" not in ctx:
            raise RuntimeError("Cần bước feature_profile và calibration thành công trước.")
        lgd, _ = estimate_lgd(tr, TARGET, acfg.get("lgd_fallback", 0.85))
        scen = acfg.get("scenarios") or DEFAULT_SCENARIOS
        evaluate_scenarios(model, ctx["cal"], features, ctx["profile_json"], scen, lgd).to_csv(project_path("reports/tables/scenario_cases.csv"), index=False)
        dti_sweep(model, ctx["cal"], features, ctx["profile_json"]).to_csv(project_path("reports/tables/dti_sweep.csv"), index=False)

    @step("baseline_ladder")
    def _():
        import os
        lr_path = project_path("models/baseline/LogisticRegression_baseline.joblib")
        full_lr = joblib.load(lr_path) if os.path.exists(lr_path) else None
        t = run_baseline_ladder(tr, va, te, num_cols, cat_cols, model, features, ctx.get("cal"), full_lr, TARGET)
        t.to_csv(project_path("reports/tables/baseline_ladder.csv"), index=False)

    @step("dti_stress_and_cutoff")
    def _():
        if "cal" not in ctx:
            raise RuntimeError("Cần bước calibration thành công trước.")
        lgd, _ = estimate_lgd(tr, TARGET, acfg.get("lgd_fallback", 0.85))
        stress, by_grade = dti_stress_test(model, ctx["cal"], te, features, lgd=lgd)
        stress.to_csv(project_path("reports/tables/dti_stress_test.csv"), index=False)
        if len(by_grade): by_grade.to_csv(project_path("reports/tables/dti_stress_by_grade.csv"), index=False)
        dti_cutoff_policy(te, TARGET).to_csv(project_path("reports/tables/dti_cutoff_policy.csv"), index=False)

    save_json(status, project_path("experiments/07_analysis_status.json"))
    return status


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Phân tích nâng cao LendingClub")
    ap.add_argument("--config", default=None)
    main(ap.parse_args().config)
