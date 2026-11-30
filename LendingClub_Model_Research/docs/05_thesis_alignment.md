# Đối chiếu đề cương NCKH với mã nguồn

Đề tài: **Ứng dụng học máy trong phân tích và dự báo rủi ro vỡ nợ tín dụng tiêu dùng: Nghiên cứu thực nghiệm trên bộ dữ liệu LendingClub.**

| Yêu cầu trong đề cương | Nơi thực hiện | Kết quả đầu ra |
|---|---|---|
| Thu thập, làm sạch, chuẩn hoá schema, xử lý giá trị thiếu | `src/data.py`, `src/features.py` | `experiments/02_data_quality.json` |
| Rà soát và loại đặc trưng gây rò rỉ dữ liệu | `LEAKAGE_OR_POST_ORIGINATION` trong `src/data.py`, test `tests/test_leakage.py` | Trang "Dữ liệu & kiểm soát leakage" |
| EDA vai trò của DTI, tương quan Pearson/Spearman | `src/eda.py` | `reports/tables/eda_*.csv`, `reports/figures/eda_dti_default_rate.png` |
| Biến đổi đối xứng (symmetric transform) | `symlog()`, `log_*` trong `src/data.py` | `symlog_disposable_income`, `symlog_revol_bal_minus_loan`, `log_annual_inc`... |
| Đặc trưng chênh lệch (thu nhập và nghĩa vụ nợ, dư nợ và khoản vay) | `add_derived_features()` | `dti_after_loan`, `dti_increase`, `symlog_disposable_income`, `symlog_revol_bal_minus_loan` |
| Chia tập theo thời gian (train/validation/test) | `src/splitting.py` | `experiments/03_temporal_split.json` |
| 4 mô hình: Logistic, Random Forest, XGBoost, LightGBM | `src/models/registry.py` (mặc định chỉ 4 mô hình này) | `reports/tables/model_comparison.csv` |
| Xử lý mất cân bằng lớp | `class_weight="balanced"` (Logistic, RF, LightGBM), `scale_pos_weight` (XGBoost) | |
| Tinh chỉnh bằng Optuna + TimeSeriesSplit | `src/tuning.py::tune_optuna` (`tuning_method: optuna`) | `experiments/05_tuning_results.json` |
| Chỉ số AUC, Accuracy, F1, Log Loss, Brier Score, PR | `src/evaluation/metrics.py` | `experiments/06_final_evaluation.json` |
| statsmodels: hồi quy logit, p-value, khoảng tin cậy | `src/statistics_tests.py` | `reports/tables/logit_coefficients.csv` |
| WOE/IV, Credit Scorecard | `src/credit_risk.py` | `reports/tables/woe_iv_bins.csv`, `scorecard_points.csv` |
| Quy đổi PD sang Expected Loss theo Basel | `src/credit_risk.py`, `src/run_analysis.py` | `experiments/11_expected_loss.json` |
| DTI làm biến điều chỉnh, kịch bản "hạng A nhưng DTI cao" | `src/scenarios.py` | `reports/tables/scenario_cases.csv`, `dti_sweep.csv`, trang "Kịch bản" |

| Mô hình cơ bản (baseline) | `src/baselines.py` (thang baseline 8 bậc), `LogisticRegression` đề cương | `reports/tables/baseline_ladder.csv` |
| Kiểm chứng trên dữ liệu ngoài | `src/external.py`, `src/run_external_validation.py`, `configs/external.yaml` | `experiments/13_external_validation.json` |
| Học sâu | `src/models/deep.py` (`DeepNet`), `include_deep` | `experiments/12_training_curves.json` |
| Phân tích DTI mở rộng | `src/dti_policy.py` | `reports/tables/dti_stress_test.csv`, `dti_cutoff_policy.csv` |

## Phần mở rộng ngoài đề cương (mặc định tắt hoặc là phân tích bổ sung)

Decision Tree, ExtraTrees, CatBoost, MLP có theo dõi loss theo epoch (`include_*` trong `configs/config.yaml`); calibration; ablation bỏ biến định giá; chiến lược duyệt vay; AUC theo quý.

## Điểm cần thống nhất với giảng viên hướng dẫn

1. **Phạm vi dữ liệu.** Phiếu đăng ký ghi giai đoạn 2007–2025 và giai đoạn test cuối chuỗi 2024–2025. Bộ Kaggle `wordsforthewise/lending-club` (`accepted_2007_to_2018Q4.csv`) chỉ đến 2018Q4. Nếu dùng file này, tập test sẽ là các khoản vay khoảng 2016–2018. Cần sửa phiếu hoặc dùng nguồn dữ liệu khác.
2. **Số mô hình.** Phần ý tưởng và sản phẩm nêu 4 mô hình (Logistic, RF, XGBoost, LightGBM); mục tiêu cụ thể nêu "Logistic Regression, Random Forest, Gradient Boosting". Mã dùng đúng 4 mô hình đầu; Gradient Boosting được hiểu là XGBoost và LightGBM.
3. **"Triệt tiêu thiên lệch nhãn bằng biến đổi đối xứng".** Biến đổi đối xứng (signed-log) xử lý độ lệch phân phối của biến, không thay đổi tỷ lệ nhãn. Mất cân bằng nhãn được xử lý riêng bằng trọng số lớp. Khi viết báo cáo nên tách hai ý này.
4. **Kinh nghiệm làm việc** được đại diện bởi `emp_length` (số năm làm việc, 0–10 trong dữ liệu gốc, 10 là "10 năm trở lên").
