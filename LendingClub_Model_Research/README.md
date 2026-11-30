# LendingClub Credit Risk — Model Research & Demo App

Dự án nghiên cứu mô hình dự đoán khả năng khoản vay bị **Charged Off** trên dữ liệu LendingClub, kèm phân tích rủi ro tín dụng (calibration, WOE/IV scorecard, suy diễn thống kê, vintage, Expected Loss theo Basel) và ứng dụng demo Streamlit.

Đồ án 1 · Nhóm 7 · DHKL18A2HN · Trường Đại học Kinh tế - Kỹ thuật Công nghiệp

> **Trạng thái dữ liệu:** CSV LendingClub gốc không được đóng gói vì dung lượng lớn và điều khoản phân phối. Tải `accepted_2007_to_2018Q4.csv` từ Kaggle `wordsforthewise/lending-club` và đặt vào `data/raw/`.
>
> **Trạng thái kiểm thử:** toàn bộ mã đã được chạy thông trên dữ liệu **giả lập** (`scripts/04_make_smoke_data.py`) và qua `pytest`. Chưa có metric nào trên LendingClub thật được điền sẵn. Mọi con số trong báo cáo phải lấy từ lần chạy trên CSV thật.

## 1. Có gì mới so với bản "model only"

| Nhóm | Nội dung |
|---|---|
| Bám đề cương | Mặc định chỉ 4 mô hình của đề cương (Logistic, Random Forest, XGBoost, LightGBM), tinh chỉnh bằng **Optuna + TimeSeriesSplit**; thêm đặc trưng chênh lệch (`dti_after_loan`, `dti_increase`, thu nhập còn lại sau nợ) và biến đổi đối xứng (signed-log); xem `docs/05_thesis_alignment.md` |
| DTI và kinh nghiệm | `emp_length` thành biến số `emp_length_years`; trang **Kịch bản** để kéo DTI và số năm kinh nghiệm, các tình huống mẫu như "hạng A nhưng DTI cao", đường cong PD theo DTI; trang **EDA** về DTI |
| Kiểm chứng ngoài | `python -m src.run_external_validation`: chấm điểm tập dữ liệu mới bằng mô hình đã huấn luyện (không huấn luyện lại), báo ROC-AUC/PR-AUC, lệch calibration, PSI từng biến và điểm số, kết quả theo quý; có mô hình không dùng biến định giá cho nhà cho vay khác. Cấu hình ở `configs/external.yaml`, trang **Kiểm chứng dữ liệu ngoài** |
| Học sâu | `DeepNet`: mạng nhiều lớp ẩn viết bằng NumPy (ReLU, Dropout, AdamW, loss có trọng số lớp, giảm learning rate khi đứng yên, dừng sớm), ghi loss và ROC-AUC theo epoch; bật bằng `include_deep: true` (mặc định bật). Không cần PyTorch/TensorFlow |
| Thang baseline | 8 bậc từ tỷ lệ nền, chỉ hạng, chỉ lãi suất, chỉ DTI, DTI + kinh nghiệm, hạng + DTI + kinh nghiệm, Logistic đủ biến, đến mô hình cuối cùng; cho thấy mô hình phức tạp hơn bao nhiêu so với đơn giản |
| DTI mở rộng | Stress test (DTI của mọi khách hàng tăng thêm 5/10/15 điểm %), phân tích ngưỡng DTI duyệt/từ chối, baseline chỉ-DTI |
| Mô hình mở rộng | `ProposedMLP` (mặc định tắt, `include_mlp: true` để bật): mạng nơ-ron (Adam, log-loss) theo dõi train/validation loss theo từng epoch, dừng sớm trên phần mới nhất của Train, tham gia tuning và chọn mô hình như các mô hình khác |
| Phân tích | Phân tích chiến lược duyệt vay (duyệt q% hồ sơ PD thấp nhất), AUC theo quý cấp vay, calibration xác suất, ablation bỏ biến định giá, WOE/IV + scorecard, hồi quy logit (OR, p-value, VIF), vintage, LGD + Expected Loss + vốn yêu cầu IRB |
| Ứng dụng | Streamlit 8 trang: Tổng quan, Chấm điểm hồ sơ vay, Kịch bản: DTI & kinh nghiệm, EDA: vai trò của DTI, So sánh mô hình, Phân tích rủi ro, Expected Loss, Dữ liệu & leakage |
| Dữ liệu | Chỉ đọc các cột cần thiết (tiết kiệm RAM), biến suy ra (`credit_history_years`, `loan_to_income`, `installment_to_income`), lưu Parquet, tuỳ chọn `max_issue_year` |
| Sửa lỗi | Logistic Regression dùng `lbfgs` và chỉ tune `C` (nhanh hơn `saga`, hết cảnh báo `penalty` của scikit-learn ≥ 1.8); `max_rows` là mẫu ngẫu nhiên thay vì đầu file; chia thời gian không còn tạo Test rỗng; mỗi mô hình có preprocessor riêng (trước đây dùng chung một object); cột phân loại không còn chứa `pd.NA` làm `SimpleImputer` báo lỗi |
| Kiểm thử | 40 test: biến suy ra, lấy mẫu và chia tập, WOE/IV, calibration, Basel, LGD/EL, vintage, MLP, chiến lược duyệt vay |

## 2. Cấu trúc thư mục

```text
LendingClub_Model_Research/
├── app/                     # Ứng dụng Streamlit (main.py, views/, data_access.py)
├── configs/config.yaml      # Dữ liệu, mô hình, tuning, phân tích
├── data/{raw,interim,processed}/
├── src/
│   ├── data.py              # Đọc dữ liệu, nhãn, làm sạch, biến suy ra, chọn feature
│   ├── splitting.py         # Chia train/validation/test theo thời gian
│   ├── features.py          # Imputation, scaling, one-hot
│   ├── models/registry.py   # Logistic, Tree, RF, ExtraTrees, XGBoost, LightGBM, CatBoost, ProposedMLP
│   ├── models/neural.py     # MLP (scikit-learn) theo dõi loss theo epoch
│   ├── models/deep.py       # DeepNet: học sâu bằng NumPy (dropout, AdamW, early stopping)
│   ├── baselines.py         # Thang baseline 8 bậc
│   ├── dti_policy.py        # Stress test DTI, ngưỡng DTI
│   ├── external.py          # Nạp dữ liệu ngoài, PSI, đánh giá ngoài
│   ├── run_external_validation.py
│   ├── tuning.py            # RandomizedSearchCV + TimeSeriesSplit
│   ├── evaluation/metrics.py
│   ├── reporting.py
│   ├── calibration.py       # Hiệu chỉnh xác suất
│   ├── ablation.py          # Bỏ/giữ biến định giá
│   ├── scenarios.py         # Kịch bản what-if: DTI, kinh nghiệm, hạng tín dụng
│   ├── eda.py               # EDA vai trò của DTI, tương quan Pearson/Spearman
│   ├── credit_risk.py       # WOE/IV, scorecard, vintage, LGD, Expected Loss, Basel
│   ├── statistics_tests.py  # Logit, VIF, kiểm định từng biến
│   ├── run_pipeline.py      # Train + chọn mô hình + đánh giá, rồi gọi run_analysis
│   └── run_analysis.py      # Phân tích nâng cao trên mô hình cuối cùng
├── scripts/                 # inspect, train, predict batch, sinh dữ liệu smoke test
├── models/{baseline,tuned,final}/
├── experiments/  reports/{figures,tables}/  tests/  docs/
├── runapp.py  run_windows.bat  run_app_windows.bat  mockup.html
└── requirements.txt
```

## 3. Cài đặt

Khuyến nghị Python 3.10–3.12.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows CMD   (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
# tuỳ chọn, chỉ khi bật include_catboost: pip install -r requirements-optional.txt
```

## 4. Chuẩn bị dữ liệu

1. Tải `accepted_2007_to_2018Q4.csv` từ Kaggle: `https://www.kaggle.com/datasets/wordsforthewise/lending-club`.
2. Đặt tại `data/raw/accepted_2007_to_2018Q4.csv`.
3. Trong `configs/config.yaml`: `max_rows: 0` dùng toàn bộ dữ liệu; máy ít RAM thử `150000`. `max_issue_year: 2016` giữ khoản vay cấp đến hết 2016 để giảm right-censoring.

## 5. Chạy

```bash
python -m src.run_pipeline      # train, chọn mô hình, đánh giá, rồi phân tích nâng cao
python -m src.run_analysis      # chỉ chạy lại phần phân tích (không train lại)
python runapp.py                # mở ứng dụng (hoặc: streamlit run app/main.py)
pytest -q                       # kiểm thử
```

Trên Windows: `run_windows.bat` (test + pipeline), `run_app_windows.bat` (mở app).

## 5b. Kiểm chứng bằng dữ liệu bên ngoài

Bản zip không kèm dữ liệu ngoài. Cách làm:

1. Tìm một tập dữ liệu vay tiêu dùng khác với dữ liệu huấn luyện, ví dụ LendingClub giai đoạn mới hơn (tìm trên Kaggle theo từ khoá "Lending Club 2007-2020Q3") hoặc Prosper Loan Data. Kiểm tra điều khoản sử dụng của từng bộ dữ liệu.
2. Đặt file CSV vào `data/external/`.
3. Mở `configs/external.yaml`, đặt `enabled: true` cho tập tương ứng và đối chiếu lại tên cột trong `column_map` với file của bạn (mẫu Prosper theo mô tả dữ liệu, chưa kiểm thử trên file thật).
4. Chạy `python -m src.run_external_validation`, rồi mở trang **Kiểm chứng dữ liệu ngoài**.

Đọc kết quả: ROC-AUC giảm so với Test nội bộ là bình thường, giảm mạnh thường do dữ liệu lệch (PSI > 0,25), thiếu feature (độ phủ thấp) hoặc khác định nghĩa nhãn. Với nhà cho vay khác, nhìn kết quả của mô hình không dùng biến định giá.

**Kịch bản mẫu** nằm trong `src/scenarios.py` (`DEFAULT_SCENARIOS`) hoặc `analysis.scenarios` trong config; kết quả ở trang Kịch bản và `reports/tables/scenario_cases.csv`. Đây là mối liên hệ mô hình học từ dữ liệu quan sát, không phải quan hệ nhân quả.

**Chạy thử nhanh không cần dữ liệu thật** (chỉ để kiểm tra mã, không dùng làm kết quả): `python scripts/04_make_smoke_data.py`, rồi đặt `raw_csv: data/raw/smoke_test_synthetic.csv`, `tuning: false` trong config.

Tuning mặc định bật (Optuna, `tuning_iter` lần thử cho mỗi mô hình) và tốn thời gian. Chạy thử: `tuning: false`, `max_rows: 150000` (mẫu ngẫu nhiên trải đều thời gian), `deep_max_epochs: 8`, `deep_max_train_rows: 100000`, hoặc `include_deep: false`.

## 6. Quy trình

1. Đọc CSV (chỉ các cột cần thiết), lọc `Fully Paid` / `Charged Off`, tạo `loan_default` (0/1).
2. Chuẩn hoá, tạo biến suy ra, loại mọi biến sau giải ngân.
3. Chia theo `issue_d`: Train cũ nhất, Validation kế tiếp, Test mới nhất.
4. Baseline, rồi tuning bằng Optuna (TPE) với `TimeSeriesSplit` trên Train.
5. Chọn mô hình và ngưỡng theo PR-AUC / F1 trên **Validation**; Test chỉ dùng đánh giá cuối.
6. Calibration, ablation, scorecard, thống kê, vintage, Expected Loss.

## 7. Kết quả đầu ra

| Đường dẫn | Nội dung |
|---|---|
| `experiments/02_data_quality.json`, `03_temporal_split.json` | Chất lượng dữ liệu, thông tin chia tập |
| `experiments/04…06_*.json` | Baseline, tuning, đánh giá cuối trên Test (kèm bootstrap CI) |
| `experiments/12_training_curves.json`, `reports/figures/mlp_training_curve.png` | Train/validation loss theo epoch của MLP, epoch tốt nhất |
| `experiments/13_external_validation.json`, `reports/tables/external_<tên>_*.csv` | Kết quả kiểm chứng ngoài |
| `reports/tables/baseline_ladder.csv` | Thang baseline |
| `reports/tables/dti_stress_test.csv`, `dti_stress_by_grade.csv`, `dti_cutoff_policy.csv` | Stress test và ngưỡng DTI |
| `reports/figures/deep_training_curves.png` | Loss và ROC-AUC theo epoch của học sâu |
| `experiments/07_calibration.json` | Brier, log-loss, ECE trước/sau hiệu chỉnh |
| `experiments/08_feature_ablation.json` | Full / bỏ biến định giá / chỉ biến định giá |
| `experiments/09_scorecard.json` | Biến, KS, Gini, quy ước điểm |
| `experiments/10_statistical_inference.json` | Pseudo-R², biến bị loại do cộng tuyến |
| `experiments/11_expected_loss.json` | LGD, giả định EAD, tổn thất kỳ vọng và vốn |
| `reports/tables/scenario_cases.csv`, `dti_sweep.csv` | PD của các tình huống mẫu; PD theo DTI cho từng hạng và mức kinh nghiệm |
| `reports/tables/eda_*.csv` | Tỷ lệ vỡ nợ theo nhóm DTI, ma trận hạng x DTI, kinh nghiệm x DTI, tương quan |
| `reports/tables/approval_strategy.csv`, `metrics_by_quarter.csv` | Chiến lược duyệt vay; ROC-AUC/PR-AUC theo quý |
| `reports/tables/*.csv` | So sánh mô hình, IV/WOE, điểm scorecard, hệ số logit, VIF, vintage, EL theo grade |
| `reports/figures/` | ROC, PR, calibration, confusion matrix |
| `models/final/` | `best_model.joblib`, `calibrator.joblib`, `model_metadata.json`, `feature_profile.json` |

## 8. Đọc kết quả đúng cách

- Dữ liệu mất cân bằng: ưu tiên PR-AUC, xem thêm ROC-AUC, Precision, Recall, F1, Brier, log-loss.
- Ngưỡng chọn trên Validation, không tối ưu trên Test.
- Các mô hình dùng `class_weight="balanced"` nên xác suất thô cao hơn tần suất thật. **Dùng PD đã hiệu chỉnh** cho Expected Loss và hiển thị trong app.
- p-value gần như luôn rất nhỏ với mẫu lớn; đọc cùng OR và độ lớn hiệu ứng.
- Không so sánh trực tiếp với dataset khác (ví dụ UCI Credit Card Default): khác đối tượng, biến và định nghĩa nhãn.

## 9. Giới hạn nghiên cứu

- Chỉ dự đoán giữa hai trạng thái đã kết thúc; Current/Late/Default... không tự gán nhãn. Mẫu có thể lệch chọn và right-censoring.
- `grade`, `sub_grade`, `int_rate` phản ánh quyết định định giá của LendingClub; xem kết quả ablation.
- Expected Loss dùng EAD = `loan_amnt` và LGD ước lượng từ khoản đã Charged Off; vốn IRB chỉ là minh hoạ phương pháp, không phải vốn quy định của ngân hàng.
- Đường cong vintage xác định thời điểm vỡ nợ gần đúng bằng `last_pymnt_d`.
- Phiếu đăng ký ghi dữ liệu 2007–2025, nhưng file Kaggle `accepted_2007_to_2018Q4.csv` chỉ đến 2018Q4; xem `docs/05_thesis_alignment.md`.
- Dữ liệu chỉ gồm khoản vay được duyệt, nên mô hình không đại diện cho hồ sơ bị từ chối.
