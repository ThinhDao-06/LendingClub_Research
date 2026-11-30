# Phương pháp luận và thiết kế thực nghiệm

## Bài toán
Phân loại nhị phân rủi ro tín dụng trên khoản vay LendingClub đã có kết quả cuối cùng.

- `Fully Paid` → `loan_default = 0`
- `Charged Off` → `loan_default = 1`
- Các trạng thái khác bị loại khỏi bài toán nhị phân này, không tự ý gán nhãn.

## Quy trình nghiên cứu

| Giai đoạn | Công việc | Đầu ra |
|---|---|---|
| 01 | Nạp CSV, thống kê schema | `01_raw_profile.json` |
| 02 | Lọc nhãn hợp lệ, parse ngày, ép kiểu, tạo biến suy ra | `data/processed/02_model_ready.parquet` |
| 03 | Chọn biến tại thời điểm cấp vay, loại leakage | Danh sách feature trong metadata |
| 04 | Chia theo thời gian | `03_temporal_split.json` |
| 05 | Baseline | `04_baseline_validation.json` |
| 06 | Tuning với TimeSeriesSplit | `05_tuning_results.json` |
| 07 | Chọn mô hình và threshold trên Validation | `06_final_evaluation.json` |
| 08 | Đánh giá Test và phân tích lỗi | reports/tables + reports/figures |
| 09 | Lưu model | `models/final/` |
| 10 | Hiệu chỉnh xác suất (calibration) | `07_calibration.json`, `calibrator.joblib` |
| 11 | Ablation bỏ grade/sub_grade/int_rate | `08_feature_ablation.json` |
| 12 | WOE/IV và scorecard | `09_scorecard.json`, `reports/tables/woe_iv_bins.csv` |
| 13 | Suy diễn thống kê (logit, p-value, VIF) | `10_statistical_inference.json` |
| 14 | Vintage và Expected Loss (Basel) | `reports/tables/vintage_*.csv`, `11_expected_loss.json` |

## Mô hình

- Logistic Regression: baseline tuyến tính, dễ giải thích.
- Decision Tree: baseline cây đơn.
- Random Forest, Extra Trees: ensemble bagging.
- XGBoost, LightGBM, CatBoost: boosting (tùy chọn; tự bỏ qua nếu thư viện chưa cài).
- **ProposedMLP (mô hình đề xuất):** MLP (mặc định 2 lớp ẩn 128–64, ReLU), tối ưu Adam, hàm mất mát binary cross-entropy. Mỗi epoch ghi train loss (mẫu cố định 20.000 dòng) và validation loss trên 10% dòng mới nhất của Train; dừng khi validation loss không cải thiện sau `mlp_patience` epoch và khôi phục trọng số tốt nhất. Đường cong lưu ở `experiments/12_training_curves.json`. MLP không dùng `class_weight`, nên xác suất thô ít bị đẩy lệch hơn các mô hình "balanced"; vẫn nên hiệu chỉnh trước khi tính PD.

## Tối ưu siêu tham số
RandomizedSearchCV dùng `TimeSeriesSplit` trên tập Train đã sắp xếp thời gian; scoring là `average_precision`. Validation không tham gia cross-validation, chỉ dùng để so sánh mô hình và chọn threshold. Test được giữ riêng cho đánh giá cuối cùng.

## Metrics

- ROC-AUC: khả năng xếp hạng hai lớp.
- PR-AUC/Average Precision: đặc biệt quan trọng khi lớp Charged Off ít hơn.
- Precision, Recall, F1: đánh giá tại threshold đã chọn.
- Log-loss và Brier Score: chất lượng xác suất.
- Confusion matrix và danh sách dự đoán sai: phân tích loại lỗi.
- Calibration curve: kiểm tra xác suất dự đoán có phù hợp tần suất thực tế không.

## Kiểm soát leakage

Không đưa `loan_status`, `issue_d`, `issue_date`, các biến thanh toán/thu hồi sau giải ngân vào X. `issue_d` chỉ dùng sắp xếp và chia tập. Imputer, scaler và encoder nằm trong sklearn Pipeline và chỉ fit trên Train. Cần xem xét thí nghiệm bổ sung bỏ `grade`, `sub_grade`, `int_rate` để kiểm tra phụ thuộc vào quyết định định giá.


## Phân tích nâng cao (src/run_analysis.py)

- **Calibration:** mô hình dùng `class_weight="balanced"` cho xác suất cao hơn tần suất thật. Bộ hiệu chỉnh được fit trên Validation, đo trên Test (Brier, log-loss, ECE). Mặc định `sigmoid` (PD liên tục theo hồ sơ); `isotonic` có thể tốt hơn khi dữ liệu Validation rất lớn nhưng cho PD dạng bậc thang. Cả hai đều được báo cáo.
- **Ablation:** huấn luyện lại mô hình thắng (cùng siêu tham số) trên ba nhóm biến: đầy đủ, bỏ biến định giá, chỉ biến định giá.
- **WOE/IV và scorecard:** chia bin theo phân vị, WOE = ln(%good/%bad), chọn biến IV >= 0,02 và loại biến có WOE tương quan cao (|r| >= 0,85). Logistic trên WOE, quy đổi điểm (mặc định 600 điểm tại odds 50:1, PDO 20).
- **Suy diễn thống kê:** hồi quy logit (statsmodels) trên biến số chuẩn hoá, bỏ biến cộng tuyến |r| > 0,95, báo cáo OR, khoảng tin cậy, p-value, VIF; kiểm định từng biến (AUC đơn biến, chi-square + Cramér's V).
- **Vintage:** tỷ lệ vỡ nợ theo quý cấp vay và đường cong lũy kế theo tháng kể từ khi cấp (gần đúng theo `last_pymnt_d`).
- **Expected Loss:** EL = PD x LGD x EAD. PD là xác suất đã hiệu chỉnh trên Test; LGD ước lượng từ khoản Charged Off của Train; EAD = `loan_amnt`. Vốn yêu cầu theo công thức IRB "other retail" (Basel II, độ tin cậy 99,9%, sàn PD 0,03%).
- **Chiến lược duyệt vay:** xếp hồ sơ Test theo PD đã hiệu chỉnh, chỉ duyệt q% thấp nhất (30%–100%), báo cáo tỷ lệ vỡ nợ của nhóm được duyệt và tỷ lệ khoản xấu bị chặn. Phân tích này chỉ trên khoản vay đã được duyệt nên không thay thế đánh giá hồ sơ bị từ chối.
- **Ổn định theo thời gian:** ROC-AUC và PR-AUC theo quý cấp vay trong tập Test (`reports/tables/metrics_by_quarter.csv`) để phát hiện drift.
