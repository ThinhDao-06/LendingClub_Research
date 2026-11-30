# Checklist kiểm định trước khi chốt kết quả nghiên cứu

- [ ] Ghi rõ phiên bản CSV, nguồn tải, ngày tải, số dòng/cột.
- [ ] Kiểm tra tỷ lệ missing và phân bố Fully Paid / Charged Off.
- [ ] Xác nhận chỉ dùng hai trạng thái đã kết thúc; không gán nhãn các khoản vay Current.
- [ ] Xác nhận `issue_d` chỉ dùng chia thời gian, không đưa vào X.
- [ ] Kiểm tra các biến thanh toán/thu hồi sau giải ngân không xuất hiện trong feature list.
- [ ] Đảm bảo imputer/encoder/scaler được fit bên trong Pipeline trên Train.
- [ ] Dùng TimeSeriesSplit trong tuning; không shuffle dữ liệu thời gian.
- [ ] Chọn mô hình và threshold trên Validation; không tối ưu theo Test.
- [ ] Báo cáo PR-AUC, ROC-AUC, Precision, Recall, F1, Brier, Log-loss và confusion matrix.
- [ ] Đọc error analysis theo nhóm và kiểm tra calibration.
- [ ] Lưu config, metadata, model và kết quả thực nghiệm để tái lập.
- [ ] Chạy ablation bỏ `grade`, `sub_grade`, `int_rate` (tự động trong `run_analysis`, xem `reports/tables/feature_ablation.csv`).
- [ ] Kiểm tra calibration trước/sau hiệu chỉnh; chỉ dùng PD đã hiệu chỉnh cho Expected Loss.
- [ ] Đối chiếu tổn thất kỳ vọng với tổn thất thực tế theo grade; nêu rõ giả định LGD và EAD.
- [ ] Cân nhắc đặt `max_issue_year` (vd. 2016) để giảm right-censoring ở khoản vay cấp gần đây.
- [ ] Chạy trên CSV LendingClub thật; kết quả trên `smoke_test_synthetic.csv` chỉ chứng minh mã chạy được.

## Các rủi ro cần thảo luận trong báo cáo

1. **Right-censoring / resolved-loan selection:** khoản vay đang hoạt động bị loại nên mẫu có thể không đại diện toàn bộ khoản vay tại thời điểm cấp.
2. **Pricing signal:** grade, sub_grade và int_rate là quyết định định giá của nền tảng; mô hình có thể học lại một phần quy trình underwriting hiện hữu.
3. **Temporal drift:** chính sách cho vay và điều kiện kinh tế thay đổi qua các năm; nên xem metric theo từng năm hoặc quý.
4. **Threshold trade-off:** tăng Recall thường làm giảm Precision; threshold phải gắn với mục tiêu nghiệp vụ, không chỉ F1.
