# Data dictionary rút gọn

| Nhóm | Ví dụ cột | Xử lý |
|---|---|---|
| Nhãn | `loan_status` | Giữ Fully Paid/Charged Off, map thành 0/1 |
| Thời gian | `issue_d` | Parse thành `issue_date`, chỉ dùng temporal split |
| Khoản vay | `loan_amnt`, `funded_amnt`, `installment`, `term` | Numeric/categorical theo schema |
| Giá vốn tín dụng | `int_rate`, `grade`, `sub_grade` | Dùng trong mô hình chính; cần ablation vì phản ánh pricing |
| Người vay | `annual_inc`, `emp_length`, `home_ownership`, `verification_status` | Impute trong Pipeline |
| Lịch sử tín dụng | `fico_range_low/high`, `dti`, `delinq_2yrs`, `revol_util`, `total_acc` | Chỉ dùng nếu có trong CSV và là snapshot tại origination |
| Sau giải ngân | `total_pymnt`, `recoveries`, `last_pymnt_d`, `out_prncp` | Cấm đưa vào X vì leakage |

Danh sách feature thực tế được lấy theo giao của danh sách ứng viên và các cột tồn tại trong file CSV. Xem `src/data.py` để kiểm tra đầy đủ danh sách và điều chỉnh theo data dictionary đúng phiên bản CSV.
| Biến suy ra | `credit_history_years`, `loan_to_income`, `installment_to_income`, `fico_mid` | Tính từ thông tin có tại thời điểm cấp vay |
| Chỉ để phân tích | `recoveries`, `total_rec_prncp`, `last_pymnt_d`, `earliest_cr_line`, `id` | Đọc để ước lượng LGD, vintage, tuổi lịch sử tín dụng; KHÔNG là feature |
