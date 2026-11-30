# Runbook Windows

1. Giải nén ZIP vào thư mục dễ truy cập, ví dụ `D:\Thuc_hanh\LendingClub_Model_Research`.
2. Đưa CSV vào `data\raw\accepted_2007_to_2018Q4.csv`.
3. Mở CMD tại thư mục dự án.
4. Tạo môi trường và cài thư viện:

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

5. Chạy test:

```bat
pytest -q
```

6. Chạy pipeline:

```bat
python -m src.run_pipeline
```

Nếu thiếu RAM, mở `configs\config.yaml`, đặt `max_rows: 100000` hoặc `150000`, tắt `tuning` trong lần chạy thử đầu tiên. Khi pipeline chạy hoàn tất, xem `reports\model_run_summary.txt` và các bảng trong `reports\tables`.

7. Mở ứng dụng demo (sau khi pipeline chạy xong):

```bat
python runapp.py
```
hoặc nhấp đúp `run_app_windows.bat`. Ứng dụng chỉ đọc kết quả trong `experiments/`, `reports/`, `models/final/`; nếu thiếu sẽ hướng dẫn chạy pipeline.

8. Chạy lại riêng phần phân tích nâng cao (không train lại): `python -m src.run_analysis`.
