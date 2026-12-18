# Phân loại giống nông sản từ đặc trưng hình thái

Dự án giải ba bài toán phân loại độc lập trên dữ liệu UCI: hai giống gạo (Rice), bảy giống đậu khô (Dry Bean) và hai giống nho khô (Raisin). Mỗi hạt được mô tả bằng các số đo hình học lấy từ ảnh như diện tích, chu vi, trục dài, trục ngắn và độ tròn.

Quy trình đi qua hai vòng:

- **Vòng 1:** làm sạch dữ liệu, chia tập, so sánh 8 họ mô hình và các bản cải tiến (log, Stacking, MLP), chốt mô hình theo CV5, rồi mở test một lần.
- **Vòng 2:** phân tích lỗi và giải thích mô hình trên train và val, ghi trước quy tắc thay mô hình, chọn lại, rồi chấm test lần hai để xác nhận.

## Kết quả

| Bộ | Train / Val / Test | Mô hình chốt | Macro-F1 test vòng 1 | Mẫu sai |
|---|---:|---|---:|---:|
| Rice | 2.438 / 610 / 762 | Stacking (C=1) | 0,91095 | 66 / 762 |
| Dry Bean | 8.667 / 2.167 / 2.709 | SVM, vòng 2 đổi sang soft-vote SVM + XGBoost + MLP | 0,93339 | 212 / 2.709 |
| Raisin | 576 / 144 / 180 | SVM sau log | 0,89405 | 19 / 180 |

Điểm test vòng 1 là ước lượng chính. Ở vòng 2, soft-vote của Dry Bean đạt 0,93380 trên test. McNemar cho p = 0,75 so với SVM, nên đây chỉ là xác nhận, chưa phải cải thiện có ý nghĩa thống kê. Rice và Raisin giữ mô hình cũ vì ứng viên không qua quy tắc chọn. Số liệu đầy đủ: [test vòng 1](reports/test_results.csv), [so sánh hai vòng](reports/round2_results.csv), [CV và val của 36 ứng viên](reports/evaluation_results.csv).

## Cấu trúc thư mục

```text
configs/            Cấu hình và các tệp "khóa" ghi trước khi chấm
  search_space.yaml       Lưới siêu tham số của 8 mô hình cơ sở
  test_reference.csv      Mã băm tập test gốc, dùng để kiểm tập test không đổi
  feature_schema.json     Cột nào lấy log (do notebook 3 ghi)
  g3_baselines.json       Cấu hình tốt nhất của từng mô hình cơ sở (notebook 5 ghi)
  mlp_epochs.json         Kiến trúc và số epoch MLP đã chọn (notebook 5 ghi)
  final_test_models.csv   Mô hình chốt vòng 1 kèm mã băm (notebook 6 ghi trước khi mở test)
  round2_plan.json        Giả thuyết, ứng viên và quy tắc thay mô hình của vòng 2, ghi trước
  round2_selection.csv    Kết quả áp quy tắc vòng 2 (notebook 8 ghi trước khi mở test)
data/               Không lưu trong Git, tạo lại bằng script và notebook
  raw/                    CSV gốc tải từ UCI
  processed/              CSV đã làm sạch và nhật ký dòng bị loại
  splits/{train,val,test}/
models/             Pipeline đã fit (.pkl, không lưu trong Git) và models/index.csv
notebooks/          8 notebook theo quy trình, xem thứ tự chạy bên dưới
reports/
  metadata/               Nguồn tải, bảng mã nhãn, danh sách row_id và fold, biên nhận mở test
  figures/, tables/       Hình và bảng do notebook xuất, chia thư mục theo bước
  predictions/            Dự đoán theo row_id (OOF, val, test)
  logs/                   Nhật ký kiểm dữ liệu, EDA, bộ nhớ đệm huấn luyện
scripts/download_data.sh  Tải ba bộ dữ liệu từ UCI và kiểm SHA-256
src/                Mã dùng chung, notebook chỉ gọi hàm và trình bày kết quả
tests/              Kiểm tra rò rỉ dữ liệu, khóa test, tính toàn vẹn của phép chia, OOF
```

Mỗi module trong `src/` phục vụ bước nào:

| Module | Dùng ở | Việc chính |
|---|---|---|
| `source.py` | mọi bước | Danh sách bộ dữ liệu, đường dẫn gốc, tải và kiểm nguồn UCI |
| `audit_data.py` | NB2 | Kiểm thiếu, sai miền, xung đột nhãn, loại dòng trùng |
| `splits.py` | NB4 | Chia 64/16/20 phân tầng với seed 42, tạo 5 fold trên train, ghi manifest và mã băm |
| `data.py` | mọi bước sau NB4 | Đọc train, val, fold sau khi kiểm mã băm. Test bị khóa bằng biến môi trường |
| `eda.py` | NB1 | Thống kê và hình EDA, chỉ dùng train |
| `pipelines.py` | NB5 trở đi | Định nghĩa 8 mô hình và bước chuẩn hóa |
| `baselines.py` | NB5 | Tìm siêu tham số cho 8 mô hình trên cùng 5 fold |
| `stacking_dev.py` | NB3, NB5 | Biến đổi log và Stacking |
| `mlp_cv.py`, `mlp_report.py` | NB5 | Huấn luyện MLP (PyTorch) trên 5 fold, chọn kiến trúc và số epoch |
| `dev_errors.py` | NB5, NB6 | So lỗi OOF giữa các ứng viên, vẽ ma trận nhầm lẫn |
| `holdout.py` | NB5, NB6 | Điều phối CV, fit lại trên toàn train, chấm val |
| `final_evaluation.py` | NB6 | Chấm test vòng 1 một lần, ghi biên nhận |
| `interpret.py` | NB7 | Chạy lại lỗi, Jaccard, láng giềng, LDA, permutation, Integrated Gradients, TreeSHAP |
| `improve.py` | NB8 | CV ứng viên vòng 2, áp quy tắc chọn, chấm test vòng 2, McNemar và bootstrap |
| `theory_figures.py` | báo cáo | Hình minh họa cho phần cơ sở lý thuyết, chỉ dùng train và val |
| `notebook_run.py` | dòng lệnh | Chạy notebook từ terminal |

## Cài đặt

Dùng Python 3.12 hoặc 3.13. Trên Windows chạy trong PowerShell, từ thư mục gốc dự án:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

Trên Linux hoặc macOS, thay `.\.venv\Scripts\python.exe` bằng `.venv/bin/python`. Các lệnh bên dưới viết gọn là `python`, hiểu là Python trong `.venv`.

## Thứ tự chạy khi tự làm lại từ đầu

Số trong tên notebook theo thứ tự trình bày trong báo cáo, không phải thứ tự chạy. Bước khám phá (NB1) và biến đổi đặc trưng (NB3) chỉ được nhìn train, nên phải làm sạch và chia tập trước.

| # | Lệnh | Câu hỏi của bước | Đầu ra chính |
|---|---|---|---|
| 0 | `bash scripts/download_data.sh` | Lấy đúng tệp gốc từ UCI | `data/raw/`, `reports/metadata/sources/` |
| 1 | `python -m src.notebook_run 2` | Dữ liệu có thiếu, sai miền, trùng hay xung đột nhãn không? | `data/processed/`, `reports/tables/data_audit/` |
| 2 | `python -m src.notebook_run 4` | Chia 64/16/20 và 5 fold trên train. Có mẫu nào rơi vào hai tập không? | `data/splits/`, `reports/metadata/splits/` |
| 3 | `python -m src.notebook_run 1` | Phân bố, ngoại lệ, tương quan giữa các đặc trưng trên train | `reports/figures/eda/`, `reports/tables/eda/` |
| 4 | `python -m src.notebook_run 3` | Cột nào nên lấy log? Chuẩn hóa học từ phần nào? | `configs/feature_schema.json` |
| 5 | `python -m src.notebook_run 5` | So 8 mô hình, Stacking và MLP bằng CV5, rồi fit lại trên toàn train | `models/*.pkl`, `reports/tables/e1/`, `reports/tables/mlp/`, các tệp OOF |
| 6 | `$env:FINAL_EVAL="1"; python -m src.notebook_run 6; Remove-Item Env:FINAL_EVAL` | Điểm val của mô hình chọn, rồi chấm test vòng 1 | `reports/evaluation_results.csv`, `reports/test_results.csv` |
| 7 | `python -m src.notebook_run 7` | Mô hình sai ở đâu, vì sao, và dựa vào đặc trưng nào? | `reports/figures/interpret/`, `reports/tables/interpret/` |
| 8 | `$env:FINAL_EVAL_R2="1"; python -m src.notebook_run 8; Remove-Item Env:FINAL_EVAL_R2` | Ứng viên vòng 2 có qua quy tắc ghi trước không? Test lần hai xác nhận ra sao? | `configs/round2_selection.csv`, `reports/round2_results.csv` |
| 9 | `python -m src.theory_figures` | Hình minh họa cho phần lý thuyết của báo cáo (không bắt buộc) | `reports/figures/theory/` |

Chạy cả chuỗi 1 đến 8 bằng một lệnh: `python -m src.notebook_run all`. Lệnh này không tự bật biến mở test, xem phần dưới. Trên Bash, đặt biến theo kiểu `FINAL_EVAL=1 python -m src.notebook_run 6`.

Một vài lưu ý:

- **Bước 5 và bước 8 lâu nhất** vì phải tìm siêu tham số và huấn luyện MLP trên 5 fold với nhiều seed. Mỗi notebook được cho chạy tối đa 2 giờ. Kết quả trung gian được lưu đệm trong `reports/logs/e1/` và `reports/logs/mlp/`, nên chạy lại sẽ nhanh hơn.
- **NB7 cần các tệp dự đoán OOF** trong `reports/predictions/{e1,candidates,mlp}/`. Các tệp này không nằm trong Git và do bước 5 tạo ra.
- Mở notebook bằng Jupyter hoặc VS Code rồi chạy từng ô cũng được. Chỉ cần giữ đúng thứ tự trên và chọn kernel là `.venv`.

## Tập test được khóa thế nào

`src/data.load_test` từ chối đọc test nếu biến môi trường tương ứng chưa bằng `1`: `FINAL_EVAL` cho vòng 1, `FINAL_EVAL_R2` cho vòng 2. Trước khi mở, mô hình đã chốt và mã băm của nó được ghi vào `configs/final_test_models.csv` (hàm `freeze_final_models` lấy mô hình đứng đầu CV5 trong `models/index.csv`) hoặc `configs/round2_selection.csv`. Hai tệp này đã có thì không bị ghi đè. Sau lần chấm đầu, dự đoán test và biên nhận được lưu trong `reports/predictions/test*/` và `reports/metadata/*_test_run.json`.

Ở những lần chạy sau, notebook chỉ đọc lại dự đoán đã lưu và đối chiếu mã băm, không cần bật biến nữa. Vì vậy, với bản sao từ Git, bước 6 và bước 8 chạy được ngay mà không phải mở lại test. Muốn chấm lại thật từ đầu thì xóa `configs/final_test_models.csv`, `configs/round2_selection.csv`, hai tệp `reports/metadata/*_test_run.json` và các thư mục `reports/predictions/test*/`. Khi ấy kết quả mới không còn là "nhìn test đúng một lần" nữa, nên ghi rõ điều này nếu đem vào báo cáo.

## Nguồn dữ liệu

- Rice (Cammeo and Osmancik), UCI 545: https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik
- Dry Bean, UCI 602: https://archive.ics.uci.edu/dataset/602/dry+bean+dataset
- Raisin, UCI 850: https://archive.ics.uci.edu/dataset/850/raisin

Các quyết định thực nghiệm chính được tóm tắt trong [DECISIONS.md](DECISIONS.md).
