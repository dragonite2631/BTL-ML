# Phân loại giống nông sản bằng học máy

Ba bài toán độc lập dùng đặc trưng hình thái để phân biệt hai giống gạo, bảy giống đậu và hai giống nho khô. Mỗi bộ có **train 64%, validation 16%, test 20%**. Mọi mô hình trên cùng bộ đều dùng chung năm fold trong train.

| Bộ | Dòng gốc | Dòng sạch | Train | Val | Test |
|---|---:|---:|---:|---:|---:|
| Rice | 3.810 | 3.810 | 2.438 | 610 | 762 |
| Dry Bean | 13.611 | 13.543 | 8.667 | 2.167 | 2.709 |
| Raisin | 900 | 900 | 576 | 144 | 180 |

## Tải dữ liệu

Từ thư mục dự án, chạy trong Git Bash trên Windows hoặc Bash trên Linux/macOS. Script dùng thư viện chuẩn Python, tải từ UCI và kiểm SHA-256 khi chạy lại. Để lấy riêng một bộ, thêm tên `rice`, `dry_bean` hoặc `raisin` sau tên script. Notebook 1 cũng có ô chạy script này.

```bash
bash scripts/download_data.sh
```

## Sáu notebook trong báo cáo

| Bước | Câu hỏi và đầu ra |
|---|---|
| [1. Khám phá dữ liệu](notebooks/1_data_exploration.ipynb) | Mỗi cột đo gì? Tỷ lệ các giống, trung vị diện tích, ngoại lệ và tương quan trên train ra sao? [Hình EDA](reports/figures/eda/) |
| [2. Tiền xử lý](notebooks/2_data_preprocessing.ipynb) | Có dữ liệu thiếu, sai miền, xung đột nhãn hay dòng trùng không? Đối soát theo lớp và tra lại 68 dòng dư của Dry Bean. [Bảng xác thực](reports/tables/data_audit/) |
| [3. Biến đổi đặc trưng](notebooks/3_feature_engineering.ipynb) | Cột nào dùng log? Chuẩn hóa học từ phần nào của fold? [Lược đồ đầu vào](configs/feature_schema.json) |
| [4. Chia train, val, test](notebooks/4_train_test_split.ipynb) | Kiểm giao nhau theo ID và toàn bộ đặc trưng, tỷ lệ mỗi lớp và độ phủ của năm fold. [Số mẫu từng tập](reports/tables/data_audit/split_sizes.csv) |
| [5. Huấn luyện](notebooks/5_model_training.ipynb) | So sánh bằng macro-F1 trung bình năm fold trên train. MLP có vượt đối thủ đang dẫn đầu ở từng bộ không? Fit lại cấu hình đã chọn trên toàn bộ train. [Danh mục mô hình](models/index.csv) |
| [6. Đánh giá và phân tích lỗi](notebooks/6_model_evaluation.ipynb) | So CV với val, chấm mô hình dẫn đầu trên test và tra nhầm lẫn từng lớp qua row_id. [Bảng test cuối](reports/test_results.csv) |

## MLP so với mô hình dẫn đầu

| Bộ | Chọn bằng CV5 | CV5 của mô hình chọn | CV5 của MLP | Val của mô hình chọn | Val của MLP |
|---|---|---:|---:|---:|---:|
| Rice | Stacking (C=1) | 0,93409 | 0,93291 | 0,93612 | 0,92611 |
| Dry Bean | SVM | 0,94313 | 0,94239 | 0,94257 | 0,94259 |
| Raisin | SVM sau log | 0,86937 | 0,86070 | 0,84027 | 0,84722 |

MLP xếp sau ở cả ba phép so sánh CV5. Trên val, kết quả ở Dry Bean gần như bằng nhau, còn Raisin là bộ MLP nhỉnh hơn rõ nhất so với mô hình đã chọn. Con số này dựa trên 144 mẫu val của Raisin. [Bảng kết quả đủ 36 dòng](reports/evaluation_results.csv)

## Kết quả test cuối

| Bộ | Mô hình chốt bằng CV5 | Macro-F1 test | Mẫu sai / tổng |
|---|---|---:|---:|
| Rice | Stacking (C=1) | 0,91095 | 66 / 762 |
| Dry Bean | SVM | 0,93339 | 212 / 2.709 |
| Raisin | SVM sau biến đổi log | 0,89405 | 19 / 180 |

Dùng đúng ba pipeline đã fit trên train 64%. Mục 4 của notebook đánh giá có ma trận nhầm lẫn, recall và ví dụ sai theo từng giống. Khi chạy lại, notebook đọc dự đoán test đã ghi và đối chiếu mã băm. [Danh sách chốt trước khi chấm](configs/final_test_models.csv) · [Kết quả test](reports/test_results.csv) · [Notebook đánh giá](notebooks/6_model_evaluation.ipynb)

## Chạy lại trên Windows

Cài môi trường và thư viện bằng PowerShell. Dự án đã kiểm với các phiên bản trong `requirements.txt`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

Chạy lệnh tải ở trên trước. Khi dựng từ thư mục dữ liệu trống, chạy bước 2 để tạo bảng sạch, bước 4 để chia tập, rồi chạy EDA và biến đổi đặc trưng. Bước 3 có thể chạy lại sau bước 5 để điền bảng so sánh hai phiên bản SVM.

Bước 5 tạo lại mô hình `.pkl` và các dự đoán ngoài fold cần cho notebook thí nghiệm. Các dự đoán test đã chốt được lưu trong Git để có thể đối chiếu kết quả khi chạy lại bước 6.

```powershell
foreach ($stage in 2,4,1,3,5,6) {
    .\.venv\Scripts\python.exe -m src.notebook_run $stage
    if ($LASTEXITCODE -ne 0) { break }
}
```

## Thư mục

```text
data/
  raw/{rice,dry_bean,raisin}/     CSV gốc từ UCI
  processed/                     CSV sạch và nhật ký dòng bị loại
  splits/{train,val,test}/        Ba CSV theo bộ trong mỗi thư mục
scripts/download_data.sh          Tải toàn bộ dữ liệu
configs/                         Lưới tham số, lược đồ biến, mã băm test gốc
models/                          Pipeline đã fit trên train và danh mục kèm mã băm
notebooks/                       Sáu bước của báo cáo
  experiments/                   Các notebook thí nghiệm chi tiết
reports/
  metadata/{sources,labels,splits}/   Nguồn tải, mã nhãn, ID và danh sách fold
  figures/                       EDA, đường loss và confusion matrix
  tables/                        Thống kê, điểm theo fold và lỗi từng lớp
  predictions/                   Dự đoán theo ID mẫu
  logs/                          Nhật ký xác thực và các lượt huấn luyện
  evaluation_results.csv         Điểm CV trên train và điểm val
src/                             Mã dùng chung giữa sáu notebook
tests/                           Kiểm tra dữ liệu và tính toàn vẹn
```

## Cách đọc điểm số

Chọn cấu hình theo trung bình macro-F1 của năm fold trên train. Với MLP, điểm chính lấy ở seed 42 và báo cáo thêm độ dao động giữa các seed. Sau khi chọn, fit lại trên toàn bộ train rồi đo trên val cố định. Mỗi hàng trong bảng kết quả ghi cả hai loại điểm và cờ chọn bằng CV. Biên bản lưu `row_id` và mã băm cho cả ba tập. Ba tệp test khớp với đợt thí nghiệm đầu tiên.

Val mới lấy từ phần development từng dùng trong đợt 80/20. Các thí nghiệm hiện tại tách val khỏi CV và fit. Đợt đánh giá cuối dùng ba mô hình đã chốt theo CV5 và tập test được giữ nguyên từ đầu. TabPFN đang hoãn theo quyết định của nhóm. Phần mở rộng hiện có Stacking, MLP và [notebook giải thích XGBoost bằng SHAP](notebooks/experiments/08c_xgb_shap_dev.ipynb).

[Kế hoạch báo cáo](tasks/plan.md) · [Tiến độ](tasks/todo.md) · [Quyết định thực nghiệm](DECISIONS.md)

## Nguồn

- Rice, UCI 545. [Rice (Cammeo and Osmancik)](https://archive.ics.uci.edu/dataset/545/rice%2Bcammeo%2Band%2Bosmancik)
- Dry Bean, UCI 602. [Dry Bean Dataset](https://archive.ics.uci.edu/dataset/602/dry%2Bbean%2Bdataset)
- Raisin, UCI 850. [Raisin](https://archive.ics.uci.edu/dataset/850/raisin)
- Cách tổ chức sáu notebook tham khảo cách đặt câu hỏi và nhận xét sau bảng, hình. [Card-fraud-detection](https://github.com/ngwkhai/Card-fraud-detection/tree/24fe50682b13fe89e0ae819c21e3340c9a9ecdbe/notebooks)
