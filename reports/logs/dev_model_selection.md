# Kết quả chọn mô hình trên train

| Bộ dữ liệu | Mô hình ở G3 | Macro-F1 G3 | Mô hình được chọn | Macro-F1 mới | Số fold vượt G3 | Lỗi đã sửa | Lỗi mới |
|---|---|---:|---|---:|---:|---:|---:|
| rice | svm | 0.93212 | stack_C1 | 0.93409 | 3/5 | 13 | 8 |
| dry_bean | svm | 0.94313 | svm | 0.94313 | 0/5 | 0 | 0 |
| raisin | svm | 0.86928 | log_svm | 0.86937 | 1/5 | 2 | 2 |

Điểm là macro-F1 trung bình qua 5 fold train dùng để chọn cấu hình. Mô hình mang tiền tố log dùng log(1+x) trên các biến kích thước; stack kết hợp KNN, SVM và Random Forest. Xem ma trận, recall và 15 mẫu lỗi của mỗi bộ trong notebook 08b. Tập test được giữ riêng cho lần đánh giá cuối.
