# Quyết định thực nghiệm hiện hành

| Quyết định | Cách áp dụng |
|---|---|
| Mỗi bộ là một bài toán phân loại riêng | Giữ nhãn và bảng mã riêng cho Rice, Dry Bean và Raisin. |
| Làm sạch trước khi chia | Loại các bản dư trùng đặc trưng và cùng nhãn, giữ ID sớm nhất và lưu ánh xạ. Chặn dữ liệu xung đột nhãn. |
| Ba tập cố định, seed 42 | Giữ nguyên 20% test cũ. Tách 16% val và 64% train từ phần còn lại bằng phân tầng. |
| Chọn bằng CV5 trên train | Mọi mô hình dùng cùng năm fold. So MLP ở seed 42 với mô hình dẫn đầu và kiểm thêm các seed khác. |
| Fit lại trên toàn bộ train rồi chấm val | Mỗi mô hình lưu kèm split ID và SHA-256. Val mới từng thuộc development cũ, nên vẫn giữ test cho đánh giá cuối. |
| Cất metadata bên ngoài thư mục dữ liệu | Dùng script tải từ UCI. CSV nằm trong data, tài liệu nguồn, nhãn và biên bản chia nằm trong reports/metadata. |
| Chốt mô hình và chấm test | Rice dùng Stacking (C=1), Dry Bean dùng SVM, Raisin dùng SVM sau log. Cả ba đứng đầu theo CV5 trên train. Ghi mã băm của pipeline trước khi mở test và lưu dự đoán theo từng ID. [Kết quả](reports/test_results.csv) |
| Hoãn TabPFN | Tiếp tục các mô hình ML, Stacking, MLP và giải thích XGBoost bằng SHAP. |

