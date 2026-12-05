# G3 — So sánh mô hình trên train

Điểm trong bảng là macro-F1 trung bình của năm fold phân tầng, tính ở cấu hình tốt nhất của từng mô hình. Mỗi lớp có trọng số như nhau khi tính macro-F1.

| Mô hình | Cấu hình mỗi bộ | Lượt huấn luyện mỗi bộ | Rice | Dry Bean | Raisin |
|---|---:|---:|---:|---:|---:|
| Dummy | 2 | 10 | 0.4768 | 0.1324 | 0.4945 |
| Hồi quy logistic | 3 | 15 | 0.9321 | 0.9361 | 0.8625 |
| GaussianNB | 3 | 15 | 0.9224 | 0.8567 | 0.8316 |
| KNN | 8 | 40 | 0.9308 | 0.9363 | 0.8536 |
| Cây quyết định | 8 | 40 | 0.9195 | 0.9182 | 0.8539 |
| Random Forest | 6 | 30 | 0.9257 | 0.9348 | 0.8504 |
| SVM | 12 | 60 | 0.9321 | 0.9431 | 0.8693 |
| XGBoost | 4 | 20 | 0.9295 | 0.9409 | 0.8467 |

## Mô hình dẫn đầu và lỗi thường gặp trên train

Mỗi mẫu có một dự đoán từ fold mà mẫu đó được dành cho validation. Tỷ lệ nhầm bên dưới lấy số mẫu bị nhầm theo một chiều chia cho tổng số mẫu mang nhãn thật tương ứng.

- **Rice**. SVM đạt macro-F1 0.9321 (độ lệch chuẩn giữa fold 0.0051) và accuracy 0.9336. Mô hình phân loại sai 162/2438 mẫu. Hướng nhầm nhiều nhất là Osmancik → Cammeo, gồm 82/1395 mẫu có nhãn thật Osmancik (5.9%).
- **Dry Bean**. SVM đạt macro-F1 0.9431 (độ lệch chuẩn giữa fold 0.0069) và accuracy 0.9309. Mô hình phân loại sai 599/8667 mẫu. Hướng nhầm nhiều nhất là SIRA → DERMASON, gồm 161/1687 mẫu có nhãn thật SIRA (9.5%).
- **Raisin**. SVM đạt macro-F1 0.8693 (độ lệch chuẩn giữa fold 0.0303) và accuracy 0.8697. Mô hình phân loại sai 75/576 mẫu. Hướng nhầm nhiều nhất là Besni → Kecimen, gồm 48/288 mẫu có nhãn thật Besni (16.7%).

## Quyết định về ngân sách

Đã chạy 690 lượt huấn luyện. Số cấu hình thử khác nhau giữa các mô hình, nên thứ hạng phản ánh cả mô hình và lưới đã khảo sát. Cùng năm fold được dùng để chọn cấu hình và tính điểm. Tập test dành cho đánh giá cuối.

Ba lựa chọn ở G3 gồm giữ lưới hiện tại, phân bổ số lượt thử bằng nhau cho các mô hình cần tinh chỉnh, hoặc mở rộng riêng lưới XGBoost.
