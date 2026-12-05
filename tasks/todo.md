# Tiến độ và đầu ra

| Mốc | Đối chiếu |
|---|---|
| Tải và xác thực nguồn | `scripts/download_data.sh` và ba bộ hồ sơ trong `reports/metadata/sources/` |
| Làm sạch và khóa ba tập | Bảng số mẫu sạch, train, val, test cùng tỷ lệ từng giống ở notebook 4 |
| EDA và giải thích cột | Từ điển đủ cả ba bộ, bảng phân phối theo lớp và nhận xét trong notebook 1 |
| CV5 và so MLP | Bảng `reports/tables/mlp/model_comparison.csv` cùng notebook 5 |
| Đánh giá trên val | Bảng `reports/evaluation_results.csv`, ma trận nhầm và ID các dòng sai ở notebook 6 |
| Đánh giá cuối trên test | Đã chấm ba mô hình chốt theo CV5. [Bảng test](../reports/test_results.csv) và mục 4 của notebook 6 ghi macro-F1, confusion matrix và các mẫu sai. |
| TabPFN | Hoãn theo quyết định của nhóm |

