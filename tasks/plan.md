# Kế hoạch báo cáo phân loại giống nông sản

| Phần | Việc thực hiện | Bằng chứng để đối soát |
|---|---|---|
| Nguồn và đơn vị quan sát | Tải riêng Rice, Dry Bean, Raisin từ UCI. Đối chiếu ID, URL tải, DOI, kích thước và SHA-256. Giải thích một dòng đại diện cho gì và ý nghĩa các cột. | Script tải, hồ sơ nguồn và từ điển biến ở notebook 1 |
| Xác thực trước khi chia | Kiểm tiêu đề, tên cột, kiểu, giá trị thiếu, số vô hạn, miền đo và tập nhãn. Rà vector trùng với nhãn giống hoặc xung đột. Giữ bản đầu của nhóm cùng nhãn, lưu ID từng dòng dư. | Bảng theo lớp thỏa gốc = sạch + loại ở notebook 2 |
| Chia mẫu | Cố định test 20% như đợt trước. Chia phân tầng 80% còn lại để được 64% train, 16% val. So mã băm test, kiểm độ phủ, giao ID và vector giữa cả ba tập, đếm từng giống và ghi độ lệch tỷ lệ. | Hai bảng split_sizes, split_counts và danh sách ID ở notebook 4 |
| EDA và biến đổi | Trên train, phân tích phân bố lớp, trung vị, tứ phân vị, ngoại lệ, tương quan và VIF. Thử log cho các cột kích thước, giữ nguyên các tỷ số. Chỉ fit scaler bên trong lượt train tương ứng. | Hình và nhận xét theo từng bộ ở notebook 1 và 3 |
| Huấn luyện và chọn cấu hình | So cùng năm fold trên train. Lấy Dummy làm mốc, so các mô hình đã học với XGBoost, Stacking, MLP. Kiểm tra dự đoán ngoài fold theo ID. So MLP với mô hình đứng đầu ở từng bộ và xem độ nhạy với seed. | Macro-F1 từng fold và trung bình, số fold thắng, cấu hình và số epoch ở notebook 5 |
| Đánh giá val | Giữ nguyên lựa chọn bằng CV. Huấn luyện lại trên toàn bộ train, tính macro-F1 và accuracy trên val. Tính precision, recall, F1 theo lớp, ma trận nhầm và bảng các mẫu sai. | Bảng tổng hợp, confusion matrix và ví dụ có ID ở notebook 6 |
| Giải thích và báo cáo cuối | Giải thích đóng góp đặc trưng của XGBoost bằng TreeSHAP. Nêu mức độ chồng lấn giữa các giống và giới hạn do val từng thuộc development cũ. Chốt mô hình trước khi mở test cho một lần báo cáo cuối. | Notebook thí nghiệm SHAP, bảng quyết định và [kết quả test cuối](../reports/test_results.csv) |

TabPFN được hoãn. Cách chia ba tập áp dụng cho số liệu trong báo cáo hiện tại.
