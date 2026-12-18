# Quyết định thực nghiệm

| Quyết định | Cách áp dụng |
|---|---|
| Mỗi bộ là một bài toán riêng | Rice, Dry Bean và Raisin có nhãn, bảng mã và mô hình riêng. |
| Làm sạch trước khi chia | Loại các dòng trùng hoàn toàn đặc trưng và cùng nhãn, giữ ID sớm nhất và lưu ánh xạ. Dữ liệu xung đột nhãn bị chặn. Chỉ Dry Bean có 68 dòng trùng bị loại. |
| Ba tập cố định, seed 42 | Giữ nguyên 20% test của đợt đầu. Phần còn lại chia phân tầng thành 64% train và 16% val. |
| Chọn bằng CV5 trên train | Mọi mô hình dùng chung năm fold. Tiêu chí là macro-F1 trung bình năm fold. Val chỉ dùng để kiểm tra sau khi fit lại trên toàn train. |
| Chốt trước, mở test sau | Ghi tên mô hình và SHA-256 của pipeline vào `configs/final_test_models.csv`, rồi mới chấm test. Dự đoán được lưu theo `row_id` và đối chiếu mã băm ở mọi lần chạy sau. |
| Mô hình vòng 1 | Rice: Stacking (C=1). Dry Bean: SVM. Raisin: SVM sau log. Cả ba đứng đầu theo CV5. |
| Vòng 2 chỉ dùng train và val | Phân tích lỗi và giải thích mô hình (permutation, Integrated Gradients, TreeSHAP) trên OOF và val. Giả thuyết, ứng viên và quy tắc thay mô hình được ghi trước trong `configs/round2_plan.json`. |
| Quy tắc thay mô hình | Ứng viên phải có macro-F1 CV5 cao hơn, thắng ít nhất 4/5 fold và không kém quá 0,005 trên val. Chỉ Dry Bean qua quy tắc và đổi sang soft-vote SVM + XGBoost + MLP (3 seed). |
| Cách báo cáo test | Test vòng 1 là ước lượng chính. Test vòng 2 chỉ để xác nhận: Dry Bean 0,93380 so với 0,93339, McNemar p = 0,75. |
| Hoãn TabPFN | Không đưa vào phạm vi. Mã thử nghiệm ban đầu đã được bỏ khỏi repo. |
