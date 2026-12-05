"""Build the G3 report from the E1 development scores and out-of-fold predictions."""

import pandas as pd

from src.data import load_train
from src.source import ROOT
from src.splits import save


MODEL_NAMES = {"dummy": "Dummy", "lr": "Hồi quy logistic", "gnb": "GaussianNB",
               "knn": "KNN", "dt": "Cây quyết định", "rf": "Random Forest",
               "svm": "SVM", "xgb": "XGBoost"}
DATASET_NAMES = {"rice": "Rice", "dry_bean": "Dry Bean", "raisin": "Raisin"}


def build_dev_review(summary, root=ROOT):
    lines = ["# G3 — So sánh mô hình trên train", "",
             "Điểm trong bảng là macro-F1 trung bình của năm fold phân tầng, tính ở cấu hình tốt nhất của từng mô hình. Mỗi lớp có trọng số như nhau khi tính macro-F1.", "",
             "| Mô hình | Cấu hình mỗi bộ | Lượt huấn luyện mỗi bộ | Rice | Dry Bean | Raisin |",
             "|---|---:|---:|---:|---:|---:|"]
    for model, name in MODEL_NAMES.items():
        result = summary[summary.model.eq(model)].set_index("dataset")
        budget = result[["n_configs", "n_fits"]].drop_duplicates()
        if len(budget) != 1:
            raise ValueError(f"{model}: ngân sách khác nhau giữa các bộ dữ liệu.")
        counts = budget.iloc[0]
        scores = " | ".join(f"{result.at[ds, 'macro_f1']:.4f}" for ds in DATASET_NAMES)
        lines.append(f"| {name} | {counts.n_configs} | {counts.n_fits} | {scores} |")
    lines.extend(["", "## Mô hình dẫn đầu và lỗi thường gặp trên train", "",
                  "Mỗi mẫu có một dự đoán từ fold mà mẫu đó được dành cho validation. Tỷ lệ nhầm bên dưới lấy số mẫu bị nhầm theo một chiều chia cho tổng số mẫu mang nhãn thật tương ứng.", ""])
    for ds, name in DATASET_NAMES.items():
        best = summary.loc[summary[summary.dataset.eq(ds)].macro_f1.idxmax()]
        predictions = pd.read_csv(root / "reports/predictions/e1" / f"{ds}_{best.model}_oof.csv")
        _, y, ids, labels = load_train(ds, root)
        actual = predictions.set_index("row_id", verify_integrity=True)["y_true"].sort_index()
        expected = pd.Series(y, index=ids).sort_index()
        pd.testing.assert_series_equal(actual, expected, check_names=False)
        mistakes = predictions[predictions.y_true.ne(predictions.y_pred)]
        detail = (f"- **{name}**. {MODEL_NAMES[best.model]} đạt macro-F1 {best.macro_f1:.4f} "
                  f"(độ lệch chuẩn giữa fold {best.sd_fold:.4f}) và accuracy {best.accuracy:.4f}. "
                  f"Mô hình phân loại sai {len(mistakes)}/{len(predictions)} mẫu.")
        if len(mistakes):
            counts = mistakes.groupby(["y_true", "y_pred"]).size()
            truth, predicted = counts.idxmax()
            number = counts.at[(truth, predicted)]
            support = predictions.y_true.eq(truth).sum()
            detail += (f" Hướng nhầm nhiều nhất là {labels[str(truth)]} → {labels[str(predicted)]}, "
                       f"gồm {number}/{support} mẫu có nhãn thật {labels[str(truth)]} ({number/support:.1%}).")
        lines.append(detail)
    lines.extend(["", "## Quyết định về ngân sách", "",
                  f"Đã chạy {int(summary.n_fits.sum())} lượt huấn luyện. Số cấu hình thử khác nhau giữa các mô hình, nên thứ hạng phản ánh cả mô hình và lưới đã khảo sát. Cùng năm fold được dùng để chọn cấu hình và tính điểm. Tập test dành cho đánh giá cuối.", "",
                  "Ba lựa chọn ở G3 gồm giữ lưới hiện tại, phân bổ số lượt thử bằng nhau cho các mô hình cần tinh chỉnh, hoặc mở rộng riêng lưới XGBoost."])
    report = "\n".join(lines) + "\n"
    save(root / "reports/logs/g3_model_review.md", report.encode("utf-8"))
    return report
