"""Hình minh họa cho Phần 2 (cơ sở lý thuyết) và Phần 4 của báo cáo.

Chạy: python -m src.theory_figures   → reports/figures/theory/*.png
Chỉ dùng train/val; không đọc test.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

from src.data import ROOT, load_train, load_val
from src import interpret

OUT = ROOT / "reports/figures/theory"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
BLUE_BG, ORANGE_BG = "#cce3fd", "#fde0cf"
INK, QUIET, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": QUIET,
                     "xtick.color": QUIET, "ytick.color": QUIET, "axes.titlecolor": INK,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def rice_2d(n=700, seed=0):
    X, y, _, names = load_train("rice")
    cols = ["Major_Axis_Length", "Eccentricity"]
    Z = StandardScaler().fit_transform(X[cols])
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Z), n, replace=False)
    return Z, y, idx, names, cols


def boundary(ax, model, Z, y, idx, title, lim=3.2):
    model.fit(Z, y)
    g = np.linspace(-lim, lim, 300)
    xx, yy = np.meshgrid(g, g)
    pred = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, pred, levels=[-.5, .5, 1.5], colors=[BLUE_BG, ORANGE_BG])
    ax.contour(xx, yy, pred, levels=[.5], colors=INK, linewidths=1)
    ax.scatter(Z[idx, 0], Z[idx, 1], c=np.where(y[idx] == 0, BLUE, ORANGE), s=7, linewidths=0, alpha=.75)
    acc = (model.predict(Z) == y).mean()
    ax.set_title(f"{title}\nđộ chính xác train {acc:.3f}".replace(".", ","), fontsize=9.5)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xticks([]); ax.set_yticks([])


def fig_boundaries():
    Z, y, idx, _, cols = rice_2d()
    names = interpret.labels_of("rice")
    models = [
        (LogisticRegression(), "Logistic Regression"),
        (GaussianNB(), "Gaussian Naive Bayes"),
        (KNeighborsClassifier(15), "KNN (k = 15)"),
        (DecisionTreeClassifier(max_depth=4, random_state=0), "Cây quyết định (sâu 4)"),
        (RandomForestClassifier(200, max_depth=6, random_state=0), "Random Forest (200 cây)"),
        (XGBClassifier(n_estimators=200, max_depth=3, learning_rate=.1, verbosity=0), "XGBoost (200 cây)"),
        (SVC(C=1, gamma=1), "SVM nhân RBF"),
        (MLPClassifier((32, 16), max_iter=800, random_state=0), "MLP (32, 16)"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.4), layout="constrained")
    for ax, (m, t) in zip(axes.flat, models):
        boundary(ax, m, Z, y, idx, t)
    for ax in axes[:, 0]:
        ax.set_ylabel("Eccentricity (chuẩn hóa)")
    for ax in axes[1]:
        ax.set_xlabel("Major_Axis_Length (chuẩn hóa)")
    h = [plt.Line2D([], [], marker="o", ls="", color=BLUE, label=names[0]),
         plt.Line2D([], [], marker="o", ls="", color=ORANGE, label=names[1])]
    fig.legend(handles=h, loc="outside upper center", ncol=2, frameon=False)
    save(fig, "decision_boundaries_rice.png")


def fig_svm():
    Z, y, idx, names, _ = rice_2d(n=160, seed=3)
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), layout="constrained")
    # (a) biên cứng/mềm với nhân tuyến tính
    ax = axes[0]
    Zs, ys = Z[idx], y[idx]
    m = SVC(kernel="linear", C=1).fit(Zs, ys)
    g = np.linspace(-3.2, 3.2, 300)
    xx, yy = np.meshgrid(g, g)
    d = m.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contour(xx, yy, d, levels=[-1, 0, 1], colors=[QUIET, INK, QUIET], linestyles=["--", "-", "--"], linewidths=[1, 1.5, 1])
    ax.scatter(Zs[:, 0], Zs[:, 1], c=np.where(ys == 0, BLUE, ORANGE), s=12, linewidths=0)
    sv = m.support_vectors_
    ax.scatter(sv[:, 0], sv[:, 1], s=46, facecolors="none", edgecolors=INK, linewidths=.8)
    ax.set_title("Nhân tuyến tính: đường liền là ranh giới,\nnét đứt là lề, vòng tròn là vectơ hỗ trợ", fontsize=9.5)
    ax.set_xlim(-3.2, 3.2); ax.set_ylim(-3.2, 3.2); ax.set_xticks([]); ax.set_yticks([])
    for ax, gamma in zip(axes[1:], [0.1, 1, 30]):
        boundary(ax, SVC(C=1, gamma=gamma), Z, y, idx, f"Nhân RBF, γ = {gamma}")
    axes[0].set_ylabel("Eccentricity (chuẩn hóa)")
    for ax in axes:
        ax.set_xlabel("Major_Axis_Length (chuẩn hóa)")
    save(fig, "svm_margin_gamma.png")


def fig_tree():
    X, y, _, _ = load_train("rice")
    names = interpret.labels_of("rice")
    m = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X, y)
    fig, ax = plt.subplots(figsize=(11, 4.6))
    plot_tree(m, feature_names=list(X.columns), class_names=list(names), filled=False, impurity=True,
              proportion=False, rounded=True, fontsize=9, ax=ax)
    save(fig, "decision_tree_rice.png")


def box(ax, x, y, w, h, text, fc="white", ec=AXIS, fs=9, weight="normal"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.1))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, weight=weight, color=INK)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=QUIET, lw=1, shrinkA=0, shrinkB=0))


def fig_mlp():
    fig = plt.figure(figsize=(11, 4.4))
    ax = fig.add_axes([0, 0, .74, 1]); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 6)
    layers = [(1, 7, "Đầu vào\n7 đặc trưng\n(đã chuẩn hóa z-score)", 7),
              (3.8, 9, "Tầng ẩn 1\n32 nơ-ron, ReLU", 32),
              (6.4, 7, "Tầng ẩn 2\n16 nơ-ron, ReLU", 16),
              (9, 2, "Đầu ra\n2 logit → softmax\n→ xác suất 2 giống", 2)]
    pos = []
    for x, k, label, n in layers:
        ys = np.linspace(4.9 - (k - 1) * .5 / 2 * 1, 4.9 - (k - 1) * .5 / 2 * 1 + (k - 1) * .5, k)
        ys = np.linspace(3 - (k - 1) * .25, 3 + (k - 1) * .25, k)
        pos.append((x, ys))
        ax.text(x, .35, label, ha="center", va="center", fontsize=9, color=INK)
    for (x0, y0s), (x1, y1s) in zip(pos[:-1], pos[1:]):
        for a in y0s:
            for b in y1s:
                ax.plot([x0, x1], [a, b], color=GRID, lw=.5, zorder=1)
    colors = [QUIET, BLUE, BLUE, ORANGE]
    for (x, ys), (_, k, _, n), c in zip(pos, layers, colors):
        for i, yv in enumerate(ys):
            if n > k and i == k // 2:
                ax.text(x, yv, "⋮", ha="center", va="center", fontsize=13, color=QUIET)
                continue
            ax.add_patch(Circle((x, yv), .14, fc="white", ec=c, lw=1.4, zorder=2))
    ax.text(5.1, 5.75, "Lan truyền xuôi: h = ReLU(W·x + b) qua từng tầng. Lan truyền ngược: gradient của cross-entropy cập nhật W, b bằng AdamW",
            ha="center", fontsize=9, color=QUIET)
    ax2 = fig.add_axes([.8, .3, .18, .45])
    z = np.linspace(-3, 3, 100)
    ax2.plot(z, np.maximum(z, 0), color=BLUE, lw=2)
    ax2.axhline(0, color=AXIS, lw=.8); ax2.axvline(0, color=AXIS, lw=.8)
    ax2.set_title("ReLU(z) = max(0, z)", fontsize=9.5)
    ax2.set_xticks([-3, 0, 3]); ax2.set_yticks([0, 3])
    save(fig, "mlp_architecture.png")


def fig_ensemble():
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.9), layout="constrained")
    titles = ["Bagging (Random Forest)", "Boosting (XGBoost)", "Stacking", "Soft voting"]
    for ax, t in zip(axes, titles):
        ax.axis("off"); ax.set_xlim(0, 4); ax.set_ylim(0, 5); ax.set_title(t, fontsize=10.5, weight="bold")
    # bagging
    ax = axes[0]
    box(ax, 2, 4.4, 2.6, .55, "Tập train")
    for x in (.7, 2, 3.3):
        box(ax, x, 3.1, 1.05, .55, "mẫu\nbootstrap", fs=8); arrow(ax, 2, 4.1, x, 3.4)
        box(ax, x, 1.9, 1.05, .55, "cây", fs=8.5); arrow(ax, x, 2.8, x, 2.2)
        arrow(ax, x, 1.6, 2, .95)
    box(ax, 2, .7, 2.6, .5, "bỏ phiếu / trung bình", fc="#eef5fd", ec=BLUE)
    # boosting
    ax = axes[1]
    ys = [4.3, 3.1, 1.9]
    for i, yv in enumerate(ys):
        box(ax, 1.1, yv, 1.5, .55, f"cây {i + 1}", fs=9)
        if i: arrow(ax, 1.1, ys[i - 1] - .28, 1.1, yv + .28)
        ax.text(2.0, yv, "phần dư\n(lỗi còn lại)" if i < 2 else "", fontsize=8, color=QUIET, va="center")
    box(ax, 2, .7, 3.2, .5, "tổng có trọng số các cây", fc="#eef5fd", ec=BLUE)
    arrow(ax, 1.1, 1.62, 1.6, .95)
    ax.text(3.2, 3.7, "cây sau\nhọc sửa\nlỗi cây trước", fontsize=8, color=QUIET, ha="center")
    # stacking
    ax = axes[2]
    for x, n in zip((.7, 2, 3.3), ("KNN", "SVM", "RF")):
        box(ax, x, 4.0, 1.0, .55, n); arrow(ax, x, 3.7, x, 3.05)
        box(ax, x, 2.75, 1.0, .55, "dự đoán\nngoài fold", fs=7.5); arrow(ax, x, 2.45, 2, 1.65)
    box(ax, 2, 1.35, 2.9, .55, "mô hình meta (Logistic Regression)", fc="#eef5fd", ec=BLUE, fs=8.5)
    arrow(ax, 2, 1.05, 2, .55); ax.text(2, .3, "dự đoán cuối", ha="center", fontsize=9)
    # soft voting
    ax = axes[3]
    for x, n, p in zip((.7, 2, 3.3), ("SVM", "XGBoost", "MLP"), ("0,62", "0,48", "0,57")):
        box(ax, x, 4.0, 1.05, .55, n, fs=8.5); arrow(ax, x, 3.7, x, 3.05)
        box(ax, x, 2.75, 1.05, .55, f"P(lớp A)\n= {p}", fs=8); arrow(ax, x, 2.45, 2, 1.65)
    box(ax, 2, 1.35, 2.9, .55, "trung bình = 0,557 → chọn lớp A", fc="#eef5fd", ec=BLUE, fs=8.5)
    ax.text(2, .55, "Số xác suất chỉ để minh họa", ha="center", fontsize=8, color=QUIET)
    save(fig, "ensembles.png")


def fig_split():
    fig, ax = plt.subplots(figsize=(11, 3.9)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 10)
    ax.text(0, 9.4, "Dữ liệu sạch (chia phân tầng theo nhãn, seed 42)", fontsize=10, weight="bold")
    parts = [(0, 64, "Train 64%", "#eef5fd", BLUE), (64, 16, "Val 16%", "#fff4e0", YELLOW), (80, 20, "Test 20%", "#fde0cf", ORANGE)]
    for x, w, t, fc, ec in parts:
        ax.add_patch(FancyBboxPatch((x + .3, 7.2), w - .6, 1.4, boxstyle="round,pad=0,rounding_size=.6", fc=fc, ec=ec, lw=1.2))
        ax.text(x + w / 2, 7.9, t, ha="center", va="center", fontsize=10)
    ax.text(72, 6.3, "kiểm tra\nmô hình đã chọn", ha="center", fontsize=8.5, color=QUIET)
    ax.text(90, 6.3, "chỉ mở khi\nđánh giá cuối", ha="center", fontsize=8.5, color=QUIET)
    ax.text(32, 6.5, "huấn luyện, tinh chỉnh, so sánh mô hình", ha="center", fontsize=8.5, color=QUIET)
    ax.text(0, 5.3, "Kiểm định chéo 5 fold trên phần train (5 fold cố định, dùng chung cho mọi mô hình)", fontsize=9.5)
    for r in range(5):
        y0 = 4.2 - r * .85
        ax.text(-1, y0 + .3, f"Lượt {r + 1}", ha="right", va="center", fontsize=8.5, color=QUIET)
        for f in range(5):
            score = f == r
            ax.add_patch(FancyBboxPatch((f * 12.8 + .3, y0), 12.2, .6, boxstyle="round,pad=0,rounding_size=.3",
                                        fc=ORANGE_BG if score else "#eef5fd", ec=ORANGE if score else BLUE, lw=.9))
            ax.text(f * 12.8 + 6.4, y0 + .3, "chấm điểm" if score else "huấn luyện", ha="center", va="center", fontsize=8)
    ax.text(66, 2.6, "Mỗi mẫu train được chấm đúng một lần,\nbởi mô hình chưa từng thấy nó\n(dự đoán ngoài fold, OOF).\n\nCV5 = trung bình Macro-F1 của 5 lượt.",
            fontsize=9, color=INK, va="center")
    save(fig, "split_and_cv.png")


def fig_baseline_dots():
    rows = {"Logistic Regression": (0.93211, 0.93613, 0.86251), "Gaussian NB": (0.92241, 0.85666, 0.83161),
            "KNN": (0.93078, 0.93635, 0.85362), "Cây quyết định": (0.91948, 0.91818, 0.85394),
            "Random Forest": (0.92574, 0.93477, 0.85041), "SVM": (0.93212, 0.94313, 0.86928),
            "XGBoost": (0.92953, 0.94094, 0.84670)}
    df = pd.DataFrame(rows, index=["Rice", "Dry Bean", "Raisin"]).T
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), layout="constrained")
    for ax, ds in zip(axes, df.columns):
        s = df[ds].sort_values()
        lo = s.min() - .01
        ax.hlines(range(len(s)), lo, s.values, color=GRID, lw=1)
        ax.plot(s.values, range(len(s)), "o", color=BLUE, ms=7)
        best = s.idxmax()
        ax.plot(s[best], len(s) - 1, "o", color=ORANGE, ms=8)
        for i, v in enumerate(s.values):
            ax.text(v + .001, i, f"{v:.3f}".replace(".", ","), va="center", fontsize=8.5, color=QUIET)
        ax.set_yticks(range(len(s)), s.index)
        ax.set_xlim(lo, s.max() + .012)
        ax.set_title(ds); ax.set_xlabel("Macro-F1 trung bình 5 fold")
        ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True)
    save(fig, "baseline_cv5.png")


def fig_ig():
    model = interpret.load_model("rice", "mlp")
    X, y, ids, names = load_val("rice")
    i = int(np.flatnonzero(ids == 1429)[0])
    scaler, net = interpret.mlp_parts(model)
    x = scaler.transform(X.iloc[[i]])
    a, b = 0, 1   # thật Cammeo (0), bị đoán Osmancik (1)
    direction = np.zeros((1, 2)); direction[0, b], direction[0, a] = 1, -1
    alphas = np.linspace(0, 1, 65)
    with torch.no_grad():
        path = torch.tensor(alphas[:, None] * x, dtype=torch.float32)
        F = (net(path).numpy() @ direction[0])
    ig, gap = interpret.integrated_gradients(net, x, direction)
    s = pd.Series(ig[0], index=X.columns).sort_values()
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), layout="constrained", width_ratios=[1, 1.15])
    ax = axes[0]
    ax.plot(alphas, F, color=BLUE, lw=2)
    ax.axhline(0, color=AXIS, lw=.8)
    ax.annotate(f"F(x′) = {F[0]:.2f}".replace(".", ","), (0, F[0]), (0.05, F[0] + .6), fontsize=9, color=QUIET, arrowprops=dict(arrowstyle="-", color=AXIS))
    ax.annotate(f"F(x) = {F[-1]:.2f}".replace(".", ","), (1, F[-1]), (.62, F[-1] - .2), fontsize=9, color=QUIET, arrowprops=dict(arrowstyle="-", color=AXIS))
    ax.set_xlabel("α: đi từ điểm gốc x′ (α = 0) đến mẫu x (α = 1)")
    ax.set_ylabel("logit Osmancik − logit Cammeo")
    ax.set_title("Đầu ra của MLP dọc đường thẳng x′ → x", fontsize=10)
    ax.grid(color=GRID, lw=.6)
    ax = axes[1]
    ax.barh(s.index, s.values, color=np.where(s.values > 0, ORANGE, BLUE), height=.6)
    ax.axvline(0, color=AXIS, lw=.8)
    ax.set_title(f"Đóng góp IG từng đặc trưng (tổng = {s.sum():.2f} ≈ F(x) − F(x′) = {F[-1] - F[0]:.2f})".replace(".", ","), fontsize=10)
    ax.set_xlabel("cam: đẩy về Osmancik (lớp bị đoán) · xanh: kéo về Cammeo (lớp thật)")
    save(fig, "ig_explained_rice_1429.png")


if __name__ == "__main__":
    fig_split(); fig_boundaries(); fig_svm(); fig_tree(); fig_mlp(); fig_ensemble(); fig_baseline_dots(); fig_ig()
