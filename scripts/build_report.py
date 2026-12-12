"""Cập nhật bảng kết quả tiếng Việt và biểu đồ từ các chỉ số đã lưu."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
metrics = json.loads((ROOT / "Data/metrics.json").read_text(encoding="utf-8"))
results = pd.DataFrame(metrics["results"])
pca = results[results.method == "PCA"]
model_labels = {
    "K-Nearest Neighbors (KNN)": "K láng giềng gần nhất (KNN)",
    "Decision Tree": "Cây quyết định", "Naive Bayes": "Naive Bayes",
    "Logistic Regression": "Hồi quy logistic",
}
method_labels = {"Correlation": "Chọn theo tương quan", "RFE": "RFE", "PCA": "PCA"}

def percent(value):
    return f"{value:.2%}".replace(".", ",")

def decimal(value):
    return f"{value:.3f}".replace(".", ",")

lines = [
    f"**Tập huấn luyện: {metrics['train_rows']} mẫu · Tập kiểm tra: {metrics['test_rows']} mẫu · random_state=42.**",
    "", "Kết quả trên tập kiểm tra của các mô hình PCA được xuất cho ứng dụng:", "",
    "| Mô hình | Độ chính xác (Accuracy) | Precision | Recall | F1 | ROC-AUC |",
    "|---|---:|---:|---:|---:|---:|",
]
for _, row in pca.iterrows():
    lines.append(f"| {model_labels[row['model']]} | {percent(row.accuracy)} | {percent(row.precision)} | {percent(row.recall)} | {decimal(row.f1)} | {decimal(row.roc_auc)} |")
lines += ["", f"PCA giữ lại **{metrics['pca_components']} thành phần**, giải thích **{percent(metrics['pca_explained_variance'])}** phương sai trên tập huấn luyện.",
          "", "![So sánh độ chính xác trên tập kiểm tra của 12 cấu hình](docs/model_comparison.png)",
          "", "Kết quả đầy đủ: [Bảng CSV](Data/model_comparison.csv) · [Báo cáo JSON kèm ma trận nhầm lẫn](Data/metrics.json)."]
readme = ROOT / "README.md"
text = readme.read_text(encoding="utf-8")
start, tail = text.split("<!-- RESULTS_START -->", 1)
_, end = tail.split("<!-- RESULTS_END -->", 1)
readme.write_text(start + "<!-- RESULTS_START -->\n" + "\n".join(lines) + "\n<!-- RESULTS_END -->" + end, encoding="utf-8")

pivot = results.pivot(index="model", columns="method", values="accuracy")
fig, ax = plt.subplots(figsize=(10, 5.2), layout="constrained")
x = np.arange(len(pivot))
for offset, (method, color) in enumerate(zip(["Correlation", "RFE", "PCA"], ["#64748b", "#0891b2", "#2563eb"])):
    bars = ax.bar(x + (offset - 1) * .24, pivot[method] * 100, width=.24, label=method_labels[method], color=color)
    ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=3)
ax.set_xticks(x, [model_labels[name] for name in pivot.index])
ax.set_ylim(0, 100)
ax.set_ylabel("Độ chính xác trên tập kiểm tra (%)")
ax.set_title("So sánh 12 cấu hình phân loại bệnh tim · chia tập 80/20\nTiền xử lý chỉ học trên tập huấn luyện · random_state=42")
ax.legend(loc="lower right")
ax.spines[["top", "right"]].set_visible(False)
ax.set_axisbelow(True)
ax.grid(axis="y", alpha=.18)
(ROOT / "docs").mkdir(exist_ok=True)
fig.savefig(ROOT / "docs/model_comparison.png", dpi=180)
plt.close(fig)
print("Đã cập nhật bảng kết quả trong README và biểu đồ so sánh.")
