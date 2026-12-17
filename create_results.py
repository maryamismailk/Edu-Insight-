import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path
from sklearn.metrics import ConfusionMatrixDisplay

# Create results folder
Path("results").mkdir(exist_ok=True)


# ==========================================
# 1. CLASSIFICATION REPORT
# ==========================================

report_data = {
    "precision": {
        "False": 0.63,
        "True": 0.97,
        "accuracy": None,
        "macro avg": 0.80,
        "weighted avg": 0.93
    },
    "recall": {
        "False": 0.70,
        "True": 0.95,
        "accuracy": None,
        "macro avg": 0.83,
        "weighted avg": 0.93
    },
    "f1-score": {
        "False": 0.66,
        "True": 0.96,
        "accuracy": 0.93,
        "macro avg": 0.81,
        "weighted avg": 0.93
    },
    "support": {
        "False": 1908,
        "True": 17501,
        "accuracy": 19409,
        "macro avg": 19409,
        "weighted avg": 19409
    }
}

report_df = pd.DataFrame(report_data)

report_df.to_csv(
    "results/classification_report.csv",
    index=True
)

print("1. Classification report created!")


# ==========================================
# 2. CONFUSION MATRIX
# ==========================================

cm = np.array([
    [1336, 572],
    [795, 16706]
])

labels = ["Bad Review", "Good Review"]

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

disp.plot(
    cmap="Blues",
    values_format="d"
)

plt.title("TF-IDF + SVM Confusion Matrix")
plt.tight_layout()

plt.savefig(
    "results/confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("2. Confusion matrix created!")


# ==========================================
# 3. SENTIMENT DISTRIBUTION
# ==========================================

sentiments = ["Bad Review", "Good Review"]
counts = [1908, 17501]

plt.figure(figsize=(8, 5))

plt.bar(
    sentiments,
    counts
)

plt.title("Distribution of Student Reviews")
plt.xlabel("Review Classification")
plt.ylabel("Number of Reviews")

plt.tight_layout()

plt.savefig(
    "results/sentiment_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("3. Sentiment distribution created!")


# ==========================================
# FINISHED
# ==========================================

print("\nAll three result files created successfully!")