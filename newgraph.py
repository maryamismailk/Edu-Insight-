import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

dataset = pd.read_csv("data/cleaned2_reviews.csv")

texts = dataset["review"].astype(str).tolist()
labels = dataset["label.2"].tolist()


X_text_train, X_text_test, y_train, y_test = train_test_split(
    texts,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

bundle = joblib.load("best_model_bundle.pkl")

model = bundle["model"]
vectorizer = bundle["vectorizer"]


X_train = vectorizer.transform(X_text_train)
X_test = vectorizer.transform(X_text_test)


train_predictions = model.predict(X_train)
test_predictions = model.predict(X_test)

train_f1 = f1_score(
    y_train,
    train_predictions,
    average="macro"
)

test_f1 = f1_score(
    y_test,
    test_predictions,
    average="macro"
)



overfitting_gap = train_f1 - test_f1

print("\nTF-IDF + SVM OVERFITTING ANALYSIS")

print("Training Macro F1:", round(train_f1, 4))
print("Testing Macro F1:", round(test_f1, 4))
print("Overfitting Gap:", round(overfitting_gap, 4))

plt.figure(figsize=(9, 6))

plt.plot(
    ["Training Data", "Testing Data"],
    [train_f1, test_f1],
    marker="o",
    linewidth=2,
    markersize=8,
    label="TF-IDF + SVM"
)

# Display scores above the points
plt.text("Training Data", train_f1 + 0.02, f"{train_f1:.4f}", ha="center")
plt.text("Testing Data", test_f1 + 0.02, f"{test_f1:.4f}", ha="center")

plt.ylabel("Macro F1 Score")
plt.xlabel("Dataset")
plt.title("Training vs Testing Overfitting Analysis - TF-IDF + SVM")

plt.ylim(0, 1.08)
plt.grid(axis="y", alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig("svm_tfidf_overfitting_graph.png", dpi=300)
plt.show()