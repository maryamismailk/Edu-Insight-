
import os
import joblib
import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from xgboost import XGBClassifier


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

if os.path.exists("embeddings_cache.pkl"):

    print("Loading saved embeddings...")

    embeddings = joblib.load("embeddings_cache.pkl")

    X_emb_train = embeddings["X_emb_train"]
    X_emb_test = embeddings["X_emb_test"]

else:

    print("Generating embeddings...")

    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

    X_emb_train = embedding_model.encode(
        X_text_train,
        show_progress_bar=True,
        batch_size=32
    )

    X_emb_test = embedding_model.encode(
        X_text_test,
        show_progress_bar=True,
        batch_size=32
    )

    joblib.dump({
        "X_emb_train": X_emb_train,
        "X_emb_test": X_emb_test
    }, "embeddings_cache.pkl")

    print("Embeddings saved.")

label_encoder = LabelEncoder()

y_train_encoded = label_encoder.fit_transform(y_train)

results = []


def evaluate_model(name, model, X_test, y_test):

    predictions = model.predict(X_test)

    if name.startswith("XGBoost"):
        predictions = label_encoder.inverse_transform(
            predictions.astype(int)
        )

    print("\n", name)
    print("Accuracy:", accuracy_score(y_test, predictions))
    print("Macro F1:", f1_score(
        y_test,
        predictions,
        average="macro"
    ))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Macro F1": f1_score(
            y_test,
            predictions,
            average="macro"
        )
    })


print("\nXGBOOST WITH CLASS WEIGHTS")

xgb_weights = compute_sample_weight(
    class_weight="balanced",
    y=y_train_encoded
)

xgb_weighted = XGBClassifier(
    objective="binary:logistic",
    eval_metric="logloss",
    n_estimators=200,
    max_depth=3,
    learning_rate=0.1,
    tree_method="hist",
    random_state=42,
    n_jobs=-1
)

xgb_weighted.fit(
    X_emb_train,
    y_train_encoded,
    sample_weight=xgb_weights
)

evaluate_model(
    "XGBoost With Weights",
    xgb_weighted,
    X_emb_test,
    y_test
)


print("\nXGBOOST WITHOUT CLASS WEIGHTS")

xgb_unweighted = XGBClassifier(
    objective="binary:logistic",
    eval_metric="logloss",
    n_estimators=200,
    max_depth=3,
    learning_rate=0.1,
    tree_method="hist",
    random_state=42,
    n_jobs=-1
)

xgb_unweighted.fit(
    X_emb_train,
    y_train_encoded
)

evaluate_model(
    "XGBoost Without Weights",
    xgb_unweighted,
    X_emb_test,
    y_test
)


print("\nPREPARING SVM SAMPLE")

X_svm_train, _, y_svm_train, _ = train_test_split(
    X_emb_train,
    y_train,
    train_size=8000,
    random_state=42,
    stratify=y_train
)


print("\nLINEAR SVM")

svm_linear = SVC(
    kernel="linear",
    class_weight="balanced",
    random_state=42
)

svm_linear.fit(
    X_svm_train,
    y_svm_train
)

evaluate_model(
    "Linear SVM",
    svm_linear,
    X_emb_test,
    y_test
)


print("\nRBF SVM")

svm_rbf = SVC(
    kernel="rbf",
    class_weight="balanced",
    random_state=42
)

svm_rbf.fit(
    X_svm_train,
    y_svm_train
)

evaluate_model(
    "RBF SVM",
    svm_rbf,
    X_emb_test,
    y_test
)


results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Macro F1",
    ascending=False
)

print("\nFINAL COMPARISON")

print(results_df.to_string(index=False))

results_df.to_csv(
    "comparison_results.csv",
    index=False
)

print("\nResults saved to comparison_results.csv")
