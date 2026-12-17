
from xgboost import XGBClassifier
#for dataset
import pandas as pd

#measure how much time operations take
from time import time

#bow,tfidf
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
#Divides the dataset into training and testing sets.
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    confusion_matrix
)
from sklearn.preprocessing import LabelEncoder

dataset = pd.read_csv("data/cleaned2_reviews.csv")
# Reviews are the input; sentiment labels are the target
texts = dataset["review"].astype(str).tolist()
labels = dataset["label.2"].tolist()

#20% testing, 80% training
X_text_train, X_text_test, y_train, y_test = train_test_split(
    texts,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

print(f"\nTrain set: {len(X_text_train)} | Test set: {len(X_text_test)}")

# Bag of Words
print("\nBag-of-Words")

start = time()
#vocab memory limit to 10,000 words and ignore words that appear in less than 2 documents
bow_vectorizer = CountVectorizer(
    max_features=10000,
    min_df=2
)
#fit=learn the vocab from training data only
#transform=convert text to vector representation
X_bow_train = bow_vectorizer.fit_transform(X_text_train)
X_bow_test = bow_vectorizer.transform(X_text_test)

bow_time = time() - start

print(f"Done in {bow_time:.2f}s")
print(f"Shape: {X_bow_train.shape} (documents × vocabulary)")
#how much of matrix contains 0 
print(
    f"Sparsity: "
    f"{(1 - X_bow_train.nnz / (X_bow_train.shape[0] * X_bow_train.shape[1])) * 100:.1f}%"
)
print(f"Memory: {X_bow_train.data.nbytes / 1024:.1f} KB")


# TF-IDF giving words weight based on their importance in the document and across the corpus
print("\nTF-IDF")

start = time()

tfidf_vectorizer = TfidfVectorizer(
    max_features=10000,
    min_df=2
)
#same vocab rule like bow
X_tfidf_train = tfidf_vectorizer.fit_transform(X_text_train)
X_tfidf_test = tfidf_vectorizer.transform(X_text_test)

tfidf_time = time() - start

print(f"Done in {tfidf_time:.2f}s")
print(f"Shape: {X_tfidf_train.shape}")
print(f"Sparsity: {(1 - X_tfidf_train.nnz / (X_tfidf_train.shape[0] * X_tfidf_train.shape[1])) * 100:.1f}%")
print(f"Memory: {X_tfidf_train.data.nbytes / 1024:.1f} KB")


# LLM Embeddings
#represent the meaning and context of the review.
#the words are diff but the meaining is similar it can catch that
from sentence_transformers import SentenceTransformer

print("\nLLM Embeddings")

start = time()

embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
#convert reviews to embeddings using the model
X_emb_train = embedding_model.encode(
    X_text_train,
    show_progress_bar=True,
    batch_size=32
)

X_emb_test = embedding_model.encode(
    X_text_test,
    show_progress_bar=False,
    batch_size=32
)

emb_time = time() - start

print(f"Done in {emb_time:.2f}s")
print(f"Shape: {X_emb_train.shape} (documents × embedding_dim)")
print("Sparsity: 0.0% (dense representation)")
print(f"Memory: {X_emb_train.nbytes / 1024:.1f} KB")



print("SUPERVISED CLASSIFICATION")

# Defining the four types of classifiers
classifiers = {
    #probability of review belong to  a class
    'Logistic Regression': LogisticRegression(max_iter=1000,
     random_state=42, class_weight="balanced"),
#multiple decision trees make predictions and combine their results to make final result
    'Random Forest': RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42
    ),
#build trees seq each tree correct the errors made by previous tree
    'XGBoost': XGBClassifier(
        #binary class 
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=200,
        max_depth=3,
        learning_rate=0.1,
        tree_method="hist",
        random_state=42,
        n_jobs=-1
    ),
#non linear
    'SVM': SVC(kernel='rbf', random_state=42,class_weight="balanced")
}



# Evaluating each representation with each ML model
representations = {
    'BoW': (X_bow_train, X_bow_test),
    'TF-IDF': (X_tfidf_train, X_tfidf_test),
    'LLM Embeddings': (X_emb_train, X_emb_test)
}

# Convert labels to numbers for XGBoost 0,1
label_encoder = LabelEncoder()
y_train_encoded = label_encoder.fit_transform(y_train)



      

# Grid Search for hyperparameter tuning
from sklearn.model_selection import GridSearchCV

# Define the hyperparameters Grid Search will try for each classifier
#settings that we tune to find the best model
param_grids = {

    "Logistic Regression": {
        "C": [ 0.01, 0.1, 1, 10]
    },

    "Random Forest": {
        "n_estimators": [100, 200],
        "max_depth": [None, 20]
    },

    "XGBoost": {
        "n_estimators": [100, 200],
        "max_depth": [3, 5],
        "learning_rate": [0.01, 0.1]
    },

    "SVM": {
        "C": [ 0.1, 1, 10],
        "gamma": ["scale"]
    }
}


# Store the Grid Search results
grid_search_results = []
training_validation_results = []

best_model = None
best_model_name = ""
best_representation = ""
best_cv_f1 = -1


# Evaluate each representation with each classifier

# Evaluate each representation with each ML model
for rep_name, (X_tr, X_te) in representations.items():

    print(f"Grid Search for {rep_name}:")

    for clf_name, clf in classifiers.items():

        print(f"Testing {clf_name}...")

        # XGBoost needs numeric labels, others use original labels
        if clf_name == "XGBoost":
            y_train_for_model = y_train_encoded
        else:
            y_train_for_model = y_train

        grid_search = GridSearchCV(
            estimator=clf,
            param_grid=param_grids[clf_name],
            scoring="f1_macro",
            cv=5,
            n_jobs=-1,
            refit=True,
            #overfit analysis this save train,validation macro f1
            return_train_score=True
        )

        # Train using the training data only
        grid_search.fit(X_tr, y_train_for_model)

        # Save training and validation Macro F1 for every setting
        for i in range(len(grid_search.cv_results_["params"])):

            training_validation_results.append({
                "Representation": rep_name,
                "Classifier": clf_name,
                "Parameters": str(grid_search.cv_results_["params"][i]),
                "Training Macro F1": grid_search.cv_results_["mean_train_score"][i],
                "Validation Macro F1": grid_search.cv_results_["mean_test_score"][i]
            })

        # Get the best score and settings
        best_cv_score = grid_search.best_score_
        best_params = grid_search.best_params_

        print(f"Best CV Macro F1: {best_cv_score:.3f}")
        print(f"Best Parameters: {best_params}")

        # Save the best results
        grid_search_results.append({
            "Representation": rep_name,
            "Classifier": clf_name,
            "Best CV Macro F1": best_cv_score,
            "Best Parameters": best_params
        })

        # Best model section
        if best_cv_score > best_cv_f1:

            best_cv_f1 = best_cv_score
            best_model = grid_search.best_estimator_
            best_model_name = clf_name
            best_representation = rep_name

# Save all training and validation results
training_validation_df = pd.DataFrame(training_validation_results)

training_validation_df.to_csv(
    "training_validation_results.csv",
    index=False
)

print("\nTraining and validation results saved.")

grid_results_df = pd.DataFrame(grid_search_results)
grid_results_df = grid_results_df.sort_values(
    by="Best CV Macro F1",
    ascending=False
)

print("\nGRID SEARCH RESULTS")
print(grid_results_df.to_string(index=False))

print("\nBEST MODEL SELECTED")
print("Representation:", best_representation)
print("Classifier:", best_model_name)
print("Best CV Macro F1:", round(best_cv_f1, 3))
print("Best Parameters:", best_model.get_params())


# Final evaluation of the best model

if best_representation == "BoW":
    X_best_test = X_bow_test
elif best_representation == "TF-IDF":
    X_best_test = X_tfidf_test
else:
    X_best_test = X_emb_test

y_pred_best = best_model.predict(X_best_test)

if best_model_name == "XGBoost":
    y_pred_best = label_encoder.inverse_transform(
        y_pred_best.astype(int)
    )

print("\nFINAL MODEL EVALUATION")

print("Accuracy:", accuracy_score(y_test, y_pred_best))

print("Macro F1:", f1_score(
    y_test, y_pred_best, average="macro"
))

print("\nClassification Report:")
print(classification_report(
    y_test, y_pred_best, zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_best))
# Save the best model for deployment
import joblib

model_bundle = {
    "model": best_model,
    "representation": best_representation,
    "classifier": best_model_name,
    "vectorizer": (
        bow_vectorizer if best_representation == "BoW"
        else tfidf_vectorizer if best_representation == "TF-IDF"
        else None
    ),
    "embedding_model_name": (
        "all-MiniLM-L6-v2"
        if best_representation == "LLM Embeddings"
        else None
    ),
    "label_encoder": label_encoder if best_model_name == "XGBoost" else None
}

joblib.dump(model_bundle, "best_model_bundle.pkl")
print("Saved best model bundle.")
