 Edu-Insight-
A machine learning project that analyzes student reviews using NLP to classify sentiment as positive or negative. It compares Bag of Words, TF-IDF, and LLM embeddings with four classifiers to identify the best-performing model.

Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- Sentence Transformers
- Matplotlib and Seaborn

1. Data Preprocessing
- Removed duplicate reviews.
- Removed missing values.
- Cleaned text by removing HTML tags, URLs, and punctuation.
- Converted text to lowercase.

2. Text Representation
Three techniques were compared:
- Bag of Words (BoW)
- TF-IDF
- LLM Embeddings

3. Machine Learning Models
Four classifiers were evaluated:
- Logistic Regression
- Random Forest
- XGBoost
- Support Vector Machine 

 4. Model Evaluation
The models were evaluated using:
- Accuracy
- Precision
- Recall
- Macro F1-score
- Confusion Matrix

GridSearchCV with 5-fold cross-validation was used for hyperparameter tuning.

 Best Model
The best-performing combination was TF-IDF with SVM (RBF kernel), selected based on its cross-validation Macro F1-score.

How to Run the Project

1. Clone the repository.
2. Install the required libraries:
   pip install -r requirements.txt
3. Place the dataset in the appropriate data folder.
4. Run the preprocessing script.
5. Run the model training script:
   python labels2.py
6. Generate the overfitting analysis graph:
   python newgraph.py
 Documentation
Detailed project documentation, including methodology, experiments, results, and analysis.

## Project Type
University Machine Learning Project.
