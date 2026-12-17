 EduInsight  Student Review Sentiment Analysis
1. Project Overview

EduRABSA is a machine learning project that analyzes student reviews using Natural Language Processing (NLP) to classify sentiment as positive or negative.

The project aims to help educational institutions understand student feedback, identify areas that need improvement, and generate recommendations for addressing negative reviews.

It combines traditional machine learning techniques with a pretrained Large Language Model (LLM) to provide sentiment classification and actionable recommendations through an interactive Gradio interface.

 2. Project Objectives

-Analyze student reviews automatically.
-Classify reviews into positive and negative sentiments.
-Compare different text representation techniques.
-Evaluate multiple machine learning classifiers.
-Identify the best-performing model.
-Generate recommendations to address negative student feedback.
-Provide an interactive interface for users, admin and developer.

3. Technologies Used

 Python
 Pandas and NumPy
 Scikit-learn
 XGBoost
 Sentence Transformers
 Matplotlib and Seaborn
 Gradio
 Pretrained Large Language Models (LLMs)

 4. Project Methodology

 4.1 Data Preprocessing

The dataset undergoes several preprocessing steps to improve data quality:

-Removed duplicate rows and repeated reviews.
-Removed missing values.
-Removed HTML tags and URLs.
-Removed punctuation.
-Converted text to lowercase.
-Prepared the dataset for training and testing.

4.2 Text Representation

Three text representation techniques are compared:

- **Bag of Words (BoW):** Represents text based on word frequency.
- **TF-IDF:** Assigns importance to words based on their frequency across documents.
- **LLM Embeddings:** Converts text into numerical vectors that capture semantic meaning.

4.3 Machine Learning Classifiers

Four classification algorithms are evaluated:

- Logistic Regression
- Random Forest
- XGBoost
- Support Vector Machine (SVM) with an RBF kernel.

This results in 12 combinations of text representations and classifiers.

4.4 Model Training and Evaluation

The dataset is divided into 80% training data and 20% testing data.

GridSearchCV with 5-fold cross-validation is used for hyperparameter tuning.

Models are evaluated using:

- Accuracy
- Precision
- Recall
- Macro F1-score
- Confusion Matrix

The best-performing combination is selected based on its cross-validation Macro F1-score.

5. Best Performing Model

The selected best-performing combination is:

**TF-IDF + Support Vector Machine (SVM with RBF kernel).**

The model uses TF-IDF to represent student reviews numerically and SVM to classify their sentiment.

 6. Interactive User Interface (Gradio)

The project includes an interactive web interface developed using Gradio.

Users can enter student reviews and receive sentiment predictions from the trained machine learning model.

Interface Features

- Accept student reviews through a text input.
- Predict whether a review expresses positive or negative sentiment.
- Display the classification result.
- Use a pretrained LLM to generate recommendations for negative reviews.
- Provide a simple and user-friendly experience.

Role of the Pretrained LLM

The sentiment classification model and the pretrained LLM have different responsibilities:

- **Machine Learning Model:** Identifies the sentiment of the student review.
- **Pretrained LLM:** Analyzes negative feedback and generates suggestions or recommendations to address the identified problems.

 7. Project Workflow

1. Dataset collection.
2. Data preprocessing and cleaning.
3. Text representation using BoW, TF-IDF, and LLM embeddings.
4. Training and comparing machine learning classifiers.
5. Hyperparameter tuning and model evaluation.
6. Selecting the best-performing model.
7. Developing the Gradio interface.
8. Generating recommendations for negative reviews using a pretrained LLM.



8. How to Run the Project

Step 1: Clone the Repository

Step 2: Install Dependencies
pip install -r requirements.txt
Step 3: Prepare the Dataset
reviews.csv and after cleaning became cleaned2_reviews.csv
Step 4: Train the Models
python labels2.py
 Step 5: Run the Gradio Interface
python app.py
Open the local Gradio URL displayed in the terminal to interact with the application.

 10. Documentation

The project documentation provides further details about the dataset, preprocessing techniques, text representations, machine learning algorithms, experiments, evaluation results, and system implementation.

 11. Project Type

University Machine Learning and Natural Language Processing Project.
