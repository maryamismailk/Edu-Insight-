import joblib
from pathlib import Path
from sentence_transformers import SentenceTransformer

model_path = Path(__file__).parent / "best_model_bundle.pkl"
bundle = joblib.load(model_path)

model = bundle["model"]
representation = bundle["representation"]
vectorizer = bundle["vectorizer"]

embedding_model = None

if representation == "LLM Embeddings":
    embedding_model = SentenceTransformer(
        bundle["embedding_model_name"]
    )


def predict_sentiment(review):

    if not review or not review.strip():
        raise ValueError("Please enter a valid review.")

    if representation == "TF-IDF" or representation == "BoW":
        features = vectorizer.transform([review])

    else:
        features = embedding_model.encode([review])

    prediction = model.predict(features)

    return "Good Review" if bool(prediction[0]) else "Bad Review"


if __name__ == "__main__":

    print("Welcome to EduInsight AI")
    print("Student Review Sentiment Analysis")
    print("Type 'exit' to close the program.")

    while True:

        review = input("\nEnter a student review: ")

        if review.lower().strip() == "exit":
            break

        if not review.strip():
            print("Please enter a valid review.")
            continue

        sentiment = predict_sentiment(review)

        print("Predicted sentiment:", sentiment)