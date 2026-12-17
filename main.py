
from predict import predict_sentiment
from recommendations import generate_recommendations


# Complete feedback analysis function
def analyze_feedback(review):

    if not review.strip():
        raise ValueError("Please enter a valid review.")

    # Predict sentiment using the trained SVM
    sentiment = predict_sentiment(review)

    # Generate analysis using the LLM
    analysis = generate_recommendations(review)

    return sentiment, analysis


# Main application
if __name__ == "__main__":

    print("=" * 55)
    print("          Welcome to EduInsight AI")
    print("    Intelligent Student Feedback Analysis")
    print("=" * 55)

    print("Type 'exit' to close the program.")

    while True:

        review = input("\nEnter a student review: ")

        if review.strip().lower() == "exit":
            print("Thank you for using EduInsight AI!")
            break

        if not review.strip():
            print("Please enter a valid review.")
            continue

        try:
            print("\nAnalyzing student feedback...")

            sentiment, analysis = analyze_feedback(review)

            print("\n" + "=" * 55)
            print("           FEEDBACK ANALYSIS REPORT")
            print("=" * 55)

            print("\nStudent Review:", review)

            print("\nPredicted Sentiment (SVM):",
                  sentiment.upper())

            print("\n--- AI Analysis and Recommendations ---")
            print(analysis)

            print("\n" + "=" * 55)

        except Exception as error:
            print("Analysis failed:", error)
