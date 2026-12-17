import gradio as gr
import pandas as pd
import re

from pathlib import Path
from predict import predict_sentiment
from recommendations import generate_recommendations

from database import (
    create_table,
    save_review,
    get_all_reviews,
    get_review,
    get_review_counts
)


BASE_DIR = Path(__file__).resolve().parent

css = (BASE_DIR / "style.css").read_text(encoding="utf-8")

create_table()


def extract_sections(response):

    clean_text = response.replace("**", "").replace("__", "")

    pattern = (
        r"(?im)^\s*(?:#{1,6}\s*)?"
        r"(?:\d+[.)]\s*)?"
        r"(Feedback Category|Short Summary|Main Strengths|"
        r"Main Issues|Practical Recommendations)"
        r"\s*:?\s*"
    )

    parts = re.split(pattern, clean_text)

    sections = {}

    for i in range(1, len(parts) - 1, 2):
        sections[parts[i].lower()] = parts[i + 1].strip()

    return sections


def submit_feedback(course, lecturer, review, anonymous):

    if not course or not course.strip():
        return "Please enter the course name.", "", "", ""

    if not review or not review.strip():
        return "Please enter your feedback.", "", "", ""

    sentiment = str(predict_sentiment(review)).capitalize()

    response = generate_recommendations(review)

    sections = extract_sections(response)

    category = sections.get("feedback category", "Not available")
    summary = sections.get("short summary", response)
    strengths = sections.get("main strengths", "Not specified")
    issues = sections.get("main issues", "Not specified")
    recommendations = sections.get(
        "practical recommendations",
        "See the full analysis in the summary."
    )

    save_review(
        course.strip(),
        lecturer.strip() if lecturer else "",
        review.strip(),
        anonymous,
        sentiment,
        category,
        summary,
        strengths,
        issues,
        recommendations
    )

    return (
        "Your feedback has been submitted successfully.",
        "",
        "",
        ""
    )


def load_dashboard():

    reviews = get_all_reviews()
    total, sentiment_counts = get_review_counts()

    dataframe = pd.DataFrame(
        reviews,
        columns=[
            "Review ID",
            "Course",
            "Sentiment",
            "Category",
            "Submitted At"
        ]
    )

    choices = [
        (f"Review #{row[0]} - {row[1]}", str(row[0]))
        for row in reviews
    ]

    sentiment_text = "\n".join(
        f"- **{sentiment}:** {count}"
        for sentiment, count in sentiment_counts
    )

    if not sentiment_text:
        sentiment_text = "No submitted reviews yet."

    statistics = (
        f"### Total Submitted Reviews: {total}\n\n"
        f"### Sentiment Breakdown\n{sentiment_text}"
    )

    return (
        dataframe,
        gr.update(choices=choices, value=None),
        statistics
    )


def show_review(review_id):

    if not review_id:
        return (
            "Select a review to see its details.",
            "—", "—", "—", "—", "—", "—"
        )

    row = get_review(int(review_id))

    if not row:
        return (
            "Review not found.",
            "—", "—", "—", "—", "—", "—"
        )

    (
        course, lecturer, review, anonymous,
        sentiment, category, summary, strengths,
        issues, recommendations, submitted_at
    ) = row

    details = (
        f"**Course:** {course}\n\n"
        f"**Lecturer:** {lecturer or 'Not provided'}\n\n"
        f"**Submitted at:** {submitted_at}\n\n"
        f"**Original student review:**\n\n{review}"
    )

    return (
        details,
        sentiment,
        category,
        summary,
        strengths,
        issues,
        recommendations
    )


with gr.Blocks(title="EduInsight | Academic Quality") as app:

    gr.HTML("""
    <div id="university-header">
        <p>ACADEMIC QUALITY & STUDENT EXPERIENCE</p>
        <h1>EduInsight AI</h1>
        <p>Transforming student feedback into meaningful
        academic improvements.</p>
    </div>
    """)

    
    # TAB 1: Student Portal

    with gr.Tab("Student Portal"):

        gr.Markdown("""
        ## Student Feedback Portal

        Share your experience with a course to help the university
        improve teaching and learning.
        """)

        with gr.Group(elem_classes=["insight-card"]):

            gr.Markdown("### Submit Your Feedback")

            course_input = gr.Textbox(
                label="Course Name",
                placeholder="Enter the course name"
            )

            lecturer_input = gr.Textbox(
                label="Lecturer (Optional)",
                placeholder="Enter lecturer name"
            )

            review_input = gr.Textbox(
                label="Your Feedback",
                placeholder=(
                    "Share your experience with lectures, "
                    "instructors, exams or university facilities..."
                ),
                lines=5
            )

          

            submit_button = gr.Button(
                "Submit Feedback",
                variant="primary",
                elem_id="analyze-button"
            )

            clear_button = gr.ClearButton(
                value="Reset",
                elem_id="reset-button"
            )

        submission_message = gr.Markdown(
            "Your submission confirmation will appear here."
        )

        submit_button.click(
            fn=submit_feedback,
            inputs=[
               course_input,
               lecturer_input,
               review_input,
               gr.State(True)
    ],
            outputs=[
                submission_message,
                course_input,
                lecturer_input,
                review_input
            ]
        )

        clear_button.add([
            course_input,
            lecturer_input,
            review_input,
            submission_message
        ])

    # TAB 2: Admin Dashboard

    with gr.Tab("Admin Dashboard"):

        gr.Markdown("""
        ## University Admin Dashboard

        Review student submissions and examine the AI-generated
        analysis and recommendations.
        """)

        refresh_button = gr.Button(
            "Refresh Dashboard",
            variant="primary"
        )

        dashboard_statistics = gr.Markdown(
            "Click Refresh Dashboard to load submitted reviews."
        )

        gr.Markdown("### Submitted Reviews")

        reviews_table = gr.Dataframe(
            headers=[
                "Review ID",
                "Course",
                "Sentiment",
                "Category",
                "Submitted At"
            ],
            interactive=False
        )

        review_selector = gr.Dropdown(
            label="Select a Review",
            choices=[],
            interactive=True
        )

        review_details = gr.Markdown(
            "Select a review to see its details."
        )

        with gr.Row():

            with gr.Group(elem_classes=["insight-card"]):
                gr.Markdown("### Sentiment")
                admin_sentiment = gr.Textbox(
                    interactive=False,
                    show_label=False
                )

            with gr.Group(elem_classes=["insight-card"]):
                gr.Markdown("### Academic Category")
                admin_category = gr.Textbox(
                    interactive=False,
                    show_label=False
                )

        with gr.Group(elem_classes=["insight-card"]):
            gr.Markdown("### Executive Summary")
            admin_summary = gr.Markdown()

        with gr.Row():

            with gr.Group(elem_classes=["insight-card"]):
                gr.Markdown("### Main Strengths")
                admin_strengths = gr.Markdown()

            with gr.Group(elem_classes=["insight-card"]):
                gr.Markdown("### Main Issues")
                admin_issues = gr.Markdown()

        with gr.Group(elem_classes=["insight-card"]):
            gr.Markdown("### Practical Recommendations")
            admin_recommendations = gr.Markdown()

        refresh_button.click(
            fn=load_dashboard,
            outputs=[
                reviews_table,
                review_selector,
                dashboard_statistics
            ]
        )

        review_selector.change(
            fn=show_review,
            inputs=review_selector,
            outputs=[
                review_details,
                admin_sentiment,
                admin_category,
                admin_summary,
                admin_strengths,
                admin_issues,
                admin_recommendations
            ]
        )

    # TAB 3: Model Analytics

    with gr.Tab("Model Analytics"):

        gr.Markdown("""
        ## Model Performance Dashboard

        Evaluation of the TF-IDF + SVM model using the held-out test dataset.
        The model classifies student reviews as good or bad.
        """)

        with gr.Row():

            gr.HTML("""
            <div class="metric-card"
                 style="border-top-color:#059669 !important">
                <p>CORRECT PREDICTIONS</p>
                <h1 style="color:#059669">18,042</h1>
                <p>92.96% of evaluated reviews</p>
            </div>
            """)

            gr.HTML("""
            <div class="metric-card"
                 style="border-top-color:#dc2626 !important">
                <p>INCORRECT PREDICTIONS</p>
                <h1 style="color:#dc2626">1,367</h1>
                <p>7.04% of evaluated reviews</p>
            </div>
            """)

        with gr.Row():

            with gr.Group(elem_classes=["insight-card"]):

                gr.Markdown("### Confusion Matrix")

                gr.Image(
                    value=str(
                        BASE_DIR / "results/confusion_matrix.png"
                    ),
                    show_label=False,
                    interactive=False
                )

            with gr.Group(elem_classes=["insight-card"]):

                gr.Markdown("### Review Classification Distribution")

                gr.Image(
                    value=str(
                        BASE_DIR / "results/sentiment_distribution.png"
                    ),
                    show_label=False,
                    interactive=False
                )

        with gr.Group(elem_classes=["insight-card"]):

            gr.Markdown("### Review Classification Report")

            report = pd.read_csv(
                BASE_DIR / "results/classification_report.csv"
            )

            report = report.rename(columns={
                "Unnamed: 0": "Sentiment",
                "precision": "Precision",
                "recall": "Recall",
                "f1-score": "F1-Score",
                "support": "Support"
            })

            report = report[report["Sentiment"] != "accuracy"]
            report = report.round(2)
            report["Support"] = report["Support"].astype(int)
            report["Sentiment"] = report["Sentiment"].str.title()

            gr.Dataframe(
                value=report,
                interactive=False
            )

        with gr.Group(elem_classes=["insight-card"]):

            gr.Markdown("""
            ### Key Evaluation Findings

            - The TF-IDF + SVM model achieved an accuracy of **92.96%**.
            - The model achieved a test Macro F1-score of **81.11%**.
            - The model classifies student reviews into two categories:
              - **True:** Good Review
              - **False:** Bad Review
            - Macro F1 evaluates performance across both classes equally.
            """)

    gr.HTML("""
    <div id="university-footer">
        <strong>EduInsight AI</strong><br>
        Academic Quality Assurance | Student Experience<br>
        University Project
    </div>
    """)


if __name__ == "__main__":

    app.launch(
        theme=gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="teal",
            neutral_hue="slate"
        ),
        css=css
    )