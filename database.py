
import sqlite3
from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "eduinsight.db"


def connect():
    return sqlite3.connect(DB_PATH)


def create_table():
    connection = connect()
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS reviews (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            course TEXT NOT NULL,
            lecturer TEXT,
            review TEXT NOT NULL,
            anonymous INTEGER NOT NULL,
            sentiment TEXT,
            category TEXT,
            summary TEXT,
            strengths TEXT,
            issues TEXT,
            recommendations TEXT,
            submitted_at TEXT
        )
    """)

    connection.commit()
    connection.close()


def save_review(course, lecturer, review, anonymous,
                sentiment, category, summary,
                strengths, issues, recommendations):

    connection = connect()
    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO reviews (
            course, lecturer, review, anonymous,
            sentiment, category, summary,
            strengths, issues, recommendations, submitted_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        course,
        lecturer,
        review,
        int(anonymous),
        sentiment,
        category,
        summary,
        strengths,
        issues,
        recommendations,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    connection.commit()
    connection.close()


def get_all_reviews():
    connection = connect()
    cursor = connection.cursor()

    cursor.execute("""
        SELECT id, course, sentiment, category, submitted_at
        FROM reviews
        ORDER BY id DESC
    """)

    rows = cursor.fetchall()
    connection.close()

    return rows


def get_review(review_id):
    connection = connect()
    cursor = connection.cursor()

    cursor.execute("""
        SELECT course, lecturer, review, anonymous,
               sentiment, category, summary, strengths,
               issues, recommendations, submitted_at
        FROM reviews
        WHERE id = ?
    """, (review_id,))

    row = cursor.fetchone()
    connection.close()

    return row


def get_review_counts():
    connection = connect()
    cursor = connection.cursor()

    cursor.execute("SELECT COUNT(*) FROM reviews")
    total = cursor.fetchone()[0]

    cursor.execute("""
        SELECT sentiment, COUNT(*)
        FROM reviews
        GROUP BY sentiment
    """)
    sentiment_counts = cursor.fetchall()

    connection.close()

    return total, sentiment_counts
