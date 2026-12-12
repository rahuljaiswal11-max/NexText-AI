
import sqlite3
from pathlib import Path


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "nextext.db"


# ==========================================
# 2. DATABASE CONNECTION
# ==========================================

def get_connection():

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")

    return connection


# ==========================================
# 3. CREATE DATABASE TABLES
# ==========================================

def create_table():

    with get_connection() as connection:

        # Prediction history
        connection.execute("""
            CREATE TABLE IF NOT EXISTS prediction_history (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                message TEXT NOT NULL,

                prediction TEXT NOT NULL
                    CHECK(prediction IN ('spam', 'ham')),

                ham_probability REAL NOT NULL,

                spam_probability REAL NOT NULL,

                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP

            )
        """)

        # User feedback history
        connection.execute("""
            CREATE TABLE IF NOT EXISTS feedback_history (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                prediction_id INTEGER NOT NULL UNIQUE,

                actual_label TEXT NOT NULL
                    CHECK(actual_label IN ('spam', 'ham')),

                submitted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

                FOREIGN KEY (prediction_id)
                    REFERENCES prediction_history(id)

            )
        """)

    print("Database tables created successfully!")


# ==========================================
# 4. SAVE SMS PREDICTION
# ==========================================

def save_prediction(
    message,
    prediction,
    ham_probability,
    spam_probability
):

    if not isinstance(message, str) or not message.strip():
        raise ValueError("SMS message cannot be empty.")

    if not isinstance(prediction, str):
        raise ValueError("Prediction must be a string.")

    prediction = prediction.lower().strip()

    if prediction not in ("spam", "ham"):
        raise ValueError("Prediction must be spam or ham.")

    if not (0 <= ham_probability <= 1):
        raise ValueError("Invalid ham probability.")

    if not (0 <= spam_probability <= 1):
        raise ValueError("Invalid spam probability.")

    if abs(ham_probability + spam_probability - 1) > 0.001:
        raise ValueError("Probabilities must add up to 1.")

    with get_connection() as connection:

        cursor = connection.execute("""
            INSERT INTO prediction_history
            (
                message,
                prediction,
                ham_probability,
                spam_probability
            )
            VALUES (?, ?, ?, ?)
        """, (
            message.strip(),
            prediction,
            ham_probability,
            spam_probability
        ))

        prediction_id = cursor.lastrowid

    print("Prediction saved successfully!")

    return prediction_id


# ==========================================
# 5. SAVE USER FEEDBACK
# ==========================================

def save_feedback(prediction_id, actual_label):

    if (
        not isinstance(prediction_id, int)
        or isinstance(prediction_id, bool)
        or prediction_id <= 0
    ):
        raise ValueError("Invalid prediction ID.")

    if not isinstance(actual_label, str):
        raise ValueError("Actual label must be a string.")

    actual_label = actual_label.lower().strip()

    if actual_label not in ("spam", "ham"):
        raise ValueError("Actual label must be spam or ham.")

    with get_connection() as connection:

        # Confirm prediction exists
        existing = connection.execute("""
            SELECT id
            FROM prediction_history
            WHERE id = ?
        """, (prediction_id,)).fetchone()

        if existing is None:
            raise ValueError("Prediction ID does not exist.")

        connection.execute("""
            INSERT INTO feedback_history
            (
                prediction_id,
                actual_label
            )
            VALUES (?, ?)
        """, (
            prediction_id,
            actual_label
        ))

    print("User feedback saved successfully!")


# ==========================================
# 6. GET PREDICTION HISTORY
# ==========================================

def get_prediction_history(limit=None):

    with get_connection() as connection:

        if limit is not None:

            if (
                not isinstance(limit, int)
                or isinstance(limit, bool)
                or limit <= 0
            ):
                raise ValueError("Limit must be a positive integer.")

            records = connection.execute("""
                SELECT *
                FROM prediction_history
                ORDER BY id ASC
                LIMIT ?
            """, (limit,)).fetchall()

        else:

            records = connection.execute("""
                SELECT *
                FROM prediction_history
                ORDER BY id ASC
            """).fetchall()

    return records


# ==========================================
# 7. GET FEEDBACK HISTORY
# ==========================================

def get_feedback_history():

    with get_connection() as connection:

        records = connection.execute("""
            SELECT
                f.id AS feedback_id,
                f.prediction_id,
                p.message,
                p.prediction,
                f.actual_label,
                f.submitted_at

            FROM feedback_history f

            JOIN prediction_history p
            ON f.prediction_id = p.id

            ORDER BY f.id ASC
        """).fetchall()

    return records


# ==========================================
# 8. GET FEEDBACK STATISTICS
# ==========================================

def get_feedback_statistics():

    with get_connection() as connection:

        result = connection.execute("""
            SELECT
                COUNT(*) AS total_feedback,

                SUM(
                    CASE
                        WHEN p.prediction = f.actual_label
                        THEN 1 ELSE 0
                    END
                ) AS correct_predictions,

                SUM(
                    CASE
                        WHEN p.prediction != f.actual_label
                        THEN 1 ELSE 0
                    END
                ) AS incorrect_predictions

            FROM feedback_history f

            JOIN prediction_history p
            ON f.prediction_id = p.id
        """).fetchone()

    return (
        result["total_feedback"] or 0,
        result["correct_predictions"] or 0,
        result["incorrect_predictions"] or 0
    )


# ==========================================
# 9. DISPLAY PREDICTION HISTORY
# ==========================================

def show_prediction_history(limit=None):

    records = get_prediction_history(limit)

    print("\n========== PREDICTION HISTORY ==========")

    if not records:
        print("No prediction history found.")
        return

    for record in records:

        print("\nID:", record["id"])
        print("Message:", record["message"])
        print("Prediction:", record["prediction"].upper())

        print(
            "Ham Probability:",
            f'{record["ham_probability"] * 100:.2f}%'
        )

        print(
            "Spam Probability:",
            f'{record["spam_probability"] * 100:.2f}%'
        )

        print("Created At:", record["created_at"])
        print("-----------------------------------")


# ==========================================
# 10. DISPLAY FEEDBACK HISTORY
# ==========================================

def show_feedback_history():

    records = get_feedback_history()

    print("\n========== USER FEEDBACK HISTORY ==========")

    if not records:
        print("No feedback found.")
        return

    for record in records:

        print("\nPrediction ID:", record["prediction_id"])
        print("Message:", record["message"])
        print("Model Prediction:", record["prediction"].upper())
        print("Actual Label:", record["actual_label"].upper())
        print("Submitted At:", record["submitted_at"])

        print("-----------------------------------")


# ==========================================
# 11. DATABASE STATISTICS
# ==========================================

def get_prediction_statistics():

    with get_connection() as connection:

        result = connection.execute("""
            SELECT
                COUNT(*) AS total,

                SUM(
                    CASE WHEN prediction = 'spam'
                    THEN 1 ELSE 0 END
                ) AS spam_count,

                SUM(
                    CASE WHEN prediction = 'ham'
                    THEN 1 ELSE 0 END
                ) AS ham_count

            FROM prediction_history
        """).fetchone()

    return (
        result["total"],
        result["spam_count"] or 0,
        result["ham_count"] or 0
    )


# ==========================================
# 12. DISPLAY DATABASE STATISTICS
# ==========================================

def show_statistics():

    total, spam, ham = get_prediction_statistics()

    feedback_total, correct, incorrect = get_feedback_statistics()

    print("\n========== DATABASE STATISTICS ==========")

    print("Total Predictions:", total)
    print("Spam Messages:", spam)
    print("Ham Messages:", ham)

    print("\n========== FEEDBACK STATISTICS ==========")

    print("Total Feedback:", feedback_total)
    print("Correct Predictions:", correct)
    print("Incorrect Predictions:", incorrect)


# ==========================================
# 13. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    create_table()

    show_prediction_history()

    show_feedback_history()

    show_statistics()
