
import pandas as pd

from pathlib import Path
from src.database import get_connection


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_PATH = (
    BASE_DIR
    / "data"
    / "multilingual"
    / "verified_feedback.csv"
)


# ==========================================
# 2. FETCH VERIFIED FEEDBACK
# ==========================================

def export_feedback():

    with get_connection() as connection:

        records = connection.execute("""
            SELECT
                p.id AS prediction_id,
                p.message,
                f.actual_label AS label

            FROM feedback_history f

            JOIN prediction_history p
            ON f.prediction_id = p.id

            ORDER BY f.id ASC

        """).fetchall()

    if not records:

        print("\nNo verified feedback found.")

        return


    # ======================================
    # 3. CONVERT TO DATAFRAME
    # ======================================

    df = pd.DataFrame(
        [dict(record) for record in records]
    )

    # Language is not stored in feedback yet.
    # Therefore, do not guess the language.

    df["language"] = "unknown"


    # ======================================
    # 4. REMOVE DUPLICATE MESSAGES
    # ======================================

    df["normalized_message"] = (
        df["message"]
        .str.casefold()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    # Find messages having conflicting labels.

    label_counts = df.groupby(
        "normalized_message"
    )["label"].nunique()

    conflicting_messages = label_counts[
        label_counts > 1
    ].index

    conflict_count = len(conflicting_messages)

    # Exclude conflicting messages.

    df = df[
        ~df["normalized_message"].isin(conflicting_messages)
    ].copy()

    # Remove duplicate messages with the same label.

    df = df.drop_duplicates(
        subset=["normalized_message"],
        keep="first"
    )


    # ======================================
    # 5. PREPARE FINAL DATASET
    # ======================================

    df = df[
        ["message", "label", "language", "prediction_id"]
    ]

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )


    # ======================================
    # 6. EXPORT CSV
    # ======================================

    df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig"
    )


    # ======================================
    # 7. DISPLAY RESULTS
    # ======================================

    print("\n========== FEEDBACK EXPORT ==========")

    print("Total feedback records:", len(records))

    print("Conflicting messages skipped:", conflict_count)

    print("Unique verified messages exported:", len(df))

    print("\nLabel distribution:")

    print(df["label"].value_counts())

    print("\nExport completed successfully!")

    print("File location:", OUTPUT_PATH)


# ==========================================
# 8. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    export_feedback()
