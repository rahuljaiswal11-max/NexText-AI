
import joblib
from pathlib import Path

from src.database import (
    create_table,
    save_prediction,
    save_feedback
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "spam_model.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "spam_vectorizer.pkl"


# ==========================================
# 2. REVIEW THRESHOLDS
# ==========================================

HIGH_CONFIDENCE = 90
MEDIUM_CONFIDENCE = 70


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

try:

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    print("\nNexText-AI SMS Detector Ready!")

except FileNotFoundError:

    print("\nError: Model or Vectorizer not found.")
    raise SystemExit(1)


# ==========================================
# 4. INITIALIZE DATABASE
# ==========================================

create_table()


# ==========================================
# 5. TAKE SMS INPUT
# ==========================================

message = input("\nEnter your SMS: ").strip()


# ==========================================
# 6. VALIDATE INPUT
# ==========================================

if not message:

    print("\nPlease enter a valid SMS.")

else:

    # ======================================
    # 7. FEATURE EXTRACTION
    # ======================================

    message_tfidf = vectorizer.transform([message])


    # ======================================
    # 8. PREDICTION
    # ======================================

    prediction = model.predict(message_tfidf)[0]

    probabilities = model.predict_proba(message_tfidf)[0]

    classes = list(model.classes_)

    ham_probability = float(
        probabilities[classes.index("ham")]
    )

    spam_probability = float(
        probabilities[classes.index("spam")]
    )

    confidence = max(
        ham_probability,
        spam_probability
    ) * 100


    # ======================================
    # 9. REVIEW MODE
    # ======================================

    if confidence >= HIGH_CONFIDENCE:

        review_status = "HIGH CONFIDENCE"

    elif confidence >= MEDIUM_CONFIDENCE:

        review_status = "NEEDS REVIEW"

    else:

        review_status = "LOW CONFIDENCE"


    # ======================================
    # 10. DISPLAY PREDICTION
    # ======================================

    print("\n========== PREDICTION ==========")

    if prediction == "spam":

        print("Result: SPAM MESSAGE")

    else:

        print("Result: HAM (GENUINE MESSAGE)")


    # ======================================
    # 11. DISPLAY CONFIDENCE
    # ======================================

    print("\n========== CONFIDENCE ==========")

    print(f"HAM Probability: {ham_probability * 100:.2f}%")

    print(f"SPAM Probability: {spam_probability * 100:.2f}%")

    print(f"Overall Confidence: {confidence:.2f}%")


    # ======================================
    # 12. REVIEW WARNING
    # ======================================

    print("\n========== REVIEW MODE ==========")

    print("Status:", review_status)

    if review_status == "NEEDS REVIEW":

        print("Warning: Please manually verify this message.")

    elif review_status == "LOW CONFIDENCE":

        print("Warning: Prediction is uncertain.")

        print("Manual verification is recommended.")

    else:

        print("Model confidence is high.")

        print("Still verify suspicious messages when necessary.")


    # ======================================
    # 13. SAVE PREDICTION
    # ======================================

    prediction_id = save_prediction(
        message,
        prediction,
        ham_probability,
        spam_probability
    )


    # ======================================
    # 14. COLLECT USER FEEDBACK
    # ======================================

    print("\n========== USER FEEDBACK ==========")

    while True:

        feedback = input(
            "Was this prediction correct? (y/n/s to skip): "
        ).strip().lower()

        if feedback in ("y", "n", "s"):

            break

        print("Please enter y, n, or s.")


    if feedback == "y":

        actual_label = prediction

        save_feedback(
            prediction_id,
            actual_label
        )

        print("Thank you! Feedback recorded.")


    elif feedback == "n":

        while True:

            actual_label = input(
                "Enter correct label (spam/ham): "
            ).strip().lower()

            if actual_label in ("spam", "ham"):

                break

            print("Invalid label. Enter spam or ham.")


        save_feedback(
            prediction_id,
            actual_label
        )

        print("Correction saved successfully!")


    else:

        print("Feedback skipped.")


    # ======================================
    # 15. FINAL RESULT
    # ======================================

    print("\n========== ANALYSIS COMPLETE ==========")

    print("Prediction ID:", prediction_id)

    print("NexText-AI analysis completed successfully!")
