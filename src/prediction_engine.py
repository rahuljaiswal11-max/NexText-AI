
import joblib
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "spam_model_multilingual.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "spam_vectorizer_multilingual.pkl"


def load_model():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    return model, vectorizer


def predict_sms(message, model, vectorizer):

    if not isinstance(message, str):
        raise TypeError("SMS must be a string")

    message = message.strip()

    if not message:
        raise ValueError("SMS cannot be empty")

    features = vectorizer.transform([message])

    prediction = str(model.predict(features)[0]).lower()

    probabilities = model.predict_proba(features)[0]

    probability_map = dict(zip(model.classes_, probabilities))

    ham_probability = float(probability_map["ham"])
    spam_probability = float(probability_map["spam"])

    confidence = max(ham_probability, spam_probability) * 100

    if confidence >= 90:
        status = "HIGH CONFIDENCE"
    elif confidence >= 70:
        status = "NEEDS REVIEW"
    else:
        status = "LOW CONFIDENCE"

    return {
        "prediction": prediction,
        "confidence": confidence,
        "ham_probability": ham_probability,
        "spam_probability": spam_probability,
        "status": status
    }
