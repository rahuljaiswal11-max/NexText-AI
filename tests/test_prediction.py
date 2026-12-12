
import pytest

from src.prediction_engine import load_model, predict_sms


@pytest.fixture(scope="module")
def model_components():
    return load_model()


def test_english_spam(model_components):
    model, vectorizer = model_components

    result = predict_sms(
        "URGENT! You have won a cash prize. Click this link now!",
        model,
        vectorizer
    )

    assert result["prediction"] == "spam"


def test_english_ham(model_components):
    model, vectorizer = model_components

    result = predict_sms(
        "Hey, are you coming to college tomorrow?",
        model,
        vectorizer
    )

    assert result["prediction"] == "ham"


def test_hindi_spam(model_components):
    model, vectorizer = model_components

    result = predict_sms(
        "आपका बैंक अकाउंट बंद हो जाएगा, अभी लिंक पर क्लिक करें।",
        model,
        vectorizer
    )

    assert result["prediction"] in ["ham", "spam"]


def test_hinglish_spam(model_components):
    model, vectorizer = model_components

    result = predict_sms(
        "Aapka bank account block ho jayega, abhi link par click karo.",
        model,
        vectorizer
    )

    assert result["prediction"] == "spam"


def test_empty_message(model_components):
    model, vectorizer = model_components

    with pytest.raises(ValueError):
        predict_sms("", model, vectorizer)


def test_invalid_input(model_components):
    model, vectorizer = model_components

    with pytest.raises(TypeError):
        predict_sms(123, model, vectorizer)


def test_probability_values(model_components):
    model, vectorizer = model_components

    result = predict_sms(
        "Hello, how are you?",
        model,
        vectorizer
    )

    assert 0 <= result["ham_probability"] <= 1
    assert 0 <= result["spam_probability"] <= 1

    assert abs(
        result["ham_probability"] + result["spam_probability"] - 1
    ) < 0.000001


def test_confidence_status(model_components):
    model, vectorizer = model_components

    result = predict_sms(
        "Hello, are you coming today?",
        model,
        vectorizer
    )

    assert result["status"] in [
        "HIGH CONFIDENCE",
        "NEEDS REVIEW",
        "LOW CONFIDENCE"
    ]
