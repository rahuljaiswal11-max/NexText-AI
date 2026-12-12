
import sqlite3
import pytest

from src import database


@pytest.fixture
def test_db(tmp_path, monkeypatch):
    test_database_path = tmp_path / "test_nextext.db"

    monkeypatch.setattr(database, "DB_PATH", test_database_path)

    database.create_table()

    return database


def test_save_prediction(test_db):
    test_db.save_prediction(
        "Hello, how are you?",
        "ham",
        0.99,
        0.01
    )

    history = test_db.get_prediction_history()

    assert len(history) == 1


def test_prediction_history(test_db):
    test_db.save_prediction(
        "Congratulations! You won a prize.",
        "spam",
        0.01,
        0.99
    )

    history = test_db.get_prediction_history()

    assert len(history) == 1


def test_save_feedback(test_db):
    test_db.save_prediction(
        "Your account has won a prize!",
        "spam",
        0.01,
        0.99
    )

    history = test_db.get_prediction_history()
    prediction_id = history[0]["id"]

    test_db.save_feedback(prediction_id, "spam")

    feedback = test_db.get_feedback_history()

    assert len(feedback) == 1


def test_duplicate_feedback_rejected(test_db):
    test_db.save_prediction(
        "Free prize available!",
        "spam",
        0.01,
        0.99
    )

    history = test_db.get_prediction_history()
    prediction_id = history[0]["id"]

    test_db.save_feedback(prediction_id, "spam")

    with pytest.raises(sqlite3.IntegrityError):
        test_db.save_feedback(prediction_id, "ham")


def test_invalid_feedback_label(test_db):
    test_db.save_prediction(
        "Hello Rahul",
        "ham",
        0.99,
        0.01
    )

    history = test_db.get_prediction_history()
    prediction_id = history[0]["id"]

    with pytest.raises(ValueError):
        test_db.save_feedback(prediction_id, "unknown")
