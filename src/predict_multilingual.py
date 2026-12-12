
from src.database import create_table, save_prediction
from src.prediction_engine import load_model, predict_sms


def main():

    print("=" * 55)
    print("       NexText-AI MULTILINGUAL SMS DETECTOR")
    print("=" * 55)

    model, vectorizer = load_model()

    print("Model loaded successfully!")

    create_table()

    print("Database connected successfully!")

    while True:

        message = input("\nEnter SMS (or type exit): ").strip()

        if message.lower() == "exit":
            print("NexText-AI stopped.")
            break

        if not message:
            print("Please enter a valid SMS.")
            continue

        try:

            result = predict_sms(message, model, vectorizer)

            prediction_id = save_prediction(
                message,
                result["prediction"],
                result["ham_probability"],
                result["spam_probability"]
            )

            print("\n========== PREDICTION RESULT ==========")

            print("Prediction:", result["prediction"].upper())
            print(f"Confidence: {result['confidence']:.2f}%")
            print("Status:", result["status"])
            print("Prediction ID:", prediction_id)

            print("\nProbability Details:")
            print(f"HAM:  {result['ham_probability'] * 100:.2f}%")
            print(f"SPAM: {result['spam_probability'] * 100:.2f}%")

            print("Database: Prediction saved successfully!")
            print("=" * 55)

        except Exception as error:
            print("Prediction error:", error)


if __name__ == "__main__":
    main()
