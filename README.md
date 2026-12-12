# NexText-AI
### Multilingual SMS Spam Detection System

NexText-AI is a machine-learning-based SMS spam detection system designed to classify messages as **Spam** or **Ham (Genuine)**. It supports English, Hindi and Hinglish message patterns and provides an interactive Streamlit dashboard for message analysis and feedback.

## Features

- SMS classification: Spam or Ham.
- Multilingual message detection support.
- TF-IDF text feature extraction.
- Multinomial Naive Bayes classification.
- Prediction confidence and probability display.
- Feedback collection to record corrected predictions.
- SQLite database for prediction and feedback history.
- Interactive Streamlit dashboard.
- Charts and analytics for prediction history.
- CSV export support.
- Automated tests using pytest.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.11 | Core programming |
| Pandas | Data processing |
| Scikit-learn | Machine learning |
| TF-IDF | Text feature extraction |
| Multinomial Naive Bayes | Classification |
| Streamlit | Web dashboard |
| Plotly | Interactive charts |
| SQLite | Database |
| Pytest | Automated testing |

## Project Structure

```text
NexText-AI/
├── data/
│   ├── raw/
│   ├── processed/
│   ├── multilingual/
│   └── nextext.db
├── models/
├── src/
│   ├── preprocessing.py
│   ├── model_training.py
│   ├── model_training_multilingual.py
│   ├── prediction_engine.py
│   ├── predict_sms.py
│   ├── predict_multilingual.py
│   └── database.py
├── app/
│   ├── dashboard.py
│   └── dashboard_backup.py
├── tests/
├── reports/
├── README.md
└── requirements.txt
```

## Installation

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd NexText-AI
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

## Run the Application

Start the Streamlit dashboard:

```bash
python -m streamlit run app/dashboard.py
```

## Model Performance

Latest multilingual model evaluation:

| Metric | Result |
|---|---:|
| Accuracy | 97.25% |
| Spam Precision | 95.08% |
| Spam Recall | 83.45% |
| Spam F1-score | 88.89% |

**Important:** These results come from the current evaluation split. Most evaluation examples are English messages; the Hindi and Hinglish test samples are very small, and some multilingual examples are synthetic. These metrics should not be interpreted as proof of production-level multilingual accuracy.

## Testing

Run the automated test suite:

```bash
python -m pytest -v
```

Latest test result:

**20 tests passed.**

## Database

NexText-AI uses SQLite to store:

- Prediction history
- Predicted labels
- Prediction confidence
- User feedback
- Corrected labels

## Limitations

- Multilingual performance requires further testing with larger, independently verified datasets.
- Model confidence is a probability estimate, not a guarantee of correctness.
- Synthetic training examples may not represent real-world SMS patterns.
- Real-time incoming SMS integration requires platform-specific permissions and implementation.

## Future Improvements

- Expand verified Hindi and Hinglish datasets.
- Improve detection of phishing and fraudulent messages.
- Add Android real-time SMS integration.
- Improve low-confidence and unfamiliar-message detection.
- Add model evaluation across individual languages.

## Author

**Rahul**

## Disclaimer

NexText-AI is an educational machine learning project. It should be used as an assistance tool and not as the sole basis for deciding whether a message is safe.