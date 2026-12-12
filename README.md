# NexText-AI

### Multilingual SMS Spam Detection System

NexText-AI is a machine learning-based application that detects spam and legitimate SMS messages. It supports English, Hindi, and Hinglish text through a Streamlit dashboard.

## Features

- Multilingual SMS spam detection
- English, Hindi, and Hinglish message support
- Spam and Ham classification
- Prediction confidence and probability scores
- Feedback collection for predictions
- Prediction history and analytics dashboard
- SQLite database integration

## Tech Stack

- **Language:** Python
- **Frontend:** Streamlit
- **Machine Learning:** Scikit-learn
- **Data Processing:** Pandas, NumPy
- **Visualization:** Plotly, Matplotlib
- **Database:** SQLite
- **Model Storage:** Joblib

## Model Performance

| Metric | Result |
|---|---:|
| Accuracy | 97.25% |
| Spam Precision | 95.08% |
| Spam Recall | 83.45% |
| Spam F1-score | 88.89% |

*Note: These are results from the current test split. English data dominates the evaluation, and the non-English test samples are limited. Further real-world multilingual validation is required.*

## Project Structure

```text
NexText-AI/
├── app/
│   └── dashboard.py
├── data/
│   ├── raw/
│   ├── processed/
│   └── multilingual/
├── models/
│   ├── spam_model_multilingual.pkl
│   └── spam_vectorizer_multilingual.pkl
├── src/
├── tests/
├── reports/
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/rahuljaiswal11-max/NexText-AI.git
cd NexText-AI
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Run the application

```bash
python -m streamlit run app/dashboard.py
```

## Live Demo

[Open NexText-AI Live Demo](https://nextext-ai.onrender.com)

## GitHub Repository

[View Source Code](https://github.com/rahuljaiswal11-max/NexText-AI)

## Testing

Run the project test suite:

```bash
python -m pytest -v
```

## Limitations

- Non-English training and evaluation data are limited.
- Some multilingual training examples are synthetic.
- The current model is a demonstration project and should not be treated as a production-grade SMS security system.
- The free hosting environment may restart, and local SQLite history may not persist after restarts.

## Future Improvements

- Expand real-world Hindi and Hinglish datasets.
- Improve multilingual model performance.
- Add more detailed analytics.
- Explore Android integration.
- Improve feedback-based model evaluation.

---

**NexText-AI** — Making SMS communication safer with Machine Learning.
