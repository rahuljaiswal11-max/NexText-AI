
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "sms_cleaned.csv"

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "spam_model.pkl"
VECTORIZER_PATH = MODEL_DIR / "spam_vectorizer.pkl"


# ==========================================
# 2. LOAD DATASET
# ==========================================

df = pd.read_csv(DATA_PATH)

df = df.dropna(subset=["message", "label"]).copy()

df["message"] = df["message"].astype(str)
df["label"] = df["label"].str.lower().str.strip()

df = df[df["label"].isin(["ham", "spam"])]

print("\n========== DATASET INFORMATION ==========")

print("Total Records:", len(df))
print("\nLabel Distribution:")
print(df["label"].value_counts())


# ==========================================
# 3. SEPARATE FEATURES AND LABELS
# ==========================================

X = df["message"]
y = df["label"]


# ==========================================
# 4. TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))


# ==========================================
# 5. WORD + CHARACTER TF-IDF
# ==========================================

word_vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2),
    max_features=10000,
    sublinear_tf=True
)

char_vectorizer = TfidfVectorizer(
    lowercase=True,
    analyzer="char_wb",
    ngram_range=(3, 5),
    max_features=20000,
    sublinear_tf=True
)

vectorizer = FeatureUnion([
    ("word_features", word_vectorizer),
    ("character_features", char_vectorizer)
])


# ==========================================
# 6. FIT TRAINING DATA ONLY
# ==========================================

print("\n========== FEATURE ENGINEERING ==========")

X_train_tfidf = vectorizer.fit_transform(X_train)

X_test_tfidf = vectorizer.transform(X_test)

print("Training Matrix:", X_train_tfidf.shape)
print("Testing Matrix:", X_test_tfidf.shape)

print("Word + Character TF-IDF completed!")


# ==========================================
# 7. TRAIN NAIVE BAYES MODEL
# ==========================================

model = MultinomialNB()

model.fit(X_train_tfidf, y_train)

print("\nModel Training Completed Successfully!")


# ==========================================
# 8. PREDICTION
# ==========================================

y_pred = model.predict(X_test_tfidf)


# ==========================================
# 9. MODEL EVALUATION
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    pos_label="spam",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    pos_label="spam",
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    pos_label="spam",
    zero_division=0
)

print("\n========== MODEL EVALUATION ==========")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# ==========================================
# 10. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["ham", "spam"]
)

print("\n========== CONFUSION MATRIX ==========")
print(cm)

tn, fp, fn, tp = cm.ravel()

print("\nTrue Negative:", tn)
print("False Positive:", fp)
print("False Negative:", fn)
print("True Positive:", tp)


# ==========================================
# 11. SAVE MODEL AND VECTORIZER
# ==========================================

joblib.dump(model, MODEL_PATH)

joblib.dump(vectorizer, VECTORIZER_PATH)

print("\n========== MODEL SAVED ==========")

print("Model:", MODEL_PATH)
print("Vectorizer:", VECTORIZER_PATH)

print("\nWord + Character TF-IDF training completed!")
