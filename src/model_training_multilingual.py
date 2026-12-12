
import pandas as pd
import joblib
import shutil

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

ENGLISH_PATH = (
    BASE_DIR / "data" / "processed" / "sms_cleaned.csv"
)

MULTILINGUAL_PATH = (
    BASE_DIR / "data" / "multilingual" / "sms_multilingual.csv"
)

EXPANDED_PATH = (
    BASE_DIR / "data" / "multilingual" / "sms_multilingual_expanded.csv"
)

FEEDBACK_PATH = (
    BASE_DIR / "data" / "multilingual" / "verified_feedback.csv"
)

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "spam_model_multilingual.pkl"

VECTORIZER_PATH = MODEL_DIR / "spam_vectorizer_multilingual.pkl"

MODEL_BACKUP_PATH = (
    MODEL_DIR / "spam_model_multilingual_before_feedback.pkl"
)

VECTORIZER_BACKUP_PATH = (
    MODEL_DIR / "spam_vectorizer_multilingual_before_feedback.pkl"
)


# ==========================================
# 2. CHECK DATASET FILES
# ==========================================

print("\n========== CHECKING DATASETS ==========")

required_files = [
    ENGLISH_PATH,
    MULTILINGUAL_PATH,
    EXPANDED_PATH,
    FEEDBACK_PATH
]

for file_path in required_files:

    if not file_path.exists():

        raise FileNotFoundError(
            f"Dataset file not found: {file_path}"
        )

    print("Found:", file_path.name)


# ==========================================
# 3. LOAD DATASETS
# ==========================================

print("\n========== LOADING DATASETS ==========")

english = pd.read_csv(ENGLISH_PATH)

multilingual = pd.read_csv(MULTILINGUAL_PATH)

expanded = pd.read_csv(EXPANDED_PATH)

feedback = pd.read_csv(FEEDBACK_PATH)

print("English records:", len(english))
print("Starter multilingual records:", len(multilingual))
print("Expanded multilingual records:", len(expanded))
print("Verified feedback records:", len(feedback))


# ==========================================
# 4. PREPARE DATASETS
# ==========================================

print("\n========== PREPARING DATASETS ==========")

# English dataset
english = english[
    ["message", "label"]
].copy()

english["language"] = "english"
english["source"] = "original_english"


# Starter multilingual dataset
multilingual = multilingual[
    ["message", "label", "language"]
].copy()

multilingual["source"] = "starter_multilingual"


# Expanded multilingual dataset
expanded = expanded[
    ["message", "label", "language", "source"]
].copy()


# Verified feedback dataset
feedback = feedback[
    ["message", "label", "language"]
].copy()

feedback["source"] = "verified_feedback"


# ==========================================
# 5. COMBINE ALL DATASETS
# ==========================================

df = pd.concat(
    [
        english,
        multilingual,
        expanded,
        feedback
    ],
    ignore_index=True
)

print("Total records loaded:", len(df))

print("\nSource distribution:")
print(df["source"].value_counts())


# ==========================================
# 6. DATASET CLEANING
# ==========================================

print("\n========== DATASET CLEANING ==========")

df = df.dropna(
    subset=[
        "message",
        "label",
        "language",
        "source"
    ]
).copy()

# Clean message
df["message"] = (
    df["message"]
    .astype(str)
    .str.strip()
)

# Clean label
df["label"] = (
    df["label"]
    .astype(str)
    .str.lower()
    .str.strip()
)

# Clean language
df["language"] = (
    df["language"]
    .astype(str)
    .str.lower()
    .str.strip()
)

# Clean source
df["source"] = (
    df["source"]
    .astype(str)
    .str.lower()
    .str.strip()
)

# Standardize language names
language_mapping = {
    "english": "english",
    "hindi": "hindi_roman",
    "hinglish": "hinglish_roman"
}

df["language"] = df["language"].replace(
    language_mapping
)

# Remove invalid labels
df = df[
    df["label"].isin(["ham", "spam"])
].copy()

# Remove empty messages
df = df[
    df["message"] != ""
].copy()

print("Records after cleaning:", len(df))


# ==========================================
# 7. NORMALIZE MESSAGES
# ==========================================

print("\n========== MESSAGE NORMALIZATION ==========")

df["normalized_message"] = (
    df["message"]
    .str.casefold()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

# Remove empty normalized messages
df = df[
    df["normalized_message"] != ""
].copy()

print("Message normalization completed!")


# ==========================================
# 8. RESOLVE DUPLICATES AND LABEL CONFLICTS
# ==========================================

print("\n========== DUPLICATE AND CONFLICT CHECK ==========")

# Identify verified feedback records
feedback_mask = (
    df["source"] == "verified_feedback"
)

verified_df = df[feedback_mask].copy()

other_df = df[~feedback_mask].copy()

print("Verified feedback records:", len(verified_df))


# ------------------------------------------
# 8.1 Find conflicting verified labels
# ------------------------------------------

verified_label_counts = (
    verified_df.groupby("normalized_message")["label"]
    .nunique()
)

conflicting_verified_messages = set(
    verified_label_counts[
        verified_label_counts > 1
    ].index
)

print(
    "Conflicting verified feedback messages:",
    len(conflicting_verified_messages)
)


# Remove messages having conflicting verified labels
df = df[
    ~df["normalized_message"].isin(
        conflicting_verified_messages
    )
].copy()


# ------------------------------------------
# 8.2 Verified feedback takes priority
# ------------------------------------------

verified_labels = (
    df[df["source"] == "verified_feedback"]
    .drop_duplicates("normalized_message")
    .set_index("normalized_message")["label"]
)

def resolve_label(row):

    message_key = row["normalized_message"]

    if message_key in verified_labels.index:

        return verified_labels.loc[message_key]

    return row["label"]


# Apply verified labels to matching records
df["label"] = df.apply(
    resolve_label,
    axis=1
)


# ------------------------------------------
# 8.3 Resolve remaining conflicts
# ------------------------------------------

label_counts = (
    df.groupby("normalized_message")["label"]
    .nunique()
)

conflicting_messages = set(
    label_counts[
        label_counts > 1
    ].index
)

print(
    "Remaining conflicting messages:",
    len(conflicting_messages)
)

df = df[
    ~df["normalized_message"].isin(
        conflicting_messages
    )
].copy()


# ------------------------------------------
# 8.4 Keep verified feedback first
# ------------------------------------------

df["source_priority"] = (
    df["source"]
    .map({
        "verified_feedback": 0,
        "original_english": 1,
        "starter_multilingual": 2,
        "synthetic": 3
    })
    .fillna(4)
)

before_duplicates = len(df)

df = df.sort_values(
    by="source_priority"
)

df = df.drop_duplicates(
    subset=["normalized_message"],
    keep="first"
).copy()

removed_duplicates = before_duplicates - len(df)

df = df.drop(
    columns=[
        "normalized_message",
        "source_priority"
    ]
).reset_index(drop=True)

print("Duplicates removed:", removed_duplicates)
print("Final records:", len(df))


# ==========================================
# 9. FINAL DATASET REPORT
# ==========================================

print("\n========== FINAL DATASET REPORT ==========")

print("\nLanguage distribution:")
print(df["language"].value_counts())

print("\nLanguage vs Label:")
print(
    pd.crosstab(
        df["language"],
        df["label"]
    )
)

print("\nLabel distribution:")
print(df["label"].value_counts())

print("\nSource distribution:")
print(df["source"].value_counts())

verified_count = (
    df["source"] == "verified_feedback"
).sum()

print("\nVerified feedback retained:", verified_count)

if verified_count == 0:

    raise ValueError(
        "No verified feedback records were retained. "
        "Check the feedback dataset before training."
    )

print("\nDataset preparation completed!")


# ==========================================
# 10. TRAIN / TEST SPLIT
# ==========================================

print("\n========== TRAIN / TEST SPLIT ==========")

# All verified feedback must stay in training
feedback_mask = (
    df["source"] == "verified_feedback"
)

verified_training_data = df[
    feedback_mask
].copy()

evaluation_data = df[
    ~feedback_mask
].copy()

print(
    "Verified feedback reserved for training:",
    len(verified_training_data)
)

print(
    "Non-feedback evaluation pool:",
    len(evaluation_data)
)


# Stratify using language + label
stratify_labels = (
    evaluation_data["language"]
    + "_"
    + evaluation_data["label"]
)

# Training and testing split of non-feedback data
X_train_base, X_test, y_train_base, y_test = train_test_split(
    evaluation_data["message"],
    evaluation_data["label"],
    test_size=0.20,
    random_state=42,
    stratify=stratify_labels
)


# Add verified feedback to training data only
X_train = pd.concat(
    [
        X_train_base,
        verified_training_data["message"]
    ],
    ignore_index=True
)

y_train = pd.concat(
    [
        y_train_base,
        verified_training_data["label"]
    ],
    ignore_index=True
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

print(
    "Verified feedback included in training:",
    len(verified_training_data)
)

print("\nTraining label distribution:")
print(y_train.value_counts())

print("\nTesting label distribution:")
print(y_test.value_counts())

print("\nTrain/Test split completed!")


# ==========================================
# 11. WORD + CHARACTER TF-IDF
# ==========================================

print("\n========== MULTILINGUAL FEATURE ENGINEERING ==========")

word_vectorizer = TfidfVectorizer(
    lowercase=True,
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

# Fit ONLY on training messages
X_train_tfidf = vectorizer.fit_transform(
    X_train
)

# Transform test messages
X_test_tfidf = vectorizer.transform(
    X_test
)

print("Training Matrix:", X_train_tfidf.shape)
print("Testing Matrix:", X_test_tfidf.shape)

print("TF-IDF feature engineering completed!")


# ==========================================
# 12. TRAIN MULTINOMIAL NAIVE BAYES
# ==========================================

print("\n========== MODEL TRAINING ==========")

model = MultinomialNB()

model.fit(
    X_train_tfidf,
    y_train
)

print("Model training completed successfully!")


# ==========================================
# 13. MODEL PREDICTION
# ==========================================

print("\n========== MODEL PREDICTION ==========")

y_pred = model.predict(
    X_test_tfidf
)

print("Testing predictions completed!")


# ==========================================
# 14. MODEL EVALUATION
# ==========================================

print("\n========== MODEL EVALUATION ==========")

accuracy = accuracy_score(
    y_test,
    y_pred
)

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

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        labels=["ham", "spam"],
        zero_division=0
    )
)


# ==========================================
# 15. LANGUAGE-WISE EVALUATION
# ==========================================

print("\n========== LANGUAGE-WISE EVALUATION ==========")

test_languages = evaluation_data.loc[
    X_test.index,
    "language"
].to_numpy()

for language in sorted(set(test_languages)):

    mask = test_languages == language

    actual = y_test.to_numpy()[mask]

    predicted = y_pred[mask]

    print(f"\nLanguage: {language}")

    print("Test samples:", len(actual))

    print(
        classification_report(
            actual,
            predicted,
            labels=["ham", "spam"],
            zero_division=0
        )
    )


# ==========================================
# 16. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["ham", "spam"]
)

print("\n========== CONFUSION MATRIX ==========")

print(cm)

tn, fp, fn, tp = cm.ravel()

print("True Negative:", tn)
print("False Positive:", fp)
print("False Negative:", fn)
print("True Positive:", tp)


# ==========================================
# 17. BACKUP EXISTING MODEL
# ==========================================

print("\n========== BACKING UP EXISTING MODEL ==========")

if MODEL_PATH.exists() and not MODEL_BACKUP_PATH.exists():

    shutil.copy2(
        MODEL_PATH,
        MODEL_BACKUP_PATH
    )

    print("Existing model backup created.")

elif MODEL_BACKUP_PATH.exists():

    print("Previous model backup already exists.")

else:

    print("No previous model found. Skipping model backup.")


if VECTORIZER_PATH.exists() and not VECTORIZER_BACKUP_PATH.exists():

    shutil.copy2(
        VECTORIZER_PATH,
        VECTORIZER_BACKUP_PATH
    )

    print("Existing vectorizer backup created.")

elif VECTORIZER_BACKUP_PATH.exists():

    print("Previous vectorizer backup already exists.")


# ==========================================
# 18. SAVE UPDATED MULTILINGUAL MODEL
# ==========================================

print("\n========== SAVING MULTILINGUAL MODEL ==========")

joblib.dump(
    model,
    MODEL_PATH
)

joblib.dump(
    vectorizer,
    VECTORIZER_PATH
)

print("Updated model saved:", MODEL_PATH)

print("Updated vectorizer saved:", VECTORIZER_PATH)

print("\nVerified feedback training completed successfully!")

print("\n========== FINAL TRAINING SUMMARY ==========")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Verified feedback records:", len(verified_training_data))

print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")

print("\nNexText-AI multilingual training completed!")
