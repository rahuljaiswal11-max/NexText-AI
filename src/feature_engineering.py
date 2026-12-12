
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer

# Step 1: File paths

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "sms_cleaned.csv"

# Step 2: Load dataset

df = pd.read_csv(DATA_PATH)

print("\nDataset Loaded:")
print(df.shape)

# Step 3: Separate messages and labels

X = df["message"]
y = df["label"]

# Step 4: Create TF-IDF vectorizer

vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    max_features=5000
)

# Step 5: Convert SMS into numerical features

X_tfidf = vectorizer.fit_transform(X)

# Step 6: Display vocabulary size

print("\nVocabulary Size:")
print(len(vectorizer.get_feature_names_out()))

# Step 7: Display matrix shape

print("\nTF-IDF Matrix Shape:")
print(X_tfidf.shape)

# Step 8: Display first 5 feature names

print("\nFirst 5 Features:")
print(vectorizer.get_feature_names_out()[:5])

# Step 9: Display first SMS numerical features

print("\nFirst SMS TF-IDF Values:")
print(X_tfidf[0].toarray())

print("\nTF-IDF Feature Engineering Completed!")



# Step 10: Save TF-IDF features

from scipy.sparse import save_npz

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Save sparse TF-IDF matrix
save_npz(
    MODEL_DIR / "tfidf_features.npz",
    X_tfidf
)

# Save labels
y.to_csv(
    MODEL_DIR / "labels.csv",
    index=False
)

# Save fitted vectorizer
import joblib

joblib.dump(
    vectorizer,
    MODEL_DIR / "tfidf_vectorizer.pkl"
)

print("\nTF-IDF features saved successfully!")
print("Matrix:", MODEL_DIR / "tfidf_features.npz")
print("Labels:", MODEL_DIR / "labels.csv")
print("Vectorizer:", MODEL_DIR / "tfidf_vectorizer.pkl")
