
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Input files
ENGLISH_PATH = BASE_DIR / "data" / "processed" / "sms_cleaned.csv"
MULTILINGUAL_PATH = BASE_DIR / "data" / "multilingual" / "sms_multilingual.csv"
FEEDBACK_PATH = BASE_DIR / "data" / "multilingual" / "verified_feedback.csv"

# Output file
OUTPUT_PATH = BASE_DIR / "data" / "multilingual" / "integrated_sms.csv"


def load_datasets():

    # 1. English dataset
    english = pd.read_csv(ENGLISH_PATH)
    english = english[["message", "label"]].copy()
    english["language"] = "english"

    # 2. Multilingual dataset
    multilingual = pd.read_csv(MULTILINGUAL_PATH)
    multilingual = multilingual[["message", "label", "language"]].copy()

    # 3. Verified feedback
    feedback = pd.read_csv(FEEDBACK_PATH)
    feedback = feedback[["message", "label", "language"]].copy()

    # Combine all datasets
    combined = pd.concat(
        [english, multilingual, feedback],
        ignore_index=True
    )

    return combined


def clean_dataset(df):

    # Standardize text and labels
    df["message"] = df["message"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.lower().str.strip()
    df["language"] = df["language"].astype(str).str.lower().str.strip()

    # Remove invalid rows
    df = df.dropna(subset=["message", "label"])
    df = df[df["message"] != ""]
    df = df[df["label"].isin(["ham", "spam"])]

    # Normalize messages for duplicate detection
    df["normalized_message"] = (
        df["message"]
        .str.casefold()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    # Find messages having conflicting labels
    label_counts = df.groupby("normalized_message")["label"].nunique()
    conflicts = label_counts[label_counts > 1].index

    print("Conflicting messages removed:", len(conflicts))

    df = df[~df["normalized_message"].isin(conflicts)].copy()

    # Remove duplicate messages
    df = df.drop_duplicates(
        subset=["normalized_message"],
        keep="first"
    )

    df = df.drop(columns=["normalized_message"])

    return df.reset_index(drop=True)


def integrate_datasets():

    print("\n========== DATASET INTEGRATION ==========")

    combined = load_datasets()

    print("Total rows before cleaning:", len(combined))

    final_df = clean_dataset(combined)

    print("Total rows after cleaning:", len(final_df))

    print("\nLanguage distribution:")
    print(final_df["language"].value_counts())

    print("\nLabel distribution:")
    print(final_df["label"].value_counts())

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    final_df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nIntegration completed successfully!")
    print("Saved at:", OUTPUT_PATH)


if __name__ == "__main__":
    integrate_datasets()
