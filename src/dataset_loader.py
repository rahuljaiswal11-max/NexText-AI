
import pandas as pd
from pathlib import Path

# Step 1: Dataset file ka path
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "SMSSpamCollection"

# Step 2: Dataset load karo
df = pd.read_csv(
    DATA_PATH,
    sep="\t",
    header=None,
    names=["label", "message"],
    encoding="utf-8"
)

# Step 3: First 5 records dekho
print("\nFirst 5 SMS Messages:")
print(df.head())

# Step 4: Dataset information
print("\nDataset Shape:")
print(df.shape)

print("\nLabel Distribution:")
print(df["label"].value_counts())

# Step 5: Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Step 6: Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Step 7: Check percentage distribution
print("\nLabel Percentage:")
print(df["label"].value_counts(normalize=True) * 100)

# Step 8: Remove duplicate records
df = df.drop_duplicates()

print("\nAfter Removing Duplicates:")
print("New Dataset Shape:", df.shape)

# Step 9: Verify duplicates
print("\nRemaining Duplicates:")
print(df.duplicated().sum())

# Step 10: Save cleaned dataset
OUTPUT_PATH = BASE_DIR / "data" / "processed" / "sms_cleaned.csv"

df.to_csv(OUTPUT_PATH, index=False)

print("\nCleaned dataset saved successfully!")
print("Saved at:", OUTPUT_PATH)

# Step 11: SMS Message Length Analysis

# Calculate message length
df["message_length"] = df["message"].str.len()

# Average SMS length
print("\nAverage SMS Length:")
print(df["message_length"].mean())

# Shortest SMS
print("\nShortest SMS Length:")
print(df["message_length"].min())

# Longest SMS
print("\nLongest SMS Length:")
print(df["message_length"].max())

# Average length by label
print("\nAverage Length: Ham vs Spam")
print(df.groupby("label")["message_length"].mean())


# Step 12: Save final processed dataset

df.to_csv(OUTPUT_PATH, index=False)

print("\nFinal processed dataset saved!")
print("Columns:", df.columns.tolist())
print("Final Shape:", df.shape)
