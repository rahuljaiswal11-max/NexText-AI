
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

# ==========================================
# STEP 1: PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "sms_cleaned.csv"

OUTPUT_DIR = BASE_DIR / "reports" / "graphs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# STEP 2: LOAD DATASET
# ==========================================

df = pd.read_csv(DATA_PATH)

print("\nDataset Loaded Successfully!")
print("Dataset Shape:", df.shape)


# ==========================================
# STEP 3: DATA VALIDATION
# ==========================================

required_columns = [
    "label",
    "message",
    "message_length"
]

if not all(col in df.columns for col in required_columns):
    raise ValueError("Required columns are missing!")

if df.empty:
    raise ValueError("Dataset is empty!")

if not df["label"].isin(["ham", "spam"]).all():
    raise ValueError("Unexpected labels found!")

df["message_length"] = pd.to_numeric(
    df["message_length"],
    errors="coerce"
)

df = df.dropna(subset=["message_length"])


# ==========================================
# STEP 4: VISUALIZATION SETTINGS
# ==========================================

sns.set_theme(style="whitegrid", context="notebook")

COLORS = {
    "ham": "#2563EB",
    "spam": "#DC2626",
    "pink": "#E9A8E8",
    "purple": "#9333EA"
}

plt.rcParams.update({
    "figure.figsize": (10, 6),
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "axes.titleweight": "bold",
    "axes.titlesize": 16,
    "axes.labelsize": 11,
    "font.family": "sans-serif"
})


# ==========================================
# STEP 5: PREPARE DATA
# ==========================================

label_counts = (
    df["label"]
    .value_counts()
    .reindex(["ham", "spam"], fill_value=0)
)

average_length = (
    df.groupby("label")["message_length"]
    .mean()
    .reindex(["ham", "spam"])
)

total_messages = len(df)


# ==========================================
# GRAPH 1: HAM VS SPAM DISTRIBUTION
# ==========================================

fig, ax = plt.subplots(figsize=(9, 5.5))

bars = ax.bar(
    ["Ham", "Spam"],
    label_counts.values,
    color=[COLORS["ham"], COLORS["spam"]],
    width=0.55,
    edgecolor="white",
    linewidth=1.5
)

ax.bar_label(
    bars,
    padding=6,
    fontsize=12,
    fontweight="bold",
    fmt="%d"
)

ax.set_title("Ham vs Spam SMS Distribution", pad=18)
ax.set_xlabel("Message Type")
ax.set_ylabel("Number of Messages")

ax.set_ylim(0, max(label_counts.values) * 1.15)

ax.grid(axis="y", alpha=0.25)
ax.grid(axis="x", visible=False)

sns.despine(ax=ax)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "01_sms_distribution.png",
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# ==========================================
# GRAPH 2: MESSAGE LENGTH DISTRIBUTION
# ==========================================

fig, ax = plt.subplots(figsize=(10, 6))

sns.histplot(
    data=df,
    x="message_length",
    bins=30,
    kde=True,
    color=COLORS["pink"],
    edgecolor="white",
    linewidth=1,
    alpha=0.75,
    line_kws={
        "color": COLORS["purple"],
        "linewidth": 2.5
    },
    ax=ax
)

ax.set_title("Distribution of SMS Message Lengths", pad=18)
ax.set_xlabel("Message Length (Characters)")
ax.set_ylabel("Frequency")

ax.grid(axis="y", alpha=0.25)
ax.grid(axis="x", visible=False)

sns.despine(ax=ax)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "02_message_length_distribution.png",
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# ==========================================
# GRAPH 3: AVERAGE MESSAGE LENGTH
# ==========================================

fig, ax = plt.subplots(figsize=(9, 5.5))

bars = ax.bar(
    ["Ham", "Spam"],
    average_length.values,
    color=[COLORS["ham"], COLORS["spam"]],
    width=0.55,
    edgecolor="white",
    linewidth=1.5
)

ax.bar_label(
    bars,
    labels=[f"{value:.2f}" for value in average_length.values],
    padding=6,
    fontsize=12,
    fontweight="bold"
)

ax.set_title("Average SMS Length: Ham vs Spam", pad=18)
ax.set_xlabel("Message Type")
ax.set_ylabel("Average Characters")

ax.set_ylim(0, max(average_length.values) * 1.2)

ax.grid(axis="y", alpha=0.25)
ax.grid(axis="x", visible=False)

sns.despine(ax=ax)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "03_average_length_comparison.png",
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# ==========================================
# GRAPH 4: HAM VS SPAM DONUT CHART
# ==========================================

fig, ax = plt.subplots(figsize=(8, 6))

wedges, texts, autotexts = ax.pie(
    label_counts.values,
    colors=[COLORS["ham"], COLORS["spam"]],
    startangle=90,
    counterclock=False,
    autopct="%1.1f%%",
    pctdistance=0.78,
    radius=0.85,
    wedgeprops={
        "width": 0.35,
        "edgecolor": "white",
        "linewidth": 3
    },
    textprops={
        "fontsize": 11,
        "fontweight": "bold"
    }
)

# Percentage text formatting
for autotext in autotexts:
    autotext.set_color("black")
    autotext.set_fontsize(11)
    autotext.set_fontweight("bold")

# Center text
ax.text(
    0,
    0.08,
    f"{total_messages:,}",
    ha="center",
    va="center",
    fontsize=23,
    fontweight="bold"
)

ax.text(
    0,
    -0.12,
    "Total SMS",
    ha="center",
    va="center",
    fontsize=11
)

# Separate legend
legend_labels = [
    f"Ham: {label_counts['ham']:,}",
    f"Spam: {label_counts['spam']:,}"
]

ax.legend(
    wedges,
    legend_labels,
    title="Message Categories",
    loc="center left",
    bbox_to_anchor=(0.88, 0.5),
    frameon=False,
    fontsize=11,
    title_fontsize=12
)

ax.set_title("Ham vs Spam Percentage", pad=20)

ax.axis("equal")

fig.subplots_adjust(
    left=0.05,
    right=0.82,
    top=0.88,
    bottom=0.08
)

fig.savefig(
    OUTPUT_DIR / "04_sms_percentage.png",
    bbox_inches="tight"
)

plt.show()
plt.close(fig)


# ==========================================
# STEP 6: FINAL ANALYSIS REPORT
# ==========================================

print("\n" + "=" * 45)
print("       NEXTEXT-AI VISUALIZATION REPORT")
print("=" * 45)

print("\nTotal SMS:", total_messages)

print("\nMessage Distribution:")
print(label_counts)

print("\nMessage Percentages:")
print((label_counts / total_messages * 100).round(2))

print("\nAverage Message Length:")
print(average_length.round(2))

print("\nAll 4 graphs generated successfully!")

print("\nGraph files saved at:")
print(OUTPUT_DIR)

print("\n" + "=" * 45)
