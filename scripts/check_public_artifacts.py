from pathlib import Path
import re

import joblib
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]

# Load dashboard dataset
dashboard_df = pd.read_csv(
    PROJECT_DIR / "data/processed/dashboard_dataset.csv"
)

# Load trained model
model = joblib.load(
    PROJECT_DIR / "models/sentiment_content_nb_pipeline.joblib"
)

# Get TF-IDF vocabulary
vocabulary = model.named_steps["tfidf"].get_feature_names_out()

# Load keyword report
keyword_df = pd.read_csv(
    PROJECT_DIR / "reports/negative_review_keywords.csv"
)

# Define basic sensitive information patterns
patterns = {
    "Long numeric sequences":
        r"(?<!\d)\d{8,}(?!\d)",

    "Email addresses":
        r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}",
}

# Inspect dashboard columns
print("Dashboard dataset columns:")
print(dashboard_df.columns.tolist())

print("\nDashboard dataset shape:")
print(dashboard_df.shape)

# Inspect vocabulary and extracted keywords
for name, values in [
    ("Model vocabulary", vocabulary),
    ("Keyword report", keyword_df["keyword"]),
]:
    print(f"\n{name}:")
    print("Total entries:", len(values))

    for label, pattern in patterns.items():
        matched = [
            value
            for value in values
            if re.search(pattern, str(value))
        ]

        print(f"{label}: {len(matched)}")