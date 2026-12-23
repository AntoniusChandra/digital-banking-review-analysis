from pathlib import Path

import numpy as np
import pandas as pd

from digital_banking_review_analysis.inference import (
    load_model,
    predict_sentiment,
)


PROJECT_DIR = Path(__file__).resolve().parents[1]

REPORT_PATH = (
    PROJECT_DIR
    / "reports"
    / "content_nb_inference_examples.csv"
)

# Load inference results from Colab
colab_results = pd.read_csv(REPORT_PATH)

# Load trained model
model = load_model()

# Run local predictions using the same review texts
local_results = [
    predict_sentiment(model, text)
    for text in colab_results["content"]
]

# Compare Colab and local predictions
comparison_df = pd.DataFrame({
    "content": colab_results["content"],
    "colab_prediction": colab_results["predicted_sentiment"],
    "local_prediction": [
        result["predicted_sentiment"]
        for result in local_results
    ],
    "colab_confidence": colab_results["confidence"],
    "local_confidence": [
        result["confidence"]
        for result in local_results
    ],
})

# Compare predicted labels
comparison_df["label_match"] = (
    comparison_df["colab_prediction"]
    == comparison_df["local_prediction"]
)

# Calculate confidence difference
comparison_df["confidence_difference"] = (
    comparison_df["colab_confidence"]
    - comparison_df["local_confidence"]
).abs()

# Compare class probabilities
probability_columns = [
    "prob_negative",
    "prob_neutral",
    "prob_positive",
]

colab_probabilities = colab_results[
    probability_columns
].to_numpy()

local_probabilities = np.array([
    [
        result["probabilities"]["negative"],
        result["probabilities"]["neutral"],
        result["probabilities"]["positive"],
    ]
    for result in local_results
])

print(comparison_df.to_string(index=False))

print("\nTotal samples:", len(comparison_df))
print("Matching labels:", comparison_df["label_match"].sum())

print(
    "Maximum confidence difference:",
    comparison_df["confidence_difference"].max()
)

print(
    "Maximum probability difference:",
    np.abs(colab_probabilities - local_probabilities).max()
)

print(
    "Probabilities match:",
    np.allclose(
        colab_probabilities,
        local_probabilities,
        atol=0.0001,
        rtol=0
    )
)