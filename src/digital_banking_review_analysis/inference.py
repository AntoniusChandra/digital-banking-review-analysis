from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline

from digital_banking_review_analysis.preprocessing import (
    preprocess_text,
)


# Define project directory
PROJECT_DIR = Path(__file__).resolve().parents[2]

# Define model path
MODEL_PATH = (
    PROJECT_DIR
    / "models"
    / "sentiment_content_nb_pipeline.joblib"
)


def load_model() -> Pipeline:
    """Load the trained sentiment classification pipeline."""

    return joblib.load(MODEL_PATH)


def predict_sentiment(model: Pipeline, text: str) -> dict:
    """Predict sentiment and class probabilities from review text."""

    # Preprocess input text
    processed_text = preprocess_text(text)

    if not processed_text:
        raise ValueError("Review text cannot be empty.")

    # Predict sentiment
    prediction = model.predict([processed_text])[0]

    # Predict probabilities
    probabilities = model.predict_proba([processed_text])[0]

    # Get classifier classes
    classes = model.named_steps["classifier"].classes_

    # Calculate confidence
    confidence = float(probabilities.max())

    # Build prediction result
    result = {
        "content": text,
        "processed_text": processed_text,
        "predicted_sentiment": str(prediction),
        "confidence": confidence,
        "probabilities": {
            str(label): float(probability)
            for label, probability in zip(classes, probabilities)
        },
    }

    return result