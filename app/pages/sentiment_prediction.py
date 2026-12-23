import pandas as pd
import plotly.express as px
import streamlit as st

from digital_banking_review_analysis.inference import (
    load_model,
    predict_sentiment,
)


# Page configuration
st.set_page_config(
    page_title="Sentiment Prediction",
    page_icon="🤖",
    layout="wide",
)


SENTIMENT_COLORS = {
    "negative": "#E74C3C",
    "neutral": "#F1C40F",
    "positive": "#2ECC71",
}


# Cache the trained model
@st.cache_resource
def get_model():
    """Load the trained model once."""

    return load_model()


# Load model
model = get_model()


# Page title
st.title("Sentiment Prediction")

st.caption(
    "Predict the sentiment of Indonesian banking application "
    "reviews using Multinomial Naive Bayes and TF-IDF."
)


# Review input form
with st.form("sentiment_form"):

    review_text = st.text_area(
        "Enter your review",
        height=150,
        placeholder="Contoh: Aplikasi sangat bagus dan mudah digunakan.",
    )

    submitted = st.form_submit_button(
        "Predict Sentiment",
        type="primary",
    )


# Run inference when form is submitted
if submitted:

    if not review_text.strip():
        st.warning("Please enter a review.")

    else:
        # Predict sentiment
        result = predict_sentiment(model, review_text)

        sentiment = result["predicted_sentiment"]
        confidence = result["confidence"]

        # Check recognized TF-IDF features
        input_features = (
            model.named_steps["tfidf"]
            .transform([result["processed_text"]])
        )

        recognized_features = input_features.nnz

        st.divider()

        st.subheader("Prediction Result")

        # Display prediction metrics
        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Predicted Sentiment",
            sentiment.upper(),
        )

        col2.metric(
            "Prediction Confidence",
            f"{confidence:.2%}",
        )

        col3.metric(
            "Recognized Features",
            recognized_features,
        )

        # Handle zero-vector and uncertain predictions
        if recognized_features == 0:
            st.warning(
                "No recognized features were found. "
                "This prediction is based on class priors "
                "and should not be considered reliable."
            )

        elif confidence < 0.5:
            st.warning(
                "The model is uncertain about this prediction."
            )

        elif sentiment == "positive":
            st.success("The review is predicted as positive.")

        elif sentiment == "negative":
            st.error("The review is predicted as negative.")

        else:
            st.info("The review is predicted as neutral.")

        # Create probability dataframe
        probability_df = pd.DataFrame({
            "sentiment": list(result["probabilities"].keys()),
            "probability": list(result["probabilities"].values()),
        })

        probability_df["percentage"] = (
            probability_df["probability"] * 100
        )

        # Probability chart
        st.subheader("Class Probabilities")

        fig = px.bar(
            probability_df,
            x="sentiment",
            y="percentage",
            color="sentiment",
            color_discrete_map=SENTIMENT_COLORS,
            text_auto=".2f",
        )

        fig.update_layout(
            showlegend=False,
            xaxis_title="Sentiment",
            yaxis_title="Probability (%)",
        )

        fig.update_yaxes(range=[0, 100])

        st.plotly_chart(fig)

        # Probability table
        st.dataframe(
            probability_df.round(4),
            hide_index=True,
        )

        # Show preprocessing result
        with st.expander("Preprocessing Result"):

            st.markdown("**Original text**")
            st.write(result["content"])

            st.markdown("**Processed text**")
            st.write(result["processed_text"])

        # Model information
        with st.expander("Model Information"):

            classifier = model.named_steps["classifier"]
            vectorizer = model.named_steps["tfidf"]

            st.write("Algorithm: Multinomial Naive Bayes")
            st.write("Feature extraction: TF-IDF")
            st.write("Alpha:", classifier.alpha)

            st.write(
                "Vocabulary size:",
                len(vectorizer.vocabulary_),
            )

            st.write(
                "Sentiment classes:",
                classifier.classes_.tolist(),
            )

        st.caption(
            "Prediction probabilities are model estimates, "
            "not guarantees of correctness."
        )