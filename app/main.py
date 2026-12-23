import streamlit as st


# Define application pages
overview_page = st.Page(
    "pages/overview.py",
    title="Overview",
    icon=":material/dashboard:",
    default=True,
)

complaint_page = st.Page(
    "pages/complaint_analysis.py",
    title="Complaint Analysis",
    icon=":material/analytics:",
)

prediction_page = st.Page(
    "pages/sentiment_prediction.py",
    title="Sentiment Prediction",
    icon=":material/psychology:",
)


# Configure navigation
navigation = st.navigation([
    overview_page,
    complaint_page,
    prediction_page,
])


# Run selected page
navigation.run()