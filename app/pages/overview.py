from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


# Page configuration
st.set_page_config(
    page_title="Digital Banking Review Analysis",
    page_icon="🏦",
    layout="wide",
)


# Project configuration
PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_DIR / "data" / "processed" / "dashboard_dataset.csv"
)

SENTIMENT_ORDER = ["negative", "neutral", "positive"]

SENTIMENT_COLORS = {
    "negative": "#E74C3C",
    "neutral": "#F1C40F",
    "positive": "#2ECC71",
}


@st.cache_data
def load_data() -> pd.DataFrame:
    """Load dashboard dataset."""

    return pd.read_csv(
        DATA_PATH,
        parse_dates=["at"],
    )


# Load dataset
df = load_data()


# Page title
st.title("Digital Banking Review Analysis")

st.caption(
    "Content-based sentiment analysis of myBCA, BRImo, and Livin' reviews."
)


# Sidebar filters
st.sidebar.header("Filters")

selected_apps = st.sidebar.multiselect(
    "Banking applications",
    options=sorted(df["app_name"].unique()),
    default=sorted(df["app_name"].unique()),
)

selected_period = st.sidebar.radio(
    "Review period",
    options=["All Reviews", "Common Period"],
)


# Apply application filter
filtered_df = df[
    df["app_name"].isin(selected_apps)
].copy()

# Apply period filter
if selected_period == "Common Period":
    filtered_df = filtered_df[
        filtered_df["in_common_period"]
    ]


# Handle empty dataset
if filtered_df.empty:
    st.warning("No reviews match the selected filters.")
    st.stop()


# Calculate sentiment counts
total_reviews = len(filtered_df)

sentiment_counts = (
    filtered_df["predicted_sentiment"]
    .value_counts()
    .reindex(SENTIMENT_ORDER, fill_value=0)
)

sentiment_percentages = (
    sentiment_counts / total_reviews * 100
)


# KPI metrics
col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Reviews", f"{total_reviews:,}")

col2.metric(
    "Negative",
    f"{sentiment_percentages['negative']:.2f}%",
)

col3.metric(
    "Neutral",
    f"{sentiment_percentages['neutral']:.2f}%",
)

col4.metric(
    "Positive",
    f"{sentiment_percentages['positive']:.2f}%",
)


st.divider()


# Overall sentiment distribution
st.subheader("Overall Sentiment Distribution")

sentiment_summary = (
    sentiment_counts
    .rename_axis("sentiment")
    .reset_index(name="count")
)

fig = px.bar(
    sentiment_summary,
    x="sentiment",
    y="count",
    color="sentiment",
    color_discrete_map=SENTIMENT_COLORS,
    category_orders={"sentiment": SENTIMENT_ORDER},
    text_auto=True,
)

fig.update_layout(showlegend=False)

st.plotly_chart(fig)


# Sentiment distribution by application
st.subheader("Sentiment by Application")

app_sentiment_counts = pd.crosstab(
    filtered_df["app_name"],
    filtered_df["predicted_sentiment"],
).reindex(
    columns=SENTIMENT_ORDER,
    fill_value=0,
)

app_sentiment_percentages = (
    app_sentiment_counts
    .div(app_sentiment_counts.sum(axis=1), axis=0)
    * 100
)

fig_app = px.bar(
    app_sentiment_percentages,
    barmode="stack",
    color_discrete_map=SENTIMENT_COLORS,
    labels={
        "value": "Percentage of Reviews",
        "app_name": "Application",
    },
)

fig_app.update_yaxes(range=[0, 100])

st.plotly_chart(fig_app)

st.dataframe(
    app_sentiment_percentages.round(2)
)

st.caption(
    "Sentiment labels are model predictions, not verified customer opinions. "
    "Review collection periods differ across applications."
)

# Daily negative sentiment trend
st.divider()

st.subheader("Daily Negative Sentiment Trend")

# Prepare daily review data
trend_df = filtered_df.copy()

trend_df["review_date"] = trend_df["at"].dt.normalize()

trend_df["is_negative"] = (
    trend_df["predicted_sentiment"] == "negative"
)

# Aggregate daily reviews per application
daily_trend = (
    trend_df.groupby(["review_date", "app_name"])
    .agg(
        negative_reviews=("is_negative", "sum"),
        total_reviews=("is_negative", "count"),
    )
    .reset_index()
)

# Calculate daily negative sentiment percentage
daily_trend["negative_percentage"] = (
    daily_trend["negative_reviews"]
    / daily_trend["total_reviews"]
    * 100
)

# Create interactive trend chart
fig_trend = px.line(
    daily_trend,
    x="review_date",
    y="negative_percentage",
    color="app_name",
    markers=True,
    hover_data=[
        "negative_reviews",
        "total_reviews",
    ],
    labels={
        "review_date": "Review Date",
        "negative_percentage": "Negative Sentiment (%)",
        "app_name": "Application",
        "negative_reviews": "Negative Reviews",
        "total_reviews": "Total Reviews",
    },
)

fig_trend.update_yaxes(range=[0, 100])

st.plotly_chart(fig_trend)

st.caption(
    "Daily percentages may fluctuate when review counts are small. "
    "The first and last dates may contain partial-day observations."
)