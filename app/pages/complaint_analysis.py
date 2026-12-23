from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


# Page configuration
st.set_page_config(
    page_title="Complaint Analysis",
    page_icon="📊",
    layout="wide",
)


# Project configuration
PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_DIR / "data" / "processed" / "dashboard_dataset.csv"
)

KEYWORD_PATH = (
    PROJECT_DIR / "reports" / "negative_review_keywords.csv"
)

COMPLAINT_CATEGORIES = [
    "Login & Account Access",
    "App Error & Crash",
    "Update",
    "Verification & OTP",
    "Transaction",
    "Performance & Connection",
    "Balance & Fees",
    "Customer Service",
]


@st.cache_data
def load_data() -> pd.DataFrame:
    """Load dashboard dataset."""

    return pd.read_csv(
        DATA_PATH,
        parse_dates=["at"],
    )


@st.cache_data
def load_keywords() -> pd.DataFrame:
    """Load negative review keyword report."""

    return pd.read_csv(KEYWORD_PATH)


# Load dataset
df = load_data()


# Page title
st.title("Customer Complaint Analysis")

st.caption(
    "Explore topics mentioned in negative reviews using "
    "rule-based keyword matching."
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


# Filter negative reviews
negative_df = df[
    (df["app_name"].isin(selected_apps))
    & df["complaint_assessed"]
].copy()


# Apply period filter
if selected_period == "Common Period":
    negative_df = negative_df[
        negative_df["in_common_period"]
    ]


# Handle empty dataset
if negative_df.empty:
    st.warning("No negative reviews match the selected filters.")
    st.stop()


# Calculate complaint metrics
total_negative = len(negative_df)

matched_reviews = int(
    negative_df["complaint_matched"].sum()
)

unmatched_reviews = total_negative - matched_reviews

coverage = matched_reviews / total_negative * 100


# KPI metrics
col1, col2, col3, col4 = st.columns(4)

col1.metric("Negative Reviews", f"{total_negative:,}")
col2.metric("Matched Reviews", f"{matched_reviews:,}")
col3.metric("Unmatched Reviews", f"{unmatched_reviews:,}")
col4.metric("Coverage", f"{coverage:.2f}%")


st.divider()


# Calculate complaint category distribution
category_counts = negative_df[COMPLAINT_CATEGORIES].sum()

complaint_summary = pd.DataFrame({
    "category": category_counts.index,
    "review_count": category_counts.values,
})

complaint_summary["percentage"] = (
    complaint_summary["review_count"]
    / total_negative
    * 100
)

complaint_summary = complaint_summary.sort_values(
    "review_count",
    ascending=False,
)


# Complaint category chart
st.subheader("Complaint Category Distribution")

fig_complaints = px.bar(
    complaint_summary,
    x="review_count",
    y="category",
    orientation="h",
    color_discrete_sequence=["#E74C3C"],
    text_auto=True,
    hover_data={"percentage": ":.2f"},
)

fig_complaints.update_yaxes(autorange="reversed")

fig_complaints.update_layout(
    xaxis_title="Number of Matching Reviews",
    yaxis_title=None,
)

st.plotly_chart(fig_complaints)

st.dataframe(
    complaint_summary.round(2),
    hide_index=True,
)


# Complaint comparison by application
st.subheader("Complaint Categories by Application")

app_complaint_counts = (
    negative_df.groupby("app_name")[COMPLAINT_CATEGORIES]
    .sum()
)

app_negative_counts = (
    negative_df.groupby("app_name").size()
)

app_complaint_percentages = (
    app_complaint_counts.div(
        app_negative_counts,
        axis=0,
    ) * 100
)


# Complaint heatmap
fig_heatmap = px.imshow(
    app_complaint_percentages.T,
    text_auto=".1f",
    color_continuous_scale="YlOrRd",
    labels={
        "x": "Application",
        "y": "Complaint Category",
        "color": "Percentage (%)",
    },
    aspect="auto",
)

st.plotly_chart(fig_heatmap)


# Most frequent complaint category per application
top_complaints = pd.DataFrame({
    "top_category": app_complaint_percentages.idxmax(axis=1),
    "percentage": app_complaint_percentages.max(axis=1),
})

st.subheader("Top Complaint by Application")

st.dataframe(top_complaints.round(2))


# Overall keyword analysis
st.divider()

st.subheader("Frequently Mentioned Keywords")

st.caption(
    "This keyword report covers all negative reviews from "
    "the original dataset and is not affected by sidebar filters."
)

keyword_df = load_keywords()

top_n = st.slider(
    "Number of keywords",
    min_value=5,
    max_value=30,
    value=15,
)

fig_keywords = px.bar(
    keyword_df.head(top_n),
    x="review_count",
    y="keyword",
    orientation="h",
    color_discrete_sequence=["#64748B"],
    text_auto=True,
)

fig_keywords.update_yaxes(autorange="reversed")

st.plotly_chart(fig_keywords)


# Analysis limitations
st.info(
    "Complaint categories are identified using keyword rules, "
    "not a trained topic classification model. "
    "A negative review may match multiple categories."
)