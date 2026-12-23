# Digital Banking Review Analysis

An NLP-based sentiment analysis project for Indonesian digital banking
applications, including myBCA, BRImo, and Livin' by Mandiri.

This project combines machine learning sentiment classification,
rule-based complaint categorization, and an interactive Streamlit dashboard.

## Project Documentation

- [Product Requirements Document (PRD)](docs/PRD.md)

## Project Links

- [Live Dashboard](https://digital-banking-review-analysis.streamlit.app/)
- [GitHub Repository](https://github.com/AntoniusChandra/digital-banking-review-analysis)

## Project Objectives

- Classify customer reviews into negative, neutral, and positive sentiments.
- Compare customer sentiment across digital banking applications.
- Analyze sentiment trends over time.
- Identify frequently mentioned complaint categories.
- Provide an interactive dashboard and real-time sentiment prediction.

## Dataset

The dataset consists of 15,000 Google Play Store reviews collected
from three Indonesian digital banking applications.

| Application | Total Reviews |
|---|---:|
| myBCA | 5,000 |
| BRImo | 5,000 |
| Livin' by Mandiri | 5,000 |
| **Total** | **15,000** |

The sentiment classification model uses content-based labels generated
by a pretrained Indonesian RoBERTa sentiment classifier, supplemented
with manually assigned labels.

| Dataset | Samples |
|---|---:|
| Modeling dataset | 11,736 |
| Training set | 9,388 |
| Validation set | 2,348 |
| Human-reviewed evaluation set | 300 |

## Methodology

1. Collect reviews using Google Play Scraper.
2. Perform exploratory data analysis and data cleaning.
3. Generate content-based sentiment labels.
4. Remove duplicate texts and check for evaluation data leakage.
5. Perform text normalization.
6. Extract unigram and bigram features using TF-IDF.
7. Train a Multinomial Naive Bayes classifier.
8. Handle class imbalance using balanced sample weights.
9. Perform hyperparameter tuning using stratified cross-validation.
10. Evaluate the trained model.
11. Analyze customer sentiment and complaint categories.
12. Deploy the model through a Streamlit dashboard.

## Model Configuration

| Parameter | Value |
|---|---|
| Algorithm | Multinomial Naive Bayes |
| Labeling method | Content-based |
| Feature extraction | TF-IDF |
| N-gram range | (1, 2) |
| Vocabulary size | 18,045 |
| Alpha | 5.0 |
| Fit prior | True |
| Sample weighting | Balanced |
| Cross-validation | Stratified 3-fold |

## Experiment Results

| Experiment | Validation Accuracy | Validation Macro F1 |
|---|---:|---:|
| Baseline | 83.52% | 56.55% |
| Uniform Prior | 85.60% | 62.12% |
| Balanced Sample Weight | 84.37% | 70.73% |
| Tuned Balanced Weight | **85.09%** | **71.34%** |

Balanced sample weighting improved minority-class recognition.
Hyperparameter tuning selected an alpha value of 5.0.

## Final Model Performance

| Dataset | Accuracy | Macro F1 |
|---|---:|---:|
| Training | 89.84% | 83.46% |
| Validation | 85.09% | 71.34% |
| Human-reviewed evaluation | 85.00% | 66.50% |

Best cross-validation Macro F1: **71.54%**.

### Evaluation Results by Sentiment

| Sentiment | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Negative | 90.57% | 92.75% | 91.65% | 207 |
| Neutral | 20.83% | 21.74% | 21.28% | 23 |
| Positive | 90.62% | 82.86% | 86.57% | 70 |

## Customer Sentiment Analysis

The trained model was applied to all 15,000 collected reviews.

| Predicted Sentiment | Reviews | Percentage |
|---|---:|---:|
| Negative | 8,339 | 55.59% |
| Neutral | 1,406 | 9.37% |
| Positive | 5,255 | 35.03% |

### Common Review Period

To reduce differences caused by unequal review collection periods,
the applications were also compared within a shared observation period:
20 November to 17 December 2026.

| Application | Reviews | Negative Sentiment |
|---|---:|---:|
| BRImo | 4,984 | 57.00% |
| Livin' by Mandiri | 2,274 | 64.91% |
| myBCA | 689 | 51.23% |

### Complaint Categorization

Negative reviews were analyzed using rule-based keyword matching.

| Application | Most Frequently Matched Category |
|---|---|
| BRImo | Performance & Connection |
| Livin' by Mandiri | Balance & Fees |
| myBCA | Verification & OTP |

The keyword rules matched at least one complaint category in
66.14% of the negative reviews.

Complaint categorization is multi-label and does not use a separately
trained classification model.

## Streamlit Dashboard

The application provides three interactive pages:

### Overview

- Overall sentiment distribution.
- Application and review period filters.
- Sentiment comparison by application.
- Daily negative sentiment trends.

### Complaint Analysis

- Complaint category distribution.
- Category comparison heatmap.
- Frequently mentioned bigrams.
- Keyword matching coverage.

### Sentiment Prediction

- Real-time review classification.
- Predicted sentiment and class probabilities.
- Prediction confidence.
- Recognized TF-IDF features.
- Warning for unrecognized or uncertain inputs.

## Project Structure

```text
digital-banking-review-analysis/
├── app/
├── data/
├── docs/
├── models/
├── notebooks/
├── reports/
├── scripts/
├── src/
├── pyproject.toml
├── uv.lock
└── README.md
```

## Installation

### Prerequisites

- Python 3.11
- uv package manager

### Clone the Repository

```bash
git clone <repository-url>
cd digital-banking-review-analysis
```

### Install Dependencies

```bash
uv sync --no-dev
```

### Run the Application

```bash
uv run --no-dev streamlit run app/main.py
```

Open the application in your browser:

```text
http://localhost:8501
```

The application uses the included trained model and processed dashboard
dataset. Retraining is not required to run the dashboard.

### Verify Model Predictions

```bash
uv run --no-dev python scripts/verify_model.py
```

This script compares predictions from the local environment with
previously exported Colab inference results.

## Technologies

- Python
- pandas
- NumPy
- scikit-learn
- Transformers
- PyTorch
- TF-IDF
- Multinomial Naive Bayes
- Regular Expressions
- Streamlit
- Plotly
- Google Colab
- uv

## Limitations

- Most training labels are pseudo-labels generated by pretrained RoBERTa.
- Neutral sentiment remains difficult to classify.
- The evaluation dataset is small and was reviewed with AI assistance.
- The evaluation dataset was used in earlier experiments and is not a
  fully independent final test set.
- TF-IDF may fail to recognize slang, misspellings, emojis, or unseen words.
- Complaint categorization relies on predefined keyword rules.
- Keyword matching coverage does not measure categorization accuracy.
- Predicted sentiment distributions are not representative of all
  banking customers.
- Equal observation periods do not eliminate all sampling biases.
- Raw and annotated datasets are excluded from the public repository
  for privacy reasons.

The dashboard is intended as an educational demonstration of NLP
and customer review analytics, not an official assessment of the banks.

