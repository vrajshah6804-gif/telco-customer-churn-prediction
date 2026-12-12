
# TelcoPredict: Customer Churn Intelligence

**QM 38900 – Using AI for Business Analytics**  
**Prepared by: Vraj Shah**

## Project Overview

TelcoPredict is an interactive machine learning application designed to help telecommunications companies identify customers who may be at risk of discontinuing their services.

The application follows the Problem–Data–Insights–Deployment (PDID) framework and demonstrates how predictive analytics can support customer retention decisions.

## Live Application

https://telcopredict-vrajshah.streamlit.app

## Business Problem

Telecommunications companies need to identify customers at risk of leaving so they can prioritize retention efforts.

The project's central research question is:

**Can customer characteristics, account information, and service subscriptions help predict customer churn?**

## Dataset

Source: IBM Telco Customer Churn sample dataset.

- 7,043 customer records
- 21 original columns
- 1,869 churned customers
- Overall churn rate: 26.5%

The dataset includes customer demographics, tenure, contract types, service subscriptions, billing information, and churn status.

## Data Preparation

The data preparation process includes:

- Converting TotalCharges to numeric format
- Addressing 11 missing TotalCharges values associated with zero-month tenure
- Excluding customerID from model predictors
- Encoding categorical variables
- Scaling numerical variables
- Using a stratified 80/20 training and testing split

Preprocessing is included within the machine learning pipeline to help prevent data leakage.

## Predictive Models

Two classification algorithms were evaluated:

1. Logistic Regression
2. Random Forest

Model selection used five-fold cross-validation average precision on the training dataset.

Logistic Regression was selected based on its higher cross-validation average precision.

## Model Performance

Results on the held-out test set:

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 80.55% | 79.49% |
| Precision | 65.72% | 64.71% |
| Recall | 55.88% | 50.00% |
| F1-score | 60.40% | 56.41% |
| Average Precision | 63.43% | 64.16% |
| ROC-AUC | 84.21% | 83.65% |

These results reflect performance on the IBM sample and do not establish performance on a real telecom company's customers.

## Streamlit Application Features

### Executive Overview

Displays customer statistics, churn rates, and interactive visualizations.

### Churn Predictor

Allows users to enter customer characteristics and generate an estimated churn probability using the selected machine learning model.

### Model Performance

Compares model performance using evaluation metrics and visualizations.

### Retention Decision Center

Demonstrates how estimated churn probabilities can help prioritize customers for retention review.

The recommendations are illustrative and have not been experimentally validated.

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Plotly
- Streamlit
- GitHub Actions

## Running the Application

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch Streamlit:

```bash
streamlit run app.py
```

To retrain the models:

```bash
python train_model.py
```

## Project Limitations

- The dataset represents a fictional telecommunications company.
- Model predictions are estimates, not guarantees.
- Observed relationships do not prove causation.
- The dataset does not provide comprehensive time-stamped customer histories.
- Real-world deployment would require external validation and monitoring.

## Conclusion

TelcoPredict demonstrates a complete analytical workflow, from defining a business problem to deploying an interactive predictive application.

The project highlights how machine learning can help decision-makers identify potentially higher-risk customers and prioritize retention analysis.
