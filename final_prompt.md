# Final Engineered Prompt — TelcoPredict

## Project Context

Act as a Python machine learning engineer, business analytics specialist, and Streamlit application developer.

Develop a complete, reproducible customer churn prediction and decision-support application for the QM 38900 individual project, following the Problem–Data–Insights–Deployment (PDID) Framework.

The project builds upon the midterm submission, which defined customer churn as the business problem and selected the IBM Telco Customer Churn dataset.

## Problem and Business Objective

Develop a predictive analytics solution to help telecommunications managers identify customers who may be at risk of discontinuing their services.

The application should enable non-technical decision-makers to understand customer churn patterns, estimate churn probabilities, and prioritize customer retention reviews.

Research questions:

1. How do churn rates vary across contract types, tenure, monthly charges, and payment methods?
2. Can customer-level characteristics predict churn on held-out observations?
3. Which analytical approach provides an appropriate balance between predictive performance, interpretability, and business usefulness?

## Data Requirements

Use the original IBM Telco Customer Churn dataset, consisting of 7,043 customer records and 21 original columns.

Perform the following preparation steps:

- Validate the dataset's structure and customer identifiers.
- Convert TotalCharges into a numerical variable.
- Investigate the 11 missing TotalCharges observations associated with zero-month tenure.
- Document the decision to replace these values with zero.
- Remove customerID from the prediction features.
- Convert the Churn target into binary values.
- Encode categorical variables and scale numerical variables.
- Use an 80/20 stratified train-test split.
- Prevent preprocessing data leakage by using scikit-learn Pipelines.

## Predictive Analytics Requirements

Develop and compare Logistic Regression and Random Forest classification models.

Use five-fold stratified cross-validation on the training data and select the model using average precision.

Evaluate models using:

- Accuracy
- Precision
- Recall
- F1-score
- Average precision
- ROC-AUC
- Confusion matrix

Use reproducible random seeds and report actual results rather than fabricated performance metrics.

Save the selected fitted model to `models/churn_model.joblib` and evaluation results to `reports/model_metrics.json`.

## Streamlit Application Requirements

Create an interactive Streamlit application named TelcoPredict.

Include four sections:

**Executive Overview:** Present overall churn statistics, interactive visualizations, and customer segmentation.

**Churn Predictor:** Allow users to enter customer account and service characteristics, then generate an estimated churn probability from the saved model.

**Model Performance:** Display the comparison between classification models, including evaluation metrics and graphical explanations.

**Retention Decision Center:** Demonstrate how customer risk scores can support retention prioritization and enable CSV downloads.

Create a professional, intuitive interface suitable for business executives.

## Business Interpretation and Ethical Limitations

Clearly distinguish prediction from causation.

State that the IBM data represents a fictional telecom sample and that model outputs are not guarantees of future behavior.

Present retention suggestions as illustrative business actions rather than experimentally validated recommendations.

Explain performance limitations, including class imbalance, false negatives, and potential generalization issues.

## Deployment Requirements

Use GitHub for source-code management and Streamlit Community Cloud for deployment.

Provide:

- `app.py`
- `requirements.txt`
- Dataset
- Trained model
- Evaluation results
- `train_model.py`
- README documentation

Ensure the deployed app loads the saved model, performs predictions, and displays the analytical findings.

## Expected Output

Deliver a reproducible predictive analytics workflow, a functioning Streamlit application, interpretable model evaluation results, and an executive-friendly customer retention decision-support tool.

Document the development process according to the Problem–Data–Insights–Deployment framework.
