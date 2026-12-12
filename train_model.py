
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "Telco-Customer-Churn.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)
print("Duplicate customer IDs:", df["customerID"].duplicated().sum())

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

missing_charges = int(df["TotalCharges"].isna().sum())

print("Missing TotalCharges:", missing_charges)

zero_tenure_missing = (
    df["TotalCharges"].isna() & (df["tenure"] == 0)
)

df.loc[zero_tenure_missing, "TotalCharges"] = 0

df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

if df["Churn"].isna().any():
    raise ValueError("Unexpected values in Churn column.")

X = df.drop(columns=["customerID", "Churn"])
y = df["Churn"].astype(int)

numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude=["int64", "float64"]
).columns.tolist()

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    (
        "encoder",
        OneHotEncoder(handle_unknown="ignore"),
    ),
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features),
])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=42,
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    ),
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

results = {}
fitted_models = {}

for name, classifier in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])

    cv_scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="average_precision",
        n_jobs=1,
    )

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    results[name] = {
        "cv_average_precision_mean": float(cv_scores.mean()),
        "cv_average_precision_std": float(cv_scores.std()),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(
            precision_score(y_test, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, predictions, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_test, predictions, zero_division=0)
        ),
        "pr_auc": float(
            average_precision_score(y_test, probabilities)
        ),
        "roc_auc": float(
            roc_auc_score(y_test, probabilities)
        ),
        "confusion_matrix": confusion_matrix(
            y_test, predictions
        ).tolist(),
    }

    fitted_models[name] = pipeline

    print("\nModel:", name)
    print("CV Average Precision:", round(cv_scores.mean(), 4))
    print("Test Accuracy:", round(results[name]["accuracy"], 4))
    print("Test Precision:", round(results[name]["precision"], 4))
    print("Test Recall:", round(results[name]["recall"], 4))
    print("Test F1:", round(results[name]["f1_score"], 4))
    print("Test PR-AUC:", round(results[name]["pr_auc"], 4))

best_model_name = max(
    results,
    key=lambda name: results[name]["cv_average_precision_mean"],
)

best_pipeline = fitted_models[best_model_name]

print("\nSelected Model:", best_model_name)

joblib.dump(
    best_pipeline,
    MODEL_DIR / "churn_model.joblib",
)

report = {
    "dataset_rows": int(len(df)),
    "dataset_columns": 21,
    "missing_total_charges_before_cleaning": missing_charges,
    "training_rows": int(len(X_train)),
    "testing_rows": int(len(X_test)),
    "selection_metric": "5-fold CV average precision",
    "selected_model": best_model_name,
    "decision_threshold": 0.50,
    "models": results,
}

with open(
    REPORT_DIR / "model_metrics.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(report, file, indent=4)

print("\nTraining completed successfully!")
print("Saved: models/churn_model.joblib")
print("Saved: reports/model_metrics.json")
