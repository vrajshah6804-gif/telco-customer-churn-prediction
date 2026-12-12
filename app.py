from pathlib import Path
import json

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "Telco-Customer-Churn.csv"
MODEL_FILE = ROOT / "models" / "churn_model.joblib"
METRICS_FILE = ROOT / "reports" / "model_metrics.json"

st.set_page_config(page_title="TelcoPredict | Churn Intelligence", page_icon="📡", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1320px;}
h1, h2, h3 {letter-spacing: -0.025em;}
div[data-testid="stMetric"] {background: rgba(125, 145, 170, 0.08); border: 1px solid rgba(125,145,170,0.22); padding: 15px; border-radius: 12px;}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    data = pd.read_csv(DATA_FILE)
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    data.loc[data["TotalCharges"].isna() & data["tenure"].eq(0), "TotalCharges"] = 0
    return data

@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)

@st.cache_data
def load_metrics():
    return json.loads(METRICS_FILE.read_text(encoding="utf-8"))

try:
    df = load_data()
    model = load_model()
    metrics = load_metrics()
except (FileNotFoundError, OSError, ValueError, KeyError) as error:
    st.error(f"Required project file could not be loaded: {error}")
    st.info("The repository must contain data/Telco-Customer-Churn.csv, models/churn_model.joblib and reports/model_metrics.json.")
    st.stop()

FEATURES = [column for column in df.columns if column not in ("customerID", "Churn")]
NUMERIC = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [column for column in FEATURES if column not in NUMERIC]

st.sidebar.title("📡 TelcoPredict")
st.sidebar.caption("Customer churn intelligence")
page = st.sidebar.radio("Explore", ["Executive Overview", "Churn Predictor", "Model Performance", "Retention Insights"])
st.sidebar.divider()
st.sidebar.caption("QM 38900 · Vraj Shah")
st.sidebar.caption("IBM fictional telecom sample · Decision-support demonstration")

if page == "Executive Overview":
    st.title("Customer Churn | Executive Overview")
    st.write("Explore the same IBM Telco Customer Churn sample used in the midterm project.")
    contract_filter = st.multiselect("Contract type", sorted(df["Contract"].unique()), default=sorted(df["Contract"].unique()))
    filtered = df[df["Contract"].isin(contract_filter)]
    if filtered.empty:
        st.warning("Select at least one contract type.")
        st.stop()
    churn = filtered["Churn"].eq("Yes")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", f"{len(filtered):,}")
    c2.metric("Churned", f"{int(churn.sum()):,}")
    c3.metric("Churn rate", f"{churn.mean():.1%}")
    c4.metric("Retained", f"{int((~churn).sum()):,}")
    left, right = st.columns(2)
    counts = filtered["Churn"].value_counts().rename_axis("Status").reset_index(name="Customers")
    with left:
        st.plotly_chart(px.pie(counts, names="Status", values="Customers", hole=0.55, title="Customer outcomes"), use_container_width=True)
    rates = filtered.groupby("Contract", as_index=False).agg(churn_rate=("Churn", lambda x: x.eq("Yes").mean()), customers=("Churn", "size"))
    with right:
        fig = px.bar(rates, x="Contract", y="churn_rate", text="customers", title="Churn rate by contract type", labels={"churn_rate": "Churn rate", "Contract": "Contract", "customers": "Customers"})
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)
    left, right = st.columns(2)
    with left:
        fig = px.box(filtered, x="Churn", y="tenure", color="Churn", title="Customer tenure by outcome", labels={"tenure": "Tenure (months)"})
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.box(filtered, x="Churn", y="MonthlyCharges", color="Churn", title="Monthly charges by outcome", labels={"MonthlyCharges": "Monthly charges ($)"})
        st.plotly_chart(fig, use_container_width=True)
    st.caption("Charts are descriptive associations, not causal evidence. Contract filtering affects the metrics and charts above.")

elif page == "Churn Predictor":
    st.title("Customer Churn Predictor")
    st.write("Enter a hypothetical customer's information to estimate churn probability with the selected trained model.")
    st.caption(f"Model: {metrics['selected_model']} · Selection: {metrics['selection_metric']} · Fixed classification threshold: {metrics['decision_threshold']:.0%}")
    with st.form("customer_form"):
        st.subheader("Customer account")
        a, b, c = st.columns(3)
        with a:
            tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12, step=1)
            monthly = st.number_input("Monthly charges ($)", min_value=0.0, max_value=1000.0, value=75.0, step=1.0)
            total = st.number_input("Total charges ($)", min_value=0.0, max_value=100000.0, value=900.0, step=10.0)
            senior = st.selectbox("Senior citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
        inputs = {"tenure": tenure, "MonthlyCharges": monthly, "TotalCharges": total, "SeniorCitizen": senior}
        cat_halves = [c for c in CATEGORICAL]
        for idx, feature in enumerate(cat_halves):
            options = sorted(df[feature].dropna().astype(str).unique().tolist())
            with (b if idx % 2 == 0 else c):
                inputs[feature] = st.selectbox(feature.replace("_", " "), options, index=0, key=f"form_{feature}")
        submit = st.form_submit_button("Predict customer churn", type="primary", use_container_width=True)
    if submit:
        example = pd.DataFrame([{name: inputs[name] for name in FEATURES}])
        probability = float(model.predict_proba(example)[0, 1])
        flagged = probability >= float(metrics["decision_threshold"])
        st.subheader("Prediction result")
        l, r = st.columns([1, 2])
        l.metric("Estimated churn probability", f"{probability:.1%}")
        r.progress(min(max(probability, 0.0), 1.0))
        if flagged:
            st.warning("Flagged for retention review at the 50% model threshold.")
        else:
            st.success("Not flagged at the 50% model threshold.")
        st.info("This is a model-estimated probability for a hypothetical record, not a guarantee of future behavior. It does not explain what caused the prediction or prove any intervention would work.")
        if tenure < 12:
            st.write("**Suggested business review:** Newer customers may benefit from onboarding and service-experience outreach. This is a proposed action, not an experimentally validated recommendation.")
        elif inputs["Contract"] == "Month-to-month":
            st.write("**Suggested business review:** Review service satisfaction and whether a longer contract is appropriate. This is a proposed action, not an experimentally validated recommendation.")
        else:
            st.write("**Suggested business review:** Review customer feedback and service needs before choosing an outreach action.")
    st.caption("Use realistic and internally consistent selections (e.g., no internet add-ons when InternetService is 'No').")

elif page == "Model Performance":
    st.title("Model Performance & Validation")
    st.write("Results from a stratified 80/20 train–test split. Model choice used only five-fold cross-validation on the training set.")
    st.success(f"Selected model: {metrics['selected_model']}")
    names = list(metrics["models"].keys())
    compare = pd.DataFrame({name: {
        "Accuracy": metrics["models"][name]["accuracy"],
        "Precision": metrics["models"][name]["precision"],
        "Recall": metrics["models"][name]["recall"],
        "F1": metrics["models"][name]["f1_score"],
        "Test AP": metrics["models"][name]["pr_auc"],
        "ROC-AUC": metrics["models"][name]["roc_auc"],
        "Training CV AP": metrics["models"][name]["cv_average_precision_mean"],
    } for name in names}).T
    st.dataframe(compare.style.format("{:.1%}"), use_container_width=True)
    st.plotly_chart(px.bar(compare.reset_index().melt(id_vars="index", value_vars=["Precision", "Recall", "F1"]), x="variable", y="value", color="index", barmode="group", title="Held-out test classification metrics", labels={"index": "Model", "variable": "Metric", "value": "Score"}), use_container_width=True)
    selected = metrics["models"][metrics["selected_model"]]
    cm = selected["confusion_matrix"]
    fig = go.Figure(data=go.Heatmap(z=cm, x=["Predict stay", "Predict churn"], y=["Actual stay", "Actual churn"], text=cm, texttemplate="%{text}", colorscale="Blues", showscale=False))
    fig.update_layout(title="Selected-model confusion matrix", height=365)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Average precision is summarized as 'Test AP'; it is an area-based summary of the precision–recall curve. The classification confusion matrix uses a 0.50 threshold.")
    st.info("Important limitation: this is a fictional static sample. Scores may not transfer to real operational data, and churn associations do not prove causation.")

else:
    st.title("Retention Decision Center")
    st.write("Illustrate how a manager could prioritize outreach with the model. These are retrospective scores on the sample, not independently validated future outcomes.")
    features = df[FEATURES].copy()
    probabilities = model.predict_proba(features)[:, 1]
    ranked = df[["customerID", "Contract", "tenure", "MonthlyCharges", "Churn"]].copy()
    ranked["Estimated churn probability"] = probabilities
    ranked["Risk band"] = pd.cut(probabilities, bins=[-0.01, 0.3, 0.6, 1.01], labels=["Lower", "Moderate", "Higher"])
    n = st.slider("Number of customers to review", min_value=10, max_value=200, value=30, step=10)
    st.write("**Highest estimated churn probabilities**")
    prioritized = ranked.sort_values("Estimated churn probability", ascending=False).head(n)
    st.dataframe(prioritized.style.format({"MonthlyCharges": "${:.2f}", "Estimated churn probability": "{:.1%}"}), use_container_width=True, hide_index=True)
    st.download_button("Download prioritized customers (CSV)", data=prioritized.to_csv(index=False).encode("utf-8"), file_name="telco_retention_review.csv", mime="text/csv")
    st.subheader("Practical decision workflow")
    st.markdown("1. Select an outreach capacity.\n2. Review customers with the highest estimated churn risk.\n3. Assess suitability and service needs before contacting them.\n4. Track retention campaign outcomes before claiming effectiveness.")
    st.warning("The sample includes the actual churn outcome, shown for classroom transparency. This is not a real operational prospect list. For any deployment with real customers, remove unknown future outcomes and apply privacy and fairness controls.")
