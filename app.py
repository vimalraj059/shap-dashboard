
import streamlit as st
import shap
import xgboost as xgb
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(layout="wide")
st.title("🔍 Model Explainability Dashboard with SHAP")

# ---------------- DATA ----------------
@st.cache_data
def load_data():
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = data.target
    return X, y, data

X, y, data_info = load_data()

# ---------------- MODEL ----------------
@st.cache_resource
def train_model():
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss"
    )

    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))

    return model, X_train, X_test, y_train, y_test, acc

model, X_train, X_test, y_train, y_test, acc = train_model()

joblib.dump(model, "xgb_model.pkl")

st.success(f"Model Accuracy: {acc:.4f}")

# ---------------- SHAP ----------------
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# ---------------- GLOBAL SHAP ----------------
st.header("Global Feature Importance")

plt.figure()
shap.summary_plot(shap_values, X_test, show=False)
st.pyplot(plt.gcf())
plt.clf()

st.header("Feature Importance Bar")

plt.figure()
shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
st.pyplot(plt.gcf())
plt.clf()

# ---------------- INSTANCE EXPLANATION ----------------
st.header("Individual Prediction")

idx = st.slider("Select sample", 0, len(X_test)-1, 0)
sample = X_test.iloc[[idx]]

pred = model.predict(sample)[0]
prob = model.predict_proba(sample)[0][pred]

st.write("Prediction:", data_info.target_names[pred])
st.write("Confidence:", round(prob,3))

st.subheader("Waterfall Plot")

plt.figure()
shap.plots._waterfall.waterfall_legacy(
    explainer.expected_value,
    shap_values[idx],
    sample.iloc[0],
    show=False
)
st.pyplot(plt.gcf())
plt.clf()

st.success("Dashboard Ready ✅")
