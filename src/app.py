# medical_prediction/src/app.py
import streamlit as st
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import os
from io import BytesIO

st.set_page_config(page_title="Diabetes Predictor", layout="centered")

st.title("Diabetes Prediction — Interactive UI")
st.write("Simple UI to load a trained model and predict diabetes for single or multiple samples.")

# Project paths
MODEL_DIR = Path("models")
DATA_DIR = Path("data")

# Helper: list available models
def list_models():
    if not MODEL_DIR.exists():
        return []
    return sorted([p.name for p in MODEL_DIR.glob("best_model_*.joblib")])

# Load model cached
@st.cache_data(show_spinner=False)
def load_model(model_path: str):
    data = joblib.load(model_path)
    model = data.get("model")
    imputer = data.get("imputer")
    feature_names = data.get("feature_names")
    scaler = data.get("scaler", None)
    return {"model": model, "imputer": imputer, "feature_names": feature_names, "scaler": scaler}

# Preprocess function returns DataFrame with feature_names (prevents sklearn warnings)
def preprocess_df_return_df(df: pd.DataFrame, imputer, feature_names, scaler=None):
    df = df.copy()
    df = df[feature_names]  # reorder/select
    if imputer is not None:
        arr = imputer.transform(df)
        df = pd.DataFrame(arr, columns=feature_names)
    if scaler is not None:
        arr = scaler.transform(df)
        df = pd.DataFrame(arr, columns=feature_names)
    return df

# Sidebar: model selection and threshold
st.sidebar.header("Model & Settings")
available_models = list_models()
if not available_models:
    st.sidebar.error("No models found in ./models/. Train and save a model first.")
    st.stop()

selected_model_name = st.sidebar.selectbox("Choose saved model", available_models)
model_path = MODEL_DIR / selected_model_name
threshold = st.sidebar.slider("Probability threshold for positive (diabetic)", 0.0, 1.0, 0.50, 0.01)
st.sidebar.markdown("---")
st.sidebar.write(f"Model file: `{selected_model_name}`")

# Load selected model
with st.spinner("Loading model..."):
    mdl = load_model(str(model_path))
model = mdl["model"]
imputer = mdl["imputer"]
feature_names = mdl["feature_names"]
scaler = mdl["scaler"]

st.markdown("### Feature order used by the model")
st.write(feature_names)

# Two tabs: Single input and Batch (CSV)
tab1, tab2 = st.tabs(["Single patient", "Batch (CSV)"])

with tab1:
    st.subheader("Predict for a single patient")
    st.write("Enter numeric values for each feature and click Predict.")
    # build form
    with st.form("single_form"):
        values = {}
        cols = st.columns(2)
        for i, feat in enumerate(feature_names):
            # show fields in two-column layout
            if i % 2 == 0:
                values[feat] = cols[0].text_input(feat, value="")
            else:
                values[feat] = cols[1].text_input(feat, value="")
        submit_single = st.form_submit_button("Predict")

    if submit_single:
        # Validate and convert
        try:
            vals = [float(values[f]) for f in feature_names]
        except Exception as e:
            st.error("Please enter numeric values for all features.")
        else:
            X_df = pd.DataFrame([vals], columns=feature_names)
            X_proc = preprocess_df_return_df(X_df, imputer, feature_names, scaler)
            # Predict probabilities if available
            prob = None
            if hasattr(model, "predict_proba"):
                prob = model.predict_proba(X_proc)[:, 1][0]
                pred = int(prob >= threshold)
            else:
                pred = int(model.predict(X_proc)[0])
            st.markdown("#### Result")
            st.write(f"**Prediction (1 = diabetic, 0 = non-diabetic):** {pred}")
            if prob is not None:
                st.write(f"**Predicted probability:** {prob:.4f}")
                st.write(f"**Decision at threshold {threshold}:** {int(prob >= threshold)}")
            st.markdown("##### Input values")
            st.table(X_df.T.rename(columns={0: "value"}))

with tab2:
    st.subheader("Batch prediction by CSV upload")
    st.write("Upload a CSV file containing the same feature columns (no Outcome column). The app will return predictions as a downloadable CSV.")
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
    sample_button_col1, sample_button_col2 = st.columns(2)
    if sample_button_col1.button("Show example CSV"):
        # Create small sample using median values from training CSV if available
        sample_path = DATA_DIR / "diabetes.csv"
        if sample_path.exists():
            df_sample = pd.read_csv(sample_path).drop(columns=["Outcome"], errors="ignore").sample(n=3, random_state=1)
        else:
            # fallback: simple placeholder row
            df_sample = pd.DataFrame([dict(zip(feature_names, [0]*len(feature_names)))])
        st.download_button("Download example CSV", df_sample.to_csv(index=False).encode("utf-8"), file_name="example_new_samples.csv", mime="text/csv")
    if uploaded_file is not None:
        try:
            df_new = pd.read_csv(uploaded_file)
        except Exception as e:
            st.error("Could not read CSV. Please upload a valid CSV file.")
            df_new = None

        if df_new is not None:
            missing = [c for c in feature_names if c not in df_new.columns]
            if missing:
                st.error(f"Uploaded CSV is missing columns: {missing}")
            else:
                st.write("Preview of uploaded data (first 5 rows):")
                st.dataframe(df_new.head())
                if st.button("Run batch prediction"):
                    X_proc = preprocess_df_return_df(df_new, imputer, feature_names, scaler)
                    probs = None
                    if hasattr(model, "predict_proba"):
                        probs = model.predict_proba(X_proc)[:, 1]
                        preds = (probs >= threshold).astype(int)
                    else:
                        preds = model.predict(X_proc)
                    out = df_new.copy()
                    out["prediction"] = preds
                    if probs is not None:
                        out["probability"] = probs
                    csv_bytes = out.to_csv(index=False).encode("utf-8")
                    st.success("Prediction done. Download the CSV below.")
                    st.download_button("Download predictions.csv", csv_bytes, file_name="predictions.csv", mime="text/csv")

st.markdown("---")
st.caption("Built with Streamlit — run with `streamlit run src/app.py` from project root.")
