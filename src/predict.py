#!/usr/bin/env python3
"""
predict.py

Load a saved model (joblib) created by the training script and run predictions on
- a CSV file of samples (same feature columns used in training, without Outcome), or
- a single interactive sample entered by the user.

This version ensures we pass a pandas DataFrame with the original feature names
to model.predict(), avoiding the sklearn UserWarning about missing feature names.
"""
import argparse
from pathlib import Path
import sys
import pandas as pd
import joblib
import numpy as np


def load_model(path):
    data = joblib.load(path)
    model = data.get("model")
    imputer = data.get("imputer")
    feature_names = data.get("feature_names")
    scaler = data.get("scaler", None)
    return model, imputer, feature_names, scaler


def preprocess_df_return_df(df: pd.DataFrame, imputer, feature_names, scaler=None):
    """
    - Reorders/selects columns to feature_names
    - Applies imputer (returns DataFrame with same columns)
    - Applies scaler (returns DataFrame with same columns)
    Always returns a DataFrame (not a numpy array) with columns == feature_names.
    """
    df = df.copy()
    df = df[feature_names]

    # Impute -> returns numpy, convert back to DataFrame
    if imputer is not None:
        arr = imputer.transform(df)
        df = pd.DataFrame(arr, columns=feature_names)

    # Scale -> returns numpy, convert back to DataFrame preserving column names
    if scaler is not None:
        arr = scaler.transform(df)
        df = pd.DataFrame(arr, columns=feature_names)

    return df


def predict_file(model_path, input_csv, out_csv=None, threshold=0.5):
    model, imputer, feature_names, scaler = load_model(model_path)
    df = pd.read_csv(input_csv)
    missing = [c for c in feature_names if c not in df.columns]
    if missing:
        print("Input CSV is missing columns:", missing)
        sys.exit(1)

    X_df = preprocess_df_return_df(df, imputer, feature_names, scaler)

    # If model supports probabilities, use them and threshold; else use model.predict
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_df)[:, 1]
        preds = (probs >= threshold).astype(int)
    else:
        preds = model.predict(X_df)
        probs = None

    result = df.copy()
    result["prediction"] = preds
    if probs is not None:
        result["probability"] = probs

    if out_csv:
        result.to_csv(out_csv, index=False)
        print(f"Saved predictions to {out_csv}")
    else:
        print(result)


def predict_single(model_path, threshold=0.5):
    model, imputer, feature_names, scaler = load_model(model_path)
    print("Enter values for the following features, one by one (numeric only):")
    values = []
    for f in feature_names:
        while True:
            val = input(f"{f}: ").strip()
            try:
                fv = float(val)
                values.append(fv)
                break
            except ValueError:
                print("Please enter a numeric value.")

    # Build DataFrame with exact feature names
    X_df = pd.DataFrame([values], columns=feature_names)

    # Preprocess into DataFrame with feature names (prevents warning)
    X_proc = preprocess_df_return_df(X_df, imputer, feature_names, scaler)

    # Predict
    prob = None
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(X_proc)[:, 1][0]
        pred = int(prob >= threshold)
    else:
        pred = int(model.predict(X_proc)[0])

    print("Prediction (1=diabetic, 0=non-diabetic):", pred)
    if prob is not None:
        print("Predicted probability of diabetes:", round(prob, 4))
        print(f"Prediction at threshold {threshold}: {int(prob >= threshold)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict diabetes using saved model")
    parser.add_argument("model", help="Path to saved joblib model")
    parser.add_argument("input_csv", nargs="?", help="CSV file with new samples (optional)")
    parser.add_argument("--out", help="Path to save predictions CSV (optional)")
    parser.add_argument("--single", action="store_true", help="Enter a single sample interactively")
    parser.add_argument("--threshold", type=float, default=0.5, help="Probability threshold for positive class (default 0.5)")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print("Model file not found:", model_path)
        sys.exit(1)

    if args.single:
        predict_single(model_path, threshold=args.threshold)
    elif args.input_csv:
        in_csv = Path(args.input_csv)
        if not in_csv.exists():
            print("Input CSV not found:", in_csv)
            sys.exit(1)
        predict_file(model_path, in_csv, args.out, threshold=args.threshold)
    else:
        print("Either provide --single to enter one sample, or provide an input CSV file to predict on.")
        parser.print_help()
