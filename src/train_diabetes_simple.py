#!/usr/bin/env python3
"""
train_diabetes_simple.py

Lightweight training pipeline for the Pima Indians Diabetes dataset.
Trains and compares SVM, Decision Tree, Random Forest.

Usage:
    python src/train_diabetes_simple.py data/diabetes.csv [--balanced] [--fast]

This patched version uses absolute paths anchored to the project root (the parent of src/),
so models/ and outputs/ are always created in the project root regardless of current CWD.
"""
import sys
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report
)
import joblib
import matplotlib.pyplot as plt

# -------------------------
# Base Configuration (safe defaults)
# -------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
DEFAULT_CV_FOLDS = 5
DEFAULT_RF_ESTIMATORS = 50
RF_N_JOBS = 1
DT_MAX_DEPTH = 5
SVM_USE_PROB = True
# -------------------------

# Anchor project root (parent of the folder that contains this script)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def ensure_dirs():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def load_data(csv_path: str) -> pd.DataFrame:
    # Allow absolute path or path relative to project root
    p = Path(csv_path)
    if not p.is_absolute():
        p = PROJECT_ROOT / csv_path
    if not p.exists():
        # If still missing, try common fallback: DATA_DIR / csv_path
        alt = DATA_DIR / Path(csv_path).name
        if alt.exists():
            p = alt
    if not p.exists():
        raise FileNotFoundError(f"CSV file not found at {csv_path} (tried {p})")
    df = pd.read_csv(p)
    print(f"Loaded dataset from: {p} with shape: {df.shape}")
    return df


def preprocess(df: pd.DataFrame):
    df = df.copy()
    zero_as_missing = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    for col in zero_as_missing:
        if col in df.columns:
            df[col] = df[col].replace(0, np.nan)

    if "Outcome" not in df.columns:
        raise ValueError("CSV must contain 'Outcome' column (0/1 labels).")
    X_raw = df.drop(columns=["Outcome"])
    y = df["Outcome"].astype(int)

    imputer = SimpleImputer(strategy="median")
    X_imputed = pd.DataFrame(imputer.fit_transform(X_raw), columns=X_raw.columns)

    return X_imputed, y, imputer


def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_score = None
    if hasattr(model, "predict_proba"):
        try:
            y_score = model.predict_proba(X_test)[:, 1]
        except Exception:
            y_score = None
    elif hasattr(model, "decision_function"):
        try:
            y_score = model.decision_function(X_test)
        except Exception:
            y_score = None

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc = roc_auc_score(y_test, y_score) if y_score is not None else float("nan")

    print(f"\n=== {name} Results ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1 score : {f1:.4f}")
    print(f"ROC AUC  : {roc:.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))
    return {"name": name, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "roc_auc": roc}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv", help="Path to diabetes CSV (with Outcome column). Can be absolute or relative to project root.")
    p.add_argument("--balanced", action="store_true", help="Train tree models with class_weight='balanced'")
    p.add_argument("--fast", action="store_true", help="Use faster settings (fewer trees, fewer CV folds)")
    args = p.parse_args()

    csv_path = args.csv
    use_balanced = args.balanced
    fast_mode = args.fast

    cv_folds = 3 if fast_mode else DEFAULT_CV_FOLDS
    rf_estimators = 20 if fast_mode else DEFAULT_RF_ESTIMATORS

    ensure_dirs()
    df = load_data(csv_path)
    X, y, imputer = preprocess(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print("Train/Test shapes:", X_train.shape, X_test.shape)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    results = []

    # SVM
    print("\nTraining SVM (may be slower than trees)...")
    svm = SVC(C=1.0, kernel="rbf", gamma="scale", probability=SVM_USE_PROB, random_state=RANDOM_STATE)
    svm.fit(X_train_scaled, y_train)
    try:
        cv_acc = cross_val_score(svm, scaler.transform(X), y, cv=cv_folds, scoring="accuracy").mean()
        print(f"SVM {cv_folds}-fold CV accuracy: {cv_acc:.4f}")
    except Exception as e:
        print("SVM cross-val failed:", e)
        cv_acc = float("nan")
    res = evaluate_model("SVM", svm, X_test_scaled, y_test)
    res["cv_acc"] = cv_acc
    results.append(res)

    # Decision Tree
    print("\nTraining Decision Tree...")
    dt_kwargs = {"max_depth": DT_MAX_DEPTH, "random_state": RANDOM_STATE}
    if use_balanced:
        dt_kwargs["class_weight"] = "balanced"
    dt = DecisionTreeClassifier(**dt_kwargs)
    dt.fit(X_train, y_train)
    try:
        cv_acc = cross_val_score(dt, X, y, cv=cv_folds, scoring="accuracy").mean()
        print(f"Decision Tree {cv_folds}-fold CV accuracy: {cv_acc:.4f}")
    except Exception as e:
        print("Decision Tree cross-val failed:", e)
        cv_acc = float("nan")
    res = evaluate_model("Decision Tree", dt, X_test, y_test)
    res["cv_acc"] = cv_acc
    results.append(res)

    # Random Forest
    print("\nTraining Random Forest...")
    rf_kwargs = {"n_estimators": rf_estimators, "max_depth": DT_MAX_DEPTH + 2, "random_state": RANDOM_STATE, "n_jobs": RF_N_JOBS}
    if use_balanced:
        rf_kwargs["class_weight"] = "balanced"
    rf = RandomForestClassifier(**rf_kwargs)
    rf.fit(X_train, y_train)
    try:
        cv_acc = cross_val_score(rf, X, y, cv=cv_folds, scoring="accuracy").mean()
        print(f"Random Forest {cv_folds}-fold CV accuracy: {cv_acc:.4f}")
    except Exception as e:
        print("Random Forest cross-val failed:", e)
        cv_acc = float("nan")
    res = evaluate_model("Random Forest", rf, X_test, y_test)
    res["cv_acc"] = cv_acc
    results.append(res)

    # Feature importances
    try:
        feat_names = X.columns.tolist()
        rf_importances = rf.feature_importances_
        fi_df = pd.DataFrame({"feature": feat_names, "rf_importance": rf_importances})
        fi_df = fi_df.sort_values(by="rf_importance", ascending=False).reset_index(drop=True)
        print("\nTop features by Random Forest importance:")
        print(fi_df)
        plt.figure(figsize=(8, 4))
        plt.bar(fi_df["feature"], fi_df["rf_importance"])
        plt.xticks(rotation=45, ha="right")
        plt.title("Random Forest Feature Importances")
        plt.tight_layout()
        out_plot = OUTPUTS_DIR / "feature_importances_rf.png"
        plt.savefig(out_plot)
        plt.close()
        print(f"Saved feature importances plot to {out_plot}")
    except Exception as e:
        print("Could not compute/save feature importances:", e)

    # Save best model
    best = max(results, key=lambda r: r["accuracy"])
    best_name = best["name"]
    print(f"\nBest model on test set: {best_name} (accuracy={best['accuracy']:.4f})")

    model_lookup = {"SVM": svm, "Decision Tree": dt, "Random Forest": rf}
    model_to_save = model_lookup[best_name]

    save_path = MODELS_DIR / f"best_model_{best_name.replace(' ', '_')}.joblib"
    save_dict = {"model": model_to_save, "imputer": imputer, "feature_names": X.columns.tolist()}
    if best_name == "SVM":
        save_dict["scaler"] = scaler

    joblib.dump(save_dict, save_path)
    print(f"Saved best model to {save_path}")

    print("\nSummary of models (test accuracy):")
    for r in results:
        print(f"- {r['name']}: acc={r['accuracy']:.4f}, f1={r['f1']:.4f}, roc_auc={r['roc_auc']:.4f}")


if __name__ == "__main__":
    main()
