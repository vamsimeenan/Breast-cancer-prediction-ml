"""Predict on a sample from the dataset (demo) or on a CSV file of features.

Usage:
    python src/predict.py                 # demo with one built-in sample
    python src/predict.py --csv data.csv  # CSV with the 30 feature columns
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.datasets import load_breast_cancer

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model.joblib"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", help="CSV file containing the feature columns")
    args = parser.parse_args()

    bundle = joblib.load(MODEL_PATH)
    model, features, classes = bundle["model"], bundle["features"], bundle["classes"]

    X = pd.read_csv(args.csv)[features] if args.csv else load_breast_cancer(as_frame=True).data.iloc[[0]]
    for pred, p in zip(model.predict(X), model.predict_proba(X).max(axis=1)):
        print(f"Prediction: {classes[pred]} (confidence {p:.1%})")


if __name__ == "__main__":
    main()
