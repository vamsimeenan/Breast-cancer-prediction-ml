"""Train and compare ML models for breast cancer prediction."""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR, REPORTS_DIR = ROOT / "models", ROOT / "reports"
RANDOM_STATE = 42


def load_data():
    data = load_breast_cancer(as_frame=True)
    return data.data, data.target, list(data.target_names)


def build_models():
    return {
        "Logistic Regression": Pipeline([("scaler", StandardScaler()),
                                         ("clf", LogisticRegression(max_iter=5000))]),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }


def main():
    X, y, class_names = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    # 1. Compare models with 5-fold cross-validation
    results = {}
    for name, model in build_models().items():
        scores = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc")
        results[name] = scores.mean()
        print(f"{name:22s} CV ROC-AUC: {scores.mean():.4f} (+/- {scores.std():.4f})")
    best_name = max(results, key=results.get)
    print(f"\nBest baseline: {best_name}")

    # 2. Hyperparameter tuning on the Random Forest
    grid = GridSearchCV(
        RandomForestClassifier(random_state=RANDOM_STATE),
        {"n_estimators": [200, 400], "max_depth": [None, 6, 10], "min_samples_leaf": [1, 2]},
        cv=5, scoring="roc_auc", n_jobs=-1)
    grid.fit(X_train, y_train)
    model = grid.best_estimator_
    print("Tuned Random Forest params:", grid.best_params_)

    # 3. Evaluate on held-out test set
    pred, proba = model.predict(X_test), model.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, proba),
        "best_params": grid.best_params_,
        "cv_roc_auc_baselines": results,
    }
    print("\n", classification_report(y_test, pred, target_names=class_names))

    REPORTS_DIR.mkdir(exist_ok=True); MODELS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # 4. Plots
    ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=class_names, cmap="Blues")
    plt.title("Confusion Matrix"); plt.tight_layout()
    plt.savefig(REPORTS_DIR / "confusion_matrix.png", dpi=150); plt.close()

    imp = pd.Series(model.feature_importances_, index=X.columns).nlargest(10)[::-1]
    imp.plot(kind="barh", figsize=(7, 5), color="#2a6fdb")
    plt.title("Top 10 Feature Importances"); plt.tight_layout()
    plt.savefig(REPORTS_DIR / "feature_importance.png", dpi=150); plt.close()

    # 5. Save model
    joblib.dump({"model": model, "features": list(X.columns), "classes": class_names},
                MODELS_DIR / "model.joblib")
    print(f"Saved model to {MODELS_DIR / 'model.joblib'}")


if __name__ == "__main__":
    main()
