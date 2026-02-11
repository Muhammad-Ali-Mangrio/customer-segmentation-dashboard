# train_and_evaluate.py
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
import joblib


def train_pipeline(csv_path):
    # ---- Load dataset ----
    df = pd.read_csv(csv_path)
    print("Dataset shape:", df.shape)

    # ---- Features and Target ----
    if "promotion_zone" not in df.columns:
        raise ValueError("Dataset must have a 'promotion_zone' column")

    X = df.drop(columns=["promotion_zone"], errors="ignore")
    y = df["promotion_zone"]

    # ---- Encode only if target is string ----
    if y.dtype == "object" or y.dtype == "string":
        le = LabelEncoder()
        y = le.fit_transform(y)
        target_names = le.classes_
    else:
        target_names = [str(c) for c in sorted(y.unique())]

    # ---- Train/Test Split ----
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ---- Models ----
    models = {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000))
        ]),
        "DecisionTree": DecisionTreeClassifier(random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
        "GradientBoosting": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(random_state=42))
        ])
    }

    results = {}

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average="weighted")
        print(f"{name} Accuracy: {acc:.3f}, F1: {f1:.3f}")
        print(classification_report(y_test, preds, target_names=target_names))

        results[name] = {"accuracy": acc, "f1": f1}

        # Save model
        joblib.dump(model, f"model_{name}.pkl")

    # ---- Best Model ----
    best_model_name = max(results, key=lambda k: results[k]["f1"])
    print(f"\nBest Model: {best_model_name}")
    best_model = joblib.load(f"model_{best_model_name}.pkl")

    # ---- Predictions on full dataset ----
    df["promotion_zone_pred"] = best_model.predict(X)
    df.to_csv("customers_with_predictions.csv", index=False)

    return df, results


if __name__ == "__main__":
    df_out, summary = train_pipeline("synthetic_customers.csv")
    print("\nSaved customers_with_predictions.csv")
    print("Summary:", summary)
