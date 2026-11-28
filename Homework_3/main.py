from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

DATA_DIR = Path(__file__).resolve().parent
RESULTS_DIR = DATA_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

NUMERIC_CSV = DATA_DIR / "internship_candidates_final_numeric.csv"
CEFR_CSV = DATA_DIR / "internship_candidates_cefr_final.csv"

NUMERIC_FEATURES = [
    "Experience", "Grade", "EnglishLevel", "Age", "EntryTestScore"
]
CONTINUOUS_FEATURES = [
    "Experience", "Grade", "Age", "EntryTestScore"
]
TARGET = "Accepted"
CEFR_ORDER = [
    "Elementary", "Pre-Intermediate", "Intermediate",
    "Upper-Intermediate", "Advanced"
]


def print_metrics(title, y_true, y_pred):
    print(f"\n{title}")
    print("-" * len(title))
    print(f"Accuracy:  {accuracy_score(y_true, y_pred):.3f}")
    print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.3f}")
    print(f"Recall:    {recall_score(y_true, y_pred, zero_division=0):.3f}")
    print(f"F1-score:  {f1_score(y_true, y_pred, zero_division=0):.3f}")
    print("\nClassification report:")
    print(classification_report(y_true, y_pred, zero_division=0))


def run_numeric_task():
    data = pd.read_csv(NUMERIC_CSV)
    X = data[NUMERIC_FEATURES]
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = Pipeline(steps=[
        ("scaler", StandardScaler()),
        ("logistic_regression", LogisticRegression(max_iter=1000, random_state=42))
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print_metrics("Task 1: Logistic Regression (numeric English level)",
                  y_test, predictions)
    return model, data


def run_cefr_task():
    data = pd.read_csv(CEFR_CSV)
    numeric_features = ["Experience", "Grade", "Age", "EntryTestScore"]
    categorical_features = ["EnglishLevel"]
    X = data[numeric_features + categorical_features]
    y = data[TARGET]

    preprocessing = ColumnTransformer(transformers=[
        ("numeric", StandardScaler(), numeric_features),
        ("english_level", OneHotEncoder(
            categories=[CEFR_ORDER], handle_unknown="ignore"
        ), categorical_features)
    ])

    model = Pipeline(steps=[
        ("preprocessing", preprocessing),
        ("logistic_regression", LogisticRegression(max_iter=1000, random_state=42))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print_metrics("Task 2: Logistic Regression (CEFR English levels + OneHotEncoder)",
                  y_test, predictions)
    return model, data


def plot_probability(model, data):
    # Plot acceptance probability by English level and entry test score.
    score_min = int(data["EntryTestScore"].min())
    score_max = int(data["EntryTestScore"].max())
    score_values = np.linspace(score_min, score_max, 120)
    levels = CEFR_ORDER

    fixed = {
        "Experience": float(data["Experience"].median()),
        "Grade": float(data["Grade"].median()),
        "Age": float(data["Age"].median()),
    }

    grid_rows = []
    for level in levels:
        for score in score_values:
            grid_rows.append({
                **fixed,
                "EntryTestScore": float(score),
                "EnglishLevel": level,
            })
    grid = pd.DataFrame(grid_rows)
    probabilities = model.predict_proba(grid)[:, 1]
    z = probabilities.reshape(len(levels), len(score_values))

    plt.figure(figsize=(10, 6))
    contour = plt.contourf(score_values, np.arange(len(levels)), z,
                           levels=np.linspace(0, 1, 11), cmap="RdYlGn")
    plt.colorbar(contour, label="Probability of acceptance")
    plt.yticks(np.arange(len(levels)), levels)
    plt.xlabel("Entry test score")
    plt.ylabel("English level (CEFR)")
    plt.title("Probability of Internship Acceptance")
    plt.tight_layout()
    output = RESULTS_DIR / "acceptance_probability.png"
    plt.savefig(output, dpi=160)
    plt.close()
    print(f"\nProbability chart saved to: {output}")


if __name__ == "__main__":
    print("SoftServe Internship Acceptance Prediction")
    numeric_model, numeric_data = run_numeric_task()
    cefr_model, cefr_data = run_cefr_task()
    plot_probability(cefr_model, cefr_data)
    print("\nDone.")
