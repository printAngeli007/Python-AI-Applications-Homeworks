from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

DATA_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = DATA_DIR / "results"
OUTPUT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET = "consumption"


def evaluate_model(y_true, y_pred, title, filename):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    r2 = r2_score(y_true, y_pred)
    # MAPE is expressed as a percentage. Consumption values in this dataset are non-zero.
    mape = (abs((y_true - y_pred) / y_true).mean()) * 100

    print(f"\n{title}")
    print("-" * len(title))
    print(f"MAE:  {mae:.2f} kWh")
    print(f"RMSE: {rmse:.2f} kWh")
    print(f"R²:   {r2:.4f}")
    print(f"MAPE (percentage error): {mape:.2f}%")

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=y_true, y=y_pred, alpha=0.65, color="seagreen")
    min_value = min(y_true.min(), y_pred.min())
    max_value = max(y_true.max(), y_pred.max())
    plt.plot([min_value, max_value], [min_value, max_value],
             linestyle="--", color="red", label="Ideal prediction")
    plt.xlabel("Actual consumption (kWh)")
    plt.ylabel("Predicted consumption (kWh)")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=150)
    plt.close()


def run_task_1():
    csv_path = DATA_DIR / "energy_usage.csv"
    data = pd.read_csv(csv_path)

    features = ["temperature", "humidity", "hour", "is_weekend"]
    X = data[features]
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    evaluate_model(
        y_test, predictions,
        "Task 1: Linear Regression (basic dataset)",
        "task1_actual_vs_predicted.png"
    )


def run_task_2():
    csv_path = DATA_DIR / "energy_usage_plus.csv"
    data = pd.read_csv(csv_path)

    numeric_features = ["temperature", "humidity", "hour", "is_weekend"]
    categorical_features = ["season", "district_type"]

    X = data[numeric_features + categorical_features]
    y = data[TARGET]

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"),
             categorical_features),
            ("numeric", "passthrough", numeric_features),
        ]
    )

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression()),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    evaluate_model(
        y_test, predictions,
        "Task 2: Linear Regression with OneHotEncoder",
        "task2_actual_vs_predicted.png"
    )


if __name__ == "__main__":
    print("Electricity Consumption Prediction")
    print("Using Linear Regression")
    run_task_1()
    run_task_2()
    print(f"\nCharts saved in: {OUTPUT_DIR}")
