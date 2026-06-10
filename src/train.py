"""Train models for Student Performance Predictor

This script loads the dataset, performs cleaning and exploratory
analysis, trains Linear Regression and Random Forest Regressor,
compares them by MAE and R2, saves comparison plots, and writes the
best model to `models/student_model.pkl`.
"""

import argparse
import os
import pickle
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
# seaborn is optional; fall back to matplotlib if unavailable
try:
    import seaborn as sns
except Exception:
    sns = None

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    return df


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    # Basic cleaning: drop duplicates and fill missing numerics with median
    df = df.copy()
    df = df.drop_duplicates()
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for c in numeric_cols:
        if df[c].isna().any():
            df[c] = df[c].fillna(df[c].median())
    return df


def plot_correlation(df: pd.DataFrame, out_path: str):
    plt.figure(figsize=(8, 6))
    corr = df.corr()
    if sns is not None:
        sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
    else:
        # Fallback to matplotlib heatmap with annotations
        im = plt.imshow(corr, cmap="coolwarm", aspect="auto")
        plt.colorbar(im)
        cols = corr.columns.tolist()
        plt.xticks(range(len(cols)), cols, rotation=45, ha="right")
        plt.yticks(range(len(cols)), cols)
        for (i, j), val in np.ndenumerate(corr.values):
            plt.text(j, i, f"{val:.2f}", ha="center", va="center", color="black")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def train_and_evaluate(X_train, X_test, y_train, y_test):
    results = {}

    models = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42),
    }

    for name, model in models.items():
        pipeline = Pipeline([("scaler", StandardScaler()), ("model", model)])
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        results[name] = {"pipeline": pipeline, "mae": mae, "r2": r2, "preds": preds}

    return results


def plot_actual_vs_predicted(y_true, y_pred, out_path):
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, alpha=0.7)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], "r--")
    plt.xlabel("Actual Final Score")
    plt.ylabel("Predicted Final Score")
    plt.title("Actual vs Predicted")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_model_comparison(results: dict, out_path: str):
    names = list(results.keys())
    maes = [results[n]["mae"] for n in names]
    r2s = [results[n]["r2"] for n in names]

    x = np.arange(len(names))
    width = 0.35

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.bar(x - width / 2, maes, width, label="MAE")
    ax1.set_ylabel("MAE")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names)

    ax2 = ax1.twinx()
    ax2.bar(x + width / 2, r2s, width, color="orange", label="R2")
    ax2.set_ylabel("R2 Score")

    ax1.set_title("Model Performance Comparison")
    fig.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def choose_best_model(results: dict):
    # Primary metric: lower MAE. If tie, higher R2.
    best_name = None
    best_mae = float("inf")
    best_r2 = -float("inf")
    for name, info in results.items():
        mae = info["mae"]
        r2 = info["r2"]
        if mae < best_mae or (np.isclose(mae, best_mae) and r2 > best_r2):
            best_name = name
            best_mae = mae
            best_r2 = r2
    return best_name, results[best_name]


def main(args):
    ensure_dir(os.path.dirname(args.model_output))
    ensure_dir(args.screenshots_dir)

    print("Loading data from:", args.data)
    df = load_data(args.data)

    print("\nDataset info:")
    print(df.info())
    print("\nSummary statistics:")
    print(df.describe())

    df = preprocess(df)

    # Save correlation heatmap
    heatmap_path = os.path.join(args.screenshots_dir, "correlation_heatmap.png")
    plot_correlation(df, heatmap_path)
    print(f"Saved correlation heatmap to {heatmap_path}")

    feature_cols = [c for c in df.columns if c != args.target]
    X = df[feature_cols]
    y = df[args.target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state
    )

    results = train_and_evaluate(X_train, X_test, y_train, y_test)

    # Print performance
    print("\nModel performance:")
    for name, info in results.items():
        print(f"- {name}: MAE={info['mae']:.3f}, R2={info['r2']:.3f}")

    # Plots: comparison and actual vs predicted for best
    comparison_path = os.path.join(args.screenshots_dir, "model_comparison.png")
    plot_model_comparison(results, comparison_path)
    print(f"Saved model comparison chart to {comparison_path}")

    best_name, best_info = choose_best_model(results)
    print(f"\nBest model: {best_name} (MAE={best_info['mae']:.3f}, R2={best_info['r2']:.3f})")

    avp_path = os.path.join(args.screenshots_dir, "actual_vs_predicted.png")
    plot_actual_vs_predicted(y_test, best_info["preds"], avp_path)
    print(f"Saved Actual vs Predicted to {avp_path}")

    # Save model
    with open(args.model_output, "wb") as f:
        pickle.dump(best_info["pipeline"], f)
    print(f"Saved best model pipeline to {args.model_output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train student performance models")
    parser.add_argument(
        "--data",
        default=os.path.join("..", "data", "student_performance.csv"),
        help="Path to CSV dataset",
    )
    parser.add_argument(
        "--target",
        default="Final_Score",
        help="Target column name",
    )
    parser.add_argument(
        "--model-output",
        default=os.path.join("..", "models", "student_model.pkl"),
        help="Output path for the best model",
    )
    parser.add_argument("--screenshots-dir", default=os.path.join("..", "screenshots"))
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)

    args = parser.parse_args()
    main(args)