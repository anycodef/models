#!/usr/bin/env python3
"""Train multiple regression models and generate evaluation report."""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train multiple regression models on patient satisfaction data."
    )
    parser.add_argument(
        "--csv",
        required=True,
        help="Path to the CSV dataset."
    )
    parser.add_argument(
        "--target",
        required=True,
        help="Name of the target column to predict."
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Proportion of the dataset to include in the test split."
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random state for reproducibility."
    )
    return parser.parse_args()


def load_and_engineer_features(csv_path: Path, target: str) -> Tuple[pd.DataFrame, pd.Series]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at {csv_path}")

    date_cols = ["arrival_date", "departure_date"]
    data = pd.read_csv(csv_path, parse_dates=date_cols)

    if target not in data.columns:
        raise ValueError(f"Target column '{target}' not found in dataset.")

    data["stay_length"] = (data["departure_date"] - data["arrival_date"]).dt.days
    data["arrival_month"] = data["arrival_date"].dt.month
    data["arrival_weekday"] = data["arrival_date"].dt.weekday
    data["is_weekend_arrival"] = data["arrival_weekday"].isin([5, 6]).astype(int)

    drop_cols = {"patient_id", "name", "arrival_date", "departure_date"}
    # Avoid dropping the target column in case it overlaps with drop_cols.
    drop_cols.discard(target)
    existing_drop_cols = [col for col in drop_cols if col in data.columns]
    data = data.drop(columns=existing_drop_cols)

    if data["stay_length"].isnull().any():
        raise ValueError("Derived 'stay_length' contains missing values.")

    data = pd.get_dummies(data, columns=["service"], drop_first=False)

    y = data[target]
    X = data.drop(columns=[target])
    return X, y


def mean_absolute_percentage_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    non_zero_mask = y_true != 0
    if not np.any(non_zero_mask):
        return np.nan

    return np.mean(
        np.abs((y_true[non_zero_mask] - y_pred[non_zero_mask]) / y_true[non_zero_mask])
    ) * 100.0


def build_models(random_state: int) -> Dict[str, Pipeline]:
    models: Dict[str, Pipeline] = {
        "linear_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression())
        ]),
        "elastic_net": Pipeline([
            ("scaler", StandardScaler()),
            ("model", ElasticNet(random_state=random_state))
        ]),
        "random_forest": Pipeline([
            ("model", RandomForestRegressor(random_state=random_state))
        ]),
        "svr": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVR())
        ]),
        "knn": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsRegressor())
        ]),
    }
    return models


def evaluate_models(
    models: Dict[str, Pipeline],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    models_dir: Path
) -> List[Dict[str, float]]:
    models_dir.mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, float]] = []

    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        mae = float(mean_absolute_error(y_test, predictions))
        mse = float(mean_squared_error(y_test, predictions))
        rmse = float(np.sqrt(mse))
        r2 = float(r2_score(y_test, predictions))
        mape = float(mean_absolute_percentage_error(y_test, predictions))

        results.append(
            {
                "model": name,
                "MAE": mae,
                "MSE": mse,
                "RMSE": rmse,
                "R2": r2,
                "MAPE": mape,
            }
        )

        model_path = models_dir / f"{name}.joblib"
        joblib.dump(pipeline, model_path)

    return results


def format_markdown_table(rows: List[Dict[str, float]], metric_keys: List[str]) -> str:
    header_cells = ["Model"] + metric_keys
    header_line = "| " + " | ".join(header_cells) + " |"
    separator_line = "| " + " | ".join(["---"] * len(header_cells)) + " |"

    body_lines = []
    for row in rows:
        formatted_metrics = []
        for key in metric_keys:
            value = row.get(key)
            if value is None or (isinstance(value, float) and np.isnan(value)):
                formatted_metrics.append("N/A")
            else:
                formatted_metrics.append(f"{value:.4f}")
        line = "| " + " | ".join([row["model"]] + formatted_metrics) + " |"
        body_lines.append(line)

    return "\n".join([header_line, separator_line, *body_lines])


def select_best_model(rows: List[Dict[str, float]]) -> Dict[str, float]:
    return sorted(rows, key=lambda r: (r["MAE"], -r["R2"]))[0]


def save_evaluation_report(
    rows: List[Dict[str, float]],
    best_model: Dict[str, float],
    output_path: Path
) -> None:
    metric_keys = ["MAE", "MSE", "RMSE", "R2", "MAPE"]
    table_markdown = format_markdown_table(rows, metric_keys)

    report_lines = [
        "# Evaluación de Modelos",
        "",
        table_markdown,
        "",
        "## Mejor Modelo",
        "",
        (
            f"- **Nombre:** {best_model['model']}\n"
            f"- **MAE:** {best_model['MAE']:.4f}\n"
            f"- **R²:** {best_model['R2']:.4f}\n"
            "- Seleccionado usando el criterio: menor MAE y, en caso de empate, mayor R²."
        ),
        "",
        "## Métricas sin procesar",
        "",
        "```json",
        json.dumps(rows, indent=2),
        "```",
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(report_lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    csv_path = Path(args.csv)
    results_dir = Path("results")
    models_dir = results_dir / "models"
    evaluation_path = results_dir / "evaluation.md"

    X, y = load_and_engineer_features(csv_path, args.target)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state
    )

    models = build_models(args.random_state)
    evaluation_rows = evaluate_models(models, X_train, X_test, y_train, y_test, models_dir)
    best_model = select_best_model(evaluation_rows)

    save_evaluation_report(evaluation_rows, best_model, evaluation_path)
    print(f"Saved evaluation report to {evaluation_path}")
    print(f"Best model: {best_model['model']} (MAE={best_model['MAE']:.4f}, R²={best_model['R2']:.4f})")


if __name__ == "__main__":
    main()
