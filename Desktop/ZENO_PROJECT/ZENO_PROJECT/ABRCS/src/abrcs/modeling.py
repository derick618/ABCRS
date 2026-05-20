from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from joblib import dump, load
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET_COLUMN = "target_cost"
DEFAULT_RANDOM_STATE = 42


def build_pipeline(feature_frame: pd.DataFrame) -> Pipeline:
    categorical_columns = feature_frame.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    numeric_columns = [column for column in feature_frame.columns if column not in categorical_columns]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    transformer = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ]
    )

    return Pipeline(
        steps=[
            ("transformer", transformer),
            ("regressor", RandomForestRegressor(n_estimators=300, random_state=DEFAULT_RANDOM_STATE)),
        ]
    )


def train_cost_model(frame: pd.DataFrame, target_column: str = TARGET_COLUMN) -> dict[str, Any]:
    if target_column not in frame.columns:
        raise ValueError(f"Training frame must include '{target_column}'")

    feature_frame = frame.drop(columns=[target_column])
    target = frame[target_column]
    train_x, test_x, train_y, test_y = train_test_split(
        feature_frame,
        target,
        test_size=0.2,
        random_state=DEFAULT_RANDOM_STATE,
    )

    pipeline = build_pipeline(train_x)
    pipeline.fit(train_x, train_y)

    predictions = pipeline.predict(test_x)
    metrics = {
        "mae": float(mean_absolute_error(test_y, predictions)),
        "r2": float(r2_score(test_y, predictions)),
        "rows": int(len(frame)),
    }

    return {
        "pipeline": pipeline,
        "feature_columns": feature_frame.columns.tolist(),
        "target_column": target_column,
        "metrics": metrics,
    }


def save_model_artifact(artifact: dict[str, Any], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    dump(artifact, destination)
    return destination


def load_model_artifact(path: str | Path) -> dict[str, Any]:
    return load(Path(path))


def predict_cost(artifact: dict[str, Any], project: dict[str, Any]) -> float:
    pipeline: Pipeline = artifact["pipeline"]
    feature_columns = artifact["feature_columns"]
    project_frame = pd.DataFrame([project]).reindex(columns=feature_columns)
    prediction = pipeline.predict(project_frame)[0]
    return float(prediction)
