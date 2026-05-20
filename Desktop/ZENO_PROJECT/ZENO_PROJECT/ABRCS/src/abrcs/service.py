from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .data import (
    generate_synthetic_dataset,
    load_csv_dataset,
    load_kaggle_construction_dataset,
    blend_kaggle_with_synthetic,
)
from .data import construction_resource_column_map
from .modeling import load_model_artifact, predict_cost, save_model_artifact, train_cost_model
from .optimizer import optimize_resource_plan
from .schemas import OptimizationRequest, ProjectFeatures
from .settings import DEFAULT_MODEL_PATH, ensure_directories


class ContractorOptimizationService:
    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        self.artifact: dict[str, Any] | None = None

    def train(self, frame: pd.DataFrame, target_column: str = "target_cost") -> dict[str, Any]:
        ensure_directories()
        artifact = train_cost_model(frame, target_column=target_column)
        save_model_artifact(artifact, self.model_path)
        self.artifact = artifact
        return artifact

    def train_from_source(
        self,
        csv_path: str | Path | None = None,
        target_column: str = "target_cost",
        dataset_profile: str | None = None,
    ) -> dict[str, Any]:
        if csv_path:
            if dataset_profile == "construction-resource-kaggle-blend":
                frame = blend_kaggle_with_synthetic(csv_path)
            elif dataset_profile == "construction-resource-kaggle":
                frame = load_kaggle_construction_dataset(csv_path, target_column=target_column)
            else:
                column_map = construction_resource_column_map() if dataset_profile == "construction-resource" else None
                frame = load_csv_dataset(csv_path, target_column=target_column, column_map=column_map)
        else:
            frame = generate_synthetic_dataset()
        return self.train(frame, target_column=target_column)

    def load(self) -> dict[str, Any]:
        if self.artifact is not None:
            return self.artifact
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"No trained model found at {self.model_path}. Run 'abrcs train' first."
            )
        self.artifact = load_model_artifact(self.model_path)
        return self.artifact

    def predict(self, payload: ProjectFeatures | dict[str, Any]) -> dict[str, Any]:
        artifact = self.load()
        project = payload.model_dump() if isinstance(payload, ProjectFeatures) else dict(payload)
        predicted_cost = predict_cost(artifact, project)
        return {
            "predicted_cost": round(predicted_cost, 2),
            "model_metrics": artifact.get("metrics"),
        }

    def optimize(self, payload: OptimizationRequest | dict[str, Any]) -> dict[str, Any]:
        artifact = self.load()
        request = payload.model_dump() if isinstance(payload, OptimizationRequest) else dict(payload)
        return optimize_resource_plan(artifact, request)
