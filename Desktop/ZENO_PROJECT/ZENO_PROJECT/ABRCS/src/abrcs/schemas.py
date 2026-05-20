from typing import Any

from pydantic import BaseModel, Field


class ProjectFeatures(BaseModel):
    project_type: str = Field(default="renovation")
    phase: str = Field(default="general")
    project_size_sqft: float = Field(gt=0)
    estimated_hours: float = Field(gt=0)
    crew_size: int = Field(gt=0)
    equipment_count: int = Field(ge=0)
    material_cost: float = Field(ge=0)
    labor_cost_rate: float = Field(ge=0)
    days_to_deadline: float = Field(gt=0)
    complexity_score: float = Field(ge=0, le=10)
    location_risk: float = Field(ge=0, le=10)


class TrainingRecord(ProjectFeatures):
    target_cost: float = Field(ge=0)


class OptimizationConstraints(BaseModel):
    budget_limit: float = Field(gt=0)
    deadline_days: float = Field(gt=0)
    crew_min: int = Field(default=1, ge=1)
    crew_max: int = Field(default=10, ge=1)
    equipment_max: int = Field(default=5, ge=0)
    top_k: int = Field(default=5, ge=1, le=20)


class OptimizationRequest(BaseModel):
    project: ProjectFeatures
    constraints: OptimizationConstraints


class PredictionResult(BaseModel):
    predicted_cost: float
    model_metrics: dict[str, Any] | None = None


class OptimizationResult(BaseModel):
    best_plan: dict[str, Any]
    alternatives: list[dict[str, Any]]
