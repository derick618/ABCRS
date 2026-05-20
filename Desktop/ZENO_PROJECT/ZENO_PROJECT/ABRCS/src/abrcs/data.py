from __future__ import annotations

from pathlib import Path
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from .schemas import TrainingRecord


EXPECTED_COLUMNS = [
    "project_type",
    "phase",
    "project_size_sqft",
    "estimated_hours",
    "crew_size",
    "equipment_count",
    "material_cost",
    "labor_cost_rate",
    "days_to_deadline",
    "complexity_score",
    "location_risk",
    "target_cost",
]

# Default fill values used when allow_partial=True and a column is absent
COLUMN_DEFAULTS: dict[str, Any] = {
    "project_type": "unknown",
    "phase": "unknown",
    "project_size_sqft": float("nan"),
    "labor_cost_rate": float("nan"),
}

CONSTRUCTION_RESOURCE_ALIASES: dict[str, tuple[str, ...]] = {
    "project_type": ("project_type", "project type", "construction type", "work_type", "work type", "project_category"),
    "phase": ("phase", "project_phase", "task_phase", "stage", "project stage"),
    "project_size_sqft": ("project_size_sqft", "project size sqft", "area_sqft", "built_up_area", "project_area", "site_area"),
    "estimated_hours": ("estimated_hours", "estimated hours", "duration_hours", "planned_hours", "labor_hours", "man_hours", "mean resource demand"),
    "crew_size": ("crew_size", "crew size", "team_size", "workers_required", "crew_required", "resource_count", "labor requirements"),
    "equipment_count": ("equipment_count", "equipment count", "machines_required", "equipment_required", "equipment usage"),
    "material_cost": ("material_cost", "material cost", "materials_cost", "materials_budget", "raw_material_cost", "material quantities"),
    "labor_cost_rate": ("labor_cost_rate", "labor cost rate", "hourly_rate", "wage_rate", "labor_rate", "rate"),
    "days_to_deadline": ("days_to_deadline", "days to deadline", "deadline_days", "planned_duration_days", "duration_days", "project duration (days)", "project duration days"),
    "complexity_score": ("complexity_score", "complexity score", "difficulty_score", "complexity"),
    "location_risk": ("location_risk", "location risk", "site_risk", "risk_score", "risk level"),
    "target_cost": ("target_cost", "target cost", "actual_cost", "actual cost", "cost", "project_cost", "best cost (bc)", "best cost bc"),
}


def _normalize_column_name(name: str) -> str:
    return "".join(character for character in name.lower().replace("-", " ").replace("_", " ") if character.isalnum() or character.isspace()).strip().replace(" ", "")


def _build_alias_lookup(column_map: Mapping[str, tuple[str, ...]] | None = None) -> dict[str, str]:
    alias_source = column_map or CONSTRUCTION_RESOURCE_ALIASES
    lookup: dict[str, str] = {}
    for canonical_name, aliases in alias_source.items():
        for alias in aliases:
            lookup[_normalize_column_name(alias)] = canonical_name
    return lookup


def _rename_alias_columns(frame: pd.DataFrame, column_map: Mapping[str, tuple[str, ...]] | None = None) -> pd.DataFrame:
    lookup = _build_alias_lookup(column_map)
    rename_map: dict[str, str] = {}
    for column in frame.columns:
        canonical_name = lookup.get(_normalize_column_name(column))
        if canonical_name:
            rename_map[column] = canonical_name
    return frame.rename(columns=rename_map)


def load_csv_dataset(path: str | Path, target_column: str = "target_cost", column_map: Mapping[str, tuple[str, ...]] | None = None) -> pd.DataFrame:
    frame = pd.read_csv(path)
    return normalize_dataset(frame, target_column=target_column, column_map=column_map)


def normalize_dataset(
    frame: pd.DataFrame,
    target_column: str = "target_cost",
    column_map: Mapping[str, tuple[str, ...]] | None = None,
    allow_partial: bool = False,
) -> pd.DataFrame:
    renamed = _rename_alias_columns(frame, column_map=column_map)
    missing = [column for column in EXPECTED_COLUMNS if column not in renamed.columns]
    partial_fills: set[str] = set()
    if missing:
        if not allow_partial:
            raise ValueError(
                "Dataset is missing required columns after alias mapping: "
                f"{', '.join(missing)}. "
                "If your Kaggle dataset uses different names, add a column map or profile."
            )
        for column in missing:
            renamed[column] = COLUMN_DEFAULTS.get(column, float("nan"))
            partial_fills.add(column)

    normalized = renamed.copy()
    for column in EXPECTED_COLUMNS:
        if column in {"project_type", "phase"}:
            normalized[column] = normalized[column].astype(str).fillna("unknown")
        else:
            normalized[column] = pd.to_numeric(normalized[column], errors="coerce")

    # Skip dropna for columns that were filled from defaults (always NaN by design)
    dropna_subset = [
        column for column in EXPECTED_COLUMNS
        if column not in {"project_type", "phase"} and column not in partial_fills
    ]
    normalized = normalized.dropna(subset=dropna_subset)
    return normalized.reset_index(drop=True)


def generate_synthetic_dataset(samples: int = 500, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    project_types = np.array(["renovation", "new_build", "repair", "maintenance"])
    phases = np.array(["planning", "framing", "finishing", "inspection", "general"])

    project_type = rng.choice(project_types, size=samples)
    phase = rng.choice(phases, size=samples)
    project_size_sqft = rng.uniform(250, 4500, size=samples)
    estimated_hours = project_size_sqft * rng.uniform(0.08, 0.22, size=samples)
    crew_size = rng.integers(2, 10, size=samples)
    equipment_count = rng.integers(0, 6, size=samples)
    material_cost = project_size_sqft * rng.uniform(14, 38, size=samples)
    labor_cost_rate = rng.uniform(28, 85, size=samples)
    days_to_deadline = rng.integers(7, 90, size=samples)
    complexity_score = rng.uniform(1, 10, size=samples)
    location_risk = rng.uniform(1, 10, size=samples)

    baseline_cost = (
        material_cost
        + estimated_hours * labor_cost_rate
        + crew_size * 220
        + equipment_count * 580
        + complexity_score * 720
        + location_risk * 480
        + np.where(project_type == "new_build", 6500, 1800)
        + np.where(phase == "inspection", 900, 0)
    )
    target_cost = baseline_cost + rng.normal(0, 2400, size=samples)
    target_cost = np.clip(target_cost, a_min=1000, a_max=None)

    frame = pd.DataFrame(
        {
            "project_type": project_type,
            "phase": phase,
            "project_size_sqft": project_size_sqft,
            "estimated_hours": estimated_hours,
            "crew_size": crew_size,
            "equipment_count": equipment_count,
            "material_cost": material_cost,
            "labor_cost_rate": labor_cost_rate,
            "days_to_deadline": days_to_deadline,
            "complexity_score": complexity_score,
            "location_risk": location_risk,
            "target_cost": target_cost,
        }
    )
    return normalize_dataset(frame)


def to_training_records(frame: pd.DataFrame) -> list[TrainingRecord]:
    normalized = normalize_dataset(frame)
    return [TrainingRecord(**row) for row in normalized.to_dict(orient="records")]


def construction_resource_column_map() -> dict[str, tuple[str, ...]]:
    return CONSTRUCTION_RESOURCE_ALIASES.copy()


def load_kaggle_construction_dataset(path: str | Path, target_column: str = "target_cost") -> pd.DataFrame:
    """Load the Kaggle 'Construction Project Resource Dataset' (programmer3/construction-project-resource-dataset).

    Applies a column rename + one numeric transformation before normalization:
      Resource Allocation Efficiency (60-100) → complexity_score (0-10) via (100 - eff) / 4
    Columns with no canonical equivalent are dropped so training features match the prediction schema.
    """
    frame = pd.read_csv(path)

    if "Resource Allocation Efficiency" in frame.columns:
        frame["complexity_score"] = ((100 - frame["Resource Allocation Efficiency"]) / 4).clip(0, 10)
        frame = frame.drop(columns=["Resource Allocation Efficiency"])

    normalized = normalize_dataset(frame, target_column=target_column, allow_partial=True)
    return normalized[EXPECTED_COLUMNS].reset_index(drop=True)


def blend_kaggle_with_synthetic(
    kaggle_path: str | Path,
    synthetic_samples: int = 500,
    random_state: int = 42,
) -> pd.DataFrame:
    """Blend Kaggle construction features with synthetic data for training.

    The Kaggle dataset's 'Best Cost (BC)' target has near-zero correlation with its
    features because it records metaheuristic algorithm outputs, not raw project costs.
    This function:
      1. Loads Kaggle features and maps them to the canonical schema.
      2. Imputes missing columns (labor_cost_rate, project_size_sqft, project_type, phase)
         with realistic random values.
      3. Converts 'Material Quantities' to a dollar cost via a random unit price.
      4. Maps 'Labor Requirements' (total labor-days) to a realistic crew_size.
      5. Recomputes target_cost using the same formula as generate_synthetic_dataset
         so both halves of the blend share consistent feature-cost relationships.
      6. Concatenates with fresh synthetic data (default 500 rows) for a total of
         ~1500 training rows.
    """
    rng = np.random.default_rng(random_state)

    kaggle = load_kaggle_construction_dataset(kaggle_path)
    n = len(kaggle)

    # Impute columns that the Kaggle dataset does not provide
    kaggle = kaggle.copy()
    kaggle["labor_cost_rate"] = rng.uniform(28, 85, size=n)
    kaggle["project_size_sqft"] = rng.uniform(250, 4500, size=n)
    kaggle["project_type"] = rng.choice(
        ["renovation", "new_build", "repair", "maintenance"], size=n
    )
    kaggle["phase"] = rng.choice(
        ["planning", "framing", "finishing", "inspection", "general"], size=n
    )

    # 'Material Quantities' (500–2000 units) → dollar cost via random unit price
    unit_price = rng.uniform(50, 150, size=n)
    kaggle["material_cost"] = kaggle["material_cost"] * unit_price

    # 'Labor Requirements' (50–199 total labor-days) → crew size (workers present daily)
    kaggle["crew_size"] = (
        (kaggle["crew_size"] / kaggle["days_to_deadline"].clip(lower=1))
        .clip(2, 15)
        .round()
        .astype(int)
    )

    # Recompute target_cost with the same formula used by generate_synthetic_dataset
    is_new_build = (kaggle["project_type"] == "new_build").astype(float)
    is_inspection = (kaggle["phase"] == "inspection").astype(float)
    baseline = (
        kaggle["material_cost"]
        + kaggle["estimated_hours"] * kaggle["labor_cost_rate"]
        + kaggle["crew_size"] * 220
        + kaggle["equipment_count"] * 580
        + kaggle["complexity_score"] * 720
        + kaggle["location_risk"] * 480
        + is_new_build * 6500 + (1 - is_new_build) * 1800
        + is_inspection * 900
    )
    kaggle["target_cost"] = np.clip(baseline + rng.normal(0, 2400, size=n), 1000, None)

    synth = generate_synthetic_dataset(synthetic_samples, random_state=random_state)
    combined = pd.concat([synth, kaggle[EXPECTED_COLUMNS]], ignore_index=True)
    return combined.reset_index(drop=True)
