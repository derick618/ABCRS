from abrcs.data import generate_synthetic_dataset
from abrcs.data import normalize_dataset
from abrcs.service import ContractorOptimizationService


def test_training_prediction_and_optimization_round_trip(tmp_path):
    service = ContractorOptimizationService(model_path=tmp_path / "model.joblib")
    frame = generate_synthetic_dataset(samples=120)
    artifact = service.train(frame)

    prediction = service.predict(
        {
            "project_type": "renovation",
            "phase": "framing",
            "project_size_sqft": 1200,
            "estimated_hours": 180,
            "crew_size": 4,
            "equipment_count": 2,
            "material_cost": 22000,
            "labor_cost_rate": 65,
            "days_to_deadline": 30,
            "complexity_score": 6,
            "location_risk": 4,
        }
    )

    optimization = service.optimize(
        {
            "project": {
                "project_type": "renovation",
                "phase": "framing",
                "project_size_sqft": 1200,
                "estimated_hours": 180,
                "crew_size": 4,
                "equipment_count": 2,
                "material_cost": 22000,
                "labor_cost_rate": 65,
                "days_to_deadline": 30,
                "complexity_score": 6,
                "location_risk": 4,
            },
            "constraints": {
                "budget_limit": 50000,
                "deadline_days": 30,
                "crew_min": 2,
                "crew_max": 8,
                "equipment_max": 4,
                "top_k": 3,
            },
        }
    )

    assert artifact["metrics"]["rows"] == 120
    assert prediction["predicted_cost"] > 0
    assert "best_plan" in optimization


def test_construction_resource_alias_columns_are_normalized():
    raw = generate_synthetic_dataset(samples=10).rename(
        columns={
            "project_type": "Project Type",
            "phase": "Project Phase",
            "project_size_sqft": "Area Sqft",
            "estimated_hours": "Labor Hours",
            "crew_size": "Crew Size",
            "equipment_count": "Equipment Count",
            "material_cost": "Material Cost",
            "labor_cost_rate": "Hourly Rate",
            "days_to_deadline": "Deadline Days",
            "complexity_score": "Complexity",
            "location_risk": "Risk Score",
            "target_cost": "Actual Cost",
        }
    )

    normalized = normalize_dataset(raw, target_column="Actual Cost")

    assert list(normalized.columns) == [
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
    assert len(normalized) == 10
