from __future__ import annotations

from itertools import product
from typing import Any

from .modeling import predict_cost


def estimate_completion_days(project: dict[str, Any], crew_size: int, equipment_count: int) -> float:
    estimated_hours = float(project["estimated_hours"])
    complexity_score = float(project["complexity_score"])
    location_risk = float(project["location_risk"])

    productivity = crew_size * (6.0 + equipment_count * 0.55)
    adjustment = 1.0 + (complexity_score / 25.0) + (location_risk / 30.0)
    return max(1.0, (estimated_hours * adjustment) / max(productivity, 1.0))


def optimize_resource_plan(artifact: dict[str, Any], request: dict[str, Any]) -> dict[str, Any]:
    project = dict(request["project"])
    constraints = dict(request["constraints"])

    crew_min = int(constraints["crew_min"])
    crew_max = int(constraints["crew_max"])
    equipment_max = int(constraints["equipment_max"])
    budget_limit = float(constraints["budget_limit"])
    deadline_days = float(constraints["deadline_days"])
    top_k = int(constraints["top_k"])

    candidates: list[dict[str, Any]] = []
    for crew_size, equipment_count in product(range(crew_min, crew_max + 1), range(0, equipment_max + 1)):
        candidate = dict(project)
        candidate["crew_size"] = crew_size
        candidate["equipment_count"] = equipment_count

        predicted_cost = predict_cost(artifact, candidate)
        completion_days = estimate_completion_days(candidate, crew_size, equipment_count)
        budget_gap = max(0.0, predicted_cost - budget_limit)
        deadline_gap = max(0.0, completion_days - deadline_days)
        score = predicted_cost + (budget_gap * 4.0) + (deadline_gap * 5000.0)

        candidates.append(
            {
                "crew_size": crew_size,
                "equipment_count": equipment_count,
                "predicted_cost": round(predicted_cost, 2),
                "completion_days": round(completion_days, 2),
                "within_budget": predicted_cost <= budget_limit,
                "within_deadline": completion_days <= deadline_days,
                "score": round(score, 2),
            }
        )

    ordered = sorted(
        candidates,
        key=lambda item: (
            not (item["within_budget"] and item["within_deadline"]),
            item["score"],
        ),
    )
    best_plan = ordered[0]
    return {
        "best_plan": best_plan,
        "alternatives": ordered[1:top_k],
    }
