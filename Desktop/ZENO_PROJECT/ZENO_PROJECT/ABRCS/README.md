# ABRCS

AI-based resource optimization and cost prediction for small-scale contractors.

This project is set up as a Python package with three core entrypoints:

- train a cost model from a Kaggle CSV or synthetic fallback data
- predict project cost from a single project record
- optimize crew and equipment allocation against budget and deadline constraints

## Construction Resource Dataset

The project now supports the Kaggle-style construction project resource dataset through an alias-based loader. The preferred workflow is to point the trainer at your CSV and use the `construction-resource` profile.

### Canonical columns

The internal model still trains on these canonical fields:

- `project_type`
- `phase`
- `project_size_sqft`
- `estimated_hours`
- `crew_size`
- `equipment_count`
- `material_cost`
- `labor_cost_rate`
- `days_to_deadline`
- `complexity_score`
- `location_risk`
- `target_cost`

### Common Kaggle aliases

The loader can map columns such as `Project Type`, `Project Phase`, `Area Sqft`, `Labor Hours`, `Crew Size`, `Material Cost`, `Hourly Rate`, `Deadline Days`, `Complexity`, `Risk Score`, and `Actual Cost` into the canonical schema.

## Install

```bash
pip install -e .
```

## Train with a Kaggle dataset

Put your CSV in a local path, then run:

```bash
abrcs train --data path/to/construction_project_resource.csv --dataset-profile construction-resource --target-column target_cost
```

If your Kaggle file uses a different target name such as `Actual Cost` or `Project Cost`, keep `--dataset-profile construction-resource` and change `--target-column` to match that column name.

If you do not have data ready yet, omit `--data` and the project will train on a synthetic fallback dataset so you can validate the pipeline.

## Predict a single project

```bash
abrcs predict --input-json '{"project_type":"renovation","phase":"framing","project_size_sqft":1200,"estimated_hours":180,"crew_size":4,"equipment_count":2,"material_cost":22000,"labor_cost_rate":65,"days_to_deadline":30,"complexity_score":6,"location_risk":4}'
```

## Optimize resources

```bash
abrcs optimize --input-json '{"project":{"project_type":"renovation","phase":"framing","project_size_sqft":1200,"estimated_hours":180,"crew_size":4,"equipment_count":2,"material_cost":22000,"labor_cost_rate":65,"days_to_deadline":30,"complexity_score":6,"location_risk":4},"constraints":{"budget_limit":50000,"deadline_days":30,"crew_min":2,"crew_max":8,"equipment_max":4,"top_k":5}}'
```

## Run the API

```bash
abrcs serve --host 0.0.0.0 --port 8000
```

Then open `/docs` for the FastAPI interactive API docs.

## Next steps

- Add a Kaggle-specific ingestion script for the exact dataset you choose
- Add a dashboard once the target market and columns are finalized
- Replace the heuristic optimizer with a data-driven scheduling or linear programming layer if you have enough historical data
