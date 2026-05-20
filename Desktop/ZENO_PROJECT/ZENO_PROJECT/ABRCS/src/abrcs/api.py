from fastapi import FastAPI, HTTPException

from .schemas import OptimizationRequest, PredictionResult, ProjectFeatures
from .service import ContractorOptimizationService


app = FastAPI(title="ABRCS", version="0.1.0")
service = ContractorOptimizationService()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict/cost", response_model=PredictionResult)
def predict_cost(request: ProjectFeatures) -> dict:
    try:
        return service.predict(request)
    except FileNotFoundError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.post("/optimize/resource-plan")
def optimize_resource_plan(request: OptimizationRequest) -> dict:
    try:
        return service.optimize(request)
    except FileNotFoundError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
