"""Service de prédiction minimal.

Lancement :  uv run --group serving uvicorn salaries_prediction.service.api:app --reload
Docs interactives : http://127.0.0.1:8000/docs
"""

import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from salaries_prediction.commons.utils import get_logger
from salaries_prediction.job.predict import SalaryPredictor

logger = get_logger("salaries_prediction.api")
state: dict = {}


class PersonFeatures(BaseModel):
    """Schéma d'entrée : toutes les variables utilisées par le modèle."""

    age: int = Field(ge=17, le=100, examples=[45])
    workclass: str = Field(examples=["private"])
    education_num: int = Field(ge=1, le=16, examples=[14])
    marital_status: str = Field(examples=["married-civ-spouse"])
    occupation: str = Field(examples=["exec-managerial"])
    relationship: str = Field(examples=["husband"])
    race: str = Field(examples=["white"])
    sex: str = Field(examples=["male"])
    capital_gain: int = Field(ge=0, examples=[0])
    capital_loss: int = Field(ge=0, examples=[0])
    hours_per_week: int = Field(ge=1, le=99, examples=[50])
    native_country: str = Field(examples=["united-states"])


class Prediction(BaseModel):
    """Schéma de sortie."""

    salary: Literal["<=50k", ">50k"]
    probability_gt_50k: float
    model_version: str


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Le modèle est chargé UNE fois au démarrage : jamais de ré-entraînement pendant une requête
    state["predictor"] = SalaryPredictor()
    yield
    state.clear()


app = FastAPI(title="Salary prediction", version="0.1.0", lifespan=lifespan)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    logger.info(
        "%s %s -> %s en %.1f ms",
        request.method, request.url.path, response.status_code, (time.perf_counter() - start) * 1000,
    )
    return response


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": "predictor" in state}


@app.get("/model")
def model_info() -> dict:
    p: SalaryPredictor = state["predictor"]
    return {"name": p.model_name, "alias": p.alias, "version": p.model_version, "run_id": p.run_id}


@app.post("/predict", response_model=Prediction)
def predict(person: PersonFeatures) -> Prediction:
    p: SalaryPredictor = state["predictor"]
    text_fields = {k: v.strip().lower() if isinstance(v, str) else v for k, v in person.model_dump().items()}
    try:
        result = p.predict(text_fields)[0]
    except Exception as exc:  # erreur claire côté client
        logger.exception("Échec de prédiction")
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return Prediction(**{**result, "model_version": str(result["model_version"])})
