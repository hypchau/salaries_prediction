"""Interface de prédiction : charge un pipeline enregistré, ne ré-entraîne jamais."""

from dataclasses import dataclass

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient

from salaries_prediction.commons.constants import POSITIVE_LABEL
from salaries_prediction.commons.utils import get_logger
from salaries_prediction.job.preprocessing import validate_inference_input
from salaries_prediction.job.tracking import setup_mlflow

logger = get_logger(__name__)


@dataclass
class SalaryPredictor:
    model_name: str = "salaries-classifier"
    alias: str = "staging"
    experiment_name: str = "salaries-prediction"

    def __post_init__(self) -> None:
        setup_mlflow(self.experiment_name)
        uri = f"models:/{self.model_name}@{self.alias}"
        self.pipeline = mlflow.sklearn.load_model(uri)
        mv = MlflowClient().get_model_version_by_alias(self.model_name, self.alias)
        self.model_version = mv.version
        self.run_id = mv.run_id
        logger.info("Modèle chargé : %s version %s (run %s)", uri, mv.version, mv.run_id)

    def predict(self, data: pd.DataFrame | dict | list[dict]) -> list[dict]:
        """Accepte un DataFrame, un dict (1 personne) ou une liste de dicts."""
        if isinstance(data, dict):
            data = [data]
        df = pd.DataFrame(data) if not isinstance(data, pd.DataFrame) else data
        X = validate_inference_input(df)
        labels = self.pipeline.predict(X)
        classes = list(self.pipeline.classes_)
        probas = self.pipeline.predict_proba(X)[:, classes.index(POSITIVE_LABEL)]
        results = [
            {
                "salary": str(label),
                "probability_gt_50k": round(float(p), 4),
                "model_version": self.model_version,
            }
            for label, p in zip(labels, probas, strict=True)
        ]
        logger.info("Prédiction de %d ligne(s) avec la version %s", len(results), self.model_version)
        return results
