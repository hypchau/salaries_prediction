"""Suivi des expériences et registre de modèles MLflow."""

import os
import warnings

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.pipeline import Pipeline

from salaries_prediction.commons.constants import PROJECT_ROOT

DEFAULT_TRACKING_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"


def setup_mlflow(experiment_name: str) -> str:
    """URI de suivi : variable d'environnement MLFLOW_TRACKING_URI, sinon mlflow.db à la racine."""
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    mlflow.set_tracking_uri(tracking_uri)
    if mlflow.get_experiment_by_name(experiment_name) is None:
        mlflow.create_experiment(
            experiment_name, artifact_location=(PROJECT_ROOT / "mlruns").as_uri()
        )
    mlflow.set_experiment(experiment_name)
    return tracking_uri


def trusted_types(pipeline: Pipeline) -> list[str]:
    """Types non standards détectés par skops dans un pipeline que nous avons nous-mêmes entraîné."""
    import skops.io as sio

    return sio.get_untrusted_types(data=sio.dumps(pipeline))


def log_run(
    run_name: str,
    params: dict,
    metrics: dict[str, float],
    tags: dict[str, str],
    pipeline: Pipeline | None = None,
    X_example: pd.DataFrame | None = None,
    artifacts: dict[str, str] | None = None,
    registered_model_name: str | None = None,
) -> str:
    """Crée un run MLflow complet et retourne son run_id."""
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(tags)
        mlflow.log_params(params)
        mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, int | float)})
        for name, path in (artifacts or {}).items():
            mlflow.log_artifact(path, artifact_path=name)
        if pipeline is not None:
            signature = None
            if X_example is not None:
                with warnings.catch_warnings():  # avertissement "integer columns" sans objet ici
                    warnings.simplefilter("ignore", UserWarning)
                    signature = infer_signature(X_example, pipeline.predict(X_example))
            mlflow.sklearn.log_model(
                pipeline,
                # MLflow >= 3 sérialise avec skops : on déclare les types internes de NOTRE
                # modèle (entraîné ici même, donc source de confiance)
                skops_trusted_types=trusted_types(pipeline),
                name="model",
                signature=signature,
                input_example=X_example.head(3) if X_example is not None else None,
                registered_model_name=registered_model_name,
            )
        return run.info.run_id


def set_alias_for_run(
    registered_model_name: str, run_id: str, alias: str, description: str | None = None
) -> str:
    """Pose un alias (ex. 'staging') sur la version enregistrée issue de run_id."""
    client = MlflowClient()
    versions = client.search_model_versions(f"name='{registered_model_name}' and run_id='{run_id}'")
    if not versions:
        raise ValueError(f"Aucune version de {registered_model_name} pour le run {run_id}")
    version = max(versions, key=lambda v: int(v.version)).version
    client.set_registered_model_alias(registered_model_name, alias, version)
    if description:
        client.update_model_version(registered_model_name, version, description=description)
    return version
