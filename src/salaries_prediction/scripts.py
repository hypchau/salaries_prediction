"""Pipeline de bout en bout : données -> validation -> split -> entraînement -> MLflow -> registre.

Lancement :  uv run salaries-pipeline
"""

import json
import tempfile
from pathlib import Path

from salaries_prediction.commons.constants import FEATURES, PROJECT_ROOT
from salaries_prediction.commons.utils import file_md5, get_git_commit, get_logger
from salaries_prediction.io.config_loader import load_dataset_catalog
from salaries_prediction.io.data_loader import load_raw_data, resolve_path
from salaries_prediction.io.writer import save_delta, save_parquet
from salaries_prediction.job.evaluation import comparison_table, compute_metrics
from salaries_prediction.job.preprocessing import clean_data, validate_clean_data
from salaries_prediction.job.splitting import split_data
from salaries_prediction.job.tracking import log_run, set_alias_for_run, setup_mlflow
from salaries_prediction.job.training import (
    MODEL_FACTORIES,
    build_model,
    cross_validate_f1,
    train_model,
)

logger = get_logger("salaries_prediction.pipeline")

PREPROCESSING_CHOICES = (
    "'?'->NA; dropna; strip+lower; labels '<=50k'/'>50k'; drop_duplicates avant split; "
    "fnlgt et education écartées; OneHot(handle_unknown=ignore); StandardScaler (logreg)"
)

MODEL_LIMITATIONS = (
    "Entraîné sur le recensement US de 1994 (UCI Adult) : revenus non corrigés de l'inflation, "
    "population non représentative d'aujourd'hui. Utilise des attributs sensibles (sexe, race, "
    "pays d'origine) : risque de biais, à auditer avant tout usage décisionnel. Lignes avec "
    "valeurs inconnues ('?') exclues de l'entraînement."
)


def run_pipeline(catalog_path: Path | None = None) -> dict:
    catalog = load_dataset_catalog(catalog_path) if catalog_path else load_dataset_catalog()
    ds = catalog.datasets.adult
    cfg = catalog.training

    # 1. Ingestion + nettoyage + validation (un échec Pandera arrête tout ici)
    raw = load_raw_data(ds.raw_path)
    cleaned = validate_clean_data(clean_data(raw))
    logger.info("Brut %s -> nettoyé %s", raw.shape, cleaned.shape)

    # 2. Sauvegarde du jeu traité (uniquement s'il est valide) + versionnement Delta
    save_parquet(cleaned, ds.processed_path)
    delta_version = save_delta(cleaned, ds.delta_path)
    logger.info("Table Delta %s en version %s", ds.delta_path, delta_version)

    # 3. Split reproductible
    X_train, X_test, y_train, y_test = split_data(
        cleaned, ds.target_column, ds.test_size, ds.random_seed
    )

    # 4. Sélection du modèle par F1 en validation croisée (train uniquement)
    setup_mlflow(cfg.experiment_name)
    common_tags = {
        "mlflow.source.git.commit": get_git_commit(),
        "dataset_name": ds.name,
        "dataset_version": f"delta-v{delta_version}",
    }
    common_params = {
        "dataset_name": ds.name,
        "dataset_version": f"delta-v{delta_version}",
        "raw_md5": file_md5(resolve_path(ds.raw_path)),
        "random_seed": ds.random_seed,
        "test_size": ds.test_size,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "cv_folds": cfg.cv_folds,
        "features": ",".join(FEATURES),
        "preprocessing": PREPROCESSING_CHOICES,
    }

    cv_results: dict[str, dict] = {}
    for name in MODEL_FACTORIES:
        pipeline = build_model(name, ds.random_seed)
        cv_results[name] = cross_validate_f1(pipeline, X_train, y_train, cfg.cv_folds, ds.random_seed)
        logger.info("%s : F1 CV = %.4f", name, cv_results[name]["cv_f1_mean"])

    winner = max(cv_results, key=lambda n: cv_results[n]["cv_f1_mean"])
    logger.info("Modèle gagnant (F1 CV) : %s", winner)

    # 5. Entraînement final sur tout le train, test utilisé UNE fois, un run MLflow par modèle
    report: dict[str, dict] = {}
    run_ids: dict[str, str] = {}
    for name in MODEL_FACTORIES:
        pipeline = train_model(build_model(name, ds.random_seed), X_train, y_train)
        test_metrics = compute_metrics(y_test, pipeline.predict(X_test), ds.positive_label)
        report[name] = {**cv_results[name], **{f"test_{k}": test_metrics[k] for k in ("accuracy", "precision", "recall", "f1")}}

        with tempfile.TemporaryDirectory() as tmp:
            cm_path = Path(tmp) / "confusion_matrix.json"
            cm_path.write_text(json.dumps({k: test_metrics[k] for k in ("labels", "confusion_matrix")}, indent=2))
            model_params = {f"model__{k}": v for k, v in pipeline.named_steps["model"].get_params().items()}
            run_ids[name] = log_run(
                run_name=name,
                params={**common_params, "model_name": name, **model_params},
                metrics=report[name],
                tags={**common_tags, "model_name": name, "winner": str(name == winner).lower()},
                pipeline=pipeline,
                X_example=X_train,
                artifacts={"evaluation": str(cm_path)},
                registered_model_name=cfg.registered_model_name if name == winner else None,
            )

    # 6. Alias 'staging' sur la version enregistrée du gagnant (pas 'production' avant les tests)
    version = set_alias_for_run(
        cfg.registered_model_name,
        run_ids[winner],
        cfg.model_alias,
        description=f"Gagnant F1 CV ({winner}). Données {ds.name} delta-v{delta_version}, "
        f"commit {common_tags['mlflow.source.git.commit'][:8]}. Limites : {MODEL_LIMITATIONS}",
    )

    # 7. Rapport de comparaison
    table = comparison_table(report)
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)
    (reports_dir / "model_comparison.md").write_text(
        f"# Comparaison des modèles\n\nGagnant (F1 en validation croisée) : **{winner}** "
        f"— version {version} de `{cfg.registered_model_name}`, alias `{cfg.model_alias}`.\n\n"
        f"Données : {ds.name}, delta-v{delta_version}, seed {ds.random_seed}, "
        f"train {len(X_train)} / test {len(X_test)}.\n\n"
        + table.round(4).to_markdown()
        + f"\n\n## Limites du modèle\n\n{MODEL_LIMITATIONS}\n",
        encoding="utf-8",
    )
    print(table.round(4).to_markdown())
    return {"winner": winner, "version": version, "report": report, "run_ids": run_ids}


def main() -> None:
    run_pipeline()


if __name__ == "__main__":
    main()
