"""Construction et entraînement des pipelines (prétraitement + modèle)."""

from collections.abc import Callable

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from salaries_prediction.commons.constants import (
    CATEGORICAL_FEATURES,
    DEFAULT_RANDOM_SEED,
    NUMERIC_FEATURES,
    POSITIVE_LABEL,
)


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """One-hot sur les catégorielles, standardisation (optionnelle) des numériques.
    Les colonnes non listées (fnlgt, education) sont abandonnées."""
    numeric = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        transformers=[
            ("num", numeric, NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def _logistic_regression(seed: int) -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            ("model", LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced", random_state=seed)),
        ]
    )


def _random_forest(seed: int) -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=200, min_samples_leaf=2, class_weight="balanced",
                    n_jobs=-1, random_state=seed,
                ),
            ),
        ]
    )


def _gradient_boosting(seed: int) -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            (
                "model",
                HistGradientBoostingClassifier(
                    learning_rate=0.1, max_iter=300, class_weight="balanced", random_state=seed
                ),
            ),
        ]
    )


MODEL_FACTORIES: dict[str, Callable[[int], Pipeline]] = {
    "logistic_regression": _logistic_regression,
    "random_forest": _random_forest,
    "gradient_boosting": _gradient_boosting,
}


def build_model(name: str, random_seed: int = DEFAULT_RANDOM_SEED) -> Pipeline:
    if name not in MODEL_FACTORIES:
        raise ValueError(f"Modèle inconnu '{name}'. Choix : {list(MODEL_FACTORIES)}")
    return MODEL_FACTORIES[name](random_seed)


def cross_validate_f1(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: int = 5,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> dict[str, float]:
    """F1 (et autres métriques) en validation croisée, sur le TRAIN uniquement."""
    y_bin = (y_train == POSITIVE_LABEL).astype(int)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_seed)
    scores = cross_validate(
        pipeline, X_train, y_bin, cv=cv, n_jobs=1,
        scoring=["f1", "accuracy", "precision", "recall"],
    )
    return {
        f"cv_{name}_{stat}": float(getattr(scores[f"test_{name}"], stat)())
        for name in ("f1", "accuracy", "precision", "recall")
        for stat in ("mean", "std")
    }


def train_model(pipeline: Pipeline, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Entraîne le pipeline complet ; le prétraitement n'est ajusté que sur le train."""
    return pipeline.fit(X_train, y_train)
