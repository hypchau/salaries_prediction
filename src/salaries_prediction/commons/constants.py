"""Constantes partagées par tout le projet."""

from pathlib import Path

# src/salaries_prediction/commons/constants.py -> racine du projet = parents[3]
PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]
DEFAULT_CATALOG_PATH: Path = PROJECT_ROOT / "confs" / "data_catalog.yaml"

# Valeur utilisée dans le jeu brut pour signaler une valeur inconnue
UNKNOWN_TOKEN = "?"

TARGET_COLUMN = "salary"
POSITIVE_LABEL = ">50k"
NEGATIVE_LABEL = "<=50k"
LABELS = (NEGATIVE_LABEL, POSITIVE_LABEL)

DEFAULT_RANDOM_SEED = 42

# Colonnes après normalisation des noms (tirets -> underscores)
NUMERIC_FEATURES: list[str] = [
    "age",
    "education_num",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
]
CATEGORICAL_FEATURES: list[str] = [
    "workclass",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native_country",
]
FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Colonnes présentes dans le brut mais écartées du modèle :
# - fnlgt : poids d'échantillonnage du recensement, pas une caractéristique de la personne
# - education : redondante avec education_num (encodage ordinal du même niveau)
DROPPED_COLUMNS: list[str] = ["fnlgt", "education"]

ALL_COLUMNS: list[str] = [
    "age",
    "workclass",
    "fnlgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    TARGET_COLUMN,
]
