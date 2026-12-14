"""Nettoyage, normalisation et validation (Pandera) des données."""

import re

import pandas as pd
import pandera.pandas as pa

from salaries_prediction.commons.constants import (
    ALL_COLUMNS,
    CATEGORICAL_FEATURES,
    FEATURES,
    LABELS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    UNKNOWN_TOKEN,
)

# Modalités connues du jeu Adult (après passage en minuscules)
ALLOWED_CATEGORIES: dict[str, list[str]] = {
    "workclass": [
        "federal-gov", "local-gov", "never-worked", "private", "self-emp-inc",
        "self-emp-not-inc", "state-gov", "without-pay",
    ],
    "marital_status": [
        "divorced", "married-af-spouse", "married-civ-spouse", "married-spouse-absent",
        "never-married", "separated", "widowed",
    ],
    "relationship": [
        "husband", "not-in-family", "other-relative", "own-child", "unmarried", "wife",
    ],
    "race": ["amer-indian-eskimo", "asian-pac-islander", "black", "other", "white"],
    "sex": ["female", "male"],
}


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """' education-num ' -> 'education_num'."""
    out = df.copy()
    out.columns = [re.sub(r"[\s\-]+", "_", str(c).strip().lower()) for c in out.columns]
    return out


def normalize_salary_label(value: object) -> object:
    """'>50K', ' >50K.' -> '>50k' ; '<=50K.' -> '<=50k'. Les autres valeurs sont gardées."""
    if pd.isna(value):
        return value
    label = str(value).strip().lower().rstrip(".").replace(" ", "")
    return label


def clean_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Nettoyage de base, ligne par ligne (aucune statistique apprise → pas de fuite).

    Hypothèses :
    - '?' représente une valeur inconnue ;
    - les lignes avec valeur manquante sont supprimées (expérience de base) ;
    - les textes sont nettoyés (strip) et mis en minuscules ;
    - la cible est normalisée en '<=50k' / '>50k' ;
    - les doublons sont supprimés AVANT le découpage train/test.
    """
    df = normalize_column_names(raw)

    text_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    for col in text_cols:
        df[col] = df[col].astype("string").str.strip().str.lower()
        df[col] = df[col].replace(UNKNOWN_TOKEN, pd.NA)

    if TARGET_COLUMN in df.columns:
        df[TARGET_COLUMN] = df[TARGET_COLUMN].map(normalize_salary_label).astype("string")

    df = df.dropna().drop_duplicates().reset_index(drop=True)

    # Types texte "object" simples, plus portables (parquet, sklearn, mlflow)
    for col in text_cols:
        df[col] = df[col].astype(object)
    return df


def _numeric(min_value: int, max_value: int) -> pa.Column:
    return pa.Column(int, pa.Check.in_range(min_value, max_value), nullable=False, coerce=True)


def _text(allowed: list[str] | None = None) -> pa.Column:
    checks = [pa.Check.str_length(min_value=1)]
    if allowed is not None:
        checks.append(pa.Check.isin(allowed))
    return pa.Column(str, checks, nullable=False, coerce=True)


NUMERIC_RANGES: dict[str, tuple[int, int]] = {
    "age": (17, 100),
    "education_num": (1, 16),
    "capital_gain": (0, 99_999),
    "capital_loss": (0, 5_000),
    "hours_per_week": (1, 99),
}


def build_feature_columns(strict_categories: bool = True) -> dict[str, pa.Column]:
    columns: dict[str, pa.Column] = {c: _numeric(*NUMERIC_RANGES[c]) for c in NUMERIC_FEATURES}
    for col in CATEGORICAL_FEATURES:
        allowed = ALLOWED_CATEGORIES.get(col) if strict_categories else None
        columns[col] = _text(allowed)
    return columns


# Schéma du jeu nettoyé (entraînement) : toutes les colonnes utilisées par le modèle + la cible
CLEAN_SCHEMA = pa.DataFrameSchema(
    {
        **build_feature_columns(strict_categories=True),
        TARGET_COLUMN: pa.Column(str, pa.Check.isin(list(LABELS)), nullable=False),
    },
    checks=[pa.Check(lambda df: ~df.duplicated(), error="lignes dupliquées")],
    strict=False,  # fnlgt / education peuvent être présentes
)

# Schéma des entrées d'inférence : types + valeurs requises (modalités inconnues tolérées,
# le OneHotEncoder les ignore)
INFERENCE_SCHEMA = pa.DataFrameSchema(
    build_feature_columns(strict_categories=False), strict=False, coerce=True
)


def validate_clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Valide le jeu nettoyé. Lève pandera.errors.SchemaErrors en cas d'échec :
    le pipeline s'arrête, on ne sauvegarde jamais de données invalides."""
    return CLEAN_SCHEMA.validate(df, lazy=True)


def validate_inference_input(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes pour la prédiction : {missing}")
    return INFERENCE_SCHEMA.validate(df[FEATURES], lazy=True)


__all__ = [
    "ALL_COLUMNS",
    "clean_data",
    "normalize_column_names",
    "normalize_salary_label",
    "validate_clean_data",
    "validate_inference_input",
]
