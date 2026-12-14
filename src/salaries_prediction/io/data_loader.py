"""Lecture des données brutes et traitées."""

from pathlib import Path

import pandas as pd
from deltalake import DeltaTable

from salaries_prediction.commons.constants import PROJECT_ROOT
from salaries_prediction.commons.exception import DataNotFoundError

DOWNLOAD_HINT = (
    "Téléchargez census.csv (lien Google Drive de l'énoncé, ou UCI Adult) "
    "et placez-le dans data/raw/census.csv."
)


def resolve_path(path: str | Path) -> Path:
    """Les chemins relatifs du catalogue sont relatifs à la racine du projet."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_raw_data(path: str | Path) -> pd.DataFrame:
    """Lit le CSV brut sans aucune transformation (le nettoyage est fait ailleurs)."""
    path = resolve_path(path)
    if not path.is_file():
        raise DataNotFoundError(f"Fichier brut introuvable : {path}. {DOWNLOAD_HINT}")
    return pd.read_csv(path)


def load_parquet(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(resolve_path(path))


def load_delta(path: str | Path, version: int | None = None) -> pd.DataFrame:
    """Lit une table Delta, éventuellement à une version passée (time travel)."""
    return DeltaTable(str(resolve_path(path)), version=version).to_pandas()
