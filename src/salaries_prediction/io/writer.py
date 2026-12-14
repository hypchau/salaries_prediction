"""Écriture des jeux de données traités."""

from pathlib import Path

import pandas as pd
from deltalake import DeltaTable, write_deltalake

from salaries_prediction.io.data_loader import resolve_path


def save_parquet(df: pd.DataFrame, path: str | Path) -> Path:
    path = resolve_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def save_delta(df: pd.DataFrame, path: str | Path) -> int:
    """Écrit (overwrite) la table Delta et retourne son numéro de version."""
    path = resolve_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_deltalake(str(path), df.reset_index(drop=True), mode="overwrite")
    return DeltaTable(str(path)).version()
