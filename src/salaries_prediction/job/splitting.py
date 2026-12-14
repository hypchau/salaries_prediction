"""Découpage train/test reproductible."""

import pandas as pd
from sklearn.model_selection import train_test_split

from salaries_prediction.commons.constants import DEFAULT_RANDOM_SEED, TARGET_COLUMN


def split_data(
    df: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
    test_size: float = 0.20,
    random_seed: int = DEFAULT_RANDOM_SEED,
    stratify: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Retourne X_train, X_test, y_train, y_test (graine fixe, stratifié sur la cible)."""
    X = df.drop(columns=[target_column])
    y = df[target_column]
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_seed,
        stratify=y if stratify else None,
    )
