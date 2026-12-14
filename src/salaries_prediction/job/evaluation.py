"""Calcul et mise en forme des métriques."""

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from salaries_prediction.commons.constants import LABELS, POSITIVE_LABEL

METRIC_NAMES: tuple[str, ...] = ("accuracy", "precision", "recall", "f1")


def compute_metrics(y_true, y_pred, positive_label: str = POSITIVE_LABEL) -> dict:
    """Retourne accuracy, precision, recall, f1 (label positif '>50k') et la matrice de confusion."""
    labels = [label for label in LABELS if label != positive_label] + [positive_label]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=positive_label, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=positive_label, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=positive_label, zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "labels": labels,
    }


def confusion_matrix_frame(metrics: dict) -> pd.DataFrame:
    labels = metrics["labels"]
    return pd.DataFrame(
        metrics["confusion_matrix"],
        index=[f"vrai {label}" for label in labels],
        columns=[f"prédit {label}" for label in labels],
    )


def comparison_table(results: dict[str, dict]) -> pd.DataFrame:
    """results = {nom_modèle: {métrique: valeur}} -> tableau trié par F1 décroissant."""
    table = pd.DataFrame(results).T
    sort_col = "cv_f1_mean" if "cv_f1_mean" in table.columns else "f1"
    return table.sort_values(sort_col, ascending=False)
