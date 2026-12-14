"""Exceptions spécifiques au projet, pour des messages d'erreur clairs."""


class SalariesPredictionError(Exception):
    """Erreur de base du projet."""


class ConfigError(SalariesPredictionError):
    """Fichier de configuration absent ou incomplet."""


class DataNotFoundError(SalariesPredictionError):
    """Fichier de données absent."""
