"""Chargement du catalogue de données avec OmegaConf."""

from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from salaries_prediction.commons.constants import DEFAULT_CATALOG_PATH
from salaries_prediction.commons.exception import ConfigError

REQUIRED_DATASET_KEYS: tuple[str, ...] = ("raw_path", "target_column")


def load_dataset_catalog(
    path: str | Path = DEFAULT_CATALOG_PATH,
    required_keys: tuple[str, ...] = REQUIRED_DATASET_KEYS,
) -> DictConfig:
    """Lit le catalogue YAML et vérifie les clés obligatoires.

    Args:
        path: chemin du fichier YAML (par défaut confs/data_catalog.yaml à la racine du projet).
        required_keys: clés que chaque jeu de données doit définir.

    Raises:
        ConfigError: fichier absent, vide, sans section ``datasets`` ou clé manquante.
    """
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Catalogue introuvable : {path.resolve()}")

    catalog = OmegaConf.load(path)
    if not isinstance(catalog, DictConfig) or "datasets" not in catalog:
        raise ConfigError(f"Le catalogue {path} doit contenir une section 'datasets'.")

    for name, dataset in catalog.datasets.items():
        missing = [key for key in required_keys if key not in dataset]
        if missing:
            raise ConfigError(
                f"Le jeu de données '{name}' du catalogue {path} n'a pas la/les clé(s) "
                f"obligatoire(s) : {', '.join(missing)}"
            )
    return catalog
