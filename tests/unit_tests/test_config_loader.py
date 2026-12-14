import pytest

from salaries_prediction.commons.exception import ConfigError
from salaries_prediction.io.config_loader import load_dataset_catalog


def test_catalog_loads_adult_settings(tmp_path):
    catalog_file = tmp_path / "catalog.yaml"
    catalog_file.write_text(
        """
datasets:
  adult:
    raw_path: data/raw/adult.csv
    target_column: salary
""".strip()
    )
    catalog = load_dataset_catalog(catalog_file)
    assert catalog.datasets.adult.raw_path == "data/raw/adult.csv"
    assert catalog.datasets.adult.target_column == "salary"


def test_default_project_catalog_loads():
    adult = load_dataset_catalog().datasets.adult
    assert adult.target_column == "salary"
    assert adult.random_seed == 42


def test_missing_file_raises_clear_error(tmp_path):
    with pytest.raises(ConfigError, match="introuvable"):
        load_dataset_catalog(tmp_path / "absent.yaml")


def test_missing_required_key_raises_clear_error(tmp_path):
    catalog_file = tmp_path / "catalog.yaml"
    catalog_file.write_text("datasets:\n  adult:\n    raw_path: data/raw/adult.csv\n")
    with pytest.raises(ConfigError, match="target_column"):
        load_dataset_catalog(catalog_file)
