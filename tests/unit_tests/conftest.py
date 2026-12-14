import pandas as pd
import pytest


@pytest.fixture
def raw_df() -> pd.DataFrame:
    """Petit extrait au format brut (espaces, majuscules, '?', doublon, label avec point)."""
    rows = [
        [39, " State-gov", 77516, " Bachelors", 13, " Never-married", " Adm-clerical", " Not-in-family", " White", " Male", 2174, 0, 40, " United-States", " <=50K"],
        [50, " Self-emp-not-inc", 83311, " Bachelors", 13, " Married-civ-spouse", " Exec-managerial", " Husband", " White", " Male", 0, 0, 13, " United-States", " >50K."],
        [38, " ?", 215646, " HS-grad", 9, " Divorced", " ?", " Not-in-family", " White", " Male", 0, 0, 40, " United-States", " <=50K"],
        [39, " State-gov", 77516, " Bachelors", 13, " Never-married", " Adm-clerical", " Not-in-family", " White", " Male", 2174, 0, 40, " United-States", " <=50K"],
        [52, " Private", 209642, " HS-grad", 9, " Married-civ-spouse", " Exec-managerial", " Husband", " White", " Male", 0, 0, 45, " United-States", " >50K"],
    ]
    columns = ["age", " workclass", " fnlgt", " education", " education-num", " marital-status",
               " occupation", " relationship", " race", " sex", " capital-gain", " capital-loss",
               " hours-per-week", " native-country", " salary"]
    return pd.DataFrame(rows, columns=columns)


@pytest.fixture
def synthetic_clean_df() -> pd.DataFrame:
    """Jeu nettoyé synthétique (200 lignes, ~25 % de '>50k') pour les tests de split/modèle."""
    import numpy as np

    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({
        "age": rng.integers(18, 80, n),
        "education_num": rng.integers(1, 17, n),
        "capital_gain": rng.integers(0, 5000, n),
        "capital_loss": rng.integers(0, 2000, n),
        "hours_per_week": rng.integers(10, 80, n),
        "workclass": rng.choice(["private", "state-gov"], n),
        "marital_status": rng.choice(["never-married", "married-civ-spouse"], n),
        "occupation": rng.choice(["sales", "exec-managerial"], n),
        "relationship": rng.choice(["husband", "unmarried"], n),
        "race": rng.choice(["white", "black"], n),
        "sex": rng.choice(["male", "female"], n),
        "native_country": rng.choice(["united-states", "france"], n),
    })
    df["salary"] = np.where(df["education_num"] + rng.integers(0, 6, n) > 15, ">50k", "<=50k")
    return df
