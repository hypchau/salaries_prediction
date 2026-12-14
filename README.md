# salaries_prediction

Classification binaire du revenu (`<=50k` / `>50k`) sur le jeu UCI Adult (Census Income),
transformée d'un notebook en workflow MLOps reproductible (TP 2 – MLOps Nanodegree).

## Installation

```bash
uv sync --all-groups
```

Données : placer `census.csv` dans `data/raw/census.csv` (chemin défini dans `confs/data_catalog.yaml`).

## Utilisation

| Action | Commande |
| --- | --- |
| Tests unitaires | `uv run pytest` |
| Pipeline complet (nettoyage → validation → Delta → split → CV → MLflow → registre) | `uv run salaries-pipeline` |
| Interface MLflow | `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db` puis http://127.0.0.1:5000 |
| Notebook d'expérimentation | `notebooks/experiments.ipynb` (noyau `.venv`) |
| Service de prédiction | `uv run --group serving uvicorn salaries_prediction.service.api:app --reload` puis http://127.0.0.1:8000/docs |

## Organisation du code

| Module | Responsabilité |
| --- | --- |
| `confs/data_catalog.yaml` | Chemins et paramètres du jeu de données (source unique de vérité) |
| `commons/constants.py` | Constantes partagées (colonnes, labels, racine du projet) |
| `commons/utils.py` | Logging, commit Git, empreinte de fichier |
| `commons/exception.py` | Erreurs explicites (`ConfigError`, `DataNotFoundError`) |
| `io/config_loader.py` | Chargement du catalogue (OmegaConf) |
| `io/data_loader.py` | Lecture CSV / Parquet / Delta (time travel) |
| `io/writer.py` | Écriture Parquet et Delta |
| `job/preprocessing.py` | Nettoyage, normalisation, schémas Pandera |
| `job/splitting.py` | Split train/test stratifié et reproductible |
| `job/training.py` | Pipelines sklearn (prétraitement + modèle), validation croisée |
| `job/evaluation.py` | Métriques, matrice de confusion, tableau comparatif |
| `job/tracking.py` | Runs MLflow, registre et alias |
| `job/predict.py` | Interface de prédiction (charge `models:/salaries-classifier@staging`) |
| `service/api.py` | API FastAPI : `/health`, `/model`, `/predict` |
| `scripts.py` | Orchestration de bout en bout |

## Choix et reproductibilité

- `?` = valeur inconnue ; lignes incomplètes et doublons supprimés avant le split ; textes en minuscules.
- `fnlgt` (poids d'échantillonnage) et `education` (redondante avec `education_num`) sont écartées.
- Graine 42, test 20 % stratifié ; sélection du modèle par F1 en CV 5 plis sur le train ; test utilisé une fois.
- Chaque run MLflow logge : jeu et version Delta, empreinte MD5 du brut, commit Git, graine,
  tailles train/test, prétraitement, paramètres, métriques CV et test, matrice de confusion, pipeline.
- Le gagnant est enregistré avec l'alias `staging` ; la promotion en `production` n'a lieu qu'après les tests de staging.

Résultats et limites du modèle : voir `reports/model_comparison.md`.
