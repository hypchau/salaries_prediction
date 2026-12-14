# Comparaison des modèles

Gagnant (F1 en validation croisée) : **gradient_boosting** — version 3 de `salaries-classifier`, alias `staging`.

Données : census_adult, delta-v4, seed 42, train 24111 / test 6028.

|                     |   cv_f1_mean |   cv_f1_std |   cv_accuracy_mean |   cv_accuracy_std |   cv_precision_mean |   cv_precision_std |   cv_recall_mean |   cv_recall_std |   test_accuracy |   test_precision |   test_recall |   test_f1 |
|:--------------------|-------------:|------------:|-------------------:|------------------:|--------------------:|-------------------:|-----------------:|----------------:|----------------:|-----------------:|--------------:|----------:|
| gradient_boosting   |       0.7187 |      0.0033 |             0.8333 |            0.0022 |              0.62   |             0.0039 |           0.8548 |          0.0068 |          0.8331 |           0.6196 |        0.8541 |    0.7182 |
| random_forest       |       0.7042 |      0.0049 |             0.824  |            0.004  |              0.6057 |             0.0077 |           0.8411 |          0.0118 |          0.8291 |           0.6146 |        0.8414 |    0.7103 |
| logistic_regression |       0.6891 |      0.0045 |             0.81   |            0.0035 |              0.5817 |             0.0058 |           0.8453 |          0.0105 |          0.8044 |           0.5747 |        0.8254 |    0.6776 |

## Limites du modèle

Entraîné sur le recensement US de 1994 (UCI Adult) : revenus non corrigés de l'inflation, population non représentative d'aujourd'hui. Utilise des attributs sensibles (sexe, race, pays d'origine) : risque de biais, à auditer avant tout usage décisionnel. Lignes avec valeurs inconnues ('?') exclues de l'entraînement.
