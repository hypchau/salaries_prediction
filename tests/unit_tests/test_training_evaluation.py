import pytest

from salaries_prediction.job.evaluation import METRIC_NAMES, compute_metrics
from salaries_prediction.job.splitting import split_data
from salaries_prediction.job.training import MODEL_FACTORIES, build_model, cross_validate_f1, train_model


def test_metric_output_structure():
    y_true = [">50k", "<=50k", ">50k", "<=50k"]
    y_pred = [">50k", "<=50k", "<=50k", ">50k"]
    metrics = compute_metrics(y_true, y_pred)
    for name in METRIC_NAMES:
        assert name in metrics
        assert 0.0 <= metrics[name] <= 1.0
    assert metrics["labels"] == ["<=50k", ">50k"]
    assert metrics["confusion_matrix"] == [[1, 1], [1, 1]]
    assert metrics["f1"] == pytest.approx(0.5)


def test_perfect_predictions():
    y = [">50k", "<=50k", ">50k"]
    assert compute_metrics(y, y)["f1"] == 1.0


@pytest.mark.parametrize("name", list(MODEL_FACTORIES))
def test_models_train_and_predict_known_labels(synthetic_clean_df, name):
    X_train, X_test, y_train, _ = split_data(synthetic_clean_df)
    pipeline = train_model(build_model(name), X_train, y_train)
    preds = pipeline.predict(X_test)
    assert set(preds) <= {"<=50k", ">50k"}
    assert len(preds) == len(X_test)


def test_cross_validation_returns_f1(synthetic_clean_df):
    X_train, _, y_train, _ = split_data(synthetic_clean_df)
    scores = cross_validate_f1(build_model("logistic_regression"), X_train, y_train, cv_folds=3)
    assert 0.0 <= scores["cv_f1_mean"] <= 1.0


def test_unknown_model_name_raises():
    with pytest.raises(ValueError):
        build_model("svm")
