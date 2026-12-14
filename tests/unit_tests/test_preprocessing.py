import pandas as pd
import pandera.errors as pa_errors
import pytest

from salaries_prediction.job.preprocessing import (
    clean_data,
    normalize_salary_label,
    validate_clean_data,
)


def test_clean_removes_missing_and_duplicates(raw_df):
    cleaned = clean_data(raw_df)
    # 5 lignes : 1 avec '?' et 1 doublon -> 3 lignes
    assert len(cleaned) == 3
    assert not cleaned.isna().any().any()
    assert not cleaned.duplicated().any()


def test_clean_normalizes_text_and_columns(raw_df):
    cleaned = clean_data(raw_df)
    assert "education_num" in cleaned.columns
    assert cleaned.loc[0, "workclass"] == "state-gov"
    assert cleaned.loc[0, "native_country"] == "united-states"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(" >50K", ">50k"), (">50K.", ">50k"), ("<=50K", "<=50k"), (" <=50K. ", "<=50k")],
)
def test_salary_label_normalization(raw, expected):
    assert normalize_salary_label(raw) == expected


def test_cleaned_labels_are_normalized(raw_df):
    assert set(clean_data(raw_df)["salary"]) == {"<=50k", ">50k"}


def test_valid_data_passes_schema(raw_df):
    validated = validate_clean_data(clean_data(raw_df))
    assert len(validated) == 3


@pytest.mark.parametrize(
    ("column", "bad_value"),
    [("salary", "50k+"), ("age", 250), ("sex", "unknown"), ("hours_per_week", 0)],
)
def test_schema_rejects_invalid_data(raw_df, column, bad_value):
    df = clean_data(raw_df)
    df.loc[0, column] = bad_value
    with pytest.raises(pa_errors.SchemaErrors):
        validate_clean_data(df)


def test_schema_rejects_missing_values(raw_df):
    df = clean_data(raw_df)
    df.loc[0, "occupation"] = None
    with pytest.raises(pa_errors.SchemaErrors):
        validate_clean_data(df)


def test_schema_rejects_missing_column(raw_df):
    df = clean_data(raw_df).drop(columns=["age"])
    with pytest.raises(pa_errors.SchemaErrors):
        validate_clean_data(df)


def test_schema_rejects_duplicates(raw_df):
    df = clean_data(raw_df)
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(pa_errors.SchemaErrors):
        validate_clean_data(df)
