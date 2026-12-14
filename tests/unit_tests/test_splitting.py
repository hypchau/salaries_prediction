from salaries_prediction.job.splitting import split_data


def test_split_is_reproducible(synthetic_clean_df):
    a = split_data(synthetic_clean_df, test_size=0.2, random_seed=42)
    b = split_data(synthetic_clean_df, test_size=0.2, random_seed=42)
    assert a[0].index.equals(b[0].index)
    assert a[1].index.equals(b[1].index)


def test_split_sizes_and_no_overlap(synthetic_clean_df):
    X_train, X_test, y_train, y_test = split_data(synthetic_clean_df, test_size=0.2)
    assert len(X_test) == 40 and len(X_train) == 160
    assert set(X_train.index).isdisjoint(X_test.index)
    assert "salary" not in X_train.columns


def test_split_is_stratified(synthetic_clean_df):
    _, _, y_train, y_test = split_data(synthetic_clean_df, test_size=0.2)
    p_train = (y_train == ">50k").mean()
    p_test = (y_test == ">50k").mean()
    assert abs(p_train - p_test) < 0.03


def test_different_seed_gives_different_split(synthetic_clean_df):
    a = split_data(synthetic_clean_df, random_seed=1)[1]
    b = split_data(synthetic_clean_df, random_seed=2)[1]
    assert not a.index.equals(b.index)
