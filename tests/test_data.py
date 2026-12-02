"""Dataset loading, schema, identities and the split."""
import numpy as np
import pytest

from bhoomiguard import config as C
from bhoomiguard.data import DatasetError, features, identity_violations, load_dataset, split_indices, target


def test_dataset_path_is_canonical():
    assert C.DATA_PATH.parent.name == "Data"
    assert C.DATA_PATH.name == "land_acquisition_delay_dataset_10000.csv"


def test_schema_and_size(df):
    assert len(df) == 10_000
    assert set(df.columns) == set(C.EXPECTED_COLUMNS) and df.shape[1] == len(C.EXPECTED_COLUMNS) == 16
    assert set(df[C.TARGET]) == {"Yes", "No"}
    assert df[C.ID_COL].is_unique


def test_identities_hold(df):
    v = identity_violations(df)
    assert v["acquired_gt_total"] == 0
    assert v["pending_identity"] == 0
    assert v["percent_identity"] == 0
    assert v["survey_out_of_range"] == 0


def test_missing_file_fails_loudly(tmp_path):
    with pytest.raises(DatasetError):
        load_dataset(tmp_path / "nope.csv")


def test_features_never_include_id_or_target(df):
    X = features(df)
    assert C.ID_COL not in X.columns and C.TARGET not in X.columns
    with pytest.raises(ValueError):
        features(df, [C.TARGET])


def test_split_is_disjoint_stratified_and_seeded(df):
    s = split_indices(df)
    assert (len(s.train), len(s.val), len(s.test)) == (6000, 2000, 2000)
    assert not (set(s.train) & set(s.val) or set(s.train) & set(s.test) or set(s.val) & set(s.test))
    y = target(df)
    for part in (s.train, s.val, s.test):
        assert abs(y[part].mean() - y.mean()) < 0.005
    s2 = split_indices(df)
    assert np.array_equal(s.test, s2.test)
