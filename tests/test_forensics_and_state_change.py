import numpy as np

from scripts.forensic_paid_state import quantiles
from scripts.train_state_change import metric, transition
from scripts.train_event_driven import prior_correct_probability, binary_metrics


def test_quantiles_are_finite_and_monotonic():
    q = quantiles(np.array([0.0, 0.1, 0.2, 0.5, 1.0]))
    vals = list(q.values())
    assert vals == sorted(vals)
    assert all(np.isfinite(vals))


def test_transition_metrics_uses_actual_delta_threshold():
    y = np.array([0.95, 0.70, 0.45, 0.80])
    lag = np.array([0.80, 0.70, 0.60, 0.50])
    pred = np.array([0.90, 0.80, 0.55, 0.60])
    r = transition(y, lag, pred, 0.10)
    assert r["n"] == 3
    assert 0 <= r["direction_accuracy"] <= 1


def test_metric_zero_error():
    y = np.array([0.1, 0.5, 0.9])
    assert metric(y, y) == {"mae": 0.0, "rmse": 0.0, "bias": 0.0}


def test_prior_correction_moves_oversampled_probability_toward_natural_rate():
    raw = np.array([0.5])
    corrected = prior_correct_probability(raw, sample_prior=0.20, natural_prior=0.01)
    assert corrected[0] < raw[0]
    assert 0 < corrected[0] < 1


def test_binary_metrics_counts_events():
    result = binary_metrics(np.array([0, 1, 1, 0]), np.array([0.1, 0.9, 0.8, 0.2]))
    assert result["tp"] == 2
    assert result["tn"] == 2
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0


def test_lightgbm_fit_scripts_use_eval_set(monkeypatch):
    """Ensure training scripts pass eval_set=[(X_val, y_val)], not invalid eval_X/eval_y."""
    import sys
    import types
    import pandas as pd

    from scripts.benchmark_paid_state_lgbm import FEATURES as BASE_FEATURES
    from scripts.benchmark_paid_state_lgbm import train_model as bench_train_model
    from scripts.benchmark_paid_state_lgbm_chunked import (
        train_model as chunked_train_model,
    )
    from scripts.train_event_driven import fit_models as event_fit_models
    from scripts.train_state_change import fit as state_change_fit
    from sf_parking.ml_features import FEATURES_SPATIAL

    calls = []

    class _FakeEstimator:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def fit(self, X, y, *, eval_set=None, callbacks=None):
            assert eval_set is not None and len(eval_set) == 1
            x_val, y_val = eval_set[0]
            assert len(x_val) == len(y_val) > 0
            calls.append((type(self).__name__, len(X), len(x_val)))
            return self

    class _FakeRegressor(_FakeEstimator):
        pass

    class _FakeClassifier(_FakeEstimator):
        pass

    fake_lgb = types.ModuleType("lightgbm")
    fake_lgb.LGBMRegressor = _FakeRegressor
    fake_lgb.LGBMClassifier = _FakeClassifier
    fake_lgb.early_stopping = lambda stopping_rounds, verbose=False: (
        "early_stopping",
        stopping_rounds,
        verbose,
    )
    monkeypatch.setitem(sys.modules, "lightgbm", fake_lgb)

    base_df = pd.DataFrame(
        {col: [0.5, 0.6, 0.7] for col in BASE_FEATURES} | {"target": [0.4, 0.5, 0.8]}
    )
    bench_train_model(base_df, base_df)
    chunked_train_model(base_df, base_df)

    spatial_df = pd.DataFrame(
        {col: [0.5, 0.6, 0.7, 0.8] for col in FEATURES_SPATIAL}
        | {"delta": [-0.25, 0.0, 0.20, -0.15]}
    )
    state_change_fit(spatial_df, spatial_df)
    event_fit_models(spatial_df, spatial_df, threshold=0.10)

    # 1 (bench) + 1 (chunked) + 1 (state_change) + 3 (event, direction, magnitude)
    assert len(calls) == 6
