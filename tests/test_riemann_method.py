import numpy as np
from pyriemann_hurricane import RiemannRegressor, synthetic_dataset


def test_fit_predict_shapes():
    X, y = synthetic_dataset(n_trials=10, n_channels=3, n_times=20)
    model = RiemannRegressor()
    model.fit(X, y)
    preds = model.predict(X)
    assert preds.shape == y.shape


def test_score_between_minus1_and_1():
    X, y = synthetic_dataset(n_trials=20)
    model = RiemannRegressor()
    model.fit(X, y)
    s = model.score(X, y)
    assert -1.0 <= s <= 1.0
