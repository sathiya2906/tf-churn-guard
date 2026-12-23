import numpy as np
from sklearn.preprocessing import StandardScaler
from src.pipeline import make_dataset, eval_probs


def test_dataset_shape_and_balance():
    X, y = make_dataset(n=800, seed=7)
    assert X.shape == (800, 5)
    assert 0.15 < float(y.mean()) < 0.85


def test_scaler_and_metrics_bounds():
    X, y = make_dataset(n=400, seed=1)
    s = StandardScaler().fit(X[:300])
    assert abs(float(s.transform(X[:300]).mean())) < 1e-6
    m = eval_probs(y[300:], np.full(100, 0.5))
    assert 0.0 <= m["brier"] <= 1.0
    assert 0.0 <= m["roc_auc"] <= 1.0
