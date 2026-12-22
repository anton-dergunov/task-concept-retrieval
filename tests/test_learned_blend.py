"""The learned blend's model, loss and cross-fitting (scripts/learned_blend.py), on synthetic
lists. No data, no models."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

_spec = importlib.util.spec_from_file_location(
    "learned_blend", Path(__file__).resolve().parents[1] / "scripts" / "learned_blend.py")
lb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lb)


def _lists(n=300, k=20, d=4, seed=0):
    """Grades follow feature 1 alone: its top candidate is a 3, the next two are 1s."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, k, d))
    G = np.zeros((n, k))
    order = np.argsort(-X[:, :, 1], axis=1)
    rows = np.arange(n)[:, None]
    G[rows, order[:, :1]] = 3
    G[rows, order[:, 1:3]] = 1
    return X, G


def test_listnet_prefers_the_graded_order():
    g = torch.tensor([[3., 0., 0.]])
    good, bad = torch.tensor([[5., 0., 0.]]), torch.tensor([[0., 5., 0.]])
    assert lb.listnet(good, g) < lb.listnet(bad, g)


def test_ndcg_in_list_is_one_for_the_ideal_order():
    _, G = _lists(20)
    assert lb.ndcg5_in_list(G.copy(), G) == pytest.approx(1.0)
    assert lb.ndcg5_in_list(-G, G) < 0.2


def test_linear_fit_finds_the_feature_that_carries_the_grades():
    X, G = _lists()
    model, mu, sd, steps = lb.fit(X, G, hidden=0, seed=0, max_steps=200)
    w = model.net.weight.detach().numpy()[0]
    assert np.argmax(np.abs(w)) == 1 and w[1] > 0
    s = lb.predict(model, mu, sd, X)
    rnd = np.random.default_rng(1).normal(size=G.shape)
    assert lb.ndcg5_in_list(s, G) > 0.95 > lb.ndcg5_in_list(rnd, G) + 0.5


def test_mlp_learns_it_too():
    X, G = _lists()
    res = lb.cross_fit(X, G, np.arange(len(X)) % 2, hidden=16, seeds=2)
    assert lb.ndcg5_in_list(res["scores"], G) > 0.9


def test_cross_fit_never_scores_a_list_it_trained_on():
    X, G = _lists(100)
    half = np.random.default_rng(2).integers(0, 2, len(X))
    res = lb.cross_fit(X, G, half, hidden=0, seeds=1)
    for h in (0, 1):
        assert not set(res["trained_on"][h]) & set(np.where(half == h)[0])
        assert set(res["trained_on"][h]) == set(np.where(half != h)[0])
