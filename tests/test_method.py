"""Quick checks on small random data. Run: python -m pytest tests"""
import itertools

import numpy as np

from wordscout.common import unit
from wordscout.method import borrowed_weights, classifier_with_imagined_photos, cover_rule
from wordscout.statistics import holm

rng = np.random.default_rng(0)


def value(p, chosen):
    return (1 - np.prod(1 - p[list(chosen)], 0)).sum()


def test_cover_rule_guarantee():
    for _ in range(20):
        p = rng.random((9, 4)) * 0.8
        best = max(value(p, s) for s in itertools.combinations(range(9), 3))
        chosen = cover_rule(p, 3)
        assert len(set(chosen.tolist())) == 3
        assert value(p, chosen) >= (1 - 1 / np.e) * best


def test_weights_sum_to_one_and_follow_similarity():
    words = unit(rng.normal(size=(6, 16)))
    a = borrowed_weights(words, 5, np.arange(5))
    assert np.isclose(a.sum(), 1)
    assert a.argmax() == (words[:5] @ words[5]).argmax()


def test_error_bound():
    """Proposition 1 with the smallest constant L that fits the data."""
    words, change = unit(rng.normal(size=(6, 16))), rng.normal(size=(6, 16))
    distance = np.linalg.norm(words[5] - words[:5], axis=1)
    constant = (np.linalg.norm(change[5] - change[:5], axis=1) / distance).max()
    a = borrowed_weights(words, 5, np.arange(5))
    assert np.linalg.norm(a @ change[:5] - change[5]) <= constant * (a * distance).sum() + 1e-9


def test_classifier_covers_all_classes():
    words = unit(rng.normal(size=(5, 16)))
    y = np.repeat([0, 1, 2], 8)
    x = words[y] + 0.1 * rng.normal(size=(24, 16))
    model = classifier_with_imagined_photos(x, y, words, np.random.default_rng(1))
    assert model.predict_proba(x).shape == (24, 5)


def test_holm():
    out = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert np.isclose(out["a"], 0.03) and np.isclose(out["c"], 0.06) and np.isclose(out["b"], 0.06)
