"""Pin the generator of the final-test streams, so a change to it cannot pass unnoticed (no CSV needed)."""
import numpy as np
import pytest

import synthetic_streams
from synthetic_streams import POINTS, WIDTH, SyntheticStream, ar_stream, injected_stream


def test_stream_checksums():
    sums = {"Stable": 61.351928, "Abrupt": 89725.087275, "Gradual": 84746.412583,
            "Incremental": 85829.22605, "Recurring": 29405.551319}
    for kind, s in sums.items():
        assert round(SyntheticStream(kind, 3000).X.sum(), 6) == s, kind
    assert round(ar_stream(0.9, 3000).X.sum(), 6) == 2687.257969


def test_abrupt_drift_points():
    assert SyntheticStream("Abrupt", 0).drifts == [5000, 10000, 15000]


@pytest.mark.parametrize("kind", ["Abrupt", "Incremental", "Gradual"])
def test_injected_shift(kind, monkeypatch):
    """Each drift moves 30% of the features by one standard deviation and leaves the rest alone."""
    rows = np.random.default_rng(0).normal(size=(20_000, 10)) * np.arange(1, 11)
    monkeypatch.setattr(synthetic_streams, "_real_rows", lambda dataset: rows)
    base = synthetic_streams.shuffled_stream("any", 3000).X
    s = injected_stream(kind, "any", 3000)
    assert s.drifts == POINTS and len(s.shifted) == 3
    level = (s.X - base) / base[:POINTS[0]].std(axis=0)
    expected = np.zeros(10)
    for j, p in enumerate(POINTS, 1):
        assert np.allclose(level[p - 1], expected)  # nothing moves before the drift point
        if kind != "Gradual":  # gradual drift mixes old and new rows at random, so its first row can be either
            step = 1 if kind == "Abrupt" else 1 / WIDTH
            assert np.allclose(level[p, s.shifted], j - 1 + step)  # the shift starts exactly at p
        middle = level[p:p + WIDTH, s.shifted].mean() - (j - 1)
        assert abs(middle - (1 if kind == "Abrupt" else 0.5)) < 0.05
        expected[s.shifted] = j
        assert np.allclose(level[p + WIDTH], expected)
