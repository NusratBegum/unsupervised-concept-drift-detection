"""Pin the generator of the final-test streams, so a change to it cannot pass unnoticed (no CSV needed)."""
from synthetic_streams import SyntheticStream, ar_stream


def test_stream_checksums():
    sums = {"Stable": 61.351928, "Abrupt": 89725.087275, "Gradual": 84746.412583,
            "Incremental": 85829.22605, "Recurring": 29405.551319}
    for kind, s in sums.items():
        assert round(SyntheticStream(kind, 3000).X.sum(), 6) == s, kind
    assert round(ar_stream(0.9, 3000).X.sum(), 6) == 2687.257969


def test_abrupt_drift_points():
    assert SyntheticStream("Abrupt", 0).drifts == [5000, 10000, 15000]
