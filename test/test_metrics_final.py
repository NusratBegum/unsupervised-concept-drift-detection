"""Hand-made checks of the metric and statistics helpers behind every thesis number."""
import os

import numpy as np
import pytest

from analyze_benchmark import holm, tolerance
from analyze_hypotheses import detection_metrics


def test_detection_metrics_matches_hand_count():
    m = detection_metrics([5000, 5500, 5600], [5000, 10000], 500)
    assert m["recall"] == 0.5 and m["mtd"] == 250 and m["fa"] == 2


def test_tolerance_by_prefix():
    assert tolerance("InjectAbrupt_InsectsIncrementalBalanced") == 500
    assert tolerance("InjectGradual_X") == 1500


def test_holm():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


@pytest.mark.skipif(not os.path.exists("experiments/results_final/runs.0.jsonl"), reason="final runs not present")
def test_final_slow_mtd_pinned():
    from analyze_final import load, per_stream
    ps = per_stream(load("runs"))
    slow = ps[ps.group == "slow"].groupby("variant").mtd.mean()
    assert round(slow["EADD"], 4) == 443.0762 and round(slow["D3-LightGBM"], 4) == 879.1214
