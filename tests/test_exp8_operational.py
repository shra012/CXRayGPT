"""CPU tests of the Experiment 8 aggregation helpers (no torch, no data)."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "exp8_operational", Path(__file__).resolve().parents[1] / "scripts" / "exp8_operational.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)


def test_summarize_percentiles_in_ms():
    s = M.summarize([i / 1000 for i in range(1, 101)])      # 1..100 ms
    assert s["n"] == 100
    assert s["min_ms"] == pytest.approx(1.0) and s["max_ms"] == pytest.approx(100.0)
    assert s["mean_ms"] == pytest.approx(50.5)
    assert s["p50_ms"] == pytest.approx(np.percentile(np.arange(1, 101), 50))
    assert s["p95_ms"] == pytest.approx(95.05)
    assert s["p99_ms"] == pytest.approx(99.01)
    assert s["p50_ms"] <= s["p95_ms"] <= s["p99_ms"] <= s["max_ms"]


def test_summarize_single_and_empty():
    one = M.summarize([0.25])
    assert one["n"] == 1 and one["p50_ms"] == one["p99_ms"] == pytest.approx(250.0)
    empty = M.summarize([])
    assert empty["n"] == 0 and all(v is None for k, v in empty.items() if k != "n")


def test_throughput():
    assert M.throughput(200, 100.0) == pytest.approx(2.0)
    assert M.throughput(0, 10.0) is None
    assert M.throughput(5, 0.0) is None


def test_outcome_classification_and_counts():
    assert M.classify_outcome(True, None, True) == "output"
    assert M.classify_outcome(False, ValueError("x"), True) == "rejected"
    assert M.classify_outcome(False, None, True) == "rejected"
    assert M.classify_outcome(True, None, False) == "crash"
    assert M.classify_outcome(False, RuntimeError("cuda"), False) == "crash"
    cases = [{"outcome": "output"}, {"outcome": "rejected"}, {"outcome": "rejected"}]
    assert M.count_outcomes(cases) == {"output": 1, "rejected": 2, "crash": 0}
    assert not any(math.isnan(v) for v in M.count_outcomes([]).values())
