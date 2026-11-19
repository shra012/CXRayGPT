"""Experiment 7: corruption code (DESIGN.md 12), external guard and label maps (synthetic data only)."""
import csv
import json

import numpy as np
import pytest

from xraybench import LABELS
from xraybench import exp7_corruptions as C
from xraybench import exp7_external as X


def _img(seed=0, shape=(256, 200)):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    base = 120 + 60 * np.sin(xx / 17.0) * np.cos(yy / 23.0)
    return np.clip(base + rng.normal(0, 5, shape), 0, 255).astype(np.uint8)


MILD_HARSH = {"R1": (3.0, 30.0), "R2": (0.7, 6.0), "R3": (90, 5), "R4": (180, 40), "R5": (0.1, 1.0), "R6": (3.0, 20.0)}


@pytest.mark.parametrize("fam", C.FAMILIES)
def test_identity_bit_exact(fam):
    img = _img()
    out = C.corrupt(img, fam, C.IDENTITY[fam] if fam != "R4" else max(img.shape), study_id="s1", level="L1")
    assert out.dtype == np.uint8 and out.shape == img.shape and np.array_equal(out, img)
    assert out is not img


@pytest.mark.parametrize("fam", C.FAMILIES)
def test_shape_dtype_and_reproducible(fam):
    img = _img(1)
    p = MILD_HARSH[fam][1]
    a = C.corrupt(img, fam, p, study_id="s1", level="L3")
    b = C.corrupt(img, fam, p, study_id="s1", level="L3")
    assert a.shape == img.shape and a.dtype == np.uint8
    assert np.array_equal(a, b)
    assert not np.array_equal(a, img)


@pytest.mark.parametrize("fam", C.FAMILIES)
def test_ssim_monotone_in_severity(fam):
    img = _img(2)
    mild, harsh = MILD_HARSH[fam]
    s_mild = C.ssim(img, C.corrupt(img, fam, mild, study_id="s", level="L1"))
    s_harsh = C.ssim(img, C.corrupt(img, fam, harsh, study_id="s", level="L1"))
    assert 1.0 > s_mild > s_harsh


def test_noise_seed_depends_on_study_and_level():
    img = _img(3)
    a = C.corrupt(img, "R1", 10, study_id="s1", level="L1")
    assert not np.array_equal(a, C.corrupt(img, "R1", 10, study_id="s2", level="L1"))
    assert not np.array_equal(a, C.corrupt(img, "R1", 10, study_id="s1", level="L2"))


def test_bisection_hits_target():
    img = _img(4)
    f = lambda p: C.ssim(img, C.corrupt(img, "R2", p, study_id="s", level="L1"))  # noqa: E731
    r = C.bisect_level(f, "R2", 0.85)
    assert r["reachable"] and abs(r["ssim"] - 0.85) < 0.02
    r3 = C.bisect_level(lambda p: C.ssim(img, C.corrupt(img, "R3", p, study_id="s", level="L1")), "R3", 0.95)
    assert r3["param"] == int(r3["param"]) and 1 <= r3["param"] <= 100


def test_unreachable_flagged():
    r = C.bisect_level(lambda p: 0.99, "R3", 0.70)
    assert r["reachable"] is False and r["param"] == C.BRACKETS["R3"][0]


def test_rejects_non_uint8():
    with pytest.raises(ValueError):
        C.corrupt(np.zeros((8, 8), np.float32), "R1", 1.0, study_id="s", level="L1")


# ------------------------------------------------------------------ external guard
def test_external_guard_refuses_without_freeze(tmp_path):
    man = tmp_path / "m.csv"
    man.write_text("study_id\n1\n")
    log = tmp_path / "log.csv"
    with pytest.raises(X.ExternalAccessError):
        X.guard_external_access("iu", manifest_path=man, analysis="generation", model_id="G-ENC", reason="r",
                                freeze_path=tmp_path / "none.json", log_path=log)
    assert not log.exists()


def test_external_guard_logs_with_matching_freeze(tmp_path):
    man = tmp_path / "m.csv"
    man.write_text("study_id\n1\n")
    fz = tmp_path / "fz.json"
    fz.write_text(json.dumps({"external_manifests": {"iu": {"sha256": X.sha256_file(man)}}}))
    log = tmp_path / "log.csv"
    X.guard_external_access("iu", manifest_path=man, analysis="generation", model_id="G-ENC", reason="E1 6/10",
                            freeze_path=fz, log_path=log)
    assert X.count_external_accesses("iu", log_path=log) == 1
    man.write_text("study_id\n2\n")
    with pytest.raises(X.ExternalAccessError):
        X.guard_external_access("iu", manifest_path=man, analysis="generation", model_id="G-ENC", reason="r",
                                freeze_path=fz, log_path=log)
    with pytest.raises(X.ExternalAccessError):
        X.guard_external_access("iu", manifest_path=man, analysis="x", model_id="m", reason=" ",
                                freeze_path=fz, log_path=log)


def test_format_check_limits_and_not_counted(tmp_path):
    man = tmp_path / "m.csv"
    man.write_text("study_id\n1\n")
    log = tmp_path / "log.csv"
    X.guard_external_access("iu", manifest_path=man, analysis="format_check", model_id="G-ENC", reason="fmt",
                            kind="format_check", n_items=20, freeze_path=tmp_path / "none.json", log_path=log)
    with pytest.raises(X.ExternalAccessError):
        X.guard_external_access("iu", manifest_path=man, analysis="format_check", model_id="G-ENC", reason="fmt",
                                kind="format_check", n_items=21, freeze_path=tmp_path / "none.json", log_path=log)
    assert X.count_external_accesses("iu", log_path=log) == 0
    assert X.count_external_accesses("iu", kind="format_check", log_path=log) == 1
    with open(log, newline="") as f:
        assert list(csv.DictReader(f))[0]["experiment"] == "experiment7"


def test_planned_accesses():
    plan = X.planned_external_accesses()
    assert len(plan) == 30 and all(sum(p["dataset"] == d for p in plan) == 10 for d in X.DATASETS)


# ------------------------------------------------------------------ label maps
def test_vindr_map_hierarchy():
    out = X.vindr_labels({"Nodule/Mass": 1})
    assert out["Lung Lesion"] == 1 and out["Lung Opacity"] == 1 and out["Support Devices"] is None
    assert X.vindr_labels({"Rib fracture": 1})["Fracture"] == 1
    assert X.vindr_labels({})["Lung Opacity"] == 0
    assert set(out) == set(LABELS)


def test_label_set_rule():
    counts = {n: 30 for n in LABELS}
    counts["Fracture"] = 29
    s = X.label_set(counts, exclude=("Support Devices",))
    assert "Fracture" in s["counts_only"] and "Support Devices" not in s["macro_labels"]
    assert len(s["macro_labels"]) == 12
