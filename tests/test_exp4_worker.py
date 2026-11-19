"""Experiment 4 worker helpers on synthetic images (no model, no MS-CXR data)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import exp4_worker as W  # noqa: E402
from xraybench import exp4_saliency as sal  # noqa: E402
from xraybench import perturbations as pt  # noqa: E402


def _regions(tmp_path):
    df = pd.DataFrame([{"unit_kind": "phrase", "unit_id": "u1", "dicom_id": "d", "or_rects": json.dumps([[10, 10, 30, 40]]),
                        "oi_ok": 1, "oi_rects": json.dumps([[50, 10, 70, 40]]), "oi_level": "1", "abs_intensity_diff": 0.0,
                        "oi_matched": 1, "fill_value": 77.0, "or_area_frac": 0.1},
                       {"unit_kind": "phrase", "unit_id": "u2", "dicom_id": "d", "or_rects": json.dumps([[10, 10, 30, 40]]),
                        "oi_ok": 0, "oi_rects": "[]", "oi_level": "4", "abs_intensity_diff": float("nan"),
                        "oi_matched": 0, "fill_value": 77.0, "or_area_frac": 0.1}])
    p = tmp_path / "regions.csv"
    df.to_csv(p, index=False)
    return W.Regions(p)


def test_masked_conditions(tmp_path):
    R = _regions(tmp_path)
    img = (np.arange(80 * 100) % 200).astype(np.uint8).reshape(80, 100)
    reg = R.get("phrase", "u1")
    o = W.masked(img, reg, "OR")
    assert (o[10:40, 10:30] == 77).all() and (o[:, 40:] == img[:, 40:]).all()
    i = W.masked(img, reg, "OI")
    assert (i[10:40, 50:70] == 77).all()
    assert W.masked(img, R.get("phrase", "u2"), "OI") is None
    b = W.masked(img, reg, "ORb")
    assert not np.array_equal(b, img) and (b[:, 40:] == img[:, 40:]).all()
    op = np.zeros_like(img, dtype=bool)
    op[0:5, 0:5] = True
    assert (W.masked(img, reg, "OP", op)[0:5, 0:5] == 77).all()


def test_op_area_matches_or(tmp_path):
    R = _regions(tmp_path)
    reg = R.get("phrase", "u1")
    stored_hw = (800, 1000)
    work_hw = sal.work_shape((1000, 800))
    n = W.or_cells({"or": [(100, 100, 300, 400)]}, stored_hw, work_hw)
    m = np.random.default_rng(0).random(work_hw).astype(np.float32)
    mask = W.op_stored_mask(m, n, stored_hw)
    assert abs(mask.sum() - 200 * 300) <= 0.05 * 200 * 300 + 16 * 4


def test_split_sentences():
    assert W.split_sentences("A b. C d!  E f? ") == ["A b.", "C d!", "E f?"]
    assert W.split_sentences("") == []


def test_eva_map_drops_cls():
    act = np.zeros((1, 257, 4), dtype=np.float32)
    grad = np.zeros_like(act)
    act[0, 0] = 100.0
    grad[0, 0] = 1.0        # CLS must be ignored
    act[0, 1 + 17] = 1.0
    grad[0, 1 + 17] = 1.0
    m = W.eva_map(act, grad)
    assert m.shape == (16, 16) and m.reshape(-1).argmax() == 17


def test_planned_jobs_cover_accesses():
    import run_experiment4 as R4
    from types import SimpleNamespace

    jobs = R4.jobs_for("dev", SimpleNamespace(reason="x", gen_batch=16, no_green=False))
    ids = [j.id for j in jobs]
    assert ids[0] == "realise" and "green" in ids and len([i for i in ids if i.startswith(("c4lab", "g1cls"))]) == 6
    assert all("--reason" in j.argv for j in jobs)
