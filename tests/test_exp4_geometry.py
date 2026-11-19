"""Experiment 4: geometry, saliency reductions, metrics and the pool split (synthetic data only)."""
import numpy as np
import pandas as pd
import pytest

from xraybench import exp4_design as d4
from xraybench import exp4_metrics as m4
from xraybench import exp4_saliency as sal
from xraybench import perturbations as pt
from xraybench.data import letterbox_resize


@pytest.mark.parametrize("wh", [(1024, 1024), (1024, 836), (848, 1024)])
@pytest.mark.parametrize("centre", [(0.25, 0.3), (0.7, 0.6), (0.5, 0.8)])
def test_round_trip_squash_and_letterbox(wh, centre):
    W, H = wh
    cx, cy = centre[0] * W, centre[1] * H
    img = sal.blob_image((H, W), (cx, cy), radius=0.06 * min(W, H))
    # EVA path: exact P6 transform, channel 0, pooled to the 16 x 16 patch grid
    x = pt.p6_tensor(img).numpy()[0]
    g = sal.pool_to_grid(x, 16)
    assert sal.round_trip_error_cells(g, "squash", (W, H), (cx, cy), 16) <= 1.0
    # CNN path: letterbox 224, pooled to 7 x 7
    lb = letterbox_resize(img, 224).astype(np.float32)
    g = sal.pool_to_grid(lb, 7)
    assert sal.round_trip_error_cells(g, "letterbox", (W, H), (cx, cy), 7) <= 1.0


def test_resize_crop_valid_window():
    W, H = 1024, 800
    g = np.ones((37, 37), dtype=np.float32)
    m, valid = sal.grid_to_work(g, "resize_crop", (W, H))
    assert valid.any() and not valid.all()
    assert m[~valid].max() == 0 and m[valid].min() > 0
    # cropped columns are on the left and right only (landscape image)
    assert valid[:, valid.shape[1] // 2].all()


def test_gradcam_and_grad_x_act():
    rng = np.random.default_rng(0)
    A = rng.random((4, 7, 7)).astype(np.float32)
    G = np.zeros_like(A)
    G[2] = 1.0
    assert np.allclose(sal.gradcam_raw(A, G), A[2])
    tok = rng.random((256, 8)).astype(np.float32)
    gr = np.zeros_like(tok)
    gr[5] = 1.0
    r = sal.grad_x_act_tokens(tok, gr, 16)
    assert r.shape == (16, 16) and r.reshape(-1).argmax() == 5


def test_grow_region_connected_area():
    m = np.zeros((40, 50), dtype=np.float32)
    m[10:20, 10:20] = 1.0
    m[30, 40] = 2.0                            # isolated peak: region must grow from it, connected
    reg = sal.grow_region(m, 30)
    assert reg.sum() == 30 and reg[30, 40]
    import cv2

    n, _ = cv2.connectedComponents(reg.astype(np.uint8), connectivity=4)
    assert n == 2


def test_occlude_mask_mean_and_blur():
    img = (np.arange(100 * 120) % 251).astype(np.uint8).reshape(100, 120)
    mask = np.zeros_like(img, dtype=bool)
    mask[20:40, 30:70] = True
    out = sal.occlude_mask(img, mask, "mean")
    assert (out[mask] == np.uint8(round(img.mean()))).all() and (out[~mask] == img[~mask]).all()
    rects = [(30, 20, 70, 40)]
    assert np.array_equal(out, pt.occlude(img, rects, "mean"))
    assert np.array_equal(sal.occlude_mask(img, mask, "blur"), pt.occlude(img, rects, "blur"))


def test_threshold_boxes_drop_small():
    m = np.zeros((100, 100), dtype=np.float32)
    m[10:40, 10:40] = 1.0
    m[80, 80] = 1.0
    mask, boxes = sal.threshold_boxes(m, 0.5)
    assert boxes == [(10.0, 10.0, 40.0, 40.0)] and not mask[80, 80]


def test_unit_metrics_perfect_and_prior():
    orig = (2000, 2500)
    boxes = [{"x": 400.0, "y": 500.0, "w": 600.0, "h": 700.0}]
    hw = (256, 205)
    gt = sal.box_mask(boxes, orig, hw)
    m = gt.astype(np.float32)
    u = m4.unit_metrics(m, boxes, orig, t=0.5)
    assert u["pg_hit"] == 1 and u["iou"] == pytest.approx(1.0) and u["matched@0.50"] == 1
    assert u["side_ok"] == 1.0 and u["energy"] > 0.5
    pr = m4.fit_prior([("Edema", boxes, orig), ("Edema", boxes, orig)])
    pm = m4.prior_map(pr, "Edema", hw)
    assert m4.pointing_hit(pm, boxes, orig) == 1
    # map peaking outside the box misses
    m2 = np.zeros(hw, dtype=np.float32)
    m2[-1, -1] = 1
    assert m4.unit_metrics(m2, boxes, orig)["pg_hit"] == 0


def test_greedy_matches_one_to_one():
    pred = [(0, 0, 10, 10)]
    gt = [(0, 0, 10, 10), (1, 1, 10, 10)]
    assert m4.greedy_matches(pred, gt, 0.5) == 1


def test_boot_mean_and_mdd():
    rng = np.random.default_rng(1)
    subj = np.repeat(np.arange(50).astype(str), 2)
    v = rng.normal(0.1, 1, size=100)
    b = m4.boot_weights(subj, n_boot=200)
    r = m4.boot_mean(v, b)
    assert r["ci_low"] < r["point"] < r["ci_high"] and r["se"] > 0
    mdd = m4.mdd_scaled(r["se"], 50, 200)
    assert mdd["mdd"] == pytest.approx(m4.Z_MDD * r["se"] / 2)


def test_assign_dev_stratified_and_deterministic():
    cats = {f"s{i}": (["Edema"] if i % 5 == 0 else ["Cardiomegaly", "Pneumonia"]) for i in range(100)}
    counts = {"Edema": 20, "Cardiomegaly": 200, "Pneumonia": 150}
    a = d4.assign_dev(cats, counts)
    b = d4.assign_dev(dict(reversed(list(cats.items()))), counts)
    assert a == b
    assert sum(v == "dev" for v in a.values()) == 20
    assert sum(a[s] == "dev" for s in cats if cats[s] == ["Edema"]) == 4


def test_build_manifest_synthetic():
    rows = []
    for k in range(6):
        p = f"files/p10/p{100 + k}/s{200 + k}/d{k}.jpg"
        rows.append({"dicom_id": f"d{k}", "category_name": "Edema", "label_text": "a", "path": p, "x": 10, "y": 10,
                     "w": 50, "h": 60, "image_width": 2000, "image_height": 2000, "split": "train"})
    rows.append(dict(rows[0], category_name="Pneumonia", label_text="b"))
    ms = pd.DataFrame(rows)
    led = pd.DataFrame({"relative_image_path": ms["path"].unique(), "width_original": 2000, "height_original": 2000,
                        "width_stored": 1024, "height_stored": 1024})
    m = d4.build_manifest(ms, [f"{100 + k}" for k in range(5)], ["d5"], led, check_expected=False)
    img = m["images"]
    assert set(img["part"]) <= {"dev", "confirm", "test"} and (img["part"] == "test").sum() == 1
    assert len(m["phrase_units"]) == 7 and len(m["category_units"]) == 7
    assert (img["geometry_ok"] == 1).all()


def test_pool_log_refuses_confirm_without_freeze(tmp_path):
    log = tmp_path / "log.csv"
    with pytest.raises(d4.PoolAccessError):
        d4.log_pool_access("confirm", analysis="x", model_id="m", reason="r", subjects_sha256="h", path=log,
                           freeze_path=tmp_path / "none.json", confirm_run=True)
    aid = d4.log_pool_access("dev", analysis="x", model_id="m", seeds=[1], reason="r", subjects_sha256="h", path=log)
    assert aid and d4.count_pool_accesses("dev", log) == 1 and d4.count_pool_accesses("confirm", log) == 0


def test_planned_accesses_18():
    assert len(d4.planned_pool_accesses("dev")) == 18
