"""Tests for scripts/make_experiment2_subsets.py on synthetic data (no MIMIC data touched)."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_experiment2_subsets",
                                              ROOT / "scripts" / "make_experiment2_subsets.py")
mes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mes)

PREV = dict(zip(mes.LABEL_KEYS, (0.20, 0.19, 0.05, 0.11, 0.03, 0.02, 0.03, 0.22, 0.34, 0.23, 0.01, 0.07, 0.04, 0.29)))


def synthetic(seed=0, n_train=600, n_val_official=60, n_val_carve=180):
    rng = np.random.default_rng(seed)
    rows, sid, subj = [], 90_000_000, 19_000_000
    groups = [("train", "train", "official", n_train), ("val", "val", "official", n_val_official),
              ("val", "train", "train_carveout", n_val_carve)]
    for split, official, source, n_pat in groups:
        for _ in range(n_pat):
            subj += 1
            m = int(rng.choice([1, 1, 1, 2, 2, 3, 4, 6, 9]))
            for _ in range(m):
                sid += 1
                row = {"subject_id": subj, "study_id": sid, "split": split, "official_split": official,
                       "split_source": source, "view_position": rng.choice(["PA", "AP"], p=[0.4, 0.6]),
                       "study_has_lateral": bool(rng.random() < 0.5)}
                for k in mes.LABEL_KEYS:
                    pos = rng.random() < PREV[k]
                    row[f"label_{k}"] = int(pos)
                    row[f"raw_label_{k}"] = 1.0 if pos else rng.choice([0.0, -1.0, np.nan], p=[0.3, 0.1, 0.6])
                rows.append(row)
    manifest = pd.DataFrame(rows)
    train_subj = manifest.loc[manifest["split"] == "train", "subject_id"].unique()
    perm = rng.permutation(len(train_subj))
    rank = pd.Series(perm + 1, index=train_subj)
    tr = manifest[manifest["split"] == "train"]
    order = pd.DataFrame({"patient_rank": tr["subject_id"].map(rank).to_numpy(),
                          "subject_id": tr["subject_id"].to_numpy(), "study_id": tr["study_id"].to_numpy()})
    return manifest, order


def run(manifest, order, **kw):
    kw = {"val_studies": 150, "fold_swap_iters": 500, "val_swap_iters": 500, **kw}
    return mes.build(manifest, order, **kw)


@pytest.fixture(scope="module")
def data():
    manifest, order = synthetic()
    return manifest, order, run(manifest, order)


def test_deterministic(data):
    manifest, order, first = data
    second = run(manifest, order)
    for key in ("generator", "a6", "val_selection"):
        pd.testing.assert_frame_equal(first[key], second[key])
    assert json.dumps(first["summary"], sort_keys=True) == json.dumps(second["summary"], sort_keys=True)


def test_seed_changes_folds_and_val_but_not_prefix(data):
    manifest, order, first = data
    other = run(manifest, order, seed=123)
    assert set(other["generator"]["study_id"]) == set(first["generator"]["study_id"])  # prefix = frozen order
    a = first["generator"].set_index("study_id")["cv_fold"]
    b = other["generator"].set_index("study_id")["cv_fold"].reindex(a.index)
    assert (a != b).any()
    assert set(other["val_selection"]["study_id"]) != set(first["val_selection"]["study_id"])


def test_generator_prefix_size_and_patient_level(data):
    manifest, order, res = data
    train = manifest[manifest["split"] == "train"]
    gen = res["generator"]
    target = int(round(0.40 * len(train)))
    assert len(gen) >= target
    # minimal: dropping the last patient in order falls below the target
    last = gen.loc[gen["patient_order_rank"].idxmax(), "subject_id"]
    assert len(gen) - (gen["subject_id"] == last).sum() < target
    # patient-complete
    per = train[train["subject_id"].isin(gen["subject_id"])].groupby("subject_id").size()
    assert (gen.groupby("subject_id").size() == per).all()
    # it is a prefix of the frozen order
    ranks = order.groupby("subject_id")["patient_rank"].min().loc[gen["subject_id"].unique()]
    all_ranks = order.groupby("subject_id")["patient_rank"].min().sort_values()
    assert set(ranks.index) == set(all_ranks.index[: len(ranks)])
    assert set(gen["study_id"]) <= set(res["a6"]["study_id"])
    assert res["summary"]["structural_checks"]["generator_nested_in_a6_prefix50"]


def test_folds_partition_patients(data):
    _, _, res = data
    gen = res["generator"]
    assert set(gen["cv_fold"].unique()) == {1, 2, 3, 4, 5}
    assert gen.groupby("subject_id")["cv_fold"].nunique().max() == 1
    pats = gen.groupby("cv_fold")["subject_id"].nunique()
    assert pats.max() - pats.min() <= 1
    studies = gen.groupby("cv_fold").size()
    assert studies.max() - studies.min() <= 0.25 * studies.mean()


def test_val_selection_exact_patient_level_and_stratified(data):
    manifest, _, res = data
    val = manifest[manifest["split"] == "val"]
    vsel = res["val_selection"]
    assert len(vsel) == 150
    assert set(vsel["study_id"]) <= set(val["study_id"])
    per = val[val["subject_id"].isin(vsel["subject_id"])].groupby("subject_id").size()
    assert (vsel.groupby("subject_id").size() == per).all()
    info = res["summary"]["val_selection_subset"]["by_split_source"]
    for src, g in val.groupby("split_source"):
        expected = 150 * len(g) / len(val)
        assert abs(info[src]["selected_studies"] - expected) < 1
        assert (vsel["split_source"] == src).sum() == info[src]["selected_studies"]


def test_hash_verification(tmp_path):
    manifest_path = tmp_path / "manifest.csv"
    order_path = tmp_path / "order.csv"
    manifest_path.write_text("a\n1\n")
    order_path.write_text("b\n2\n")
    good_m = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    good_o = hashlib.sha256(order_path.read_bytes()).hexdigest()
    freeze = tmp_path / "FREEZE.md"
    freeze.write_text(
        "| `download_plan_B/train_subset_manifest.csv` | `%s` |\n\n"
        "## Outputs: primary cohort `locked_cohort/`\n\n| File | SHA-256 |\n|---|---|\n"
        "| `manifest.csv` | `%s` |\n\n## Outputs: sensitivity cohort\n\n| `manifest.csv` | `%s` |\n"
        % (good_o, good_m, "0" * 64))
    assert mes.frozen_hashes_from_freeze_md(freeze) == {"manifest": good_m, "order": good_o}
    got = mes.verify_inputs(manifest_path, order_path, freeze, expected_manifest=good_m, expected_order=good_o)
    assert got == {"manifest": good_m, "order": good_o}
    with pytest.raises(SystemExit):  # FREEZE.md disagrees with hard-coded frozen hash
        mes.verify_inputs(manifest_path, order_path, freeze)
    manifest_path.write_text("a\n9\n")
    with pytest.raises(SystemExit):  # file changed after freeze
        mes.verify_inputs(manifest_path, order_path, freeze, expected_manifest=good_m, expected_order=good_o)


def test_real_freeze_md_matches_hardcoded():
    frozen = mes.frozen_hashes_from_freeze_md(ROOT / "experiments" / "experiment1" / "FREEZE.md")
    assert frozen["manifest"] == mes.FROZEN_MANIFEST_SHA256
    assert frozen["order"] == mes.FROZEN_ORDER_SHA256


def test_load_manifest_label_consistency(tmp_path):
    manifest, _ = synthetic(n_train=30, n_val_official=5, n_val_carve=5)
    path = tmp_path / "m.csv"
    manifest.to_csv(path, index=False)
    assert len(mes.load_manifest(path)) == len(manifest)
    bad = manifest.copy()
    bad.loc[bad.index[0], "label_edema"] = 1 - bad.loc[bad.index[0], "label_edema"]
    bad.to_csv(path, index=False)
    with pytest.raises(SystemExit):
        mes.load_manifest(path)


def test_outputs_and_summary_have_no_row_ids(data, tmp_path):
    manifest, _, res = data
    paths = mes.write_outputs(res, tmp_path, {"manifest": {"path": "m.csv", "sha256": "0" * 64}})
    names = {p.name for p in paths}
    assert {"generator_train_40pct.csv", "a6_train_prefix50.csv", "val_selection_subset.csv",
            "subsets_summary.json", "checksums.sha256"} <= names
    gen = pd.read_csv(tmp_path / "generator_train_40pct.csv")
    assert list(gen.columns) == ["study_id", "subject_id", "patient_order_rank", "cv_fold"]
    text = (tmp_path / "subsets_summary.json").read_text()
    for value in pd.concat([manifest["study_id"], manifest["subject_id"]]).astype(str).unique():
        assert value not in text
    lines = (tmp_path / "checksums.sha256").read_text().splitlines()
    for line in lines[:4]:
        digest, name = line.split("  ")
        assert hashlib.sha256((tmp_path / name).read_bytes()).hexdigest() == digest
