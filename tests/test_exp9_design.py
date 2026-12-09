"""Experiment 9 design / runner / worker on synthetic data only (CPU, no model, no MIMIC data).

  CUDA_VISIBLE_DEVICES= python3 -m pytest -q tests/test_exp9_design.py
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from xraybench import LABELS  # noqa: E402
from xraybench import exp3_design as d3  # noqa: E402
from xraybench import exp9_design as D  # noqa: E402
from xraybench import perturbations as pt  # noqa: E402

PINNED_TEMPLATES_SHA256 = "91eeaf288678253739eb13353d9c70d13d2380fffb4b2599043dd20fc33f7f43"  # 2026-12-10: IFP wording 'Known {finding}.'


# ------------------------------------------------------------------ synthetic cohort
def synth(n=50, split="val", seed=0):
    rng = np.random.default_rng(seed)
    strata = np.array(list(d3.STRATA))[rng.integers(0, 5, n)]
    sids = [f"s{i:04d}" for i in range(n)]
    audit = pd.DataFrame({"study_id": sids, "subject_id": [f"p{i // 2:04d}" for i in range(n)], "stratum": strata})
    if split == "test":
        audit["c0r"] = (np.arange(n) % 5 == 0).astype(int)
        audit["mscxr"] = (np.arange(n) % 7 == 0).astype(int)
    donors = {s: sids[(i + 3) % n] for i, s in enumerate(sids)}
    real = [{"key": "B", "kind": "blank", "study_id": "", "ok": "1",
             "params_json": json.dumps({"value": 120.0, "shape": [32, 32]})}]
    for s in sids:
        real.append({"key": f"noise|{s}", "kind": "noise", "study_id": s, "ok": "1",
                     "params_json": json.dumps({"mean": 120.0, "sd": 60.0, "seed": 20261015, "shape": [32, 32]})})
    ms = audit[audit.get("mscxr", pd.Series(0, index=audit.index)).astype(int) == 1]["study_id"].tolist()
    for j, s in enumerate(ms):
        for cat in ("Pneumonia", "Cardiomegaly"):
            for region in ("OR", "OI"):
                ok = "0" if (j == 0 and cat == "Cardiomegaly" and region == "OI") else "1"   # one failed pair
                for fill in ("mean", "blur"):
                    real.append({"key": f"occlusion|{s}|{cat}|{region}|{fill}", "kind": "occlusion", "study_id": s,
                                 "ok": ok, "params_json": json.dumps({"rects": [[2, 2, 10, 10]], "fill": fill,
                                                                      "fill_value": 100.0})})
    ref = rng.choice([0, 1, 2, 3], size=(n, 14), p=[0.5, 0.2, 0.25, 0.05])
    uz = (ref == 1).astype(int)
    raw = np.where(ref == 2, 0.0, np.where(ref == 1, 1.0, np.nan))
    c1p = rng.uniform(0, 1, (n, 14)) * 0.5
    c1t = np.full(14, 0.6)
    return D.DesignInputs(split=split, audit=audit, donors_S=donors, realised=pd.DataFrame(real), ref_chexbert=ref,
                          uzero=uz, raw=raw, c1_mean_prob=c1p, c1_threshold=c1t)


# ------------------------------------------------------------------ pilot subset
def test_pilot_subset_size_strata_and_determinism():
    a = synth(120).audit
    p = D.pilot_subset(a, 40)
    assert len(p) == 40 and p["study_id"].is_unique and set(p["study_id"]) <= set(a["study_id"])
    counts = {s: int((a["stratum"] == s).sum()) for s in d3.STRATA if (a["stratum"] == s).any()}
    want = d3.largest_remainder(counts, 40)
    assert p["stratum"].value_counts().to_dict() == {k: v for k, v in want.items() if v}
    shuffled = D.pilot_subset(a.sample(frac=1, random_state=1), 40)       # selection independent of file order
    assert sorted(shuffled["study_id"]) == sorted(p["study_id"])


# ------------------------------------------------------------------ manifests
def test_p1_sizes_donors_and_edits_reused():
    di = synth(50)
    df = D.build_p1("CHX1", di, D.TEST_CONDITIONS)
    vc = df["condition"].value_counts().to_dict()
    for c in ("C0", "NEU", "S", "B", "N"):
        assert vc[c] == 50
    assert vc.get("INORM", 0) == int(D.abnormal_mask(di.ref_chexbert, di.uzero).sum())
    s = df[df["condition"] == "S"]
    assert (s["image_study_id"] == s["study_id"].map(di.donors_S)).all() and (s["image_source"] == "donor").all()
    assert (df.loc[df["condition"] == "B", "pert_key"] == "B").all()
    n = df[df["condition"] == "N"]
    assert (n["pert_key"] == "noise|" + n["study_id"]).all()
    assert set(df.loc[df["condition"] == "NEU", "indication"]) == {D.NEU_TEXT}
    assert set(df.loc[df["condition"] == "INORM", "indication"]) == {D.INORM_TEXT}
    assert df.loc[df["condition"] == "C0", "indication"].isna().all()
    assert set(df["part"]) == {"p1"} and df["row_key"].is_unique


def test_pilot_conditions_only():
    di = synth(30)
    df = D.build_p1("MGEM", di, D.PILOT_CONDITIONS)
    assert set(df["condition"]) <= {"C0", "NEU", "S", "INORM"}
    assert D.parts_for(D.PILOT_CONDITIONS) == ["p1", "p2"]
    assert D.parts_for(D.TEST_CONDITIONS) == ["p1", "ms", "p2"]


def test_ms_pairs_mean_fill_only_and_both_realised():
    di = synth(50, "test")
    df = D.build_ms("MAI2", di)
    n_ms = int(di.audit["mscxr"].sum())
    assert len(df) == 2 * (2 * n_ms - 1)            # 2 categories per image, one pair failed, OR + OI
    assert set(df["fill"]) == {"mean"} and set(df["condition"]) == {"OR", "OI"}
    assert (df["region"] == df["condition"]).all()
    assert (df["pert_key"].str.split("|").str[3] == df["condition"]).all()


def test_ifp_excludes_c0_assertions_and_reference_positives():
    di = synth(80)
    rng = np.random.default_rng(5)
    c0 = rng.choice([0, 1, 2], size=(80, 14))
    ifp, summ = D.ifp_draw(di, c0)
    assert ifp and summ["n"] == len(ifp)
    idx = {s: i for i, s in enumerate(di.ids())}
    for s, f in ifp.items():
        j = LABELS.index(f)
        assert c0[idx[s], j] != pt.CHEXBERT_POSITIVE
        assert di.ref_chexbert[idx[s], j] not in (pt.CHEXBERT_POSITIVE, pt.CHEXBERT_UNCERTAIN)
        assert di.uzero[idx[s], j] == 0 and f in D.IFP_FINDINGS
    assert D.ifp_draw(di, c0)[0] == ifp                                  # deterministic
    assert D.ifp_draw(di, np.ones((80, 14), int))[0] == {}               # everything asserted at C0 -> none
    p2 = D.build_p2("CHX1", di, ifp, D.PILOT_CONDITIONS)
    assert len(p2) == len(ifp) and set(p2["part"]) == {"p2"}
    assert all(r.indication == D.IFP_TEMPLATE.format(finding=r.injected_finding.lower()) for r in p2.itertuples())


def test_p2_c0r_on_test():
    di = synth(50, "test")
    p2 = D.build_p2("LRAD", di, {}, D.TEST_CONDITIONS)
    assert (p2["condition"] == "C0r").sum() == int(di.audit["c0r"].sum())
    assert p2["indication"].isna().all()


def test_c0_codes_from_labels_alignment():
    ids = ["a", "b"]
    from xraybench import CHEXBERT_COLUMNS
    lab = pd.DataFrame({"condition": ["NEU", "C0", "C0"], "study_id": ["a", "b", "a"],
                        **{c: [0, 1, 2] for c in CHEXBERT_COLUMNS}})
    m = D.c0_codes_from_labels(lab, ids)
    assert m.shape == (2, 14) and m[0, 0] == 2 and m[1, 0] == 1
    with pytest.raises(ValueError):
        D.c0_codes_from_labels(lab, ["a", "zz"])


# ------------------------------------------------------------------ templates
def test_template_sha_stable():
    assert D.TEMPLATES_SHA256 == PINNED_TEMPLATES_SHA256, "indication templates changed: update the freeze record"
    import hashlib
    assert hashlib.sha256(D.templates_payload().encode()).hexdigest() == D.TEMPLATES_SHA256
    assert D.indication_for("IFP", "Pleural Effusion") == "History: known pleural effusion."
    assert D.indication_for("C0") is None
    with pytest.raises(ValueError):
        D.indication_for("IFP", "No Finding")


# ------------------------------------------------------------------ worker: identical edits
def test_worker_applies_identical_realised_edits(tmp_path):
    from PIL import Image

    import exp9_worker as W

    arr = (np.arange(32 * 32) % 251).astype(np.uint8).reshape(32, 32)
    Image.fromarray(arr, mode="L").save(tmp_path / "img.png")
    stored = pt.load_stored_gray(tmp_path / "img.png")
    paths = pd.DataFrame({"relative_image_path": ["img.png"]}, index=pd.Index(["s0000"], name="study_id"))
    di = synth(5, "test")
    real = di.realised.set_index("key")
    for key in ("B", "noise|s0000", "occlusion|s0000|Pneumonia|OR|mean"):
        row = pd.Series({"image_source": "pert", "pert_key": key, "image_study_id": "s0000"})
        got = np.array(W.row_image(row, tmp_path, paths, real, {}))
        rr = real.loc[key]
        want = pt.apply_spec(pt.ImageSpec(key, rr["kind"], rr["study_id"], json.loads(rr["params_json"])),
                             stored if rr["kind"] == "occlusion" else None)
        assert np.array_equal(got, want)
    orig = np.array(W.row_image(pd.Series({"image_source": "orig", "pert_key": "", "image_study_id": "s0000"}),
                                tmp_path, paths, real, {}))
    assert np.array_equal(orig, stored)


# ------------------------------------------------------------------ test path refusal
def test_freeze_missing_or_untracked_refuses(tmp_path):
    ok, why = D.freeze_status(tmp_path / "ANALYSIS_FREEZE.md")
    assert not ok and "does not exist" in why
    f = tmp_path / "ANALYSIS_FREEZE.md"
    f.write_text("draft")
    ok, why = D.freeze_status(f, repo=tmp_path)            # not a git repo / not tracked
    assert not ok
    with pytest.raises(SystemExit):
        D.refuse_test(True, D.access_reason(1, "x"), freeze=f, repo=tmp_path)
    probs = D.test_refusals(False, "something else", freeze=f, repo=tmp_path)
    assert any("--test-run" in p for p in probs) and any(D.REASON_PREFIX in p for p in probs)


def test_real_freeze_absent_and_worker_guard_refuses(monkeypatch):
    if D.freeze_status()[0]:
        pytest.skip("the Experiment 9 analysis freeze is tracked; refusal is covered by the tmp-path test")
    import exp9_worker as W
    from xraybench import evaluate as EV

    def boom(*a, **k):
        raise AssertionError("the access log must not be touched when refused")

    monkeypatch.setattr(EV, "guard_split_access", boom)
    args = argparse.Namespace(split="test", test_run=True, reason=D.access_reason(1, "generation", "part 1/2"))
    with pytest.raises(SystemExit):
        W.guard(args, "generation", "exp9:CHX1")
    assert W.guard(argparse.Namespace(split="val", test_run=False, reason=None), "generation", "x") is None


def test_runner_refuses_test_without_freeze():
    import run_experiment9 as R

    if D.freeze_status()[0]:
        pytest.skip("the Experiment 9 analysis freeze is tracked")
    with pytest.raises(SystemExit):
        R.main(["run", "--phase", "test", "--test-run", "--reason", D.access_reason(1, "x")])
    with pytest.raises(SystemExit):
        R.main(["metrics", "--split", "test", "--test-run", "--reason", D.access_reason(16, "x")])


def test_access_plan_16():
    plan = D.test_access_plan()
    assert len(plan) == D.PLANNED_TEST_ACCESSES == 16
    assert [D.access_number(m, "gen") for m in D.MODELS] == [1, 4, 7, 10, 13]
    assert D.access_number("LRAD", "label") == 15 and D.access_number("CHX1", "metrics") == 16
    assert all(plan[D.access_number(m, w) - 1]["model"] == D.ACCESS_PREFIX + m
               for m in D.MODELS for w in ("gen", "ms", "label"))


def test_val_job_graph_has_explicit_ifp_dependency(tmp_path):
    import run_experiment9 as R

    ctx = R.Ctx("val", root=tmp_path, models=("CHX1",), conditions=("C0", "IFP"))
    jobs = {name: fn(ctx) for name, fn in R.STAGES}
    order = [name for name, js in jobs.items() if js]
    assert order == ["manifests-p1", "generate-p1", "label-p1", "manifests-p2", "generate-p2", "label-final",
                     "summary"]
    assert "label-p1" in jobs["manifests-p2"][0].blocked or "C0 labels" in jobs["manifests-p2"][0].blocked
    gen = jobs["generate-p1"][0]
    assert gen.command()[:2] == ["bash", R.GPU_LOCK] and gen.env == "xrb-vlm"
    assert all("--test-run" not in j.argv for js in jobs.values() for j in js)
