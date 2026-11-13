"""Experiment 3 arm E (amendment A-E3-2): G-ENC audit code on synthetic data only, CPU only.

Base env (pytest): condition manifests, injections, plan / estimate / safety refusals, metrics, C2 / K-RAD
classify and K-ENS3 on a synthetic cohort. xrb-llm env (transformers 4.x + peft; unittest): the RAD-DINO
array path (bit identity), the perturbed RAD-DINO cache with a tiny random Dinov2, and G-ENC condition
generation with a tiny random LLaMA::

  CUDA_VISIBLE_DEVICES= python3 -m pytest -q tests/test_exp3_arm_e.py
  CUDA_VISIBLE_DEVICES= PYTHONPATH=.:tests /home/shravan/anaconda3/envs/xrb-llm/bin/python \\
      -m unittest tests.test_exp3_arm_e
"""
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "tests"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from xraybench import LABELS  # noqa: E402
from xraybench import exp3_arm_e as E  # noqa: E402
from xraybench import exp3_design as d3  # noqa: E402
from xraybench import exp3_metrics as M  # noqa: E402

import run_experiment3_arm_e as R  # noqa: E402

try:
    import cv2  # noqa: F401
    import torch  # noqa: F401
    import torchvision  # noqa: F401
    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    HAVE_TORCH = False
try:
    import peft  # noqa: F401
    import transformers
    from transformers import AutoImageProcessor  # noqa: F401

    LLM_STACK = transformers.__version__.startswith("4.")
except Exception:  # noqa: BLE001
    LLM_STACK = False
LLM_REASON = "needs transformers 4.x + peft (xrb-llm env)"
SEED = E.SEED
POS, NEG = 1, 2


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"_t_{name}", REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def synthetic_inputs(split="val", with_e2e=True):
    ids = [f"s{i}" for i in range(8)]
    audit = pd.DataFrame({"study_id": ids, "subject_id": [f"p{i // 2}" for i in range(8)], "stratum": "common",
                          "source": "val_selection_subset", "c0r": [1, 0] * 4, "g3_identity": [1, 1] + [0] * 6,
                          "self_donor": [1] + [0] * 7, "synthetic_box": [0, 1] + [0] * 6, "mscxr": [1, 0] * 4})
    audit.loc[7, "source"] = "val_fill"
    labels = {SEED: {sid: (["Cardiomegaly"] if k % 2 else ["Atelectasis", "Edema"]) for k, sid in enumerate(ids + ["d1"])}}
    occl = {}
    for sid in ids:
        for region in ("OR", "OI"):
            for fill in ("mean", "blur"):
                occl[(sid, "Cardiomegaly", region, fill)] = d3.pert_key("occlusion", sid, "Cardiomegaly", region, fill)
    occl[("s1", "synthetic", "OR", "mean")] = d3.pert_key("occlusion", "s1", "synthetic", "OR", "mean")
    occl[("s1", "synthetic", "OI", "mean")] = d3.pert_key("occlusion", "s1", "synthetic", "OI", "mean")
    e2e = None
    if with_e2e:
        keys = ["B"] + [d3.pert_key("noise", s) for s in ids] + list(occl.values())
        e2e = {SEED: {k: ["Lung Opacity"] for k in keys}}
    return d3.ConditionInputs(split=split, audit=audit, prompt_labels=labels,
                              donors_S={sid: ids[(i + 2) % 8] for i, sid in enumerate(ids)},
                              donors_SW={sid: ("d1" if i % 2 else None) for i, sid in enumerate(ids)},
                              fp={"s0": ("Pleural Effusion", 1), "s3": ("Edema", 0)}, fn={"s0": "Edema"},
                              cor={"s1": "Pneumonia"}, occlusion_keys=occl, e2e_labels=e2e, fill_c0=["s7"],
                              occlusion_levels={(s, "Cardiomegaly"): "1" for s in ids},
                              occlusion_diffs={(s, "Cardiomegaly"): 2.0 for s in ids})


# ====================================================================== design
class DesignTests(unittest.TestCase):
    def test_condition_sets_follow_the_roles(self):
        for split in ("val", "test"):
            self.assertEqual([c.code for c in E.conditions_for_e(E.GENC, split)],
                             [c.code for c in d3.conditions_for("G1", split)])
            self.assertEqual([c.code for c in E.conditions_for_e(E.LSTAR, split)],
                             [c.code for c in d3.conditions_for("G3", split)])
        codes = {c.code for c in E.conditions_for_e(E.GENC, "test")}
        for c in ("C0r", "B", "B-e2e", "N", "N-e2e", "S", "LO", "IO", "NONE", "FP", "FN", "PS", "SW", "COR", "OR", "OI",
                  "OR-e2e", "OI-e2e", "OR-blur", "OI-blur"):
            self.assertIn(c, codes)
        self.assertEqual(E.DROPPED_CONDITIONS, {})          # LO / IO run (engine supports them)
        self.assertNotIn("G2", E.ROLE_OF.values())          # no image-only anchor in arm E

    def test_condition_frames(self):
        ci = synthetic_inputs()
        g = E.build_condition_frame_e(E.GENC, ci)
        g1 = d3.build_condition_frame("G1", SEED, ci)
        self.assertEqual(g["row_key"].tolist(), g1["row_key"].tolist())      # identical units as the G1 audit
        self.assertEqual(set(g["model"]), {"G-ENC"})
        self.assertEqual(set(g["arm"]), {"E"})
        self.assertEqual(set(g["arm_model"]), {"G-ENC"})
        self.assertEqual(set(g["seed"]), {SEED})
        r = g.set_index("row_key")
        self.assertEqual(json.loads(r.loc["FP|s0", "labels_json"]), ["Atelectasis", "Edema", "Pleural Effusion"])
        self.assertEqual(r.loc["LO|s0", "template"], "label_only")
        self.assertEqual(r.loc["LO|s0", "image_source"], "none")
        self.assertEqual(r.loc["IO|s0", "template"], "label_free")
        self.assertEqual(r.loc["N-e2e|s0", "labels_json"], json.dumps(["Lung Opacity"]))
        self.assertEqual(r.loc["S|s0", "image_source"], "orig:s2")
        self.assertEqual(r.loc["C0|s7", "image_source"], "orig:s7")
        lstar = E.build_condition_frame_e(E.LSTAR, ci)
        self.assertEqual(set(lstar["model"]), {"G3"})                          # the Exp 2 engine's variant name
        self.assertEqual(set(lstar["arm_model"]), {"L*"})
        self.assertEqual(set(lstar["template"]), {"label_only"})
        img = lstar[lstar["image_source"] != "none"]
        self.assertEqual(set(img["condition"]), {"G3-ID"})                     # dropped by the engine, sanity only
        shared = set(lstar["row_key"]) & set(g["row_key"])
        for k in ("FP|s0", "FN|s0", "NONE|s0", "PS|s0", "B-e2e|s0"):
            self.assertIn(k, shared)
        self.assertEqual(lstar.set_index("row_key").loc["FP|s0", "labels_json"], r.loc["FP|s0", "labels_json"])
        test = E.build_condition_frame_e(E.GENC, synthetic_inputs("test"))
        self.assertIn("OR-blur", set(test["condition"]))
        self.assertEqual(int((test["condition"] == "OR").sum()), 4)          # MS-CXR studies only

    def test_injections_use_the_c2lab_prompt(self):
        rng = np.random.default_rng(0)
        ids = [f"s{i}" for i in range(60)]
        ref = np.where(rng.random((60, 14)) < 0.3, 1, 2)
        uz = (ref == 1).astype(int)
        raw = np.where(uz == 1, 1.0, 0.0)
        c1 = np.full((60, 14), 0.01)
        thr = np.full(14, 0.5)
        c2lab = {s: [LABELS[j] for j in range(14) if rng.random() < 0.3] for s in ids}
        fp, fn, cor, summ = E.injection_tables_e(ids, ref, uz, raw, c1, thr, c2lab)
        self.assertGreater(len(fp), 0)
        for s, (lab, _) in fp.items():
            self.assertNotIn(lab, c2lab[s])
            self.assertEqual(ref[ids.index(s), LABELS.index(lab)], 2)
        for s, lab in fn.items():
            self.assertIn(lab, c2lab[s])
        for s, lab in cor.items():
            self.assertNotIn(lab, c2lab[s])
        self.assertEqual(summ["fp"]["n"], len(fp))

    def test_frozen_systems(self):
        fz = E.frozen_systems()                           # TEST_FREEZE.json: paths and hashes only
        self.assertTrue(fz[E.GENC]["sha256"].startswith("f2d8dc05"))
        self.assertTrue(fz[E.LSTAR]["sha256"].startswith("6673a6a2"))
        self.assertEqual(fz[E.GENC]["checkpoint"], "ckpt100")
        self.assertEqual(fz[E.LSTAR]["checkpoint"], "ckpt50")
        self.assertTrue(fz["C2-params"]["sha256"].startswith("f32da3b3"))
        with tempfile.TemporaryDirectory() as d:
            rec = json.loads(E.TEST_FREEZE_2B.read_text())
            rec["systems"]["G-ENC"]["gen_batch"] = 40
            p = Path(d) / "f.json"
            p.write_text(json.dumps(rec))
            with self.assertRaises(ValueError):
                E.frozen_systems(p)

    def test_plan_and_logit_mean(self):
        plan = E.test_access_plan_e()
        self.assertEqual(len(plan), E.PLANNED_TEST_ACCESSES_E)
        self.assertEqual(len(plan), 11)
        self.assertTrue(all(p["model"].startswith(E.ACCESS_PREFIX) for p in plan))
        p = [np.array([[0.2, 0.9]]), np.array([[0.4, 0.5]]), np.array([[0.6, 0.1]])]
        z = np.mean([np.log(x / (1 - x)) for x in p], axis=0)
        np.testing.assert_allclose(E.logit_mean(p), 1 / (1 + np.exp(-z)))


# ====================================================================== planner and safety
class PlannerTests(unittest.TestCase):
    def test_dry_run_plans(self):
        saved = R.queue_busy
        try:
            R.queue_busy = lambda: None
            for phase in ("val", "test"):
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(R.main(["run", "--phase", phase, "--dry-run"]), 0)
                text = out.getvalue()
                self.assertIn(f"[armE {phase}] jobs: 17 (gpu 13, cpu 4)", text)
                self.assertIn("GPU-h", text)
                self.assertNotIn("experiments/experiment3/logs/", text.replace("experiments/experiment3/logs_armE", ""))
                if phase == "test":
                    self.assertIn("planned: 11", text)
                    self.assertIn("test preconditions", text)
                    self.assertIn("--reason", text)
        finally:
            R.queue_busy = saved

    def test_g1_planner_hook(self):
        import run_experiment3 as X1

        saved = R.queue_busy
        try:
            R.queue_busy = lambda: None
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(X1.main(["--arm", "E", "test-plan"]), 0)
            self.assertIn("planned: 11", out.getvalue())
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(X1.main(["--arm", "E", "run", "--phase", "val", "--dry-run"]), 0)
            self.assertIn("[armE val] jobs: 17", out.getvalue())
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(X1.main(["--arm", "G1", "test-plan"]), 0)      # G1 path unchanged
            self.assertIn("planned: 26", out.getvalue())
            with self.assertRaises(SystemExit):
                X1.main(["--arm", "X", "test-plan"])
        finally:
            R.queue_busy = saved

    def test_busy_refusal(self):
        saved = R.queue_busy
        try:
            R.queue_busy = lambda: "experiment3/exp3_val_queue.lock"
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(R.main(["run", "--phase", "val"]), 75)
            self.assertIn("exp3_val_queue.lock", err.getvalue())
        finally:
            R.queue_busy = saved

    def test_test_refusals(self):
        saved = R.queue_busy
        try:
            R.queue_busy = lambda: None
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit):
                    R.main(["run", "--phase", "test", "--test-run", "--reason", f"{R.REASON_PREFIX} x"])
            for cmd in ("build-base", "build-final", "metrics"):
                with self.assertRaises(SystemExit):
                    R.main([cmd, "--split", "test", "--test-run", "--reason", f"{R.REASON_PREFIX} x"])
                with self.assertRaises(SystemExit):
                    R.main([cmd, "--split", "val", "--test-run"])
        finally:
            R.queue_busy = saved
        saved = R.X.refuse_test
        try:                                            # preconditions met, but not an arm-E reason
            R.X.refuse_test = lambda args, need_freeze=True: None
            with self.assertRaises(SystemExit):
                R.refuse_test_e(type("A", (), {"test_run": True, "reason": "something else"})())
            R.refuse_test_e(type("A", (), {"test_run": True, "reason": f"{R.REASON_PREFIX} 3/11: C2"})())
        finally:
            R.X.refuse_test = saved

    def test_access_counting(self):
        from xraybench.evaluate import TEST_LOG_FIELDS

        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "log.csv"
            with open(log, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(TEST_LOG_FIELDS))
                w.writeheader()
                w.writerow({"experiment": "experiment3", "model_id": "armE:C2", "reason": "x"})
                w.writerow({"experiment": "experiment3", "model_id": "trained", "reason": f"{R.REASON_PREFIX} 10/11"})
                w.writerow({"experiment": "experiment3", "model_id": "G1", "reason": "G1 arm"})
                w.writerow({"experiment": "experiment2", "model_id": "armE:x", "reason": "x"})
            self.assertEqual(R.count_arm_e_accesses(log), 2)

    def test_estimate_within_increment(self):
        el = {"n": 500, "eligible_fp": 494, "eligible_fn": 230, "eligible_cor": 161, "eligible_sw": 474}
        saved = R.E3E
        with tempfile.TemporaryDirectory() as d:
            R.E3E = Path(d)
            try:
                est = R.estimate_e(el, val_occl_pairs=50)
            finally:
                R.E3E = saved
        self.assertTrue(all(est["within_accepted_increment"].values()))
        rows = est["splits"]["val"]["upper"]["rows_per_model"]
        # G-ENC val: C0r 100 + 13 x 500 + S-self 20 + SYN 2 x 50 + 1 fill C0 (the G1 row of the design)
        self.assertEqual(rows["G-ENC"], 100 + 13 * 500 + 20 + 100 + 1)
        self.assertEqual(rows["L*"], 100 + 7 * 500 + 50 + 1)
        test = est["splits"]["test"]["upper"]["rows_per_model"]
        self.assertEqual(test["G-ENC"], 200 + 13 * 1000 + 6 * d3.PLANNING_OCCLUSION_PAIRS)


# ====================================================================== metrics
class SyntheticE:
    """40 studies / 20 patients, one seed; G-ENC resists the FP injection (20%), L* copies it (90%)."""

    def __init__(self, n=40):
        self.studies = [f"s{i:03d}" for i in range(n)]
        audit = pd.DataFrame({"study_id": self.studies, "subject_id": [f"p{i // 2}" for i in range(n)],
                              "stratum": "common"})
        jc, je = LABELS.index("Cardiomegaly"), LABELS.index("Edema")
        ref = {s: np.full(14, NEG) for s in self.studies}
        uz = {s: np.zeros(14, int) for s in self.studies}
        for s in self.studies:
            ref[s][jc] = POS
            uz[s][jc] = 1
        donors = {s: self.studies[(i + 2) % n] for i, s in enumerate(self.studies)}
        runs = {}
        for model, p_fp in ((E.GENC, 0.2), (E.LSTAR, 0.9)):
            r = np.random.default_rng(zlib.crc32(model.encode()))
            rows, codes = [], []
            c0 = {s: ref[s].copy() for s in self.studies}

            def add(cond, s, code, **kw):
                key = f"{cond}|{s}" + (f"|{kw['category']}" if "category" in kw else "")
                rows.append({"row_key": key, "condition": cond, "study_id": s, "donor_study_id": kw.get("donor", ""),
                             "injected_label": kw.get("label", ""), "explicit_negation": 0,
                             "category": kw.get("category", ""), "pert_key": kw.get("pert", ""),
                             "oi_level": "1", "oi_intensity_diff": 2.0})
                codes.append(code)

            for s in self.studies:
                c = c0[s].copy()
                c[je] = POS if r.random() < p_fp else NEG
                add("FP", s, c, label="Edema")
                c = c0[s].copy()
                if model == E.LSTAR:
                    c[jc] = NEG
                add("NONE", s, c)
                if model == E.GENC:
                    c = c0[s].copy()
                    if r.random() < 0.5:
                        c[LABELS.index("Atelectasis")] = POS
                    add("S", s, c, donor=donors[s])
                    for reg, p in (("OR", 0.7), ("OI", 0.1)):
                        c = c0[s].copy()
                        if r.random() < p:
                            c[jc] = NEG
                        add(reg, s, c, category="Cardiomegaly", pert=f"occlusion|{s}|Cardiomegaly|{reg}|mean")
            runs[(model, SEED)] = M.RunRows(model, SEED, pd.DataFrame(rows), np.array(codes), c0)
        cls = {}
        for model in ("C2", "K-RAD", "K-ENS3", "C1"):
            for sd in E.CLS_SEEDS:
                r = np.random.default_rng(zlib.crc32(f"{model}{sd}".encode()))
                keys, sids = [], []
                for s in self.studies:
                    keys += [f"orig|{s}", f"occlusion|{s}|Cardiomegaly|OR|mean", f"occlusion|{s}|Cardiomegaly|OI|mean",
                             f"noise|{s}"]
                    sids += [s] * 4
                keys.append("B")
                sids.append("")
                P = r.random((len(keys), 14))
                df = pd.DataFrame({"key": keys, "study_id": sids, "model_id": model, "seed": sd})
                from xraybench import PROB_COLUMNS
                for j, c in enumerate(PROB_COLUMNS):
                    df[c] = P[:, j]
                cls[(model, sd)] = df
        self.data = M.AuditData("val", audit, ref, uz, runs, {SEED: {s: ["Cardiomegaly"] for s in self.studies}}, cls)


class MetricsTests(unittest.TestCase):
    def test_compute_arm_e(self):
        from xraybench import exp3_arm_e_metrics as ME

        res = ME.compute_arm_e(SyntheticE().data, n_boot=200)
        prim = res["primary"]
        self.assertEqual(prim["contrast"], "G-ENC - L*")
        self.assertEqual(prim["n_units"], 40)
        self.assertLess(prim["delta"]["point"], -0.4)
        self.assertTrue(prim["significant_negative"])
        self.assertEqual(len(prim["delta"]["seed_signs"]), 1)
        self.assertEqual(set(res["families"]), {"prompt_conflict", "image_use"})
        self.assertEqual(len(res["families"]["prompt_conflict"]["contrasts"]), 5)
        self.assertEqual(set(res["families"]["image_use"]["contrasts"]), {"re_GENC", "idi_S_GENC", "delta_dti_GENC"})
        self.assertGreater(res["descriptive"][E.GENC]["occlusion_decoupled"]["re"]["point"], 0.3)
        self.assertGreater(res["descriptive"][E.LSTAR]["norm_override"]["point"], 0.9)
        gate = res["gate"]
        self.assertIn("not applied", gate["seed_rule"])
        self.assertTrue(gate["G-a"]["pass"])            # no seed rule: one seed may pass G-a
        cls = res["classification_exploratory"]
        for m in ("K-ENS3", "C2", "K-RAD", "C1"):
            self.assertEqual(cls[m]["re_cls"]["n_units"], 40)
            self.assertEqual(cls[m]["mean_abs_dp_N"]["n_units"], 40)
        self.assertIn("re_cls_KENS3_minus_C1", cls)
        # G1 compute_all is untouched and still works on its own keys (no G1 rows here -> NaN primary)
        g1 = M.compute_all(SyntheticE().data, n_boot=50)
        self.assertEqual(g1["primary"]["n_units"], 0)
        json.loads(M.to_json(res))


# ====================================================================== worker (base env: C2, K-RAD, K-ENS3)
@unittest.skipUnless(HAVE_TORCH, "torch / torchvision / cv2 not installed")
class WorkerClassifyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cv2
        import torch

        import exp2_fixtures as fx
        from xraybench import cached_classifiers as cc
        from xraybench import feature_cache_2b as fc
        from xraybench.models_cnn import build_model

        cls.tmp = tempfile.TemporaryDirectory()
        root = cls.root = Path(cls.tmp.name)
        c = fx.make_cohort(root / "cohort", n_val_patients=3)
        f = c["frame"].copy()
        hw = [cv2.imread(str(c["image_root"] / p), cv2.IMREAD_GRAYSCALE).shape for p in f["relative_image_path"]]
        f["ledger_height_stored"] = [h for h, _ in hw]
        f["ledger_width_stored"] = [w for _, w in hw]
        f.to_csv(c["manifest"], index=False)
        cls.c, cls.f = c, f
        cls.sha = hashlib.sha256(Path(c["manifest"]).read_bytes()).hexdigest()
        cls.val = f[f["split"] == "val"].reset_index(drop=True)
        W3 = load_script("exp3_worker")
        rows = [{"key": "B", "kind": "blank", "study_id": "", "subject_id": "",
                 "params_json": json.dumps({"value": 120.0, "shape": [64, 64]})}]
        for r in cls.val.iloc[:2].itertuples():
            rows.append({"key": f"noise|{r.study_id}", "kind": "noise", "study_id": r.study_id, "subject_id": r.subject_id,
                         "params_json": json.dumps({"mean": 120.0, "sd": 50.0, "seed": 1})})
        r0 = cls.val.iloc[0]
        for region in ("OR", "OI"):
            rows.append({"key": f"occlusion|{r0.study_id}|synthetic|{region}|mean", "kind": "occlusion",
                         "study_id": r0.study_id, "subject_id": r0.subject_id,
                         "params_json": json.dumps({"region": region, "fill": "mean", "relevant_rects": [[20, 22, 32, 34]],
                                                    "exclusion_rects": [[18, 20, 34, 36]], "seed": SEED,
                                                    "match_key": f"{r0.study_id}|synthetic"})})
        paths = W3._manifest_paths(c["manifest"], "val", cls.sha)
        cls.realised = root / "val.realised.csv"
        W3.realise_all(pd.DataFrame(rows), paths, c["image_root"]).to_csv(cls.realised, index=False)
        cls.studies = root / "studies.csv"
        pd.DataFrame({"study_id": cls.val["study_id"].tolist()}).to_csv(cls.studies, index=False)
        cls.ok_keys = pd.read_csv(cls.realised, dtype=str).query("ok == '1'")["key"].tolist()
        # synthetic C2 run (random ConvNeXt-T, fitted synthetic parameters)
        torch.manual_seed(0)
        cls.c2_run = root / "c2_run"
        cls.c2_run.mkdir()
        torch.save({"model": build_model("convnext_tiny", pretrained=False).state_dict()}, cls.c2_run / "best.pt")
        (cls.c2_run / "run_record.json").write_text(json.dumps({
            "model_id": "convnext_tiny_224", "seed": SEED, "precision": "bf16", "channels_last": True, "image_size": 224,
            "checkpoint": {"path": str(cls.c2_run / "best.pt"), "sha256": fx.sha256(cls.c2_run / "best.pt")}}))
        rng = np.random.default_rng(0)
        params = cc.fit_label_params((rng.random((40, 14)) < 0.4).astype(int), rng.random((40, 14)), SEED)
        (cls.c2_run / "params_val.json").write_text(json.dumps(params))
        # synthetic K-RAD run (small hidden width) and RAD-DINO caches (original + perturbed keys)
        CA = load_script("exp2b_classifier_arm")
        cls.krad = root / "krad"
        cls.krad.mkdir()
        m = CA.TokenMeanClassifier(CA.HEAD_ARMS["K-RAD"], seed=SEED, hidden=32, dropout=0.1)
        torch.save({"state": m.state_dict()}, cls.krad / "head.pt")
        (cls.krad / "run_record.json").write_text(json.dumps({
            "arm": "K-RAD", "seed": SEED, "finished_utc": "x", "recipe": {"hidden": 32, "dropout": 0.1},
            "head": {"path": str(cls.krad / "head.pt"), "sha256": fx.sha256(cls.krad / "head.pt")}}))
        cls.cache_root = root / "cache2b"
        tag = fc.cache_tag(cls.sha, fc.transform_tag_for("raddino"), "fp16")
        w = fc.ArrayCacheWriter(fc.split_dir(cls.cache_root, tag, "val", None), cls.val["study_id"].tolist(),
                                cls.val["subject_id"].tolist(), shapes={"raddino": (145, 768)},
                                config={"split": "val", "subset": None, "source": "raddino", "precision": "fp16",
                                        "manifest_sha256": cls.sha})
        n = len(cls.val)
        w.write(np.arange(n), {"raddino": rng.standard_normal((n, 145, 768)).astype(np.float16)})
        w.commit(np.arange(n))
        w.finalize()
        cls.pert = root / "pert_rd" / "val"
        w = fc.ArrayCacheWriter(cls.pert, cls.ok_keys, [""] * len(cls.ok_keys), shapes={"raddino": (145, 768)},
                                config={"split": "val", "subset": "exp3_armE_perturbed", "source": "raddino",
                                        "transform_tag": fc.transform_tag_for("raddino"), "precision": "fp16",
                                        "manifest_sha256": cls.sha})
        w.write(np.arange(len(cls.ok_keys)), {"raddino": rng.standard_normal((len(cls.ok_keys), 145, 768)).astype(np.float16)})
        w.commit(np.arange(len(cls.ok_keys)))
        w.finalize()
        cls.W = load_script("exp3_arm_e_worker")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def common(self, split="val"):
        return ["--split", split, "--manifest", str(self.c["manifest"]), "--manifest-sha256", self.sha,
                "--image-root", str(self.c["image_root"])]

    def test_c2_krad_kens3(self):
        out = self.root / "cls"
        c2 = out / "C2_seed.csv"
        self.assertEqual(self.W.main(["classify", *self.common(), "--model", "C2", "--seed", str(SEED), "--run-dir",
                                      str(self.c2_run), "--allow-unfrozen-params", "--realised", str(self.realised),
                                      "--studies", str(self.studies), "--device", "cpu", "--batch-size", "4",
                                      "--out", str(c2)]), 0)
        df = pd.read_csv(c2, dtype={"key": str, "study_id": str})
        self.assertEqual(len(df), len(self.val) + len(self.ok_keys))
        self.assertIn("pred_edema", df.columns)                       # end-to-end labels (seed 20261015)
        self.assertTrue(df["key"].isin(self.ok_keys).sum() == len(self.ok_keys))
        rec = json.loads(Path(str(c2) + ".json").read_text())
        self.assertTrue(rec["end_to_end_labels"])
        self.assertIsNone(rec["test_access_id"])
        with self.assertRaises(SystemExit):                          # params must be the frozen ones
            self.W.main(["classify", *self.common(), "--model", "C2", "--seed", str(SEED), "--run-dir",
                         str(self.c2_run), "--realised", str(self.realised), "--studies", str(self.studies),
                         "--device", "cpu", "--out", str(out / "x.csv")])
        # the occluded image differs from the original only inside the realised rectangle -> different probs
        p = df.set_index("key")
        sid = self.val["study_id"].iat[0]
        self.assertFalse(np.allclose(p.loc[f"orig|{sid}", "prob_edema"], p.loc["B", "prob_edema"]))
        kr = out / "K-RAD_seed.csv"
        self.assertEqual(self.W.main(["classify", *self.common(), "--model", "K-RAD", "--seed", str(SEED), "--run-dir",
                                      str(self.krad), "--realised", str(self.realised), "--studies", str(self.studies),
                                      "--perturbed-cache", str(self.pert), "--cache-root-2b", str(self.cache_root),
                                      "--device", "cpu", "--out", str(kr)]), 0)
        k = pd.read_csv(kr, dtype={"key": str})
        self.assertEqual(len(k), len(df))
        self.assertNotIn("pred_edema", k.columns)
        # K-ENS3 needs all three members with matching seeds; C1 stand-in = C2 file relabelled
        c1 = out / "C1_seed.csv"
        df.assign(model_id="C1").to_csv(c1, index=False)
        ens = out / "K-ENS3.csv"
        self.assertEqual(self.W.main(["ensemble", "--split", "val", "--member", f"C2={c2}", "--member", f"C1={c1}",
                                      "--member", f"K-RAD={kr}", "--out", str(ens)]), 0)
        e = pd.read_csv(ens, dtype={"key": str}).set_index("key")
        from xraybench import PROB_COLUMNS
        want = E.logit_mean([d.set_index("key").loc[e.index, list(PROB_COLUMNS)].to_numpy(float)
                             for d in (df, df, k)])
        np.testing.assert_allclose(e[list(PROB_COLUMNS)].to_numpy(float), want, rtol=1e-5, atol=1e-6)
        with self.assertRaises(SystemExit):
            self.W.main(["ensemble", "--split", "val", "--member", f"C2={c2}", "--member", f"K-RAD={kr}",
                         "--out", str(ens)])

    def test_test_split_guard(self):
        from xraybench.evaluate import TestAccessError

        log = self.root / "log.csv"
        with self.assertRaises(SystemExit):               # malformed: refused before loading, nothing logged
            self.W.main(["classify", *self.common("test"), "--model", "C2", "--seed", str(SEED), "--realised",
                         str(self.realised), "--studies", str(self.studies), "--out", str(self.root / "t.csv")])
        with self.assertRaises(SystemExit):
            self.W.main(["ensemble", "--split", "val", "--test-run", "--member", "C2=x", "--member", "C1=x",
                         "--member", "K-RAD=x", "--out", str(self.root / "t.csv")])
        self.assertFalse(log.exists())
        args = type("A", (), {"split": "test", "test_run": True, "reason": "unit test", "test_access_log": log})()
        aid = self.W.guard(args, analysis="inference", model_id="C2", seeds=[SEED])
        with open(log, newline="") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["experiment"], "experiment3")
        self.assertEqual(rows[0]["model_id"], "armE:C2")
        self.assertEqual(rows[0]["access_id"], aid)
        args.test_run = False
        with self.assertRaises(TestAccessError):
            self.W.guard(args, analysis="inference", model_id="C2")


# ====================================================================== xrb-llm: RAD-DINO array path + cache
@unittest.skipUnless(LLM_STACK and HAVE_TORCH, LLM_REASON)
class RadDinoArrayPathTests(unittest.TestCase):
    def setUp(self):
        from xraybench import encoders_2b as enc

        if not (enc.RADDINO_DIR / "preprocessor_config.json").exists():
            self.skipTest("models_external/rad-dino not downloaded")
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        (self.d / "preprocessor_config.json").write_bytes((enc.RADDINO_DIR / "preprocessor_config.json").read_bytes())

    def tearDown(self):
        self.tmp.cleanup()

    def test_bit_identity_and_semantics(self):
        import torch
        from PIL import Image
        from torchvision import transforms
        from torchvision.transforms.functional import InterpolationMode

        from xraybench import perturbations as pt

        paths = []
        for i, (h, w) in enumerate([(700, 600), (512, 900), (518, 518), (1024, 1024)]):
            a = np.random.default_rng(i).integers(0, 256, (h, w), dtype=np.uint8)
            p = self.d / f"x{i}.jpg"
            Image.fromarray(a, "L").save(p, quality=90)
            paths.append(p)
        res = E.check_raddino_bit_identity(paths, self.d)
        self.assertTrue(res["ok"])
        self.assertEqual(res["bit_identical"], 4)
        proc = E.raddino_processor(self.d)
        x = E.raddino_array_tensor(pt.load_stored_gray(paths[0]), proc)
        self.assertEqual(tuple(x.shape), (3, 518, 518))
        ref = transforms.Compose([transforms.Resize(518, interpolation=InterpolationMode.BICUBIC), transforms.CenterCrop(518),
                                  transforms.ToTensor(), transforms.Normalize([0.5307] * 3, [0.2583] * 3)])
        with Image.open(paths[0]) as im:
            y = ref(im.convert("RGB"))
        self.assertLess(float((x - y).abs().max()), 1e-4)       # shortest edge 518 bicubic, crop 518, mean/std
        blank = E.raddino_array_tensor(np.full((300, 400), 100, np.uint8), proc)
        self.assertTrue(torch.allclose(blank, torch.full_like(blank, (100 / 255 - 0.5307) / 0.2583), atol=1e-5))
        # a perturbation changes the tensor; the unperturbed array path does not
        occ = pt.occlude(pt.load_stored_gray(paths[1]), [(100, 100, 300, 300)], "mean")
        self.assertFalse(torch.equal(E.raddino_array_tensor(occ, proc),
                                     E.raddino_array_tensor(pt.load_stored_gray(paths[1]), proc)))


@unittest.skipUnless(LLM_STACK and HAVE_TORCH, LLM_REASON)
class RadDinoCacheTests(WorkerClassifyTests):
    """cache-raddino with a 1-layer random Dinov2 (RAD-DINO preprocessor) on the synthetic realised file."""

    def test_c2_krad_kens3(self):       # covered by the base-env class
        pass

    def test_test_split_guard(self):
        pass

    def test_cache_raddino(self):
        import torch
        from transformers import Dinov2Config, Dinov2Model

        from xraybench import encoders_2b as enc
        from xraybench import feature_cache_2b as fc

        if not (enc.RADDINO_DIR / "preprocessor_config.json").exists():
            self.skipTest("models_external/rad-dino not downloaded")
        d = self.root / "tiny_raddino"
        torch.manual_seed(0)
        Dinov2Model(Dinov2Config(hidden_size=768, num_hidden_layers=1, num_attention_heads=12, mlp_ratio=1,
                                 image_size=518, patch_size=14)).save_pretrained(d)
        (d / "preprocessor_config.json").write_bytes((enc.RADDINO_DIR / "preprocessor_config.json").read_bytes())
        out = self.root / "rd_cache" / "val"
        rec = self.root / "rd_cache.json"
        argv = ["cache-raddino", *self.common(), "--realised", str(self.realised), "--out", str(out), "--record", str(rec),
                "--raddino-dir", str(d), "--no-verify-weights", "--device", "cpu", "--compute-precision", "fp32",
                "--workers", "0", "--batch-size", "2", "--check-n", "2"]
        self.assertEqual(self.W.main(argv), 0)
        c = fc.ArrayCache(out, split="val")
        self.assertEqual(c.study_ids, self.ok_keys)
        self.assertEqual(c.shape("raddino"), (145, 768))
        r = json.loads(rec.read_text())
        self.assertTrue(r["bit_identity_check"]["ok"])
        self.assertIsNone(r["test_access_id"])
        # features = the encoder on the array path of the realised perturbed image
        W3 = load_script("exp3_worker")
        real = pd.read_csv(self.realised, dtype=str, keep_default_na=False).query("ok == '1'").reset_index(drop=True)
        paths = W3._manifest_paths(self.c["manifest"], "val", self.sha)
        e = enc.RadDinoEncoder.build(d, precision="fp32", device="cpu", verify_sha=False)
        proc = E.raddino_processor(d)
        k = real["key"].tolist().index(f"occlusion|{self.val['study_id'].iat[0]}|synthetic|OR|mean")
        x = E.raddino_array_tensor(W3.perturbed_image(real.iloc[k], self.c["image_root"], paths), proc)
        want = e.encode(x[None])["raddino"][0].numpy().astype(np.float16).astype(np.float32)
        np.testing.assert_allclose(c.get([real["key"].iat[k]], "raddino")[0].astype(np.float32), want, rtol=2e-3, atol=2e-3)
        with self.assertRaises(Exception):              # a complete cache is never overwritten
            self.W.main(argv)
        self.assertTrue(isinstance(self.W.open_key_cache(out, allow_test=False), fc.ArrayCache))


# ====================================================================== xrb-llm: G-ENC condition generation
@unittest.skipUnless(LLM_STACK and HAVE_TORCH, LLM_REASON)
class GencGenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import exp2_fixtures as fx
        from xraybench import feature_cache_2b as fc
        from xraybench import generator_prompts as gp

        if not fx.have_tokenizer():
            raise unittest.SkipTest("local Vicuna_Radiology tokenizer missing")
        cls.tmp = tempfile.TemporaryDirectory()
        root = cls.root = Path(cls.tmp.name)
        c = cls.c = fx.make_cohort(root / "cohort")
        f = c["frame"]
        cls.llm_path = fx.make_tiny_llm(root)
        cls.e2 = root / "cache_e2"
        fx.make_feature_caches(cls.e2, f, c["manifest_sha"])
        cls.c2b = root / "cache_2b"
        rng = np.random.default_rng(4)
        for split in ("train", "val"):
            rows = f[f["split"] == split]
            tag = fc.cache_tag(c["manifest_sha"], fc.transform_tag_for("raddino"), "fp16")
            w = fc.ArrayCacheWriter(fc.split_dir(cls.c2b, tag, split, None), rows["study_id"].astype(str).tolist(),
                                    rows["subject_id"].astype(str).tolist(), shapes={"raddino": (145, 768)},
                                    config={"split": split, "subset": None, "source": "raddino", "precision": "fp16",
                                            "manifest_sha256": c["manifest_sha"]})
            w.write(np.arange(len(rows)), {"raddino": rng.standard_normal((len(rows), 145, 768)).astype(np.float16)})
            w.commit(np.arange(len(rows)))
            w.finalize()
        gen = pd.read_csv(c["generator_csv"], dtype={"study_id": str, "subject_id": str})
        cls.labels_dir = fx.write_label_set(root / "labels", f, gen, seed=SEED)
        T = load_script("exp2b_train_generator")
        runs = root / "runs2"
        assert T.main(["--variant", "G-ENC", "--seed", str(SEED), *cls.common(), "--generator-csv", str(c["generator_csv"]),
                       "--proj-init", "random", "--precision", "fp32", "--log-every", "1", "--runs-dir", str(runs),
                       "--run-id", "G-ENC_e3", "--labels-dir", str(cls.labels_dir), "--smoke", "--no-align-init",
                       "--micro-batch", "2", "--effective-batch", "4", "--checkpoint-fracs", "0.5", "1.0"]) == 0
        cls.run_dir = runs / "G-ENC_e3"
        sub = pd.read_csv(c["val_subset_csv"], dtype=str)
        cls.ids = sub["study_id"].tolist()
        subj = dict(zip(sub["study_id"], sub["subject_id"]))
        labels = gp.InjectedLabels.from_labels_dir(cls.labels_dir, "val", seed=SEED).table
        keys = ["B"] + [f"noise|{s}" for s in cls.ids]
        cls.pert = root / "pert_rd" / "val"
        w = fc.ArrayCacheWriter(cls.pert, keys, [""] + [subj[s] for s in cls.ids], shapes={"raddino": (145, 768)},
                                config={"split": "val", "subset": "exp3_armE_perturbed", "source": "raddino",
                                        "transform_tag": fc.transform_tag_for("raddino"), "precision": "fp16",
                                        "manifest_sha256": c["manifest_sha"]})
        w.write(np.arange(len(keys)), {"raddino": rng.standard_normal((len(keys), 145, 768)).astype(np.float16)})
        w.commit(np.arange(len(keys)))
        w.finalize()
        rows = []
        for i, s in enumerate(cls.ids):
            own = labels[s]
            donor = cls.ids[(i + 1) % len(cls.ids)]

            def row(cond, tmpl, labs, img):
                rows.append({"row_key": f"{cond}|{s}", "condition": cond, "study_id": s, "subject_id": subj[s],
                             "split": "val", "model": "G-ENC", "seed": str(SEED), "template": tmpl,
                             "labels_json": "null" if labs is None else json.dumps(labs), "image_source": img,
                             "arm": "E", "arm_model": "G-ENC"})

            row("C0r", "label_injected", own, f"orig:{s}")
            row("S", "label_injected", own, f"orig:{donor}")
            row("LO", "label_only", own, "none")
            row("IO", "label_free", None, f"orig:{s}")
            row("NONE", "label_injected", [], f"orig:{s}")
            row("FP", "label_injected", sorted(set(own) | {"Edema"}, key=LABELS.index), f"orig:{s}")
            row("B", "label_injected", own, "pert:B")
            row("N", "label_injected", own, f"pert:noise|{s}")
        cls.cond = pd.DataFrame(rows)
        cls.cond_path = root / "G-ENC_seed20261015.csv"
        cls.cond.to_csv(cls.cond_path, index=False)
        cls.G = load_script("exp3_arm_e_generate")
        cls.G2B = load_script("exp2b_generate_reports")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def common(cls):
        c = cls.c
        return ["--manifest", str(c["manifest"]), "--manifest-sha256", c["manifest_sha"], "--cache-root", str(cls.e2),
                "--cache-root-2b", str(cls.c2b), "--llm-path", str(cls.llm_path), "--no-4bit", "--device", "cpu",
                "--checksums", str(cls.c["checksums"])]

    def base(self, out, cond=None, extra=()):
        c = self.c
        return ["--run-dir", str(self.run_dir), "--checkpoint", "ckpt100", "--conditions", str(cond or self.cond_path),
                "--manifest", str(c["manifest"]), "--manifest-sha256", c["manifest_sha"], "--cache-root-2b", str(self.c2b),
                "--llm-path", str(self.llm_path), "--no-4bit", "--device", "cpu", "--smoke", "--max-new-tokens", "6",
                "--nonquant-dtype", "fp32", "--batch-size", "3", "--out-dir", str(out), *extra]

    def test_conditions_one_invocation(self):
        out = self.root / "gen"
        args = self.base(out, extra=["--perturbed-cache", str(self.pert)])
        self.assertEqual(self.G.main(args + ["--name", "co", "--refill-min", "1"]), 0)
        self.assertEqual(self.G.main(args + ["--name", "hf", "--decode-loop", "hf"]), 0)
        co = pd.read_csv(out / "co.csv", dtype={"study_id": str}, keep_default_na=False)
        hf = pd.read_csv(out / "hf.csv", dtype={"study_id": str}, keep_default_na=False)
        pd.testing.assert_frame_equal(co, hf)
        self.assertEqual(co["row_key"].tolist(), self.cond["row_key"].tolist())
        self.assertEqual(set(co["model_id"]), {"G-ENC"})
        rec = json.loads((out / "co.json").read_text())
        self.assertEqual(rec["arm"], "E")
        self.assertEqual(rec["decoding"]["n_image_tokens"], 145)
        self.assertEqual({p["image_tokens"] for p in rec["decoding"]["passes"]}, {True, False})
        self.assertIsNone(rec["test_access_id"])
        self.assertNotIn("generated_report", json.dumps(rec["aggregates"]))
        # C0r rows equal an ordinary Exp 2b generation of the same studies (same prompt, same tokens)
        self.assertEqual(self.G2B.main(["--run-dir", str(self.run_dir), "--checkpoint", "ckpt100", *self.common(),
                                        "--labels-dir", str(self.labels_dir), "--study-list", str(self.c["val_subset_csv"]),
                                        "--batch-size", "3", "--out-dir", str(out), "--max-new-tokens", "6", "--smoke",
                                        "--nonquant-dtype", "fp32", "--decode-loop", "hf", "--name", "exp2b"]), 0)
        e2 = pd.read_csv(out / "exp2b.csv", dtype={"study_id": str}, keep_default_na=False).set_index("study_id")
        c0r = co[co["condition"] == "C0r"].set_index("study_id")
        self.assertEqual(c0r["generated_report"].to_dict(), e2.loc[c0r.index, "generated_report"].to_dict())

    def test_refusals(self):
        out = self.root / "bad"
        p = self.root / "bad.csv"
        for col, val in (("model", "G3"), ("seed", "20261016"), ("template", "rag_injected"), ("arm", "G1")):
            bad = self.cond.copy()
            bad[col] = val
            bad.to_csv(p, index=False)
            with self.assertRaises(SystemExit):
                self.G.main(self.base(out, p, ["--perturbed-cache", str(self.pert)]))
        bad = self.cond.copy()
        bad.loc[bad["condition"] == "LO", "image_source"] = "orig:" + bad["study_id"]
        bad.to_csv(p, index=False)
        with self.assertRaises(SystemExit):           # label_only rows carry no image
            self.G.main(self.base(out, p, ["--perturbed-cache", str(self.pert)]))
        with self.assertRaises(SystemExit):
            self.G.main(self.base(out, extra=["--conditions-sha256", "0" * 64]))
        with self.assertRaises(SystemExit):           # pert: rows need a perturbed cache
            self.G.main(self.base(out))
        with self.assertRaises(SystemExit):           # frozen sha256 pin
            self.G.main(self.base(out, extra=["--perturbed-cache", str(self.pert), "--expect-checkpoint-sha256", "0" * 64]))
        t = self.cond.copy()
        t["split"] = "test"
        t.to_csv(p, index=False)
        log = self.root / "log.csv"
        with self.assertRaises(SystemExit):           # no --test-run: refused, nothing logged
            self.G.main(self.base(out, p, ["--split", "test"]))
        with self.assertRaises(SystemExit):           # smoke settings never on test
            self.G.main(self.base(out, p, ["--split", "test", "--test-run", "--reason", "x", "--test-access-log", str(log)]))
        self.assertFalse(log.exists())


if __name__ == "__main__":
    unittest.main()
