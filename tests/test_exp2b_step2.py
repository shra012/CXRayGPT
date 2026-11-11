"""Experiment 2b step 2 (G-ENC / G-FUSE): caches, encoders, lists, probe, generator variants, scripts.

Synthetic data only (``tests/exp2_fixtures``: random JPEGs, synthetic labels and reports, random
feature caches, a tiny random LLaMA with the real tokenizer files), CPU only. The generator and
RAD-DINO tests need the ``xrb-llm`` stack (transformers 4.x + peft) and skip cleanly elsewhere::

  CUDA_VISIBLE_DEVICES= python3 -m pytest -q tests/test_exp2b_step2.py
  CUDA_VISIBLE_DEVICES= PYTHONPATH=.:tests /home/shravan/anaconda3/envs/xrb-llm/bin/python \\
      -m unittest tests.test_exp2b_step2
"""
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import exp2_fixtures as fx
from xraybench import encoders_2b as enc
from xraybench import feature_cache_2b as fc
from xraybench.data import SplitAccessError, load_study_list
from xraybench.visual_features import FeatureCacheError

REPO = Path(__file__).resolve().parents[1]
SEED = 20261015
os.environ.setdefault("HF_HUB_OFFLINE", "1")

try:
    import peft  # noqa: F401
    import transformers

    LLM_STACK = transformers.__version__.startswith("4.")
except Exception:  # noqa: BLE001
    LLM_STACK = False
LLM_OK = LLM_STACK and fx.have_tokenizer()
LLM_REASON = "needs transformers 4.x + peft (xrb-llm env) and the local Vicuna_Radiology tokenizer"

if LLM_OK:
    from xraybench import generator as gm
    from xraybench import generator_2b as g2
    from xraybench import generator_prompts as gp


def load_script(name):
    if str(REPO / "scripts") not in sys.path:
        sys.path.insert(0, str(REPO / "scripts"))
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_array_cache(root: Path, frame: pd.DataFrame, manifest_sha: str, source: str, split: str, *,
                      checkpoint_sha=None, seed=0, subset=None, study_ids=None) -> Path:
    rng = np.random.default_rng(seed)
    rows = frame[frame["split"] == split]
    if study_ids is not None:
        rows = rows[rows["study_id"].astype(str).isin(set(map(str, study_ids)))]
    tag = fc.cache_tag(manifest_sha, fc.transform_tag_for(source, checkpoint_sha), "fp16")
    d = fc.split_dir(root, tag, split, subset)
    cfg = {"split": split, "subset": subset, "source": source, "precision": "fp16", "manifest_sha256": manifest_sha}
    w = fc.ArrayCacheWriter(d, rows["study_id"].astype(str).tolist(), rows["subject_id"].astype(str).tolist(),
                            shapes={source: fc.source_shape(source)}, config=cfg)
    n = len(rows)
    w.write(np.arange(n), {source: rng.standard_normal((n, *fc.source_shape(source))).astype(np.float16)})
    w.commit(np.arange(n))
    w.finalize()
    return d


# ====================================================================== base env
class TestArrayCache(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_roundtrip_resume_and_guards(self):
        ids, subj = ["10", "11", "12"], ["1", "1", "2"]
        cfg = {"split": "val", "source": "raddino", "precision": "fp16", "manifest_sha256": "a" * 64}
        d = self.root / "c"
        w = fc.ArrayCacheWriter(d, ids, subj, shapes={"raddino": (145, 768)}, config=cfg)
        x = np.random.default_rng(0).standard_normal((3, 145, 768)).astype(np.float32)
        w.write([0, 2], {"raddino": x[[0, 2]]})
        w.commit([0, 2])
        self.assertEqual(w.pending_rows().tolist(), [1])
        with self.assertRaises(FeatureCacheError):
            fc.ArrayCacheWriter(d, ids, subj, shapes={"raddino": (145, 768)}, config=cfg | {"precision": "fp32"})
        w2 = fc.ArrayCacheWriter(d, ids, subj, shapes={"raddino": (145, 768)}, config=cfg)      # resume
        self.assertEqual(w2.pending_rows().tolist(), [1])
        with self.assertRaises(FeatureCacheError):
            w2.write([1], {"raddino": x[[1], :10]})                                            # wrong shape
        bad = x[[1]].copy()
        bad[0, 0, 0] = 1e6                                                                    # overflows fp16
        with self.assertRaises(FeatureCacheError):
            w2.write([1], {"raddino": bad})
        w2.write([1], {"raddino": x[[1]]})
        w2.commit([1])
        meta = w2.finalize()
        self.assertTrue(meta["complete"])
        with self.assertRaises(FeatureCacheError):
            fc.ArrayCacheWriter(d, ids, subj, shapes={"raddino": (145, 768)}, config=cfg)          # complete
        c = fc.ArrayCache(d, split="val", verify_sha=True)
        np.testing.assert_allclose(c.get(["12", "10"], "raddino"), x[[2, 0]].astype(np.float16).astype(np.float32))
        with self.assertRaises(FeatureCacheError):
            fc.ArrayCache(d, split="train")
        with self.assertRaises(SplitAccessError):
            fc.ArrayCache(d, split="test")
        with self.assertRaises(FeatureCacheError):
            fc.ArrayCacheWriter(self.root / "t", ids, subj, shapes={"raddino": (145, 768)}, config=cfg | {"split": "test"})
        with self.assertRaises(FeatureCacheError):
            fc.locate("test", "raddino", ids, manifest_sha="a" * 64, cache_root=self.root)

    def test_locate_and_tags(self):
        frame = pd.DataFrame({"study_id": ["1", "2", "3"], "subject_id": ["9", "9", "8"], "split": ["val"] * 3})
        write_array_cache(self.root, frame, "b" * 64, "raddino", "val")
        c = fc.locate("val", "raddino", ["3", "1"], manifest_sha="b" * 64, cache_root=self.root)
        self.assertEqual(c.shape("raddino"), (145, 768))
        with self.assertRaises(FeatureCacheError):
            fc.locate("val", "raddino", ["4"], manifest_sha="b" * 64, cache_root=self.root)
        with self.assertRaises(ValueError):
            fc.transform_tag_for("c2comp")                     # tied to a checkpoint
        self.assertTrue(fc.transform_tag_for("c2comp", "f" * 64).endswith("_" + "f" * 12))
        self.assertEqual(fc.source_shape("c2comp"), (49, 768))


class TestPoolingAndProbeVector(unittest.TestCase):
    def test_pool_cls_grid_37_to_12(self):
        side, d = 37, 3
        grid = torch.arange(side * side, dtype=torch.float32).view(1, side * side, 1).expand(1, -1, d)
        cls = torch.full((1, 1, d), -5.0)
        out = enc.pool_cls_grid(torch.cat([cls, grid], 1), 12)
        self.assertEqual(tuple(out.shape), (1, 145, d))
        self.assertTrue(torch.all(out[0, 0] == -5.0))
        img = torch.arange(side * side, dtype=torch.float32).view(side, side)
        # adaptive pool cell (i, j): rows floor(i*37/12)..ceil((i+1)*37/12)-1; row-major token order
        for i, j in ((0, 0), (0, 11), (5, 7), (11, 11)):
            r0, r1 = (i * side) // 12, -(-((i + 1) * side) // 12)
            c0, c1 = (j * side) // 12, -(-((j + 1) * side) // 12)
            self.assertAlmostEqual(float(out[0, 1 + i * 12 + j, 0]), float(img[r0:r1, c0:c1].mean()), places=4)
        with self.assertRaises(ValueError):
            enc.pool_cls_grid(torch.zeros(1, 1 + 10, 4))

    def test_probe_vector(self):
        t = torch.randn(2, 145, 768)
        v = enc.probe_vector(t, "raddino")
        self.assertEqual(tuple(v.shape), (2, 1536))
        torch.testing.assert_close(v[:, :768], t[:, 0])
        torch.testing.assert_close(v[:, 768:], t[:, 1:].mean(1))
        self.assertEqual(tuple(enc.probe_vector(torch.randn(2, 32, 768), "qformer").shape), (2, 768))

    def test_convnext_stage4_encoder(self):
        from xraybench.models_cnn import build_model

        with tempfile.TemporaryDirectory() as tmp:
            torch.manual_seed(0)
            m = build_model("convnext_tiny", pretrained=False)
            p = Path(tmp) / "final.pt"
            torch.save({"model": m.state_dict(), "model_id": "C2-comp"}, p)
            e = enc.ConvNeXtStage4Encoder.build(p, expected_sha256=enc.sha256_file(p), device="cpu")
            x = torch.randn(2, 3, 224, 224)
            out = e.encode(x)["c2comp"]
            self.assertEqual(tuple(out.shape), (2, 49, 768))
            with torch.no_grad():
                ref = m.eval().features(x).flatten(2).transpose(1, 2)
            torch.testing.assert_close(out, ref)
            self.assertFalse(any(q.requires_grad for q in e.parameters()))
            with self.assertRaises(RuntimeError):
                enc.ConvNeXtStage4Encoder.build(p, expected_sha256="0" * 64, device="cpu")


class SyntheticCohort(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.c = fx.make_cohort(cls.root / "cohort")
        cls.prep = load_script("exp2b_step2_prep")
        cls.sub2b = cls.root / "subsets2b"
        rc = cls.prep.main(["make-lists", "--manifest", str(cls.c["manifest"]), "--manifest-sha256", cls.c["manifest_sha"],
                            "--generator-csv", str(cls.c["generator_csv"]), "--val-subset", str(cls.c["val_subset_csv"]),
                            "--checksums", str(cls.c["checksums"]), "--out-dir", str(cls.sub2b)])
        assert rc == 0

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()


class TestLists(SyntheticCohort):
    def test_lists(self):
        f = self.c["frame"].astype({"study_id": str, "subject_id": str})
        gen = pd.read_csv(self.c["generator_csv"], dtype=str)
        ck = self.sub2b / "checksums.sha256"
        comp, _ = load_study_list(self.sub2b / "c2comp_train_complement.csv", checksums_path=ck)
        train = f[f["split"] == "train"]
        self.assertEqual(len(comp), len(train) - len(gen))
        comp_pat = set(f.set_index("study_id").loc[comp, "subject_id"])
        self.assertFalse(comp_pat & set(gen["subject_id"]))
        off, _ = load_study_list(self.sub2b / "val_official_validate.csv", checksums_path=ck)
        val = f[f["split"] == "val"]
        self.assertEqual(sorted(off), sorted(val.loc[val["split_source"] == "official", "study_id"]))
        rem, _ = load_study_list(self.sub2b / "val_official_validate_remaining.csv", checksums_path=ck)
        vsub = set(pd.read_csv(self.c["val_subset_csv"], dtype=str)["study_id"])
        self.assertEqual(set(rem), set(off) - vsub)
        summary = json.loads((self.sub2b / "step2_subsets_summary.json").read_text())
        self.assertFalse(summary["test_split_read"])
        self.assertNotIn("study_ids", json.dumps(summary))
        # deterministic: rerun gives identical files (refuses silent changes otherwise)
        self.assertEqual(self.prep.main(["make-lists", "--manifest", str(self.c["manifest"]), "--manifest-sha256",
                                         self.c["manifest_sha"], "--generator-csv", str(self.c["generator_csv"]),
                                         "--val-subset", str(self.c["val_subset_csv"]), "--checksums",
                                         str(self.c["checksums"]), "--out-dir", str(self.sub2b)]), 0)

    def test_c2comp_train_cache_cpu(self):
        """train-c2comp (1 smoke step, random init) -> c2comp cache (CPU) -> locate."""
        runs = self.root / "c2runs"
        rc = self.prep.main(["train-c2comp", "--seed", "1", "--study-list", str(self.sub2b / "c2comp_train_complement.csv"),
                             "--list-checksums", str(self.sub2b / "checksums.sha256"), "--generator-csv",
                             str(self.c["generator_csv"]), "--checksums", str(self.c["checksums"]), "--smoke",
                             "--fixed-epochs", "1", "--max-train-steps", "1", "--batch-size", "2", "--workers", "0",
                             "--device", "cpu", "--precision", "fp32", "--manifest", str(self.c["manifest"]),
                             "--manifest-sha256", self.c["manifest_sha"], "--image-root", str(self.c["image_root"]),
                             "--no-pretrained", "--runs-dir", str(runs), "--run-id", "c2comp_test"])
        self.assertEqual(rc, 0)
        rec = json.loads((runs / "c2comp_test" / "run_record.json").read_text())
        self.assertEqual(rec["variant"], "C2-comp")
        self.assertTrue(rec["subset"]["disjoint_from_generator_patients_checked"])
        self.assertIn("passed", rec["sanity_check"])
        with self.assertRaises(SystemExit):           # not smoke: epochs fixed
            self.prep.main(["train-c2comp", "--fixed-epochs", "3", "--device", "cpu"])
        cache = load_script("exp2b_cache_features")
        croot = self.root / "cache2b"
        args = ["--encoder", "c2comp", "--c2comp-run", str(runs / "c2comp_test"), "--split", "val", "--device", "cpu",
                "--workers", "0", "--batch-size", "3", "--cache-root", str(croot), "--manifest", str(self.c["manifest"]),
                "--manifest-sha256", self.c["manifest_sha"], "--image-root", str(self.c["image_root"])]
        self.assertEqual(cache.main(args + ["--max-batches", "1"]), 0)          # partial
        self.assertEqual(cache.main(args), 0)                                   # resume -> complete
        c = fc.locate("val", "c2comp", self.c["frame"].loc[self.c["frame"]["split"] == "val", "study_id"].astype(str),
                      manifest_sha=self.c["manifest_sha"], cache_root=croot, checkpoint_sha256=rec["checkpoint"]["sha256"])
        self.assertEqual(c.shape("c2comp"), (49, 768))
        self.assertEqual(c.meta["config"]["checkpoint_sha256"], rec["checkpoint"]["sha256"])
        with self.assertRaises(SystemExit):                                     # no test choice
            cache.main(["--encoder", "c2comp", "--split", "test", "--device", "cpu"])


class TestProbe(SyntheticCohort):
    def test_probe_and_gate(self):
        P = load_script("exp2b_linear_probe")
        f = self.c["frame"]
        e2 = self.root / "cache_e2"
        fx.make_feature_caches(e2, f, self.c["manifest_sha"])
        c2b = self.root / "cache_probe2b"
        for split in ("train", "val"):
            write_array_cache(c2b, f, self.c["manifest_sha"], "raddino", split, seed=3)
        outs = {}
        for e in ("eva", "raddino"):
            out = self.root / f"probe_{e}.json"
            self.assertEqual(P.main(["probe", "--encoder", e, "--manifest", str(self.c["manifest"]), "--manifest-sha256",
                                     self.c["manifest_sha"], "--generator-csv", str(self.c["generator_csv"]),
                                     "--checksums", str(self.c["checksums"]), "--cache-root", str(e2),
                                     "--cache-root-2b", str(c2b), "--threads", "1", "--out", str(out)]), 0)
            rec = json.loads(out.read_text())
            outs[e] = rec
            self.assertEqual(rec["train"]["n"], len(pd.read_csv(self.c["generator_csv"])))
            self.assertEqual(rec["probe_dim"], 768 if e == "eva" else 1536)
            self.assertIn("official_validate", rec["macro_auroc_9"])
            self.assertFalse(rec["test_split_read"])
        # deterministic
        out2 = self.root / "probe_raddino_2.json"
        P.main(["probe", "--encoder", "raddino", "--manifest", str(self.c["manifest"]), "--manifest-sha256",
                self.c["manifest_sha"], "--generator-csv", str(self.c["generator_csv"]), "--checksums",
                str(self.c["checksums"]), "--cache-root-2b", str(c2b), "--threads", "1", "--out", str(out2)])
        self.assertEqual(json.loads(out2.read_text())["macro_auroc_9"], outs["raddino"]["macro_auroc_9"])

    def test_gate_rule(self):
        P = load_script("exp2b_linear_probe")
        self.assertEqual(P.gate({"eva": 0.70, "raddino": 0.72})["g_enc_go"], True)
        self.assertEqual(P.gate({"eva": 0.70, "raddino": 0.719})["g_enc_go"], False)
        g = P.gate({"eva": 0.70, "raddino": 0.75, "biomedclipcxr": 0.754})
        self.assertEqual(g["e_star"], "raddino")                     # < 0.005 -> RAD-DINO
        g = P.gate({"eva": 0.70, "raddino": 0.75, "biomedclipcxr": 0.756})
        self.assertEqual(g["e_star"], "biomedclipcxr")


# ====================================================================== xrb-llm: RAD-DINO
@unittest.skipUnless(LLM_STACK, LLM_REASON)
class TestRadDinoTiny(SyntheticCohort):
    """A 1-layer random Dinov2 (width 768, 518 px) with RAD-DINO's preprocessor config -> cache."""

    def test_raddino_cache_cpu(self):
        from transformers import Dinov2Config, Dinov2Model

        real_proc = enc.RADDINO_DIR / "preprocessor_config.json"
        if not real_proc.exists():
            self.skipTest("models_external/rad-dino not downloaded")
        d = self.root / "tiny_raddino"
        torch.manual_seed(0)
        cfg = Dinov2Config(hidden_size=768, num_hidden_layers=1, num_attention_heads=12, mlp_ratio=1, image_size=518,
                           patch_size=14)
        Dinov2Model(cfg).save_pretrained(d)
        (d / "preprocessor_config.json").write_bytes(real_proc.read_bytes())
        tf = enc.build_raddino_transform(d)
        img = next(self.c["image_root"].rglob("*.jpg"))
        x = tf(img)
        self.assertEqual(tuple(x.shape), (3, 518, 518))
        e = enc.RadDinoEncoder.build(d, precision="fp32", device="cpu", verify_sha=False)
        h = e.hidden(x[None])
        self.assertEqual(tuple(h.shape), (1, 1370, 768))           # CLS + 37 x 37 patches
        self.assertEqual(tuple(e.encode(x[None])["raddino"].shape), (1, 145, 768))
        cache = load_script("exp2b_cache_features")
        croot = self.root / "cache_rd"
        self.assertEqual(cache.main(["--encoder", "raddino", "--raddino-dir", str(d), "--no-verify-weights", "--split",
                                     "val", "--device", "cpu", "--workers", "0", "--batch-size", "4", "--cache-root",
                                     str(croot), "--manifest", str(self.c["manifest"]), "--manifest-sha256",
                                     self.c["manifest_sha"], "--image-root", str(self.c["image_root"])]), 0)
        val_ids = self.c["frame"].loc[self.c["frame"]["split"] == "val", "study_id"].astype(str).tolist()
        c = fc.locate("val", "raddino", val_ids, manifest_sha=self.c["manifest_sha"], cache_root=croot)
        np.testing.assert_allclose(c.get([val_ids[0]], "raddino")[0],
                                   e.encode(tf(self.c["image_root"] / self.c["frame"].set_index("study_id")
                                               .loc[val_ids[0], "relative_image_path"])[None])["raddino"][0]
                                   .numpy().astype(np.float16).astype(np.float32), rtol=2e-3, atol=2e-3)
        self.assertEqual(c.meta["config"]["processor"]["size"], {"shortest_edge": 518})


# ====================================================================== xrb-llm: generator
def grads_by_group(m):
    return {g: any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in ps) for g, ps in m.groups().items()}


@unittest.skipUnless(LLM_OK, LLM_REASON)
class TestGenerator2b(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.llm_path = fx.make_tiny_llm(Path(cls.tmp.name))
        cls.tok = gm.load_tokenizer(cls.llm_path)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def model(self, name, seed=0, proj_init=None):
        torch.manual_seed(seed)
        v = g2.VARIANTS_2B[name]
        llm = gm.load_vicuna(self.llm_path, quantize_4bit=False, for_training=True, torch_dtype=torch.float32)
        if v.lora:
            llm = gm.attach_lora(llm)
        return g2.MultiSourceGenerator(llm, self.tok, v, proj_init=proj_init, init_seed=seed)

    def visual(self, v, n=2, seed=1):
        g = torch.Generator().manual_seed(seed)
        return {b.source: torch.randn(n, b.n_tokens, b.in_dim, generator=g) for b in v.blocks}

    def batch(self, v, n=2):
        text, _ = gp.load_template(v.train_template)
        labs = [[], ["Edema"]]
        prompts = [gp.render(text, v.train_template, labels=labs[i % 2] if "{labels}" in text else None) for i in range(n)]
        g = torch.Generator().manual_seed(2)
        return gm.GenBatch([str(i) for i in range(n)], prompts, self.visual(v, n),
                           torch.randint(0, 2, (n, 14), generator=g).float(),
                           ["The lungs are clear.", "Small left pleural effusion."][:n])

    def test_registry(self):
        self.assertEqual(set(g2.VARIANTS_2B), set(g2.TRAINABLE_MATRIX_2B))
        for name, v in g2.VARIANTS_2B.items():
            self.assertEqual(v.trainable, g2.TRAINABLE_MATRIX_2B[name])
            self.assertEqual(v.losses, g2.LOSS_MATRIX_2B[name])
            self.assertEqual(v.n_image_tokens, g2.N_IMAGE_TOKENS_2B[name])
        self.assertEqual(g2.VARIANTS_2B["G-FUSE"].sources, ("qformer", "c2comp"))         # EVA first
        self.assertFalse(set(g2.VARIANTS_2B) & set(gp.VARIANTS))                           # Exp 2 registry untouched
        self.assertEqual(set(gp.VARIANTS), {"G0b", "G1", "G2", "G3", "G4"})
        self.assertEqual(g2.get_variant_2b("G-ENC", "biomedclipcxr").sources, ("biomedclipcxr",))
        with self.assertRaises(ValueError):
            g2.get_variant_2b("G-FUSE", "biomedclipcxr")
        self.assertEqual(g2.VARIANTS_2B["G-ENC-align"].train_template, "label_free")
        self.assertEqual(g2.VARIANTS_2B["G-ENC"].infer_template, "label_injected")

    def test_projector_shapes(self):
        p = g2.build_projector(g2.RADDINO_BLOCK, 4096)
        self.assertEqual(sum(q.numel() for q in p.parameters()), 19_931_136)                # LLaVA mlp2x_gelu
        self.assertEqual(sum(q.numel() for q in g2.build_projector(g2.EVA_BLOCK, 4096).parameters()), 3_149_824)
        m = self.model("G-FUSE")
        out = m.project(self.visual(m.variant))
        self.assertEqual(tuple(out.shape), (2, 81, 64))
        torch.testing.assert_close(out[:, :32], m.projectors["eva"](self.visual(m.variant)["qformer"]))
        self.assertEqual(tuple(self.model("G-ENC").project(self.visual(g2.VARIANTS_2B["G-ENC"])).shape), (2, 145, 64))
        with self.assertRaises(ValueError):
            m.project({"qformer": torch.randn(2, 32, 768), "c2comp": torch.randn(2, 48, 768)})
        with self.assertRaises(KeyError):
            m.project({"qformer": torch.randn(2, 32, 768)})

    def test_trainable_matrix_and_loss_paths(self):
        for name in g2.VARIANTS_2B:
            m = self.model(name)
            self.assertEqual(m.trainable_groups(), g2.TRAINABLE_MATRIX_2B[name], name)
            out = m(self.batch(m.variant))
            self.assertTrue(torch.isfinite(out["loss"]))
            out["loss"].backward()
            got = {g for g, has in grads_by_group(m).items() if has}
            self.assertEqual(got, set(g2.TRAINABLE_MATRIX_2B[name]), name)
            self.assertEqual(out["bce"] is not None, "bce" in g2.LOSS_MATRIX_2B[name])
            if out["bce"] is not None:
                self.assertAlmostEqual(float(out["loss"]), 2.0 * float(out["bce"]) + float(out["lm"]), places=4)
        m = self.model("G-FUSE")                                 # BCE never reaches LoRA; LM never the head
        m(self.batch(m.variant), components=("bce",))["loss"].backward()
        g = grads_by_group(m)
        self.assertTrue(g["head"] and g["proj"] and g["proj_cnn"])
        self.assertFalse(g["lora"])
        m.zero_grad(set_to_none=True)
        m(self.batch(m.variant), components=("lm",))["loss"].backward()
        g = grads_by_group(m)
        self.assertTrue(g["lora"] and g["proj"] and g["proj_cnn"])
        self.assertFalse(g["head"])

    def test_splice_positions(self):
        for name, n_img in (("G-ENC", 145), ("G-FUSE", 81)):
            m = self.model(name)
            m.eval()
            b = self.batch(m.variant)
            with torch.no_grad():
                img = m.project(b.qformer)
                embeds, mask, labels, _ = m.build_sequences(b.prompts, img, b.targets, pad_side="right")
            for i, p in enumerate(b.prompts):
                n_before = 1 + len(m._tok(p.before))
                torch.testing.assert_close(embeds[i, n_before:n_before + n_img], img[i])
                n_after = len(m._tok(p.after))
                n_prefix = n_before + n_img + n_after
                self.assertTrue(bool((labels[i, :n_prefix] == -100).all()))
                self.assertNotEqual(int(labels[i, n_prefix]), -100)
            with torch.no_grad():
                emb_g, mask_g, _, _ = m.build_sequences(b.prompts, img, None, pad_side="left")
            self.assertEqual(gm.prompt_lengths(self.tok, b.prompts, n_image_tokens=m.variant.n_image_tokens),
                             mask_g.sum(1).tolist())

    def test_init_state_roundtrip(self):
        pi = {"weight": torch.randn(64, 768), "bias": torch.randn(64)}
        m = self.model("G-FUSE", proj_init=pi)
        torch.testing.assert_close(m.projectors["eva"].weight, pi["weight"])
        a, b = self.model("G-ENC", seed=5), self.model("G-ENC-align", seed=5)       # same seeded projector init
        torch.testing.assert_close(a.projectors["enc"][0].weight, b.projectors["enc"][0].weight)
        c = self.model("G-ENC", seed=6)
        self.assertFalse(torch.equal(a.projectors["enc"][0].weight, c.projectors["enc"][0].weight))
        st = a.trainable_state_dict()
        self.assertEqual(set(st), {"lora", "proj_enc", "head"})
        c.load_trainable_state_dict(st)
        v = self.visual(a.variant)
        a.eval(), c.eval()
        torch.testing.assert_close(a.classify(v), c.classify(v))
        with self.assertRaises(RuntimeError):
            c.load_trainable_state_dict({"proj_cnn": {}})
        al = self.model("G-ENC-align", seed=9)
        c.load_projector("proj_enc", al.projector_state("proj_enc"))
        torch.testing.assert_close(c.projectors["enc"][2].weight, al.projectors["enc"][2].weight)

    def test_generation_paths_agree(self):
        """HF generate and the P8 continuous loop give the same tokens for the multi-source model (fp32)."""
        from xraybench import fast_greedy as fg

        m = self.model("G-FUSE")
        m.eval()
        text, _ = gp.load_template("label_injected")
        prompts = [gp.render(text, "label_injected", labels=l) for l in ([], ["Edema"], ["Cardiomegaly", "Edema"])]
        vis = self.visual(m.variant, n=3)
        ref = m.generate(prompts, vis, max_new_tokens=6)

        def fetch(rows):
            return [prompts[i] for i in rows], {k: t[rows] for k, t in vis.items()}

        res, _ = fg.FastGreedyDecoder(m).generate([0, 1, 2], fetch, batch_size=2, max_new_tokens=6, refill=True)
        self.assertEqual([res[i]["text"] for i in range(3)], [r["text"] for r in ref])
        self.assertEqual([res[i]["n_new_tokens"] for i in range(3)], [r["n_new_tokens"] for r in ref])

    def test_derangement_and_align_subset(self):
        p = g2.derangement(10, 3)
        self.assertFalse(np.any(p == np.arange(10)))
        self.assertTrue(np.array_equal(p, g2.derangement(10, 3)))
        from xraybench.generator_data import epoch_order

        s = g2.align_subset(35106, SEED, 0.25)
        self.assertEqual(len(s), 8777)
        self.assertTrue(np.array_equal(s, epoch_order(35106, SEED)[:8777]))


@unittest.skipUnless(LLM_OK, LLM_REASON)
class TestStep2Scripts(SyntheticCohort):
    """align -> main -> generate (+ swapped images) for G-ENC and G-FUSE on a synthetic cohort (CPU)."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        c, f = cls.c, cls.c["frame"]
        cls.llm_path = fx.make_tiny_llm(cls.root)
        cls.e2 = cls.root / "cache_e2"
        fx.make_feature_caches(cls.e2, f, c["manifest_sha"])
        cls.c2b = cls.root / "cache_2b"
        cls.c2_run = cls.root / "c2comp_run"
        cls.c2_run.mkdir()
        ck = cls.c2_run / "final.pt"
        ck.write_bytes(b"synthetic checkpoint placeholder")
        sha = fx.sha256(ck)
        (cls.c2_run / "run_record.json").write_text(json.dumps({"run_id": "c2comp_syn", "variant": "C2-comp",
                                                                 "finished_utc": "x",
                                                                 "checkpoint": {"path": str(ck), "sha256": sha}}))
        for split in ("train", "val"):
            write_array_cache(cls.c2b, f, c["manifest_sha"], "raddino", split, seed=4)
            write_array_cache(cls.c2b, f, c["manifest_sha"], "c2comp", split, seed=5, checkpoint_sha=sha)
        gen = pd.read_csv(c["generator_csv"], dtype={"study_id": str, "subject_id": str})
        cls.labels_dir = fx.write_label_set(cls.root / "labels", f, gen, seed=SEED)
        cls.T = load_script("exp2b_train_generator")
        cls.G = load_script("exp2b_generate_reports")

    def common(self):
        c = self.c
        return ["--manifest", str(c["manifest"]), "--manifest-sha256", c["manifest_sha"], "--cache-root", str(self.e2),
                "--cache-root-2b", str(self.c2b), "--llm-path", str(self.llm_path), "--no-4bit", "--device", "cpu",
                "--checksums", str(c["checksums"])]

    def train(self, variant, extra=(), tag="t"):
        runs = self.root / "runs2"
        args = ["--variant", variant, "--seed", str(SEED), *self.common(), "--generator-csv", str(self.c["generator_csv"]),
                "--proj-init", "random", "--precision", "fp32", "--log-every", "1", "--runs-dir", str(runs),
                "--run-id", f"{variant}_{tag}", *extra]
        self.assertEqual(self.T.main(args), 0)
        return runs / f"{variant}_{tag}"

    def run_arm(self, arm, extra=()):
        align = self.train(f"{arm}-align", ["--micro-batch", "8", *extra])         # non-smoke stage-1 recipe
        rec = json.loads((align / "run_record.json").read_text())
        n_gen = len(pd.read_csv(self.c["generator_csv"]))
        self.assertEqual(rec["subset"]["n_studies_used"], -(-n_gen // 4))
        self.assertEqual(rec["optimizer"]["lr"], 1e-3)
        self.assertEqual(rec["model"]["trainable_groups"], sorted(g2.TRAINABLE_MATRIX_2B[f"{arm}-align"]))
        self.assertEqual(rec["prompts"]["template"], "label_free")
        self.assertIsNone(rec["injected_labels"])
        self.assertEqual([c["tag"] for c in rec["checkpoints"]], ["ckpt100"])
        main = self.train(arm, ["--labels-dir", str(self.labels_dir), "--init-from-align", str(align), "--smoke",
                                "--micro-batch", "2", "--effective-batch", "4", "--checkpoint-fracs", "0.5", "1.0",
                                *extra])
        mrec = json.loads((main / "run_record.json").read_text())
        self.assertEqual(mrec["model"]["trainable_groups"], sorted(g2.TRAINABLE_MATRIX_2B[arm]))
        self.assertEqual(mrec["model"]["projectors"]["init_from_align"]["sha256"], rec["checkpoints"][0]["sha256"])
        self.assertEqual(mrec["variant"]["n_image_tokens"], g2.N_IMAGE_TOKENS_2B[arm])
        self.assertEqual([c["tag"] for c in mrec["checkpoints"]], ["ckpt50", "ckpt100"])
        self.assertTrue(all("val_macro_auroc_9" in c for c in mrec["checkpoints"]))
        self.assertEqual(mrec["injected_labels"]["seed"], SEED)
        out = self.root / f"gen_{arm}"
        g_common = ["--run-dir", str(main), "--checkpoint", "ckpt100", *self.common(), "--labels-dir", str(self.labels_dir),
                    "--study-list", str(self.c["val_subset_csv"]), "--batch-size", "2", "--out-dir", str(out),
                    "--max-new-tokens", "4", "--smoke"]
        self.assertEqual(self.G.main(g_common + ["--name", "g"]), 0)
        df = pd.read_csv(out / "g.csv", dtype={"study_id": str})
        self.assertEqual(list(df.columns), self.G.GEN_COLUMNS)
        sub = pd.read_csv(self.c["val_subset_csv"], dtype={"study_id": str})
        self.assertEqual(df["study_id"].tolist(), sub["study_id"].tolist())
        self.assertEqual(set(df["model_id"]), {arm})
        grec = json.loads((out / "g.json").read_text())
        self.assertEqual(grec["decoding"]["decode_loop"], "continuous")
        self.assertEqual(grec["decoding"]["n_image_tokens"], g2.N_IMAGE_TOKENS_2B[arm])
        self.assertIsNone(grec["test_access_id"])
        self.assertNotIn("generated_report", json.dumps(grec["aggregates"]))
        self.assertEqual(self.G.main(g_common + ["--name", "gs", "--swap-images-seed", "7"]), 0)
        self.assertEqual(set(pd.read_csv(out / "gs.csv")["model_id"]), {f"{arm}_swap"})
        self.assertEqual(json.loads((out / "gs.json").read_text())["swap_images"]["fixed_points"], 0)
        with self.assertRaises(SystemExit):                    # val only
            self.G.main(g_common + ["--split", "test"])
        with self.assertRaises(SystemExit):                    # align runs are not generated
            self.G.main(["--run-dir", str(align), "--checkpoint", "ckpt100", *self.common(), "--smoke"])
        return align, main

    def test_g_enc(self):
        align, _ = self.run_arm("G-ENC")
        with self.assertRaises(SystemExit):     # main needs stage 1 (non-smoke) and labels
            self.train("G-ENC", ["--labels-dir", str(self.labels_dir)], tag="noalign")
        with self.assertRaises(SystemExit):
            self.train("G-ENC", ["--init-from-align", str(align)], tag="nolabels")
        with self.assertRaises(SystemExit):     # stage 1 is label-free
            self.train("G-ENC-align", ["--labels-dir", str(self.labels_dir)], tag="lab")
        with self.assertRaises(SystemExit):     # stage-1 recipe is fixed outside --smoke
            self.train("G-ENC-align", ["--lr", "1e-4"], tag="lr")
        with self.assertRaises(SystemExit):     # stage-1 run of the other arm
            self.train("G-FUSE", ["--labels-dir", str(self.labels_dir), "--init-from-align", str(align), "--c2comp-run",
                                  str(self.c2_run), "--smoke"], tag="wrongalign")

    def test_resume_after_crash_matches_uninterrupted(self):
        """A run killed after step 2 and resumed from resume_state.pt ends with the same tensors as an
        uninterrupted run (CPU, fp32): optimizer, scheduler and RNG state are restored."""
        common = ["--labels-dir", str(self.labels_dir), "--smoke", "--no-align-init", "--micro-batch", "2",
                  "--effective-batch", "4", "--checkpoint-fracs", "0.5", "1.0", "--resume-every", "1"]
        ref = self.train("G-ENC", common, tag="resume_ref")
        self.assertFalse((ref / "resume_state.pt").exists())         # deleted when finished
        runs = self.root / "runs2"
        args = ["--variant", "G-ENC", "--seed", str(SEED), *self.common(), "--generator-csv", str(self.c["generator_csv"]),
                "--proj-init", "random", "--precision", "fp32", "--log-every", "1", "--runs-dir", str(runs),
                "--run-id", "G-ENC_resume_b", *common]
        self.assertEqual(self.T.main(args + ["--debug-abort-after-step", "2"]), 3)
        b = runs / "G-ENC_resume_b"
        self.assertTrue((b / "resume_state.pt").exists())
        self.assertIsNone(json.loads((b / "run_record.json").read_text()).get("finished_utc"))
        with self.assertRaises(SystemExit):                     # an existing run dir needs --resume
            self.T.main(args)
        with self.assertRaises(SystemExit):                     # other arguments -> other fingerprint
            self.T.main([a if a != "1.0" else "0.9" for a in args] + ["--resume"])
        self.assertEqual(self.T.main(args + ["--resume"]), 0)
        rec = json.loads((b / "run_record.json").read_text())
        self.assertEqual(rec["resumes"][0]["from_step"], 2)
        self.assertEqual([c["tag"] for c in rec["checkpoints"]], ["ckpt50", "ckpt100"])
        steps = [json.loads(x)["step"] for x in (b / "train_log.jsonl").read_text().splitlines()]
        self.assertEqual(steps, list(range(1, len(steps) + 1)))
        self.assertFalse((b / "resume_state.pt").exists())
        pa = torch.load(ref / "ckpt100.pt", weights_only=True)["trainable_state"]
        pb = torch.load(b / "ckpt100.pt", weights_only=True)["trainable_state"]
        self.assertEqual(set(pa), set(pb))
        for g in pa:
            for k in pa[g]:
                self.assertTrue(torch.equal(pa[g][k], pb[g][k]), f"{g}.{k} differs after resume")
        with self.assertRaises(SystemExit):                     # the crash hook is for --smoke only
            self.train("G-ENC-align", ["--debug-abort-after-step", "1"], tag="abort_nonsmoke")

    def test_g_fuse(self):
        _, main = self.run_arm("G-FUSE", ["--c2comp-run", str(self.c2_run)])
        payload = torch.load(main / "ckpt100.pt", weights_only=True)
        self.assertEqual(set(payload["trainable_state"]), {"lora", "proj", "proj_cnn", "head"})
        with self.assertRaises(SystemExit):
            self.train("G-FUSE-align", [], tag="noc2")          # needs the C2-comp checkpoint


if __name__ == "__main__":
    unittest.main()
