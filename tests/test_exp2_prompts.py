"""Experiment 2 prompt builder, injection modes and the label-leakage guard (pure Python).

Runs in any environment (pandas; torch only for the label-manifest helper)."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from xraybench import LABELS
from xraybench import generator_prompts as gp


def oof_frame(study_ids, folds, *, positive=None, source_folds=None):
    df = pd.DataFrame({"study_id": [str(s) for s in study_ids], "cv_fold": folds,
                       "source_fold_model": source_folds if source_folds is not None else folds})
    for j, c in enumerate(gp.PRED_COLUMNS):
        df[c] = [int(positive is not None and LABELS[j] in positive.get(str(s), ())) for s in study_ids]
    return df


def full_frame(study_ids, positive=None):
    df = pd.DataFrame({"study_id": [str(s) for s in study_ids]})
    for j, c in enumerate(gp.PRED_COLUMNS):
        df[c] = [int(positive is not None and LABELS[j] in positive.get(str(s), ())) for s in study_ids]
    return df


class TestTemplates(unittest.TestCase):
    def test_exact_design_text_and_hashes(self):
        free, sha = gp.load_template("label_free")
        self.assertEqual(free, "###Patient: <Img><ImageHere></Img> Write the findings and impression of this "
                               "chest x-ray report. ###Doctor: ")
        self.assertEqual(sha, hashlib.sha256(free.encode()).hexdigest())
        inj, _ = gp.load_template("label_injected")
        self.assertEqual(inj, free.replace("Write", "Classifier predicts: {labels}. Write"))
        only, _ = gp.load_template("label_only")
        self.assertEqual(only, inj.replace("<Img><ImageHere></Img> ", ""))
        self.assertNotIn("<ImageHere>", only)
        rag, _ = gp.load_template("rag_injected")
        self.assertIn("{evidence}", rag)
        self.assertTrue(rag.endswith("###Doctor: "))
        hashes = gp.template_hashes()
        self.assertEqual(set(hashes), set(gp.TEMPLATE_FILES))
        self.assertTrue(all(len(h) == 64 for h in hashes.values()))

    def test_g0a_template_is_upstream(self):
        text, _ = gp.load_template("g0a_xraygpt")
        self.assertTrue(text.startswith("You are an experienced Doctor"))
        self.assertTrue(text.endswith("###Patient: <Img><ImageHere></Img> Describe the given chest x-ray image in detail. "
                                      "###Doctor: "))


class TestRendering(unittest.TestCase):
    def test_label_formatting(self):
        self.assertEqual(gp.format_labels([]), "none")
        self.assertEqual(gp.format_labels(["Pleural Effusion", "Cardiomegaly"]), "Cardiomegaly, Pleural Effusion")
        with self.assertRaises(ValueError):
            gp.format_labels(["Pneumonitis"])

    def test_render_modes(self):
        free, _ = gp.load_template("label_free")
        p = gp.render(free, "label_free")
        self.assertTrue(p.has_image)
        self.assertEqual(p.before, "###Patient: <Img>")
        self.assertTrue(p.after.startswith("</Img> Write"))
        with self.assertRaises(ValueError):
            gp.render(free, "label_free", labels=["Edema"])
        inj, _ = gp.load_template("label_injected")
        with self.assertRaises(ValueError):
            gp.render(inj, "label_injected")
        self.assertIn("Classifier predicts: none.", gp.render(inj, "label_injected", labels=[]).after)
        self.assertIn("Classifier predicts: Edema, No Finding.",
                      gp.render(inj, "label_injected", labels=["No Finding", "Edema"]).after)
        only, _ = gp.load_template("label_only")
        q = gp.render(only, "label_only", labels=["Edema"])
        self.assertFalse(q.has_image)
        self.assertIn("Classifier predicts: Edema.", q.before)
        rag, _ = gp.load_template("rag_injected")
        r = gp.render(rag, "rag_injected", labels=["Edema"], evidence="[DOC_1] (guideline) t: {not a field}")
        self.assertIn("{not a field}", r.after)        # literal replacement, never str.format


class TestVariants(unittest.TestCase):
    def test_design_matrix(self):
        expected = {"G0b": {"proj"}, "G1": {"lora", "proj", "head"}, "G2": {"lora", "proj", "head"},
                    "G3": {"lora"}, "G4": {"proj", "head"}}
        for name, v in gp.VARIANTS.items():
            self.assertEqual(set(v.trainable), expected[name], name)
            self.assertEqual(gp.TRAINABLE_MATRIX[name], frozenset(expected[name]))
            self.assertEqual(v.losses, gp.LOSS_MATRIX[name])
            self.assertEqual(v.max_new_tokens, 160)
        self.assertFalse(gp.VARIANTS["G3"].use_image)
        self.assertEqual(gp.VARIANTS["G0b"].injection, "none")
        self.assertEqual(gp.VARIANTS["G2"].injection, "none")
        self.assertEqual(gp.VARIANTS["G1"].injection, "crossfit")
        self.assertEqual(gp.VARIANTS["G4"].injection, "crossfit")
        self.assertEqual(gp.INFERENCE_VARIANTS["G2+inj"].base, "G2")
        self.assertEqual(gp.INFERENCE_VARIANTS["G2+inj"].injection, "legacy_inference_only")
        self.assertEqual(gp.INFERENCE_VARIANTS["G2+inj"].infer_template, "label_injected")
        self.assertEqual(gp.INFERENCE_VARIANTS["G5"].base, "G1")
        self.assertTrue(gp.INFERENCE_VARIANTS["G5"].rag)
        self.assertEqual(gp.INFERENCE_VARIANTS["G0a"].max_new_tokens, 300)


class TestLeakageGuard(unittest.TestCase):
    def setUp(self):
        self.gen = pd.DataFrame({"study_id": ["s1", "s2", "s3", "s4", "s5"], "subject_id": ["p1", "p1", "p2", "p3", "p4"],
                                 "cv_fold": [1, 1, 2, 3, 4]})
        self.oof_pos = {"s1": ("Edema",), "s3": ("Cardiomegaly",)}
        self.oof = gp.InjectedLabels.from_frame(oof_frame(self.gen["study_id"], self.gen["cv_fold"].tolist(),
                                                          positive=self.oof_pos), "crossfit_train")
        self.full = gp.InjectedLabels.from_frame(full_frame(self.gen["study_id"], {"s1": ("Atelectasis",)}), "val")

    def test_training_prompts_use_out_of_fold_labels_only(self):
        v = gp.VARIANTS["G1"]
        gp.check_training_labels(self.oof, self.gen, v)
        pb = gp.PromptBuilder(v, "train", labels=self.oof)
        for sid in self.gen["study_id"]:
            text = pb.build(sid).text
            expected = gp.format_labels(self.oof_pos.get(sid, ()))
            self.assertIn(f"Classifier predicts: {expected}.", text)
            self.assertNotIn("Atelectasis", text)          # the full-model label never reaches training
        with self.assertRaises(gp.LabelLeakageError):
            gp.PromptBuilder(v, "train", labels=self.full)
        with self.assertRaises(gp.LabelLeakageError):
            gp.check_training_labels(self.full, self.gen, v)

    def test_in_fold_source_is_rejected(self):
        bad = oof_frame(self.gen["study_id"], self.gen["cv_fold"].tolist(), source_folds=[1, 2, 2, 3, 4])
        with self.assertRaises(gp.LabelLeakageError):
            gp.InjectedLabels.from_frame(bad, "crossfit_train")
        no_prov = full_frame(self.gen["study_id"])
        with self.assertRaises(gp.LabelLeakageError):
            gp.InjectedLabels.from_frame(no_prov, "crossfit_train")

    def test_fold_mismatch_and_coverage(self):
        shifted = gp.InjectedLabels.from_frame(oof_frame(self.gen["study_id"], [1, 1, 2, 3, 5]), "crossfit_train")
        with self.assertRaises(gp.LabelLeakageError):       # s5 labelled as fold 5 but is in fold 4
            gp.check_training_labels(shifted, self.gen, gp.VARIANTS["G4"])
        partial = gp.InjectedLabels.from_frame(oof_frame(["s1", "s2"], [1, 1]), "crossfit_train")
        with self.assertRaises(gp.LabelLeakageError):
            gp.check_training_labels(partial, self.gen, gp.VARIANTS["G1"])

    def test_label_free_variants_refuse_labels(self):
        for name in ("G0b", "G2"):
            gp.check_training_labels(None, self.gen, gp.VARIANTS[name])
            with self.assertRaises(gp.LabelLeakageError):
                gp.check_training_labels(self.oof, self.gen, gp.VARIANTS[name])
            with self.assertRaises(gp.LabelLeakageError):
                gp.PromptBuilder(gp.VARIANTS[name], "train", labels=self.oof)
            self.assertNotIn("Classifier", gp.PromptBuilder(gp.VARIANTS[name], "train").build("s1").text)

    def test_inference_modes(self):
        g2inj = gp.INFERENCE_VARIANTS["G2+inj"]
        with self.assertRaises(ValueError):
            gp.PromptBuilder(g2inj, "train")                # inference-only variant
        with self.assertRaises(gp.LabelLeakageError):
            gp.PromptBuilder(g2inj, "infer", labels=self.oof)   # inference labels come from the full model
        self.assertIn("Classifier predicts: Atelectasis.", gp.PromptBuilder(g2inj, "infer", labels=self.full).build("s1").text)
        g3 = gp.PromptBuilder(gp.VARIANTS["G3"], "infer", labels=self.full).build("s1")
        self.assertFalse(g3.has_image)
        g5 = gp.PromptBuilder(gp.INFERENCE_VARIANTS["G5"], "infer", labels=self.full,
                              evidence_fn=lambda labs: "EVIDENCE:" + ",".join(labs)).build("s1")
        self.assertIn("EVIDENCE:Atelectasis", g5.after)
        with self.assertRaises(ValueError):
            gp.PromptBuilder(gp.INFERENCE_VARIANTS["G5"], "infer", labels=self.full)

    def test_labels_dir_hash_and_seed(self):
        from xraybench.cached_classifiers import write_label_manifest

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            oof_frame(self.gen["study_id"], self.gen["cv_fold"].tolist()).to_csv(d / "crossfit_train_labels.csv", index=False)
            full_frame(["v1", "v2"]).to_csv(d / "val_labels.csv", index=False)
            write_label_manifest(d, seed=20261015, files={"crossfit_train": d / "crossfit_train_labels.csv",
                                                          "val": d / "val_labels.csv"}, sources={}, checks={})
            lab = gp.InjectedLabels.from_labels_dir(d, "crossfit_train", seed=20261015)
            self.assertEqual(lab.kind, "crossfit_train")
            with self.assertRaises(gp.LabelLeakageError):
                gp.InjectedLabels.from_labels_dir(d, "crossfit_train", seed=20261016)   # seed-matched only
            with open(d / "val_labels.csv", "a") as fh:
                fh.write("v3" + ",0" * (len(gp.PRED_COLUMNS) + 1) + "\n")
            with self.assertRaises(gp.LabelLeakageError):
                gp.InjectedLabels.from_labels_dir(d, "val", seed=20261015)           # tampered file


if __name__ == "__main__":
    unittest.main()
