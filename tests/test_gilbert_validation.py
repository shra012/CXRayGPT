"""Synthetic tests for GILBERT post-processing and CXR-PRO validation (no model/GPU)."""
import gzip
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name):
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


rpg = _load("remove_priors_gilbert")
val = _load("validate_gilbert_vs_cxrpro")


class ReconstructionTests(unittest.TestCase):
    def test_offsets_keep_verbatim_spans(self):
        text = "Moderate cardiomegaly is stable, left-sided effusion"
        # tokens: Moderate | cardiomegaly | is | stable | , | left | - | sided | effusion
        words = ["Moderate", "cardiomegaly", "is", "stable", ",", "left", "-", "sided", "effusion"]
        offsets, pos = [], 0
        for w in words:
            start = text.index(w, pos)
            offsets.append((start, start + len(w)))
            pos = start + len(w)
        keep = [True, True, False, False, False, True, True, True, True]
        kept, cuts = rpg.reconstruct_from_offsets(text, offsets, keep)
        self.assertEqual(kept, "Moderate cardiomegaly left-sided effusion")
        self.assertEqual(cuts, 0)
        self.assertEqual(rpg.finalize_sentence(kept, "."), "Moderate cardiomegaly left-sided effusion.")

    def test_partial_word_cut_counted(self):
        text = "redemonstrated opacity"
        offsets = [(0, 2), (2, 14), (15, 22)]
        kept, cuts = rpg.reconstruct_from_offsets(text, offsets, [False, True, True])
        self.assertEqual(kept, "demonstrated opacity")
        self.assertEqual(cuts, 1)

    def test_punctuation_and_placeholders(self):
        text = "AP chest compared to ___: Bronchial wall thickening"
        words = ["AP", "chest", "compared", "to", "_", "_", "_", ":", "Bronchial", "wall", "thickening"]
        offsets, pos = [], 0
        for w in words:
            start = text.index(w, pos)
            offsets.append((start, start + len(w)))
            pos = start + len(w)
        keep = [True, True, False, False, True, False, False, True, True, True, True]
        kept, _ = rpg.reconstruct_from_offsets(text, offsets, keep)
        self.assertEqual(kept, "AP chest: Bronchial wall thickening")

    def test_word_level_average(self):
        import numpy as np
        tag = {"word_ids": np.array([0, 1, 1, 2]), "p_keep": np.array([0.9, 0.2, 0.6, 0.8], dtype=np.float32),
               "keep": np.array([True, False, True, True])}
        self.assertEqual(rpg.word_level_keep(tag).tolist(), [True, False, False, True])

    def test_finalize(self):
        self.assertEqual(rpg.finalize_sentence(", Redemonstrated opacity ,", "."), "Demonstrated opacity.")
        self.assertEqual(rpg.finalize_sentence(" , ", "."), "")
        self.assertEqual(rpg.strip_terminal_period("No effusion."), ("No effusion", "."))

    def test_lexicon(self):
        hits = rpg.temporal_hits("Opacities have improved since the prior study; no longer seen.")
        self.assertTrue(hits["improv*"] and hits["since"] and hits["prior"] and hits["no longer"])
        self.assertFalse(hits["new"])
        self.assertFalse(rpg.has_core_temporal("No pleural effusion or pneumothorax."))

    def test_impression_section(self):
        report = "FINAL REPORT\n FINDINGS: Lungs clear.\n\n IMPRESSION: No acute process, unchanged.\n"
        self.assertEqual(rpg.impression_section(report), "No acute process, unchanged.")


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        ours = pd.DataFrame({
            "subject_id": ["1", "1", "2", "3"],
            "study_id": ["10", "11", "12", "13"],
            "split": ["train", "train", "test", "test"],
            "report_target_source": ["both"] * 4,
            "impression_original": ["Cardiomegaly is unchanged.", "No effusion.",
                                    "Opacity has improved. No pneumothorax.", "Stable small effusion."],
            "impression_gilbert": ["Cardiomegaly.", "No effusion.", "Opacity. No pneumothorax.",
                                   "Effusion."],
            "target_gilbert": ["x"] * 4,
        })
        ours.to_csv(self.tmp / "targets.csv.gz", index=False)
        cxr = self.tmp / "cxr-pro"
        cxr.mkdir()
        pd.DataFrame({"dicom_id": ["a", "b", "c", "z"], "study_id": ["10", "10", "11", "99"],
                      "subject_id": ["1", "1", "1", "9"],
                      "report": ["Cardiomegaly.", "cardiomegaly", "No effusion.", "Other."]}
                     ).to_csv(cxr / "mimic_train_impressions.csv", index=False)
        pd.DataFrame({"dicom_id": ["d", "e"], "study_id": ["s12", "13"], "subject_id": ["2", "3"],
                      "report": ["Opacity. No pneumothorax.", "Small effusion."]}
                     ).to_csv(cxr / "mimic_test_impressions.csv", index=False)
        self.cxr = cxr

    def test_metrics(self):
        self.assertEqual(val.token_f1("No effusion.", "no  EFFUSION"), 1.0)
        self.assertEqual(val.token_f1("", ""), 1.0)
        self.assertAlmostEqual(val.token_f1("a b", "a c"), 0.5)
        err = val.removal_errors("effusion", "small effusion")
        self.assertEqual(err["over_removed_tokens"], 1)
        self.assertEqual(err["under_removed_tokens"], 0)
        self.assertEqual(val.regex_filter("Unchanged effusion. No pneumothorax."), "No pneumothorax.")

    def test_end_to_end(self):
        out = self.tmp / "out"
        code = val.main(["--targets", str(self.tmp / "targets.csv.gz"), "--cxr-pro-dir", str(self.cxr),
                         "--out-dir", str(out)])
        self.assertEqual(code, 0)
        summary = json.loads((out / "cxrpro_validation_summary.json").read_text())
        train = summary["train_reproduction"]
        self.assertEqual(train["matched_cohort_studies"], 2)
        self.assertEqual(train["exact_match_gilbert_pct"], 100.0)
        self.assertEqual(train["cxrpro_conflicting_text_studies"], 0)
        test = summary["test_expert"]
        self.assertEqual(test["matched_cohort_studies"], 2)
        self.assertEqual(test["gilbert"]["over_removal_any_pct"], 50.0)  # "small" removed in s13
        self.assertEqual(test["original"]["residual_temporal_pct"], 100.0)
        self.assertEqual(test["gilbert"]["residual_temporal_pct"], 0.0)
        self.assertEqual(test["expert_residual_temporal_pct"], 0.0)

    def test_missing_inputs(self):
        self.assertEqual(val.main(["--targets", str(self.tmp / "targets.csv.gz"),
                                   "--cxr-pro-dir", str(self.tmp / "nope")]), 2)


if __name__ == "__main__":
    unittest.main()
