import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from PIL import Image

from CXRayGPT1.cohort import (
    CohortConfig,
    MIMIC_CXR_LABELS,
    apply_train_subset,
    assign_validation_carveout,
    build_experiment1_cohort,
    clean_report_target,
    compute_image_hashes,
    image_dhash,
    near_duplicate_pair_statistics,
    proposed_near_duplicate_bucket,
    sha256_file,
    extract_report_sections,
    is_lateral_view_sentence,
    plan_experiment1_download,
    report_target_source,
    select_input_images,
    strip_unsupported_report_text,
)


MIMIC_STYLE_REPORT = """                                 FINAL REPORT
 EXAMINATION:  CHEST (PA AND LAT)

 INDICATION:  ___F with cough  // eval for pneumonia

 TECHNIQUE:  Chest PA and lateral

 COMPARISON:  ___

 FINDINGS:

 There is no focal consolidation, pleural effusion or pneumothorax.  The left
 lateral costophrenic angle is sharp. Retrocardiac opacity is seen on the
 lateral view.
 LUNGS: Clear.

 IMPRESSION:

 No acute cardiopulmonary process.  Compared to prior, unchanged.
"""

# Synthetic free-text layouts (no FINDINGS/IMPRESSION header), modelled on MIMIC-CXR.
REASON_THEN_BODY = """                                 FINAL REPORT
 REASON FOR EXAMINATION:  Evaluation of the patient with chest pain and
 shortness of breath.

 AP radiograph of the chest was reviewed in comparison to ___.

 Heart size is normal.  Mediastinum is unchanged.  No pleural effusion.
 No pneumothorax is seen.
"""
WET_READ_THEN_BODY = """ WET READ: ___ ___ ___ 9:04 PM
  ETT 4 cm from carina.  No pneumothorax.
 ______________________________________________________________________________
                                 FINAL REPORT
 REASON FOR EXAMINATION:  Evaluation of the patient with history of arrest,
 intubated.

 AP radiograph of the chest was reviewed in comparison to ___.

 The ET tube tip is 4 cm above the carina.  NG tube tip is in the stomach.
 Retrocardiac opacity is unchanged since the prior study.

 No pleural effusion or pneumothorax.
"""
TITLE_REASON_COMPARISON_BODY = """                                 FINAL REPORT
 SINGLE FRONTAL VIEW OF THE CHEST

 REASON FOR EXAM: Intubated, worsening hypoxia.

 Comparison is made with prior study ___.

 Moderate cardiomegaly.  Mild pulmonary edema has improved.  ET tube is in
 standard position.  Opacity is better seen on the lateral view.
"""


def _write_synthetic_tables(root, rows, caption="No acute cardiopulmonary abnormality."):
    """rows: (subject, study, dicom, split, view); writes images, tables, reports."""
    for subject, study, dicom, _, _ in rows:
        path = (
            root
            / "images"
            / "files"
            / f"p{str(subject)[:2]}"
            / f"p{subject}"
            / f"s{study}"
        )
        path.mkdir(parents=True, exist_ok=True)
        seed = int(hashlib.sha256(dicom.encode()).hexdigest()[:6], 16)
        image = Image.new("L", (16, 16))
        image.putdata([(seed >> (index % 20)) % 256 for index in range(256)])
        image.save(path / f"{dicom}.jpg")
        report_dir = root / "reports" / "files" / f"p{str(subject)[:2]}" / f"p{subject}"
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / f"s{study}.txt").write_text(MIMIC_STYLE_REPORT)
    pd.DataFrame(
        [{"dicom_id": dicom, "ViewPosition": view} for _, _, dicom, _, view in rows]
    ).to_csv(root / "metadata.csv", index=False)
    pd.DataFrame(
        [
            {"subject_id": subject, "study_id": study, "dicom_id": dicom, "split": split}
            for subject, study, dicom, split, _ in rows
        ]
    ).to_csv(root / "split.csv", index=False)
    studies = sorted({(subject, study) for subject, study, _, _, _ in rows})
    label_rows = []
    for index, (subject, study) in enumerate(studies):
        item = {"subject_id": subject, "study_id": study}
        item.update({label: 0 for label in MIMIC_CXR_LABELS})
        item[MIMIC_CXR_LABELS[index % len(MIMIC_CXR_LABELS)]] = 1
        if MIMIC_CXR_LABELS[index % len(MIMIC_CXR_LABELS)] != "No Finding":
            item["No Finding"] = 0
        label_rows.append(item)
    pd.DataFrame(label_rows).to_csv(root / "labels.csv", index=False)
    annotations = {
        "annotations": [
            {
                "subject_id": f"p{subject}",
                "study_id": f"s{study}",
                "image_id": dicom,
                "caption": caption,
            }
            for subject, study, dicom, _, _ in rows
        ]
    }
    (root / "annotations.json").write_text(json.dumps(annotations))


class CohortTests(unittest.TestCase):
    def test_comparison_sentences_are_removed(self):
        cleaned, removed = strip_unsupported_report_text(
            "FINDINGS: Compared with yesterday, edema has improved. No pneumothorax. IMPRESSION: Mild edema."
        )
        self.assertNotIn("Compared", cleaned)
        self.assertIn("No pneumothorax", cleaned)
        self.assertEqual(len(removed), 1)

    def test_synthetic_patient_disjoint_build(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = []
            for subject, study, dicom, split, view in [
                (10000001, 50000001, "img-a", "train", "PA"),
                (10000002, 50000002, "img-b", "validate", "AP"),
                (10000003, 50000003, "img-c", "test", "PA"),
            ]:
                rows.append(
                    {
                        "subject_id": subject,
                        "study_id": study,
                        "dicom_id": dicom,
                        "split": split,
                        "ViewPosition": view,
                    }
                )
                path = (
                    root
                    / "images"
                    / "files"
                    / f"p{str(subject)[:2]}"
                    / f"p{subject}"
                    / f"s{study}"
                )
                path.mkdir(parents=True, exist_ok=True)
                image = Image.new(
                    "RGB", (16, 16), (subject % 255, study % 255, len(dicom) * 20)
                )
                image.save(path / f"{dicom}.jpg")

            pd.DataFrame(
                [
                    {"dicom_id": row["dicom_id"], "ViewPosition": row["ViewPosition"]}
                    for row in rows
                ]
            ).to_csv(root / "metadata.csv", index=False)
            pd.DataFrame(
                [
                    {
                        key: row[key]
                        for key in ["subject_id", "study_id", "dicom_id", "split"]
                    }
                    for row in rows
                ]
            ).to_csv(root / "split.csv", index=False)
            label_rows = []
            for index, row in enumerate(rows):
                item = {"subject_id": row["subject_id"], "study_id": row["study_id"]}
                item.update({label: 0 for label in MIMIC_CXR_LABELS})
                item[MIMIC_CXR_LABELS[index]] = 1
                label_rows.append(item)
            pd.DataFrame(label_rows).to_csv(root / "labels.csv", index=False)
            annotations = {
                "annotations": [
                    {
                        "subject_id": f"p{row['subject_id']}",
                        "study_id": f"s{row['study_id']}",
                        "image_id": row["dicom_id"],
                        "caption": "No acute cardiopulmonary abnormality.",
                    }
                    for row in rows
                ]
            }
            (root / "annotations.json").write_text(json.dumps(annotations))

            config = CohortConfig(
                metadata_csv=str(root / "metadata.csv"),
                split_csv=str(root / "split.csv"),
                labels_csv=str(root / "labels.csv"),
                image_root=str(root / "images"),
                output_dir=str(root / "output"),
                annotations_json=str(root / "annotations.json"),
                compute_image_hashes=False,
            )
            summary = build_experiment1_cohort(config)
            self.assertEqual(summary["included_rows"], 3)
            self.assertTrue(summary["gate_checks"]["patient_overlap_is_zero"])
            self.assertFalse(summary["completion_gate_passed"])
            manifest = pd.read_csv(root / "output" / "manifest.csv")
            self.assertEqual(set(manifest["split"]), {"train", "val", "test"})


class FrontalSelectionTests(unittest.TestCase):
    def _frame(self):
        return pd.DataFrame(
            [
                ("1", "11", "d0-lat", "LATERAL"),
                ("1", "11", "a1-ap", "AP"),
                ("1", "11", "z9-pa", "PA"),
                ("1", "11", "b2-pa", "PA"),
                ("1", "12", "c-ap", "AP"),
                ("1", "12", "a-apaxial", "AP AXIAL"),
                ("2", "21", "lat-only", "LATERAL"),
                ("2", "22", "single-pa", "PA"),
                ("3", "31", "unknown", "UNKNOWN"),
                ("3", "31", "ap-with-unknown", "AP"),
            ],
            columns=["subject_id", "study_id", "dicom_id", "view_position"],
        )

    def test_one_frontal_per_study_prefers_pa_then_lowest_dicom(self):
        selected, exclusions = select_input_images(
            self._frame(), "one_frontal_per_study"
        )
        chosen = dict(zip(selected["study_id"], selected["dicom_id"]))
        self.assertEqual(
            chosen, {"11": "b2-pa", "12": "c-ap", "22": "single-pa", "31": "ap-with-unknown"}
        )
        study = selected.set_index("study_id").loc["11"]
        self.assertEqual(study["view_position"], "PA")
        self.assertEqual(int(study["study_image_count"]), 4)
        self.assertEqual(int(study["study_frontal_count"]), 3)
        self.assertEqual(int(study["study_lateral_count"]), 1)
        self.assertTrue(bool(study["study_has_lateral"]))
        self.assertFalse(bool(selected.set_index("study_id").loc["22", "study_has_lateral"]))
        reasons = {row["dicom_id"]: row["reason"] for row in exclusions}
        self.assertEqual(reasons["lat-only"], "study_without_frontal_image")
        self.assertEqual(reasons["z9-pa"], "frontal_not_selected_lower_priority")
        self.assertEqual(reasons["a-apaxial"], "frontal_not_selected_lower_priority")
        self.assertEqual(reasons["d0-lat"], "non_frontal_image_not_input")
        self.assertEqual(len(selected) + len(exclusions), len(self._frame()))

    def test_selection_is_order_independent(self):
        frame = self._frame()
        left, _ = select_input_images(frame, "one_frontal_per_study")
        right, _ = select_input_images(
            frame.sample(frac=1.0, random_state=3), "one_frontal_per_study"
        )
        self.assertEqual(sorted(left["dicom_id"]), sorted(right["dicom_id"]))

    def test_sensitivity_condition_keeps_only_single_image_frontal_studies(self):
        selected, exclusions = select_input_images(
            self._frame(), "single_frontal_single_image_study"
        )
        self.assertEqual(selected["dicom_id"].tolist(), ["single-pa"])
        reasons = {row["dicom_id"]: row["reason"] for row in exclusions}
        self.assertEqual(reasons["lat-only"], "non_frontal_study")
        self.assertEqual(reasons["b2-pa"], "not_single_image_study")

    def test_unknown_condition_is_rejected(self):
        with self.assertRaises(ValueError):
            select_input_images(self._frame(), "all_images")
        config = CohortConfig(
            metadata_csv="m",
            split_csv="s",
            labels_csv="l",
            image_root="i",
            output_dir="o",
            annotations_json="a",
            input_condition="all_images",
        )
        with self.assertRaises(ValueError):
            build_experiment1_cohort(config)


class ReportTextTests(unittest.TestCase):
    LATERAL_POSITIVE = [
        "The lateral view shows a small retrocardiac opacity.",
        "Retrocardiac opacity is seen on the lateral.",
        "On the lateral radiograph, there is blunting of the posterior costophrenic angle.",
        "Small effusion seen only on the lateral projection.",
        "PA and lateral views of the chest were obtained.",
        "Opacity seen on lateral within the retrocardiac region.",
        "The lateral demonstrates posterior costophrenic blunting.",
        "Frontal and lateral chest radiographs demonstrate clear lungs.",
        "Retrocardiac opacity on lateral, likely atelectasis.",
        "Vertebral height loss is better appreciated on the lateral film.",
    ]
    LATERAL_NEGATIVE = [
        "The left lateral costophrenic angle is blunted.",
        "Opacity at the lateral aspect of the right lung base.",
        "Consolidation in the lateral segment of the right middle lobe.",
        "Healed fractures of the lateral left ribs.",
        "Pleural thickening along the lateral chest wall.",
        "Bilateral pleural effusions.",
        "Calcification projects on the lateral aspect of the left hemithorax.",
        "Lateral decubitus views may help assess layering effusion.",
        "Posterolateral rib fracture is noted.",
        "Mild blunting of the lateral costophrenic sulci.",
    ]

    def test_lateral_view_sentences_detected(self):
        for sentence in self.LATERAL_POSITIVE:
            with self.subTest(sentence=sentence):
                self.assertTrue(is_lateral_view_sentence(sentence))

    def test_anatomical_lateral_is_not_removed(self):
        for sentence in self.LATERAL_NEGATIVE:
            with self.subTest(sentence=sentence):
                self.assertFalse(is_lateral_view_sentence(sentence))

    def test_removed_sentences_carry_reason_codes(self):
        result = clean_report_target(
            "FINDINGS: Retrocardiac opacity on the lateral view. "
            "Compared with prior, unchanged edema. "
            "Opacity on the lateral view is unchanged from prior. "
            "Left lateral costophrenic angle is sharp."
        )
        reasons = {item["sentence"]: item["reasons"] for item in result["removed"]}
        self.assertEqual(
            reasons["Retrocardiac opacity on the lateral view."], ["lateral_view"]
        )
        self.assertEqual(reasons["Compared with prior, unchanged edema."], ["comparison"])
        self.assertEqual(
            reasons["Opacity on the lateral view is unchanged from prior."],
            ["comparison", "lateral_view"],
        )
        self.assertEqual(result["target"], "Left lateral costophrenic angle is sharp.")
        kept, removed = strip_unsupported_report_text(
            "FINDINGS: Lateral view shows effusion. No pneumothorax."
        )
        self.assertEqual(kept, "No pneumothorax.")
        self.assertEqual(removed, ["Lateral view shows effusion."])

    def test_lateral_policy_keep(self):
        result = clean_report_target("Lateral view shows effusion.", False)
        self.assertEqual(result["target"], "Lateral view shows effusion.")

    def test_mimic_section_extraction(self):
        sections = extract_report_sections(MIMIC_STYLE_REPORT)
        self.assertEqual(sections["target_sections"], ["findings", "impression"])
        self.assertEqual(
            sections["sections_present"],
            ["preamble", "examination", "indication", "technique", "comparison", "findings", "impression"],
        )
        self.assertNotIn("PA and lateral", sections["target_text"])
        self.assertNotIn("cough", sections["target_text"])
        self.assertIn("LUNGS: Clear.", sections["target_text"])
        cleaned = clean_report_target(MIMIC_STYLE_REPORT)
        self.assertEqual(
            cleaned["target"],
            "There is no focal consolidation, pleural effusion or pneumothorax. "
            "The left lateral costophrenic angle is sharp. LUNGS: Clear. "
            "No acute cardiopulmonary process.",
        )

    def test_impression_only_and_missing_target_sections(self):
        impression_only = extract_report_sections(
            "                FINAL REPORT\n HISTORY:  Cough.\n\n IMPRESSION:  1. No pneumonia. 2. Interval improvement.\n"
        )
        self.assertEqual(impression_only["target_sections"], ["impression"])
        cleaned = clean_report_target(
            "                FINAL REPORT\n HISTORY:  Cough.\n\n IMPRESSION:  1. No pneumonia. 2. Interval improvement.\n"
        )
        self.assertEqual(cleaned["target"], "1. No pneumonia.")
        no_target = extract_report_sections(
            "                FINAL REPORT\n INDICATION:  Cough.\n TECHNIQUE:  PA.\n"
        )
        self.assertEqual(no_target["target_text"], "")
        self.assertEqual(no_target["target_sections"], [])
        unsectioned = extract_report_sections(
            "                FINAL REPORT\n CHEST RADIOGRAPH\n\n Lungs are clear.\n"
        )
        self.assertEqual(unsectioned["target_sections"], ["last_paragraph"])
        self.assertEqual(unsectioned["target_text"], "Lungs are clear.")
        caption = extract_report_sections("Lungs are clear. No effusion.")
        self.assertEqual(caption["target_sections"], ["unsectioned"])
        lower_inline = extract_report_sections("Lungs clear, see impression: none.")
        self.assertEqual(lower_inline["target_sections"], ["unsectioned"])


class UnlabeledBodyFallbackTests(unittest.TestCase):
    def test_reason_header_then_body(self):
        sections = extract_report_sections(REASON_THEN_BODY)
        self.assertEqual(sections["target_sections"], ["unlabeled_body_fallback"])
        self.assertEqual(sections["sections_present"], ["preamble", "indication"])
        self.assertNotIn("chest pain", sections["target_text"])
        self.assertNotIn("shortness of breath", sections["target_text"])
        cleaned = clean_report_target(REASON_THEN_BODY)
        self.assertEqual(
            cleaned["target"],
            "Heart size is normal. No pleural effusion. No pneumothorax is seen.",
        )
        reasons = [item["reasons"] for item in cleaned["removed"]]
        self.assertEqual(reasons, [["comparison"], ["comparison"]])

    def test_wet_read_is_never_target(self):
        sections = extract_report_sections(WET_READ_THEN_BODY)
        self.assertEqual(sections["target_sections"], ["unlabeled_body_fallback"])
        self.assertEqual(
            sections["sections_present"], ["wet_read", "preamble", "indication"]
        )
        self.assertNotIn("ETT 4 cm", sections["target_text"])
        self.assertNotIn("arrest", sections["target_text"])
        self.assertIn("NG tube tip is in the stomach.", sections["target_text"])
        self.assertTrue(
            sections["target_text"].endswith("No pleural effusion or pneumothorax.")
        )
        cleaned = clean_report_target(WET_READ_THEN_BODY)
        self.assertNotIn("Retrocardiac opacity is unchanged", cleaned["target"])

    def test_title_reason_comparison_layout(self):
        cleaned = clean_report_target(TITLE_REASON_COMPARISON_BODY)
        self.assertEqual(cleaned["target_sections"], ["unlabeled_body_fallback"])
        self.assertNotIn("hypoxia", cleaned["target"])
        self.assertNotIn("SINGLE FRONTAL", cleaned["target"])
        self.assertEqual(
            cleaned["target"],
            "Moderate cardiomegaly. Mild pulmonary edema has improved. "
            "ET tube is in standard position.",
        )
        reasons = {item["sentence"]: item["reasons"] for item in cleaned["removed"]}
        self.assertEqual(reasons["Comparison is made with prior study ___."], ["comparison"])
        self.assertEqual(
            reasons["Opacity is better seen on the lateral view."], ["lateral_view"]
        )

    def test_empty_header_line_and_trailing_notification(self):
        text = (
            "                FINAL REPORT\n INDICATION:\n\n Cough and fever.\n\n"
            " Lungs are clear.\n\n NOTIFICATION:  Discussed with Dr. ___.\n"
        )
        sections = extract_report_sections(text)
        self.assertEqual(sections["target_text"], "Lungs are clear.")
        self.assertEqual(sections["target_sections"], ["unlabeled_body_fallback"])

    def test_header_only_reports_stay_empty(self):
        indication_only = (
            "                FINAL REPORT\n EXAMINATION:  CHEST (PORTABLE AP)\n\n"
            " INDICATION:  ___ year old man with fever  // eval\n eval\n"
        )
        self.assertEqual(extract_report_sections(indication_only)["target_text"], "")
        recommendation_only = (
            "                FINAL REPORT\n INDICATION:  Cough.\n\n"
            " RECOMMENDATION(S):  Lungs are clear.\n"
        )
        result = extract_report_sections(recommendation_only)
        self.assertEqual(result["target_text"], "")
        self.assertEqual(result["target_sections"], [])

    def test_header_present_reports_do_not_use_fallback(self):
        text = (
            "                FINAL REPORT\n INDICATION:  Cough.\n\n Stray paragraph.\n\n"
            " IMPRESSION:  No acute process.\n"
        )
        self.assertEqual(extract_report_sections(text)["target_text"], "No acute process.")
        self.assertEqual(
            extract_report_sections(MIMIC_STYLE_REPORT)["target_sections"],
            ["findings", "impression"],
        )
        findings_only = "                FINAL REPORT\n HISTORY:  Cough.\n\n Extra.\n\n FINDINGS:  Clear lungs.\n"
        self.assertEqual(extract_report_sections(findings_only)["target_text"], "Clear lungs.")

    def test_report_target_source_categories(self):
        self.assertEqual(report_target_source("findings|impression"), "both")
        self.assertEqual(report_target_source("impression|findings"), "both")
        self.assertEqual(report_target_source("findings_impression"), "both")
        self.assertEqual(report_target_source("findings"), "findings")
        self.assertEqual(report_target_source("impression"), "impression")
        self.assertEqual(report_target_source("unlabeled_body_fallback"), "fallback")
        self.assertEqual(report_target_source(""), "none")


class CarveoutTests(unittest.TestCase):
    def _splits(self):
        rows = []
        for patient in range(200):
            for study in range(2):
                rows.append((str(10000000 + patient), f"{patient}{study}", f"d{patient}-{study}", "train"))
        for patient in range(200, 230):
            rows.append((str(10000000 + patient), f"{patient}0", f"d{patient}", "val"))
        for patient in range(230, 260):
            rows.append((str(10000000 + patient), f"{patient}0", f"d{patient}", "test"))
        return pd.DataFrame(rows, columns=["subject_id", "study_id", "dicom_id", "split"])

    def test_patient_level_disjoint_and_deterministic(self):
        splits = self._splits()
        first, info = assign_validation_carveout(splits, 0.05, 20261015)
        second, _ = assign_validation_carveout(splits.sample(frac=1.0, random_state=1), 0.05, 20261015)
        other, _ = assign_validation_carveout(splits, 0.05, 7)
        carved = set(first.loc[first["split_source"] == "train_carveout", "subject_id"])
        self.assertEqual(len(carved), 10)
        self.assertEqual(info["carveout_patients"], 10)
        self.assertEqual(info["carveout_studies"], 20)
        self.assertEqual(
            carved, set(second.loc[second["split_source"] == "train_carveout", "subject_id"])
        )
        self.assertNotEqual(
            carved, set(other.loc[other["split_source"] == "train_carveout", "subject_id"])
        )
        train_patients = set(first.loc[first["split"] == "train", "subject_id"])
        val_patients = set(first.loc[first["split"] == "val", "subject_id"])
        test_patients = set(first.loc[first["split"] == "test", "subject_id"])
        self.assertFalse(train_patients & val_patients)
        self.assertFalse(train_patients & test_patients)
        self.assertFalse(val_patients & test_patients)
        self.assertTrue(carved <= val_patients)
        self.assertTrue(
            (first.loc[first["subject_id"].isin(carved), "split"] == "val").all()
        )
        self.assertTrue(
            (first.loc[first["official_split"] == "test", "split"] == "test").all()
        )
        self.assertTrue(
            (first.loc[first["official_split"] == "val", "split_source"] == "official").all()
        )

    def test_zero_fraction_changes_nothing(self):
        splits = self._splits()
        result, info = assign_validation_carveout(splits, 0.0, 1)
        self.assertEqual(info["carveout_patients"], 0)
        self.assertTrue((result["split"] == result["official_split"]).all())


class LedgerBuildTests(unittest.TestCase):
    def test_build_uses_ledger_original_hash_and_logs_missing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = []
            for patient in range(40):
                subject = 10000100 + patient
                rows.append((subject, 50000100 + patient, f"pa-{patient:02d}", "train", "PA"))
                rows.append((subject, 50000100 + patient, f"lat-{patient:02d}", "train", "LATERAL"))
            rows.append((10000900, 50000900, "val-ap", "validate", "AP"))
            rows.append((10000901, 50000901, "test-pa", "test", "PA"))
            rows.append((10000902, 50000902, "test-pa-dup", "test", "PA"))
            rows.append((10000903, 50000903, "test-unlisted", "test", "AP"))
            _write_synthetic_tables(root, rows)

            ledger_rows = []
            for subject, study, dicom, _, view in rows:
                if dicom == "test-unlisted":
                    continue
                relative = f"files/p{str(subject)[:2]}/p{subject}/s{study}/{dicom}.jpg"
                stored = root / "images" / relative
                original = hashlib.sha256(f"original-{dicom}".encode()).hexdigest()
                if dicom in {"test-pa", "test-pa-dup"}:
                    original = hashlib.sha256(b"same-original-bytes").hexdigest()
                ledger_rows.append(
                    {
                        "relative_image_path": relative,
                        "sha256_original": original,
                        "bytes_original": 1000,
                        "width_original": 2544,
                        "height_original": 3056,
                        "width_stored": 16,
                        "height_stored": 16,
                        "sha256_stored": hashlib.sha256(stored.read_bytes()).hexdigest(),
                        "status": "ok",
                    }
                )
            ledger_rows.append({**ledger_rows[0], "status": "http_error"})
            ledger_rows.append({**ledger_rows[2], "status": "http_error"})
            ledger_rows.append({**ledger_rows[2], "status": "ok"})
            pd.DataFrame(ledger_rows).to_csv(root / "ledger.csv", index=False)

            config = CohortConfig(
                metadata_csv=str(root / "metadata.csv"),
                split_csv=str(root / "split.csv"),
                labels_csv=str(root / "labels.csv"),
                image_root=str(root / "images"),
                output_dir=str(root / "output"),
                reports_root=str(root / "reports"),
                image_hash_ledger=str(root / "ledger.csv"),
                val_carveout_fraction=0.05,
                near_duplicate_hamming=0,
            )
            summary = build_experiment1_cohort(config)
            manifest = pd.read_csv(root / "output" / "manifest.csv", dtype=str)
            exclusions = pd.read_csv(root / "output" / "exclusions.csv", dtype=str)
            reasons = dict(zip(exclusions["dicom_id"], exclusions["reason"]))

            self.assertEqual(reasons["test-unlisted"], "image_missing_from_hash_ledger")
            # Last ledger row wins: a later failure supersedes an earlier success.
            self.assertEqual(reasons["pa-00"], "image_ledger_status_not_ok")
            self.assertNotIn("pa-01", reasons)
            self.assertEqual(reasons["test-pa-dup"], "exact_image_duplicate_within_split")
            self.assertEqual(reasons["lat-00"], "non_frontal_image_not_input")
            self.assertFalse(summary["gate_checks"]["no_missing_or_unverified_images"])
            self.assertFalse(summary["completion_gate_passed"])
            self.assertEqual(summary["image_hash_source"], "ledger_sha256_original")
            self.assertEqual(
                set(manifest["image_sha256_source"]), {"ledger_sha256_original"}
            )
            pa = manifest.set_index("dicom_id").loc["pa-01"]
            self.assertEqual(
                pa["image_sha256"], hashlib.sha256(b"original-pa-01").hexdigest()
            )
            self.assertNotEqual(pa["image_sha256"], pa["image_sha256_stored"])
            self.assertEqual(pa["study_has_lateral"], "True")
            self.assertEqual(pa["study_image_count"], "2")

            carved = manifest[manifest["split_source"] == "train_carveout"]
            self.assertEqual(carved["subject_id"].nunique(), 2)
            self.assertTrue((carved["split"] == "val").all())
            self.assertTrue((carved["official_split"] == "train").all())
            self.assertTrue(summary["gate_checks"]["patient_overlap_is_zero"])
            self.assertTrue(summary["gate_checks"]["official_test_untouched"])
            self.assertTrue(summary["gate_checks"]["one_image_per_study"])

            self.assertTrue(
                manifest["report_target"].str.contains("lateral costophrenic").all()
            )
            self.assertFalse(manifest["report_target"].str.contains("lateral view").any())
            self.assertTrue((manifest["lateral_view_sentence_count"] == "1").all())
            self.assertTrue((manifest["comparison_sentence_count"] == "1").all())
            self.assertTrue(
                (manifest["report_target_sections"] == "findings|impression").all()
            )
            self.assertTrue((manifest["report_target_source"] == "both").all())
            self.assertEqual(
                summary["report_targets_before_exclusion_by_split"]["test"]["empty_target_reasons"],
                {},
            )
            self.assertEqual(summary["included_by_split"]["test"]["report_target_source"], {"both": 1})
            removed = pd.read_csv(root / "output" / "removed_report_sentences.csv")
            self.assertEqual(set(removed["reason"]), {"comparison", "lateral_view"})
            protocol = json.loads((root / "output" / "protocol.json").read_text())
            self.assertEqual(protocol["input_condition_role"], "primary")
            self.assertEqual(protocol["design_decision_date"], "2026-10-15")

    def test_plan_download_ignore_report_source_covers_all_splits(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = [
                (10000001, 50000001, "pa-1", "train", "PA"),
                (10000001, 50000001, "lat-1", "train", "LATERAL"),
                (10000002, 50000002, "ap-2", "validate", "AP"),
                (10000003, 50000003, "ap-3", "test", "AP"),
                (10000003, 50000003, "pa-3", "test", "PA"),
                (10000004, 50000004, "lat-4", "test", "LATERAL"),
            ]
            _write_synthetic_tables(root, rows)
            config = CohortConfig(
                metadata_csv=str(root / "metadata.csv"),
                split_csv=str(root / "split.csv"),
                labels_csv=str(root / "labels.csv"),
                image_root=str(root / "images"),
                output_dir=str(root / "output"),
            )
            summary = plan_experiment1_download(
                config, root / "plan", ignore_report_source=True
            )
            paths = (root / "plan" / "selected_image_paths.txt").read_text().split()
            self.assertEqual(
                sorted(paths),
                sorted(
                    [
                        "files/p10/p10000001/s50000001/pa-1.jpg",
                        "files/p10/p10000002/s50000002/ap-2.jpg",
                        "files/p10/p10000003/s50000003/pa-3.jpg",
                    ]
                ),
            )
            self.assertTrue(summary["plan_valid_for_download"])
            self.assertTrue(summary["report_source_ignored"])

            (root / "reports" / "files" / "p10" / "p10000003" / "s50000003.txt").write_text(
                WET_READ_THEN_BODY
            )
            reports_config = CohortConfig(
                **{**config.__dict__, "reports_root": str(root / "reports")}
            )
            with_reports = plan_experiment1_download(reports_config, root / "plan_r")
            self.assertTrue(with_reports["plan_valid_for_download"])
            self.assertEqual(with_reports["selected_images"], 3)
            coverage = with_reports["report_target_coverage_by_split"]
            self.assertEqual(coverage["test"]["target_source"], {"fallback": 1})
            self.assertEqual(coverage["train"]["target_source"], {"both": 1})
            self.assertEqual(coverage["train"]["empty_target_reasons"], {})
            plan = pd.read_csv(root / "plan_r" / "download_plan.csv")
            self.assertEqual(
                plan.set_index("dicom_id").loc["pa-3", "report_target_source"], "fallback"
            )


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class PopulationRestrictionTests(unittest.TestCase):
    """train_subset_manifest and holdout_subject_ids_csv."""

    def _rows(self):
        rows = []
        for patient in range(6):
            subject = 10000200 + patient
            for study in range(2):
                study_id = 50000200 + patient * 10 + study
                rows.append((subject, study_id, f"tr-{patient}-{study}", "train", "PA"))
                rows.append((subject, study_id, f"trlat-{patient}-{study}", "train", "LATERAL"))
        rows.append((10000300, 50000300, "va-0", "validate", "AP"))
        rows.append((10000301, 50000301, "va-1", "validate", "AP"))
        rows.append((10000400, 50000400, "te-0", "test", "PA"))
        rows.append((10000401, 50000401, "te-1", "test", "PA"))
        return rows

    def _setup(self, root, subset_patients=(0, 1, 2)):
        rows = self._rows()
        _write_synthetic_tables(root, rows)
        subset = [
            {"subject_id": subject, "study_id": study, "dicom_id": dicom}
            for subject, study, dicom, split, view in rows
            if split == "train" and view == "PA" and subject - 10000200 in subset_patients
        ]
        pd.DataFrame(subset).to_csv(root / "subset.csv", index=False)
        # Train images outside the subset were never downloaded.
        for subject, study, dicom, split, _ in rows:
            if split == "train" and subject - 10000200 not in subset_patients:
                (
                    root / "images" / "files" / f"p{str(subject)[:2]}" / f"p{subject}"
                    / f"s{study}" / f"{dicom}.jpg"
                ).unlink()
        return rows

    def _config(self, root, **overrides):
        values = dict(
            metadata_csv=str(root / "metadata.csv"),
            split_csv=str(root / "split.csv"),
            labels_csv=str(root / "labels.csv"),
            image_root=str(root / "images"),
            output_dir=str(root / "output"),
            reports_root=str(root / "reports"),
            val_carveout_fraction=0.0,
            near_duplicate_hamming=0,
            train_subset_manifest=str(root / "subset.csv"),
            train_subset_manifest_sha256=_sha(root / "subset.csv"),
        )
        values.update(overrides)
        return CohortConfig(**values)

    def test_train_subset_restricts_train_only_and_is_not_missing_image(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._setup(root)
            summary = build_experiment1_cohort(self._config(root), workers=1)
            manifest = pd.read_csv(root / "output" / "manifest.csv", dtype=str)
            exclusions = pd.read_csv(root / "output" / "exclusions.csv", dtype=str)
            train = manifest[manifest["split"] == "train"]
            self.assertEqual(train["subject_id"].nunique(), 3)
            self.assertEqual(len(train), 6)
            self.assertEqual(set(manifest.loc[manifest["split"] == "val", "dicom_id"]), {"va-0", "va-1"})
            self.assertEqual(set(manifest.loc[manifest["split"] == "test", "dicom_id"]), {"te-0", "te-1"})
            subset_rows = exclusions[exclusions["reason"] == "train_not_in_prespecified_subset"]
            self.assertEqual(len(subset_rows), 6)
            self.assertTrue((subset_rows["dicom_id"].str.startswith("tr-")).all())
            self.assertNotIn("missing_image_file", set(exclusions["reason"]))
            self.assertEqual(summary["exclusions"]["train_not_in_prespecified_subset"], 6)
            self.assertEqual(summary["image_availability_exclusions"], 0)
            self.assertTrue(summary["gate_checks"]["no_missing_or_unverified_images"])
            self.assertTrue(summary["gate_checks"]["train_subset_manifest_fully_matched"])
            info = summary["train_subset"]
            self.assertTrue(info["sha256_verified"])
            self.assertEqual(info["unique_studies"], 6)
            self.assertEqual(info["train_rows_excluded"], 6)
            self.assertEqual(info["patients_split_by_subset"], 0)
            stages = [item["stage"] for item in summary["flow"]]
            self.assertLess(
                stages.index("prespecified_train_subset"), stages.index("image_availability_checks")
            )
            protocol = json.loads((root / "output" / "protocol.json").read_text())
            self.assertEqual(protocol["train_subset"]["sha256"], _sha(root / "subset.csv"))
            self.assertEqual(protocol["train_subset"]["exclusion_reason"], "train_not_in_prespecified_subset")
            self.assertIsNone(protocol["holdout_subject_ids_csv"])
            for name in ["cohort_flow.png", "split_label_prevalence.png", "duplicate_overlap_audit.png"]:
                self.assertTrue((root / "output" / "figures" / name).is_file())

    def test_manifest_hash_mismatch_fails_before_build(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._setup(root)
            config = self._config(root, train_subset_manifest_sha256="0" * 64)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                build_experiment1_cohort(config)
            self.assertFalse((root / "output").exists())

    def test_manifest_requires_hash_and_valid_format(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._setup(root)
            with self.assertRaisesRegex(ValueError, "required"):
                build_experiment1_cohort(self._config(root, train_subset_manifest_sha256=None))
            with self.assertRaisesRegex(ValueError, "64-character"):
                build_experiment1_cohort(self._config(root, train_subset_manifest_sha256="abc"))
            with self.assertRaisesRegex(ValueError, "is not"):
                build_experiment1_cohort(
                    self._config(root, train_subset_manifest=None)
                )

    def test_manifest_with_val_or_test_study_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._setup(root)
            subset = pd.read_csv(root / "subset.csv", dtype=str)
            subset = pd.concat(
                [subset, pd.DataFrame([{"subject_id": "10000400", "study_id": "50000400", "dicom_id": "te-0"}])]
            )
            subset.to_csv(root / "subset.csv", index=False)
            config = self._config(root, train_subset_manifest_sha256=_sha(root / "subset.csv"))
            with self.assertRaisesRegex(ValueError, "not train"):
                build_experiment1_cohort(config)

    def test_unmatched_manifest_study_fails_gate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._setup(root)
            subset = pd.read_csv(root / "subset.csv", dtype=str)
            subset = pd.concat(
                [subset, pd.DataFrame([{"subject_id": "19999999", "study_id": "59999999", "dicom_id": "x"}])]
            )
            subset.to_csv(root / "subset.csv", index=False)
            config = self._config(root, train_subset_manifest_sha256=_sha(root / "subset.csv"))
            summary = build_experiment1_cohort(config, workers=1)
            self.assertFalse(summary["gate_checks"]["train_subset_manifest_fully_matched"])
            self.assertEqual(summary["train_subset"]["manifest_pairs_not_in_split_table"], 1)

    def test_apply_train_subset_keeps_val_test(self):
        frame = pd.DataFrame(
            [
                ("1", "11", "a", "train"),
                ("1", "12", "b", "train"),
                ("2", "21", "c", "train"),
                ("3", "31", "d", "val"),
                ("4", "41", "e", "test"),
            ],
            columns=["subject_id", "study_id", "dicom_id", "split"],
        )
        lookup = {(row.subject_id, row.study_id): row.split for row in frame.itertuples()}
        kept, excluded, info = apply_train_subset(frame, {("1", "11")}, lookup)
        self.assertEqual(sorted(kept["dicom_id"]), ["a", "d", "e"])
        self.assertEqual({row["dicom_id"] for row in excluded}, {"b", "c"})
        self.assertEqual(info["patients_split_by_subset"], 1)

    def test_holdout_removes_train_val_but_never_test(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._setup(root)
            pd.DataFrame({"subject_id": ["10000200", "10000300", "10000400"]}).to_csv(
                root / "holdout.csv", index=False
            )
            config = self._config(
                root,
                holdout_subject_ids_csv=str(root / "holdout.csv"),
                holdout_subject_ids_sha256=_sha(root / "holdout.csv"),
            )
            summary = build_experiment1_cohort(config, workers=1)
            manifest = pd.read_csv(root / "output" / "manifest.csv", dtype=str)
            exclusions = pd.read_csv(root / "output" / "exclusions.csv", dtype=str)
            held = exclusions[exclusions["reason"] == "holdout_subject_removed"]
            self.assertEqual(set(held["subject_id"]), {"10000200", "10000300"})
            self.assertNotIn("10000200", set(manifest["subject_id"]))
            self.assertNotIn("10000300", set(manifest["subject_id"]))
            self.assertIn("10000400", set(manifest.loc[manifest["split"] == "test", "subject_id"]))
            self.assertEqual(summary["subject_holdout"]["holdout_subjects_in_test_kept"], 1)
            self.assertTrue(summary["gate_checks"]["holdout_subjects_absent_from_train_val"])
            self.assertTrue(summary["gate_checks"]["official_test_untouched"])
            # Subject 10000200 was in the subset; its studies are now unmatched.
            self.assertFalse(summary["gate_checks"]["train_subset_manifest_fully_matched"])
            bad = CohortConfig(**{**config.__dict__, "holdout_subject_ids_sha256": "f" * 64})
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                build_experiment1_cohort(bad)


class ImageStatisticTests(unittest.TestCase):
    def _images(self, root):
        base = Image.new("L", (128, 160))
        base.putdata([(x * 7 + y * 3) % 256 for y in range(160) for x in range(128)])
        paths = {}
        paths["a"] = root / "a.png"
        base.save(paths["a"])
        paths["b"] = root / "b.png"
        base.point(lambda value: min(255, value + 2)).save(paths["b"])
        other = Image.new("L", (128, 160))
        other.putdata([((x // 9) * 37 + (y // 5) * 91) % 256 for y in range(160) for x in range(128)])
        paths["c"] = root / "c.png"
        other.save(paths["c"])
        return paths

    def test_parallel_hashes_match_serial(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = []
            for index in range(300):
                image = Image.new("L", (16, 16), color=index % 256)
                image.putpixel((index % 16, 0), 255 - index % 256)
                path = root / f"{index}.png"
                image.save(path)
                paths.append(str(path))
            serial = compute_image_hashes(paths, workers=1)
            parallel = compute_image_hashes(paths, workers=3)
            self.assertEqual(serial, parallel)
            self.assertEqual(serial[0][5], sha256_file(Path(paths[5])))
            self.assertEqual(serial[1][7], f"{image_dhash(Path(paths[7])):016x}")

    def test_pair_statistics_and_proposed_buckets(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = self._images(root)
            frame = pd.DataFrame(
                [
                    ("a", "1", "11", str(paths["a"]), "PA", "21800101"),
                    ("b", "2", "21", str(paths["b"]), "PA", "21800101"),
                    ("c", "1", "12", str(paths["c"]), "AP", "21800111"),
                ],
                columns=["dicom_id", "subject_id", "study_id", "image_path", "view_position", "StudyDate"],
            )
            pairs = [
                {"left_dicom_id": "a", "right_dicom_id": "b", "left_subject_id": "1",
                 "right_subject_id": "2", "left_split": "train", "right_split": "test",
                 "hamming_distance": 0, "cross_split": True},
                {"left_dicom_id": "a", "right_dicom_id": "c", "left_subject_id": "1",
                 "right_subject_id": "1", "left_split": "train", "right_split": "train",
                 "hamming_distance": 3, "cross_split": False},
            ]
            stats = near_duplicate_pair_statistics(pairs, frame, workers=1)
            self.assertGreater(stats[0]["pixel_correlation_256"], 0.99)
            self.assertGreater(stats[0]["ssim_256"], 0.9)
            self.assertEqual(stats[0]["proposed_rule_bucket"], "confirmed_duplicate")
            self.assertFalse(stats[0]["same_subject"])
            self.assertTrue(stats[0]["same_study_date"])
            self.assertTrue(stats[1]["same_subject"])
            self.assertFalse(stats[1]["same_study"])
            self.assertEqual(stats[1]["study_date_gap_days"], 10)
            self.assertFalse(stats[1]["same_view"])
            self.assertLess(stats[1]["pixel_correlation_256"], 0.9)
            self.assertEqual(stats[1]["proposed_rule_bucket"], "not_duplicate")
            self.assertEqual(stats[0]["decision"] if "decision" in stats[0] else "", "")
        self.assertEqual(proposed_near_duplicate_bucket(0.98), "confirmed_duplicate")
        self.assertEqual(proposed_near_duplicate_bucket(0.95), "manual")
        self.assertEqual(proposed_near_duplicate_bucket(0.90), "not_duplicate")
        self.assertEqual(proposed_near_duplicate_bucket(float("nan")), "manual")


if __name__ == "__main__":
    unittest.main()
