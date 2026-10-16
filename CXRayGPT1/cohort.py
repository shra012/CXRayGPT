"""Leakage-free MIMIC-CXR cohort reconstruction for Experiment 1.

This module deliberately does not reuse the legacy report-keyword label extractor.
Labels and splits come from the official MIMIC-CXR-JPG tables, while report targets
come from either the original report tree or an explicitly versioned annotation file.

Prespecified design decisions (2026-10-15):

* Primary input condition ``one_frontal_per_study``: every official study with at
  least one PA/AP/AP AXIAL image contributes exactly one frontal image, chosen by
  view priority PA < AP < AP AXIAL and then lowest ``dicom_id`` (lexicographic).
* Sensitivity input condition ``single_frontal_single_image_study``: the earlier
  strict condition (studies containing exactly one image, which is frontal).
* Report targets keep FINDINGS/IMPRESSION text only and remove sentences that
  depend on priors/comparisons or on the lateral view, logged with reason codes.
* Validation is enlarged by a seeded, patient-level carve-out of official-train
  patients. The official test split is never modified.
* When images are stored resized, exact-duplicate auditing uses the original-file
  SHA-256 recorded by the download ledger.
* Optional ``train_subset_manifest``: a prespecified, checksum-verified list of
  (subject_id, study_id) pairs restricts the *train* split only (val/test are never
  subset). Train studies outside it are logged as ``train_not_in_prespecified_subset``.
* Near-duplicate audit (amendment v1 2026-10-15, v3 2026-10-16): two-stage,
  crop/shift/rotation-tolerant method in ``CXRayGPT1.near_duplicates`` (exact kNN
  on multi-view global descriptors, then symmetric ECC registration confirmed by
  registered NCC and band-pass NCC) with thresholds frozen after validation and a
  prespecified acceptance criterion; it replaces the 64-bit dHash queue.
* Optional ``holdout_subject_ids_csv`` (default null): checksum-verified subjects
  removed from train and val (logged as ``holdout_subject_removed``); the official
  test split is never modified. Used for the MS-CXR holdout (user decision
  2026-10-15).
* Optional ``report_targets_file`` (default null): checksum-verified precomputed
  report targets replace the rule-based targets (see PRECOMPUTED_TARGETS_RULE).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image

from . import near_duplicates as nd


DESIGN_DECISION_DATE = "2026-10-15"

MIMIC_CXR_LABELS = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Enlarged Cardiomediastinum",
    "Fracture",
    "Lung Lesion",
    "Lung Opacity",
    "No Finding",
    "Pleural Effusion",
    "Pleural Other",
    "Pneumonia",
    "Pneumothorax",
    "Support Devices",
]

FRONTAL_VIEWS = {"AP", "PA", "AP AXIAL"}
LATERAL_VIEWS = {"LATERAL", "LL", "XTABLE LATERAL"}
VIEW_PRIORITY = {"PA": 0, "AP": 1, "AP AXIAL": 2}

PRIMARY_INPUT_CONDITION = "one_frontal_per_study"
SENSITIVITY_INPUT_CONDITION = "single_frontal_single_image_study"
INPUT_CONDITIONS = {
    PRIMARY_INPUT_CONDITION: "primary",
    SENSITIVITY_INPUT_CONDITION: "sensitivity",
}
FRONTAL_SELECTION_RULE = (
    "For each official (subject_id, study_id), consider images whose normalized "
    "ViewPosition is PA, AP, or AP AXIAL. Select exactly one: lowest view priority "
    "(PA=0, AP=1, AP AXIAL=2), ties broken by the lexicographically lowest dicom_id. "
    "Studies without any frontal image contribute nothing. Other images in the "
    "study are not model inputs."
)
SENSITIVITY_SELECTION_RULE = (
    "Studies containing exactly one image, whose normalized ViewPosition is PA, "
    "AP, or AP AXIAL."
)

COMPARISON_RE = re.compile(
    r"\b(compare[ds]?\s+(?:to|with)|comparison|prior|previous|previously|"
    r"interval|unchanged|stable\s+since|since\s+(?:the\s+)?(?:last|prior)|"
    r"new\s+since|resolved\s+since)\b",
    re.IGNORECASE,
)

# Sentences that refer to the lateral *view* (not lateral anatomy). Anatomical uses
# such as "left lateral costophrenic angle" or "lateral aspect" never match because
# every pattern requires a view noun, a paired frontal view, or a view-like clause.
_LATERAL_ANATOMY_NOUNS = (
    r"aspects?|sides?|walls?|chest\s+wall|margins?|borders?|portions?|segments?|"
    r"edges?|surfaces?|costophrenic|recess(?:es)?|ribs?|basal|basilar|apical|"
    r"hemithorax|left|right|upper|lower|mid|parts?|decubitus|thoracic|pleura\w*|"
    r"lung|base|bases|clavicle|humerus|scapula|soft\s+tissues?"
)
LATERAL_VIEW_PATTERNS = [
    # "lateral view(s)", "lateral radiograph", "lateral chest film", "lateral projection".
    r"\blateral\s+(?:chest\s+)?(?:views?|radiographs?|projections?|films?|images?|"
    r"exams?|examinations?|study|studies|x-?rays?)\b",
    # "PA and lateral", "frontal and lateral", "lateral and frontal".
    r"\b(?:pa|ap|frontal|posteroanterior|anteroposterior)\s*(?:and|&|/)\s*lateral\b",
    r"\blateral\s*(?:and|&|/)\s*(?:pa|ap|frontal)\b",
    # "on (the) lateral" used as the view noun: end of clause or a clause word follows.
    r"\b(?:on|in|from)\s+(?:the\s+)?lateral(?=\s*(?:[.,;:)]|$)|\s+(?:only|there|is|"
    r"are|was|were|it|this|which|where|as|but|and\s+(?:frontal|pa|ap)\b|suggest\w*|"
    r"demonstrat\w*|show\w*|confirm\w*|seen|visible|appear\w*)\b)",
    # "the lateral demonstrates/shows/...".
    r"\bthe\s+lateral\s+(?:demonstrat\w*|show\w*|reveal\w*|suggest\w*|confirm\w*)\b",
    # "seen (only) on the lateral <anything but an anatomical noun>".
    r"\b(?:seen|visible|evident|apparent|identified|noted|visualized|appreciated)\s+"
    r"(?:only\s+)?on\s+(?:the\s+)?lateral\b(?!\s+(?:" + _LATERAL_ANATOMY_NOUNS + r")\b)",
]
LATERAL_VIEW_RE = re.compile("|".join(LATERAL_VIEW_PATTERNS), re.IGNORECASE)

# Known MIMIC-CXR section headers mapped to canonical names. Only these act as section
# boundaries, so structured sub-headings inside FINDINGS (e.g. "LUNGS:") stay in the
# target. Typos follow the official MIMIC-CXR section parser's mapping.
REPORT_SECTION_ALIASES = {
    "findings": "findings",
    "finding": "findings",
    "findins": "findings",
    "findngs": "findings",
    "findnings": "findings",
    "finidngs": "findings",
    "findings and impression": "findings_impression",
    "impression and findings": "findings_impression",
    "findings/impression": "findings_impression",
    "impression/findings": "findings_impression",
    "impression": "impression",
    "impressions": "impression",
    "impresson": "impression",
    "impresion": "impression",
    "imprssion": "impression",
    "impession": "impression",
    "conclusion": "impression",
    "conclusions": "impression",
    "final report": "preamble",
    "examination": "examination",
    "exam": "examination",
    "type of examination": "examination",
    "procedure": "examination",
    "indication": "indication",
    "indications": "indication",
    "clinical indication": "indication",
    "reason for examination": "indication",
    "reason for exam": "indication",
    "history": "history",
    "clinical history": "history",
    "patient history": "history",
    "clinical information": "history",
    "technique": "technique",
    "comparison": "comparison",
    "comparisons": "comparison",
    "comparison exam": "comparison",
    "comparison film": "comparison",
    "reference exam": "comparison",
    "wet read": "wet_read",
    "wetread": "wet_read",
    "notification": "notification",
    "notifications": "notification",
    "recommendation": "recommendation",
    "recommendations": "recommendation",
    "recommendation(s)": "recommendation",
    "addendum": "addendum",
    "comment": "comment",
    "comments": "comment",
    "provisional findings impression (pfi)": "provisional_findings_impression",
    "pfi": "provisional_findings_impression",
}
TARGET_SECTIONS = ("findings", "findings_impression", "impression")


def _section_header_pattern() -> re.Pattern:
    names = sorted(
        (name for name in REPORT_SECTION_ALIASES if name != "final report"),
        key=len,
        reverse=True,
    )
    alternatives = []
    for name in names:
        escaped = re.escape(name)
        escaped = escaped.replace(r"\ ", r"\s+").replace("/", r"\s*/\s*")
        alternatives.append(escaped)
    return re.compile(
        r"(?<![A-Za-z])(?P<name>" + "|".join(alternatives) + r")[ \t]*:",
        re.IGNORECASE,
    )


SECTION_HEADER_RE = _section_header_pattern()


def _canonical_section(name: str) -> str:
    key = re.sub(r"\s*/\s*", "/", re.sub(r"\s+", " ", name.strip().lower()))
    return REPORT_SECTION_ALIASES[key]
FINAL_REPORT_RE = re.compile(r"(?m)^[ \t]*FINAL REPORT[ \t]*$")
# Non-target sections whose trailing paragraphs may hold an unlabeled narrative body.
FALLBACK_ANCHOR_SECTIONS = ("examination", "indication", "history", "technique", "comparison")
PARAGRAPH_SPLIT_RE = re.compile(r"\n[ \t]*\n")
SECTION_EXTRACTION_RULE = (
    "Headers are the known MIMIC-CXR section names (REPORT_SECTION_ALIASES) followed "
    "by ':'; they must be uppercase, or Title case at the start of a line. The "
    "'FINAL REPORT' marker line is also a section boundary (it ends a WET READ). "
    "(1) Target = bodies of FINDINGS, FINDINGS AND IMPRESSION, and "
    "IMPRESSION/CONCLUSION sections in report order (impression-only reports are "
    "valid); unknown uppercase sub-headings stay inside the enclosing section. "
    "(2) unlabeled_body_fallback: if no target section has text, take the last "
    "section after the FINAL REPORT marker whose header is EXAMINATION, INDICATION "
    "(incl. REASON FOR EXAM[INATION]), HISTORY, TECHNIQUE, or COMPARISON; split its "
    "body into paragraphs at blank lines; the first non-empty paragraph belongs to "
    "the header and is discarded; all later paragraphs of that section (up to the "
    "next header) form the target. Header text (indication/history) never enters "
    "the target, and WET READ, NOTIFICATION, RECOMMENDATION, ADDENDUM, and COMMENT "
    "sections are never used. (3) last_paragraph: if an original report ('FINAL "
    "REPORT' marker) has no known header after the marker, its last paragraph is "
    "used, as in the official MIMIC-CXR section parser (create_section_files.py). "
    "(4) unsectioned: text with no headers and no marker (derived captions) is used "
    "whole. Otherwise the target is empty and the row is excluded. Comparison and "
    "lateral-view sentence removal is applied after extraction in every case."
)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])(?<!\s\d\.)(?<!^\d\.)\s+")

LEDGER_REQUIRED_COLUMNS = [
    "relative_image_path",
    "sha256_original",
    "bytes_original",
    "width_original",
    "height_original",
    "width_stored",
    "height_stored",
    "sha256_stored",
    "status",
]
# Matches scripts/download_mimic_jpg.py, which writes "ok", "http_error",
# "decode_error" or "checksum_mismatch"; only "ok" rows are usable.
LEDGER_OK_STATUSES = {"ok"}
LEDGER_OPTIONAL_COLUMNS = ["checksum_verified"]
IMAGE_AVAILABILITY_REASONS = {
    "missing_image_file",
    "image_missing_from_hash_ledger",
    "image_ledger_status_not_ok",
    "image_ledger_invalid_sha256_original",
    "stored_image_sha256_mismatch_ledger",
}
_SHA256_RE = re.compile(r"[0-9a-f]{64}")

# Population restrictions applied after input-image selection and before any
# label/report/image check. They are counted in the exclusion log but are never
# image-availability failures.
TRAIN_SUBSET_EXCLUSION_REASON = "train_not_in_prespecified_subset"
HOLDOUT_EXCLUSION_REASON = "holdout_subject_removed"
TRAIN_SUBSET_RULE = (
    "When train_subset_manifest is set, its SHA-256 must equal "
    "train_subset_manifest_sha256 (the build fails otherwise). After the validation "
    "carve-out and input-image selection, and before label, report-target, and image "
    "checks, every final-split train row whose (subject_id, study_id) is not in the "
    "manifest is excluded with reason 'train_not_in_prespecified_subset'. Validation "
    "and test rows are never subset; a manifest pair that maps to val or test fails "
    "the build. Downstream exclusions are therefore counted within the subset."
)
HOLDOUT_RULE = (
    "When holdout_subject_ids_csv is set (column subject_id), its SHA-256 must equal "
    "holdout_subject_ids_sha256. After the validation carve-out (which is computed "
    "on all official-train patients and so is unchanged by the holdout) and "
    "input-image selection, train and val rows of those subjects are excluded with "
    "reason 'holdout_subject_removed'. Official test rows are never modified; the "
    "number of holdout subjects present in test is reported."
)

PRECOMPUTED_TARGETS_RULE = (
    "Optional (report_targets_file, default null). The report target of every "
    "candidate study is replaced by column report_targets_column of a "
    "checksum-verified csv/csv.gz keyed by (subject_id, study_id); the file must "
    "have one row per study. The section rule and sentence removal still run and "
    "their logs are kept for provenance, but they no longer define the target. "
    "Studies absent from the file are excluded as "
    "'missing_precomputed_report_target'; blank values as "
    "'empty_precomputed_report_target'. Default behaviour is unchanged when unset."
)
PRECOMPUTED_TARGET_REASONS = (
    "missing_precomputed_report_target",
    "empty_precomputed_report_target",
)
SENSITIVITY_TARGETS_RULE = (
    "Optional (sensitivity_report_targets, default null; requires report_targets_file). "
    "Each entry {file, column, sha256} is a checksum-verified csv/csv.gz keyed by "
    "(subject_id, study_id) with one row per study. After the report-target filter, "
    "its column is attached to the manifest under the same column name. Rows are "
    "defined by the primary target only: a missing or blank sensitivity value never "
    "excludes a row (it is stored as an empty string and counted per split)."
)

TRAIN_SUBSET_LEFTOVER_REASON = "train_subset_patient_study_not_in_manifest"

NEAR_DUPLICATE_AMENDMENT = {
    "date": nd.AMENDMENT_DATE,
    "v2_date": nd.AMENDMENT_V2_DATE,
    "v3_date": nd.AMENDMENT_V3_DATE,
    "version": nd.AMENDMENT_VERSION,
    "timing": "before any model comparison (v1 2026-10-15, v2 and v3 2026-10-16)",
    "replaces": "64-bit dHash of the stored file with a Hamming radius (near_duplicate_hamming) and a manual review queue capped at max_near_duplicate_pairs",
    "rationale": [
        "Dry run (condition B + prespecified train subset, 107,508 images): 64-bit dHash at Hamming <= 4 produced 5,856,230 candidate pairs (1,375,845 cross-split, 4,480,385 within-split). The queue was truncated and could not be reviewed, so the gate could not pass.",
        "Full screen of every dHash candidate: no cross-split pair reached a 256 px pixel correlation of 0.98 or an SSIM of 0.9 (max SSIM 0.77), so the radius mostly selects ordinary anatomical similarity.",
        "Synthetic positive control (300 cohort images): re-encoding, downscaling, gamma and windowing keep r256 >= 0.996, but a 3-8% crop, a 2% shift or a 2 deg rotation drops the median r to 0.80-0.95 and SSIM to 0.45-0.73. Unregistered pixel statistics, and the proposed r <= 0.90 rule, would miss geometric variants, so verification must be registration-tolerant.",
        "v2 passed validation, but the v2 dry-run build auto-confirmed 266 cross-split pairs (different patients by construction; registered NCC median 0.986, SSIM 0.67-0.86) and 962 within-split pairs. Raw NCC is dominated by low-frequency anatomy; v3 additionally requires the band-pass (difference-of-Gaussians) NCC of the same alignment to reach a calibrated threshold.",
        "v1 (single centre-crop descriptor, one registration direction) failed its own stage-1 target: evaluation-half recall 88.0% at k=20 (crop 10%: 13%, crop 6%: 61%, shift 5%: 72%, crop 5% + rot 3 deg: 74%), and stage 2 missed 15% of crop+rotation copies when the original was the registration template. v2 adds query-side descriptor variants (zoom, offset, rotation) with a symmetric pair score, and scores stage 2 in both registration directions. See near_duplicate_validation/AMENDMENT.md.",
    ],
    "method": nd.METHOD_NAME,
}
NEAR_DUPLICATE_METHOD_RULE = (
    "Stage 1: every stored image is resized to a 256x256 grayscale array. Descriptor "
    "of a crop: area-resize to 64x64, histogram equalization, area-downsample to "
    "16x16, zero-mean, L2 norm. The index holds each image's base descriptor (10% "
    "centre crop per side); a query uses 16 variants (near_duplicates."
    "DESCRIPTOR_VARIANTS: 4 centred zoom levels, 8 diagonally offset crops, 4 crops "
    "rotated by +-3 deg) and its similarity to an index image is the max cosine over "
    "variants. Exact search returns the k nearest neighbours among images of other "
    "splits (gating) and of the same split (reported), excluding identical "
    "image_sha256. Pair score = max(s(i->j), s(j->i)); a neighbour pair is a "
    "candidate if its pair score is >= stage1_min_cosine. Stage 2: coarse-to-fine "
    "affine ECC (64/128 px; warp applied at 256 px) registers each image onto the other; NCC and mean "
    "SSIM are taken on the overlap within the central 80% (implausible warps fall "
    "back to identity; per direction score = max(registered NCC, identity NCC)); the "
    "pair score is the max over the two directions, and bandpass_ncc is the NCC of the "
    "difference-of-Gaussians band (sigma 1.5 and 5 px) of that alignment. Decision "
    "(near_duplicates.decide): score < stage2_not_duplicate_below -> not_duplicate; "
    "score < stage2_confirmed_at_or_above -> manual; otherwise bandpass_ncc >= "
    "stage2_bandpass_confirmed_at_or_above -> confirmed_duplicate, bandpass_ncc < "
    "stage2_bandpass_not_duplicate_below -> not_duplicate, else manual. A reviewed "
    "near_duplicate_review_csv overrides any pair. Unresolved (manual) cross-split "
    "pairs fail the gate. Confirmed cross-split pairs drop both images; confirmed "
    "within-split pairs drop the larger dicom_id. The rule must be validated: the "
    "validation summary's frozen_rule must equal near_duplicates.FROZEN_RULE and its "
    "prespecified acceptance criterion must pass (gate check "
    "near_duplicate_rule_validated)."
)


@dataclass(frozen=True)
class CohortConfig:
    metadata_csv: str
    split_csv: str
    labels_csv: str
    image_root: str
    output_dir: str
    annotations_json: Optional[str] = None
    reports_root: Optional[str] = None
    dataset_name: str = "MIMIC-CXR-JPG"
    dataset_version: str = "2.1.0"
    input_condition: str = PRIMARY_INPUT_CONDITION
    uncertainty_policy: str = "zero"
    missing_label_policy: str = "zero"
    comparison_policy: str = "remove_sentence"
    lateral_view_policy: str = "remove_sentence"
    require_report_target: bool = True
    compute_image_hashes: bool = True
    # Legacy (pre-amendment dHash queue); retained for config compatibility and
    # recorded in protocol.json, but unused by the two-stage method.
    near_duplicate_hamming: int = 4
    max_near_duplicate_pairs: int = 10000
    near_duplicate_review_csv: Optional[str] = None
    # Output of scripts/validate_near_duplicate_method.py whose frozen_rule must
    # equal near_duplicates.FROZEN_RULE; required for the completion gate.
    near_duplicate_validation_json: Optional[str] = None
    val_carveout_fraction: float = 0.05
    val_carveout_seed: int = 20261015
    image_hash_ledger: Optional[str] = None
    # Prespecified train subset (scripts/make_train_subset.py output). CSV with
    # subject_id and study_id columns; restricts final-split train rows only.
    # The SHA-256 is mandatory whenever the manifest is set and is verified at
    # build time. See TRAIN_SUBSET_RULE.
    train_subset_manifest: Optional[str] = None
    train_subset_manifest_sha256: Optional[str] = None
    # Optional subject holdout (e.g. an external grounding benchmark drawn from
    # MIMIC-CXR). CSV with a subject_id column; removes those subjects from train
    # and val, never from test. SHA-256 mandatory when set. See HOLDOUT_RULE.
    holdout_subject_ids_csv: Optional[str] = None
    holdout_subject_ids_sha256: Optional[str] = None
    holdout_rationale: Optional[str] = None
    # Optional precomputed report targets (default null = targets come from the
    # section rule + sentence removal above). A csv/csv.gz with subject_id,
    # study_id and ``report_targets_column``; SHA-256 mandatory when set. See
    # PRECOMPUTED_TARGETS_RULE.
    report_targets_file: Optional[str] = None
    report_targets_column: Optional[str] = None
    report_targets_sha256: Optional[str] = None
    # Optional sensitivity target variants (default null). A list of
    # {"file", "column", "sha256"}; each column is added to the manifest under its
    # own name for the rows defined by the primary target. Requires
    # report_targets_file. See SENSITIVITY_TARGETS_RULE.
    sensitivity_report_targets: Optional[List[Dict[str, str]]] = None

    @classmethod
    def from_json(cls, path: Path) -> "CohortConfig":
        return cls(**json.loads(Path(path).read_text()))


def _validate_config(config: CohortConfig, require_report_source: bool = True) -> None:
    if config.input_condition not in INPUT_CONDITIONS:
        raise ValueError(
            f"input_condition must be one of {sorted(INPUT_CONDITIONS)}; "
            f"got {config.input_condition!r}"
        )
    if config.comparison_policy != "remove_sentence":
        raise ValueError(
            "Experiment 1 primary comparison_policy must be 'remove_sentence'"
        )
    if config.lateral_view_policy not in {"remove_sentence", "keep"}:
        raise ValueError("lateral_view_policy must be 'remove_sentence' or 'keep'")
    if not 0.0 <= float(config.val_carveout_fraction) < 1.0:
        raise ValueError("val_carveout_fraction must be in [0, 1)")
    if require_report_source and bool(config.annotations_json) == bool(
        config.reports_root
    ):
        raise ValueError("Set exactly one of annotations_json or reports_root")
    for path_field, hash_field in [
        ("train_subset_manifest", "train_subset_manifest_sha256"),
        ("holdout_subject_ids_csv", "holdout_subject_ids_sha256"),
        ("report_targets_file", "report_targets_sha256"),
    ]:
        path_value = getattr(config, path_field)
        hash_value = getattr(config, hash_field)
        if path_value and not hash_value:
            raise ValueError(f"{hash_field} is required when {path_field} is set")
        if hash_value and not path_value:
            raise ValueError(f"{hash_field} is set but {path_field} is not")
        if hash_value and not _SHA256_RE.fullmatch(str(hash_value).strip().lower()):
            raise ValueError(f"{hash_field} must be a 64-character hex SHA-256")
    if bool(config.report_targets_file) != bool(config.report_targets_column):
        raise ValueError(
            "report_targets_file and report_targets_column must be set together"
        )
    if config.sensitivity_report_targets:
        _validate_sensitivity_targets(config)


def _validate_sensitivity_targets(config: CohortConfig) -> None:
    if not config.report_targets_file:
        raise ValueError(
            "sensitivity_report_targets requires report_targets_file (the primary target defines the rows)"
        )
    columns = [str(config.report_targets_column)]
    for entry in config.sensitivity_report_targets or []:
        if not isinstance(entry, dict) or set(entry) != {"file", "column", "sha256"}:
            raise ValueError(
                "each sensitivity_report_targets entry must have exactly the keys file, column, sha256"
            )
        if not all(str(entry[key] or "").strip() for key in entry):
            raise ValueError("sensitivity_report_targets entries must not be blank")
        if not _SHA256_RE.fullmatch(str(entry["sha256"]).strip().lower()):
            raise ValueError("sensitivity_report_targets sha256 must be a 64-character hex SHA-256")
        if not re.fullmatch(r"[A-Za-z]\w*", str(entry["column"])):
            raise ValueError("sensitivity_report_targets column must be an identifier")
        columns.append(str(entry["column"]))
    if len(set(columns)) != len(columns):
        raise ValueError(
            "sensitivity_report_targets columns must be distinct from each other and from report_targets_column"
        )


def _slug(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


def _normalise_id(value: object, prefix: str = "") -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if prefix and text.lower().startswith(prefix):
        text = text[len(prefix) :]
    if re.fullmatch(r"\d+\.0", text):
        text = text[:-2]
    return text


def _normalise_split(value: object) -> str:
    text = str(value).strip().lower()
    return {"validate": "val", "validation": "val", "valid": "val"}.get(text, text)


def _normalise_view(value: object) -> str:
    if pd.isna(value):
        return "UNKNOWN"
    text = re.sub(r"[_-]+", " ", str(value).strip().upper())
    text = re.sub(r"\s+", " ", text)
    aliases = {
        "POSTERO ANTERIOR": "PA",
        "POSTEROANTERIOR": "PA",
        "ANTERO POSTERIOR": "AP",
        "ANTEROPOSTERIOR": "AP",
        "FRONTAL": "AP",
    }
    return aliases.get(text, text or "UNKNOWN")


def _relative_image_path(subject_id: str, study_id: str, dicom_id: str) -> str:
    return f"files/p{subject_id[:2]}/p{subject_id}/s{study_id}/{dicom_id}.jpg"


def _normalise_relative_path(value: object) -> str:
    text = str(value).strip().replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    text = text.lstrip("/")
    if not text.startswith("files/") and re.match(r"p\d{2}/p\d+/", text):
        text = f"files/{text}"
    return text


def sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    normalised = re.sub(r"\s+", " ", str(text)).strip().lower()
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()


def _dhash_image(image: Image.Image, hash_size: int = 8) -> int:
    pixels = np.asarray(image.convert("L").resize((hash_size + 1, hash_size)))
    bits = pixels[:, 1:] > pixels[:, :-1]
    result = 0
    for bit in bits.ravel():
        result = (result << 1) | int(bit)
    return result


def image_dhash(path: Path, hash_size: int = 8) -> int:
    with Image.open(path) as image:
        return _dhash_image(image, hash_size)


def is_lateral_view_sentence(sentence: str) -> bool:
    """True when a sentence refers to the lateral radiographic view."""
    return bool(LATERAL_VIEW_RE.search(str(sentence)))


def extract_report_sections(text: str) -> Dict[str, object]:
    """Split a report into known sections and assemble the FINDINGS/IMPRESSION text.

    Returns ``target_text``, ``target_sections`` (canonical names used, or one of
    ``unlabeled_body_fallback``/``last_paragraph``/``unsectioned``), and
    ``sections_present`` (canonical names of every known header, in order).
    See ``SECTION_EXTRACTION_RULE``.
    """
    source = str(text or "")
    boundaries = []
    for match in SECTION_HEADER_RE.finditer(source):
        name = match.group("name")
        line_start = source.rfind("\n", 0, match.start()) + 1
        at_line_start = not source[line_start : match.start()].strip()
        if not (name.isupper() or (at_line_start and name[:1].isupper())):
            continue
        boundaries.append((match.start(), match.end(), _canonical_section(name)))
    marker = FINAL_REPORT_RE.search(source)
    if marker:
        boundaries.append((marker.start(), marker.end(), "preamble"))
    boundaries.sort()

    sections = []
    for index, (_, end, canonical) in enumerate(boundaries):
        stop = boundaries[index + 1][0] if index + 1 < len(boundaries) else len(source)
        sections.append((canonical, source[end:stop]))
    sections_present: List[str] = []
    for canonical, _ in sections:
        if canonical not in sections_present:
            sections_present.append(canonical)

    def result(target: str, target_sections: List[str]) -> Dict[str, object]:
        target = re.sub(r"\s+", " ", target).strip()
        return {
            "target_text": target,
            "target_sections": target_sections if target else [],
            "sections_present": sections_present,
        }

    if not boundaries:
        return result(source, ["unsectioned"])

    bodies, target_sections = [], []
    for canonical, body in sections:
        if canonical in TARGET_SECTIONS and body.strip():
            bodies.append(body.strip())
            if canonical not in target_sections:
                target_sections.append(canonical)
    if bodies:
        return result(" ".join(bodies), target_sections)

    marker_index = max(
        (index for index, (name, _) in enumerate(sections) if name == "preamble"),
        default=-1,
    )
    after_marker = sections[marker_index + 1 :]
    if marker and not after_marker:
        paragraphs = [
            part for part in PARAGRAPH_SPLIT_RE.split(sections[marker_index][1])
            if part.strip()
        ]
        return result(paragraphs[-1] if paragraphs else "", ["last_paragraph"])
    anchors = [body for name, body in after_marker if name in FALLBACK_ANCHOR_SECTIONS]
    if anchors:
        paragraphs = [part for part in PARAGRAPH_SPLIT_RE.split(anchors[-1]) if part.strip()]
        return result(" ".join(paragraphs[1:]), ["unlabeled_body_fallback"])
    return result("", [])


def clean_report_target(
    text: str, remove_lateral_view: bool = True
) -> Dict[str, object]:
    """Extract FINDINGS/IMPRESSION and remove unsupported sentences with reasons.

    Reason codes: ``comparison`` (priors, comparison, interval change) and
    ``lateral_view`` (sentences referring to the lateral radiograph, which the
    frontal-only input cannot support). A sentence may carry both.
    """
    sections = extract_report_sections(text)
    raw = sections["target_text"]
    sentences = [part.strip() for part in SENTENCE_SPLIT_RE.split(raw) if part.strip()]
    kept, removed = [], []
    for sentence in sentences:
        reasons = []
        if COMPARISON_RE.search(sentence):
            reasons.append("comparison")
        if remove_lateral_view and is_lateral_view_sentence(sentence):
            reasons.append("lateral_view")
        if reasons:
            removed.append({"sentence": sentence, "reasons": reasons})
        else:
            kept.append(sentence)
    return {
        "target": " ".join(kept).strip(),
        "removed": removed,
        "target_sections": sections["target_sections"],
        "sections_present": sections["sections_present"],
    }


def strip_unsupported_report_text(text: str) -> Tuple[str, List[str]]:
    """Keep current-study findings/impression and remove unsupported sentences.

    Backwards-compatible wrapper around ``clean_report_target``; the second element
    lists every removed sentence regardless of reason.
    """
    result = clean_report_target(text)
    return result["target"], [item["sentence"] for item in result["removed"]]


def _load_annotation_targets(path: Path) -> pd.DataFrame:
    payload = json.loads(Path(path).read_text())
    rows = payload.get("annotations", payload) if isinstance(payload, dict) else payload
    grouped: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for row in rows:
        subject_id = _normalise_id(row.get("subject_id"), "p")
        study_id = _normalise_id(row.get("study_id"), "s")
        caption = str(row.get("caption", "")).strip()
        if subject_id and study_id and caption:
            grouped[(subject_id, study_id)].append(caption)
    records = []
    for (subject_id, study_id), captions in grouped.items():
        counts = Counter(captions)
        caption = sorted(counts, key=lambda item: (-counts[item], -len(item), item))[0]
        records.append(
            {
                "subject_id": subject_id,
                "study_id": study_id,
                "report_source_text": caption,
                "report_source": str(Path(path).resolve()),
                "report_variants": len(counts),
            }
        )
    return pd.DataFrame(
        records,
        columns=[
            "subject_id",
            "study_id",
            "report_source_text",
            "report_source",
            "report_variants",
        ],
    )


def _original_report_path(reports_root: Path, subject_id: str, study_id: str) -> Path:
    patient = f"p{subject_id}"
    study = f"s{study_id}"
    report_path = reports_root / "files" / patient[:3] / patient / f"{study}.txt"
    if not report_path.exists():
        alternate = reports_root / patient[:3] / patient / f"{study}.txt"
        if alternate.exists():
            return alternate
    return report_path


def _read_original_report(reports_root: Path, subject_id: str, study_id: str) -> str:
    report_path = _original_report_path(reports_root, subject_id, study_id)
    return report_path.read_text(errors="replace") if report_path.exists() else ""


def _attach_report_sources(
    frame: pd.DataFrame, config: CohortConfig, how: str = "left"
) -> pd.DataFrame:
    """Attach report_source_text/report_source/report_variants per study."""
    if config.annotations_json:
        reports = _load_annotation_targets(Path(config.annotations_json))
        frame = frame.merge(
            reports, on=["subject_id", "study_id"], how=how, validate="many_to_one"
        )
        frame["report_source_text"] = frame["report_source_text"].fillna("")
        frame["report_source"] = frame["report_source"].fillna(
            str(Path(config.annotations_json).resolve())
        )
        frame["report_variants"] = frame["report_variants"].fillna(0).astype(int)
    else:
        frame = frame.copy()
        reports_root = Path(config.reports_root or "")
        frame["report_source_text"] = [
            _read_original_report(reports_root, row.subject_id, row.study_id)
            for row in frame.itertuples()
        ]
        frame["report_source"] = str(reports_root.resolve())
        frame["report_variants"] = (
            frame["report_source_text"].str.len().gt(0).astype(int)
        )
    return frame


def _apply_report_cleaning(frame: pd.DataFrame, config: CohortConfig) -> pd.DataFrame:
    remove_lateral = config.lateral_view_policy == "remove_sentence"
    cleaned = frame["report_source_text"].map(
        lambda text: clean_report_target(text, remove_lateral)
    )
    frame = frame.copy()
    frame["report_target"] = cleaned.map(lambda item: item["target"])
    comparison = cleaned.map(
        lambda item: [
            row["sentence"] for row in item["removed"] if "comparison" in row["reasons"]
        ]
    )
    lateral = cleaned.map(
        lambda item: [
            row["sentence"]
            for row in item["removed"]
            if "lateral_view" in row["reasons"]
        ]
    )
    frame["removed_comparison_sentences"] = comparison.map(
        lambda items: json.dumps(items, ensure_ascii=False)
    )
    frame["comparison_sentence_count"] = comparison.map(len)
    frame["removed_lateral_view_sentences"] = lateral.map(
        lambda items: json.dumps(items, ensure_ascii=False)
    )
    frame["lateral_view_sentence_count"] = lateral.map(len)
    frame["removed_sentence_records"] = cleaned.map(lambda item: item["removed"])
    frame["report_sections_present"] = cleaned.map(
        lambda item: "|".join(item["sections_present"])
    )
    frame["report_target_sections"] = cleaned.map(
        lambda item: "|".join(item["target_sections"])
    )
    frame["report_target_source"] = frame["report_target_sections"].map(
        report_target_source
    )
    return frame


def _report_target_stats(frame: pd.DataFrame) -> Dict[str, object]:
    """Per split: target-source counts for non-empty targets and empty-target reasons."""
    stats = {}
    has_target = frame["report_target"].str.len() > 0
    for split in ["train", "val", "test"]:
        mask = frame["split"] == split
        empty = frame.loc[mask & ~has_target]
        stats[split] = {
            "target_source": frame.loc[mask & has_target, "report_target_source"]
            .value_counts()
            .sort_index()
            .to_dict(),
            "empty_target_reasons": dict(
                sorted(
                    Counter(
                        _report_exclusion_reason(row)
                        for row in empty[
                            [
                                column
                                for column in [
                                    "report_source_text",
                                    "report_target_sections",
                                    "precomputed_target_status",
                                ]
                                if column in empty.columns
                            ]
                        ].to_dict("records")
                    ).items()
                )
            ),
        }
    return stats


def _report_exclusion_reason(row: Dict[str, object]) -> str:
    status = row.get("precomputed_target_status")
    if status in PRECOMPUTED_TARGET_REASONS:
        return str(status)
    if not str(row.get("report_source_text", "")).strip():
        return "missing_report_source"
    if not str(row.get("report_target_sections", "")).strip():
        return "no_findings_or_impression_section"
    return "empty_report_target_after_sentence_removal"


def report_target_source(target_sections: object) -> str:
    """Collapse target_sections into findings/impression/both/fallback categories."""
    names = set(str(target_sections or "").split("|")) - {""}
    if not names:
        return "none"
    if "findings_impression" in names or {"findings", "impression"} <= names:
        return "both"
    for name in ["findings", "impression", "unlabeled_body_fallback", "last_paragraph", "unsectioned"]:
        if name in names:
            return {"unlabeled_body_fallback": "fallback"}.get(name, name)
    return "other"


def _map_label(value: object, uncertainty_policy: str, missing_policy: str) -> int:
    if pd.isna(value):
        if missing_policy == "zero":
            return 0
        raise ValueError(
            "missing_label_policy must be 'zero' for a binary primary endpoint"
        )
    number = float(value)
    if number == -1:
        if uncertainty_policy == "zero":
            return 0
        if uncertainty_policy == "one":
            return 1
        raise ValueError("uncertainty_policy must be 'zero' or 'one'")
    return int(number > 0)


def _image_path(root: Path, subject_id: str, study_id: str, dicom_id: str) -> Path:
    patient = f"p{subject_id}"
    study = f"s{study_id}"
    canonical = root / "files" / patient[:3] / patient / study / f"{dicom_id}.jpg"
    if canonical.exists():
        return canonical
    alternate = root / patient[:3] / patient / study / f"{dicom_id}.jpg"
    return alternate if alternate.exists() else canonical


def assign_validation_carveout(
    splits: pd.DataFrame, fraction: float, seed: int
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Move a seeded patient-level fraction of official-train patients into val.

    The population is every patient with an official ``train`` row in the split
    table, before any eligibility filter, so the carve-out is identical across input
    conditions and report/image availability. Patients are sorted as strings,
    permuted with ``numpy.random.default_rng(seed)``, and the first
    ``floor(fraction * N + 0.5)`` are moved with all of their studies. Official
    validation and test rows are never changed.
    """
    frame = splits.copy()
    frame["official_split"] = frame["split"]
    train_patients = sorted(
        set(frame.loc[frame["official_split"] == "train", "subject_id"].astype(str))
    )
    count = int(math.floor(float(fraction) * len(train_patients) + 0.5))
    order = np.random.default_rng(int(seed)).permutation(len(train_patients))
    carved = sorted(train_patients[index] for index in order[:count])
    carved_set = set(carved)
    move = (frame["official_split"] == "train") & frame["subject_id"].astype(str).isin(
        carved_set
    )
    frame["split"] = np.where(move, "val", frame["official_split"])
    frame["split_source"] = np.where(move, "train_carveout", "official")
    info = {
        "method": "seeded_patient_shuffle_unstratified",
        "fraction": float(fraction),
        "seed": int(seed),
        "official_train_patients": len(train_patients),
        "carveout_patients": len(carved),
        "carveout_image_rows": int(move.sum()),
        "carveout_studies": int(
            frame.loc[move, ["subject_id", "study_id"]].drop_duplicates().shape[0]
        ),
        "carveout_patient_ids_sha256": hashlib.sha256(
            "\n".join(carved).encode("utf-8")
        ).hexdigest(),
    }
    return frame, info


def select_input_images(
    frame: pd.DataFrame, input_condition: str
) -> Tuple[pd.DataFrame, List[Dict[str, object]]]:
    """Apply the input condition; return selected image rows and row-level exclusions.

    ``frame`` needs subject_id, study_id, dicom_id and view_position. Study-level
    counts (study_image_count, study_frontal_count, study_lateral_count,
    study_has_lateral, study_views) are attached to every selected row.
    """
    if input_condition not in INPUT_CONDITIONS:
        raise ValueError(f"input_condition must be one of {sorted(INPUT_CONDITIONS)}")
    frame = frame.reset_index(drop=True).copy()
    frame["_is_frontal"] = frame["view_position"].isin(FRONTAL_VIEWS)
    frame["_is_lateral"] = frame["view_position"].isin(LATERAL_VIEWS)
    stats = (
        frame.groupby(["subject_id", "study_id"], sort=False)
        .agg(
            study_image_count=("dicom_id", "size"),
            study_frontal_count=("_is_frontal", "sum"),
            study_lateral_count=("_is_lateral", "sum"),
            study_views=("view_position", lambda values: "|".join(sorted(set(values)))),
        )
        .reset_index()
    )
    stats["study_frontal_count"] = stats["study_frontal_count"].astype(int)
    stats["study_lateral_count"] = stats["study_lateral_count"].astype(int)
    stats["study_has_lateral"] = stats["study_lateral_count"] > 0
    frame = frame.merge(
        stats, on=["subject_id", "study_id"], how="left", validate="many_to_one"
    )
    frame["view_rank"] = frame["view_position"].map(VIEW_PRIORITY)

    if input_condition == SENSITIVITY_INPUT_CONDITION:
        eligible = (frame["study_image_count"] == 1) & (
            frame["study_frontal_count"] == 1
        )
        reasons = np.where(
            frame["study_frontal_count"] == 0,
            "non_frontal_study",
            "not_single_image_study",
        )
    else:
        frontal = frame.loc[frame["_is_frontal"]].copy()
        frontal["_dicom_key"] = frontal["dicom_id"].astype(str)
        frontal = frontal.sort_values(
            ["subject_id", "study_id", "view_rank", "_dicom_key"], kind="mergesort"
        )
        chosen = frontal.drop_duplicates(["subject_id", "study_id"], keep="first")
        eligible = frame.index.isin(chosen.index)
        reasons = np.where(
            frame["study_frontal_count"] == 0,
            "study_without_frontal_image",
            np.where(
                frame["_is_frontal"],
                "frontal_not_selected_lower_priority",
                "non_frontal_image_not_input",
            ),
        )
    eligible = pd.Series(eligible, index=frame.index)
    excluded = frame.loc[~eligible].copy()
    excluded["reason"] = pd.Series(reasons, index=frame.index)[~eligible]
    exclusions = excluded[
        [
            "subject_id",
            "study_id",
            "dicom_id",
            "view_position",
            "study_image_count",
            "study_frontal_count",
            "study_views",
            "reason",
        ]
    ].to_dict("records")
    selected = frame.loc[eligible].drop(columns=["_is_frontal", "_is_lateral"]).copy()
    return selected, exclusions


def load_image_hash_ledger(path: Path) -> pd.DataFrame:
    """Read the download ledger; one row per normalized relative_image_path.

    The ledger is append-only, so the last row for a path is authoritative, as in
    ``scripts/download_mimic_jpg.py``. Torn/incomplete rows (missing status) are
    ignored. Returns columns prefixed with ``ledger_``.
    """
    ledger = pd.read_csv(path, dtype=str, keep_default_na=False, on_bad_lines="skip")
    missing = sorted(set(LEDGER_REQUIRED_COLUMNS) - set(ledger.columns))
    if missing:
        raise ValueError(f"image hash ledger missing columns: {missing}")
    columns = LEDGER_REQUIRED_COLUMNS + [
        column for column in LEDGER_OPTIONAL_COLUMNS if column in ledger.columns
    ]
    ledger = ledger[columns].fillna("").copy()
    ledger["relative_image_path"] = ledger["relative_image_path"].map(
        _normalise_relative_path
    )
    ledger["status"] = ledger["status"].str.strip().str.lower()
    ledger = ledger.loc[ledger["status"] != ""]
    ledger["sha256_original"] = ledger["sha256_original"].str.strip().str.lower()
    ledger["sha256_stored"] = ledger["sha256_stored"].str.strip().str.lower()
    ledger["status_ok"] = ledger["status"].isin(LEDGER_OK_STATUSES)
    ledger = ledger.drop_duplicates("relative_image_path", keep="last")
    return ledger.rename(
        columns={
            column: f"ledger_{column}"
            for column in ledger.columns
            if column != "relative_image_path"
        }
    ).reset_index(drop=True)


def verify_input_sha256(path: Path, expected: Optional[str], field: str) -> str:
    """Return the file's SHA-256; raise if it differs from ``expected``."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{field}: {path} does not exist")
    actual = sha256_file(path)
    if not expected or actual != str(expected).strip().lower():
        raise ValueError(
            f"{field} SHA-256 mismatch for {path}: expected {expected}, got {actual}"
        )
    return actual


def load_train_subset_manifest(
    path: Path, expected_sha256: Optional[str]
) -> Tuple[set, Dict[str, object]]:
    """Read a prespecified train-subset manifest after verifying its checksum.

    Returns the set of normalized (subject_id, study_id) pairs and provenance.
    If a ``train_subset_summary.json`` sits next to the manifest (as written by
    scripts/make_train_subset.py), its checksum and design fields are recorded.
    """
    path = Path(path)
    actual = verify_input_sha256(path, expected_sha256, "train_subset_manifest")
    manifest = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = {"subject_id", "study_id"} - set(manifest.columns)
    if missing:
        raise ValueError(f"train_subset_manifest missing columns: {sorted(missing)}")
    subjects = manifest["subject_id"].map(_normalise_id)
    studies = manifest["study_id"].map(_normalise_id)
    pairs = set(zip(subjects, studies))
    if ("", "") in pairs or any(not a or not b for a, b in pairs):
        raise ValueError("train_subset_manifest has blank subject_id/study_id values")
    info: Dict[str, object] = {
        "path": str(path.resolve()),
        "sha256": actual,
        "sha256_verified": True,
        "rows": int(len(manifest)),
        "unique_studies": len(pairs),
        "unique_subjects": int(subjects.nunique()),
        "duplicate_rows": int(len(manifest) - len(pairs)),
        "rule": TRAIN_SUBSET_RULE,
    }
    sibling = path.with_name("train_subset_summary.json")
    if sibling.is_file():
        try:
            design = json.loads(sibling.read_text())
        except json.JSONDecodeError:
            design = {}
        arithmetic = design.get("target_arithmetic", {}) or {}
        info["design_summary"] = {
            "path": str(sibling.resolve()),
            "sha256": sha256_file(sibling),
            "script": design.get("script"),
            "seed": design.get("seed"),
            "train_fraction_used": arithmetic.get("train_fraction_used"),
            "train_target_rule": arithmetic.get("train_target_rule"),
            "eligible_train_studies": arithmetic.get("eligible_train_studies"),
            "unit": (design.get("method", {}) or {}).get("unit"),
            "label_policy": design.get("label_policy"),
            "inputs": design.get("inputs"),
        }
    return pairs, info


def load_precomputed_report_targets(
    path: Path, column: str, expected_sha256: Optional[str]
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Read precomputed targets (subject_id, study_id, ``column``) after the checksum.

    Returns a frame with subject_id, study_id and ``precomputed_report_target``
    (normalized IDs, NaN -> "") and provenance (counts only, never text).
    """
    path = Path(path)
    actual = verify_input_sha256(path, expected_sha256, "report_targets_file")
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = {"subject_id", "study_id", column} - set(table.columns)
    if missing:
        raise ValueError(f"report_targets_file missing columns: {sorted(missing)}")
    table = pd.DataFrame(
        {
            "subject_id": table["subject_id"].map(_normalise_id),
            "study_id": table["study_id"].map(_normalise_id),
            "precomputed_report_target": table[column].fillna("").astype(str).str.strip(),
        }
    )
    if (table["subject_id"] == "").any() or (table["study_id"] == "").any():
        raise ValueError("report_targets_file has blank subject_id/study_id values")
    duplicated = table.duplicated(["subject_id", "study_id"])
    if duplicated.any():
        raise ValueError(
            f"report_targets_file has {int(duplicated.sum())} duplicate (subject_id, study_id) rows"
        )
    info = {
        "path": str(path.resolve()),
        "sha256": actual,
        "sha256_verified": True,
        "column": column,
        "rows": int(len(table)),
        "empty_targets": int((table["precomputed_report_target"] == "").sum()),
        "rule": PRECOMPUTED_TARGETS_RULE,
    }
    return table, info


def apply_precomputed_report_targets(
    frame: pd.DataFrame, targets: pd.DataFrame
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Replace ``report_target`` with the precomputed one; record why rows are empty.

    Adds ``rule_report_target`` (the section-rule target kept for provenance),
    ``report_target_origin`` and ``precomputed_target_status``
    (ok / missing_precomputed_report_target / empty_precomputed_report_target).
    """
    merged = frame.merge(
        targets, on=["subject_id", "study_id"], how="left", validate="many_to_one"
    )
    present = merged["precomputed_report_target"].notna()
    text = merged["precomputed_report_target"].fillna("")
    merged["rule_report_target"] = merged["report_target"]
    merged["report_target"] = text
    merged["report_target_origin"] = "report_targets_file"
    merged["precomputed_target_status"] = np.where(
        ~present,
        PRECOMPUTED_TARGET_REASONS[0],
        np.where(text.str.len() == 0, PRECOMPUTED_TARGET_REASONS[1], "ok"),
    )
    merged = merged.drop(columns="precomputed_report_target")
    counts = {
        status: int((merged["precomputed_target_status"] == status).sum())
        for status in ["ok", *PRECOMPUTED_TARGET_REASONS]
    }
    return merged, counts


def attach_sensitivity_report_targets(
    frame: pd.DataFrame, column: str, targets: pd.DataFrame
) -> pd.DataFrame:
    """Add ``column`` (sensitivity target text) without changing the rows of ``frame``.

    ``targets`` comes from ``load_precomputed_report_targets``. Missing studies get "".
    """
    if column in frame.columns:
        raise ValueError(f"sensitivity target column {column!r} collides with an existing column")
    lookup = targets.rename(columns={"precomputed_report_target": column})
    merged = frame.merge(
        lookup, on=["subject_id", "study_id"], how="left", validate="many_to_one"
    )
    if len(merged) != len(frame):
        raise ValueError("sensitivity target merge changed the row count")
    merged.index = frame.index
    merged[column] = merged[column].fillna("").astype(str)
    return merged


def _sensitivity_target_counts(
    frame: pd.DataFrame, column: str, present: pd.Series
) -> Dict[str, Dict[str, int]]:
    """Per final split: rows, rows absent from the file, rows with a blank value."""
    counts = {}
    for split in ["train", "val", "test"]:
        mask = frame["split"] == split
        counts[split] = {
            "rows": int(mask.sum()),
            "missing_from_file": int((mask & ~present).sum()),
            "empty_value": int((mask & present & (frame[column].str.len() == 0)).sum()),
        }
    return counts


def _code_version() -> Dict[str, object]:
    """Git commit of the code that ran the build (None outside a git checkout)."""
    import subprocess

    root = Path(__file__).resolve().parents[1]

    def run(*args: str) -> Optional[str]:
        try:
            return subprocess.run(
                ["git", "-C", str(root), *args],
                check=True, capture_output=True, text=True, timeout=30,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain", "--untracked-files=no")
    return {
        "git_commit": commit,
        "git_tracked_files_modified": None if status is None else bool(status),
        "note": "Tracked-file modifications at build start (untracked files ignored).",
    }


def load_holdout_subjects(
    path: Path, expected_sha256: Optional[str]
) -> Tuple[set, Dict[str, object]]:
    """Read holdout subject IDs (column subject_id) after verifying the checksum."""
    path = Path(path)
    actual = verify_input_sha256(path, expected_sha256, "holdout_subject_ids_csv")
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "subject_id" not in table.columns:
        raise ValueError("holdout_subject_ids_csv needs a subject_id column")
    subjects = {value for value in table["subject_id"].map(_normalise_id) if value}
    info = {
        "path": str(path.resolve()),
        "sha256": actual,
        "sha256_verified": True,
        "rows": int(len(table)),
        "unique_subjects": len(subjects),
        "rule": HOLDOUT_RULE,
    }
    return subjects, info


def apply_subject_holdout(
    frame: pd.DataFrame, subjects: set
) -> Tuple[pd.DataFrame, List[Dict[str, object]], Dict[str, object]]:
    """Drop train/val rows of holdout subjects; test rows are never touched."""
    subject = frame["subject_id"].astype(str)
    in_holdout = subject.isin(subjects)
    drop = in_holdout & frame["split"].isin(["train", "val"])
    exclusions = [
        {**row, "reason": HOLDOUT_EXCLUSION_REASON}
        for row in frame.loc[
            drop, ["subject_id", "study_id", "dicom_id", "split"]
        ].to_dict("records")
    ]
    info = {
        "rows_removed": int(drop.sum()),
        "rows_removed_by_split": frame.loc[drop, "split"].value_counts().to_dict(),
        "subjects_removed": int(subject[drop].nunique()),
        "holdout_subjects_in_test_kept": int(
            subject[in_holdout & (frame["split"] == "test")].nunique()
        ),
        "holdout_test_studies_kept": int(
            frame.loc[in_holdout & (frame["split"] == "test"), ["subject_id", "study_id"]]
            .drop_duplicates()
            .shape[0]
        ),
        "holdout_subjects_removed_by_split": {
            split: int(subject[drop & (frame["split"] == split)].nunique())
            for split in ["train", "val"]
        },
        "holdout_subjects_not_in_candidates": len(subjects - set(subject)),
    }
    return frame.loc[~drop].copy(), exclusions, info


def apply_train_subset(
    frame: pd.DataFrame,
    pairs: set,
    split_lookup: Dict[Tuple[str, str], str],
    labelled_pairs: Optional[set] = None,
    holdout_subjects: Optional[set] = None,
    not_selected_pairs: Optional[set] = None,
) -> Tuple[pd.DataFrame, List[Dict[str, object]], Dict[str, object]]:
    """Restrict final-split train rows to the prespecified, patient-level subset.

    * Train rows of subjects absent from the manifest are excluded
      (``train_not_in_prespecified_subset``).
    * Train rows of manifest subjects whose study is not in the manifest
      ("leftover" studies) are excluded (``train_subset_patient_study_not_in_manifest``),
      so the subset is applied patient-level. The subset design
      (scripts/make_train_subset.py) only sampled studies with an official label
      row, so leftover studies are expected to lack one; ``patient_level_ok`` is
      true when every leftover study lacks an official label row (``labelled_pairs``).
    * ``split_lookup`` maps (subject_id, study_id) to the final split; a manifest
      pair that maps to val/test raises.
    * Manifest studies of ``holdout_subjects`` (already removed upstream) are
      counted separately and do not count as unmatched.
    * ``not_selected_pairs``: studies that the input condition selected no image
      from. Manifest studies among them are counted
      (``manifest_pairs_not_selected_by_input_condition``); they are expected only
      for the sensitivity condition, whose studies are a subset of the primary
      condition's studies that the manifest was drawn from.
    """
    misplaced = Counter(
        split_lookup[pair] for pair in pairs if split_lookup.get(pair, "train") != "train"
    )
    if misplaced:
        raise ValueError(
            "train_subset_manifest contains studies whose final split is not train: "
            f"{dict(misplaced)}"
        )
    subset_subjects = {subject for subject, _ in pairs}
    holdout_subjects = holdout_subjects or set()
    subjects = frame["subject_id"].astype(str)
    keys = list(zip(subjects, frame["study_id"].astype(str)))
    in_pairs = pd.Series([key in pairs for key in keys], index=frame.index)
    is_train = frame["split"] == "train"
    subject_in = subjects.isin(subset_subjects)
    drop_patient = is_train & ~subject_in
    leftover = is_train & subject_in & ~in_pairs
    exclusions = []
    for mask, reason in [
        (drop_patient, TRAIN_SUBSET_EXCLUSION_REASON),
        (leftover, TRAIN_SUBSET_LEFTOVER_REASON),
    ]:
        exclusions.extend(
            {**row, "reason": reason}
            for row in frame.loc[
                mask, ["subject_id", "study_id", "dicom_id", "split"]
            ].to_dict("records")
        )
    leftover_keys = [key for key, flag in zip(keys, leftover) if flag]
    leftover_labelled = (
        sum(key in labelled_pairs for key in leftover_keys)
        if labelled_pairs is not None
        else None
    )
    kept = frame.loc[~(drop_patient | leftover)].copy()
    kept_train = kept["split"] == "train"
    kept_train_pairs = set(
        zip(kept.loc[kept_train, "subject_id"].astype(str), kept.loc[kept_train, "study_id"].astype(str))
    )
    holdout_pairs = {pair for pair in pairs if pair[0] in holdout_subjects}
    info = {
        "application": "patient-level",
        "train_candidate_studies_before": int(is_train.sum()),
        "train_candidate_patients_before": int(subjects[is_train].nunique()),
        "train_rows_excluded_patient_not_in_subset": int(drop_patient.sum()),
        "train_rows_excluded_leftover_study_of_subset_patient": int(leftover.sum()),
        "leftover_patients": int(subjects[leftover].nunique()),
        "leftover_studies_with_official_labels": leftover_labelled,
        "patient_level_ok": (leftover_labelled == 0) if leftover_labelled is not None else None,
        "train_studies_kept": len(kept_train_pairs),
        "train_patients_kept": int(kept.loc[kept_train, "subject_id"].nunique()),
        "manifest_pairs_not_in_split_table": int(
            sum(pair not in split_lookup for pair in pairs)
        ),
        "manifest_pairs_removed_by_holdout": len(holdout_pairs),
        "manifest_subjects_removed_by_holdout": len({pair[0] for pair in holdout_pairs}),
        "manifest_pairs_not_among_selected_train_candidates": len(
            pairs - kept_train_pairs - holdout_pairs
        ),
        "manifest_pairs_not_selected_by_input_condition": len(
            (pairs - kept_train_pairs - holdout_pairs) & (not_selected_pairs or set())
        ),
    }
    return kept, exclusions, info


def holdout_prevalence_shift(
    before: pd.DataFrame,
    after: pd.DataFrame,
    labels: pd.DataFrame,
    uncertainty_policy: str,
    missing_policy: str,
) -> pd.DataFrame:
    """Per split (train, val) and label: prevalence before vs after the holdout.

    Both frames are study-level candidates (one row per selected image) after the
    train subset; labels are the official table under the primary binary policy.
    Rows without official labels are ignored.
    """
    records = []
    table = labels[["subject_id", "study_id", *MIMIC_CXR_LABELS]]
    for name, part in [("before_holdout", before), ("after_holdout", after)]:
        merged = part[["subject_id", "study_id", "split"]].merge(
            table, on=["subject_id", "study_id"], how="inner"
        )
        for split in ["train", "val"]:
            rows = merged[merged["split"] == split]
            for label in MIMIC_CXR_LABELS:
                binary = rows[label].map(
                    lambda value: _map_label(value, uncertainty_policy, missing_policy)
                )
                records.append(
                    {
                        "population": name,
                        "split": split,
                        "label": label,
                        "n": int(len(rows)),
                        "positive": int(binary.sum()),
                        "prevalence": float(binary.mean()) if len(rows) else math.nan,
                    }
                )
    frame = pd.DataFrame(records)
    wide = frame.pivot_table(
        index=["split", "label"], columns="population", values=["prevalence", "n", "positive"]
    )
    wide.columns = [f"{value}_{population}" for value, population in wide.columns]
    wide = wide.reset_index()
    wide["abs_difference"] = (
        wide["prevalence_after_holdout"] - wide["prevalence_before_holdout"]
    ).abs()
    wide["rel_difference"] = wide["abs_difference"] / wide["prevalence_before_holdout"].where(
        wide["prevalence_before_holdout"] > 0
    )
    return wide


def _peak_memory_mb() -> Dict[str, Optional[float]]:
    """Peak resident set size (MB) of this process and of its largest child."""
    try:
        import resource
    except ImportError:  # pragma: no cover - non-POSIX
        return {"main_process": None, "largest_child_process": None}
    scale = 1024.0 if os.uname().sysname != "Darwin" else 1024.0 * 1024.0
    return {
        "main_process": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale, 1),
        "largest_child_process": round(
            resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / scale, 1
        ),
    }


def default_hash_workers() -> int:
    """CPU workers for image hashing: all cores but four, at most 16."""
    return max(1, min(16, (os.cpu_count() or 1) - 4))


def near_duplicate_pair_metadata(
    frame: pd.DataFrame, left: Sequence[int], right: Sequence[int]
) -> pd.DataFrame:
    """Metadata comparisons for candidate pairs given positional row indices."""
    left = np.asarray(left, dtype=np.int64)
    right = np.asarray(right, dtype=np.int64)

    def column(name: str) -> np.ndarray:
        if name in frame.columns:
            return frame[name].astype(str).to_numpy()
        return np.full(len(frame), "", dtype=object)

    subject, study, view = column("subject_id"), column("study_id"), column("view_position")
    split, dicom = column("split"), column("dicom_id")
    dates = pd.to_datetime(
        pd.Series(column("StudyDate")).str.split(".").str[0], format="%Y%m%d", errors="coerce"
    ).to_numpy()
    width, height = column("ledger_width_original"), column("ledger_height_original")
    gap = (dates[left] - dates[right]).astype("timedelta64[D]").astype("float64")
    result = pd.DataFrame(
        {
            "left_dicom_id": dicom[left],
            "right_dicom_id": dicom[right],
            "left_subject_id": subject[left],
            "right_subject_id": subject[right],
            "left_study_id": study[left],
            "right_study_id": study[right],
            "left_split": split[left],
            "right_split": split[right],
            "cross_split": split[left] != split[right],
            "same_subject": subject[left] == subject[right],
            "left_view": view[left],
            "right_view": view[right],
            "same_view": view[left] == view[right],
            "study_date_gap_days": np.abs(gap),
            "same_original_dimensions": (width[left] == width[right])
            & (height[left] == height[right])
            & (width[left] != ""),
        }
    )
    result["same_study"] = result["same_subject"] & (
        result["left_study_id"] == result["right_study_id"]
    )
    result["same_study_date"] = result["study_date_gap_days"] == 0
    return result


def load_near_duplicate_validation(path: Path) -> Dict[str, object]:
    """Read the validation summary; its frozen rule must match the code's."""
    path = Path(path)
    summary = json.loads(path.read_text())
    frozen = summary.get("frozen_rule", {})
    mismatched = {
        key: (frozen.get(key), nd.FROZEN_RULE.get(key))
        for key in [
            "stage1_k",
            "stage1_min_cosine",
            "stage2_not_duplicate_below",
            "stage2_confirmed_at_or_above",
            "stage2_bandpass_not_duplicate_below",
            "stage2_bandpass_confirmed_at_or_above",
        ]
        if frozen.get(key) != nd.FROZEN_RULE.get(key)
    }
    if mismatched:
        raise ValueError(
            f"near_duplicate_validation_json frozen_rule differs from near_duplicates.FROZEN_RULE: {mismatched}"
        )
    if summary.get("method") != nd.METHOD_NAME:
        raise ValueError(
            f"near_duplicate_validation_json method {summary.get('method')!r} differs from {nd.METHOD_NAME!r}"
        )
    evaluation = summary.get("evaluation", {})
    acceptance = summary.get("acceptance", {}) or {}
    return {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "method": summary.get("method"),
        "amendment_version": summary.get("amendment_version"),
        "acceptance_criterion": summary.get("acceptance_criterion"),
        "acceptance": acceptance,
        "acceptance_passed": acceptance.get("passed") is True,
        "seed": summary.get("seed"),
        "index_images": summary.get("index_images"),
        "calibration_rule": summary.get("calibration_rule"),
        "evaluation_positive_pairs": evaluation.get("positives", {}).get("pairs"),
        "evaluation_stage1_recall": evaluation.get("positives", {}).get("stage1_recall"),
        "evaluation_end_to_end_sensitivity_not_auto_rejected": evaluation.get("positives", {}).get("end_to_end_sensitivity_not_auto_rejected"),
        "evaluation_end_to_end_sensitivity_auto_confirmed": evaluation.get("positives", {}).get("end_to_end_sensitivity_auto_confirmed"),
        "evaluation_hard_negative_pairs": evaluation.get("hard_negatives", {}).get("pairs"),
        "evaluation_hard_negative_false_positive_auto_confirmed": evaluation.get("hard_negatives", {}).get("false_positive_auto_confirmed"),
        "evaluation_hard_negative_manual_band": evaluation.get("hard_negatives", {}).get("manual_band"),
    }


def _stage_counts(frame: pd.DataFrame) -> Dict[str, object]:
    """Patients/studies/images in total and per split (aggregates only)."""

    def counts(part: pd.DataFrame) -> Dict[str, int]:
        return {
            "patients": int(part["subject_id"].nunique()),
            "studies": int(part[["subject_id", "study_id"]].drop_duplicates().shape[0]),
            "images": int(len(part)),
        }

    result = {"total": counts(frame)}
    for split in ["train", "val", "test"]:
        result[split] = counts(frame[frame["split"] == split])
    return result


def _overlap_counts(frame: pd.DataFrame, column: str = "split") -> Dict[str, object]:
    split_sets = {
        split: set(frame.loc[frame[column] == split, "subject_id"].astype(str))
        for split in ["train", "val", "test"]
    }
    pairs = {}
    for left, right in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlap = sorted(split_sets[left] & split_sets[right])
        pairs[f"{left}_{right}"] = {"count": len(overlap), "examples": overlap[:20]}
    return pairs


def _split_counts(frame: pd.DataFrame) -> Dict[str, object]:
    counts = {}
    for split in ["train", "val", "test"]:
        part = frame[frame["split"] == split]
        item = {
            "patients": int(part["subject_id"].nunique()),
            "studies": int(part[["subject_id", "study_id"]].drop_duplicates().shape[0]),
            "images": int(len(part)),
            "views": part["view_position"].value_counts().sort_index().to_dict(),
        }
        if "study_has_lateral" in part:
            item["studies_with_lateral"] = int(part["study_has_lateral"].sum())
        if "split_source" in part:
            item["by_split_source"] = {
                source: {
                    "patients": int(sub["subject_id"].nunique()),
                    "studies": int(
                        sub[["subject_id", "study_id"]].drop_duplicates().shape[0]
                    ),
                    "images": int(len(sub)),
                }
                for source, sub in part.groupby("split_source")
            }
        counts[split] = item
    return counts


def _carveout_prevalence(
    frame: pd.DataFrame, binary_columns: Sequence[str]
) -> pd.DataFrame:
    remaining = frame[(frame["split"] == "train")]
    carved = frame[frame["split_source"] == "train_carveout"]
    records = []
    for label, column in zip(MIMIC_CXR_LABELS, binary_columns):
        left = float(remaining[column].mean()) if len(remaining) else math.nan
        right = float(carved[column].mean()) if len(carved) else math.nan
        records.append(
            {
                "label": label,
                "train_remaining_prevalence": left,
                "train_carveout_prevalence": right,
                "abs_difference": abs(left - right),
                "train_remaining_n": len(remaining),
                "train_carveout_n": len(carved),
            }
        )
    return pd.DataFrame(records)


def _write_plots(
    output_dir: Path,
    manifest: pd.DataFrame,
    summary: Dict[str, object],
    prevalence: pd.DataFrame,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    stage_labels = {
        "split_table_after_carveout": "Official split table (after 5% train-to-val carve-out)",
        "input_condition_selection": f"Input condition: {summary.get('input_condition', '')}",
        "subject_holdout": "Subject holdout (MS-CXR) removed from train/val",
        "prespecified_train_subset": "Prespecified train subset (val/test not subset)",
        "official_label_checks": "Official CheXpert labels present and consistent",
        "report_target_filter": "Non-empty FINDINGS/IMPRESSION target",
        "image_availability_checks": "Image on disk, ledger ok, hashes verified",
        "final_cohort": "Final cohort (after duplicate removal)",
    }
    flow = summary.get("flow", [])
    height = max(4.0, 1.25 * len(flow) + 0.6)
    fig, ax = plt.subplots(figsize=(12, height))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    step = 1.0 / max(1, len(flow))
    previous = None
    for position, item in enumerate(flow):
        y = 1.0 - step * (position + 0.5)
        total = item["total"]
        per_split = "   ".join(
            f"{split}: {item[split]['patients']:,} pt / {item[split]['studies']:,} st / {item[split]['images']:,} img"
            for split in ["train", "val", "test"]
        )
        final = item["stage"] == "final_cohort"
        ax.text(
            0.40,
            y,
            f"{stage_labels.get(item['stage'], item['stage'])}\n"
            f"{total['patients']:,} patients | {total['studies']:,} studies | {total['images']:,} images\n"
            f"{per_split}",
            ha="center",
            va="center",
            fontsize=8,
            bbox={"boxstyle": "round", "fc": "#e4f6e8" if final else "#dceeff"},
        )
        if previous is not None:
            ax.annotate(
                "",
                xy=(0.40, y + 0.30 * step),
                xytext=(0.40, y + 0.70 * step),
                arrowprops={"arrowstyle": "->"},
            )
            removed = {
                key: previous["total"][key] - total[key]
                for key in ["patients", "studies", "images"]
            }
            ax.text(
                0.86,
                y + 0.5 * step,
                f"removed: {removed['images']:,} img, {removed['studies']:,} st, {removed['patients']:,} pt",
                ha="center",
                va="center",
                fontsize=7.5,
                bbox={"boxstyle": "round", "fc": "#fde2e2"},
            )
        previous = item
    ax.set_title("Experiment 1 cohort flow (patients / studies / images)", fontsize=10)
    fig.tight_layout()
    fig.savefig(figure_dir / "cohort_flow.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    audit = summary.get("duplicate_audit", {})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    pairs = ["train_val", "train_test", "val_test"]
    source_overlap = [summary["official_source_subject_overlap"][key]["count"] for key in pairs]
    final_overlap = [summary["subject_overlap"][key]["count"] for key in pairs]
    positions = np.arange(len(pairs))
    axes[0, 0].bar(positions - 0.2, source_overlap, width=0.4, label="official source")
    axes[0, 0].bar(positions + 0.2, final_overlap, width=0.4, label="final cohort")
    axes[0, 0].set_xticks(positions, [pair.replace("_", " / ") for pair in pairs])
    axes[0, 0].set_title("Patient overlap between splits")
    axes[0, 0].legend()
    exact = [
        audit.get("exact_image_hash_groups_within_split", 0),
        audit.get("exact_image_hash_groups_cross_split", 0),
    ]
    axes[0, 1].bar(["within split", "cross split"], exact, color=["#7aa6c2", "#d9534f"])
    axes[0, 1].set_title("Exact image SHA-256 duplicate groups")
    stats = audit.get("near_pair_statistics", {})
    decisions = ["confirmed_duplicate", "pending", "not_duplicate"]
    width = 0.38
    positions = np.arange(len(decisions))
    for offset, kind, colour in [(-width / 2, "within_split", "#7aa6c2"), (width / 2, "cross_split", "#d9534f")]:
        values = [stats.get(kind, {}).get("final_decisions", {}).get(name, 0) for name in decisions]
        axes[1, 0].bar(positions + offset, values, width=width, color=colour, label=kind.replace("_", " "))
    axes[1, 0].set_xticks(positions, ["confirmed\nduplicate", "pending\n(manual)", "not\nduplicate"])
    axes[1, 0].legend()
    axes[1, 0].set_title("Two-stage near-duplicate decisions (kNN + ECC)")
    reports = audit.get("report_hash_duplicates", {})
    axes[1, 1].bar(
        ["within split\ngroups", "cross split\ngroups"],
        [reports.get("groups_within_split_only", 0), reports.get("groups_cross_split", 0)],
        color=["#7aa6c2", "#d9534f"],
    )
    axes[1, 1].set_title("Identical normalized report targets (groups)")
    for axis in axes.ravel():
        for patch in axis.patches:
            axis.annotate(
                f"{int(patch.get_height()):,}",
                (patch.get_x() + patch.get_width() / 2, patch.get_height()),
                ha="center",
                va="bottom",
                fontsize=8,
            )
        axis.set_ylim(bottom=0)
    fig.suptitle("Duplicate and overlap audit (aggregate counts)")
    fig.tight_layout()
    fig.savefig(figure_dir / "duplicate_overlap_audit.png", dpi=180)
    plt.close(fig)

    pivot = prevalence.pivot(
        index="label", columns="split", values="prevalence"
    ).reindex(MIMIC_CXR_LABELS)
    fig, ax = plt.subplots(figsize=(12, 6))
    pivot.plot(kind="bar", ax=ax)
    ax.set_ylabel("Prevalence")
    ax.set_xlabel("")
    ax.set_ylim(bottom=0)
    ax.legend(title="Split")
    fig.tight_layout()
    fig.savefig(figure_dir / "split_label_prevalence.png", dpi=180)
    plt.close(fig)


def _protocol_rules(config: CohortConfig) -> Dict[str, object]:
    return {
        "design_decision_date": DESIGN_DECISION_DATE,
        "input_condition_role": INPUT_CONDITIONS[config.input_condition],
        "input_conditions": {
            PRIMARY_INPUT_CONDITION: {
                "role": "primary",
                "rule": FRONTAL_SELECTION_RULE,
            },
            SENSITIVITY_INPUT_CONDITION: {
                "role": "sensitivity",
                "rule": SENSITIVITY_SELECTION_RULE,
            },
        },
        "frontal_views": sorted(FRONTAL_VIEWS),
        "lateral_views": sorted(LATERAL_VIEWS),
        "view_priority": VIEW_PRIORITY,
        "report_section_rule": SECTION_EXTRACTION_RULE,
        "report_target_sections": list(TARGET_SECTIONS),
        "sentence_removal": {
            "comparison": {
                "policy": config.comparison_policy,
                "pattern": COMPARISON_RE.pattern,
            },
            "lateral_view": {
                "policy": config.lateral_view_policy,
                "patterns": LATERAL_VIEW_PATTERNS,
                "note": "Only references to the lateral radiographic view; anatomical 'lateral' (e.g. lateral costophrenic angle, lateral aspect) is kept. Lateral decubitus recommendations are kept.",
            },
        },
        "validation_carveout": {
            "fraction": config.val_carveout_fraction,
            "seed": config.val_carveout_seed,
            "method": "Unstratified seeded patient shuffle: all official-train patients (before eligibility filters) sorted as strings, permuted with numpy.random.default_rng(seed), first floor(fraction*N+0.5) moved to val with all their studies. Official val/test unchanged. Carve-out vs remaining-train label prevalence is reported, not optimized.",
        },
        "image_hash_policy": {
            "ledger": config.image_hash_ledger,
            "exact_duplicate_hash": (
                "ledger sha256_original (hash of the original PhysioNet JPG before resizing)"
                if config.image_hash_ledger
                else "SHA-256 of the stored image file"
            ),
            "near_duplicate_hash": "Two-stage method on the stored (possibly resized) file (see near_duplicate_policy); dHash is recorded only",
            "missing_images": "Images absent from disk, absent from the ledger, whose last ledger row is not 'ok', an invalid sha256_original, or a stored-file SHA-256 that disagrees with the ledger are logged as exclusions; the gate check no_missing_or_unverified_images fails while any exist.",
            "ledger_ok_statuses": sorted(LEDGER_OK_STATUSES),
        },
    }


def build_experiment1_cohort(
    config: CohortConfig, workers: Optional[int] = None
) -> Dict[str, object]:
    """Build, audit, freeze, and checksum the Experiment 1 manifest.

    ``workers`` only sets CPU parallelism for image hashing and near-duplicate pair
    statistics (default ``default_hash_workers()``); results do not depend on it.
    """
    _validate_config(config)
    started = time.perf_counter()
    timings: Dict[str, float] = {}

    def mark(name: str) -> None:
        timings[name] = round(time.perf_counter() - started, 1)

    workers = default_hash_workers() if workers is None else max(1, int(workers))
    # Verify prespecified population inputs before any heavy work.
    train_subset_pairs, train_subset_info = None, None
    if config.train_subset_manifest:
        train_subset_pairs, train_subset_info = load_train_subset_manifest(
            Path(config.train_subset_manifest), config.train_subset_manifest_sha256
        )
    holdout_subjects, holdout_info = None, None
    if config.holdout_subject_ids_csv:
        holdout_subjects, holdout_info = load_holdout_subjects(
            Path(config.holdout_subject_ids_csv), config.holdout_subject_ids_sha256
        )

    precomputed_targets, precomputed_targets_info = None, None
    if config.report_targets_file:
        precomputed_targets, precomputed_targets_info = load_precomputed_report_targets(
            Path(config.report_targets_file),
            str(config.report_targets_column),
            config.report_targets_sha256,
        )
    sensitivity_targets = []
    for entry in config.sensitivity_report_targets or []:
        table, info = load_precomputed_report_targets(
            Path(entry["file"]), str(entry["column"]), entry["sha256"]
        )
        info = {**info, "rule": SENSITIVITY_TARGETS_RULE}
        sensitivity_targets.append((str(entry["column"]), table, info))
    code_version = _code_version()

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    exclusions: List[Dict[str, object]] = []
    duplicate_rows: List[Dict[str, object]] = []
    flow_stages: List[Dict[str, object]] = []

    def stage(name: str, current: pd.DataFrame) -> None:
        flow_stages.append({"stage": name, **_stage_counts(current)})

    metadata_path, split_path, labels_path = map(
        Path, [config.metadata_csv, config.split_csv, config.labels_csv]
    )
    metadata = pd.read_csv(metadata_path, low_memory=False)
    splits = pd.read_csv(split_path, low_memory=False)
    labels = pd.read_csv(labels_path, low_memory=False)
    required_metadata = {"dicom_id", "ViewPosition"}
    required_split = {"dicom_id", "subject_id", "study_id", "split"}
    required_labels = {"subject_id", "study_id", *MIMIC_CXR_LABELS}
    for name, frame, required in [
        ("metadata", metadata, required_metadata),
        ("split", splits, required_split),
        ("labels", labels, required_labels),
    ]:
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name} table missing columns: {sorted(missing)}")

    source_rows = len(splits)
    for frame in [metadata, splits, labels]:
        if "subject_id" in frame:
            frame["subject_id"] = frame["subject_id"].map(_normalise_id)
        if "study_id" in frame:
            frame["study_id"] = frame["study_id"].map(_normalise_id)
        if "dicom_id" in frame:
            frame["dicom_id"] = frame["dicom_id"].astype(str).str.strip()
    splits["split"] = splits["split"].map(_normalise_split)
    invalid_splits = sorted(set(splits["split"]) - {"train", "val", "test"})
    if invalid_splits:
        raise ValueError(f"Unexpected split values: {invalid_splits}")

    for table_name, frame, keys in [
        ("metadata", metadata, ["dicom_id"]),
        ("split", splits, ["dicom_id"]),
        ("labels", labels, ["subject_id", "study_id"]),
    ]:
        duplicate_mask = frame.duplicated(keys, keep=False)
        if duplicate_mask.any():
            duplicate_rows.append(
                {
                    "kind": "duplicate_identifier",
                    "source": table_name,
                    "count": int(duplicate_mask.sum()),
                    "details": ",".join(keys),
                }
            )
        frame.drop_duplicates(keys, keep="first", inplace=True)

    source_subject_overlap = _overlap_counts(splits)
    source_study_split_counts = splits.groupby(["subject_id", "study_id"])[
        "split"
    ].nunique()
    source_image_split_counts = splits.groupby("dicom_id")["split"].nunique()

    splits, carveout_info = assign_validation_carveout(
        splits, config.val_carveout_fraction, config.val_carveout_seed
    )
    carveout_patients = sorted(
        set(splits.loc[splits["split_source"] == "train_carveout", "subject_id"])
    )
    stage("split_table_after_carveout", splits)
    split_lookup = dict(
        zip(
            zip(splits["subject_id"].astype(str), splits["study_id"].astype(str)),
            splits["split"],
        )
    )

    metadata_id_mismatch_count = 0
    if {"subject_id", "study_id"}.issubset(metadata.columns):
        identity_check = splits[["subject_id", "study_id", "dicom_id"]].merge(
            metadata,
            on="dicom_id",
            how="inner",
            suffixes=("_split", "_metadata"),
            validate="one_to_one",
        )
        identity_mismatch = (
            identity_check["subject_id_split"] != identity_check["subject_id_metadata"]
        ) | (identity_check["study_id_split"] != identity_check["study_id_metadata"])
        metadata_id_mismatch_count = int(identity_mismatch.sum())
        if metadata_id_mismatch_count:
            bad_ids = set(identity_check.loc[identity_mismatch, "dicom_id"])
            for row in identity_check.loc[
                identity_mismatch,
                ["subject_id_split", "study_id_split", "dicom_id"],
            ].to_dict("records"):
                exclusions.append(
                    {
                        "subject_id": row["subject_id_split"],
                        "study_id": row["study_id_split"],
                        "dicom_id": row["dicom_id"],
                        "reason": "metadata_identifier_mismatch",
                    }
                )
            splits = splits.loc[~splits["dicom_id"].isin(bad_ids)].copy()

    metadata_payload = metadata.drop(
        columns=["subject_id", "study_id"], errors="ignore"
    )
    frame = splits.merge(
        metadata_payload,
        on="dicom_id",
        how="left",
        validate="one_to_one",
        indicator="_metadata_join",
    )
    missing_metadata = frame["_metadata_join"] != "both"
    for row in frame.loc[
        missing_metadata, ["subject_id", "study_id", "dicom_id"]
    ].to_dict("records"):
        exclusions.append({**row, "reason": "missing_metadata"})
    frame = frame.loc[~missing_metadata].drop(columns="_metadata_join").copy()
    frame["view_position"] = frame["ViewPosition"].map(_normalise_view)

    pre_selection_pairs = set(
        zip(frame["subject_id"].astype(str), frame["study_id"].astype(str))
    )
    frame, selection_exclusions = select_input_images(frame, config.input_condition)
    exclusions.extend(selection_exclusions)
    not_selected_pairs = pre_selection_pairs - set(
        zip(frame["subject_id"].astype(str), frame["study_id"].astype(str))
    )
    stage("input_condition_selection", frame)

    holdout_result = None
    pre_holdout_frame = frame
    if holdout_subjects is not None:
        frame, holdout_exclusions, holdout_result = apply_subject_holdout(
            frame, holdout_subjects
        )
        exclusions.extend(holdout_exclusions)
        stage("subject_holdout", frame)
    train_subset_result = None
    labelled_pairs = set(
        zip(labels["subject_id"].astype(str), labels["study_id"].astype(str))
    )
    if train_subset_pairs is not None:
        frame, subset_exclusions, train_subset_result = apply_train_subset(
            frame,
            train_subset_pairs,
            split_lookup,
            labelled_pairs=labelled_pairs,
            holdout_subjects=holdout_subjects,
            not_selected_pairs=not_selected_pairs,
        )
        exclusions.extend(subset_exclusions)
        stage("prespecified_train_subset", frame)
    holdout_shift = None
    if holdout_subjects is not None:
        before = pre_holdout_frame
        if train_subset_pairs is not None:
            before, _, _ = apply_train_subset(before, train_subset_pairs, split_lookup)
        holdout_shift = holdout_prevalence_shift(
            before, frame, labels, config.uncertainty_policy, config.missing_label_policy
        )
    mark("selection_and_population_restrictions")

    label_columns = ["subject_id", "study_id", *MIMIC_CXR_LABELS]
    frame = frame.merge(
        labels[label_columns],
        on=["subject_id", "study_id"],
        how="left",
        validate="many_to_one",
        indicator="_label_join",
    )
    missing_labels = frame["_label_join"] != "both"
    for row in frame.loc[
        missing_labels, ["subject_id", "study_id", "dicom_id"]
    ].to_dict("records"):
        exclusions.append({**row, "reason": "missing_official_labels"})
    frame = frame.loc[~missing_labels].copy()

    raw_columns, binary_columns = [], []
    for label in MIMIC_CXR_LABELS:
        slug = _slug(label)
        raw_name, binary_name = f"raw_label_{slug}", f"label_{slug}"
        frame.rename(columns={label: raw_name}, inplace=True)
        frame[binary_name] = frame[raw_name].map(
            lambda value: _map_label(
                value, config.uncertainty_policy, config.missing_label_policy
            )
        )
        raw_columns.append(raw_name)
        binary_columns.append(binary_name)
    no_finding = f"label_{_slug('No Finding')}"
    support_devices = f"label_{_slug('Support Devices')}"
    pathology_columns = [
        column
        for column in binary_columns
        if column not in {no_finding, support_devices}
    ]
    inconsistent = (frame[no_finding] == 1) & (frame[pathology_columns].sum(axis=1) > 0)
    for row in frame.loc[inconsistent, ["subject_id", "study_id", "dicom_id"]].to_dict(
        "records"
    ):
        exclusions.append({**row, "reason": "inconsistent_no_finding"})
    frame = frame.loc[~inconsistent].copy()
    stage("official_label_checks", frame)

    frame = _attach_report_sources(frame, config)
    frame = _apply_report_cleaning(frame, config)
    precomputed_target_counts = None
    precomputed_missing_by_rule_target = None
    if precomputed_targets is not None:
        frame, precomputed_target_counts = apply_precomputed_report_targets(
            frame, precomputed_targets
        )
        # Provenance of studies absent from the targets file: was the rule-based
        # (section rule + sentence removal) target empty as well?
        missing = frame["precomputed_target_status"] == PRECOMPUTED_TARGET_REASONS[0]
        rule_empty = frame["rule_report_target"].fillna("").str.len() == 0
        precomputed_missing_by_rule_target = {
            split: {
                "rule_target_empty": int((missing & rule_empty & (frame["split"] == split)).sum()),
                "rule_target_nonempty": int((missing & ~rule_empty & (frame["split"] == split)).sum()),
            }
            for split in ["train", "val", "test"]
        }
    sentence_log = [
        {
            "subject_id": row.subject_id,
            "study_id": row.study_id,
            "dicom_id": row.dicom_id,
            "split": row.split,
            "reason": "|".join(item["reasons"]),
            "sentence": item["sentence"],
        }
        for row in frame[
            ["subject_id", "study_id", "dicom_id", "split", "removed_sentence_records"]
        ].itertuples()
        for item in row.removed_sentence_records
    ]
    report_target_stats = _report_target_stats(frame)
    if config.require_report_target:
        missing_report = frame["report_target"].str.len() == 0
        for row in frame.loc[
            missing_report,
            [
                "subject_id",
                "study_id",
                "dicom_id",
                "report_source_text",
                "report_target_sections",
                "report_sections_present",
                *(
                    ["precomputed_target_status"]
                    if "precomputed_target_status" in frame.columns
                    else []
                ),
            ],
        ].to_dict("records"):
            reason = _report_exclusion_reason(row)
            exclusions.append(
                {
                    "subject_id": row["subject_id"],
                    "study_id": row["study_id"],
                    "dicom_id": row["dicom_id"],
                    "report_sections_present": row["report_sections_present"],
                    "reason": reason,
                }
            )
        frame = frame.loc[~missing_report].copy()
    stage("report_target_filter", frame)
    # Sensitivity target variants: extra columns on the rows the primary target
    # defined; they never add or remove rows.
    for column, table, _ in sensitivity_targets:
        keys = set(zip(table["subject_id"], table["study_id"]))
        present = [
            key in keys
            for key in zip(frame["subject_id"].astype(str), frame["study_id"].astype(str))
        ]
        frame = attach_sensitivity_report_targets(frame, column, table)
        frame[f"_present_{column}"] = present
    mark("labels_and_report_targets")

    image_root = Path(config.image_root)
    frame["relative_image_path"] = [
        _relative_image_path(row.subject_id, row.study_id, row.dicom_id)
        for row in frame.itertuples()
    ]
    frame["image_path"] = [
        str(
            _image_path(
                image_root, row.subject_id, row.study_id, row.dicom_id
            ).resolve()
        )
        for row in frame.itertuples()
    ]
    exists = frame["image_path"].map(lambda value: Path(value).exists())
    for row in frame.loc[
        ~exists, ["subject_id", "study_id", "dicom_id", "image_path"]
    ].to_dict("records"):
        exclusions.append({**row, "reason": "missing_image_file"})
    frame = frame.loc[exists].copy().reset_index(drop=True)

    ledger_columns = [
        "ledger_sha256_original",
        "ledger_bytes_original",
        "ledger_width_original",
        "ledger_height_original",
        "ledger_width_stored",
        "ledger_height_stored",
        "ledger_sha256_stored",
        "ledger_checksum_verified",
        "ledger_status",
    ]
    stored_hash_verified = 0
    stored_hash_unverifiable = 0
    feature_cache_path = output_dir / "_near_duplicate_cache.u8"
    descriptors, feature_cache = None, None
    if config.image_hash_ledger:
        ledger = load_image_hash_ledger(Path(config.image_hash_ledger))
        frame = frame.merge(
            ledger,
            on="relative_image_path",
            how="left",
            validate="many_to_one",
            indicator="_ledger_join",
        )
        not_in_ledger = frame["_ledger_join"] != "both"
        status_bad = ~not_in_ledger & ~frame["ledger_status_ok"].eq(True)
        sha_bad = (
            ~not_in_ledger
            & ~status_bad
            & ~frame["ledger_sha256_original"]
            .fillna("")
            .map(lambda value: bool(_SHA256_RE.fullmatch(value)))
        )
        for mask, reason in [
            (not_in_ledger, "image_missing_from_hash_ledger"),
            (status_bad, "image_ledger_status_not_ok"),
            (sha_bad, "image_ledger_invalid_sha256_original"),
        ]:
            for row in frame.loc[
                mask, ["subject_id", "study_id", "dicom_id", "relative_image_path"]
            ].to_dict("records"):
                exclusions.append({**row, "reason": reason})
        frame = (
            frame.loc[~(not_in_ledger | status_bad | sha_bad)]
            .drop(columns=["_ledger_join", "ledger_status_ok"])
            .copy()
            .reset_index(drop=True)
        )
        if "ledger_checksum_verified" not in frame:
            frame["ledger_checksum_verified"] = ""
        frame["image_sha256"] = frame["ledger_sha256_original"]
        frame["image_sha256_source"] = "ledger_sha256_original"
        if config.compute_image_hashes:
            stored_hashes, dhashes, descriptors, feature_cache = nd.extract_features(
                frame["image_path"].tolist(), feature_cache_path, workers
            )
            frame["_feature_row"] = np.arange(len(frame))
            frame["image_sha256_stored"] = stored_hashes
            frame["image_dhash"] = dhashes
            verifiable = frame["ledger_sha256_stored"].map(
                lambda value: bool(_SHA256_RE.fullmatch(str(value)))
            )
            mismatch = verifiable & (
                frame["image_sha256_stored"] != frame["ledger_sha256_stored"]
            )
            stored_hash_verified = int((verifiable & ~mismatch).sum())
            stored_hash_unverifiable = int((~verifiable).sum())
            for row in frame.loc[
                mismatch, ["subject_id", "study_id", "dicom_id", "relative_image_path"]
            ].to_dict("records"):
                exclusions.append(
                    {**row, "reason": "stored_image_sha256_mismatch_ledger"}
                )
            frame = frame.loc[~mismatch].copy().reset_index(drop=True)
        else:
            frame["image_sha256_stored"] = "NOT_COMPUTED"
    else:
        for column in ledger_columns:
            frame[column] = ""
        if config.compute_image_hashes:
            stored_hashes, dhashes, descriptors, feature_cache = nd.extract_features(
                frame["image_path"].tolist(), feature_cache_path, workers
            )
            frame["_feature_row"] = np.arange(len(frame))
            frame["image_sha256"] = stored_hashes
            frame["image_dhash"] = dhashes
            frame["image_sha256_source"] = "stored_file"
            frame["image_sha256_stored"] = frame["image_sha256"]
        else:
            frame["image_sha256"] = "NOT_COMPUTED"
            frame["image_sha256_source"] = "NOT_COMPUTED"
            frame["image_sha256_stored"] = "NOT_COMPUTED"
    exact_hash_available = bool(config.image_hash_ledger) or bool(
        config.compute_image_hashes
    )
    stage("image_availability_checks", frame)
    mark("image_hashing_and_verification")

    frame["report_target_sha256"] = frame["report_target"].map(sha256_text)
    near_pairs: List[Dict[str, object]] = []
    exact_group_counts = Counter()
    if exact_hash_available:
        drop_indices = set()
        for digest, group in frame.groupby("image_sha256", sort=False):
            if len(group) < 2:
                continue
            split_count = group["split"].nunique()
            duplicate_rows.append(
                {
                    "kind": "exact_image_hash",
                    "source": f"selected_images:{group['image_sha256_source'].iloc[0]}",
                    "count": len(group),
                    "details": json.dumps(
                        {
                            "sha256": digest,
                            "splits": sorted(group["split"].unique()),
                            "dicom_ids": group["dicom_id"].tolist(),
                        }
                    ),
                }
            )
            exact_group_counts[
                "cross_split" if split_count > 1 else "within_split"
            ] += 1
            exact_group_counts[
                "rows_cross_split" if split_count > 1 else "rows_within_split"
            ] += len(group)
            if split_count > 1:
                drop_indices.update(group.index)
                reason = "exact_image_duplicate_cross_split"
                victims = group
            else:
                victims = group.sort_values(
                    ["subject_id", "study_id", "dicom_id"]
                ).iloc[1:]
                drop_indices.update(victims.index)
                reason = "exact_image_duplicate_within_split"
            for row in victims[["subject_id", "study_id", "dicom_id"]].to_dict(
                "records"
            ):
                exclusions.append({**row, "reason": reason})
        if drop_indices:
            frame = frame.drop(index=sorted(drop_indices)).reset_index(drop=True)

    near_frame = pd.DataFrame()
    stage1_counts: Dict[str, int] = {}
    near_rule = dict(nd.FROZEN_RULE)
    if config.compute_image_hashes:
        if near_rule.get("stage2_confirmed_at_or_above") is None:
            raise ValueError("near-duplicate thresholds are not frozen (near_duplicates.FROZEN_RULE)")
        rows = frame["_feature_row"].to_numpy()
        feature_count = len(descriptors)
        # Avoid a second (N, V, D) copy when no feature row was dropped.
        matrix = (
            descriptors
            if np.array_equal(rows, np.arange(feature_count))
            else descriptors[rows]
        )
        descriptors = None
        split_values = frame["split"].astype(str).to_numpy()
        sha_values = frame["image_sha256"].astype(str).to_numpy()
        from threadpoolctl import threadpool_limits

        parts = []
        with threadpool_limits(limits=workers):
            for mode, label in [("cross", "cross_split"), ("within", "within_split")]:
                left, right, cosine = nd.knn_candidates(
                    matrix, split_values, int(near_rule["stage1_k"]), mode,
                    exclude_same=sha_values,
                )
                keep = cosine >= float(near_rule["stage1_min_cosine"])
                stage1_counts[f"{label}_knn_pairs"] = int(len(left))
                stage1_counts[f"{label}_candidates"] = int(keep.sum())
                per_image = np.bincount(
                    np.concatenate([left[keep], right[keep]]), minlength=len(matrix)
                )
                stage1_counts[f"{label}_candidates_per_image_mean"] = round(
                    float(per_image.mean()) if len(per_image) else 0.0, 4
                )
                stage1_counts[f"{label}_candidates_per_image_max"] = int(
                    per_image.max() if len(per_image) else 0
                )
                stage1_counts[f"{label}_images_with_candidate"] = int((per_image > 0).sum())
                parts.append((left[keep], right[keep], cosine[keep]))
        del matrix
        left = np.concatenate([part[0] for part in parts])
        right = np.concatenate([part[1] for part in parts])
        cosine = np.concatenate([part[2] for part in parts])
        mark("near_duplicate_stage1_knn")
        scores = nd.score_pairs(
            feature_cache_path, feature_count, list(zip(rows[left], rows[right])), workers
        )
        mark("near_duplicate_stage2_registration")
        near_frame = near_duplicate_pair_metadata(frame, left, right)
        near_frame["stage1_cosine"] = cosine
        score_frame = pd.DataFrame(scores)
        if score_frame.empty:
            score_frame = pd.DataFrame(columns=list(nd.STAGE2_COLUMNS))
        near_frame = pd.concat([near_frame, score_frame], axis=1)
        near_frame["auto_decision"] = [
            nd.decide(value, near_rule, band)
            for value, band in zip(near_frame["registered_ncc"], near_frame["bandpass_ncc"])
        ]
    else:
        frame["image_dhash"] = "NOT_COMPUTED"
    feature_cache = None
    if feature_cache_path.exists():
        feature_cache_path.unlink()
    if "_feature_row" in frame:
        frame = frame.drop(columns="_feature_row")

    review_map: Dict[Tuple[str, str], str] = {}
    if config.near_duplicate_review_csv:
        review_path = Path(config.near_duplicate_review_csv)
        review = pd.read_csv(review_path, dtype=str).fillna("")
        required_review = {"left_dicom_id", "right_dicom_id", "decision"}
        missing_review = required_review - set(review.columns)
        if missing_review:
            raise ValueError(
                f"near-duplicate review missing columns: {sorted(missing_review)}"
            )
        allowed_decisions = {"not_duplicate", "confirmed_duplicate"}
        invalid_decisions = sorted(set(review["decision"]) - allowed_decisions)
        if invalid_decisions:
            raise ValueError(
                f"Unexpected near-duplicate decisions: {invalid_decisions}"
            )
        for row in review.itertuples():
            key = tuple(sorted((str(row.left_dicom_id), str(row.right_dicom_id))))
            review_map[key] = str(row.decision)

    confirmed_drop_ids = set()
    if len(near_frame):
        keys = [
            tuple(sorted((str(a), str(b))))
            for a, b in zip(near_frame["left_dicom_id"], near_frame["right_dicom_id"])
        ]
        reviewed = [review_map.get(key) for key in keys]
        near_frame["decision"] = [
            review if review else (auto if auto != "manual" else "pending")
            for review, auto in zip(reviewed, near_frame["auto_decision"])
        ]
        near_frame["decision_source"] = [
            "manual_review" if review else ("frozen_rule" if auto != "manual" else "pending_manual")
            for review, auto in zip(reviewed, near_frame["auto_decision"])
        ]
        near_frame = near_frame.sort_values(
            ["cross_split", "registered_ncc", "left_dicom_id", "right_dicom_id"],
            ascending=[False, False, True, True],
        ).reset_index(drop=True)
        confirmed = near_frame[near_frame["decision"] == "confirmed_duplicate"]
        for pair in confirmed.itertuples():
            if pair.cross_split:
                confirmed_drop_ids.update([str(pair.left_dicom_id), str(pair.right_dicom_id)])
            else:
                confirmed_drop_ids.add(max(str(pair.left_dicom_id), str(pair.right_dicom_id)))
    near_pairs = near_frame.to_dict("records")
    if confirmed_drop_ids:
        victims = frame[frame["dicom_id"].astype(str).isin(confirmed_drop_ids)]
        for row in victims[["subject_id", "study_id", "dicom_id", "split"]].to_dict("records"):
            exclusions.append({**row, "reason": "confirmed_near_image_duplicate"})
        frame = (
            frame.loc[~frame["dicom_id"].astype(str).isin(confirmed_drop_ids)]
            .copy()
            .reset_index(drop=True)
        )

    stage("final_cohort", frame)

    frame["label_vector"] = frame[binary_columns].astype(int).values.tolist()
    frame["label_vector"] = frame["label_vector"].map(json.dumps)
    frame["label_names"] = frame.apply(
        lambda row: "|".join(
            label
            for label, column in zip(MIMIC_CXR_LABELS, binary_columns)
            if row[column] == 1
        ),
        axis=1,
    )
    frame["dataset_name"] = config.dataset_name
    frame["dataset_version"] = config.dataset_version
    frame["input_condition"] = config.input_condition
    frame["input_condition_role"] = INPUT_CONDITIONS[config.input_condition]
    frame["has_labels"] = True
    frame["has_summary"] = frame["report_target"].str.len() > 0
    frame["summary_text"] = frame["report_target"]
    frame["reference_text"] = frame["report_target"]

    subject_overlap = _overlap_counts(frame)
    study_split_counts = frame.groupby(["subject_id", "study_id"])["split"].nunique()
    image_split_counts = frame.groupby("dicom_id")["split"].nunique()
    near_cross_split = sum(bool(row["cross_split"]) for row in near_pairs)
    pending_near_cross_split = sum(
        bool(row["cross_split"]) and row.get("decision", "pending") == "pending"
        for row in near_pairs
    )

    prevalence_records = []
    for split in ["train", "val", "test"]:
        split_frame = frame[frame["split"] == split]
        for label, column in zip(MIMIC_CXR_LABELS, binary_columns):
            prevalence_records.append(
                {
                    "split": split,
                    "label": label,
                    "positive": int(split_frame[column].sum()),
                    "n": len(split_frame),
                    "prevalence": (
                        float(split_frame[column].mean())
                        if len(split_frame)
                        else math.nan
                    ),
                }
            )
    prevalence = pd.DataFrame(prevalence_records)
    carveout_prevalence = _carveout_prevalence(frame, binary_columns)

    overlap_matrix = pd.DataFrame(
        index=MIMIC_CXR_LABELS, columns=MIMIC_CXR_LABELS, dtype=int
    )
    for left_label, left_col in zip(MIMIC_CXR_LABELS, binary_columns):
        for right_label, right_col in zip(MIMIC_CXR_LABELS, binary_columns):
            overlap_matrix.loc[left_label, right_label] = int(
                ((frame[left_col] == 1) & (frame[right_col] == 1)).sum()
            )

    included_by_split = _split_counts(frame)
    for split in ["train", "val", "test"]:
        subset = frame[frame["split"] == split]
        included_by_split[split]["comparison_sentences_removed"] = int(
            subset["comparison_sentence_count"].sum()
        )
        included_by_split[split]["lateral_view_sentences_removed"] = int(
            subset["lateral_view_sentence_count"].sum()
        )
        included_by_split[split]["report_target_sections"] = (
            subset["report_target_sections"].value_counts().sort_index().to_dict()
        )
        included_by_split[split]["report_target_source"] = (
            subset["report_target_source"].value_counts().sort_index().to_dict()
        )

    exclusion_counts = Counter(row["reason"] for row in exclusions)
    image_availability_exclusions = sum(
        exclusion_counts.get(reason, 0) for reason in IMAGE_AVAILABILITY_REASONS
    )
    report_duplicate_groups = frame.groupby("report_target_sha256").filter(
        lambda group: len(group) > 1
    )
    report_duplicate_table = (
        report_duplicate_groups.groupby("report_target_sha256")
        .agg(
            rows=("dicom_id", "size"),
            subjects=("subject_id", "nunique"),
            splits=("split", lambda values: "|".join(sorted(set(values)))),
            split_count=("split", "nunique"),
        )
        .reset_index()
        .sort_values(["rows", "report_target_sha256"], ascending=[False, True])
    )
    report_cross = report_duplicate_table[report_duplicate_table["split_count"] > 1]
    report_within = report_duplicate_table[report_duplicate_table["split_count"] == 1]
    split_hashes = {
        split: set(frame.loc[frame["split"] == split, "report_target_sha256"])
        for split in ["train", "val", "test"]
    }
    report_duplicate_summary = {
        "normalization": "lowercase, whitespace collapsed, SHA-256 of the final report_target",
        "groups_total": int(len(report_duplicate_table)),
        "rows_in_groups": int(report_duplicate_table["rows"].sum()),
        "groups_within_split_only": int(len(report_within)),
        "rows_within_split_only": int(report_within["rows"].sum()),
        "groups_cross_split": int(len(report_cross)),
        "rows_cross_split": int(report_cross["rows"].sum()),
        "groups_single_subject": int((report_duplicate_table["subjects"] == 1).sum()),
        "largest_group_rows": int(report_duplicate_table["rows"].max())
        if len(report_duplicate_table)
        else 0,
        "shared_hashes_by_split_pair": {
            f"{left}_{right}": len(split_hashes[left] & split_hashes[right])
            for left, right in [("train", "val"), ("train", "test"), ("val", "test")]
        },
        "note": "Identical normalized targets across splits are common short normal statements; they are reported, not excluded (images and patients are disjoint).",
    }
    def _quantiles(values) -> Dict[str, float]:
        values = [float(value) for value in values if value is not None and np.isfinite(value)]
        if not values:
            return {}
        quantiles = np.quantile(values, [0.0, 0.5, 0.9, 0.99, 1.0])
        return {
            name: round(float(value), 4)
            for name, value in zip(["min", "median", "p90", "p99", "max"], quantiles)
        }

    near_pair_statistics = {}
    for kind, flag in [("cross_split", True), ("within_split", False)]:
        part = near_frame[near_frame["cross_split"] == flag] if len(near_frame) else near_frame
        near_pair_statistics[kind] = {
            "stage1_knn_pairs": stage1_counts.get(f"{kind}_knn_pairs", 0),
            "stage1_candidates": stage1_counts.get(f"{kind}_candidates", 0),
            "stage1_candidates_per_image_mean": stage1_counts.get(f"{kind}_candidates_per_image_mean", 0),
            "stage1_candidates_per_image_max": stage1_counts.get(f"{kind}_candidates_per_image_max", 0),
            "stage1_images_with_candidate": stage1_counts.get(f"{kind}_images_with_candidate", 0),
            "stage2_auto_decisions": {
                decision: int((part["auto_decision"] == decision).sum()) if len(part) else 0
                for decision in ["confirmed_duplicate", "manual", "not_duplicate"]
            },
            "final_decisions": {
                decision: int((part["decision"] == decision).sum()) if len(part) else 0
                for decision in ["confirmed_duplicate", "pending", "not_duplicate"]
            },
            "stage1_cosine": _quantiles(part["stage1_cosine"]) if len(part) else {},
            "registered_ncc": _quantiles(part["registered_ncc"]) if len(part) else {},
            "registered_ssim": _quantiles(part["registered_ssim"]) if len(part) else {},
            "bandpass_ncc": _quantiles(part["bandpass_ncc"]) if len(part) else {},
            "bandpass_ncc_of_pairs_at_or_above_T_hi": (
                _quantiles(
                    part.loc[
                        part["registered_ncc"] >= float(near_rule["stage2_confirmed_at_or_above"]),
                        "bandpass_ncc",
                    ]
                )
                if len(part)
                else {}
            ),
            "pairs_at_or_above_T_hi": int(
                (part["registered_ncc"] >= float(near_rule["stage2_confirmed_at_or_above"])).sum()
            )
            if len(part)
            else 0,
            "ecc_converged": int(part["ecc_converged"].sum()) if len(part) else 0,
            "warp_plausible": int(part["warp_plausible"].sum()) if len(part) else 0,
            "same_subject": int(part["same_subject"].sum()) if len(part) else 0,
            "same_study_date": int(part["same_study_date"].sum()) if len(part) else 0,
            "same_view": int(part["same_view"].sum()) if len(part) else 0,
        }
    validation_info = (
        load_near_duplicate_validation(Path(config.near_duplicate_validation_json))
        if config.near_duplicate_validation_json
        else None
    )
    holdout_shift_summary = None
    if holdout_shift is not None:
        holdout_shift_summary = {
            split: {
                "n_before": int(part["n_before_holdout"].max()),
                "n_after": int(part["n_after_holdout"].max()),
                "max_abs_prevalence_difference": round(float(part["abs_difference"].max()), 6),
                "max_abs_label": str(part.loc[part["abs_difference"].idxmax(), "label"]),
                "max_rel_prevalence_difference": round(float(part["rel_difference"].max()), 6),
                "max_rel_label": str(part.loc[part["rel_difference"].idxmax(), "label"]),
            }
            for split, part in holdout_shift.groupby("split")
        }
    input_checksums = {
        str(path.resolve()): sha256_file(path)
        for path in [
            metadata_path,
            split_path,
            labels_path,
            Path(config.annotations_json or config.reports_root or ""),
            Path(config.near_duplicate_review_csv or ""),
            Path(config.image_hash_ledger or ""),
            Path(config.train_subset_manifest or ""),
            Path(config.holdout_subject_ids_csv or ""),
            Path(config.report_targets_file or ""),
            *[Path(entry["file"]) for entry in config.sensitivity_report_targets or []],
        ]
        if str(path) not in {"", "."} and path.is_file()
    }
    zero_patient_overlap = all(item["count"] == 0 for item in subject_overlap.values())
    zero_source_patient_overlap = all(
        item["count"] == 0 for item in source_subject_overlap.values()
    )
    official_test_untouched = bool(
        ((frame["official_split"] == "test") == (frame["split"] == "test")).all()
        and (
            frame.loc[frame["split_source"] == "train_carveout", "official_split"]
            == "train"
        ).all()
    )
    gate_checks = {
        "official_source_patient_overlap_is_zero": zero_source_patient_overlap,
        "official_source_study_overlap_is_zero": bool(
            (source_study_split_counts <= 1).all()
        ),
        "official_source_image_overlap_is_zero": bool(
            (source_image_split_counts <= 1).all()
        ),
        "metadata_identifiers_match_split": metadata_id_mismatch_count == 0,
        "patient_overlap_is_zero": zero_patient_overlap,
        "study_split_overlap_is_zero": bool((study_split_counts <= 1).all()),
        "image_split_overlap_is_zero": bool((image_split_counts <= 1).all()),
        "official_test_untouched": official_test_untouched,
        "one_image_per_study": bool(
            not frame.duplicated(["subject_id", "study_id"]).any()
        ),
        "all_images_exist": bool(
            frame["image_path"].map(lambda value: Path(value).exists()).all()
        ),
        "no_missing_or_unverified_images": image_availability_exclusions == 0,
        "label_schema_consistent": bool(
            not (
                (frame[no_finding] == 1) & (frame[pathology_columns].sum(axis=1) > 0)
            ).any()
        ),
        "report_targets_nonempty": (
            bool((frame["report_target"].str.len() > 0).all())
            if config.require_report_target
            else True
        ),
        "image_hashes_computed": bool(config.compute_image_hashes),
        "cross_split_near_duplicates_cleared": bool(config.compute_image_hashes)
        and pending_near_cross_split == 0,
        "near_duplicate_rule_validated": validation_info is not None
        and validation_info["acceptance_passed"],
        "all_primary_splits_nonempty": all(
            included_by_split[split]["images"] > 0 for split in ["train", "val", "test"]
        ),
    }
    if train_subset_result is not None:
        # The manifest was drawn from primary-condition studies. Under the primary
        # condition every manifest study must be selected; under the sensitivity
        # condition (a subset of the primary studies) manifest studies from which
        # the condition selected no image are expected and are not unmatched.
        unmatched = train_subset_result["manifest_pairs_not_among_selected_train_candidates"]
        if INPUT_CONDITIONS[config.input_condition] != "primary":
            unmatched -= train_subset_result["manifest_pairs_not_selected_by_input_condition"]
        train_subset_result["manifest_pairs_unmatched_for_gate"] = int(unmatched)
        gate_checks["train_subset_manifest_fully_matched"] = unmatched == 0
        gate_checks["train_subset_patient_level"] = bool(
            train_subset_result["patient_level_ok"]
        )
    if holdout_result is not None:
        holdout_set = holdout_subjects or set()
        final_test = frame[(frame["split"] == "test") & frame["subject_id"].astype(str).isin(holdout_set)]
        holdout_result["final_test_patients_from_holdout"] = int(final_test["subject_id"].nunique())
        holdout_result["final_test_studies_from_holdout"] = int(len(final_test))
        gate_checks["holdout_subjects_absent_from_train_val"] = not bool(
            frame.loc[frame["split"].isin(["train", "val"]), "subject_id"]
            .astype(str)
            .isin(holdout_set)
            .any()
        )
    summary = {
        "experiment": "Experiment 1: Leakage-Free Benchmark and Cohort Reconstruction",
        "dataset_name": config.dataset_name,
        "dataset_version": config.dataset_version,
        "input_condition": config.input_condition,
        "input_condition_role": INPUT_CONDITIONS[config.input_condition],
        "source_rows": source_rows,
        "included_rows": len(frame),
        "included_by_split": included_by_split,
        "exclusions": dict(sorted(exclusion_counts.items())),
        "image_availability_exclusions": image_availability_exclusions,
        "validation_carveout": {
            **carveout_info,
            "max_abs_prevalence_difference_vs_remaining_train": (
                float(carveout_prevalence["abs_difference"].max())
                if carveout_prevalence["abs_difference"].notna().any()
                else None
            ),
        },
        "train_subset": (
            {**train_subset_info, **train_subset_result}
            if train_subset_info is not None
            else None
        ),
        "subject_holdout_prevalence_shift": holdout_shift_summary,
        "precomputed_report_targets": (
            {
                **precomputed_targets_info,
                "candidate_status_counts": precomputed_target_counts,
                "missing_from_file_by_rule_target_by_split": precomputed_missing_by_rule_target,
            }
            if precomputed_targets_info is not None
            else None
        ),
        "sensitivity_report_targets": [
            {
                **info,
                "final_cohort_counts": _sensitivity_target_counts(
                    frame, column, frame[f"_present_{column}"].astype(bool)
                ),
            }
            for column, _, info in sensitivity_targets
        ],
        "code_version": code_version,
        "subject_holdout": (
            {**holdout_info, **holdout_result} if holdout_info is not None else None
        ),
        "flow": flow_stages,
        "official_source_subject_overlap": source_subject_overlap,
        "subject_overlap": subject_overlap,
        "study_overlap_rows": int((study_split_counts > 1).sum()),
        "image_overlap_rows": int((image_split_counts > 1).sum()),
        "image_hash_source": (
            "ledger_sha256_original"
            if config.image_hash_ledger
            else ("stored_file" if config.compute_image_hashes else "NOT_COMPUTED")
        ),
        "stored_hash_verification": {
            "verified_against_ledger": stored_hash_verified,
            "ledger_sha256_stored_missing": stored_hash_unverifiable,
        },
        "report_targets_before_exclusion_by_split": report_target_stats,
        "report_sentence_removal": {
            "comparison": int(frame["comparison_sentence_count"].sum()),
            "lateral_view": int(frame["lateral_view_sentence_count"].sum()),
        },
        "duplicate_audit": {
            "identifier_or_exact_image_groups": len(duplicate_rows),
            "near_duplicate_method": nd.METHOD_NAME,
            "near_duplicate_rule": near_rule,
            "near_image_pairs": len(near_pairs),
            "near_image_pairs_cross_split": near_cross_split,
            "pending_near_image_pairs_cross_split": pending_near_cross_split,
            "confirmed_near_image_pairs": sum(
                row.get("decision") == "confirmed_duplicate" for row in near_pairs
            ),
            "near_pair_statistics": near_pair_statistics,
            "exact_image_hash_groups_within_split": int(exact_group_counts["within_split"]),
            "exact_image_hash_rows_within_split": int(exact_group_counts["rows_within_split"]),
            "exact_image_hash_groups_cross_split": int(exact_group_counts["cross_split"]),
            "exact_image_hash_rows_cross_split": int(exact_group_counts["rows_cross_split"]),
            "repeated_report_rows": int(len(report_duplicate_groups)),
            "report_hash_duplicates": report_duplicate_summary,
        },
        "input_checksums": input_checksums,
        "gate_checks": gate_checks,
        "completion_gate_passed": all(gate_checks.values()),
        "failed_gate_checks": sorted(name for name, ok in gate_checks.items() if not ok),
    }

    ordered_columns = [
        "subject_id",
        "study_id",
        "dicom_id",
        "split",
        "official_split",
        "split_source",
        "image_path",
        "relative_image_path",
        "view_position",
        "study_image_count",
        "study_frontal_count",
        "study_lateral_count",
        "study_has_lateral",
        "study_views",
        "dataset_name",
        "dataset_version",
        "input_condition",
        "input_condition_role",
        *raw_columns,
        *binary_columns,
        "label_vector",
        "label_names",
        "report_source",
        "report_variants",
        "report_sections_present",
        "report_target_sections",
        "report_target_source",
        "report_target",
        "report_target_sha256",
        *(["report_target_origin"] if "report_target_origin" in frame.columns else []),
        *[column for column, _, _ in sensitivity_targets],
        "removed_comparison_sentences",
        "comparison_sentence_count",
        "removed_lateral_view_sentences",
        "lateral_view_sentence_count",
        "image_sha256",
        "image_sha256_source",
        "image_sha256_stored",
        *ledger_columns,
        "image_dhash",
        "has_labels",
        "has_summary",
        "summary_text",
        "reference_text",
    ]
    manifest_path = output_dir / "manifest.csv"
    frame[ordered_columns].sort_values(
        ["split", "subject_id", "study_id", "dicom_id"]
    ).to_csv(manifest_path, index=False)
    pd.DataFrame(exclusions).to_csv(output_dir / "exclusions.csv", index=False)
    pd.DataFrame(
        duplicate_rows, columns=["kind", "source", "count", "details"]
    ).to_csv(output_dir / "duplicate_audit.csv", index=False)
    pd.DataFrame(near_pairs).to_csv(
        output_dir / "near_duplicate_review.csv", index=False
    )
    report_duplicate_table.to_csv(
        output_dir / "report_hash_duplicate_groups.csv", index=False
    )
    if holdout_shift is not None:
        holdout_shift.to_csv(output_dir / "holdout_prevalence_shift.csv", index=False)
    final_dicoms = set(frame["dicom_id"].astype(str))
    sentence_frame = pd.DataFrame(
        sentence_log,
        columns=["subject_id", "study_id", "dicom_id", "split", "reason", "sentence"],
    )
    sentence_frame["in_final_manifest"] = (
        sentence_frame["dicom_id"].astype(str).isin(final_dicoms)
    )
    sentence_frame.to_csv(output_dir / "removed_report_sentences.csv", index=False)
    pd.DataFrame({"subject_id": carveout_patients}).to_csv(
        output_dir / "val_carveout_patients.csv", index=False
    )
    prevalence.to_csv(output_dir / "label_prevalence.csv", index=False)
    carveout_prevalence.to_csv(
        output_dir / "carveout_prevalence_comparison.csv", index=False
    )
    overlap_matrix.to_csv(output_dir / "label_overlap_counts.csv")

    protocol = {
        **asdict(config),
        **_protocol_rules(config),
        "label_order": MIMIC_CXR_LABELS,
        "label_source": "official MIMIC-CXR-JPG CheXpert table",
        "split_source": "official MIMIC-CXR-JPG split table plus seeded patient-level train-to-val carve-out",
        "selection_unit": "one frontal image per included study; a patient may contribute several studies, all in one split",
        "test_use": "Evaluate the frozen official test split once; tune only on validation (official val + carve-out).",
        "train_subset": (
            {
                "manifest": train_subset_info["path"],
                "sha256": train_subset_info["sha256"],
                "sha256_verified": True,
                "unique_studies": train_subset_info["unique_studies"],
                "unique_subjects": train_subset_info["unique_subjects"],
                "design_summary": train_subset_info.get("design_summary"),
                "rule": TRAIN_SUBSET_RULE,
                "exclusion_reason": TRAIN_SUBSET_EXCLUSION_REASON,
            }
            if train_subset_info is not None
            else {"manifest": None, "rule": "No train subset: all eligible train studies are used."}
        ),
        "subject_holdout": (
            {
                "csv": holdout_info["path"],
                "sha256": holdout_info["sha256"],
                "sha256_verified": True,
                "unique_subjects": holdout_info["unique_subjects"],
                "rule": HOLDOUT_RULE,
                "rationale": config.holdout_rationale,
                "exclusion_reason": HOLDOUT_EXCLUSION_REASON,
            }
            if holdout_info is not None
            else {"csv": None, "rule": "No subject holdout."}
        ),
        "report_targets_file": (
            {
                key: precomputed_targets_info[key]
                for key in ["path", "sha256", "sha256_verified", "column", "rows", "rule"]
            }
            if precomputed_targets_info is not None
            else {"file": None, "rule": "Targets from report_section_rule + sentence_removal (no precomputed targets file)."}
        ),
        "sensitivity_report_targets": [
            {key: info[key] for key in ["path", "sha256", "sha256_verified", "column", "rows", "rule"]}
            for _, _, info in sensitivity_targets
        ],
        "code_version": code_version,
        "near_duplicate_policy": {
            "amendment": NEAR_DUPLICATE_AMENDMENT,
            "rule": NEAR_DUPLICATE_METHOD_RULE,
            "frozen_thresholds": near_rule,
            "parameters": {
                "descriptor_size": nd.DESCRIPTOR_SIZE,
                "descriptor_center_crop_per_side": nd.DESCRIPTOR_CROP,
                "descriptor_variants_crop_offsetx_offsety_rotation": [
                    list(item) for item in nd.DESCRIPTOR_VARIANTS
                ],
                "descriptor_source": "256x256 INTER_AREA resize of the stored grayscale file",
                "equalize_size": nd.EQUALIZE_SIZE,
                "stage2_size": nd.STAT_SIZE,
                "ecc_levels": list(nd.ECC_LEVELS),
                "ecc_iterations": nd.ECC_ITERATIONS,
                "central_margin": nd.CENTRAL_MARGIN,
                "bandpass_sigmas": list(nd.BANDPASS_SIGMAS),
                "plausible_warp": {
                    "max_scale_ratio": round(math.exp(nd.MAX_LOG_SCALE), 3),
                    "max_rotation_deg": nd.MAX_ROTATION_DEG,
                    "max_translation_frac": nd.MAX_TRANSLATION_FRAC,
                },
            },
            "validation": validation_info,
            "legacy_fields_unused": ["near_duplicate_hamming", "max_near_duplicate_pairs"],
        },
        "pipeline_order": [
            "split table + validation carve-out",
            "metadata join and identifier checks",
            "input-condition image selection",
            "subject holdout (optional)",
            "prespecified train subset (optional)",
            "official labels and No Finding consistency",
            "report target extraction and sentence removal (replaced by report_targets_file when set)",
            "sensitivity report-target columns (optional; never change rows)",
            "image file / ledger / stored-hash checks",
            "exact image-hash duplicates",
            "two-stage near-duplicate decisions (amendment v3) and optional review overrides",
        ],
    }
    data_dictionary = {
        "subject_id": "De-identified patient identifier; split-disjoint grouping key.",
        "study_id": "Radiology study/report identifier.",
        "dicom_id": "Image identifier and JPG filename stem.",
        "split": "Final split (train/val/test) after the validation carve-out.",
        "official_split": "Official MIMIC-CXR-JPG split normalized to train/val/test.",
        "split_source": "'official' or 'train_carveout' (official-train patient moved to val).",
        "relative_image_path": "Path relative to the MIMIC-CXR-JPG root (files/pXX/pSUBJECT/sSTUDY/DICOM.jpg).",
        "view_position": "Normalized DICOM ViewPosition of the selected image (PA/AP/AP AXIAL).",
        "study_image_count": "Images in the official study (all views).",
        "study_frontal_count": "PA/AP/AP AXIAL images in the study.",
        "study_lateral_count": "LATERAL/LL/XTABLE LATERAL images in the study (not model inputs).",
        "study_has_lateral": "study_lateral_count > 0.",
        "raw_label_*": "Official CheXpert output: 1 present, 0 absent, -1 uncertain, blank not mentioned.",
        "label_*": f"Binary endpoint after uncertainty={config.uncertainty_policy}, missing={config.missing_label_policy}.",
        "report_sections_present": "Canonical names of known report section headers found.",
        "report_target_sections": "Sections used for the target (findings, findings_impression, impression, unlabeled_body_fallback, last_paragraph, or unsectioned).",
        "report_target_source": "Collapsed target source: findings, impression, both, fallback (unlabeled_body_fallback), last_paragraph, unsectioned, or none.",
        "report_target": (
            f"Primary report target: column {config.report_targets_column!r} of the checksum-verified "
            "report_targets_file (see protocol report_targets_file); the rule-based sentence "
            "removal below is NOT applied to it."
            if config.report_targets_file
            else "Current-study FINDINGS/IMPRESSION after removal of comparison- and lateral-view-dependent sentences."
        ),
        "report_target_origin": "'report_targets_file' when the target comes from report_targets_file (column absent otherwise).",
        **{
            column: f"Sensitivity report target {column!r} from {Path(info['path']).name} (sha256 {info['sha256']}); same rows as report_target; '' if absent/blank."
            for column, _, info in sensitivity_targets
        },
        "removed_comparison_sentences": (
            "JSON list of sentences removed with reason 'comparison' by the rule-based cleaning"
            + (" (provenance only: report_target comes from report_targets_file)." if config.report_targets_file else ".")
        ),
        "removed_lateral_view_sentences": (
            "JSON list of sentences removed with reason 'lateral_view' by the rule-based cleaning"
            + (" (provenance only: report_target comes from report_targets_file)." if config.report_targets_file else ".")
        ),
        "image_sha256": "Exact-duplicate key: ledger sha256_original when image_hash_ledger is set, else SHA-256 of the stored file.",
        "image_sha256_source": "'ledger_sha256_original', 'stored_file', or 'NOT_COMPUTED'.",
        "image_sha256_stored": "SHA-256 of the stored (possibly resized) file.",
        "ledger_*": "Values copied from the download ledger (blank without a ledger).",
        "image_dhash": "64-bit perceptual difference hash of the stored file (legacy; recorded only, no longer used for near-duplicate decisions).",
        "near_duplicate_review.csv:same_subject/same_study/same_view/same_study_date/study_date_gap_days/same_original_dimensions": "Metadata comparisons of the two images (StudyDate from the official metadata table; dimensions from the download ledger).",
        "near_duplicate_review.csv:stage1_cosine": "Stage-1 symmetric pair score: max over query variants of the descriptor cosine, max over both query directions.",
        "near_duplicate_review.csv:registered_ncc_forward/registered_ncc_backward/direction": "Stage-2 registered NCC with the right image registered onto the left (forward) and vice versa; registered_ncc is the larger.",
        "near_duplicate_review.csv:registered_ncc/registered_ssim/identity_ncc/overlap_fraction/ecc_converged/warp_*": "Stage-2 ECC-registered statistics at 256 px (see protocol near_duplicate_policy).",
        "near_duplicate_review.csv:bandpass_ncc": "NCC of the difference-of-Gaussians band (sigma 1.5/5 px at 256 px) of the chosen alignment; confirmation statistic (amendment v3).",
        "near_duplicate_review.csv:auto_decision": "Frozen-rule decision (confirmed_duplicate / not_duplicate / manual).",
        "near_duplicate_review.csv:decision/decision_source": "Applied decision: manual_review (near_duplicate_review_csv) overrides; otherwise the frozen rule; 'pending' for unreviewed manual-band pairs.",
        "holdout_prevalence_shift.csv": "Train/val label prevalence (primary binary policy) of study candidates after the train subset, before vs after the subject holdout.",
        "report_hash_duplicate_groups.csv": "One row per report_target_sha256 shared by more than one manifest row: rows, subjects, splits (no text).",
    }
    (output_dir / "cohort_summary.json").write_text(json.dumps(summary, indent=2))
    (output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2))
    (output_dir / "data_dictionary.json").write_text(
        json.dumps(data_dictionary, indent=2)
    )
    _write_plots(output_dir, frame, summary, prevalence)
    mark("outputs_written")
    summary["runtime_seconds"] = {"workers": workers, **timings}
    summary["peak_memory_mb"] = _peak_memory_mb()
    (output_dir / "cohort_summary.json").write_text(json.dumps(summary, indent=2))

    checksum_targets = sorted(
        path
        for path in output_dir.rglob("*")
        if path.is_file() and path.name != "checksums.sha256"
    )
    checksum_lines = [
        f"{sha256_file(path)}  {path.relative_to(output_dir)}"
        for path in checksum_targets
    ]
    (output_dir / "checksums.sha256").write_text("\n".join(checksum_lines) + "\n")
    return summary


def plan_experiment1_download(
    config: CohortConfig,
    output_dir: Optional[Path] = None,
    ignore_report_source: bool = False,
) -> Dict[str, object]:
    """Select the cohort's images before downloading pixels.

    The result is a deterministic list of the JPGs needed by the configured input
    condition across final train/val (including the carve-out)/test. It is not a
    locked manifest; pixel hashing and the final gate still happen in
    ``build_experiment1_cohort``.

    ``ignore_report_source=True`` is for image-download planning only: it skips
    the report-target filter so the list is a superset of every report-dependent
    cohort for this input condition.
    """
    _validate_config(config, require_report_source=not ignore_report_source)

    destination = Path(output_dir or Path(config.output_dir).parent / "download_plan")
    destination.mkdir(parents=True, exist_ok=True)
    metadata_path = Path(config.metadata_csv)
    split_path = Path(config.split_csv)
    labels_path = Path(config.labels_csv)
    metadata = pd.read_csv(metadata_path, low_memory=False)
    splits = pd.read_csv(split_path, low_memory=False)
    labels = pd.read_csv(labels_path, low_memory=False)

    required_metadata = {"dicom_id", "ViewPosition"}
    required_splits = {"dicom_id", "subject_id", "study_id", "split"}
    required_labels = {"subject_id", "study_id", *MIMIC_CXR_LABELS}
    for name, frame, required in [
        ("metadata", metadata, required_metadata),
        ("split", splits, required_splits),
        ("labels", labels, required_labels),
    ]:
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name} table missing columns: {sorted(missing)}")

    for frame in [metadata, splits, labels]:
        if "subject_id" in frame:
            frame["subject_id"] = frame["subject_id"].map(_normalise_id)
        if "study_id" in frame:
            frame["study_id"] = frame["study_id"].map(_normalise_id)
        if "dicom_id" in frame:
            frame["dicom_id"] = frame["dicom_id"].astype(str).str.strip()
    splits["split"] = splits["split"].map(_normalise_split)
    invalid_splits = sorted(set(splits["split"]) - {"train", "val", "test"})
    if invalid_splits:
        raise ValueError(f"Unexpected split values: {invalid_splits}")

    if metadata["dicom_id"].duplicated().any() or splits["dicom_id"].duplicated().any():
        raise ValueError(
            "Duplicate dicom_id found; inspect source files before planning"
        )
    if labels.duplicated(["subject_id", "study_id"]).any():
        raise ValueError(
            "Duplicate study label row found; inspect source files before planning"
        )
    official_subject_overlap = _overlap_counts(splits)
    splits, carveout_info = assign_validation_carveout(
        splits, config.val_carveout_fraction, config.val_carveout_seed
    )

    if {"subject_id", "study_id"}.issubset(metadata.columns):
        frame = splits.merge(
            metadata,
            on=["dicom_id", "subject_id", "study_id"],
            how="inner",
            validate="one_to_one",
        )
        if len(frame) != len(splits):
            raise ValueError(
                "Metadata identifiers do not match every official split row"
            )
    else:
        frame = splits.merge(
            metadata, on="dicom_id", how="inner", validate="one_to_one"
        )
    frame["view_position"] = frame["ViewPosition"].map(_normalise_view)
    candidate, selection_exclusions = select_input_images(
        frame, config.input_condition
    )
    selection_counts = Counter(row["reason"] for row in selection_exclusions)
    studies_with_frontal = int(
        candidate[["subject_id", "study_id"]].drop_duplicates().shape[0]
    )

    candidate = candidate.merge(
        labels[["subject_id", "study_id", *MIMIC_CXR_LABELS]],
        on=["subject_id", "study_id"],
        how="inner",
        validate="one_to_one",
    )
    after_label_join = len(candidate)
    binary_columns = []
    for label in MIMIC_CXR_LABELS:
        column = f"label_{_slug(label)}"
        candidate[column] = candidate[label].map(
            lambda value: _map_label(
                value, config.uncertainty_policy, config.missing_label_policy
            )
        )
        binary_columns.append(column)
    no_finding = f"label_{_slug('No Finding')}"
    support_devices = f"label_{_slug('Support Devices')}"
    pathology_columns = [
        column
        for column in binary_columns
        if column not in {no_finding, support_devices}
    ]
    consistent = ~(
        (candidate[no_finding] == 1) & (candidate[pathology_columns].sum(axis=1) > 0)
    )
    inconsistent_count = int((~consistent).sum())
    candidate = candidate.loc[consistent].copy()
    pre_report_split_counts = _split_counts(candidate)

    report_coverage: Dict[str, object] = {}
    if ignore_report_source:
        candidate["report_target_sections"] = "NOT_EVALUATED"
        candidate["report_target_source"] = "NOT_EVALUATED"
        candidate["comparison_sentence_count"] = -1
        candidate["lateral_view_sentence_count"] = -1
    else:
        candidate = _attach_report_sources(candidate, config)
        candidate = _apply_report_cleaning(candidate, config)
        if config.report_targets_file:
            targets, _ = load_precomputed_report_targets(
                Path(config.report_targets_file),
                str(config.report_targets_column),
                config.report_targets_sha256,
            )
            candidate, _ = apply_precomputed_report_targets(candidate, targets)
        has_source = candidate["report_source_text"].str.strip().str.len() > 0
        has_target = candidate["report_target"].str.len() > 0
        target_stats = _report_target_stats(candidate)
        for split in ["train", "val", "test"]:
            mask = candidate["split"] == split
            report_coverage[split] = {
                "candidates": int(mask.sum()),
                "with_report_source": int((mask & has_source).sum()),
                "with_nonempty_target": int((mask & has_target).sum()),
                **target_stats[split],
            }
        if config.require_report_target:
            candidate = candidate.loc[has_target].copy()

    candidate["relative_image_path"] = [
        _relative_image_path(row.subject_id, row.study_id, row.dicom_id)
        for row in candidate.itertuples()
    ]
    base_url = f"https://physionet.org/files/mimic-cxr-jpg/{config.dataset_version}"
    candidate["image_url"] = candidate["relative_image_path"].map(
        lambda path: f"{base_url}/{path}"
    )
    candidate["label_vector"] = candidate[binary_columns].astype(int).values.tolist()
    candidate["label_vector"] = candidate["label_vector"].map(json.dumps)
    candidate["label_names"] = candidate.apply(
        lambda row: "|".join(
            label
            for label, column in zip(MIMIC_CXR_LABELS, binary_columns)
            if row[column] == 1
        ),
        axis=1,
    )
    candidate.sort_values(["split", "subject_id", "study_id", "dicom_id"], inplace=True)

    plan_columns = [
        "subject_id",
        "study_id",
        "dicom_id",
        "split",
        "official_split",
        "split_source",
        "view_position",
        "study_image_count",
        "study_frontal_count",
        "study_lateral_count",
        "study_has_lateral",
        "relative_image_path",
        "image_url",
        "label_vector",
        "label_names",
        "report_target_sections",
        "report_target_source",
        "comparison_sentence_count",
        "lateral_view_sentence_count",
    ]
    candidate[plan_columns].to_csv(destination / "download_plan.csv", index=False)
    (destination / "selected_image_paths.txt").write_text(
        "\n".join(candidate["relative_image_path"]) + "\n"
    )
    (destination / "selected_image_urls.txt").write_text(
        "\n".join(candidate["image_url"]) + "\n"
    )

    report_paths = (
        []
        if ignore_report_source
        else [Path(config.annotations_json or config.reports_root or "")]
    )
    split_counts = _split_counts(candidate)
    all_primary_splits_present = all(
        split_counts[split]["images"] > 0 for split in ["train", "val", "test"]
    )
    if ignore_report_source:
        status = (
            "image_download_plan_only_report_source_ignored"
            if all_primary_splits_present
            else "blocked_empty_primary_split"
        )
        next_step = "Download selected_image_paths.txt (image-download planning only; report targets not evaluated). Rerun plan-download with reports_root once reports exist, then build the locked cohort."
    else:
        status = (
            "download_plan_ready_not_locked_cohort"
            if all_primary_splits_present
            else "blocked_missing_report_targets_for_primary_splits"
        )
        next_step = (
            "Download selected_image_urls.txt, then run the locked cohort builder for pixel hashing and final gate checks."
            if all_primary_splits_present
            else "Provide original MIMIC-CXR reports or a report export covering train, validation, and test before downloading images."
        )
    summary = {
        "status": status,
        "plan_valid_for_download": all_primary_splits_present,
        "plan_scope": (
            "image_download_only_report_source_ignored"
            if ignore_report_source
            else "cohort_candidates_with_report_targets"
        ),
        "report_source_ignored": bool(ignore_report_source),
        "input_condition": config.input_condition,
        "input_condition_role": INPUT_CONDITIONS[config.input_condition],
        "official_image_rows": int(len(splits)),
        "official_studies": int(
            splits[["subject_id", "study_id"]].drop_duplicates().shape[0]
        ),
        "selected_studies_before_labels": studies_with_frontal,
        "selection_exclusions": dict(sorted(selection_counts.items())),
        "candidates_with_official_labels": int(after_label_join),
        "inconsistent_no_finding_removed": inconsistent_count,
        "eligible_before_report_source_by_split": pre_report_split_counts,
        "report_target_coverage_by_split": report_coverage,
        "selected_images": int(len(candidate)),
        "selected_by_split": split_counts,
        "validation_carveout": carveout_info,
        "official_subject_overlap": official_subject_overlap,
        "final_subject_overlap": _overlap_counts(candidate),
        "source_checksums": {
            str(path.resolve()): sha256_file(path)
            for path in [metadata_path, split_path, labels_path, *report_paths]
            if path.is_file()
        },
        "next_step": next_step,
    }
    (destination / "download_plan_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    checksum_targets = sorted(path for path in destination.iterdir() if path.is_file())
    (destination / "checksums.sha256").write_text(
        "\n".join(
            f"{sha256_file(path)}  {path.name}"
            for path in checksum_targets
            if path.name != "checksums.sha256"
        )
        + "\n"
    )
    return summary


def audit_annotation_index(
    annotation_json: Path, output_path: Optional[Path] = None
) -> Dict[str, object]:
    """Inventory the legacy annotation export without treating it as an official cohort."""
    payload = json.loads(Path(annotation_json).read_text())
    rows = payload.get("annotations", payload) if isinstance(payload, dict) else payload
    images, studies, subjects, captions = set(), set(), set(), set()
    study_captions: Dict[Tuple[str, str], set] = defaultdict(set)
    study_images: Counter = Counter()
    for row in rows:
        image_id = str(row.get("image_id", ""))
        subject_id = _normalise_id(row.get("subject_id"), "p")
        study_id = _normalise_id(row.get("study_id"), "s")
        caption = str(row.get("caption", "")).strip()
        images.add(image_id)
        subjects.add(subject_id)
        studies.add((subject_id, study_id))
        captions.add(sha256_text(caption))
        study_captions[(subject_id, study_id)].add(sha256_text(caption))
        study_images[(subject_id, study_id)] += 1
    image_count_distribution = Counter(study_images.values())
    result = {
        "source": str(Path(annotation_json).resolve()),
        "source_sha256": sha256_file(Path(annotation_json)),
        "rows": len(rows),
        "unique_image_ids": len(images),
        "unique_subjects": len(subjects),
        "unique_studies": len(studies),
        "unique_caption_hashes": len(captions),
        "studies_with_multiple_caption_variants": sum(
            len(values) > 1 for values in study_captions.values()
        ),
        "images_per_study": {
            str(key): value for key, value in sorted(image_count_distribution.items())
        },
        "limitations": [
            "No official split field.",
            "No view-position metadata.",
            "No official ternary CheXpert labels.",
            "No image paths or pixels for exact/perceptual hashing.",
            "Captions are not established as verbatim original reports.",
        ],
        "experiment1_completion_gate_passed": False,
    }
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(json.dumps(result, indent=2))
    return result
