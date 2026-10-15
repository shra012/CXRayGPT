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
* Optional ``holdout_subject_ids_csv`` (default null): checksum-verified subjects
  removed from train and val (logged as ``holdout_subject_removed``); the official
  test split is never modified.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import multiprocessing
import os
import re
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image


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

# Objective statistics for dHash near-duplicate candidate pairs. The rule below is a
# PROPOSAL reported for information only; it is not applied to any decision.
NEAR_DUPLICATE_STAT_SIZE = 256
PROPOSED_NEAR_DUPLICATE_RULE = {
    "status": "proposed_not_applied",
    "statistic": "pixel_correlation_256 (Pearson r of stored images, grayscale, bilinear-resized to 256x256)",
    "confirmed_duplicate": "pixel_correlation_256 >= 0.98",
    "not_duplicate": "pixel_correlation_256 <= 0.90",
    "manual": "0.90 < pixel_correlation_256 < 0.98, or statistic unavailable",
    "confirmed_threshold": 0.98,
    "not_duplicate_threshold": 0.90,
}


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
    near_duplicate_hamming: int = 4
    max_near_duplicate_pairs: int = 10000
    near_duplicate_review_csv: Optional[str] = None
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
    ]:
        path_value = getattr(config, path_field)
        hash_value = getattr(config, hash_field)
        if path_value and not hash_value:
            raise ValueError(f"{hash_field} is required when {path_field} is set")
        if hash_value and not path_value:
            raise ValueError(f"{hash_field} is set but {path_field} is not")
        if hash_value and not _SHA256_RE.fullmatch(str(hash_value).strip().lower()):
            raise ValueError(f"{hash_field} must be a 64-character hex SHA-256")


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
                            ["report_source_text", "report_target_sections"]
                        ].to_dict("records")
                    ).items()
                )
            ),
        }
    return stats


def _report_exclusion_reason(row: Dict[str, object]) -> str:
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
        "holdout_subjects_not_in_candidates": len(subjects - set(subject)),
    }
    return frame.loc[~drop].copy(), exclusions, info


def apply_train_subset(
    frame: pd.DataFrame, pairs: set, split_lookup: Dict[Tuple[str, str], str]
) -> Tuple[pd.DataFrame, List[Dict[str, object]], Dict[str, object]]:
    """Restrict final-split train rows to the manifest's (subject_id, study_id) pairs.

    ``split_lookup`` maps every (subject_id, study_id) in the split table (after the
    carve-out) to its final split. A manifest pair that maps to val/test raises.
    """
    misplaced = Counter(
        split_lookup[pair] for pair in pairs if split_lookup.get(pair, "train") != "train"
    )
    if misplaced:
        raise ValueError(
            "train_subset_manifest contains studies whose final split is not train: "
            f"{dict(misplaced)}"
        )
    keys = list(zip(frame["subject_id"].astype(str), frame["study_id"].astype(str)))
    in_subset = pd.Series([key in pairs for key in keys], index=frame.index)
    is_train = frame["split"] == "train"
    drop = is_train & ~in_subset
    exclusions = [
        {**row, "reason": TRAIN_SUBSET_EXCLUSION_REASON}
        for row in frame.loc[
            drop, ["subject_id", "study_id", "dicom_id", "split"]
        ].to_dict("records")
    ]
    kept = frame.loc[~drop].copy()
    kept_train_pairs = set(
        zip(
            kept.loc[kept["split"] == "train", "subject_id"].astype(str),
            kept.loc[kept["split"] == "train", "study_id"].astype(str),
        )
    )
    train_subjects_kept = set(kept.loc[kept["split"] == "train", "subject_id"].astype(str))
    dropped_subjects = set(frame.loc[drop, "subject_id"].astype(str))
    info = {
        "train_candidate_studies_before": int(is_train.sum()),
        "train_candidate_patients_before": int(frame.loc[is_train, "subject_id"].nunique()),
        "train_rows_excluded": int(drop.sum()),
        "train_studies_kept": len(kept_train_pairs),
        "train_patients_kept": len(train_subjects_kept),
        "manifest_pairs_not_in_split_table": int(
            sum(pair not in split_lookup for pair in pairs)
        ),
        "manifest_pairs_not_among_selected_train_candidates": len(pairs - kept_train_pairs),
        "patients_split_by_subset": len(train_subjects_kept & dropped_subjects),
    }
    return kept, exclusions, info


def default_hash_workers() -> int:
    """CPU workers for image hashing: all cores but four, at most 16."""
    return max(1, min(16, (os.cpu_count() or 1) - 4))


def _hash_image_file(path: str) -> Tuple[str, str]:
    data = Path(path).read_bytes()
    with Image.open(io.BytesIO(data)) as image:
        dhash = f"{_dhash_image(image):016x}"
    return hashlib.sha256(data).hexdigest(), dhash


def _parallel_map(function, items: Sequence, workers: int, chunksize: int = 64) -> List:
    items = list(items)
    if workers <= 1 or len(items) < 4 * chunksize:
        return [function(item) for item in items]
    context = multiprocessing.get_context("fork" if os.name == "posix" else "spawn")
    with context.Pool(processes=workers) as pool:
        return pool.map(function, items, chunksize=chunksize)


def compute_image_hashes(
    paths: Sequence[str], workers: int = 1
) -> Tuple[List[str], List[str]]:
    """SHA-256 of the stored bytes and 64-bit dHash (hex) per file, in input order."""
    results = _parallel_map(_hash_image_file, paths, workers)
    return [item[0] for item in results], [item[1] for item in results]


def _load_stat_image(path: str) -> np.ndarray:
    with Image.open(path) as image:
        resized = image.convert("L").resize(
            (NEAR_DUPLICATE_STAT_SIZE, NEAR_DUPLICATE_STAT_SIZE), Image.BILINEAR
        )
    return np.asarray(resized, dtype=np.float64)


def _pair_image_statistics(paths: Tuple[str, str]) -> Dict[str, float]:
    left, right = (_load_stat_image(path) for path in paths)
    left_std, right_std = left.std(), right.std()
    if left_std == 0 or right_std == 0:
        correlation = math.nan
    else:
        correlation = float(np.corrcoef(left.ravel(), right.ravel())[0, 1])
    try:
        from skimage.metrics import structural_similarity

        ssim = float(structural_similarity(left, right, data_range=255.0))
    except ImportError:  # pragma: no cover - optional dependency
        ssim = math.nan
    return {
        "pixel_correlation_256": correlation,
        "ssim_256": ssim,
        "mean_abs_diff_256": float(np.abs(left - right).mean()),
    }


def proposed_near_duplicate_bucket(correlation: float) -> str:
    """Bucket under PROPOSED_NEAR_DUPLICATE_RULE (reported only, never applied)."""
    if correlation is None or not np.isfinite(correlation):
        return "manual"
    if correlation >= PROPOSED_NEAR_DUPLICATE_RULE["confirmed_threshold"]:
        return "confirmed_duplicate"
    if correlation <= PROPOSED_NEAR_DUPLICATE_RULE["not_duplicate_threshold"]:
        return "not_duplicate"
    return "manual"


def near_duplicate_pair_statistics(
    pairs: List[Dict[str, object]], frame: pd.DataFrame, workers: int = 1
) -> List[Dict[str, object]]:
    """Add objective, locally computed statistics to each candidate pair.

    Pixel statistics come from the stored files; metadata comparisons (subject,
    study, StudyDate, view, original dimensions) come from the manifest frame.
    Nothing leaves the machine.
    """
    if not pairs:
        return pairs
    columns = {
        "image_path": "image_path",
        "study_id": "study_id",
        "view_position": "view_position",
        "StudyDate": "study_date",
        "ledger_width_original": "width_original",
        "ledger_height_original": "height_original",
    }
    available = [column for column in columns if column in frame.columns]
    lookup = (
        frame[["dicom_id", *available]]
        .astype(str)
        .drop_duplicates("dicom_id")
        .set_index("dicom_id")
        .rename(columns=columns)
        .to_dict("index")
    )
    stats = _parallel_map(
        _pair_image_statistics,
        [
            (
                lookup[str(pair["left_dicom_id"])]["image_path"],
                lookup[str(pair["right_dicom_id"])]["image_path"],
            )
            for pair in pairs
        ],
        workers,
        chunksize=16,
    )
    enriched = []
    for pair, stat in zip(pairs, stats):
        left = lookup[str(pair["left_dicom_id"])]
        right = lookup[str(pair["right_dicom_id"])]
        row = dict(pair)
        row["left_study_id"] = left.get("study_id", "")
        row["right_study_id"] = right.get("study_id", "")
        row.update(stat)
        row["same_subject"] = str(pair["left_subject_id"]) == str(pair["right_subject_id"])
        row["same_study"] = row["same_subject"] and row["left_study_id"] == row["right_study_id"]
        row["left_view"] = left.get("view_position", "")
        row["right_view"] = right.get("view_position", "")
        row["same_view"] = row["left_view"] == row["right_view"]
        left_date = pd.to_datetime(
            str(left.get("study_date", "")).split(".")[0], format="%Y%m%d", errors="coerce"
        )
        right_date = pd.to_datetime(
            str(right.get("study_date", "")).split(".")[0], format="%Y%m%d", errors="coerce"
        )
        if pd.isna(left_date) or pd.isna(right_date):
            row["same_study_date"] = ""
            row["study_date_gap_days"] = ""
        else:
            row["same_study_date"] = bool(left_date == right_date)
            row["study_date_gap_days"] = int(abs((left_date - right_date).days))
        if "width_original" in left:
            row["same_original_dimensions"] = (
                left.get("width_original") == right.get("width_original")
                and left.get("height_original") == right.get("height_original")
                and bool(left.get("width_original"))
            )
        row["proposed_rule_bucket"] = proposed_near_duplicate_bucket(
            stat["pixel_correlation_256"]
        )
        enriched.append(row)
    return enriched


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


class _BKTree:
    def __init__(self):
        self.root = None

    @staticmethod
    def distance(left: int, right: int) -> int:
        return (left ^ right).bit_count()

    def add(self, value: int, row_index: int) -> None:
        node = (value, row_index, {})
        if self.root is None:
            self.root = node
            return
        current = self.root
        while True:
            distance = self.distance(value, current[0])
            child = current[2].get(distance)
            if child is None:
                current[2][distance] = node
                return
            current = child

    def query(self, value: int, radius: int) -> Iterable[Tuple[int, int]]:
        if self.root is None:
            return []
        pending = [self.root]
        matches = []
        while pending:
            current = pending.pop()
            distance = self.distance(value, current[0])
            if distance <= radius:
                matches.append((distance, current[1]))
            lower, upper = distance - radius, distance + radius
            pending.extend(
                child for edge, child in current[2].items() if lower <= edge <= upper
            )
        return matches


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
        "subject_holdout": "Subject holdout removed from train/val",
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
    near = [
        audit.get("near_image_pairs_found_within_split", 0),
        audit.get("near_image_pairs_found_cross_split", 0),
        audit.get("pending_near_image_pairs_cross_split", 0),
    ]
    axes[1, 0].bar(
        ["within split", "cross split", "cross split\npending"],
        near,
        color=["#7aa6c2", "#d9534f", "#f0ad4e"],
    )
    axes[1, 0].set_title(
        f"dHash near-duplicate candidate pairs (Hamming <= {audit.get('near_duplicate_hamming', '')})"
    )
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
            "near_duplicate_hash": "dHash of the stored (possibly resized) file",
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

    frame, selection_exclusions = select_input_images(frame, config.input_condition)
    exclusions.extend(selection_exclusions)
    stage("input_condition_selection", frame)

    holdout_result = None
    if holdout_subjects is not None:
        frame, holdout_exclusions, holdout_result = apply_subject_holdout(
            frame, holdout_subjects
        )
        exclusions.extend(holdout_exclusions)
        stage("subject_holdout", frame)
    train_subset_result = None
    if train_subset_pairs is not None:
        frame, subset_exclusions, train_subset_result = apply_train_subset(
            frame, train_subset_pairs, split_lookup
        )
        exclusions.extend(subset_exclusions)
        stage("prespecified_train_subset", frame)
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
            stored_hashes, dhashes = compute_image_hashes(
                frame["image_path"].tolist(), workers
            )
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
            stored_hashes, dhashes = compute_image_hashes(
                frame["image_path"].tolist(), workers
            )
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

    near_found = Counter()
    if config.compute_image_hashes:
        dhash_values = [int(value, 16) for value in frame["image_dhash"]]
        sha_values = frame["image_sha256"].tolist()
        dicom_values = frame["dicom_id"].astype(str).tolist()
        subject_values = frame["subject_id"].astype(str).tolist()
        split_values = frame["split"].tolist()
        tree = _BKTree()
        for index, value in enumerate(dhash_values):
            for distance, other in tree.query(value, config.near_duplicate_hamming):
                if sha_values[index] == sha_values[other]:
                    continue
                cross = split_values[other] != split_values[index]
                kind = "cross_split" if cross else "within_split"
                near_found["total"] += 1
                near_found[kind] += 1
                # Separate caps so cross-split pairs are never crowded out.
                if near_found[kind] > config.max_near_duplicate_pairs:
                    continue
                near_pairs.append(
                    {
                        "left_dicom_id": dicom_values[other],
                        "right_dicom_id": dicom_values[index],
                        "left_subject_id": subject_values[other],
                        "right_subject_id": subject_values[index],
                        "left_split": split_values[other],
                        "right_split": split_values[index],
                        "hamming_distance": distance,
                        "cross_split": cross,
                    }
                )
            tree.add(value, index)
        near_pairs.sort(
            key=lambda pair: (
                not pair["cross_split"],
                pair["hamming_distance"],
                pair["left_dicom_id"],
                pair["right_dicom_id"],
            )
        )
        mark("near_duplicate_search")
        near_pairs = near_duplicate_pair_statistics(near_pairs, frame, workers)
        mark("near_duplicate_pair_statistics")
    else:
        frame["image_dhash"] = "NOT_COMPUTED"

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
    for pair in near_pairs:
        key = tuple(sorted((str(pair["left_dicom_id"]), str(pair["right_dicom_id"]))))
        decision = review_map.get(key, "pending")
        pair["decision"] = decision
        if decision == "confirmed_duplicate":
            if pair["cross_split"]:
                confirmed_drop_ids.update(
                    [pair["left_dicom_id"], pair["right_dicom_id"]]
                )
            else:
                confirmed_drop_ids.add(
                    max(str(pair["left_dicom_id"]), str(pair["right_dicom_id"]))
                )
    if confirmed_drop_ids:
        victims = frame[frame["dicom_id"].astype(str).isin(confirmed_drop_ids)]
        for row in victims[["subject_id", "study_id", "dicom_id"]].to_dict("records"):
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
    near_buckets = Counter(
        (
            "cross_split" if pair["cross_split"] else "within_split",
            pair.get("proposed_rule_bucket", "manual"),
        )
        for pair in near_pairs
    )
    def _quantiles(values: List[float]) -> Dict[str, float]:
        values = [value for value in values if value is not None and np.isfinite(value)]
        if not values:
            return {}
        quantiles = np.quantile(values, [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
        return {
            name: round(float(value), 4)
            for name, value in zip(["min", "p05", "p25", "median", "p75", "p95", "max"], quantiles)
        }
    near_pair_statistics = {}
    for kind, flag in [("cross_split", True), ("within_split", False)]:
        subset_pairs = [pair for pair in near_pairs if bool(pair["cross_split"]) == flag]
        near_pair_statistics[kind] = {
            "pairs": len(subset_pairs),
            "hamming_distance": dict(
                sorted(Counter(int(pair["hamming_distance"]) for pair in subset_pairs).items())
            ),
            "pixel_correlation_256": _quantiles(
                [pair.get("pixel_correlation_256", math.nan) for pair in subset_pairs]
            ),
            "ssim_256": _quantiles([pair.get("ssim_256", math.nan) for pair in subset_pairs]),
            "same_subject": sum(bool(pair.get("same_subject")) for pair in subset_pairs),
            "same_study": sum(bool(pair.get("same_study")) for pair in subset_pairs),
            "same_study_date": sum(pair.get("same_study_date") is True for pair in subset_pairs),
            "same_view": sum(bool(pair.get("same_view")) for pair in subset_pairs),
            "proposed_rule_buckets": {
                bucket: near_buckets.get((kind, bucket), 0)
                for bucket in ["confirmed_duplicate", "not_duplicate", "manual"]
            },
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
        ]
        if str(path) not in {"", "."} and path.is_file()
    }
    zero_patient_overlap = all(item["count"] == 0 for item in subject_overlap.values())
    zero_source_patient_overlap = all(
        item["count"] == 0 for item in source_subject_overlap.values()
    )
    near_cross_truncated = near_found["cross_split"] > config.max_near_duplicate_pairs
    near_within_truncated = near_found["within_split"] > config.max_near_duplicate_pairs
    near_output_truncated = near_cross_truncated or near_within_truncated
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
        "cross_split_near_duplicates_cleared": pending_near_cross_split == 0
        and not near_cross_truncated,
        "all_primary_splits_nonempty": all(
            included_by_split[split]["images"] > 0 for split in ["train", "val", "test"]
        ),
    }
    if train_subset_result is not None:
        gate_checks["train_subset_manifest_fully_matched"] = (
            train_subset_result["manifest_pairs_not_among_selected_train_candidates"] == 0
        )
    if holdout_result is not None:
        holdout_set = holdout_subjects or set()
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
            "near_image_pairs": len(near_pairs),
            "near_image_pairs_cross_split": near_cross_split,
            "pending_near_image_pairs_cross_split": pending_near_cross_split,
            "confirmed_near_image_pairs": sum(
                row.get("decision") == "confirmed_duplicate" for row in near_pairs
            ),
            "near_pair_output_truncated": near_output_truncated,
            "near_pair_cross_split_truncated": near_cross_truncated,
            "near_image_pairs_found_total": int(near_found["total"]),
            "near_image_pairs_found_cross_split": int(near_found["cross_split"]),
            "near_image_pairs_found_within_split": int(near_found["within_split"]),
            "near_duplicate_hamming": int(config.near_duplicate_hamming),
            "near_pair_statistics": near_pair_statistics,
            "proposed_near_duplicate_rule": PROPOSED_NEAR_DUPLICATE_RULE,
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
    (output_dir / "near_duplicate_rule_proposal.json").write_text(
        json.dumps(
            {
                **PROPOSED_NEAR_DUPLICATE_RULE,
                "bucket_counts": {
                    kind: near_pair_statistics[kind]["proposed_rule_buckets"]
                    for kind in near_pair_statistics
                },
                "note": "Not applied. Decisions are taken only from near_duplicate_review_csv.",
            },
            indent=2,
        )
    )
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
                "exclusion_reason": HOLDOUT_EXCLUSION_REASON,
            }
            if holdout_info is not None
            else {"csv": None, "rule": "No subject holdout."}
        ),
        "near_duplicate_policy": "dHash (64-bit, stored file) pairs with Hamming distance <= near_duplicate_hamming and different image_sha256 enter near_duplicate_review.csv with objective pixel statistics. Decisions come only from near_duplicate_review_csv; unresolved cross-split pairs fail the gate. Cross-split and within-split pairs are capped separately at max_near_duplicate_pairs.",
        "pipeline_order": [
            "split table + validation carve-out",
            "metadata join and identifier checks",
            "input-condition image selection",
            "subject holdout (optional)",
            "prespecified train subset (optional)",
            "official labels and No Finding consistency",
            "report target extraction and sentence removal",
            "image file / ledger / stored-hash checks",
            "exact image-hash duplicates",
            "dHash near-duplicate review decisions",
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
        "report_target": "Current-study FINDINGS/IMPRESSION after removal of comparison- and lateral-view-dependent sentences.",
        "removed_comparison_sentences": "JSON list of sentences removed with reason 'comparison'.",
        "removed_lateral_view_sentences": "JSON list of sentences removed with reason 'lateral_view'.",
        "image_sha256": "Exact-duplicate key: ledger sha256_original when image_hash_ledger is set, else SHA-256 of the stored file.",
        "image_sha256_source": "'ledger_sha256_original', 'stored_file', or 'NOT_COMPUTED'.",
        "image_sha256_stored": "SHA-256 of the stored (possibly resized) file.",
        "ledger_*": "Values copied from the download ledger (blank without a ledger).",
        "image_dhash": "64-bit perceptual difference hash of the stored file used to create the manual near-duplicate review queue.",
        "near_duplicate_review.csv:pixel_correlation_256": "Pearson r between the two stored images, grayscale, bilinear-resized to 256x256.",
        "near_duplicate_review.csv:ssim_256": "skimage structural_similarity on the same 256x256 arrays (data_range 255).",
        "near_duplicate_review.csv:mean_abs_diff_256": "Mean absolute grey-level difference (0-255) on the same arrays.",
        "near_duplicate_review.csv:same_subject/same_study/same_view/same_study_date/study_date_gap_days/same_original_dimensions": "Metadata comparisons of the two images (StudyDate from the official metadata table; dimensions from the download ledger).",
        "near_duplicate_review.csv:proposed_rule_bucket": "Bucket under PROPOSED_NEAR_DUPLICATE_RULE; informational only, never applied. 'decision' stays 'pending' until a reviewed CSV is supplied.",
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
