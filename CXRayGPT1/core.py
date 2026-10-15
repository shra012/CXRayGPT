"""Core project logic for runtime loading, data prep, training, and inference."""

import importlib
import os
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import nltk
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from nltk.translate.meteor_score import meteor_score
from PIL import Image, ImageFile
from rouge_score import rouge_scorer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ImageFile.LOAD_TRUNCATED_IMAGES = True

CLASSES = ["COVID-19", "Normal", "Pneumonia"]

MIMIC14_CLASSES = [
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

_MIMIC14_KEYWORDS: Dict[str, List[str]] = {
    "Atelectasis":               [r"atelectas"],
    "Cardiomegaly":              [r"cardiomegal", r"enlarged\s+heart", r"cardiac\s+enlargement"],
    "Consolidation":             [r"consolidat"],
    "Edema":                     [r"\bedema\b", r"pulmonary\s+edema", r"interstitial\s+edema"],
    "Enlarged Cardiomediastinum":[r"widened\s+mediastin", r"mediastinal\s+widen", r"mediastinal\s+enlarg"],
    "Fracture":                  [r"\bfracture"],
    "Lung Lesion":               [r"lung\s+lesion", r"pulmonary\s+(nodule|mass|lesion)", r"\bnodule\b", r"\bmass\b"],
    "Lung Opacity":              [r"opacit", r"infiltrat", r"\bhaziness\b"],
    "No Finding":                [r"no\s+acute\s+cardiopulmonary", r"no\s+acute\s+intrathoracic", r"lungs\s+are\s+clear", r"unremarkable"],
    "Pleural Effusion":          [r"pleural\s+effusion"],
    "Pleural Other":             [r"pleural\s+thickening", r"pleural\s+disease", r"pleural\s+abnormalit"],
    "Pneumonia":                 [r"\bpneumonia\b"],
    "Pneumothorax":              [r"\bpneumothorax\b"],
    "Support Devices":           [r"\bpacemaker\b", r"\bcatheter\b", r"\bclips?\b", r"\bdevice\b", r"\btube\b", r"\bline\b"],
}

_NEGATION_RE = re.compile(
    r"\b(no|without|absent|negative\s+for|no\s+evidence\s+of|no\s+signs?\s+of|not\s+present|not\s+seen|resolv|clear(?:ed)?)\b",
    re.IGNORECASE,
)
LABEL_MAP = {
    "COVID-19": "COVID-19",
    "COVID-19, ARDS": "COVID-19",
    "Pneumonia/Viral/COVID-19": "COVID-19",
    "Normal": "Normal",
    "No Finding": "Normal",
    "Pneumonia": "Pneumonia",
    "Pneumonia/Bacterial": "Pneumonia",
    "Pneumonia/Viral": "Pneumonia",
}

# Imports must not mutate the environment or require network access.
# ``compute_text_metrics`` already returns NaN when optional METEOR resources
# are unavailable; install the NLTK corpora explicitly in a locked environment
# when METEOR is a prespecified endpoint.

BLEU_SMOOTHING = SmoothingFunction().method1
ROUGE = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

try:
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    PEFT_AVAILABLE = True
    PEFT_IMPORT_ERROR = None
except Exception as exc:
    LoraConfig = None
    get_peft_model = None
    prepare_model_for_kbit_training = None
    PEFT_AVAILABLE = False
    PEFT_IMPORT_ERROR = repr(exc)


@dataclass(frozen=True)
class ProjectPaths:
    project_root: Path
    xraygpt_root: Path
    covid_data_root: Path
    output_root: Path
    default_cfg_path: Path


@dataclass
class BatchSpec:
    image: torch.Tensor
    label_vector: torch.Tensor
    has_labels: torch.Tensor
    has_summary: torch.Tensor
    summary_text: List[str]
    label_names: List[List[str]]
    image_path: List[str]
    reference_text: List[str]
    dataset_name: List[str]


class NotebookArgs:
    def __init__(self, cfg_path: Path, gpu_id: int = 0):
        self.cfg_path = str(cfg_path)
        self.gpu_id = gpu_id
        self.options = None


def seed_everything(seed: int = 42) -> int:
    torch.set_float32_matmul_precision("high")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return seed


def create_project_paths(project_root: Optional[Path] = None) -> ProjectPaths:
    root = Path(project_root or Path.cwd()).resolve()
    output_root = root / "notebook_outputs"
    output_root.mkdir(exist_ok=True)
    xraygpt_root = root / "XRayGPT"
    return ProjectPaths(
        project_root=root,
        xraygpt_root=xraygpt_root,
        covid_data_root=root / "EVA-X" / "covid-dataset",
        output_root=output_root,
        default_cfg_path=xraygpt_root / "eval_configs" / "xraygpt_eval.yaml",
    )


def describe_environment(paths: ProjectPaths) -> Dict[str, object]:
    return {
        "project_root": str(paths.project_root),
        "default_device": "cuda:0" if torch.cuda.is_available() else "cpu",
        "peft_available": PEFT_AVAILABLE,
        "peft_import_error": PEFT_IMPORT_ERROR,
    }


def tokenize_text(text: str) -> List[str]:
    return re.findall(r"\b\w+\b", str(text).lower())


def safe_float(value, default=np.nan):
    try:
        return float(value)
    except Exception:
        return default


def compute_text_metrics(prediction: str, reference: str) -> Dict[str, float]:
    pred_tokens = tokenize_text(prediction)
    ref_tokens = tokenize_text(reference)
    if not pred_tokens or not ref_tokens:
        return {"BLEU": np.nan, "ROUGE-L": np.nan, "METEOR": np.nan}
    bleu = sentence_bleu([ref_tokens], pred_tokens, smoothing_function=BLEU_SMOOTHING)
    rouge_l = ROUGE.score(reference, prediction)["rougeL"].fmeasure
    try:
        meteor = meteor_score([ref_tokens], pred_tokens)
    except LookupError:
        meteor = np.nan
    return {"BLEU": bleu, "ROUGE-L": rouge_l, "METEOR": meteor}


def compute_hallucination_score(
    class_probs: np.ndarray,
    explanation_text: str,
    predicted_classes: Optional[List[str]] = None,
    max_tokens: int = 512,
    weights: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Composite hallucination score ∈ [0,1]. Higher = more likely hallucinating.

    Components:
      class_entropy      — mean binary entropy over sigmoid probs (uncertain prediction)
      reasoning_entropy  — normalised word-distribution entropy of explanation text
      class_meaning_gap  — fraction of predicted-class clinical keywords absent from explanation
      token_penalty      — log-normalised length (longer text = more likely fabrication)
      repetition_score   — 1 - (distinct bigrams / total bigrams) within response
    """
    from collections import Counter

    eps = 1e-9
    w = weights or {
        "class_entropy": 0.25,
        "reasoning_entropy": 0.15,
        "class_meaning_gap": 0.30,
        "token_penalty": 0.15,
        "repetition": 0.15,
    }

    # ── 1. Class entropy ────────────────────────────────────────────────────
    p = np.clip(np.asarray(class_probs, dtype=float), eps, 1 - eps)
    binary_entropy = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    class_entropy = float(np.mean(binary_entropy))          # 0=certain, 1=max uncertain
    class_perplexity = float(2 ** class_entropy)            # 1 → 2 for binary case

    # ── 2. Reasoning entropy (word-distribution over explanation) ───────────
    tokens = tokenize_text(explanation_text)
    token_count = len(tokens)
    if tokens:
        freq = Counter(tokens)
        total = sum(freq.values())
        probs_w = np.array([v / total for v in freq.values()], dtype=float)
        raw_entropy = float(-np.sum(probs_w * np.log2(probs_w + eps)))
        max_entropy = np.log2(len(freq) + eps)
        reasoning_entropy = raw_entropy / max_entropy if max_entropy > 0 else 0.0
    else:
        reasoning_entropy = 0.0

    # ── 3. Class-meaning gap ────────────────────────────────────────────────
    # For each predicted class, check how many of its clinical keywords appear
    # in the explanation. Missing keywords = model didn't ground its "why".
    if predicted_classes:
        keyword_hits, keyword_total = 0, 0
        lower_text = explanation_text.lower()
        for cls in predicted_classes:
            patterns = _MIMIC14_KEYWORDS.get(cls, [])
            for pat in patterns:
                keyword_total += 1
                if re.search(pat, lower_text, re.IGNORECASE):
                    keyword_hits += 1
        class_meaning_gap = 1.0 - (keyword_hits / keyword_total if keyword_total else 0.0)
    else:
        class_meaning_gap = np.nan

    # ── 4. Token-count penalty ──────────────────────────────────────────────
    token_penalty = float(np.log1p(token_count) / np.log1p(max_tokens))
    token_penalty = min(token_penalty, 1.0)

    # ── 5. Bigram repetition ────────────────────────────────────────────────
    bigrams = list(zip(tokens, tokens[1:]))
    if bigrams:
        repetition_score = 1.0 - len(set(bigrams)) / len(bigrams)
    else:
        repetition_score = 0.0

    # ── 6. Weighted composite ───────────────────────────────────────────────
    cmg = class_meaning_gap if not np.isnan(class_meaning_gap) else 0.5
    hallucination_score = (
        w["class_entropy"]      * class_entropy
        + w["reasoning_entropy"]  * reasoning_entropy
        + w["class_meaning_gap"]  * cmg
        + w["token_penalty"]      * token_penalty
        + w["repetition"]         * repetition_score
    )

    return {
        "hallucination_score":   round(hallucination_score, 4),
        "class_entropy":         round(class_entropy, 4),
        "class_perplexity":      round(class_perplexity, 4),
        "reasoning_entropy":     round(reasoning_entropy, 4),
        "class_meaning_gap":     round(float(class_meaning_gap), 4) if not np.isnan(class_meaning_gap) else np.nan,
        "token_penalty":         round(token_penalty, 4),
        "token_count":           token_count,
        "repetition_score":      round(repetition_score, 4),
    }


def build_reference_text(row: pd.Series) -> str:
    for col in ["clinical_notes", "other_notes", "finding"]:
        value = str(row.get(col, "")).strip()
        if value and value.lower() != "nan":
            return value
    return "No reference text available."


def one_hot(index: int, n_classes: int) -> List[float]:
    vec = [0.0] * n_classes
    if index is not None and 0 <= index < n_classes:
        vec[index] = 1.0
    return vec


def _prepare_xraygpt_imports(paths: ProjectPaths):
    if str(paths.xraygpt_root.resolve()) not in sys.path:
        sys.path.insert(0, str(paths.xraygpt_root.resolve()))
    from xraygpt.common.registry import registry
    import xraygpt.models as xraygpt_models
    import xraygpt.models.mini_gpt4 as mini_gpt4

    registry.mapping["model_name_mapping"].pop("mini_gpt4", None)
    importlib.reload(mini_gpt4)
    importlib.reload(xraygpt_models)
    importlib.import_module("xraygpt.datasets.builders")
    importlib.import_module("xraygpt.models")
    importlib.import_module("xraygpt.processors")
    importlib.import_module("xraygpt.runners")
    importlib.import_module("xraygpt.tasks")


def load_xraygpt_runtime(
    paths: ProjectPaths,
    cfg_path: Optional[Path] = None,
    gpu_id: int = 0,
    llama_model_override: Optional[str] = None,
    ckpt_override: Optional[str] = None,
    low_resource: Optional[bool] = None,
):
    _prepare_xraygpt_imports(paths)
    os.environ.setdefault("BNB_CUDA_VERSION", "117")

    from omegaconf import OmegaConf
    from xraygpt.common.config import Config
    from xraygpt.common.registry import registry
    from xraygpt.conversation.conversation import CONV_VISION, Chat

    args = NotebookArgs(cfg_path=cfg_path or paths.default_cfg_path, gpu_id=gpu_id)
    cfg = Config(args)
    if llama_model_override:
        OmegaConf.update(cfg.config, "model.llama_model", str(llama_model_override), merge=False)
    if ckpt_override:
        OmegaConf.update(cfg.config, "model.ckpt", str(ckpt_override), merge=False)
    if low_resource is not None:
        OmegaConf.update(cfg.config, "model.low_resource", bool(low_resource), merge=False)

    model_cfg = cfg.model_cfg
    model_cfg.device_8bit = gpu_id
    model_cls = registry.get_model_class(model_cfg.arch)
    device = f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"
    model = model_cls.from_config(model_cfg)
    if not getattr(model_cfg, "low_resource", False) and torch.cuda.is_available():
        model = model.to(device)

    if hasattr(model, "llama_model"):
        device = str(next(model.llama_model.parameters()).device)
    else:
        device = str(next(model.parameters()).device)

    vis_processor_cfg = cfg.datasets_cfg.openi.vis_processor.train
    vis_processor = registry.get_processor_class(vis_processor_cfg.name).from_config(vis_processor_cfg)
    chat = Chat(model, vis_processor, device=device)
    return {
        "cfg": cfg,
        "model": model,
        "chat": chat,
        "vis_processor": vis_processor,
        "device": device,
        "low_resource": bool(getattr(model_cfg, "low_resource", False)),
        "CONV_VISION": CONV_VISION,
        "paths": paths,
    }


def build_current_3class_manifest(
    paths: ProjectPaths,
    seed: int = 42,
    test_size: float = 0.15,
    val_size_within_train: float = 0.15 / 0.85,
) -> pd.DataFrame:
    meta = pd.read_csv(paths.covid_data_root / "metadata.csv", low_memory=False)
    meta = meta[meta["modality"].str.upper().str.contains("X-RAY", na=False)]
    meta = meta[meta["view"].str.strip().str.upper().isin(["PA", "AP", "FRONTAL"])].copy()
    meta["label_name"] = meta["finding"].map(LABEL_MAP)
    meta = meta[meta["label_name"].notna()].copy()
    meta["image_path"] = meta["filename"].apply(lambda f: str((paths.covid_data_root / "images" / f).resolve()))
    meta = meta[meta["image_path"].apply(os.path.exists)].copy()
    if meta.empty:
        raise ValueError("No valid benchmark images found in the current 3-class dataset.")

    cls2idx = {name: i for i, name in enumerate(CLASSES)}
    meta["label_index"] = meta["label_name"].map(cls2idx)
    meta["summary_text"] = meta.apply(build_reference_text, axis=1)
    meta["label_vector"] = meta["label_index"].apply(lambda i: one_hot(i, len(CLASSES)))

    manifest = pd.DataFrame(
        {
            "image_path": meta["image_path"],
            "summary_text": meta["summary_text"],
            "label_vector": meta["label_vector"],
            "label_names": meta["label_name"].apply(lambda x: [x]),
            "split": "unsplit",
            "dataset_name": "covid_xray_3class",
            "has_summary": True,
            "has_labels": True,
            "reference_text": meta["summary_text"],
            "label_index": meta["label_index"],
            "finding_text": meta["finding"].astype(str),
        }
    ).reset_index(drop=True)

    all_idx = np.arange(len(manifest))
    train_val_idx, test_idx = train_test_split(
        all_idx,
        test_size=test_size,
        random_state=seed,
        stratify=manifest["label_index"],
    )
    _, val_idx = train_test_split(
        train_val_idx,
        test_size=val_size_within_train,
        random_state=seed,
        stratify=manifest.iloc[train_val_idx]["label_index"],
    )
    manifest.loc[:, "split"] = "train"
    manifest.loc[test_idx, "split"] = "test"
    manifest.loc[val_idx, "split"] = "val"
    return manifest


def build_external_multitask_manifest(
    csv_path: Path,
    image_root: Path,
    label_columns: List[str],
    summary_column: Optional[str] = None,
    split_column: Optional[str] = None,
    image_column: str = "image_path",
    dataset_name: str = "external_radiology",
) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    records = []
    for row in df.to_dict("records"):
        image_path = Path(image_root) / str(row[image_column])
        label_vector = [safe_float(row.get(col, 0.0), 0.0) for col in label_columns]
        label_names = [name for name, value in zip(label_columns, label_vector) if value > 0]
        summary_text = str(row.get(summary_column, "")).strip() if summary_column else ""
        records.append(
            {
                "image_path": str(image_path.resolve()),
                "summary_text": summary_text,
                "label_vector": label_vector,
                "label_names": label_names,
                "split": str(row.get(split_column, "train")) if split_column else "train",
                "dataset_name": dataset_name,
                "has_summary": bool(summary_text),
                "has_labels": True,
                "reference_text": summary_text,
            }
        )
    manifest = pd.DataFrame(records)
    return manifest[manifest["image_path"].apply(os.path.exists)].reset_index(drop=True)


def parse_prompt_only_label(output_text: str, classes: List[str] = CLASSES) -> Optional[int]:
    text = str(output_text).strip().lower()
    if re.search(r"\b(covid-19|covid|coronavirus)\b", text):
        return classes.index("COVID-19")
    if re.search(r"\bpneumonia\b", text):
        return classes.index("Pneumonia")
    if re.search(r"\b(normal|no finding|no abnormality|clear lungs|clear lung)\b", text):
        return classes.index("Normal")
    return None


def sample_balanced_manifest(manifest_df: pd.DataFrame, n_per_class: int = 10, random_state: int = 42) -> pd.DataFrame:
    sampled_parts = []
    for class_name in CLASSES:
        class_df = manifest_df[manifest_df["label_names"].str[0] == class_name].reset_index(drop=True)
        if len(class_df) < n_per_class:
            raise ValueError(f"Class {class_name!r} has only {len(class_df)} samples; need {n_per_class}.")
        sampled_parts.append(class_df.sample(n=n_per_class, random_state=random_state))
    return pd.concat(sampled_parts, ignore_index=True).sample(frac=1.0, random_state=random_state).reset_index(drop=True)


XRAYGPT_MULTI_STEP_SEQUENCE = [
    ("detailed_description", "Describe the given chest x-ray image in detail."),
    ("findings_impression", "Take a look at this chest x-ray and describe the findings and impression."),
    ("normal_vs_abnormal", "Is the overall impression provided by this chest x-ray image normal or abnormal? Answer based on the observed findings."),
    ("infection_check", "Are there any indications of infection or inflammation in this chest x-ray image, and if so, what is the likely cause?"),
    ("overall_impression", "Based on the findings in this chest x-ray image, what is the overall impression?"),
]


def make_forced_three_class_prompt(classes: List[str] = CLASSES) -> str:
    options = ", ".join(classes)
    return (
        "Using only your prior answers for this same chest x-ray, choose exactly one final benchmark label. "
        f"Allowed labels: {options}. Reply with only one exact label and no extra words."
    )


def make_forced_multilabel_prompt(classes: List[str] = MIMIC14_CLASSES) -> str:
    options = ", ".join(classes)
    return (
        "Based only on your prior answers for this chest x-ray, list ALL conditions present. "
        f"Choose from: {options}. "
        "Reply with only the condition names separated by commas. If none, reply 'No Finding'."
    )


def parse_multilabel_from_text(text: str, classes: List[str] = MIMIC14_CLASSES) -> List[int]:
    """Return binary vector indicating which classes appear in model output text."""
    lower = str(text).lower()
    result = []
    for cls in classes:
        pattern = re.compile(re.escape(cls.lower()))
        result.append(1 if pattern.search(lower) else 0)
    if sum(result) == 0 and re.search(r"\bno\s+finding\b", lower):
        idx = classes.index("No Finding") if "No Finding" in classes else -1
        if idx >= 0:
            result[idx] = 1
    return result


def run_multistep_multilabel_benchmark(
    runtime,
    manifest_df: pd.DataFrame,
    classes: List[str] = MIMIC14_CLASSES,
    max_new_tokens: int = 128,
    temperature: float = 0.2,
    carry_context: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Multilabel version of the multistep prompt benchmark for MIMIC-14 classes."""
    chat = runtime["chat"]
    conv_template = runtime["CONV_VISION"]

    rows = []
    for sample in manifest_df.to_dict("records"):
        img = Image.open(sample["image_path"]).convert("RGB")
        shared_state = conv_template.copy() if carry_context else None
        shared_img_list = []
        if carry_context:
            chat.upload_img(img, shared_state, shared_img_list)

        step_answers = {}
        for step_name, question in XRAYGPT_MULTI_STEP_SEQUENCE + [("final_label", make_forced_multilabel_prompt(classes))]:
            chat_state = shared_state if carry_context else conv_template.copy()
            img_list = shared_img_list if carry_context else []
            if not carry_context:
                chat.upload_img(img, chat_state, img_list)
            chat.ask(question, chat_state)
            try:
                answer_text = chat.answer(
                    conv=chat_state,
                    img_list=img_list,
                    num_beams=1,
                    temperature=temperature,
                    max_new_tokens=max_new_tokens,
                )[0]
            except Exception as exc:
                answer_text = f"ERROR: {exc}"
            step_answers[step_name] = answer_text

        final_answer = step_answers.get("final_label", "")
        pred_vector = parse_multilabel_from_text(final_answer, classes)
        true_vector = list(sample.get("label_vector", [0] * len(classes)))
        summary_answer = step_answers.get("findings_impression") or step_answers.get("overall_impression") or final_answer
        text_metrics = compute_text_metrics(summary_answer, str(sample.get("reference_text", "")))
        predicted_labels = [classes[i] for i, v in enumerate(pred_vector) if v]
        # pred_vector treated as uniform probs for entropy when no sigmoid scores available
        pseudo_probs = np.array([0.9 if v else 0.1 for v in pred_vector], dtype=float)
        hal_metrics = compute_hallucination_score(
            class_probs=pseudo_probs,
            explanation_text=summary_answer,
            predicted_classes=predicted_labels,
        )

        rows.append({
            "image_path": sample["image_path"],
            "ground_truth_labels": sample.get("label_names", []),
            "true_vector": true_vector,
            "pred_vector": pred_vector,
            "predicted_labels": predicted_labels,
            "summary_response": summary_answer,
            "final_response": final_answer,
            **text_metrics,
            **hal_metrics,
        })

    result_df = pd.DataFrame(rows)
    y_true = np.array([r["true_vector"] for r in result_df.to_dict("records")])
    y_pred = np.array([r["pred_vector"] for r in result_df.to_dict("records")])

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    try:
        macro_auc = roc_auc_score(y_true, y_pred, average="macro")
    except Exception:
        macro_auc = np.nan

    hal_cols = ["hallucination_score", "class_entropy", "class_perplexity",
                "reasoning_entropy", "class_meaning_gap", "token_penalty", "repetition_score"]
    hal_agg = {col: result_df[col].mean() for col in hal_cols if col in result_df.columns}

    metrics = {
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "macro_auc": macro_auc,
        "BLEU": result_df["BLEU"].mean(),
        "ROUGE-L": result_df["ROUGE-L"].mean(),
        "METEOR": result_df["METEOR"].mean(),
        **hal_agg,
    }
    return result_df, metrics


def build_dataset_follow_up_answer(sample: Dict[str, object], question: str) -> str:
    q = str(question).lower()
    answers = []
    age = sample.get("age")
    sex = sample.get("sex")
    finding = sample.get("finding")
    if pd.notna(age):
        answers.append(f"age: {int(age) if float(age).is_integer() else age}")
    if pd.notna(sex):
        answers.append(f"sex: {sex}")
    if pd.notna(finding):
        answers.append(f"dataset finding label: {finding}")
    if "pcr" in q or "test" in q or "infection" in q:
        pcr = sample.get("RT_PCR_positive")
        if pd.notna(pcr):
            answers.append(f"RT-PCR positive: {pcr}")
    if "oxygen" in q or "o2" in q or "saturation" in q or "hypox" in q:
        o2 = sample.get("needed_supplemental_O2")
        sat = sample.get("pO2_saturation")
        if pd.notna(o2):
            answers.append(f"supplemental oxygen needed: {o2}")
        if pd.notna(sat):
            answers.append(f"oxygen saturation: {sat}")
    if "temperature" in q or "fever" in q:
        temp = sample.get("temperature")
        if pd.notna(temp):
            answers.append(f"temperature: {temp}")
    if "icu" in q:
        went_icu = sample.get("went_icu")
        in_icu = sample.get("in_icu")
        if pd.notna(went_icu):
            answers.append(f"went to ICU: {went_icu}")
        if pd.notna(in_icu):
            answers.append(f"currently in ICU: {in_icu}")
    if "intubat" in q:
        intubated = sample.get("intubated")
        if pd.notna(intubated):
            answers.append(f"intubated: {intubated}")
    clinical_notes = str(sample.get("clinical_notes", "") or "").strip()
    if clinical_notes:
        answers.append(f"clinical notes: {clinical_notes[:400]}")
    if not answers:
        return "No additional clinical information is available in this benchmark metadata beyond the X-ray and assigned label."
    return "; ".join(answers)


def detect_model_follow_up(answer_text: str) -> bool:
    text = str(answer_text).strip()
    if not text:
        return False
    lower = text.lower()
    return ("?" in text) and any(
        key in lower
        for key in ["symptom", "fever", "cough", "tested", "infection", "medical condition", "allerg", "history", "oxygen", "icu", "intubat"]
    )


def run_multistep_prompt_benchmark(
    runtime,
    manifest_df: pd.DataFrame,
    metadata_df: Optional[pd.DataFrame] = None,
    max_new_tokens: int = 64,
    temperature: float = 0.2,
    carry_context: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    chat = runtime["chat"]
    conv_template = runtime["CONV_VISION"]
    paths = runtime["paths"]

    meta_lookup = {}
    if metadata_df is not None and not metadata_df.empty:
        meta_df = metadata_df.copy()
        meta_df["image_path"] = meta_df["filename"].apply(lambda f: str((paths.covid_data_root / "images" / str(f)).resolve()))
        meta_lookup = {row["image_path"]: row for row in meta_df.to_dict("records")}

    rows = []
    for sample in manifest_df.to_dict("records"):
        img = Image.open(sample["image_path"]).convert("RGB")
        transcript = []
        shared_state = conv_template.copy() if carry_context else None
        shared_img_list = []
        if carry_context:
            chat.upload_img(img, shared_state, shared_img_list)

        step_answers = {}
        sample_meta = meta_lookup.get(sample["image_path"], {})
        for step_name, question in XRAYGPT_MULTI_STEP_SEQUENCE + [("final_label", make_forced_three_class_prompt())]:
            chat_state = shared_state if carry_context else conv_template.copy()
            img_list = shared_img_list if carry_context else []
            if not carry_context:
                chat.upload_img(img, chat_state, img_list)
            chat.ask(question, chat_state)

            try:
                answer_text = chat.answer(
                    conv=chat_state,
                    img_list=img_list,
                    num_beams=1,
                    temperature=temperature,
                    max_new_tokens=max_new_tokens,
                )[0]
            except Exception as exc:
                answer_text = f"ERROR: {exc}"

            follow_up_answer = None
            if detect_model_follow_up(answer_text):
                follow_up_answer = build_dataset_follow_up_answer(sample_meta, answer_text)
                chat.ask(follow_up_answer, chat_state)

            step_answers[step_name] = answer_text
            transcript.append(
                {
                    "step": step_name,
                    "question": question,
                    "answer": answer_text,
                    "follow_up_answer": follow_up_answer,
                }
            )

        final_answer = step_answers.get("final_label", "")
        pred_idx = parse_prompt_only_label(final_answer)
        if pred_idx is None:
            pred_idx = parse_prompt_only_label(" ".join(step_answers.values()))
        summary_answer = step_answers.get("findings_impression") or step_answers.get("overall_impression") or final_answer
        text_metrics = compute_text_metrics(summary_answer, sample["reference_text"])

        rows.append(
            {
                "image_path": sample["image_path"],
                "label_index": sample["label_index"],
                "ground_truth_label": CLASSES[int(sample["label_index"])],
                "prediction_index": pred_idx if pred_idx is not None else -1,
                "predicted_label": CLASSES[pred_idx] if pred_idx is not None else None,
                "summary_response": summary_answer,
                "final_response": final_answer,
                "transcript": transcript,
                **text_metrics,
            }
        )

    result_df = pd.DataFrame(rows)
    y_true = result_df["label_index"].tolist()
    y_pred = result_df["prediction_index"].tolist()
    acc = accuracy_score(y_true, y_pred) if len(result_df) else np.nan
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    try:
        y_true_arr = np.array(y_true)
        y_score = np.zeros((len(y_true), len(CLASSES)))
        for i, pi in enumerate(y_pred):
            if 0 <= pi < len(CLASSES):
                y_score[i, pi] = 1.0
        y_true_oh = np.eye(len(CLASSES))[y_true_arr]
        macro_auc = roc_auc_score(y_true_oh, y_score, average="macro", multi_class="ovr")
    except Exception:
        macro_auc = np.nan

    per_class_p, per_class_r, per_class_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=list(range(len(CLASSES))), zero_division=0
    )
    per_class_metrics = {}
    for i, cls_name in enumerate(CLASSES):
        per_class_metrics[f"cls_{cls_name}_precision"] = per_class_p[i]
        per_class_metrics[f"cls_{cls_name}_recall"] = per_class_r[i]
        per_class_metrics[f"cls_{cls_name}_f1"] = per_class_f1[i]

    metrics = {
        "Accuracy": acc,
        "Macro Precision": macro_p,
        "Macro Recall": macro_r,
        "Macro F1": macro_f1,
        "Macro AUROC": macro_auc,
        "BLEU": result_df["BLEU"].mean(),
        "ROUGE-L": result_df["ROUGE-L"].mean(),
        "METEOR": result_df["METEOR"].mean(),
        **per_class_metrics,
    }
    return result_df, metrics


def preview_benchmark_examples(result_df: pd.DataFrame, n_examples: int = 5, random_state: int = 42) -> None:
    from IPython.display import display

    if result_df.empty:
        print("No benchmark results available for preview.")
        return
    preview_df = result_df.sample(n=min(n_examples, len(result_df)), random_state=random_state).reset_index(drop=True)
    for idx, row in preview_df.iterrows():
        print(f"\n=== PREVIEW {idx + 1}/{len(preview_df)} ===")
        print("image_path:", row["image_path"])
        display(Image.open(row["image_path"]).convert("RGB"))
        print("ground_truth:", row["ground_truth_label"])
        print("predicted_label:", row["predicted_label"])
        for turn in row["transcript"]:
            print(f"Q[{turn['step']}]: {turn['question']}")
            print(f"A[{turn['step']}]: {turn['answer']}")
            if turn.get("follow_up_answer"):
                print(f"FOLLOW_UP_ANSWER[{turn['step']}]: {turn['follow_up_answer']}")
        print("FINAL_OUTPUT:", row["final_response"])


class NotebookMultitaskXRayGPT(nn.Module):
    def __init__(
        self,
        base_model,
        label_names: List[str],
        summary_train_prompt: str = "###Patient: <Img><ImageHere></Img> Summarize the chest x-ray findings briefly and accurately. ###Doctor: ",
        summary_infer_prompt: str = "###Patient: <Img><ImageHere></Img> Provide a short radiology summary focused on the key findings. ###Doctor: ",
        explanation_prompt_template: str = "###Patient: <Img><ImageHere></Img> Based on the predicted findings and cited evidence below, produce a grounded radiology explanation. Use citations like [DOC_ID].\nPredicted findings: {predicted_findings}\nEvidence:\n{evidence_block}\n###Doctor: ",
        dropout: float = 0.1,
        pos_weight: Optional[torch.Tensor] = None,
        cls_loss_weight: float = 2.0,
        disable_gen_loss: bool = False,
    ):
        super().__init__()
        self.base_model = base_model
        self.label_names = list(label_names)
        self.cls_loss_weight = cls_loss_weight
        self.disable_gen_loss = disable_gen_loss
        hidden_size = self.base_model.llama_model.config.hidden_size
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, len(self.label_names)),
        )
        self.register_buffer(
            "pos_weight",
            pos_weight if pos_weight is not None else torch.ones(len(self.label_names)),
        )
        self.summary_train_prompt = summary_train_prompt
        self.summary_infer_prompt = summary_infer_prompt
        self.explanation_prompt_template = explanation_prompt_template

    @property
    def device(self):
        return next(self.parameters()).device

    def _embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.base_model.llama_model.get_input_embeddings()(input_ids)

    def encode_image_tokens(self, image: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        vision_param = next(self.base_model.visual_encoder.parameters())
        image = image.to(device=vision_param.device, dtype=vision_param.dtype)
        img_embeds, atts_img = self.base_model.encode_img(image)
        pooled = img_embeds.mean(dim=1)
        return img_embeds, atts_img, pooled

    def classification_logits(self, image: torch.Tensor) -> torch.Tensor:
        _, _, pooled = self.encode_image_tokens(image)
        classifier_param = next(self.classifier.parameters())
        pooled = pooled.to(device=classifier_param.device, dtype=classifier_param.dtype)
        return self.classifier(pooled)

    def _generation_loss(self, image: torch.Tensor, target_texts: List[str], prompt: str) -> torch.Tensor:
        img_embeds, atts_img, _ = self.encode_image_tokens(image)
        wrapped_img_embeds, wrapped_atts_img = self.base_model.prompt_wrap(img_embeds, atts_img, prompt)
        loss_device = wrapped_img_embeds.device

        targets_text = [str(text).strip() + self.base_model.end_sym for text in target_texts]
        tokenized = self.base_model.llama_tokenizer(
            targets_text,
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=self.base_model.max_txt_len,
            add_special_tokens=False,
        ).to(loss_device)
        targets = tokenized.input_ids.masked_fill(tokenized.input_ids == self.base_model.llama_tokenizer.pad_token_id, -100)
        empty_targets = torch.full(
            (wrapped_atts_img.shape[0], wrapped_atts_img.shape[1] + 1),
            -100,
            dtype=torch.long,
            device=loss_device,
        )
        targets = torch.cat([empty_targets, targets], dim=1)

        bos = torch.full(
            (wrapped_img_embeds.shape[0], 1),
            self.base_model.llama_tokenizer.bos_token_id,
            dtype=torch.long,
            device=loss_device,
        )
        bos_embeds = self._embed_tokens(bos)
        atts_bos = wrapped_atts_img[:, :1].to(loss_device)
        text_embeds = self._embed_tokens(tokenized.input_ids)
        inputs_embeds = torch.cat([bos_embeds, wrapped_img_embeds, text_embeds], dim=1)
        attention_mask = torch.cat([atts_bos, wrapped_atts_img, tokenized.attention_mask], dim=1)

        with self.base_model.maybe_autocast():
            outputs = self.base_model.llama_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                labels=targets,
                return_dict=True,
            )
        return outputs.loss

    def forward(self, batch: BatchSpec) -> Dict[str, torch.Tensor]:
        image = batch.image.to(self.device)

        logits = self.classification_logits(image)
        loss_device = logits.device
        label_vector = batch.label_vector.to(loss_device)
        has_labels = batch.has_labels.to(loss_device)
        has_summary = batch.has_summary.to(loss_device)
        cls_loss = (
            nn.functional.binary_cross_entropy_with_logits(
                logits[has_labels],
                label_vector[has_labels],
                pos_weight=self.pos_weight.to(logits.device),
            )
            if has_labels.any()
            else None
        )

        gen_loss = None
        if has_summary.any() and not self.disable_gen_loss:
            summary_indices = has_summary.nonzero(as_tuple=False).squeeze(-1).tolist()
            summary_image = image[summary_indices]
            summary_texts = [batch.summary_text[i] for i in summary_indices]
            gen_loss = self._generation_loss(summary_image, summary_texts, self.summary_train_prompt)

        total_loss = None
        if cls_loss is not None and gen_loss is not None:
            total_loss = self.cls_loss_weight * cls_loss + gen_loss
        elif cls_loss is not None:
            total_loss = cls_loss
        elif gen_loss is not None:
            total_loss = gen_loss

        return {"loss": total_loss, "cls_loss": cls_loss, "gen_loss": gen_loss, "cls_logits": logits}

    @torch.no_grad()
    def generate_text(
        self,
        image: torch.Tensor,
        prompt: Optional[str] = None,
        max_new_tokens: int = 128,
        num_beams: int = 1,
        temperature: float = 0.2,
        top_p: float = 0.9,
    ) -> str:
        was_training = self.training
        self.eval()
        if image.ndim == 3:
            image = image.unsqueeze(0)
        image = image.to(self.device)
        img_embeds, atts_img, _ = self.encode_image_tokens(image)
        prompt = prompt or self.summary_infer_prompt
        wrapped_img_embeds, _ = self.base_model.prompt_wrap(img_embeds, atts_img, prompt)
        bos = torch.full((1, 1), self.base_model.llama_tokenizer.bos_token_id, dtype=torch.long, device=self.device)
        bos_embeds = self._embed_tokens(bos)
        inputs_embeds = torch.cat([bos_embeds, wrapped_img_embeds], dim=1)
        outputs = self.base_model.llama_model.generate(
            inputs_embeds=inputs_embeds,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            do_sample=temperature > 0,
            temperature=temperature,
            top_p=top_p,
        )
        output_text = self.base_model.llama_tokenizer.decode(outputs[0], skip_special_tokens=True)
        output_text = output_text.split("###")[0]
        result = output_text.split("Doctor:")[-1].strip()
        result = re.sub(r"</?s>", "", result).strip()
        if was_training:
            self.train()
        return result

    @torch.no_grad()
    def predict_labels(
        self,
        image: torch.Tensor,
        threshold: Union[float, List[float], np.ndarray] = 0.5,
        single_label: bool = True,
        top_k: int = 3,
    ) -> Dict[str, object]:
        was_training = self.training
        self.eval()
        if image.ndim == 3:
            image = image.unsqueeze(0)
        logits = self.classification_logits(image.to(self.device))
        probs = torch.sigmoid(logits)[0].detach().cpu().numpy()
        if single_label:
            idx = int(np.argmax(probs))
            chosen = [self.label_names[idx]]
        else:
            thresholds = np.asarray(threshold if np.ndim(threshold) else [threshold] * len(self.label_names), dtype=float)
            chosen = [name for name, prob, thr in zip(self.label_names, probs, thresholds) if prob >= thr]
            if not chosen:
                top_indices = np.argsort(-probs)[:top_k]
                chosen = [self.label_names[int(i)] for i in top_indices]
        if was_training:
            self.train()
        return {
            "logits": logits[0].detach().cpu().numpy().tolist(),
            "probabilities": probs.tolist(),
            "predicted_labels": chosen,
            "label_names": list(self.label_names),
        }


def freeze_for_head_only_training(model: NotebookMultitaskXRayGPT):
    for param in model.base_model.parameters():
        param.requires_grad = False
    for param in model.base_model.llama_proj.parameters():
        param.requires_grad = True
    for param in model.classifier.parameters():
        param.requires_grad = True


def compute_class_weights(manifest_df: pd.DataFrame, classes: List[str] = CLASSES) -> torch.Tensor:
    train_df = manifest_df[manifest_df["split"] == "train"]
    counts = (
        train_df["label_names"]
        .apply(lambda x: x[0] if isinstance(x, list) and x else None)
        .value_counts()
    )
    n_total = max(len(train_df), 1)
    weights = []
    for cls in classes:
        n_pos = max(int(counts.get(cls, 0)), 1)
        weights.append((n_total - n_pos) / n_pos)
    return torch.tensor(weights, dtype=torch.float32)


def prepare_multitask_model(
    runtime,
    label_names: List[str] = CLASSES,
    pos_weight: Optional[torch.Tensor] = None,
    cls_loss_weight: float = 2.0,
    disable_gen_loss: bool = False,
) -> NotebookMultitaskXRayGPT:
    model = NotebookMultitaskXRayGPT(runtime["model"], label_names, pos_weight=pos_weight, cls_loss_weight=cls_loss_weight, disable_gen_loss=disable_gen_loss)
    if runtime.get("low_resource", False):
        model.classifier = model.classifier.to(runtime["device"])
        model.base_model.llama_proj = model.base_model.llama_proj.to(runtime["device"])
    else:
        model = model.to(runtime["device"])
    return model


class UnifiedRadiologyDataset(Dataset):
    def __init__(self, manifest_df: pd.DataFrame, vis_processor):
        self.df = manifest_df.reset_index(drop=True)
        self.vis_processor = vis_processor

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        row = self.df.iloc[idx]
        image = self.vis_processor(Image.open(row["image_path"]).convert("RGB"))
        return {
            "image": image,
            "label_vector": torch.tensor(row["label_vector"], dtype=torch.float32),
            "has_labels": bool(row["has_labels"]),
            "has_summary": bool(row["has_summary"]),
            "summary_text": str(row.get("summary_text", "")),
            "label_names": list(row.get("label_names", [])),
            "image_path": row["image_path"],
            "reference_text": str(row.get("reference_text", row.get("summary_text", ""))),
            "dataset_name": row["dataset_name"],
        }


def collate_unified(samples: List[Dict[str, object]]) -> BatchSpec:
    return BatchSpec(
        image=torch.stack([s["image"] for s in samples], dim=0),
        label_vector=torch.stack([s["label_vector"] for s in samples], dim=0),
        has_labels=torch.tensor([s["has_labels"] for s in samples], dtype=torch.bool),
        has_summary=torch.tensor([s["has_summary"] for s in samples], dtype=torch.bool),
        summary_text=[s["summary_text"] for s in samples],
        label_names=[s["label_names"] for s in samples],
        image_path=[s["image_path"] for s in samples],
        reference_text=[s["reference_text"] for s in samples],
        dataset_name=[s["dataset_name"] for s in samples],
    )


def _multilabel_sample_weights(train_df: pd.DataFrame) -> np.ndarray:
    labels = np.asarray(train_df["label_vector"].tolist(), dtype=float)
    if labels.size == 0:
        return np.array([], dtype=float)
    pos_counts = np.maximum(labels.sum(axis=0), 1.0)
    inv_freq = len(train_df) / pos_counts
    weights = (labels * inv_freq).sum(axis=1) / np.maximum(labels.sum(axis=1), 1.0)
    weights = np.where(weights > 0, weights, 1.0)
    return weights.astype(float)


def make_dataloaders(
    runtime,
    manifest_df: pd.DataFrame,
    batch_size: int = 2,
    num_workers: int = 0,
    balanced_train: bool = False,
):
    vis_processor = runtime["vis_processor"]
    train_df = manifest_df[manifest_df["split"] == "train"].reset_index(drop=True)
    val_df = manifest_df[manifest_df["split"] == "val"].reset_index(drop=True)
    if val_df.empty:
        raise ValueError("Validation split is empty. Create an explicit 'val' split; do not reuse test data for validation.")
    sampler = None
    shuffle = True
    if balanced_train:
        weights = _multilabel_sample_weights(train_df)
        sampler = WeightedRandomSampler(weights=torch.as_tensor(weights, dtype=torch.double), num_samples=len(weights), replacement=True)
        shuffle = False
    train_loader = DataLoader(
        UnifiedRadiologyDataset(train_df, vis_processor),
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate_unified,
    )
    val_loader = DataLoader(
        UnifiedRadiologyDataset(val_df, vis_processor),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_unified,
    )
    return train_loader, val_loader


def attach_vicuna_lora(model: NotebookMultitaskXRayGPT, r: int = 16, lora_alpha: int = 32, lora_dropout: float = 0.05):
    if not PEFT_AVAILABLE:
        raise RuntimeError(f"PEFT is not available: {PEFT_IMPORT_ERROR}")
    llama_model = model.base_model.llama_model
    try:
        llama_model = prepare_model_for_kbit_training(llama_model)
    except Exception as exc:
        print(f"[attach_vicuna_lora] prepare_model_for_kbit_training skipped: {exc}")
    lora_cfg = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model.base_model.llama_model = get_peft_model(llama_model, lora_cfg)
    for param in model.classifier.parameters():
        param.requires_grad = True
    for param in model.base_model.llama_proj.parameters():
        param.requires_grad = True
    return model


def train_one_epoch(model, dataloader, optimizer, max_grad_norm: float = 1.0):
    model.train()
    running = []
    skipped = 0
    for batch in dataloader:
        optimizer.zero_grad(set_to_none=True)
        outputs = model(batch)
        loss = outputs["loss"]
        if loss is None:
            continue
        if not torch.isfinite(loss):
            print(f"[train_one_epoch] non-finite loss ({loss.item():.4g}); skipping batch")
            skipped += 1
            continue
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        if not torch.isfinite(grad_norm):
            print(f"[train_one_epoch] non-finite grad norm ({grad_norm:.4g}); skipping optimizer step")
            optimizer.zero_grad(set_to_none=True)
            skipped += 1
            continue
        optimizer.step()
        running.append(
            {
                "loss": float(loss.detach().cpu()),
                "cls_loss": float(outputs["cls_loss"].detach().cpu()) if outputs["cls_loss"] is not None else np.nan,
                "gen_loss": float(outputs["gen_loss"].detach().cpu()) if outputs["gen_loss"] is not None else np.nan,
            }
        )
    if skipped:
        print(f"[train_one_epoch] {skipped} batch(es) skipped due to non-finite loss/grad")
    result = pd.DataFrame(running).mean(numeric_only=True).to_dict() if running else {}
    result["skipped_batches"] = skipped
    return result


def _threshold_predictions(y_prob: np.ndarray, thresholds: Union[float, List[float], np.ndarray]) -> np.ndarray:
    thresholds_arr = np.asarray(thresholds if np.ndim(thresholds) else [thresholds] * y_prob.shape[1], dtype=float)
    return (y_prob >= thresholds_arr.reshape(1, -1)).astype(int)


@torch.no_grad()
def collect_classifier_outputs(model, dataloader) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_probs, all_true = [], []
    for batch in dataloader:
        logits = model.classification_logits(batch.image.to(model.device))
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        y_true = batch.label_vector.detach().cpu().numpy()
        all_probs.append(probs)
        all_true.append(y_true)
    return np.concatenate(all_true, axis=0), np.concatenate(all_probs, axis=0)


def tune_multilabel_thresholds(
    model,
    dataloader,
    grid: Optional[np.ndarray] = None,
    min_threshold: float = 0.05,
    max_threshold: float = 0.95,
) -> Dict[str, object]:
    if grid is None:
        grid = np.round(np.arange(min_threshold, max_threshold + 1e-9, 0.05), 2)
    y_true, y_prob = collect_classifier_outputs(model, dataloader)
    thresholds = []
    per_class_best = {}
    for i, name in enumerate(model.label_names):
        best_thr, best_f1 = 0.5, -1.0
        for thr in grid:
            y_pred_i = (y_prob[:, i] >= thr).astype(int)
            _, _, f1, _ = precision_recall_fscore_support(y_true[:, i], y_pred_i, average="binary", zero_division=0)
            if f1 > best_f1:
                best_thr, best_f1 = float(thr), float(f1)
        thresholds.append(best_thr)
        per_class_best[name] = {"threshold": best_thr, "f1": best_f1}
    tuned_metrics = evaluate_classifier_arrays(y_true, y_prob, model.label_names, thresholds=thresholds)
    return {"thresholds": thresholds, "per_class": per_class_best, "metrics": tuned_metrics}


def evaluate_classifier_arrays(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    label_names: List[str],
    single_label: bool = False,
    thresholds: Union[float, List[float], np.ndarray] = 0.5,
) -> Dict[str, float]:
    if single_label:
        y_pred = np.eye(y_true.shape[1])[np.argmax(y_prob, axis=1)]
        true_idx = np.argmax(y_true, axis=1)
        pred_idx = np.argmax(y_pred, axis=1)
        acc = accuracy_score(true_idx, pred_idx)
        macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(true_idx, pred_idx, average="macro", zero_division=0)
        try:
            auc = roc_auc_score(y_true, y_prob, average="macro", multi_class="ovr")
        except Exception:
            auc = np.nan
        pc_p, pc_r, pc_f1, _ = precision_recall_fscore_support(
            true_idx, pred_idx, average=None, labels=list(range(len(label_names))), zero_division=0
        )
        try:
            pc_auc = roc_auc_score(y_true, y_prob, average=None, multi_class="ovr")
        except Exception:
            pc_auc = [np.nan] * len(label_names)
        per_class = {}
        for i, name in enumerate(label_names):
            per_class[f"cls_{name}_precision"] = pc_p[i]
            per_class[f"cls_{name}_recall"] = pc_r[i]
            per_class[f"cls_{name}_f1"] = pc_f1[i]
            per_class[f"cls_{name}_auc"] = float(pc_auc[i]) if hasattr(pc_auc, "__len__") else np.nan
        return {"accuracy": acc, "macro_precision": macro_p, "macro_recall": macro_r, "macro_f1": macro_f1, "macro_auc": auc, **per_class}

    y_pred = _threshold_predictions(y_prob, thresholds)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    micro_p, micro_r, micro_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="micro", zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_prob, average="macro")
    except Exception:
        auc = np.nan
    pc_p, pc_r, pc_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=list(range(len(label_names))), zero_division=0
    )
    try:
        pc_auc = roc_auc_score(y_true, y_prob, average=None)
    except Exception:
        pc_auc = [np.nan] * len(label_names)
    per_class = {}
    for i, name in enumerate(label_names):
        per_class[f"cls_{name}_precision"] = pc_p[i]
        per_class[f"cls_{name}_recall"] = pc_r[i]
        per_class[f"cls_{name}_f1"] = pc_f1[i]
        per_class[f"cls_{name}_auc"] = float(pc_auc[i]) if hasattr(pc_auc, "__len__") else np.nan
    return {
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "micro_precision": micro_p,
        "micro_recall": micro_r,
        "micro_f1": micro_f1,
        "macro_auc": auc,
        **per_class,
    }


@torch.no_grad()
def evaluate_classifier(
    model,
    dataloader,
    single_label: bool = True,
    thresholds: Union[float, List[float], np.ndarray] = 0.5,
) -> Dict[str, float]:
    y_true, y_prob = collect_classifier_outputs(model, dataloader)
    label_names = model.label_names
    if single_label:
        return evaluate_classifier_arrays(y_true, y_prob, label_names, single_label=True)
    return evaluate_classifier_arrays(y_true, y_prob, label_names, single_label=False, thresholds=thresholds)


def fit_multitask_model(
    model,
    train_loader,
    val_loader,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    epochs: int = 1,
    checkpoint_path: Optional[Path] = None,
    history_path: Optional[Path] = None,
    resume: bool = False,
    stage_name: str = "training",
    config: Optional[Dict[str, object]] = None,
):
    from .cache import load_dataframe_csv, load_model_checkpoint, save_dataframe_csv, save_model_checkpoint

    target_device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    model = model.to(target_device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
    history = []
    start_epoch = 0
    map_location = str(target_device)

    if resume and checkpoint_path is not None and Path(checkpoint_path).exists():
        extra = load_model_checkpoint(model, checkpoint_path, strict=False, map_location=map_location, optimizer=optimizer)
        if history_path is not None and Path(history_path).exists():
            history = load_dataframe_csv(history_path).to_dict("records")
        start_epoch = int(extra.get("epoch", len(history)))
        print({
            "resume_stage": stage_name,
            "start_epoch": start_epoch,
            "target_epochs": epochs,
            "optimizer_state_loaded": extra.get("optimizer_state_loaded"),
            "optimizer_state_error": extra.get("optimizer_state_error"),
        })
        if start_epoch >= epochs:
            return pd.DataFrame(history)

    for epoch in range(start_epoch, epochs):
        train_metrics = train_one_epoch(model, train_loader, optimizer)
        val_metrics = evaluate_classifier(model, val_loader, single_label=(len(model.label_names) == len(CLASSES)))
        history.append({"epoch": epoch + 1, **train_metrics, **{f"val_{k}": v for k, v in val_metrics.items()}})
        print(history[-1])
        if checkpoint_path is not None:
            save_model_checkpoint(
                model,
                checkpoint_path,
                extra={
                    "config": config or {},
                    "stage": stage_name,
                    "epoch": epoch + 1,
                },
                optimizer=optimizer,
            )
        if history_path is not None:
            save_dataframe_csv(pd.DataFrame(history), history_path)
    return pd.DataFrame(history)


def decode_predicted_findings(prediction_dict: Dict[str, object], top_k: int = 3) -> List[str]:
    probs = np.array(prediction_dict["probabilities"])
    label_names = prediction_dict["predicted_labels"]
    if label_names:
        return label_names
    all_labels = prediction_dict.get("label_names") or CLASSES
    top_indices = np.argsort(-probs)[:top_k]
    return [all_labels[int(i)] for i in top_indices if int(i) < len(all_labels)]


def make_summary_prompt(max_words: int = 60) -> str:
    return f"###Patient: <Img><ImageHere></Img> Write a concise chest x-ray summary in under {max_words} words. ###Doctor: "


def generate_structured_prediction(model: NotebookMultitaskXRayGPT, image: torch.Tensor, refine_prompt: Optional[str] = None) -> Dict[str, object]:
    label_bundle = model.predict_labels(image, single_label=(len(model.label_names) == len(CLASSES)))
    predicted_findings = decode_predicted_findings(label_bundle)
    if refine_prompt:
        summary_prompt = refine_prompt
    elif predicted_findings:
        findings_str = ", ".join(predicted_findings)
        summary_prompt = (
            f"###Patient: <Img><ImageHere></Img> "
            f"Classifier predicts: {findings_str}. "
            f"Describe the imaging features that support each finding in under 60 words. "
            f"###Doctor: "
        )
    else:
        summary_prompt = make_summary_prompt()
    short_summary = model.generate_text(image, prompt=summary_prompt, max_new_tokens=96, temperature=0.2)
    return {
        "predicted_labels": label_bundle["predicted_labels"],
        "predicted_findings": predicted_findings,
        "short_summary": short_summary,
        "classification_probabilities": label_bundle["probabilities"],
        "classification_logits": label_bundle["logits"],
    }


def extract_mimic14_labels(report_text: str) -> List[float]:
    """CheXpert-style negation-aware binary label extraction for MIMIC14_CLASSES.

    Operates sentence-by-sentence so negation from one sentence does not bleed
    into the next.
    """
    text = str(report_text)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    labels = []
    for cls in MIMIC14_CLASSES:
        patterns = _MIMIC14_KEYWORDS.get(cls, [])
        found = 0.0
        for sent in sentences:
            sent_lower = sent.lower()
            for pat in patterns:
                m = re.search(pat, sent_lower)
                if not m:
                    continue
                window = sent_lower[: m.start()]
                if _NEGATION_RE.search(window):
                    continue
                found = 1.0
                break
            if found:
                break
        labels.append(found)
    return labels


def _parse_csv_list(value) -> List[str]:
    """Parse a Python list literal stored as a CSV string cell."""
    if not isinstance(value, str) or not value.strip().startswith("["):
        return []
    try:
        import ast
        result = ast.literal_eval(value)
        return [str(x) for x in result] if isinstance(result, list) else []
    except Exception:
        return []


def _study_id_from_path(path: str) -> str:
    """Extract study ID (e.g. 's50414267') from a MIMIC-CXR image path."""
    parts = Path(path).parts
    for part in parts:
        if part.startswith("s") and part[1:].isdigit():
            return part
    return ""


def build_mimic14_manifest(
    paths: "ProjectPaths",
    mimic_root: Optional[Path] = None,
    max_subjects: Optional[int] = None,
) -> pd.DataFrame:
    """Build a multilabel manifest from MIMIC-CXR aug CSVs with 14 CheXpert classes.

    Images under ``mimic_root`` (defaults to ``<project_root>/data/mimic-cxr``) are
    matched by the relative paths stored in the CSV.  Only images that exist on disk
    are included.  Labels are derived from radiology report text using
    :func:`extract_mimic14_labels`.
    """
    data_root = paths.project_root / "data"
    train_csv = data_root / "mimic_cxr_aug_train.csv"
    val_csv = data_root / "mimic_cxr_aug_validate.csv"
    img_root = Path(mimic_root) if mimic_root else data_root / "mimic-cxr"

    records: List[Dict] = []
    for csv_path, split in [(train_csv, "train"), (val_csv, "val")]:
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path, low_memory=False)
        if max_subjects is not None:
            df = df.head(max_subjects)
        for row in df.to_dict("records"):
            all_images = _parse_csv_list(str(row.get("image", "")))
            all_texts = _parse_csv_list(str(row.get("text", "")))
            pa_images = _parse_csv_list(str(row.get("PA", "")))
            ap_images = _parse_csv_list(str(row.get("AP", "")))

            # Group images by study
            study_order: List[str] = []
            study_frontal: Dict[str, str] = {}
            for img_rel in all_images:
                sid = _study_id_from_path(img_rel)
                if not sid or sid in study_frontal:
                    continue
                study_order.append(sid)
                study_frontal[sid] = img_rel  # default: first image

            # Prefer PA, then AP for frontal view
            for img_rel in pa_images + ap_images:
                sid = _study_id_from_path(img_rel)
                if sid and sid in study_frontal:
                    study_frontal[sid] = img_rel

            for i, sid in enumerate(study_order):
                img_rel = study_frontal[sid]
                img_abs = str((img_root / img_rel).resolve())
                if not os.path.exists(img_abs):
                    continue
                report = all_texts[i] if i < len(all_texts) else (all_texts[-1] if all_texts else "")
                label_vector = extract_mimic14_labels(report)
                label_names = [n for n, v in zip(MIMIC14_CLASSES, label_vector) if v > 0]
                records.append({
                    "image_path": img_abs,
                    "summary_text": report,
                    "reference_text": report,
                    "label_vector": label_vector,
                    "label_names": label_names if label_names else ["No Finding"],
                    "split": split,
                    "dataset_name": "mimic_cxr_14class",
                    "has_summary": bool(report.strip()),
                    "has_labels": True,
                })

    manifest = pd.DataFrame(records).reset_index(drop=True)
    # Add a small test split from val
    val_mask = manifest["split"] == "val"
    val_idx = manifest[val_mask].index.tolist()
    test_idx = val_idx[: len(val_idx) // 2]
    manifest.loc[test_idx, "split"] = "test"
    return manifest


def compute_mimic14_class_weights(manifest_df: pd.DataFrame) -> torch.Tensor:
    """Positive-class weights for multilabel BCE on MIMIC14_CLASSES."""
    train_df = manifest_df[manifest_df["split"] == "train"].reset_index(drop=True)
    n_total = max(len(train_df), 1)
    weights = []
    for i, cls in enumerate(MIMIC14_CLASSES):
        n_pos = max(int(sum(row[i] for row in train_df["label_vector"])), 1)
        weights.append((n_total - n_pos) / n_pos)
    return torch.tensor(weights, dtype=torch.float32)
