"""Retrieval, grounding, evaluation, and artifact export helpers."""

import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity

from .core import CLASSES, compute_hallucination_score, compute_text_metrics, generate_structured_prediction, safe_float, tokenize_text

DEFAULT_EVIDENCE_DOCS = [
    {
        "doc_id": "GUIDE_NORMAL_001",
        "source_type": "guideline",
        "title": "Typical normal chest radiograph",
        "text": "A normal frontal chest radiograph usually shows clear lungs without focal air-space opacity, no pleural effusion, no pneumothorax, and a stable cardiomediastinal silhouette.",
    },
    {
        "doc_id": "GUIDE_PNA_001",
        "source_type": "guideline",
        "title": "Typical pneumonia pattern",
        "text": "Pneumonia on chest radiograph is commonly described as focal or multifocal air-space consolidation, patchy opacity, or lobar infiltrate, sometimes with small pleural effusion.",
    },
    {
        "doc_id": "GUIDE_COVID_001",
        "source_type": "guideline",
        "title": "Typical COVID-19 radiographic pattern",
        "text": "COVID-19 chest x-ray findings often include bilateral or peripheral patchy opacities, diffuse hazy infiltrates, and ground-glass type air-space abnormality rather than a clear normal radiograph.",
    },
    {
        "doc_id": "ONTO_PNEUMOTHORAX_001",
        "source_type": "ontology",
        "title": "Ontology snippet: pneumothorax",
        "text": "Pneumothorax refers to pleural air with absent peripheral lung markings and a visible pleural line. A statement of no pneumothorax supports normal pleural appearance.",
    },
    {
        "doc_id": "PUBMED_CONSOLIDATION_001",
        "source_type": "pubmed",
        "title": "Air-space consolidation description",
        "text": "Air-space consolidation is a radiographic pattern in which alveoli become filled, producing focal dense opacity that obscures vascular markings and can support bacterial or other pneumonia etiologies.",
    },
]

NEGATION_TERMS = {"no", "without", "absent", "negative for", "clear"}


def chunk_text(text: str, max_chars: int = 400, overlap: int = 60, strategy: str = "char") -> List[str]:
    text = re.sub(r"\s+", " ", str(text)).strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    if strategy == "sentence":
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        chunks, current = [], ""
        for sent in sentences:
            proposed = sent if not current else f"{current} {sent}"
            if len(proposed) <= max_chars:
                current = proposed
            else:
                if current:
                    chunks.append(current)
                current = sent
        if current:
            chunks.append(current)
        return chunks or [text[:max_chars]]

    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = max(0, end - overlap)
    return chunks


def load_evidence_corpus(
    guideline_json: Optional[Path] = None,
    pubmed_json: Optional[Path] = None,
    ontology_json: Optional[Path] = None,
    chunk_chars: int = 400,
    overlap: int = 60,
    chunk_strategy: str = "char",
) -> List[Dict[str, str]]:
    docs = []
    for path, source_name in [(guideline_json, "guideline"), (pubmed_json, "pubmed"), (ontology_json, "ontology")]:
        if path and Path(path).exists():
            payload = json.loads(Path(path).read_text())
            if isinstance(payload, dict):
                payload = payload.get("documents", [])
            for row in payload:
                base_title = row.get("title", source_name)
                text = row.get("text", "")
                for idx, chunk in enumerate(chunk_text(text, max_chars=chunk_chars, overlap=overlap, strategy=chunk_strategy)):
                    docs.append(
                        {
                            "doc_id": row.get("doc_id", f"{source_name.upper()}_{idx:04d}"),
                            "source_type": row.get("source_type", source_name),
                            "title": base_title,
                            "text": chunk,
                        }
                    )
    return docs or DEFAULT_EVIDENCE_DOCS.copy()


class HybridRetriever:
    def __init__(self, documents: List[Dict[str, str]]):
        self.documents = documents
        self.texts = [f"{doc['title']} {doc['text']}" for doc in documents]
        self.word_vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.char_vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        self.word_matrix = self.word_vectorizer.fit_transform(self.texts)
        self.char_matrix = self.char_vectorizer.fit_transform(self.texts)

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, object]]:
        query = str(query).strip()
        if not query:
            return []
        word_q = self.word_vectorizer.transform([query])
        char_q = self.char_vectorizer.transform([query])
        word_scores = cosine_similarity(word_q, self.word_matrix)[0]
        char_scores = cosine_similarity(char_q, self.char_matrix)[0]
        hybrid = 0.7 * word_scores + 0.3 * char_scores
        top_indices = np.argsort(-hybrid)[:top_k]
        rows = []
        for idx in top_indices:
            row = dict(self.documents[int(idx)])
            row["retrieval_score"] = float(hybrid[int(idx)])
            rows.append(row)
        return rows


def build_retrieval_query(case_record: Dict[str, object]) -> str:
    labels = ", ".join(case_record.get("predicted_labels", []))
    findings = ", ".join(case_record.get("predicted_findings", []))
    summary = case_record.get("short_summary", "")
    return f"Predicted labels: {labels}. Findings: {findings}. Summary: {summary}"


def split_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", str(text)).strip()
    if not text:
        return []
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def score_sentence_support(sentence: str, evidence_docs: List[Dict[str, object]]) -> Tuple[float, Optional[str]]:
    if not evidence_docs:
        return 0.0, None
    texts = [doc["text"] for doc in evidence_docs]
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    mat = vec.fit_transform([sentence] + texts)
    sims = cosine_similarity(mat[0:1], mat[1:]).ravel()
    best_idx = int(np.argmax(sims))
    return float(sims[best_idx]), evidence_docs[best_idx]["doc_id"]


def lexical_contradiction_heuristic(sentence: str, evidence_text: str) -> bool:
    sentence = sentence.lower()
    evidence_text = evidence_text.lower()
    sentence_neg = any(term in sentence for term in NEGATION_TERMS)
    evidence_neg = any(term in evidence_text for term in NEGATION_TERMS)
    keywords = set(tokenize_text(sentence)) & set(tokenize_text(evidence_text))
    return bool(keywords) and sentence_neg != evidence_neg


def assess_support(explanation_text: str, evidence_docs: List[Dict[str, object]], support_threshold: float = 0.18) -> Dict[str, object]:
    sentence_rows = []
    for sentence in split_sentences(explanation_text):
        support_score, best_doc_id = score_sentence_support(sentence, evidence_docs)
        best_doc_text = next((doc["text"] for doc in evidence_docs if doc["doc_id"] == best_doc_id), "")
        contradicted = lexical_contradiction_heuristic(sentence, best_doc_text) if best_doc_text else False
        sentence_rows.append(
            {
                "sentence": sentence,
                "best_doc_id": best_doc_id,
                "support_score": support_score,
                "supported": support_score >= support_threshold and not contradicted,
                "contradicted": contradicted,
            }
        )
    support_df = pd.DataFrame(sentence_rows)
    if support_df.empty:
        return {
            "sentence_support": support_df,
            "support_score": 0.0,
            "unsupported_claim_rate": 1.0,
            "contradiction_rate": 0.0,
            "hallucination_flag": True,
        }
    unsupported = (~support_df["supported"]).mean()
    contradiction_rate = support_df["contradicted"].mean()
    return {
        "sentence_support": support_df,
        "support_score": float(support_df["support_score"].mean()),
        "unsupported_claim_rate": float(unsupported),
        "contradiction_rate": float(contradiction_rate),
        "hallucination_flag": bool((unsupported > 0.0) or (contradiction_rate > 0.0)),
    }


def format_evidence_block(evidence_docs: List[Dict[str, object]]) -> str:
    return "\n".join(f"[{doc['doc_id']}] ({doc['source_type']}) {doc['title']}: {doc['text']}" for doc in evidence_docs)


@torch.no_grad()
def generate_grounded_case_output(
    model,
    retriever: HybridRetriever,
    image: torch.Tensor,
    top_k: int = 5,
    summary_refinement: bool = True,
    summary_top_p: float = 0.9,
    explanation_top_p: float = 0.9,
    summary_temperature: float = 0.1,
    explanation_temperature: float = 0.1,
) -> Dict[str, object]:
    case_record = generate_structured_prediction(model, image)
    retrieval_query = build_retrieval_query(case_record)
    evidence_docs = retriever.retrieve(retrieval_query, top_k=top_k)
    evidence_block = format_evidence_block(evidence_docs)

    if summary_refinement and evidence_docs:
        refined_summary_prompt = (
            "###Patient: <Img><ImageHere></Img> Improve the radiology summary below using only the supplied evidence. "
            f"Current summary: {case_record['short_summary']}\nEvidence:\n{evidence_block}\n###Doctor: "
        )
        case_record["short_summary"] = model.generate_text(
            image,
            prompt=refined_summary_prompt,
            max_new_tokens=96,
            temperature=summary_temperature,
            top_p=summary_top_p,
        )

    predicted_findings = ", ".join(case_record["predicted_findings"])
    explanation_prompt = model.explanation_prompt_template.format(predicted_findings=predicted_findings, evidence_block=evidence_block)
    grounded_explanation = model.generate_text(
        image,
        prompt=explanation_prompt,
        max_new_tokens=180,
        temperature=explanation_temperature,
        top_p=explanation_top_p,
    )
    support_bundle = assess_support(grounded_explanation, evidence_docs)

    cited_ids = list(dict.fromkeys(re.findall(r"\[([A-Z0-9_]+)\]", grounded_explanation)))
    if not cited_ids:
        cited_ids = [doc["doc_id"] for doc in evidence_docs[: min(2, len(evidence_docs))]]

    case_record.update(
        {
            "grounded_explanation": grounded_explanation,
            "citations": cited_ids,
            "retrieved_evidence": evidence_docs,
            "support_score": support_bundle["support_score"],
            "hallucination_flag": support_bundle["hallucination_flag"],
            "unsupported_claim_rate": support_bundle["unsupported_claim_rate"],
            "contradiction_rate": support_bundle["contradiction_rate"],
            "sentence_support": support_bundle["sentence_support"],
        }
    )
    return case_record


def evaluate_summary_quality(predictions: List[str], references: List[str]) -> Dict[str, float]:
    rows = [compute_text_metrics(pred, ref) for pred, ref in zip(predictions, references)]
    metrics_df = pd.DataFrame(rows)
    return metrics_df.mean(numeric_only=True).to_dict() if not metrics_df.empty else {}


def evaluate_grounding_outputs(case_outputs: List[Dict[str, object]]) -> Dict[str, float]:
    if not case_outputs:
        return {}
    citation_coverage = np.mean([1.0 if row.get("citations") else 0.0 for row in case_outputs])
    support_score = np.mean([safe_float(row.get("support_score", np.nan)) for row in case_outputs])
    unsupported_claim_rate = np.mean([safe_float(row.get("unsupported_claim_rate", np.nan)) for row in case_outputs])
    contradiction_rate = np.mean([safe_float(row.get("contradiction_rate", np.nan)) for row in case_outputs])
    hallucination_flag_rate = np.mean([1.0 if row.get("hallucination_flag") else 0.0 for row in case_outputs])
    # Composite hallucination score components (mean across cases)
    hal_score = np.nanmean([safe_float(row.get("hallucination_score", np.nan)) for row in case_outputs])
    class_entropy = np.nanmean([safe_float(row.get("class_entropy", np.nan)) for row in case_outputs])
    class_perplexity = np.nanmean([safe_float(row.get("class_perplexity", np.nan)) for row in case_outputs])
    reasoning_entropy = np.nanmean([safe_float(row.get("reasoning_entropy", np.nan)) for row in case_outputs])
    class_meaning_gap = np.nanmean([safe_float(row.get("class_meaning_gap", np.nan)) for row in case_outputs])
    token_penalty = np.nanmean([safe_float(row.get("token_penalty", np.nan)) for row in case_outputs])
    repetition_score = np.nanmean([safe_float(row.get("repetition_score", np.nan)) for row in case_outputs])
    return {
        "citation_coverage": citation_coverage,
        "support_score": support_score,
        "unsupported_claim_rate": unsupported_claim_rate,
        "contradiction_rate": contradiction_rate,
        "hallucination_flag_rate": hallucination_flag_rate,
        "hallucination_score": hal_score,
        "class_entropy": class_entropy,
        "class_perplexity": class_perplexity,
        "reasoning_entropy": reasoning_entropy,
        "class_meaning_gap": class_meaning_gap,
        "token_penalty": token_penalty,
        "repetition_score": repetition_score,
    }


def _to_serializable(obj):
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict("records")
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    try:
        import torch as _torch
        if isinstance(obj, _torch.Tensor):
            return obj.detach().cpu().tolist()
    except ImportError:
        pass
    return obj


def _make_serializable(obj):
    if isinstance(obj, dict):
        return {k: _make_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_make_serializable(v) for v in obj]
    return _to_serializable(obj)


def export_run_artifacts(output_root: Path, prefix: str, metrics: Dict[str, object], case_outputs: List[Dict[str, object]]) -> Dict[str, str]:
    ts = time.strftime("%Y%m%d_%H%M%S")
    metrics_path = output_root / f"{prefix}_{ts}_metrics.json"
    cases_path = output_root / f"{prefix}_{ts}_cases.json"
    metrics_path.write_text(json.dumps(_make_serializable(metrics), indent=2))
    cases_path.write_text(json.dumps(_make_serializable(case_outputs), indent=2))
    return {"metrics_path": str(metrics_path), "cases_path": str(cases_path)}


@torch.no_grad()
def evaluate_grounded_model_on_manifest(
    model,
    runtime,
    manifest_df: pd.DataFrame,
    retriever: Optional[HybridRetriever],
    split: str = "test",
    use_rag: bool = True,
    use_support_check: bool = True,
    top_k: int = 5,
    summary_top_p: float = 0.9,
    explanation_top_p: float = 0.9,
    summary_temperature: float = 0.1,
    explanation_temperature: float = 0.1,
    limit: Optional[int] = None,
) -> Tuple[List[Dict[str, object]], Dict[str, float]]:
    rows, predictions, references = [], [], []
    y_true_list, y_pred_list, y_prob_list = [], [], []

    vis_processor = runtime["vis_processor"]
    split_df = manifest_df[manifest_df["split"] == split].reset_index(drop=True)
    if limit is not None:
        split_df = split_df.head(limit)

    for sample in split_df.to_dict("records"):
        image = vis_processor(Image.open(sample["image_path"]).convert("RGB"))
        if not use_rag or retriever is None:
            case_output = generate_structured_prediction(model, image)
            case_output.setdefault("grounded_explanation", "")
            case_output.setdefault("citations", [])
            case_output.setdefault("support_score", np.nan)
            case_output.setdefault("hallucination_flag", None)
            case_output.setdefault("unsupported_claim_rate", np.nan)
            case_output.setdefault("contradiction_rate", np.nan)
        elif not use_support_check:
            case_output = generate_structured_prediction(model, image)
            evidence_docs = retriever.retrieve(build_retrieval_query(case_output), top_k=top_k)
            evidence_block = format_evidence_block(evidence_docs)
            predicted_findings = ", ".join(case_output["predicted_findings"])
            explanation_prompt = model.explanation_prompt_template.format(predicted_findings=predicted_findings, evidence_block=evidence_block)
            grounded_explanation = model.generate_text(
                image,
                prompt=explanation_prompt,
                max_new_tokens=180,
                temperature=explanation_temperature,
                top_p=explanation_top_p,
            )
            cited_ids = list(dict.fromkeys(re.findall(r"\[([A-Z0-9_]+)\]", grounded_explanation))) or [doc["doc_id"] for doc in evidence_docs[:2]]
            case_output.update(
                {
                    "grounded_explanation": grounded_explanation,
                    "citations": cited_ids,
                    "retrieved_evidence": evidence_docs,
                    "support_score": np.nan,
                    "hallucination_flag": None,
                    "unsupported_claim_rate": np.nan,
                    "contradiction_rate": np.nan,
                }
            )
        else:
            case_output = generate_grounded_case_output(
                model,
                retriever,
                image,
                top_k=top_k,
                summary_top_p=summary_top_p,
                explanation_top_p=explanation_top_p,
                summary_temperature=summary_temperature,
                explanation_temperature=explanation_temperature,
            )

        case_output["image_path"] = sample["image_path"]
        case_output["reference_text"] = sample["reference_text"]
        case_output["true_label_index"] = sample.get("label_index")

        # Composite hallucination score
        _explanation = case_output.get("grounded_explanation") or case_output.get("short_summary", "")
        _probs = case_output.get("classification_probabilities", [0.5] * len(CLASSES))
        _pred_cls = case_output.get("predicted_labels", [])
        _hal = compute_hallucination_score(
            class_probs=np.array(_probs),
            explanation_text=_explanation,
            predicted_classes=_pred_cls,
        )
        case_output.update(_hal)

        rows.append(case_output)
        predictions.append(case_output["short_summary"])
        references.append(sample["reference_text"])

        if sample.get("label_index") is not None and case_output.get("predicted_labels"):
            y_true_list.append(sample["label_index"])
            y_pred_list.append(CLASSES.index(case_output["predicted_labels"][0]))
            y_prob_list.append(case_output.get("classification_probabilities", [np.nan] * len(CLASSES)))

    metrics = {}
    if y_true_list:
        acc = accuracy_score(y_true_list, y_pred_list)
        macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(y_true_list, y_pred_list, average="macro", zero_division=0)
        try:
            y_true_oh = np.eye(len(CLASSES))[np.array(y_true_list)]
            y_prob_arr = np.array(y_prob_list)
            macro_auc = roc_auc_score(y_true_oh, y_prob_arr, average="macro", multi_class="ovr")
        except Exception:
            macro_auc = np.nan
        metrics.update({"accuracy": acc, "macro_precision": macro_p, "macro_recall": macro_r, "macro_f1": macro_f1, "macro_auc": macro_auc})

    metrics.update({f"summary_{k}": v for k, v in evaluate_summary_quality(predictions, references).items()})
    metrics.update(evaluate_grounding_outputs(rows))
    return rows, metrics


def run_rag_ablation(
    model,
    runtime,
    manifest_df: pd.DataFrame,
    retriever: HybridRetriever,
    split: str = "test",
    limit: Optional[int] = None,
    top_k: int = 5,
) -> pd.DataFrame:
    variants = [
        ("no_rag", dict(use_rag=False, use_support_check=False)),
        ("rag_no_check", dict(use_rag=True, use_support_check=False)),
        ("rag_full", dict(use_rag=True, use_support_check=True)),
    ]
    rows = []
    for name, kwargs in variants:
        print(f"Running variant: {name}...")
        _, metrics = evaluate_grounded_model_on_manifest(
            model,
            runtime,
            manifest_df,
            retriever,
            split=split,
            limit=limit,
            top_k=top_k,
            **kwargs,
        )
        rows.append({"variant": name, **metrics})
    return pd.DataFrame(rows).set_index("variant")


def sweep_rag_settings(
    model,
    runtime,
    manifest_df: pd.DataFrame,
    split: str,
    evidence_sources: Dict[str, Optional[Path]],
    chunk_strategies: List[str],
    chunk_sizes: List[int],
    overlaps: List[int],
    top_ks: List[int],
    top_ps: List[float],
    limit: Optional[int] = None,
) -> pd.DataFrame:
    rows = []
    for chunk_strategy in chunk_strategies:
        for chunk_size in chunk_sizes:
            for overlap in overlaps:
                docs = load_evidence_corpus(
                    guideline_json=evidence_sources.get("guideline_json"),
                    pubmed_json=evidence_sources.get("pubmed_json"),
                    ontology_json=evidence_sources.get("ontology_json"),
                    chunk_chars=chunk_size,
                    overlap=overlap,
                    chunk_strategy=chunk_strategy,
                )
                retriever = HybridRetriever(docs)
                for top_k in top_ks:
                    for top_p in top_ps:
                        _, metrics = evaluate_grounded_model_on_manifest(
                            model,
                            runtime,
                            manifest_df,
                            retriever,
                            split=split,
                            use_rag=True,
                            use_support_check=True,
                            top_k=top_k,
                            summary_top_p=top_p,
                            explanation_top_p=top_p,
                            limit=limit,
                        )
                        rows.append(
                            {
                                "chunk_strategy": chunk_strategy,
                                "chunk_size": chunk_size,
                                "overlap": overlap,
                                "top_k": top_k,
                                "top_p": top_p,
                                **metrics,
                            }
                        )
    df = pd.DataFrame(rows)
    sort_cols = [c for c in ["unsupported_claim_rate", "summary_ROUGE-L", "accuracy"] if c in df.columns]
    ascending = [True, False, False][: len(sort_cols)]
    return df.sort_values(
        sort_cols,
        ascending=ascending,
        na_position="last",
    ).reset_index(drop=True)
