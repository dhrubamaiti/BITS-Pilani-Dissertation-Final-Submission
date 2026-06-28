"""Evaluation metrics: BLEU, BERTScore, CodeBERT, CodeBLEU."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np


@dataclass
class MetricScores:
    bleu: float
    bertscore: float
    codebert: float
    codebleu: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "bleu": round(self.bleu, 4),
            "bertscore": round(self.bertscore, 4),
            "codebert": round(self.codebert, 4),
            "codebleu": round(self.codebleu, 4),
        }


def normalize_code(code: str) -> str:
    """Light normalization for fair code comparison."""
    code = re.sub(r"//.*?$|/\*.*?\*/|#.*?$", "", code, flags=re.MULTILINE | re.DOTALL)
    code = re.sub(r"\s+", " ", code)
    return code.strip()


def compute_bleu(predictions: List[str], references: List[str]) -> float:
    from sacrebleu import corpus_bleu

    refs = [[ref] for ref in references]
    score = corpus_bleu(predictions, refs)
    return float(score.score) / 100.0


def compute_bertscore(predictions: List[str], references: List[str]) -> float:
    from bert_score import score as bert_score

    _, _, f1 = bert_score(
        predictions,
        references,
        lang="en",
        rescale_with_baseline=True,
        verbose=False,
    )
    return float(f1.mean().item())


def compute_codebert_similarity(predictions: List[str], references: List[str]) -> float:
    """Semantic similarity using CodeBERT embeddings."""
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.util import cos_sim

    model = SentenceTransformer("microsoft/codebert-base")
    pred_emb = model.encode(predictions, convert_to_tensor=True, show_progress_bar=False)
    ref_emb = model.encode(references, convert_to_tensor=True, show_progress_bar=False)
    similarities = [float(cos_sim(pred_emb[i], ref_emb[i]).item()) for i in range(len(predictions))]
    return float(np.mean(similarities))


def compute_codebleu(predictions: List[str], references: List[str], lang: str = "java") -> float:
    try:
        from codebleu import calc_codebleu

        result = calc_codebleu(
            references,
            predictions,
            lang=lang,
            weights=(0.25, 0.25, 0.25, 0.25),
        )
        return float(result["codebleu"])
    except Exception:
        return _fallback_codebleu(predictions, references)


def _fallback_codebleu(predictions: List[str], references: List[str]) -> float:
    """Token-overlap fallback when language parser is unavailable."""
    scores = []
    for pred, ref in zip(predictions, references):
        pred_tokens = set(normalize_code(pred).split())
        ref_tokens = set(normalize_code(ref).split())
        if not ref_tokens:
            scores.append(0.0)
            continue
        overlap = len(pred_tokens & ref_tokens) / len(ref_tokens)
        scores.append(overlap)
    return float(np.mean(scores))


def evaluate_pair(prediction: str, reference: str, lang: str = "java") -> MetricScores:
    return evaluate_batch([prediction], [reference], lang=lang)


def evaluate_batch(
    predictions: List[str],
    references: List[str],
    lang: str = "java",
) -> MetricScores:
    if not predictions:
        return MetricScores(0.0, 0.0, 0.0, 0.0)

    norm_preds = [normalize_code(p) for p in predictions]
    norm_refs = [normalize_code(r) for r in references]

    return MetricScores(
        bleu=compute_bleu(norm_preds, norm_refs),
        bertscore=compute_bertscore(norm_preds, norm_refs),
        codebert=compute_codebert_similarity(norm_preds, norm_refs),
        codebleu=compute_codebleu(norm_preds, norm_refs, lang=lang),
    )


def aggregate_metrics(rows: List[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {name: 0.0 for name in ("bleu", "bertscore", "codebert", "codebleu")}
    keys = rows[0].keys()
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}
