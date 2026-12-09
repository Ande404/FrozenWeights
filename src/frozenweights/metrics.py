"""Entity-level NER metrics with seqeval (strict span + type match, IOB2 scheme)."""

from __future__ import annotations

import numpy as np
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from seqeval.scheme import IOB2, Entities

from .data import ENTITY_TYPES, ID2LABEL


def align_predictions(logits: np.ndarray, label_ids: np.ndarray) -> tuple[list[list[str]], list[list[str]]]:
    """Drop -100 positions and convert ids back to tag strings, one list per sentence."""
    # Accept either raw logits (sentences x sub-words x tags) or already-chosen tag ids.
    pred_ids = logits.argmax(-1) if logits.ndim == 3 else logits
    y_true, y_pred = [], []
    for p_row, l_row in zip(pred_ids, label_ids):
        # -100 marks padding, special tokens and non-first sub-words: keep one position per word.
        keep = l_row != -100
        y_true.append([ID2LABEL[int(i)] for i in l_row[keep]])
        y_pred.append([ID2LABEL[int(i)] for i in p_row[keep]])
    return y_true, y_pred


def ner_scores(y_true: list[list[str]], y_pred: list[list[str]]) -> dict:
    """Micro P/R/F1 plus per-type P/R/F1/support. Strict mode: a span counts only if exact."""
    kw = dict(mode="strict", scheme=IOB2, zero_division=0)
    out = {
        "precision": precision_score(y_true, y_pred, **kw),
        "recall": recall_score(y_true, y_pred, **kw),
        "f1": f1_score(y_true, y_pred, **kw),
    }
    # Per-type scores (PER, ORG, LOC); a type absent from both gold and predictions scores 0.
    report = classification_report(y_true, y_pred, output_dict=True, **kw)
    for t in ENTITY_TYPES:
        r = report.get(t, {})
        out[f"{t}_precision"] = r.get("precision", 0.0)
        out[f"{t}_recall"] = r.get("recall", 0.0)
        out[f"{t}_f1"] = r.get("f1-score", 0.0)
        out[f"{t}_support"] = int(r.get("support", 0))
    return out


def paired_bootstrap(y_true, pred_a, pred_b, n_resamples: int = 1000, seed: int = 0) -> dict:
    """Paired bootstrap over sentences for the F1 difference between systems A and B.

    Both systems are scored on the same resampled sentences each round. `p_value` is the
    one-sided share of rounds where A does not beat B (small = A is reliably better).
    """
    # Strict entity sets are extracted once; each resample only re-sums per-sentence counts,
    # which gives the same F1 as seqeval's strict mode at a fraction of the cost.
    def counts(pred):
        gold_e, pred_e = Entities(y_true, IOB2).entities, Entities(pred, IOB2).entities
        tp = np.array([len({e.to_tuple() for e in g} & {e.to_tuple() for e in p}) for g, p in zip(gold_e, pred_e)])
        return tp, np.array([len(p) for p in pred_e]), np.array([len(g) for g in gold_e])

    def f1(tp, n_pred, n_gold):
        tp, n_pred, n_gold = tp.sum(-1), n_pred.sum(-1), n_gold.sum(-1)
        return np.where(n_pred + n_gold > 0, 2 * tp / np.maximum(n_pred + n_gold, 1), 0.0)

    # One row of sentence indices per resample, shared by A and B so the comparison is paired.
    a, b = counts(pred_a), counts(pred_b)
    idx = np.random.default_rng(seed).integers(0, len(y_true), (n_resamples, len(y_true)))
    deltas = f1(*(x[idx] for x in a)) - f1(*(x[idx] for x in b))
    # 95% percentile interval of the F1 difference across resamples.
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {
        "delta_f1": float(f1(*a) - f1(*b)),
        "ci95": (float(lo), float(hi)),
        "p_value": float((deltas <= 0).mean()),
        "n_resamples": n_resamples,
    }


def compute_metrics(eval_pred) -> dict:
    """`compute_metrics` hook for transformers.Trainer."""
    logits, label_ids = eval_pred
    return ner_scores(*align_predictions(logits, label_ids))
