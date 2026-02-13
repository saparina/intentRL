"""
Abg-CoQA metrics for evaluating answer generation performance.

This module implements metrics for the Abg-CoQA dataset:
1. Macro-average F1 score with word overlap
2. All-found metric (whether all answer sets were predicted)
"""

import re
from typing import List, Dict, Any, Tuple, Optional
import json
from collections import Counter
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed

from intentrl.utils.prompt_parser import PromptParser, ParseFunction
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
try:
    from scipy.optimize import linear_sum_assignment  # type: ignore
except Exception:
    linear_sum_assignment = None  # type: ignore
try:
    from sentence_transformers import SentenceTransformer  # type: ignore
except Exception:
    SentenceTransformer = None  # type: ignore


def _normalize_answer(text: str) -> str:
    """CoQA-style normalization: lowercase, remove punctuation and articles, collapse whitespace."""
    if text is None:
        return ""
    # Lowercase
    text = text.lower()
    # Remove punctuation
    text = re.sub(r"[\p{Punct}]", "", text) if hasattr(re, "_pattern_type") else re.sub(r"[^\w\s]", "", text)
    # Remove articles
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    # Collapse whitespace
    text = " ".join(text.split())
    return text


def tokenize_text(text: str) -> List[str]:
    """Tokenize using normalized text (CoQA-like)."""
    norm = _normalize_answer(text)
    return norm.split() if norm else []


def compute_f1_score(pred_tokens: List[str], gold_tokens: List[str]) -> float:
    """Compute F1 score between predicted and gold tokens."""
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    
    pred_counter = Counter(pred_tokens)
    gold_counter = Counter(gold_tokens)
    
    # Compute precision and recall
    common_tokens = pred_counter & gold_counter
    num_common = sum(common_tokens.values())
    
    precision = num_common / sum(pred_counter.values()) if pred_counter else 0.0
    recall = num_common / sum(gold_counter.values()) if gold_counter else 0.0
    
    if precision + recall == 0:
        return 0.0
    
    f1 = 2 * precision * recall / (precision + recall)
    return f1


def compute_max_f1_for_answer_set(pred_answers: List[str], gold_answer_set: List[str]) -> float:
    """
    Compute the maximum F1 score for a prediction against a set of gold answers.
    
    Args:
        pred_answers: List of predicted answers
        gold_answer_set: List of gold answers for this set
        
    Returns:
        Maximum F1 score achieved
    """
    if not pred_answers or not gold_answer_set:
        return 0.0
    
    max_f1 = 0.0
    pred_tokens_list = [tokenize_text(pred) for pred in pred_answers]
    gold_tokens_list = [tokenize_text(gold) for gold in gold_answer_set]
    
    # For each predicted answer, compute F1 against each gold answer
    for pred_tokens in pred_tokens_list:
        for gold_tokens in gold_tokens_list:
            f1 = compute_f1_score(pred_tokens, gold_tokens)
            max_f1 = max(max_f1, f1)
    
    return max_f1


def normalize_text(text: str) -> str:
    """Backward-compat alias using CoQA-like normalization for EM."""
    return _normalize_answer(text or "")


def compute_exact_match(pred: str, gold: str) -> float:
    """Compute exact match (1.0/0.0) after normalization."""
    return 1.0 if normalize_text(pred) == normalize_text(gold) else 0.0


def compute_max_em_for_answer_set(pred_answers: List[str], gold_answer_set: List[str]) -> float:
    """Max exact match score between any prediction and any gold in the set."""
    if not pred_answers or not gold_answer_set:
        return 0.0
    max_em = 0.0
    for pred in pred_answers:
        for gold in gold_answer_set:
            em = compute_exact_match(pred, gold)
            if em > max_em:
                max_em = em
                if max_em == 1.0:
                    return 1.0
    return max_em


def _build_pred_to_set_scores_f1(pred_answers: List[str], gold_answer_sets: List[List[str]]) -> np.ndarray:
    """Build a matrix of scores where score[i, j] = max F1(pred_i, any gold in set_j)."""
    pred_tokens_list = [tokenize_text(p) for p in pred_answers]
    gold_tokens_sets: List[List[List[str]]] = [[tokenize_text(g) for g in gold_set] for gold_set in gold_answer_sets]
    num_pred = len(pred_answers)
    num_sets = len(gold_answer_sets)
    scores = np.zeros((num_pred, num_sets), dtype=float)
    for i, pred_tokens in enumerate(pred_tokens_list):
        for j, gold_tokens_list in enumerate(gold_tokens_sets):
            best = 0.0
            for gold_tokens in gold_tokens_list:
                best = max(best, compute_f1_score(pred_tokens, gold_tokens))
                if best == 1.0:
                    break
            scores[i, j] = best
    return scores


def _build_pred_to_set_scores_em(pred_answers: List[str], gold_answer_sets: List[List[str]]) -> np.ndarray:
    """Build a matrix of scores where score[i, j] = max EM(pred_i, any gold in set_j)."""
    num_pred = len(pred_answers)
    num_sets = len(gold_answer_sets)
    scores = np.zeros((num_pred, num_sets), dtype=float)
    for i, pred in enumerate(pred_answers):
        for j, gold_set in enumerate(gold_answer_sets):
            best = 0.0
            for gold in gold_set:
                best = max(best, compute_exact_match(pred, gold))
                if best == 1.0:
                    break
            scores[i, j] = best
    return scores


def _greedy_best_unique_assignment(scores: np.ndarray) -> List[Tuple[int, int, float]]:
    """
    Greedy maximum-weight unique assignment on a score matrix.
    Returns list of (pred_idx, set_idx, score).
    """
    if scores.size == 0:
        return []
    assignments: List[Tuple[int, int, float]] = []
    # Create list of all pairs with scores
    pairs: List[Tuple[float, int, int]] = []
    num_pred, num_sets = scores.shape
    for i in range(num_pred):
        for j in range(num_sets):
            if scores[i, j] > 0.0:
                pairs.append((scores[i, j], i, j))
    # Sort descending by score
    pairs.sort(key=lambda x: x[0], reverse=True)
    used_pred = set()
    used_sets = set()
    for score, i, j in pairs:
        if i in used_pred or j in used_sets:
            continue
        assignments.append((i, j, float(score)))
        used_pred.add(i)
        used_sets.add(j)
        if len(used_pred) == num_pred or len(used_sets) == num_sets:
            break
    return assignments


def _hungarian_best_unique_assignment(scores: np.ndarray) -> List[Tuple[int, int, float]]:
    """
    Maximum-weight unique assignment using Hungarian algorithm (if SciPy available).
    Returns list of (pred_idx, set_idx, score).
    """
    if scores.size == 0 or linear_sum_assignment is None:
        return []
    # Convert to minimization problem to maximize scores
    # Scores are in [0,1]; use cost = 1 - score
    cost = 1.0 - scores
    row_ind, col_ind = linear_sum_assignment(cost)
    assignments: List[Tuple[int, int, float]] = []
    for i, j in zip(row_ind, col_ind):
        assignments.append((int(i), int(j), float(scores[i, j])))
    return assignments


# ===== SBERT similarity utilities =====
_SBERT_MODEL_CACHE: Optional[object] = None


def _get_sbert_model(model_name: Optional[str] = None):
    """Lazily load and cache a SentenceTransformer model if available."""
    global _SBERT_MODEL_CACHE
    if SentenceTransformer is None:
        return None
    if _SBERT_MODEL_CACHE is None:
        name = model_name or "all-MiniLM-L6-v2"
        try:
            _SBERT_MODEL_CACHE = SentenceTransformer(name)
        except Exception:
            _SBERT_MODEL_CACHE = None
    return _SBERT_MODEL_CACHE


def _build_pred_to_set_scores_sbert(pred_answers: List[str], gold_answer_sets: List[List[str]], model_name: Optional[str] = None) -> np.ndarray:
    """Build P×S matrix of cosine similarities using SBERT embeddings (max within each group).

    Each cell (i, j) is the maximum cosine similarity between prediction i and any string in gold group j.
    Returns an empty (0, 0) array if SBERT is unavailable.
    """
    num_pred = len(pred_answers)
    num_sets = len(gold_answer_sets)
    if num_pred == 0 or num_sets == 0:
        return np.zeros((num_pred, num_sets), dtype=float)
    model = _get_sbert_model(model_name)
    if model is None:
        return np.zeros((num_pred, num_sets), dtype=float)

    # Flatten gold strings and remember group spans
    gold_flat: List[str] = []
    group_spans: List[Tuple[int, int]] = []  # (start, end) for each group in gold_flat
    cursor = 0
    for grp in gold_answer_sets:
        cleaned = [s for s in grp if isinstance(s, str) and s.strip()]
        gold_flat.extend(cleaned)
        start = cursor
        end = cursor + len(cleaned)
        group_spans.append((start, end))
        cursor = end

    # If all groups empty, return zeros
    if cursor == 0:
        return np.zeros((num_pred, num_sets), dtype=float)

    # Encode and L2-normalize embeddings; cosine is dot product
    try:
        pred_emb = model.encode(pred_answers, normalize_embeddings=True, show_progress_bar=False)
        gold_emb = model.encode(gold_flat, normalize_embeddings=True, show_progress_bar=False)
    except Exception:
        return np.zeros((num_pred, num_sets), dtype=float)

    # Similarity matrix P×G
    sim_pg = pred_emb @ gold_emb.T  # type: ignore

    scores = np.zeros((num_pred, num_sets), dtype=float)
    for j, (start, end) in enumerate(group_spans):
        if end > start:
            # max over group's strings
            scores[:, j] = sim_pg[:, start:end].max(axis=1)
        else:
            scores[:, j] = 0.0
    return scores


def evaluate_abgcoqa_prediction(pred_answers: List[str], gold_answer_sets: List[List[str]], unique_pred: bool = False, unique_gold: bool = False) -> Dict[str, Any]:
    """
    Evaluate a single Abg-CoQA prediction against gold answer sets.
    
    Args:
        pred_answers: List of predicted answers
        gold_answer_sets: List of answer sets, where each set contains multiple gold answers
        
    Returns:
        Dictionary containing evaluation metrics
    """
    if not gold_answer_sets:
        return {
            "f1_scores": [],
            "max_f1_per_set": [],
            "macro_avg_f1": 0.0,
            # Precision-like (per-pred) counterparts
            "max_f1_per_pred": [],
            "macro_avg_f1_pred": 0.0,
            "all_sets_found": False,
            # Exact match-based metrics
            "em_scores": [],
            "max_em_per_set": [],
            "macro_avg_em": 0.0,
            "max_em_per_pred": [],
            "macro_avg_em_pred": 0.0,
            "all_sets_found_em": False,
            # Non-overlapping assignment-based metrics
            "nonoverlap_f1_per_set": [],
            "nonoverlap_macro_avg_f1": 0.0,
            "nonoverlap_f1_per_pred": [],
            "nonoverlap_macro_avg_f1_pred": 0.0,
            "nonoverlap_em_per_set": [],
            "nonoverlap_macro_avg_em": 0.0,
            # Hungarian (if SciPy available)
            "hungarian_nonoverlap_f1_per_set": [],
            "hungarian_nonoverlap_macro_avg_f1": 0.0,
            "hungarian_nonoverlap_f1_per_pred": [],
            "hungarian_nonoverlap_macro_avg_f1_pred": 0.0,
            "hungarian_nonoverlap_em_per_set": [],
            "hungarian_nonoverlap_macro_avg_em": 0.0,
            # SBERT similarity metrics (cosine), analogous to F1/EM families
            "sbert_max_sim_per_set": [],
            "sbert_macro_avg_sim": 0.0,
            "sbert_max_sim_per_pred": [],
            "sbert_macro_avg_sim_pred": 0.0,
            "sbert_nonoverlap_sim_per_set": [],
            "sbert_nonoverlap_macro_avg_sim": 0.0,
            "sbert_nonoverlap_sim_per_pred": [],
            "sbert_nonoverlap_macro_avg_sim_pred": 0.0,
            "sbert_hungarian_nonoverlap_sim_per_set": [],
            "sbert_hungarian_nonoverlap_macro_avg_sim": 0.0,
            "sbert_hungarian_nonoverlap_sim_per_pred": [],
            "sbert_hungarian_nonoverlap_macro_avg_sim_pred": 0.0,
            # Ambiguity detection (based on unique predicted strings)
            "num_unique_pred": 0,
            "ambiguous_pred": False,
            "unambiguous_pred": False,
            # EM-based retrieval-style metrics
            "em_num_sets_matched": 0,
            "em_recall": 0.0,
            "em_precision": 0.0,
            "em_all_sets_found": False,
            "em_single_coverage": False,
            "num_sets": 0,
            "num_predicted": len(pred_answers)
        }
    
    # Optional de-duplication (order-preserving) on preprocessed inputs
    def _dedup(values: List[str]) -> List[str]:
        seen = set()
        out: List[str] = []
        for v in values:
            if v not in seen:
                seen.add(v)
                out.append(v)
        return out

    if unique_pred and pred_answers:
        pred_answers = _dedup([s for s in pred_answers if isinstance(s, str)])
    if unique_gold and gold_answer_sets:
        new_sets: List[List[str]] = []
        for grp in gold_answer_sets:
            if not isinstance(grp, list):
                continue
            cleaned = [s for s in grp if isinstance(s, str) and s]
            new_sets.append(_dedup(cleaned))
        gold_answer_sets = new_sets

    f1_scores = []
    max_f1_per_set = []
    em_scores = []
    max_em_per_set = []
    
    # For each answer set, compute the maximum F1 score
    for gold_set in gold_answer_sets:
        max_f1 = compute_max_f1_for_answer_set(pred_answers, gold_set)
        max_f1_per_set.append(max_f1)
        f1_scores.append(max_f1)
        max_em = compute_max_em_for_answer_set(pred_answers, gold_set)
        max_em_per_set.append(max_em)
        em_scores.append(max_em)
    
    # Compute macro-average F1
    macro_avg_f1 = np.mean(f1_scores) if f1_scores else 0.0
    macro_avg_em = np.mean(em_scores) if em_scores else 0.0
    
    # Check if all sets were found (F1 > 0 for each set)
    all_sets_found = all(f1 > 0 for f1 in f1_scores)

    # Non-overlapping assignment across sets (unique prediction per set)
    f1_matrix = _build_pred_to_set_scores_f1(pred_answers, gold_answer_sets)
    em_matrix = _build_pred_to_set_scores_em(pred_answers, gold_answer_sets)
    f1_assignments = _greedy_best_unique_assignment(f1_matrix)
    em_assignments = _greedy_best_unique_assignment(em_matrix)

    # Build per-set arrays from assignments
    num_sets = len(gold_answer_sets)
    num_pred = len(pred_answers)
    nonoverlap_f1_per_set = [0.0] * num_sets
    for i, j, score in f1_assignments:
        nonoverlap_f1_per_set[j] = score
    nonoverlap_macro_avg_f1 = float(np.mean(nonoverlap_f1_per_set)) if num_sets > 0 else 0.0

    # Build per-pred arrays from assignments (precision-like non-overlap)
    nonoverlap_f1_per_pred = [0.0] * num_pred
    for i, j, score in f1_assignments:
        nonoverlap_f1_per_pred[i] = score
    nonoverlap_macro_avg_f1_pred = float(np.mean(nonoverlap_f1_per_pred)) if num_pred > 0 else 0.0

    nonoverlap_em_per_set = [0.0] * num_sets
    for i, j, score in em_assignments:
        nonoverlap_em_per_set[j] = score
    nonoverlap_macro_avg_em = float(np.mean(nonoverlap_em_per_set)) if num_sets > 0 else 0.0

    # Hungarian-based unique assignment (optional if SciPy present)
    hungarian_nonoverlap_f1_per_set: List[float] = [0.0] * num_sets
    hungarian_nonoverlap_macro_avg_f1: float = 0.0
    hungarian_nonoverlap_f1_per_pred: List[float] = [0.0] * num_pred
    hungarian_nonoverlap_macro_avg_f1_pred: float = 0.0
    hungarian_nonoverlap_em_per_set: List[float] = [0.0] * num_sets
    hungarian_nonoverlap_macro_avg_em: float = 0.0
    hungarian_nonoverlap_em_per_pred: List[float] = [0.0] * num_pred
    hungarian_nonoverlap_macro_avg_em_pred: float = 0.0
    if linear_sum_assignment is not None and num_sets > 0:
        f1_h_assignments = _hungarian_best_unique_assignment(f1_matrix)
        for i, j, score in f1_h_assignments:
            hungarian_nonoverlap_f1_per_set[j] = score
            hungarian_nonoverlap_f1_per_pred[i] = score
        hungarian_nonoverlap_macro_avg_f1 = float(np.mean(hungarian_nonoverlap_f1_per_set)) if num_sets > 0 else 0.0
        hungarian_nonoverlap_macro_avg_f1_pred = float(np.mean(hungarian_nonoverlap_f1_per_pred)) if num_pred > 0 else 0.0

        em_h_assignments = _hungarian_best_unique_assignment(em_matrix)
        for i, j, score in em_h_assignments:
            hungarian_nonoverlap_em_per_set[j] = score
            hungarian_nonoverlap_em_per_pred[i] = score
        hungarian_nonoverlap_macro_avg_em = float(np.mean(hungarian_nonoverlap_em_per_set)) if num_sets > 0 else 0.0
        hungarian_nonoverlap_macro_avg_em_pred = float(np.mean(hungarian_nonoverlap_em_per_pred)) if num_pred > 0 else 0.0

    # Precision-like (per-prediction) aggregation: for each prediction, take the
    # maximum score across all gold groups, then average over predictions
    max_f1_per_pred: List[float] = f1_matrix.max(axis=1).tolist() if f1_matrix.size > 0 else []
    macro_avg_f1_pred: float = float(np.mean(max_f1_per_pred)) if max_f1_per_pred else 0.0

    max_em_per_pred: List[float] = em_matrix.max(axis=1).tolist() if em_matrix.size > 0 else []
    macro_avg_em_pred: float = float(np.mean(max_em_per_pred)) if max_em_per_pred else 0.0

    # SBERT cosine similarity family (if available)
    sbert_matrix = _build_pred_to_set_scores_sbert(pred_answers, gold_answer_sets)
    sbert_max_sim_per_set: List[float] = sbert_matrix.max(axis=0).tolist() if sbert_matrix.size > 0 else []
    sbert_macro_avg_sim: float = float(np.mean(sbert_max_sim_per_set)) if sbert_max_sim_per_set else 0.0
    sbert_max_sim_per_pred: List[float] = sbert_matrix.max(axis=1).tolist() if sbert_matrix.size > 0 else []
    sbert_macro_avg_sim_pred: float = float(np.mean(sbert_max_sim_per_pred)) if sbert_max_sim_per_pred else 0.0

    # Non-overlap (greedy) for SBERT
    sbert_assignments = _greedy_best_unique_assignment(sbert_matrix)
    sbert_nonoverlap_sim_per_set = [0.0] * num_sets
    for i, j, score in sbert_assignments:
        sbert_nonoverlap_sim_per_set[j] = score
    sbert_nonoverlap_macro_avg_sim = float(np.mean(sbert_nonoverlap_sim_per_set)) if num_sets > 0 else 0.0
    sbert_nonoverlap_sim_per_pred = [0.0] * len(pred_answers)
    for i, j, score in sbert_assignments:
        sbert_nonoverlap_sim_per_pred[i] = score
    sbert_nonoverlap_macro_avg_sim_pred = float(np.mean(sbert_nonoverlap_sim_per_pred)) if len(pred_answers) > 0 else 0.0

    # Non-overlap (Hungarian) for SBERT, optional
    sbert_hungarian_nonoverlap_sim_per_set = [0.0] * num_sets
    sbert_hungarian_nonoverlap_macro_avg_sim: float = 0.0
    sbert_hungarian_nonoverlap_sim_per_pred = [0.0] * len(pred_answers)
    sbert_hungarian_nonoverlap_macro_avg_sim_pred: float = 0.0
    if linear_sum_assignment is not None and num_sets > 0:
        sbert_h_assignments = _hungarian_best_unique_assignment(sbert_matrix)
        for i, j, score in sbert_h_assignments:
            sbert_hungarian_nonoverlap_sim_per_set[j] = score
            sbert_hungarian_nonoverlap_sim_per_pred[i] = score
        sbert_hungarian_nonoverlap_macro_avg_sim = float(np.mean(sbert_hungarian_nonoverlap_sim_per_set)) if num_sets > 0 else 0.0
        sbert_hungarian_nonoverlap_macro_avg_sim_pred = float(np.mean(sbert_hungarian_nonoverlap_sim_per_pred)) if len(pred_answers) > 0 else 0.0

    # Group-level EM coverage (a group is covered if any exact match to any string in the group)
    group_covered = [False] * num_sets
    pred_matched_flags = [False] * len(pred_answers)
    for i, pred in enumerate(pred_answers):
        for j, gold_set in enumerate(gold_answer_sets):
            if any(compute_exact_match(pred, gold) == 1.0 for gold in gold_set):
                group_covered[j] = True
                pred_matched_flags[i] = True

    em_num_gold_matched = sum(1 for x in group_covered if x)
    em_recall = em_num_gold_matched / num_sets if num_sets > 0 else 0.0
    em_precision = (sum(1 for x in pred_matched_flags if x) / len(pred_answers)) if len(pred_answers) > 0 else 0.0
    em_all_sets_found = all(group_covered) if num_sets > 0 else False
    em_single_coverage = any(group_covered)
    # Backward-compatible flag name with stricter semantics
    all_sets_found_em = em_all_sets_found

    # Ambiguity detection: number of unique predicted strings (exact string equality)
    unique_preds = set(pred_answers)
    num_unique_pred = len(unique_preds)
    ambiguous_pred = True if num_unique_pred > 1 else False
    unambiguous_pred = True if num_unique_pred == 1 else False
    
    return {
        "f1_scores": f1_scores,
        "max_f1_per_set": max_f1_per_set,
        "macro_avg_f1": macro_avg_f1,
        # Precision-like (per-pred) counterparts
        "max_f1_per_pred": max_f1_per_pred,
        "macro_avg_f1_pred": macro_avg_f1_pred,
        "all_sets_found": all_sets_found,
        # EM counterparts
        "em_scores": em_scores,
        "max_em_per_set": max_em_per_set,
        "macro_avg_em": macro_avg_em,
        "max_em_per_pred": max_em_per_pred,
        "macro_avg_em_pred": macro_avg_em_pred,
        "all_sets_found_em": all_sets_found_em,
        # Non-overlapping assignment-based
        "nonoverlap_f1_per_set": nonoverlap_f1_per_set,
        "nonoverlap_macro_avg_f1": nonoverlap_macro_avg_f1,
        "nonoverlap_f1_per_pred": nonoverlap_f1_per_pred,
        "nonoverlap_macro_avg_f1_pred": nonoverlap_macro_avg_f1_pred,
        "nonoverlap_em_per_set": nonoverlap_em_per_set,
        "nonoverlap_macro_avg_em": nonoverlap_macro_avg_em,
        # Hungarian (if SciPy available)
        "hungarian_nonoverlap_f1_per_set": hungarian_nonoverlap_f1_per_set,
        "hungarian_nonoverlap_macro_avg_f1": hungarian_nonoverlap_macro_avg_f1,
        "hungarian_nonoverlap_f1_per_pred": hungarian_nonoverlap_f1_per_pred,
        "hungarian_nonoverlap_macro_avg_f1_pred": hungarian_nonoverlap_macro_avg_f1_pred,
        "hungarian_nonoverlap_em_per_set": hungarian_nonoverlap_em_per_set,
        "hungarian_nonoverlap_macro_avg_em": hungarian_nonoverlap_macro_avg_em,
        "hungarian_nonoverlap_em_per_pred": hungarian_nonoverlap_em_per_pred,
        "hungarian_nonoverlap_macro_avg_em_pred": hungarian_nonoverlap_macro_avg_em_pred,
        # SBERT cosine similarity family
        "sbert_max_sim_per_set": sbert_max_sim_per_set,
        "sbert_macro_avg_sim": sbert_macro_avg_sim,
        "sbert_max_sim_per_pred": sbert_max_sim_per_pred,
        "sbert_macro_avg_sim_pred": sbert_macro_avg_sim_pred,
        "sbert_nonoverlap_sim_per_set": sbert_nonoverlap_sim_per_set,
        "sbert_nonoverlap_macro_avg_sim": sbert_nonoverlap_macro_avg_sim,
        "sbert_nonoverlap_sim_per_pred": sbert_nonoverlap_sim_per_pred,
        "sbert_nonoverlap_macro_avg_sim_pred": sbert_nonoverlap_macro_avg_sim_pred,
        "sbert_hungarian_nonoverlap_sim_per_set": sbert_hungarian_nonoverlap_sim_per_set,
        "sbert_hungarian_nonoverlap_macro_avg_sim": sbert_hungarian_nonoverlap_macro_avg_sim,
        "sbert_hungarian_nonoverlap_sim_per_pred": sbert_hungarian_nonoverlap_sim_per_pred,
        "sbert_hungarian_nonoverlap_macro_avg_sim_pred": sbert_hungarian_nonoverlap_macro_avg_sim_pred,
        # Ambiguity detection
        "num_unique_pred": num_unique_pred,
        "ambiguous_pred": ambiguous_pred,
        "unambiguous_pred": unambiguous_pred,
        # EM-based retrieval-style (gold-level)
        "em_num_gold_matched": em_num_gold_matched,
        "em_recall": em_recall,
        "em_precision": em_precision,
        "em_all_sets_found": em_all_sets_found,
        "em_single_coverage": em_single_coverage,
        "num_sets": len(gold_answer_sets),
        "num_predicted": len(pred_answers)
    }


def run_eval_abgcoqa_with_dataset(dataset_entries: List[Dict], 
                                 pred_results: List[Dict],
                                 output_name: str = None,
                                 output_dir: str = None,
                                 verbose: bool = False,
                                 experiment_name: str = None,
                                 config: Dict = None) -> Dict[str, Any]:
    """
    Run Abg-CoQA evaluation on dataset entries and prediction results.
    
    Args:
        dataset_entries: List of processed dataset entries
        pred_results: List of prediction results
        output_name: Name for output files
        output_dir: Directory to save results
        verbose: Whether to show detailed examples
        experiment_name: Name of the experiment
        config: Configuration dictionary
        
    Returns:
        Dictionary containing evaluation results
    """
    if len(dataset_entries) != len(pred_results):
        raise ValueError(f"Mismatch between dataset entries ({len(dataset_entries)}) and predictions ({len(pred_results)})")
    
    all_metrics = []
    macro_avg_f1_scores = []
    macro_avg_em_scores = []
    macro_avg_f1_pred_scores = []
    macro_avg_em_pred_scores = []
    nonoverlap_macro_avg_f1_scores = []
    nonoverlap_macro_avg_f1_pred_scores = []
    hungarian_nonoverlap_macro_avg_f1_pred_scores = []
    hungarian_nonoverlap_macro_avg_f1_scores = []
    hungarian_nonoverlap_macro_avg_em_scores = []
    hungarian_nonoverlap_macro_avg_em_pred_scores = []
    sbert_macro_avg_sim_scores = []
    sbert_macro_avg_sim_pred_scores = []
    sbert_nonoverlap_macro_avg_sim_scores = []
    sbert_nonoverlap_macro_avg_sim_pred_scores = []
    sbert_hungarian_nonoverlap_macro_avg_sim_scores = []
    sbert_hungarian_nonoverlap_macro_avg_sim_pred_scores = []
    all_sets_found_flags = []
    all_sets_found_em_flags = []
    em_recalls = []
    em_precisions = []
    em_all_found_flags = []
    em_single_coverage_flags = []
    # Ambiguity aggregates
    ambiguous_flags = []
    unambiguous_flags = []
    ambig_correct_flags = []
    
    print(f"Evaluating {len(dataset_entries)} Abg-CoQA predictions...")

    
    for i, (entry, pred) in enumerate(zip(dataset_entries, pred_results)):
        # Extract gold answer sets from dataset entry (prefer gold_answers)
        gold_field = entry.get("gold_answers", entry.get("gold_sqls", []))
        if not gold_field:
            gold_field = [""]  # Placeholder, should rarely happen
        
        # Normalize to list of answer sets (List[List[str]])
        gold_answer_sets: List[List[str]] = []
        if isinstance(gold_field, list):
            for elem in gold_field:
                if isinstance(elem, list):
                    # Clean and filter
                    cleaned = [s.strip() for s in elem if isinstance(s, str) and s.strip()]
                    if cleaned:
                        gold_answer_sets.append(cleaned)
                elif isinstance(elem, str) and elem.strip():
                    gold_answer_sets.append([elem.strip()])
        elif isinstance(gold_field, str) and gold_field.strip():
            gold_answer_sets = [[gold_field.strip()]]
        else:
            gold_answer_sets = []
        
        # Extract predicted answers
        pred_answers = pred.get("pred_answers", [])
        if not pred_answers:
            # Fallback to pred_sqls if pred_answers not available
            pred_answers = pred.get("pred_sqls", [])
        # Clean predictions
        pred_answers = [p.strip() for p in pred_answers if isinstance(p, str) and p.strip()]
        
        # Evaluate this prediction

        metrics = evaluate_abgcoqa_prediction(pred_answers, gold_answer_sets)
        all_metrics.append(metrics)
        
        macro_avg_f1_scores.append(metrics["macro_avg_f1"])
        macro_avg_em_scores.append(metrics["macro_avg_em"])
        macro_avg_f1_pred_scores.append(metrics.get("macro_avg_f1_pred", 0.0))
        macro_avg_em_pred_scores.append(metrics.get("macro_avg_em_pred", 0.0))
        nonoverlap_macro_avg_f1_scores.append(metrics["nonoverlap_macro_avg_f1"])
        nonoverlap_macro_avg_f1_pred_scores.append(metrics.get("nonoverlap_macro_avg_f1_pred", 0.0))
        hungarian_nonoverlap_macro_avg_f1_scores.append(metrics.get("hungarian_nonoverlap_macro_avg_f1", 0.0))
        hungarian_nonoverlap_macro_avg_f1_pred_scores.append(metrics.get("hungarian_nonoverlap_macro_avg_f1_pred", 0.0))
        hungarian_nonoverlap_macro_avg_em_scores.append(metrics.get("hungarian_nonoverlap_macro_avg_em", 0.0))
        hungarian_nonoverlap_macro_avg_em_pred_scores.append(metrics.get("hungarian_nonoverlap_macro_avg_em_pred", 0.0))
        sbert_macro_avg_sim_scores.append(metrics.get("sbert_macro_avg_sim", 0.0))
        sbert_macro_avg_sim_pred_scores.append(metrics.get("sbert_macro_avg_sim_pred", 0.0))
        sbert_nonoverlap_macro_avg_sim_scores.append(metrics.get("sbert_nonoverlap_macro_avg_sim", 0.0))
        sbert_nonoverlap_macro_avg_sim_pred_scores.append(metrics.get("sbert_nonoverlap_macro_avg_sim_pred", 0.0))
        sbert_hungarian_nonoverlap_macro_avg_sim_scores.append(metrics.get("sbert_hungarian_nonoverlap_macro_avg_sim", 0.0))
        sbert_hungarian_nonoverlap_macro_avg_sim_pred_scores.append(metrics.get("sbert_hungarian_nonoverlap_macro_avg_sim_pred", 0.0))
        all_sets_found_flags.append(metrics["all_sets_found"])
        all_sets_found_em_flags.append(metrics["all_sets_found_em"])
        em_recalls.append(metrics["em_recall"])
        em_precisions.append(metrics["em_precision"])
        em_all_found_flags.append(metrics["em_all_sets_found"])
        em_single_coverage_flags.append(metrics["em_single_coverage"])
        ambiguous_flags.append(1.0 if metrics.get("ambiguous_pred") else 0.0)
        unambiguous_flags.append(1.0 if metrics.get("unambiguous_pred") else 0.0)

        # Ambiguity gold label: prefer explicit field if present; fallback to number of gold groups > 1
        ambiguous_gold = None
        if "is_ambiguous" in entry["metadata"]:
            ambiguous_gold = bool(entry["metadata"]["is_ambiguous"])
        else:
            ambiguous_gold = len(gold_answer_sets) > 1
        ambig_correct = 1.0 if bool(metrics.get("ambiguous_pred", False)) == bool(ambiguous_gold) else 0.0
        ambig_correct_flags.append(ambig_correct)
        
        # Show detailed examples if verbose
        if i < 5:  # Show first 5 examples
            print(f"\nExample {i+1}:")
            print(f"Question: {entry.get('question', 'N/A')}")
            print(f"Predicted answers: {pred_answers}")
            print(f"Gold answer sets: {gold_answer_sets}")
            print(f"F1 scores per set: {metrics['f1_scores']}")
            print(f"Macro-avg F1: {metrics['macro_avg_f1']:.4f}")
            print(f"Per-pred Macro-avg F1: {metrics['macro_avg_f1_pred']:.4f}")
            print(f"All sets found (F1>0): {metrics['all_sets_found']}")
            print(f"EM per set: {metrics['em_scores']}")
            print(f"Macro-avg EM: {metrics['macro_avg_em']:.4f}")
            print(f"Per-pred Macro-avg EM: {metrics['macro_avg_em_pred']:.4f}")
            print(f"All sets found (EM): {metrics['all_sets_found_em']}")
            print(f"Non-overlap F1 per set: {metrics['nonoverlap_f1_per_set']}")
            print(f"Non-overlap Macro-avg F1: {metrics['nonoverlap_macro_avg_f1']:.4f}")
            if metrics.get('hungarian_nonoverlap_f1_per_set'):
                print(f"Hungarian Non-overlap F1 per set: {metrics['hungarian_nonoverlap_f1_per_set']}")
                print(f"Hungarian Non-overlap Macro-avg F1: {metrics['hungarian_nonoverlap_macro_avg_f1']:.4f}")
            print(f"EM recall: {metrics['em_recall']:.4f}, precision: {metrics['em_precision']:.4f}, matched gold: {metrics['em_num_gold_matched']}")
    
    # Compute overall metrics
    overall_macro_avg_f1 = np.mean(macro_avg_f1_scores) if macro_avg_f1_scores else 0.0
    overall_macro_avg_em = np.mean(macro_avg_em_scores) if macro_avg_em_scores else 0.0
    overall_macro_avg_f1_pred = np.mean(macro_avg_f1_pred_scores) if macro_avg_f1_pred_scores else 0.0
    overall_macro_avg_em_pred = np.mean(macro_avg_em_pred_scores) if macro_avg_em_pred_scores else 0.0
    overall_nonoverlap_macro_avg_f1 = np.mean(nonoverlap_macro_avg_f1_scores) if nonoverlap_macro_avg_f1_scores else 0.0
    overall_nonoverlap_macro_avg_f1_pred = np.mean(nonoverlap_macro_avg_f1_pred_scores) if nonoverlap_macro_avg_f1_pred_scores else 0.0
    overall_hungarian_nonoverlap_macro_avg_f1 = np.mean(hungarian_nonoverlap_macro_avg_f1_scores) if hungarian_nonoverlap_macro_avg_f1_scores else 0.0
    overall_hungarian_nonoverlap_macro_avg_f1_pred = np.mean(hungarian_nonoverlap_macro_avg_f1_pred_scores) if hungarian_nonoverlap_macro_avg_f1_pred_scores else 0.0
    overall_hungarian_nonoverlap_macro_avg_em = np.mean(hungarian_nonoverlap_macro_avg_em_scores) if hungarian_nonoverlap_macro_avg_em_scores else 0.0
    overall_hungarian_nonoverlap_macro_avg_em_pred = np.mean(hungarian_nonoverlap_macro_avg_em_pred_scores) if hungarian_nonoverlap_macro_avg_em_pred_scores else 0.0
    overall_sbert_macro_avg_sim = np.mean(sbert_macro_avg_sim_scores) if sbert_macro_avg_sim_scores else 0.0
    overall_sbert_macro_avg_sim_pred = np.mean(sbert_macro_avg_sim_pred_scores) if sbert_macro_avg_sim_pred_scores else 0.0
    overall_sbert_nonoverlap_macro_avg_sim = np.mean(sbert_nonoverlap_macro_avg_sim_scores) if sbert_nonoverlap_macro_avg_sim_scores else 0.0
    overall_sbert_nonoverlap_macro_avg_sim_pred = np.mean(sbert_nonoverlap_macro_avg_sim_pred_scores) if sbert_nonoverlap_macro_avg_sim_pred_scores else 0.0
    overall_sbert_hungarian_nonoverlap_macro_avg_sim = np.mean(sbert_hungarian_nonoverlap_macro_avg_sim_scores) if sbert_hungarian_nonoverlap_macro_avg_sim_scores else 0.0
    overall_sbert_hungarian_nonoverlap_macro_avg_sim_pred = np.mean(sbert_hungarian_nonoverlap_macro_avg_sim_pred_scores) if sbert_hungarian_nonoverlap_macro_avg_sim_pred_scores else 0.0
    all_sets_found_rate = np.mean(all_sets_found_flags) if all_sets_found_flags else 0.0
    all_sets_found_em_rate = np.mean(all_sets_found_em_flags) if all_sets_found_em_flags else 0.0
    overall_em_recall = np.mean(em_recalls) if em_recalls else 0.0
    overall_em_precision = np.mean(em_precisions) if em_precisions else 0.0
    overall_em_f1 = (2 * overall_em_recall * overall_em_precision / (overall_em_recall + overall_em_precision)
                     if (overall_em_recall + overall_em_precision) > 0 else 0.0)
    overall_em_all_found_rate = np.mean(em_all_found_flags) if em_all_found_flags else 0.0
    overall_em_single_coverage_rate = np.mean(em_single_coverage_flags) if em_single_coverage_flags else 0.0
    overall_ambiguous_rate = np.mean(ambiguous_flags) if ambiguous_flags else 0.0
    overall_unambiguous_rate = np.mean(unambiguous_flags) if unambiguous_flags else 0.0
    ambiguity_accuracy = np.mean(ambig_correct_flags) if ambig_correct_flags else 0.0
    
    # Additional statistics
    num_examples = len(dataset_entries)
    num_with_predictions = sum(1 for pred in pred_results if pred.get("pred_answers") or pred.get("pred_sqls"))
    
    results = {
        "macro_avg_f1": overall_macro_avg_f1,
        "macro_avg_em": overall_macro_avg_em,
        "macro_avg_f1_pred": overall_macro_avg_f1_pred,
        "macro_avg_em_pred": overall_macro_avg_em_pred,
        "nonoverlap_macro_avg_f1": overall_nonoverlap_macro_avg_f1,
        "nonoverlap_macro_avg_f1_pred": overall_nonoverlap_macro_avg_f1_pred,
        "hungarian_nonoverlap_macro_avg_f1": overall_hungarian_nonoverlap_macro_avg_f1,
        "hungarian_nonoverlap_macro_avg_f1_pred": overall_hungarian_nonoverlap_macro_avg_f1_pred,
        "hungarian_nonoverlap_macro_avg_em": overall_hungarian_nonoverlap_macro_avg_em,
        "hungarian_nonoverlap_macro_avg_em_pred": overall_hungarian_nonoverlap_macro_avg_em_pred,
        "sbert_macro_avg_sim": overall_sbert_macro_avg_sim,
        "sbert_macro_avg_sim_pred": overall_sbert_macro_avg_sim_pred,
        "sbert_nonoverlap_macro_avg_sim": overall_sbert_nonoverlap_macro_avg_sim,
        "sbert_nonoverlap_macro_avg_sim_pred": overall_sbert_nonoverlap_macro_avg_sim_pred,
        "sbert_hungarian_nonoverlap_macro_avg_sim": overall_sbert_hungarian_nonoverlap_macro_avg_sim,
        "sbert_hungarian_nonoverlap_macro_avg_sim_pred": overall_sbert_hungarian_nonoverlap_macro_avg_sim_pred,
        "all_sets_found_rate": all_sets_found_rate,
        "all_sets_found_em_rate": all_sets_found_em_rate,
        "em_recall": overall_em_recall,
        "em_precision": overall_em_precision,
        "em_f1": overall_em_f1,
        "em_all_sets_found_rate": overall_em_all_found_rate,
        "em_single_coverage_rate": overall_em_single_coverage_rate,
        "num_examples": num_examples,
        "num_with_predictions": num_with_predictions,
        "coverage": num_with_predictions / num_examples if num_examples > 0 else 0.0,
        "ambiguous_rate": overall_ambiguous_rate,
        "unambiguous_rate": overall_unambiguous_rate,
        "ambiguity_accuracy": ambiguity_accuracy,
        "individual_metrics": all_metrics
    }
    
    # Save results if output directory specified
    if output_dir and output_name:
        import os
        from intentrl.utils.file_utils import FileUtils
        
        os.makedirs(output_dir, exist_ok=True)
        output_file = os.path.join(output_dir, f"{output_name}_abgcoqa_metric.json")
        FileUtils.dump_json(output_file, results)
        print(f"Abg-CoQA metrics saved to: {output_file}")
    
    print(f"\nAbg-CoQA Evaluation Results:")
    print(f"Macro-average F1: {overall_macro_avg_f1:.4f}")
    print(f"Macro-average EM: {overall_macro_avg_em:.4f}")
    print(f"Per-pred Macro-average F1 (precision-like): {overall_macro_avg_f1_pred:.4f}")
    print(f"Per-pred Macro-average EM (precision-like): {overall_macro_avg_em_pred:.4f}")
    print(f"Non-overlap Macro-average F1: {overall_nonoverlap_macro_avg_f1:.4f}")
    print(f"Non-overlap Per-pred Macro-average F1 (precision-like): {overall_nonoverlap_macro_avg_f1_pred:.4f}")
    if hungarian_nonoverlap_macro_avg_f1_scores:
        print(f"Hungarian Non-overlap Macro-average F1: {overall_hungarian_nonoverlap_macro_avg_f1:.4f}")
        print(f"Hungarian Non-overlap Per-pred Macro-average F1: {overall_hungarian_nonoverlap_macro_avg_f1_pred:.4f}")
    if sbert_macro_avg_sim_scores:
        print(f"SBERT Macro-average similarity (group-max): {overall_sbert_macro_avg_sim:.4f}")
        print(f"SBERT Per-pred Macro-average similarity: {overall_sbert_macro_avg_sim_pred:.4f}")
        print(f"SBERT Non-overlap Macro-average similarity: {overall_sbert_nonoverlap_macro_avg_sim:.4f}")
        print(f"SBERT Non-overlap Per-pred Macro-average similarity: {overall_sbert_nonoverlap_macro_avg_sim_pred:.4f}")
        if sbert_hungarian_nonoverlap_macro_avg_sim_scores:
            print(f"SBERT Hungarian Non-overlap Macro-average similarity: {overall_sbert_hungarian_nonoverlap_macro_avg_sim:.4f}")
            print(f"SBERT Hungarian Non-overlap Per-pred Macro-average similarity: {overall_sbert_hungarian_nonoverlap_macro_avg_sim_pred:.4f}")
    print(f"All sets found rate (F1>0): {all_sets_found_rate:.4f}")
    print(f"All sets found rate (EM): {all_sets_found_em_rate:.4f}")
    print(f"EM Recall: {overall_em_recall:.4f}, EM Precision: {overall_em_precision:.4f}, EM F1: {overall_em_f1:.4f}")
    print(f"EM All-Found rate: {overall_em_all_found_rate:.4f}, EM Single-Coverage rate: {overall_em_single_coverage_rate:.4f}")
    print(f"Ambiguous rate: {overall_ambiguous_rate:.4f}, Unambiguous rate: {overall_unambiguous_rate:.4f}")
    print(f"Ambiguity accuracy (pred vs gold): {ambiguity_accuracy:.4f}")

    # Markdown summary tables (compact, values-only rows)
    std_headers = [
        "F1 recall",
        "F1 precision",
        "EM recall",
        "EM precision",
        "EM F1-score",
        "EM single coverage",
        "EM all found",
        "SBERT recall",
        "SBERT precision",
    ]
    std_values = [
        overall_macro_avg_f1,
        overall_macro_avg_f1_pred,
        overall_macro_avg_em,
        overall_macro_avg_em_pred,
        overall_em_f1,
        overall_em_single_coverage_rate,
        overall_em_all_found_rate,
        overall_sbert_macro_avg_sim,
        overall_sbert_macro_avg_sim_pred,
    ]
    std_table = [
        "| " + " | ".join(std_headers) + " |",
        "|" + "|".join(["---"] * len(std_headers)) + "|",
        "| " + " | ".join([f"{v:.4f}" for v in std_values]) + " |",
    ]

    non_headers = [
        "non-overlap F1 recall",
        "non-overlap F1 precision",
        "non-overlap EM recall",
        "non-overlap EM precision",
        "non-overlap EM F1-score",
        "non-overlap EM single coverage",
        "non-overlap EM all found",
        "non-overlap SBERT recall",
        "non-overlap SBERT precision",
    ]
    non_values = [
        overall_hungarian_nonoverlap_macro_avg_f1,
        overall_hungarian_nonoverlap_macro_avg_f1_pred,
        overall_hungarian_nonoverlap_macro_avg_em,
        overall_hungarian_nonoverlap_macro_avg_em_pred,
        (2 * overall_hungarian_nonoverlap_macro_avg_em * overall_hungarian_nonoverlap_macro_avg_em_pred
         / (overall_hungarian_nonoverlap_macro_avg_em + overall_hungarian_nonoverlap_macro_avg_em_pred)
         if (overall_hungarian_nonoverlap_macro_avg_em + overall_hungarian_nonoverlap_macro_avg_em_pred) > 0 else 0.0),
        overall_em_single_coverage_rate,  # coverage unaffected by assignment
        overall_em_all_found_rate,        # coverage unaffected by assignment
        overall_sbert_hungarian_nonoverlap_macro_avg_sim,
        overall_sbert_hungarian_nonoverlap_macro_avg_sim_pred,
    ]
    non_table = [
        "| " + " | ".join(non_headers) + " |",
        "|" + "|".join(["---"] * len(non_headers)) + "|",
        "| " + " | ".join([f"{v:.4f}" for v in non_values]) + " |",
    ]

    print("\nMetrics (markdown table, non-overlap):\n" + "\n".join(non_table))
    print(f"Examples with predictions: {num_with_predictions}/{num_examples}")
    
    return results


# ========================= LLM-as-a-Judge evaluation =========================

def _build_judge_messages(template: str, question: str, gold_answer: str, output: str) -> List[Dict[str, str]]:
    content = template.format(question=question, gold_answer=gold_answer, output=output)
    return [{"role": "user", "content": content}]


def _call_judge_with_vllm_local(messages_list: List[List[Dict[str, str]]],
                                tokenizer: AutoTokenizer,
                                llm: LLM,
                                sampling_params: SamplingParams,
                                verbose: bool = False) -> List[str]:
    """Use provided local vLLM and tokenizer to run judge model in batch."""
    chat_prompts: List[str] = []
    for msgs in messages_list:
        prompt = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        chat_prompts.append(prompt)

    if verbose and chat_prompts:
        print("[Judge vLLM] Example prompt:\n" + chat_prompts[0][:500])

    outputs = llm.generate(chat_prompts, sampling_params=sampling_params)
    return [o.outputs[0].text.strip() if o.outputs and o.outputs[0].text else "" for o in outputs]


def run_eval_abgcoqa_llm_judge_with_dataset(dataset_entries: List[Dict],
                                            pred_results: List[Dict],
                                            output_name: Optional[str] = None,
                                            output_dir: Optional[str] = None,
                                            verbose: bool = False,
                                            experiment_name: Optional[str] = None,
                                            config: Optional[Dict] = None) -> Dict[str, Any]:
    """
    Evaluate Abg-CoQA predictions using an LLM-as-a-judge.

    For each sample, build all pairs (predicted answer, gold answer) across all gold answers
    and ask the judge prompt (local vLLM) whether the prediction is correct. Compute retrieval-style metrics:
      - recall: fraction of gold answers that are matched by at least one prediction
      - precision: fraction of predicted answers that match at least one gold answer
      - f1: harmonic mean of precision and recall
      - all_found: fraction of samples with recall == 1
      - single_coverage: fraction of samples with recall > 0

    Config requirements:
      - config.judge_prompt: Hydra node with fields {template, parse_function}
      - config.mode.judge_model: model name to use for the judge (local vLLM)
      - optional: config.mode.judge_max_tokens (default 32)
      - optional: config.mode.judge_temperature (default 0.0)
      - optional: config.mode.judge_top_p (default 1.0)
    """
    if len(dataset_entries) != len(pred_results):
        raise ValueError(f"Mismatch between dataset entries ({len(dataset_entries)}) and predictions ({len(pred_results)})")

    if config is None or not hasattr(config, 'judge_prompt') or not getattr(config, 'judge_prompt'):
        raise ValueError("judge_prompt config is required for abgcoqa_judge evaluation")

    # Read judge prompt pieces
    judge_prompt_cfg = config.judge_prompt
    template: str = getattr(judge_prompt_cfg, 'template', None) or judge_prompt_cfg.get('template')
    parse_function_name: str = getattr(judge_prompt_cfg, 'parse_function', None) or judge_prompt_cfg.get('parse_function')
    if not template:
        raise ValueError("judge_prompt.template is required")
    if not parse_function_name:
        parse_function_name = "extract_correctness"

    try:
        parse_function = ParseFunction(parse_function_name)
    except ValueError:
        parse_function = ParseFunction.EXTRACT_CORRECTNESS

    # Judge model (local vLLM) settings
    mode_cfg = getattr(config, 'mode', {})
    judge_model = getattr(mode_cfg, 'judge_model', None) or getattr(config, 'judge_model', None)
    if not judge_model:
        raise ValueError("mode.judge_model (or top-level judge_model) must be set for abgcoqa_judge evaluation")
    use_vllm_local = True  # Only local vLLM path is supported
    judge_max_tokens = int(getattr(mode_cfg, 'judge_max_tokens', 32) or 32)
    judge_temperature = float(getattr(mode_cfg, 'judge_temperature', 0.0) or 0.0)
    judge_top_p = float(getattr(mode_cfg, 'judge_top_p', 1.0) or 1.0)
    tensor_parallel_size = int(getattr(getattr(config, 'hardware', {}), 'gpu', {}).get('tensor_parallel_size', 1)) if hasattr(config, 'hardware') else 1
    gpu_memory_utilization = float(getattr(getattr(config, 'hardware', {}), 'gpu', {}).get('memory_utilization', 0.9)) if hasattr(config, 'hardware') else 0.9
    seed = int(getattr(getattr(config, 'experiment', {}), 'seed', 42)) if hasattr(config, 'experiment') else 42

    # Initialize judge tokenizer/LLM once
    tokenizer = AutoTokenizer.from_pretrained(judge_model, trust_remote_code=True)
    judge_sampling_params = SamplingParams(
        max_tokens=judge_max_tokens,
        temperature=judge_temperature,
        top_p=judge_top_p,
        seed=seed,
    )
    if tensor_parallel_size > 1:
        llm = LLM(
            model=judge_model,
            dtype="bfloat16",
            tensor_parallel_size=tensor_parallel_size,
            seed=seed,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=40000,
            trust_remote_code=True,
        )
    else:
        llm = LLM(
            model=judge_model,
            dtype="bfloat16",
            tensor_parallel_size=tensor_parallel_size,
            seed=seed,
            gpu_memory_utilization=gpu_memory_utilization,
            swap_space=32,
            enforce_eager=True,
            trust_remote_code=True,
        )

    prompt_parser = PromptParser()

    # Aggregates
    total_gold = 0
    total_pred = 0
    matched_gold_total = 0
    matched_pred_total = 0
    all_found_flags = []
    single_cov_flags = []
    details = []

    print(f"Evaluating {len(dataset_entries)} Abg-CoQA predictions with LLM judge (batched)...")

    # Collect all pairwise judge prompts across the dataset
    all_messages: List[List[Dict[str, str]]] = []
    pair_map: List[Tuple[int, int, int]] = []  # (sample_idx, pred_idx, gold_group_idx)

    # Per-sample storage for later aggregation
    per_sample_question: List[str] = []
    per_sample_gold_groups: List[List[List[str]]] = []
    per_sample_pred: List[List[str]] = []
    per_sample_gold_matched: List[List[bool]] = []
    per_sample_pred_matched: List[List[bool]] = []

    for i, (entry, pred) in enumerate(zip(dataset_entries, pred_results)):
        question = entry.get('question', '')
        per_sample_question.append(question)

        gold_field = entry.get("gold_answers", entry.get("gold_sqls", []))
        # Expect list of lists of strings; otherwise treat as empty
        if isinstance(gold_field, list) and gold_field and isinstance(gold_field[0], list):
            gold_groups: List[List[str]] = [[s.strip() for s in grp if isinstance(s, str) and s.strip()] for grp in gold_field]
            gold_groups = [grp for grp in gold_groups if grp]
        else:
            gold_groups = []

        pred_answers = pred.get("pred_answers", []) or pred.get("pred_sqls", []) or []
        pred_answers = [p.strip() for p in pred_answers if isinstance(p, str) and p.strip()]

        per_sample_gold_groups.append(gold_groups)
        per_sample_pred.append(pred_answers)

        num_gold = len(gold_groups)
        num_pred = len(pred_answers)
        total_gold += num_gold
        total_pred += num_pred

        per_sample_gold_matched.append([False] * num_gold)
        per_sample_pred_matched.append([False] * num_pred)

        if num_gold == 0 or num_pred == 0:
            continue

        for pi, pred_ans in enumerate(pred_answers):
            for gi, gold_group in enumerate(gold_groups):
                pair_map.append((i, pi, gi))
                all_messages.append(_build_judge_messages(template, question, json.dumps(gold_group), pred_ans))

    # Single vLLM call for all collected pairs
    responses: List[str] = []
    if all_messages:
        responses = _call_judge_with_vllm_local(
            messages_list=all_messages,
            tokenizer=tokenizer,
            llm=llm,
            sampling_params=judge_sampling_params,
            verbose=verbose,
        )

    # Parse and mark matches
    for (sample_idx, pi, gi), text in zip(pair_map, responses):
        parsed = prompt_parser.parse_response(text, parse_function)
        label = (parsed.answer_block or "").strip().lower()
        if label == 'correct':
            if gi < len(per_sample_gold_matched[sample_idx]):
                per_sample_gold_matched[sample_idx][gi] = True
            if pi < len(per_sample_pred_matched[sample_idx]):
                per_sample_pred_matched[sample_idx][pi] = True

    # Compute per-sample metrics
    for i in range(len(dataset_entries)):
        question = per_sample_question[i]
        gold_groups = per_sample_gold_groups[i]
        pred_answers = per_sample_pred[i]
        num_gold = len(gold_groups)
        num_pred = len(pred_answers)

        if num_gold == 0 or num_pred == 0:
            all_found_flags.append(0.0)
            single_cov_flags.append(0.0)
            details.append({
                "id": i,
                "question": question,
                "gold_answers": gold_groups,
                "pred_answers": pred_answers,
                "recall": 0.0,
                "precision": 0.0,
                "all_found": False,
                "single_coverage": False
            })
            continue

        matched_gold = sum(1 for x in per_sample_gold_matched[i] if x)
        matched_pred = sum(1 for x in per_sample_pred_matched[i] if x)
        matched_gold_total += matched_gold
        matched_pred_total += matched_pred

        recall_i = matched_gold / num_gold if num_gold > 0 else 0.0
        precision_i = matched_pred / num_pred if num_pred > 0 else 0.0
        all_found_i = 1.0 if recall_i == 1.0 else 0.0
        single_cov_i = 1.0 if recall_i > 0.0 else 0.0
        all_found_flags.append(all_found_i)
        single_cov_flags.append(single_cov_i)

        if i < 5:
            print(f"\n[Judge] Example {i+1}")
            print(f"Q: {question}")
            print(f"Pred: {pred_answers}")
            print(f"Gold groups: {gold_groups}")
            print(f"recall={recall_i:.3f}, precision={precision_i:.3f}, all_found={bool(all_found_i)}")

        details.append({
            "id": i,
            "question": question,
            "gold_answers": gold_groups,
            "pred_answers": pred_answers,
            "recall": recall_i,
            "precision": precision_i,
            "all_found": bool(all_found_i),
            "single_coverage": bool(single_cov_i)
        })

    # Aggregate
    recall = matched_gold_total / total_gold if total_gold > 0 else 0.0
    precision = matched_pred_total / total_pred if total_pred > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    all_found_rate = float(np.mean(all_found_flags)) if all_found_flags else 0.0
    single_coverage_rate = float(np.mean(single_cov_flags)) if single_cov_flags else 0.0

    results = {
        "recall": recall,
        "precision": precision,
        "f1_score": f1,
        "all_found": all_found_rate,
        "single_coverage": single_coverage_rate,
        "total_gold": total_gold,
        "total_pred": total_pred,
        "matched_gold": matched_gold_total,
        "matched_pred": matched_pred_total,
        "details": details
    }

    # Save results if requested
    if output_dir and output_name:
        import os
        from intentrl.utils.file_utils import FileUtils
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, f"{output_name}_abgcoqa_judge_metric.json")
        FileUtils.dump_json(out_path, results)
        print(f"Abg-CoQA LLM-judge metrics saved to: {out_path}")

    print("\nAbg-CoQA LLM-as-a-Judge Evaluation:")
    print(f"Recall: {recall:.4f} | Precision: {precision:.4f} | F1: {f1:.4f}")
    print(f"All-found rate: {all_found_rate:.4f} | Single-coverage rate: {single_coverage_rate:.4f}")

    # Markdown summary table for judge metrics (compact, values-only row)
    judge_headers = [
        "Judge recall",
        "Judge precision",
        "Judge F1-score",
        "Judge single coverage",
        "Judge all found",
    ]
    judge_values = [
        recall,
        precision,
        f1,
        single_coverage_rate,
        all_found_rate,
    ]
    judge_table = [
        "| " + " | ".join(judge_headers) + " |",
        "|" + "|".join(["---"] * len(judge_headers)) + "|",
        "| " + " | ".join([f"{v:.4f}" for v in judge_values]) + " |",
    ]
    print("\nJudge metrics (markdown table):\n" + "\n".join(judge_table))

    return results
