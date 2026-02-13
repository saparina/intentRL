"""Multiple-choice (MCQ) metrics for GPQA / MMLU-style evaluation.

We mirror lm-evaluation-harness' semantics as closely as practical:
- treat each item as correct (1) or incorrect (0) based on the extracted answer
- compute accuracy as the mean over items (equivalent to lm-eval's ``acc``)

This module operates on:
- dataset_entries: list of DatasetEntry-like objects
- pred_results: list of dicts from our inference JSON (with ``pred_answers``)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from collections import defaultdict


def _extract_pred_answer(pred: Dict[str, Any]) -> str:
    """Get the model's MCQ answer letter from a prediction dict."""
    # Preferred: explicit parsed answers from prompt_parser
    if "pred_answers" in pred and pred["pred_answers"]:
        ans = str(pred["pred_answers"][0]).strip()
        # Accept forms like "(A)" or "A"
        if len(ans) == 3 and ans.startswith("(") and ans.endswith(")"):
            return ans[1].upper()
        if len(ans) == 1:
            return ans.upper()
        return ans.upper()

    # Fallback: first response, upper-cased (parsers should normally populate pred_answers)
    if "responses" in pred and pred["responses"]:
        txt = str(pred["responses"][0]).upper()
        # Look for (A)–(Z) in text
        import re

        m = re.search(r"\(([A-Z])\)", txt)
        if m:
            return m.group(1)
        m2 = re.search(r"\b([A-Z])\b", txt)
        if m2:
            return m2.group(1)

    return ""


def compute_mcq_accuracy(
    dataset_entries: List[Any],
    pred_results: List[Dict[str, Any]],
    verbose: bool = False,
) -> Dict[str, Any]:
    """Compute simple accuracy for MCQ tasks."""
    if not dataset_entries or not pred_results:
        return {"accuracy": 0.0, "total": 0, "correct": 0}

    # Map predictions by stringified id/sample_id
    pred_lookup: Dict[str, Dict[str, Any]] = {}
    for pred in pred_results:
        pid = str(pred.get("id", pred.get("sample_id", "")))
        pred_lookup[pid] = pred

    total = 0
    correct = 0
    per_subject = defaultdict(lambda: {"correct": 0, "total": 0})
    incorrect_examples: List[Dict[str, Any]] = []

    for idx, entry in enumerate(dataset_entries):
        # Gold answer letter (normalize "(A)" / "A" → "A")
        gold_list = getattr(entry, "outputs", []) or []
        if not gold_list:
            continue
        gold_raw = str(gold_list[0]).strip()
        if len(gold_raw) == 3 and gold_raw.startswith("(") and gold_raw.endswith(")"):
            gold = gold_raw[1].upper()
        else:
            gold = gold_raw.upper()

        sid = str(getattr(entry, "metadata", {}).get("sample_id", idx))
        pred = pred_lookup.get(sid, pred_lookup.get(str(idx), {}))
        pred_ans = _extract_pred_answer(pred)

        is_correct = (pred_ans == gold)
        total += 1
        if is_correct:
            correct += 1

        subject = "general"
        if getattr(entry, "metadata", None):
            subject = entry.metadata.get("subject", "general")
        per_subject[subject]["total"] += 1
        if is_correct:
            per_subject[subject]["correct"] += 1

        if verbose and not is_correct:
            q = getattr(entry, "input_request", "")
            incorrect_examples.append(
                {
                    "id": sid,
                    "subject": subject,
                    "gold": gold,
                    "pred": pred_ans,
                    "question": (q[:200] + "...") if len(q) > 200 else q,
                }
            )

    acc = correct / total if total > 0 else 0.0
    per_subject_acc = {
        s: {
            "accuracy": (st["correct"] / st["total"] if st["total"] > 0 else 0.0),
            "correct": st["correct"],
            "total": st["total"],
        }
        for s, st in per_subject.items()
    }

    results: Dict[str, Any] = {
        "accuracy": acc,
        "correct": correct,
        "total": total,
        "per_subject": per_subject_acc,
    }

    if verbose:
        print("\n=== MCQ Accuracy ===")
        print(f"Overall: {acc:.4f} ({correct}/{total})")
        print("Per-subject:")
        for s, st in sorted(per_subject_acc.items(), key=lambda x: -x[1]["accuracy"]):
            print(f"  {s}: {st['accuracy']:.4f} ({st['correct']}/{st['total']})")
        if incorrect_examples:
            n = min(5, len(incorrect_examples))
            print(f"\nSample incorrect predictions ({n}/{len(incorrect_examples)}):")
            for ex in incorrect_examples[:n]:
                print(
                    f"  ID {ex['id']} [{ex['subject']}]: gold={ex['gold']}, pred={ex['pred']}"
                )
                print(f"    Q: {ex['question']}")

    return results


def run_eval_mcq_accuracy_with_dataset(
    dataset_entries: List[Any],
    pred_results: List[Dict[str, Any]],
    output_name: Optional[str] = None,
    output_dir: Optional[str] = None,
    verbose: bool = False,
    experiment_name: Optional[str] = None,
    config: Any = None,
) -> Dict[str, Any]:
    """Wrapper used from `run_metric.run_metric`."""
    import json
    import os

    results = compute_mcq_accuracy(dataset_entries, pred_results, verbose=verbose)

    if output_dir and output_name:
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, f"mcq_accuracy_{output_name}.json")
        payload = {
            "metrics": results,
            "experiment_name": experiment_name,
            "config": None,
        }
        try:
            # Config can be a Hydra object; we don't rely on its exact structure here.
            payload["config"] = str(config) if config is not None else None
        except Exception:
            pass
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"MCQ accuracy results saved to: {out_path}")

    return results

