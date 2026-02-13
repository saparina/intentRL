"""Reader for MMLU-Pro dataset (TIGER-Lab/MMLU-Pro).

This mirrors the structure expected by lm-evaluation-harness for MMLU-Pro:
- loads `TIGER-Lab/MMLU-Pro`
- keeps the original multiple-choice options list
- exposes the gold answer letter (A–J)
- keeps `cot_content` for few-shot CoT prompts
"""

from typing import Dict, List, Any

from .base_reader import BaseDatasetReader, DatasetEntry, TaskType


class MMLUProReader(BaseDatasetReader):
    """Reader for MMLU-Pro benchmark."""

    HF_DATASET_PATH = "TIGER-Lab/MMLU-Pro"

    def __init__(self, base_path: str, split: str = "test", data_filter: str = "both"):
        """
        Args:
            base_path: Passed through from DatasetProcessor; for MMLU-Pro we ignore it
                       and always use the HF dataset identifier.
            split: HF split to use (`test` for evaluation; `validation` for few-shot pool).
            data_filter: Unused, kept for interface compatibility.
        """
        self.base_path = base_path
        self.split = split
        self.data_filter = data_filter

    def read(self) -> List[DatasetEntry]:
        """Read and parse MMLU-Pro dataset into unified entries."""
        try:
            from datasets import load_dataset  # type: ignore
        except ImportError as e:
            raise ImportError(
                "The 'datasets' library is required to load MMLU-Pro. "
                "Install it with `pip install datasets`."
            ) from e

        ds = load_dataset(self.HF_DATASET_PATH, split=self.split)

        entries: List[DatasetEntry] = []

        for idx, doc in enumerate(ds):
            question = str(doc.get("question", "")).strip()
            options = list(doc.get("options", []))
            category = str(doc.get("category", "other"))

            # HF field `answer` is the letter or index depending on version; normalize to A–J.
            raw_answer = doc.get("answer")
            answer_letter = self._normalize_answer(raw_answer, len(options))

            # Optional CoT content used for few-shot prompts
            cot_content = str(doc.get("cot_content", "") or "").strip()

            # Build a human-readable options block like:
            # A. option_0
            # B. option_1
            option_letters = [chr(ord("A") + i) for i in range(min(len(options), 10))]
            options_block_lines = [
                f"{letter}. {opt}" for letter, opt in zip(option_letters, options)
            ]
            options_block = "\n".join(options_block_lines)

            context: Dict[str, Any] = {
                "options": options,
                "options_block": options_block,
                "cot_content": cot_content,
                "category": category,
            }

            entry = DatasetEntry(
                input_request=question,
                outputs=[answer_letter] if answer_letter else [],
                context=context,
                task_type=TaskType.TEXT_TO_SQL,
                metadata={
                    "sample_id": str(idx),
                    "is_ambiguous": False,
                    "task_type": "mcq",
                    "num_choices": len(options),
                    "subject": category,
                },
            )
            entries.append(entry)

        return entries

    def get_context(self, context_id: str) -> Dict[str, Any]:
        # No external context (like DB schemas) for MMLU-Pro.
        return {}

    @staticmethod
    def _normalize_answer(raw: Any, num_choices: int) -> str:
        """Normalize HF `answer` field to a single letter A–J."""
        if raw is None:
            return ""
        # If it's already a single letter
        if isinstance(raw, str) and raw.strip().upper() in "ABCDEFGHIJ":
            return raw.strip().upper()
        # If it's an index
        try:
            idx = int(raw)
        except Exception:
            return ""
        if 0 <= idx < min(num_choices, 10):
            return chr(ord("A") + idx)
        return ""

