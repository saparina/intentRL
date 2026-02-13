"""Reader for base MMLU dataset (cais/mmlu).

This mirrors the structure expected by lm-evaluation-harness for MMLU:

- loads `cais/mmlu` with the aggregated `all` configuration
- keeps the original multiple-choice options list
- exposes the gold answer letter (A–D) via outputs
"""

from typing import Dict, List, Any

from .base_reader import BaseDatasetReader, DatasetEntry, TaskType


class MMLUReader(BaseDatasetReader):
    """Reader for base MMLU benchmark."""

    HF_DATASET_PATH = "cais/mmlu"

    def __init__(self, base_path: str, split: str = "test", data_filter: str = "both"):
        """
        Args:
            base_path: Passed through from DatasetProcessor; for MMLU we ignore it
                       and always use the HF dataset identifier.
            split: HF split to use (`dev`, `validation`, `test`, `auxiliary_train`).
            data_filter: Unused, kept for interface compatibility.
        """
        self.base_path = base_path
        self.split = split
        self.data_filter = data_filter

    def read(self) -> List[DatasetEntry]:
        """Read and parse MMLU dataset into unified entries."""
        try:
            from datasets import load_dataset  # type: ignore
        except ImportError as e:
            raise ImportError(
                "The 'datasets' library is required to load MMLU. "
                "Install it with `pip install datasets`."
            ) from e

        # Use the aggregated "all" configuration across subjects.
        ds = load_dataset(self.HF_DATASET_PATH, "all", split=self.split)

        entries: List[DatasetEntry] = []

        for idx, doc in enumerate(ds):
            question = str(doc.get("question", "")).strip()
            choices = list(doc.get("choices", []))
            subject = str(doc.get("subject", "general"))

            # HF field `answer` is an index (0–3) pointing into `choices`.
            raw_answer = doc.get("answer")
            answer_letter = self._normalize_answer(raw_answer, len(choices))

            # Build a human-readable options block like:
            # A. choice_0
            # B. choice_1
            option_letters = [chr(ord("A") + i) for i in range(min(len(choices), 4))]
            options_block_lines = [
                f"{letter}. {opt}" for letter, opt in zip(option_letters, choices)
            ]
            options_block = "\n".join(options_block_lines)

            context: Dict[str, Any] = {
                "options": choices,
                "options_block": options_block,
                "subject": subject,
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
                    "num_choices": len(choices),
                    "subject": subject,
                },
            )
            entries.append(entry)

        return entries

    def get_context(self, context_id: str) -> Dict[str, Any]:
        # No external context (like DB schemas) for base MMLU.
        return {}

    @staticmethod
    def _normalize_answer(raw: Any, num_choices: int) -> str:
        """Normalize HF `answer` field (index) to a single letter A–D."""
        if raw is None:
            return ""
        try:
            idx = int(raw)
        except Exception:
            return ""
        if 0 <= idx < min(num_choices, 4):
            return chr(ord("A") + idx)
        return ""

