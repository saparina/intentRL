"""Reader for GSM8K dataset (openai/gsm8k).

This mirrors the structure used in lm-evaluation-harness for GSM8K-style
evaluation, but in a simpler, free-form QA setting:

- loads the HF dataset `openai/gsm8k` (configuration `main`)
- uses the natural-language `question` as input_request
- extracts the final numeric/text answer from the `answer` field
  (everything after the last '#### ' marker)

Downstream, we treat this as a supervised QA task where the gold output is
the final answer string. Metrics (e.g., mcq_accuracy) compare the parsed
model answer string against this gold string exactly.
"""

from typing import Dict, List, Any
import re

from .base_reader import BaseDatasetReader, DatasetEntry, TaskType


class GSM8KReader(BaseDatasetReader):
    """Reader for GSM8K benchmark."""

    HF_DATASET_PATH = "openai/gsm8k"

    def __init__(self, base_path: str, split: str = "test", data_filter: str = "both"):
        """
        Args:
            base_path: Passed through from DatasetProcessor; for GSM8K we ignore it
                       and always use the HF dataset identifier.
            split: HF split to use ("train" or "test").
            data_filter: Unused, kept for interface compatibility.
        """
        self.base_path = base_path
        self.split = split
        self.data_filter = data_filter

    def read(self) -> List[DatasetEntry]:
        """Read and parse GSM8K dataset into unified entries."""
        try:
            from datasets import load_dataset  # type: ignore
        except ImportError as e:
            raise ImportError(
                "The 'datasets' library is required to load GSM8K. "
                "Install it with `pip install datasets`."
            ) from e

        # Use the standard "main" configuration.
        ds = load_dataset(self.HF_DATASET_PATH, "main", split=self.split)

        entries: List[DatasetEntry] = []

        for idx, doc in enumerate(ds):
            question = str(doc.get("question", "")).strip()
            full_answer = str(doc.get("answer", "")).strip()

            # Extract the final numeric/text answer after the last '#### ' marker.
            # Example answer format:
            #   "We compute ...\n#### 42"
            final_answer = self._extract_final_answer(full_answer)

            context: Dict[str, Any] = {
                "answer_explanation": full_answer,
            }

            entry = DatasetEntry(
                input_request=question,
                outputs=[final_answer] if final_answer else [],
                context=context,
                # We reuse TEXT_TO_SQL as the generic supervised QA task type;
                # downstream MCQ/QA metrics will ignore this field.
                task_type=TaskType.TEXT_TO_SQL,
                metadata={
                    "sample_id": str(idx),
                    "is_ambiguous": False,
                    "task_type": "gsm8k",
                    "subject": "gsm8k",
                },
            )
            entries.append(entry)

        return entries

    def get_context(self, context_id: str) -> Dict[str, Any]:
        # GSM8K has no separate context lookup; return empty.
        return {}

    @staticmethod
    def _extract_final_answer(answer: str) -> str:
        """Extract the final answer string from GSM8K's full solution text.

        The dataset encodes the final answer after a '#### ' marker, e.g.:
            "... reasoning ...\n#### 72"
        """
        if not answer:
            return ""
        # Take the last occurrence of '#### ' to be safe
        m = list(re.finditer(r"####\s*([^\n]+)", answer))
        if not m:
            return answer.strip()
        return m[-1].group(1).strip()

