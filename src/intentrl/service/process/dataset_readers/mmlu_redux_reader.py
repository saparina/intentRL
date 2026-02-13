"""Reader for MMLU-Redux dataset (edinburgh-dawg/mmlu-redux).

MMLU-Redux is a manually re-annotated version of cais/mmlu that corrects
ground truth errors. This reader:

- loads `edinburgh-dawg/mmlu-redux` (or `mmlu-redux-2.0`)
- uses the corrected `correct_answer` field if available, otherwise falls back to `answer`
- keeps the original multiple-choice options list
- exposes the gold answer letter (A–D) via outputs
"""

from typing import Dict, List, Any

from .base_reader import BaseDatasetReader, DatasetEntry, TaskType


class MMLUReduxReader(BaseDatasetReader):
    """Reader for MMLU-Redux benchmark."""

    HF_DATASET_PATH = "edinburgh-dawg/mmlu-redux"

    def __init__(self, base_path: str, split: str = "test", data_filter: str = "both"):
        """
        Args:
            base_path: Passed through from DatasetProcessor; for MMLU-Redux we ignore it
                       and always use the HF dataset identifier.
            split: HF split to use (typically `test` for evaluation).
            data_filter: Unused, kept for interface compatibility.
        """
        self.base_path = base_path
        self.split = split
        self.data_filter = data_filter

    def read(self) -> List[DatasetEntry]:
        """Read and parse MMLU-Redux dataset into unified entries."""
        try:
            from datasets import load_dataset, get_dataset_config_names  # type: ignore
        except ImportError as e:
            raise ImportError(
                "The 'datasets' library is required to load MMLU-Redux. "
                "Install it with `pip install datasets`."
            ) from e

        # MMLU-Redux requires a config name (subject). We'll load all subjects and combine them.
        # Try v2.0 first (has all 57 subjects), then fall back to v1.0 (30 subjects)
        dataset_paths = ["edinburgh-dawg/mmlu-redux-2.0", "edinburgh-dawg/mmlu-redux"]
        all_entries: List[DatasetEntry] = []
        loaded_any = False

        for dataset_path in dataset_paths:
            try:
                # Get available configs (subjects)
                configs = get_dataset_config_names(dataset_path)
                if not configs:
                    continue
                
                # Load each subject's test split and combine
                for config_name in configs:
                    try:
                        ds = load_dataset(dataset_path, config_name, split=self.split)
                        if ds:
                            loaded_any = True
                            # Process entries from this subject
                            for idx, doc in enumerate(ds):
                                question = str(doc.get("question", "")).strip()
                                choices = list(doc.get("choices", []))
                                subject = str(doc.get("subject", config_name))

                                # Prefer corrected answer if available, otherwise use original answer
                                correct_answer = doc.get("correct_answer")
                                original_answer = doc.get("answer")
                                
                                # Use corrected answer if present and valid, otherwise fall back to original
                                raw_answer = correct_answer if correct_answer is not None else original_answer
                                answer_letter = self._normalize_answer(raw_answer, len(choices))

                                # Build a human-readable options block like:
                                # A. choice_0
                                # B. choice_1
                                option_letters = [chr(ord("A") + i) for i in range(min(len(choices), 4))]
                                options_block_lines = [
                                    f"{letter}. {opt}" for letter, opt in zip(option_letters, choices)
                                ]
                                options_block = "\n".join(options_block_lines)

                                # Store Redux-specific metadata if available
                                error_type = doc.get("error_type", "")
                                potential_reason = doc.get("potential_reason", "")
                                source = doc.get("source", "")

                                context: Dict[str, Any] = {
                                    "options": choices,
                                    "options_block": options_block,
                                    "subject": subject,
                                    "error_type": error_type,
                                    "potential_reason": potential_reason,
                                    "source": source,
                                }

                                entry = DatasetEntry(
                                    input_request=question,
                                    outputs=[answer_letter] if answer_letter else [],
                                    context=context,
                                    task_type=TaskType.TEXT_TO_SQL,
                                    metadata={
                                        "sample_id": f"{config_name}_{idx}",
                                        "is_ambiguous": False,
                                        "task_type": "mcq",
                                        "num_choices": len(choices),
                                        "subject": subject,
                                        "error_type": error_type,
                                        "uses_corrected_answer": correct_answer is not None,
                                    },
                                )
                                all_entries.append(entry)
                    except Exception:
                        # Skip this config if it fails (e.g., split doesn't exist)
                        continue
                
                # If we successfully loaded from this dataset path, break
                if loaded_any:
                    break
                    
            except Exception:
                # Try next dataset path
                continue

        if not loaded_any:
            raise ValueError(
                f"Failed to load MMLU-Redux dataset. "
                f"Tried both 'edinburgh-dawg/mmlu-redux' and 'edinburgh-dawg/mmlu-redux-2.0'. "
                f"Could not load any subjects from the '{self.split}' split."
            )

        return all_entries

        entries: List[DatasetEntry] = []

        for idx, doc in enumerate(ds):
            question = str(doc.get("question", "")).strip()
            choices = list(doc.get("choices", []))
            subject = str(doc.get("subject", "general"))

            # Prefer corrected answer if available, otherwise use original answer
            correct_answer = doc.get("correct_answer")
            original_answer = doc.get("answer")
            
            # Use corrected answer if present and valid, otherwise fall back to original
            raw_answer = correct_answer if correct_answer is not None else original_answer
            answer_letter = self._normalize_answer(raw_answer, len(choices))

            # Build a human-readable options block like:
            # A. choice_0
            # B. choice_1
            option_letters = [chr(ord("A") + i) for i in range(min(len(choices), 4))]
            options_block_lines = [
                f"{letter}. {opt}" for letter, opt in zip(option_letters, choices)
            ]
            options_block = "\n".join(options_block_lines)

            # Store Redux-specific metadata if available
            error_type = doc.get("error_type", "")
            potential_reason = doc.get("potential_reason", "")
            source = doc.get("source", "")

            context: Dict[str, Any] = {
                "options": choices,
                "options_block": options_block,
                "subject": subject,
                "error_type": error_type,
                "potential_reason": potential_reason,
                "source": source,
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
                    "error_type": error_type,
                    "uses_corrected_answer": correct_answer is not None,
                },
            )
            entries.append(entry)

        return entries

    def get_context(self, context_id: str) -> Dict[str, Any]:
        # No external context (like DB schemas) for MMLU-Redux.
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
