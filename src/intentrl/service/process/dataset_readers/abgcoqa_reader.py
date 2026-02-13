"""Reader for Abg-CoQA dataset."""

import json
from pathlib import Path
from typing import Dict, List, Any
from .base_reader import BaseDatasetReader, DatasetEntry, TaskType


class AbgCoQAReader(BaseDatasetReader):
	"""Reader for Abg-CoQA dataset.
	
	Expected directory layout:
	  base_path/
	    coqa_abg_train.json
	    coqa_abg_val.json
	    coqa_abg_test.json
	"""

	SPLIT_TO_FILE = {
		"train": "coqa_abg_train.json",
		"val": "coqa_abg_val.json",
		"dev": "coqa_abg_val.json",
		"test": "coqa_abg_test.json",
	}

	def __init__(self, base_path: str, split: str = "train", data_filter: str = "both", dedup_answer_sets: bool = True):
		self.base_path = Path(base_path)
		self.split = "dev" if split == "val" else split
		self.file_path = self.base_path / self.SPLIT_TO_FILE[self.split]
		self.data_filter = data_filter
		self.dedup_answer_sets = dedup_answer_sets

	def read(self) -> List[DatasetEntry]:
		"""Read and parse dataset into unified entries."""
		with open(self.file_path, "r") as f:
			data = json.load(f)
			items = data["data"] if isinstance(data, dict) and "data" in data else data

		entries: List[DatasetEntry] = []
		for item in items:
			story: str = item.get("story", "")
			if self.data_filter == "ambiguous_only" and item["ambiguity"] == "non_ambiguous":
				continue
			elif self.data_filter == "unambiguous_only" and item["ambiguity"] == "ambiguous":
				continue

			context_text = self._build_context_text(story, item.get("history_turns", []))
			question: str = item.get("target_turn", {}).get("question", "")
			outputs: List[Any] = self._extract_outputs(item)
			# Collect clarified answer objects (clr_ans) if present (ambiguous items)
			clar_answers_clr: List[str] = []
			try:
				ct = item.get("clarification_turn", {}) or {}
				for ans_obj in ct.get("answers", []) or []:
					val = ans_obj.get("clr_ans", "")
					if isinstance(val, str):
						val = val.strip()
						if val:
							clar_answers_clr.append(val)
			except Exception:
				clar_answers_clr = []

			entries.append(
				DatasetEntry(
					input_request=question,
					outputs=outputs,
					context={
						"context_text": context_text,
					},
					task_type=TaskType.PREFERENCE_LEARNING if isinstance(outputs, list) and len(outputs) > 1 else TaskType.TEXT_TO_SQL,
					metadata={
						"id": item.get("id", ""),
						"ambiguity": item.get("ambiguity", ""),
						"source": item.get("source", ""),
						"is_ambiguous": item["ambiguity"] == "ambiguous",
						"clarification_question": (item.get("clarification_turn", {}) or {}).get("question", ""),
						"clarification_answers_clr": clar_answers_clr,
					}
				)
			)

		return entries

	def get_context(self, context_id: str) -> Dict[str, Any]:
		# Not applicable for text context datasets; provided as interface requirement
		return {"context_text": context_id}

	def _build_context_text(self, story: str, history_turns: List[Dict[str, Any]]) -> str:
		parts: List[str] = []
		if story:
			parts.append("Story:")
			parts.append(story.strip())
		# Sort by turn_id if present to ensure chronological order
		try:
			sorted_turns = sorted(history_turns, key=lambda t: int(t.get("turn_id", 0)))
		except Exception:
			sorted_turns = history_turns
		parts.append("History of turns:")
		for turn in sorted_turns:
			q = turn.get("question", "").strip()
			a = turn.get("answer", "").strip()
			if q:
				parts.append(f"question: {q}")
			if a:
				parts.append(f"answer: {a}")
		return "\n".join(parts)

	def _extract_outputs(self, item: Dict[str, Any]) -> List[Any]:
		ambiguity = item.get("ambiguity", "non_ambiguous")
		if ambiguity == "non_ambiguous":
			ans = item.get("target_turn", {}).get("answer", "")
			return [[ans]] if ans != "" else [[]]
		
		# ambiguous: collect grouped answers from clarification turns
		answer_sets: List[List[str]] = []
		
		ct = item.get("clarification_turn", {}) or {}
		for a in ct.get("answers", []) or []:
			answer_list = []
			for k, v in a.items():
				if k.startswith("org_ans") and isinstance(v, str):
					val = v.strip()
					answer_list.append(val)

			answer_sets.append(list(set(answer_list)))
		# Optionally remove duplicate answer sets (exact duplicates)
		if self.dedup_answer_sets and answer_sets:
			seen: set = set()
			unique_sets: List[List[str]] = []
			for s in answer_sets:
				key = tuple(s)
				if key in seen:
					continue
				seen.add(key)
				unique_sets.append(s)
			return unique_sets
		return answer_sets
