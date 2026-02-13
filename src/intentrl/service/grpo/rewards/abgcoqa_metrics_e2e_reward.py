import json
import re
from typing import List, Literal, Optional, Tuple

from intentrl.metrics.abgcoqa_metrics import evaluate_abgcoqa_prediction
from intentrl.utils.prompt_parser import PromptParser


class AbgCoQAMetricsE2EReward:
    # Pattern for detecting Interpretation 1 header (matches the one in prompt_parser.py)
    INTERP1_PATTERN = re.compile(
        r'(?im)(?:\*\*|__)?\s*(?:Interpretation|Interpreation)\s*1\s*(?:\([^)]+\))?\s*[:\-\.]?\s*(?:\*\*|__)?'
    )
    
    # Parse functions that use no-xml format (Interpretation 1 header instead of <answer> tags)
    NO_XML_PARSE_FUNCTIONS = {"extract_from_interpretation1_onward"}

    def __init__(self, batch_size: int = 64, verbose: bool = False, max_interpretations: Optional[int] = None, check_answer_structure: bool = False, min_reasoning: Optional[int] = None, interpretations_extraction_mode: Literal["soft", "hard"] = "hard", interpretations_parse_function: Optional[str] = None, use_interpretations: bool = True):
        self.batch_size = batch_size
        self.verbose = verbose
        self.max_interpretations = max_interpretations
        self.check_answer_structure = check_answer_structure
        self.min_reasoning = min_reasoning
        self.interpretations_extraction_mode = interpretations_extraction_mode
        # # For ABG-CoQA E2E we want to extract both interpretations and answers from a single completion
        # self.interpretations_parse_function = interpretations_parse_function or "extract_interpretations_and_answers_from_xml_answer"

        self.use_interpretations = use_interpretations

        if use_interpretations:
            self.use_interpretations = True
            self.parse_function = interpretations_parse_function or "extract_interpretations_and_answers_from_xml_answer"
        else:
            self.use_interpretations = False
            self.parse_function = "extract_answers_from_xml_answer"
        
        self.prompt_parser = PromptParser()

    def _is_no_xml_template(self) -> bool:
        """Check if current parse function uses no-xml format."""
        return self.parse_function in self.NO_XML_PARSE_FUNCTIONS

    def _find_answer_region_start(self, content: str) -> int:
        """Find the start of the answer region based on template type.
        
        Returns:
            Start index of the answer region, or -1 if not found.
        """
        if self._is_no_xml_template():
            m = self.INTERP1_PATTERN.search(content)
            return m.start() if m else -1
        else:
            return content.find("<answer>")

    def _extract_reasoning_interps_and_answers(self, content: str) -> Tuple[str, List[str], List[str]]:
        """
        Extract reasoning (text before block), interpretations and short answers from a completion.
        Supports both XML templates (<answer>...</answer>) and no-xml templates (**Interpretation 1:**...).
        """
        reasoning_text = content.strip()
        interpretations: List[str] = []
        answers: List[str] = []

        mode = self.interpretations_extraction_mode
        # Use the configured parse function name (set in __init__)
        parse_func = (self.parse_function or "").lower()
        is_no_xml = self._is_no_xml_template()

        if mode == "hard":
            # Support no-xml, <interpretations>...</interpretations>, or <answer>...</answer> sections
            if is_no_xml:
                # No-xml template: check for **Interpretation 1:** pattern
                answer_start = self._find_answer_region_start(content)
                if self.check_answer_structure and answer_start == -1:
                    return reasoning_text, interpretations, answers
                if answer_start != -1:
                    reasoning_text = content[:answer_start]
            else:
                use_interp_tags = (parse_func == "extract_interpretations_interp_tags")
                if use_interp_tags:
                    tag_open = re.search(r"<interpretations>", content, flags=re.IGNORECASE)
                    tag_close = re.search(r"</interpretations>", content, flags=re.IGNORECASE)
                    ends_with_tag = content.endswith("</interpretations>")
                    if self.check_answer_structure and (tag_open is None or tag_close is None or tag_close.start() < tag_open.start() or not ends_with_tag):
                        return reasoning_text, interpretations, answers
                    reasoning_text = content[:tag_open.start()]
                else:
                    tag_open = content.find("<answer>")
                    tag_close = content.find("</answer>")
                    ends_with_tag = content.endswith("</answer>")
                    if self.check_answer_structure and (tag_open == -1 or tag_close == -1 or tag_close < tag_open or not ends_with_tag):
                        return reasoning_text, interpretations, answers
                    if tag_open != -1:
                        reasoning_text = content[:tag_open]

            if self.min_reasoning is not None and len(reasoning_text) < self.min_reasoning:
                return reasoning_text, interpretations, answers

            parsed = self.prompt_parser.parse_response(content, parse_func)
            if parsed.success:
                if self.use_interpretations:
                    interpretations = parsed.interpretations
                # Prefer list of answers when available; if only a single answer_block is present, split by lines
                if parsed.answers:
                    answers = [a.strip() for a in parsed.answers if isinstance(a, str) and a.strip()]
        else:
            # Soft mode
            if is_no_xml:
                # No-xml template: check for **Interpretation 1:** pattern
                answer_start = self._find_answer_region_start(content)
                if self.check_answer_structure and answer_start == -1:
                    return reasoning_text, interpretations, answers
                if self.min_reasoning is not None and len(reasoning_text) < self.min_reasoning:
                    return reasoning_text, interpretations, answers
                if answer_start != -1:
                    reasoning_text = content[:answer_start]
                    # Use the parser for soft mode with no-xml
                    parsed = self.prompt_parser.parse_response(content, parse_func)
                    if parsed.success:
                        interpretations = parsed.interpretations if parsed.interpretations else []
                        answers = parsed.answers if parsed.answers else interpretations[:]  # fallback: use interpretations as answers
            else:
                # XML-based soft mode: rely on <answer> tag only as a fallback
                tag_open = content.find("<answer>")
                tag_close = content.find("</answer>")
                ends_with_tag = content.endswith("</answer>")
                if self.check_answer_structure and (tag_open == -1 or tag_close == -1 or tag_close < tag_open or not ends_with_tag):
                    return reasoning_text, interpretations, answers
                if self.min_reasoning is not None and len(reasoning_text) < self.min_reasoning:
                    return reasoning_text, interpretations, answers
                if tag_open != -1:
                    reasoning_text = content[:tag_open]
                    inner = content.split("<answer>")[1].split("</answer>")[0]
                    lines = [line.strip() for line in inner.split('\n') if line.strip()]
                    # Interpretations as cleaned lines and use same lines as answers (no second-stage model here)
                    temp_interpretations: List[str] = []
                    temp_answers: List[str] = []
                    for line in lines:
                        # Remove labels and bullets for interpretations
                        clean = re.sub(r'^\s*\[[^\]]+\]\s*', '', line)
                        clean = re.sub(r'^\s*Interpretation\s*\d*[:\-]?\s*', '', clean, flags=re.IGNORECASE)
                        clean = re.sub(r'^\s*(?:\d+[\.\)]|[-*•])\s*', '', clean)
                        clean = clean.strip()
                        if clean:
                            temp_interpretations.append(clean)
                            temp_answers.append(clean)
                    interpretations = temp_interpretations
                    answers = temp_answers
                else:
                    reasoning_text = content

        # Enforce max_interpretations semantics: if exceeded, treat as none
        if self.max_interpretations is not None and len(interpretations) > self.max_interpretations:
            interpretations = []
            answers = []

        return reasoning_text, interpretations, answers

    def calculate_reward(self, completions, ground_truth, prompts, metric: str = 'mixed_nonoverlap_f1', **kwargs):
        """
        E2E reward for ABG-CoQA: parse interpretations and answers from a single completion
        and evaluate the answers against gold answer sets using mixed_nonoverlap_f1 metric.
        """
        contents = [c[0]["content"] for c in completions]

        rewards: List[float] = []

        for i, content in enumerate(contents):
            _, interpretations, answers = self._extract_reasoning_interps_and_answers(content)

            # If structure/interpretations invalid or no answers, reward should be zero
            if self.use_interpretations and not interpretations or not answers:
                rewards.append(0.0)
                continue

            # Ground truth gold answers for this sample (normalize to List[List[str]] groups)
            target = ground_truth[i]
            gold_field = target.get('gold_answers_json', target.get('sql', []))
            if isinstance(gold_field, str) and gold_field:
                gold_answers = json.loads(gold_field)
            if isinstance(gold_answers, list) and gold_answers and isinstance(gold_answers[0], list):
                gold_answers = gold_answers
            else:
                gold_answers = []

            # Evaluate predicted answers against groups
            try:
                metrics = evaluate_abgcoqa_prediction(answers, gold_answers)
                # Calculate reward: nonoverlap_macro_avg_f1 for ambiguous, nonoverlap_macro_avg_f1_pred for unambiguous
                is_ambiguous = target['is_ambiguous']
                if bool(is_ambiguous):
                    reward = metrics['nonoverlap_macro_avg_f1']
                else:
                    reward = metrics['nonoverlap_macro_avg_f1_pred']
            except Exception as e:
                if self.verbose:
                    print(f"Error evaluating sample {i} in AbgCoQAMetricsE2EReward: {e}")
                reward = 0.0

            rewards.append(reward)

        return rewards

    def e2e_mixed_nonoverlap_f1_reward(self, completions, ground_truth, prompts, **kwargs):
        return self.calculate_reward(completions, ground_truth, prompts, metric='mixed_nonoverlap_f1', **kwargs)
