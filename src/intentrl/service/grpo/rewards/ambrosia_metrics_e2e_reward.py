import random
import re
from typing import List, Optional, Tuple

from .helpers import now_str
from intentrl.metrics.ambrosia_metrics.metrics import evaluate_predicted_statements
from intentrl.utils.prompt_parser import PromptParser


class AmbrosiaMetricsE2EReward:
    # Pattern for detecting Interpretation 1 header (matches the one in prompt_parser.py)
    INTERP1_PATTERN = re.compile(
        r'(?im)(?:\*\*|__)?\s*(?:Interpretation|Interpreation)\s*1\s*(?:\([^)]+\))?\s*[:\-\.]?\s*(?:\*\*|__)?'
    )
    
    # Parse functions that use no-xml format (Interpretation 1 header instead of <answer> tags)
    NO_XML_PARSE_FUNCTIONS = {"extract_from_interpretation1_onward"}

    def __init__(self, batch_size=64, verbose=False, max_interpretations: Optional[int] = None, check_answer_structure: bool = False, min_reasoning: Optional[int] = None, use_interpretations: bool = False, interpretations_parse_function: Optional[str] = None):
        self.batch_size = batch_size
        self.verbose = verbose
        self.max_interpretations = max_interpretations
        self.check_answer_structure = check_answer_structure
        self.min_reasoning = min_reasoning
        self.use_interpretations = use_interpretations
        
        # Use the provided parse function, or fall back to defaults based on use_interpretations
        if interpretations_parse_function:
            self.parse_function = interpretations_parse_function
        elif use_interpretations:
            self.parse_function = "extract_interpretations_and_sqls_from_xml_answer"
        else:
            self.parse_function = "extract_sql_from_xml_answer"
        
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

    def _extract_reasoning_and_sql_from_content(self, content: str) -> Tuple[str, List[str], List[str]]:
        """
        Extract reasoning (text before SQL block), and SQL queries from a completion.
        Supports both XML templates (<answer>...</answer>) and no-xml templates (**Interpretation 1:**...).
        """
        reasoning_text = content.strip()
        sql_queries: List[str] = []
        interpretations: List[str] = []

        is_no_xml = self._is_no_xml_template()
        answer_start = self._find_answer_region_start(content)

        if is_no_xml:
            # No-xml template: check for **Interpretation 1:** pattern
            if self.check_answer_structure and answer_start == -1:
                return reasoning_text, sql_queries, interpretations
            
            if answer_start != -1:
                reasoning_text = content[:answer_start]
        else:
            # XML template: check for <answer>...</answer> tags
            tag_open = content.find("<answer>")
            tag_close = content.find("</answer>")
            ends_with_tag = content.endswith("</answer>")
            
            if self.check_answer_structure and (tag_open == -1 or tag_close == -1 or tag_close < tag_open or not ends_with_tag):
                return reasoning_text, sql_queries, interpretations
            
            if tag_open != -1:
                reasoning_text = content[:tag_open]

        if self.min_reasoning is not None and len(reasoning_text) < self.min_reasoning:
            return reasoning_text, sql_queries, interpretations

        # Parse SQL queries
        parsed = self.prompt_parser.parse_response(content, self.parse_function)
        sql_queries = parsed.sql_queries if parsed.success else []
        if self.use_interpretations:
            interpretations = parsed.interpretations if parsed.success else []

        # Enforce max_interpretations semantics: if exceeded, treat as none
        if self.max_interpretations is not None and len(sql_queries) > self.max_interpretations:
            sql_queries = []

        return reasoning_text, sql_queries, interpretations
    
    def e2e_recall_precision_mixed_reward(self, completions, ground_truth, prompts, **kwargs):
        """Calculate reward based on the recall_precision_mixed metric."""
        return self.calculate_reward(completions, ground_truth, prompts, metric='recall_precision_mixed', **kwargs)

    def calculate_reward(self, completions, ground_truth, prompts, metric='recall_precision_mixed', **kwargs):
        """Calculate reward based on the recall_precision_mixed metric."""
        all_rewards = []

        contents = [c[0]["content"] for c in completions]

        for sample_idx, content in enumerate(contents):
            _, sql_queries, interpretations = self._extract_reasoning_and_sql_from_content(content)

            if self.use_interpretations:
                # filter out empty interpretations
                interpretations = [interp for interp in interpretations if interp.strip()]
                # check that the number of interpretations is equal to the number of sql queries
                if len(interpretations) != len(sql_queries):
                    all_rewards.append(0.0)
                    continue
                
            if sql_queries:
                target = ground_truth[sample_idx]
                gold_sqls = target['sql']
                
                # Get database path from ground_truth
                if 'db_file' in target:
                    db_file_path = target['db_file']
                else:
                    raise ValueError(f"No db_file found for sample {sample_idx}")

                # Evaluate all SQL queries together
                try:
                    metrics = evaluate_predicted_statements(db_file_path, sql_queries, gold_sqls, remove_duplicates_predictions=True)
                    
                    # Calculate reward: recall for ambiguous, precision for unambiguous
                    is_ambiguous = target['is_ambiguous']
                    if bool(is_ambiguous):
                        combined_reward = metrics['recall']
                    else:
                        combined_reward = metrics['precision']
                        
                except Exception as e:
                    print(f"Error evaluating all SQL queries for sample {sample_idx}: {e}")
                    combined_reward = 0.0
            else:
                combined_reward = 0.0
  
            all_rewards.append(combined_reward)

        # Debug printing
        do_print = random.randint(1, 64) == 1 and self.verbose

        if do_print:
            current_time = now_str()
            print(f"--------------------------------")
            print(f"{current_time}")
            print(f"Full completion: {completions[0]}")
            print(f"Gold sql: {ground_truth[0]['sql']}")
            print(f"Extracted sql: {sql_queries[0] if sql_queries else 'None'}")
            print(f"Reward ({metric}): {all_rewards[0]}")

        return all_rewards
