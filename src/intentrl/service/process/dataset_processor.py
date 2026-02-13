"""
Unified dataset processor for both training and inference.
This module provides clean, consistent dataset reading and prompt processing.
"""

import os
import sys
import random
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import json

# Import dataset readers
from .dataset_readers.ambrosia_reader import AmbrosiaReader
from .dataset_readers.ambiqt_reader import AmbiQTReader
from .dataset_readers.abgcoqa_reader import AbgCoQAReader


@dataclass
class DatasetConfig:
    """Configuration for dataset processing."""
    dataset_type: str  # ambrosia, ambiqt
    dataset_dir: str
    split: str  # train, dev, test
    use_modified_db: bool = False
    
    # Instruction format flags
    use_disambiguation: bool = False
    
    # Dataset processing options
    data_filter: str = "ambiguous_only"  # For Ambrosia: "ambiguous_only", "unambiguous_only", or "both"
    
    # Training-specific
    all_correct_outputs: bool = False
    balance_ambiguous_questions: bool = False  # Balance ambiguous questions by interpretations count
    balance_strategy: str = "upsample"  # "upsample" (duplicate ambiguous) or "downsample" (reduce unambiguous)
    balance_seed: Optional[int] = None  # Seed for reproducible random selection in downsampling
    
    # Grouping options
    grouping_mode: Optional[str] = None  # e.g., "unambig_1_ambig_3_cycle", "all_ambig_limited_unambig"
    grouping_seed: Optional[int] = None
    grouping_repeats: int = 1  # how many full cycles to repeat
    # If True, each cycle ends only after ALL unambiguous items have been drawn once.
    # Defaults to False to retain legacy behavior (cycle length == len(entries)).
    grouping_end_after_all_unambig: bool = False
    # For "all_ambig_limited_unambig" mode: max number of unambiguous examples to include
    grouping_unambig_limit: Optional[int] = None
    # For "all_unambig_limited_ambig" mode: max number of ambiguous examples to include
    grouping_ambig_limit: Optional[int] = None
    
    # AmbiQT filtering
    benchmark_types: Optional[List[str]] = None

    # Few-shot prompting (for MCQ-style tasks like GPQA / MMLU-Pro)
    fewshot_num: int = 0  # 0 = no few-shot examples


class DatasetProcessor:
    """Unified dataset processor for training and inference."""
    
    def __init__(self, config: DatasetConfig):
        self.config = config
        self._setup_dataset_readers()
        # For few-shot prompting we keep a reference to the last inference entries
        self._inference_entries: List[Any] = []
    
    def _setup_dataset_readers(self):
        """Setup dataset readers based on configuration."""
        # Set reader class based on dataset type
        if self.config.dataset_type == "ambrosia":
            self.reader_class = AmbrosiaReader
        elif self.config.dataset_type == "ambiqt":
            self.reader_class = AmbiQTReader
        elif self.config.dataset_type == "abgcoqa":
            self.reader_class = AbgCoQAReader
        elif self.config.dataset_type == "mmlu_pro":
            from .dataset_readers.mmlu_pro_reader import MMLUProReader
            self.reader_class = MMLUProReader
        elif self.config.dataset_type == "gsm8k":
            from .dataset_readers.gsm8k_reader import GSM8KReader
            self.reader_class = GSM8KReader
        elif self.config.dataset_type == "mmlu":
            from .dataset_readers.mmlu_reader import MMLUReader
            self.reader_class = MMLUReader
        elif self.config.dataset_type == "mmlu_redux":
            from .dataset_readers.mmlu_redux_reader import MMLUReduxReader
            self.reader_class = MMLUReduxReader
        else:
            raise ValueError(f"Unsupported dataset_type: {self.config.dataset_type}")
    
    def _create_reader_config(self):
        """Create configuration object for dataset readers."""
        class SimpleConfig:
            def __init__(self, dataset_dir: str, use_modified_db: bool = False):
                self._dataset_dir = dataset_dir
                self._use_modified_db = use_modified_db
            
            def get_dataset_path(self, key: str) -> str:
                return self._dataset_dir
            
            def use_modified_db(self, key: str) -> bool:
                return bool(self._use_modified_db)
        
        return SimpleConfig(self.config.dataset_dir, self.config.use_modified_db)
    
    def read_dataset(self) -> List[Dict]:
        """Read dataset entries and convert to unified format."""
        reader_config = self._create_reader_config()

        # Determine dataset path (for HF-based datasets, this is just the HF id)
        if self.config.dataset_type == "ambrosia":
            dataset_path = reader_config.get_dataset_path("ambrosia")
        elif self.config.dataset_type == "ambiqt":
            dataset_path = reader_config.get_dataset_path("AmbiQT")
        elif self.config.dataset_type == "abgcoqa":
            dataset_path = reader_config.get_dataset_path("AbgCoQA")
        elif self.config.dataset_type == "mmlu_pro":
            dataset_path = self.config.dataset_dir
        elif self.config.dataset_type == "gsm8k":
            dataset_path = self.config.dataset_dir
        elif self.config.dataset_type == "mmlu":
            dataset_path = self.config.dataset_dir
        elif self.config.dataset_type == "mmlu_redux":
            dataset_path = self.config.dataset_dir
        else:
            raise ValueError(f"Unsupported dataset_type: {self.config.dataset_type}")
        
        # Create reader and read entries
        if self.config.dataset_type == "ambrosia":
            reader = self.reader_class(
                dataset_path, 
                split=self.config.split, 
                data_filter=self.config.data_filter
            )
        elif self.config.dataset_type == "ambiqt":
            reader = self.reader_class(
                dataset_path,
                reader_config,
                split=self.config.split,
                benchmark_types=self.config.benchmark_types
            )
        elif self.config.dataset_type == "abgcoqa":
            reader = self.reader_class(dataset_path, split=self.config.split, data_filter=self.config.data_filter)
        elif self.config.dataset_type == "mmlu_pro":
            reader = self.reader_class(dataset_path, split=self.config.split, data_filter=self.config.data_filter)
        elif self.config.dataset_type == "gsm8k":
            reader = self.reader_class(dataset_path, split=self.config.split, data_filter=self.config.data_filter)
        elif self.config.dataset_type == "mmlu":
            reader = self.reader_class(dataset_path, split=self.config.split, data_filter=self.config.data_filter)
        elif self.config.dataset_type == "mmlu_redux":
            reader = self.reader_class(dataset_path, split=self.config.split, data_filter=self.config.data_filter)
        else:
            raise ValueError(f"Unsupported dataset_type: {self.config.dataset_type}")
        entries = reader.read()
        
        # Expand disambiguation if requested
        if self.config.use_disambiguation:
            entries = self._expand_disambiguation(entries)
        
        return entries
    
    def _expand_disambiguation(self, entries: List) -> List:
        """Expand entries with disambiguation interpretations."""
        expanded = []
        for entry in entries:
            interps = entry.metadata.get("interpretations", []) if entry.metadata else []
            for idx, interpretation in enumerate(interps):
                new_e = type(entry)(
                    input_request=entry.input_request,
                    outputs=[entry.outputs[idx]] if entry.outputs else [],
                    context=entry.context,
                    task_type=entry.task_type,
                    metadata=dict(entry.metadata, interpretations=[interpretation], interpretation_index=idx) if entry.metadata else {"interpretations": [interpretation], "interpretation_index": idx}
                )
                expanded.append(new_e)
        return expanded
    
    def _apply_grouping(self, entries: List) -> List:
        """Apply grouping strategy according to config.
        
        Supported modes:
        - "unambig_1_ambig_3_cycle": order entries as cycles of 1 unambiguous, then 3 ambiguous;
          sample without replacement within each pool, reshuffling as pools exhaust. Since unambiguous
          is larger than ambiguous, ambiguous entries will repeat in random order as needed.
        - "all_ambig_limited_unambig": take all ambiguous examples, then add unambiguous up to
          grouping_unambig_limit (must be specified in config).
        - "all_unambig_limited_ambig": take all unambiguous examples, then add ambiguous up to
          grouping_ambig_limit (must be specified in config).
        - "limited_both": limit both ambiguous and unambiguous examples. At least one of
          grouping_ambig_limit or grouping_unambig_limit must be specified.
        """
        mode = (self.config.grouping_mode or "").lower()
        print(f"DEBUG: grouping_mode='{self.config.grouping_mode}', normalized_mode='{mode}', unambig_limit={self.config.grouping_unambig_limit}, ambig_limit={self.config.grouping_ambig_limit}")
        if mode == "unambig_1_ambig_3_cycle":
            result = self._group_unambig_1_ambig_3_cycle(entries)
        elif mode == "all_ambig_limited_unambig":
            result = self._group_all_ambig_limited_unambig(entries)
        elif mode == "all_unambig_limited_ambig":
            result = self._group_all_unambig_limited_ambig(entries)
        elif mode == "limited_both":
            result = self._group_limited_both(entries)
        else:
            # Fallback: no change
            result = entries
        
        # Count ambiguous and unambiguous items in the result
        final_ambig_count = sum(1 for e in result if getattr(e, 'metadata', None) and e.metadata.get('is_ambiguous') is True)
        final_unambig_count = sum(1 for e in result if getattr(e, 'metadata', None) and e.metadata.get('is_ambiguous') is False)
        total = len(result)
        ratio = final_ambig_count / final_unambig_count if final_unambig_count > 0 else float('inf')
        print(f"After grouping: total={total}, ambig={final_ambig_count}, unambig={final_unambig_count}, ratio(ambig/unambig)={ratio:.2f}")
        
        return result

    def _group_unambig_1_ambig_3_cycle(self, entries: List) -> List:
        # Seed randomness if provided
        if self.config.grouping_seed is not None:
            random.seed(self.config.grouping_seed)
        
        repeats = max(1, int(getattr(self.config, 'grouping_repeats', 1) or 1))
        end_after_all_unambig = bool(getattr(self.config, 'grouping_end_after_all_unambig', False))

        # Separate base pools once (boolean)
        base_unambig_pool = [e for e in entries if getattr(e, 'metadata', None) and e.metadata.get('is_ambiguous') is False]
        base_ambig_pool = [e for e in entries if getattr(e, 'metadata', None) and e.metadata.get('is_ambiguous') is True]

        total_len = len(entries) * repeats
        ordered: List = []

        print(f"Grouping {len(base_unambig_pool)} unambiguous entries and {len(base_ambig_pool)} ambiguous entries")
        print(f"repeats: {repeats}, total_len: {total_len}")

        for _ in range(repeats):
            # Make fresh shuffled copies per cycle
            unambig_pool = list(base_unambig_pool)
            ambig_pool = list(base_ambig_pool)
            random.shuffle(unambig_pool)
            random.shuffle(ambig_pool)

            u_idx = 0
            a_idx = 0

            def draw_from_pool(pool, idx_ref_name):
                nonlocal u_idx, a_idx
                if not pool:
                    return None
                if idx_ref_name == 'u':
                    if u_idx >= len(pool):
                        random.shuffle(pool)
                        u_idx = 0
                    item = pool[u_idx]
                    u_idx += 1
                    return item
                else:
                    if a_idx >= len(pool):
                        random.shuffle(pool)
                        a_idx = 0
                    item = pool[a_idx]
                    a_idx += 1
                    return item

            if not end_after_all_unambig:
                # Legacy behavior: build exactly one dataset-length pass per cycle
                remaining_this_cycle = len(entries)
                while remaining_this_cycle > 0:
                    # 1 unambiguous
                    u_item = draw_from_pool(unambig_pool, 'u')
                    if u_item is not None:
                        ordered.append(u_item)
                        remaining_this_cycle -= 1
                        if remaining_this_cycle == 0:
                            break
                    # 3 ambiguous
                    for _ in range(3):
                        a_item = draw_from_pool(ambig_pool, 'a')
                        if a_item is not None:
                            ordered.append(a_item)
                            remaining_this_cycle -= 1
                            if remaining_this_cycle == 0:
                                break
                        else:
                            break
            else:
                # New behavior: continue until ALL unambiguous items have been drawn once
                if not unambig_pool:
                    # No unambiguous available; nothing to enforce. Fallback: emit up to len(entries) then continue next cycle.
                    remaining_this_cycle = len(entries)
                    while remaining_this_cycle > 0:
                        a_item = draw_from_pool(ambig_pool, 'a')
                        if a_item is None:
                            break
                        ordered.append(a_item)
                        remaining_this_cycle -= 1
                else:
                    seen_unambig_ids = set()
                    total_unique_unambig = len(unambig_pool)
                    while len(seen_unambig_ids) < total_unique_unambig:
                        # 1 unambiguous
                        u_item = draw_from_pool(unambig_pool, 'u')
                        if u_item is None:
                            break
                        ordered.append(u_item)
                        seen_unambig_ids.add(id(u_item))
                        # 3 ambiguous
                        for _ in range(3):
                            a_item = draw_from_pool(ambig_pool, 'a')
                            if a_item is None:
                                break
                            ordered.append(a_item)

        # Return according to selected mode
        if not end_after_all_unambig:
            print(f"Returning ordered dataset length: {len(ordered[:total_len])}")
            return ordered[:total_len]
        
        print(f"Returning ordered dataset length: {len(ordered)}")
        return ordered

    def _group_all_ambig_limited_unambig(self, entries: List) -> List:
        """Take all ambiguous examples, then add unambiguous up to the specified limit.
        
        Requires grouping_unambig_limit to be set in config.
        """
        unambig_limit = self.config.grouping_unambig_limit
        if unambig_limit is None:
            raise ValueError("grouping_unambig_limit must be specified for 'all_ambig_limited_unambig' mode")
        
        # Seed randomness if provided
        if self.config.grouping_seed is not None:
            random.seed(self.config.grouping_seed)
        
        # Separate pools
        unambig_pool = [e for e in entries if getattr(e, 'metadata', None) and e.metadata.get('is_ambiguous') is False]
        ambig_pool = [e for e in entries if getattr(e, 'metadata', None) and e.metadata.get('is_ambiguous') is True]
        
        print(f"all_ambig_limited_unambig: {len(ambig_pool)} ambiguous, {len(unambig_pool)} unambiguous available, limit={unambig_limit}")
        
        # Take all ambiguous
        result = list(ambig_pool)
        
        # Add unambiguous up to the limit
        if unambig_limit > 0:
            random.shuffle(unambig_pool)
            selected_unambig = unambig_pool[:unambig_limit]
            result.extend(selected_unambig)
        
        # Shuffle the final result to mix ambig and unambig
        random.shuffle(result)
        
        return result

    def _group_all_unambig_limited_ambig(self, entries: List) -> List:
        """Take all unambiguous examples, then add ambiguous up to the specified limit.
        
        Requires grouping_ambig_limit to be set in config.
        """
        ambig_limit = self.config.grouping_ambig_limit
        if ambig_limit is None:
            raise ValueError("grouping_ambig_limit must be specified for 'all_unambig_limited_ambig' mode")
        
        # Seed randomness if provided
        if self.config.grouping_seed is not None:
            random.seed(self.config.grouping_seed)
        
        # Separate pools
        unambig_pool = [e for e in entries if getattr(e, 'metadata', None) and e.metadata.get('is_ambiguous') is False]
        ambig_pool = [e for e in entries if getattr(e, 'metadata', None) and e.metadata.get('is_ambiguous') is True]
        
        print(f"all_unambig_limited_ambig: {len(unambig_pool)} unambiguous, {len(ambig_pool)} ambiguous available, limit={ambig_limit}")
        
        # Take all unambiguous
        result = list(unambig_pool)
        
        # Add ambiguous up to the limit
        if ambig_limit > 0:
            random.shuffle(ambig_pool)
            selected_ambig = ambig_pool[:ambig_limit]
            result.extend(selected_ambig)
        
        # Shuffle the final result to mix ambig and unambig
        random.shuffle(result)
        
        return result

    def _group_limited_both(self, entries: List) -> List:
        """Limit both ambiguous and unambiguous examples.
        
        Requires both grouping_ambig_limit and grouping_unambig_limit to be set in config.
        """
        ambig_limit = self.config.grouping_ambig_limit
        unambig_limit = self.config.grouping_unambig_limit
        
        if ambig_limit is None and unambig_limit is None:
            raise ValueError("At least one of grouping_ambig_limit or grouping_unambig_limit must be specified for 'limited_both' mode")
        
        # Seed randomness if provided
        if self.config.grouping_seed is not None:
            random.seed(self.config.grouping_seed)
        
        # Separate pools
        unambig_pool = [e for e in entries if getattr(e, 'metadata', None) and e.metadata.get('is_ambiguous') is False]
        ambig_pool = [e for e in entries if getattr(e, 'metadata', None) and e.metadata.get('is_ambiguous') is True]
        
        print(f"limited_both: {len(unambig_pool)} unambiguous available (limit={unambig_limit}), {len(ambig_pool)} ambiguous available (limit={ambig_limit})")
        
        result = []
        
        # Add unambiguous up to the limit (or all if no limit)
        random.shuffle(unambig_pool)
        if unambig_limit is not None:
            result.extend(unambig_pool[:unambig_limit])
        else:
            result.extend(unambig_pool)
        
        # Add ambiguous up to the limit (or all if no limit)
        random.shuffle(ambig_pool)
        if ambig_limit is not None:
            result.extend(ambig_pool[:ambig_limit])
        else:
            result.extend(ambig_pool)
        
        # Shuffle the final result to mix ambig and unambig
        random.shuffle(result)
        
        return result

    def _balance_ambiguous_questions(self, entries: List) -> List:
        """Balance ambiguous questions using specified strategy.
        
        Args:
            entries: List of dataset entries to balance
            
        Returns:
            Balanced list of entries based on the configured strategy
        """
        if self.config.balance_strategy == "downsample":
            return self._balance_by_downsampling(entries)
        else:  # Default to upsampling
            return self._balance_by_upsampling(entries)
    
    def _balance_by_upsampling(self, entries: List) -> List:
        """Balance ambiguous questions by upsampling (duplicating) ambiguous examples.
        
        This method duplicates ambiguous questions based on their number of interpretations,
        ensuring that questions with more interpretations have more training examples.
        """
        balanced_entries = []
        
        for entry in entries:
            # Check if this is an ambiguous question
            if (hasattr(entry, 'metadata') and entry.metadata and 
                entry.metadata.get("is_ambiguous") == True):
                
                # Get the number of interpretations
                interpretations = entry.metadata.get("interpretations", [])
                num_interpretations = len(interpretations)
                
                if num_interpretations > 0:
                    # Duplicate this entry num_interpretations times
                    for _ in range(num_interpretations):
                        balanced_entries.append(entry)
                else:
                    # If no interpretations, add once
                    balanced_entries.append(entry)
            else:
                # For unambiguous questions, add once
                balanced_entries.append(entry)
        
        print(f"Balanced dataset (upsampling): {len(entries)} -> {len(balanced_entries)} entries")
        return balanced_entries
    
    def _balance_by_downsampling(self, entries: List) -> List:
        """Balance ambiguous questions by downsampling - for each ambiguous example,
        find corresponding unambiguous examples and randomly choose one to create a balanced dataset.
        
        This method finds unambiguous examples that correspond to each ambiguous question
        and randomly selects one of them to balance the dataset.
        """
        import random
        
        # Set seed for reproducible random selection if configured
        if self.config.balance_seed is not None:
            random.seed(self.config.balance_seed)
        
        # First pass: collect all unambiguous examples with their corresponding ambiguous questions
        interpretations_map = {}
        
        for entry in entries:
            if (hasattr(entry, 'metadata') and entry.metadata and 
                entry.metadata.get("is_ambiguous") == False):
                
                # Get the ambiguous question this interpretation corresponds to
                ambig_question = entry.metadata.get("ambig_question", "")
                db_file = entry.context.get("database_file", "") if hasattr(entry, 'context') else ""
                
                if ambig_question and db_file:
                    key = (ambig_question, db_file)
                    if key not in interpretations_map:
                        interpretations_map[key] = []
                    # Store the unambiguous entry
                    interpretations_map[key].append(entry)
        
        balanced_entries = []
        
        for entry in entries:
            # Check if this is an ambiguous question
            if (hasattr(entry, 'metadata') and entry.metadata and 
                entry.metadata.get("is_ambiguous") == True):
                
                # Get the ambiguous question and database file
                ambig_question = entry.input_request
                db_file = entry.context.get("database_file", "") if hasattr(entry, 'context') else ""
                key = (ambig_question, db_file)
                
                # Find corresponding unambiguous examples
                if key in interpretations_map and interpretations_map[key]:
                    # Randomly choose one of the corresponding unambiguous examples
                    chosen_entry = random.choice(interpretations_map[key])
                    balanced_entries.append(chosen_entry)
                    balanced_entries.append(entry)
                else:
                    # If no corresponding interpretations found, add the ambiguous entry as is
                    balanced_entries.append(entry)
        
        print(f"Balanced dataset (downsampling): {len(entries)} -> {len(balanced_entries)} entries")
        return balanced_entries
    
    def process_for_training(self, entries: List[Dict], user_prompt_template: Any) -> List[Dict]:
        """Process dataset entries for training."""
        processed = []
        
        # Apply balancing logic if requested and dataset type is ambrosia
        if self.config.balance_ambiguous_questions and self.config.dataset_type == "ambrosia":
            entries = self._balance_ambiguous_questions(entries)
        elif self.config.balance_ambiguous_questions and self.config.dataset_type == "abgcoqa":
            raise ValueError("Balancing ambiguous questions is not supported for abgcoqa dataset")

        # Apply grouping if requested
        if self.config.grouping_mode:
            entries = self._apply_grouping(entries)
        
        for i, entry in enumerate(entries):
            schema = entry.context.get("schema", "")
            db_id = entry.context.get("database_id", "")
            
            # Generate instruction based on configuration
            instruction_text = self._generate_instruction(entry, user_prompt_template)
            
            # Assemble training example
            item = {
                "instruction": instruction_text,
                "input": "",
                "output": self._format_output(entry),
                "id": i,
                "db_id": db_id,
                "schema": entry.context.get("schema", "") if hasattr(entry, 'context') else "",
                "db_file": entry.context.get("database_file", "") if hasattr(entry, 'context') else "",
                "question": entry.input_request,
                "context": entry.context if hasattr(entry, 'context') else {},
                "is_ambiguous": entry.metadata.get("is_ambiguous", False)
            }

            # Include interpretations list for prompts that require interpretation+answer pairs
            try:
                interps = entry.metadata.get("interpretations", []) if hasattr(entry, 'metadata') and entry.metadata else []
                # Ensure JSON-serializable simple list of strings
                if isinstance(interps, list):
                    item["interpretations"] = [str(x) for x in interps]
                else:
                    item["interpretations"] = []
            except Exception:
                item["interpretations"] = []

            # For Abg-CoQA, preserve grouped gold answers as JSON string to keep dataset 1-D
            if self.config.dataset_type == "abgcoqa":
                try:
                    if hasattr(entry, 'outputs') and entry.outputs is not None:
                        item["gold_answers_json"] = json.dumps(entry.outputs, ensure_ascii=False)
                    # Flatten inner lists to plain strings for SFT formatting
                    flattened_outputs = []
                    for output in entry.outputs:
                        if isinstance(output, list):
                            if len(output) > 0:
                                flattened_outputs.append(str(output[0]))
                            else:
                                flattened_outputs.append("")
                        else:
                            flattened_outputs.append(str(output))
                    item["output"] = flattened_outputs
                except Exception:
                    # Fallback: do not include if not serializable
                    pass

            processed.append(item)
        
        return processed

    def process_for_metric(self, entries: List[Dict], use_all_gold_outputs: bool = False, verbose: bool = False) -> List[Dict]:
        """Process dataset entries for metrics evaluation.
        
        Args:
            entries: List of raw dataset entries
            use_all_gold_outputs: If True, use all gold SQL queries; if False, use only the first one
            verbose: If True, show prompts with SQL for debugging
        
        Returns:
            List of processed entries suitable for metrics evaluation
        """
        processed = []
        
        for i, entry in enumerate(entries):
            # Extract gold answers (for Abg-CoQA, these are text answers, not SQL)
            gold_sqls = []
            if hasattr(entry, 'outputs') and entry.outputs:
                if isinstance(entry.outputs, list) and len(entry.outputs) > 0:
                    if use_all_gold_outputs:
                        # Use all gold answers
                        gold_sqls = entry.outputs
                    else:
                        # Use only the first gold answer
                        gold_sqls = [entry.outputs[0]]
                else:
                    gold_sqls = [str(entry.outputs)]
            else:
                gold_sqls = [""]
            
            # Create processed entry for metrics
            processed_entry = {
                "id": i,
                "gold_sqls": gold_sqls,  # For Abg-CoQA, this contains answer sets (text)
                "gold_answers": gold_sqls,  # Back-compat: explicit answers alias
                "db_id": entry.metadata.get("db_id", ""),
                "db_file": entry.metadata.get("db_file", ""),
                "context": entry.context if hasattr(entry, 'context') else {},
                "metadata": entry.metadata if hasattr(entry, 'metadata') else {},
                "task_type": entry.task_type.value if hasattr(entry, 'task_type') else "text_to_sql",
                "question": entry.input_request if hasattr(entry, 'input_request') else "",
            }
            
            # Add verbose information if requested
            if verbose:
                processed_entry["interpretation"] = entry.metadata.get("interpretations", [""])[0] if (hasattr(entry, 'metadata') and entry.metadata and entry.metadata.get("interpretations")) else ""
                processed_entry["db_id_context"] = entry.context.get("database_id", "") if hasattr(entry, 'context') else ""
            
            processed.append(processed_entry)
        
        # Show verbose examples if requested
        if verbose:
            print(f"\n{'='*80}")
            print("VERBOSE: Dataset processing examples (first 3 entries)")
            print(f"{'='*80}")
            
            for i, entry in enumerate(processed[:3]):
                print(f"\nEntry {i}:")
                print(f"Question: {entry.get('question', 'N/A')}")
                print(f"Task type: {entry.get('task_type', 'N/A')}")
                print(f"Database ID: {entry.get('db_id', 'N/A')}")
                if entry.get('interpretation'):
                    print(f"Interpretation: {entry.get('interpretation', 'N/A')}")
                print(f"Gold items ({len(entry['gold_sqls'])}):")
                for j, answer in enumerate(entry['gold_sqls']):
                    print(f"  {j+1}. {answer}")
                print("-" * 60)
        
        return processed

            
    def process_for_inference(self, entries: List[Dict], user_prompt_template: Any) -> List[Dict]:
        """Process dataset entries for inference."""
        processed = []
        # Keep a handle for few-shot construction if needed
        self._inference_entries = entries
        
        for i, entry in enumerate(entries):
            schema = entry.context.get("schema", "")
            db_id = entry.context.get("database_id", "")
            
            # Generate instruction based on user_prompt template from config
            input_seq = self._generate_instruction(entry, user_prompt_template)
            
            processed.append({
                "id": i,
                "db_id": db_id,
                "input_seq": input_seq,
                "question": entry.input_request,
                "context": entry.context,  # Preserve context for second stage prompts
            })
        
        return processed
    
    def _generate_instruction(self, entry: Any, user_prompt_template: Any) -> str:
        """Generate instruction text based on user template."""
        # Build a dictionary of variable values from the entry
        values = {}
        for var in user_prompt_template.variables:
            if var == "schema":
                values["schema"] = entry.context.get("schema", "") if hasattr(entry.context, "get") else getattr(entry.context, "schema", "")
            elif var == "question":
                values["question"] = entry.input_request
            elif var == "db_id":
                values["db_id"] = entry.context.get("database_id", "") if hasattr(entry.context, "get") else getattr(entry.context, "database_id", "")
            elif var == "interpretation":
                # Use the first interpretation if available, else empty string
                interpretations = entry.metadata.get("interpretations", []) if entry.metadata else []
                values["interpretation"] = interpretations[0] if interpretations else ""
            elif var == "instruction":
                # For second stage prompts, use the input sequence
                values["instruction"] = entry.input_request
            elif var == "think_block":
                # For think-chain prompts, get from entry attribute
                values["think_block"] = getattr(entry, "think_block", "")
            elif var == "answer_block":
                # For think-chain prompts, get from entry attribute
                values["answer_block"] = getattr(entry, "answer_block", "")
            elif var == "context":
                # General text context (e.g., Abg-CoQA)
                if hasattr(entry.context, "get"):
                    values["context"] = entry.context.get("context_text", entry.context.get("schema", ""))
                else:
                    values["context"] = getattr(entry.context, "context_text", getattr(entry.context, "schema", ""))
            elif var == "output":
                values["output"] = getattr(entry, "output", "")
            elif var == "model_predictions":
                values["model_predictions"] = entry.metadata.get("model_predictions", "")
            elif var == "fewshot_examples":
                # Optional few-shot examples block, mainly for MCQ benchmarks
                values["fewshot_examples"] = self._build_fewshot_examples(entry)
            else:
                # fallback: try to get attribute or key from entry
                values[var] = getattr(entry, var, entry.context.get(var, "")) if hasattr(entry.context, "get") else getattr(entry, var, "")

        try:
            return user_prompt_template.template.format(**values)
        except KeyError as e:
            missing_var = str(e).strip("'")
            print(f"Warning: Missing variable '{missing_var}' in prompt template. Available variables: {list(values.keys())}")
            # Fill missing variables with empty strings
            for var in user_prompt_template.variables:
                if var not in values:
                    values[var] = ""
            return user_prompt_template.template.format(**values)

    def _format_output(self, entry: Any) -> str | list[str]:
        """Format output for training (generic; no prompt-specific wrapping)."""
        if self.config.all_correct_outputs and entry.outputs:
            return entry.outputs
        else:
            return [entry.outputs[0] if entry.outputs else ""]

    # === Few-shot helpers for MCQ benchmarks (MMLU-Pro / MMLU / MMLU-Redux) ===

    def _build_fewshot_examples(self, entry: Any) -> str:
        """Build few-shot examples string for MCQ tasks.

        Currently implemented for:
        - dataset_type == \"mmlu_pro\" (mirrors MMLU-Pro CoT prompts)
        - dataset_type == \"mmlu\" (uses same format as MMLU-Pro)
        - dataset_type == \"mmlu_redux\" (uses same format as MMLU-Pro)
        """
        k = getattr(self.config, "fewshot_num", 0) or 0
        if k <= 0 or not self._inference_entries:
            return ""

        ds_type = getattr(self.config, "dataset_type", "")
        try:
            idx = self._inference_entries.index(entry)
        except ValueError:
            idx = -1

        # First-N sampler, excluding current example when possible.
        pool = []
        for j, e in enumerate(self._inference_entries):
            if j == idx:
                continue
            pool.append(e)
            if len(pool) >= k:
                break

        if not pool:
            return ""

        if ds_type == "mmlu_pro":
            return self._format_mmlu_pro_fewshot(pool)
        if ds_type == "mmlu" or ds_type == "mmlu_redux":
            # Base MMLU and MMLU-Redux use the same format as MMLU-Pro
            return self._format_mmlu_pro_fewshot(pool)
        # Other datasets: no-op
        return ""

    def _format_mmlu_pro_fewshot(self, examples: List[Any]) -> str:
        """Format few-shot examples for MMLU-Pro, matching lm-eval's CoT style.

        We mirror `format_cot_example(..., including_answer=True)`, and add an explicit
        boxed final answer:

        Question:
        {question}
        Options:
        A. ...
        B. ...
        ...
        {cot_content}
        Answer: \\boxed{X}
        """
        blocks: List[str] = []
        for e in examples:
            ctx = getattr(e, "context", {}) or {}
            q = getattr(e, "input_request", "")
            options_block = ctx.get("options_block", "")
            cot_content = ctx.get("cot_content", "")
            # Normalize answer letter for display inside \\boxed{...}
            ans = ""
            try:
                raw_ans = (e.outputs[0] if getattr(e, "outputs", None) else "").strip()
                if raw_ans:
                    ans = raw_ans[0].upper()
            except Exception:
                ans = ""
            block_lines = [
                "Question:",
                str(q),
                "Options:",
                str(options_block),
            ]
            if cot_content:
                block_lines.append(str(cot_content))
            if ans:
                block_lines.append(f"Answer: \\boxed{{{ans}}}")
            block_lines.append("")  # blank line between examples
            blocks.append("\n".join(block_lines))
        return "\n".join(blocks).rstrip() + "\n\n"
