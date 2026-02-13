"""Reader for Ambrosia dataset."""
import csv
from pathlib import Path
from typing import Dict, List, Any
from .base_reader import BaseDatasetReader, DatasetEntry, TaskType
from intentrl.utils.sql_utils import dump_database_raw, merge_all_insert_statements

class AmbrosiaReader(BaseDatasetReader):
    """Reader for Ambrosia dataset."""
    
    def __init__(self, base_path: str, split: str = "train", data_filter: str = "ambiguous_only"):
        """Initialize the reader.
        
        Args:
            base_path: Path to the dataset directory
            split: Which split to read ("train" or "test")
            data_filter: Controls which data to process:
                - "ambiguous_only": Only process ambiguous examples (default)
                - "unambiguous_only": Only process unambiguous examples  
                - "both": Process both ambiguous and unambiguous examples
        """
        self.base_path = Path(base_path)
        self.csv_path = self.base_path / "ambrosia_resplit.csv"
        self.split = split
        self.data_filter = data_filter

    def read(self) -> List[DatasetEntry]:
        """Read and parse the dataset into a list of DatasetEntry objects."""
        entries = []
        
        # First pass: collect all interpretations with their corresponding gold queries
        # Only needed if we're processing ambiguous examples
        interpretations_map = {}
        
        if self.data_filter in ["ambiguous_only", "both"]:
            with open(self.csv_path, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    # Build interpretations map from ALL unambiguous rows regardless of split,
                    # so ambiguous examples can always find their paired interpretations.
                    if row['is_ambiguous'] == "False":
                        ambig_question = row.get("ambig_question", "")
                        db_file = row["db_file"]
                        interpretation = row.get("question", "")
                        gold_query = row.get("gold_queries", "")
                        
                        if ambig_question and interpretation and gold_query:
                            key = (ambig_question, db_file)
                            if key not in interpretations_map:
                                interpretations_map[key] = []
                            # Store interpretation with its corresponding gold query
                            interpretations_map[key].append({
                                "interpretation": interpretation.strip(),
                                "gold_query": gold_query.strip()
                            })
        
        # Second pass: create entries based on data_filter setting
        context_cache = {}  # Cache database contexts to avoid repeated reads

        with open(self.csv_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if self.split == "train" and row["split"] != "few_shot_examples" or self.split == "test" and row["split"] != "test":
                    continue

                # Process ambiguous questions
                if row['is_ambiguous'] == "True" and self.data_filter in ["ambiguous_only", "both"]:
                    db_file = row["db_file"].replace("data/", self.base_path.as_posix() + "/")
                    question = row["question"]
                    
                    # Get interpretations with their corresponding gold queries for this ambiguous question
                    interpretations_data = interpretations_map.get((question, row["db_file"]), [])
                    
                    # Extract interpretations and gold queries in the correct order
                    interpretations = [item["interpretation"] for item in interpretations_data]
                    gold_queries = [item["gold_query"] for item in interpretations_data]
                    
                    # Cache the context to avoid repeated database reads
                    if db_file not in context_cache:
                        context_cache[db_file] = self.get_context(db_file)
                
                    # Create entry with all interpretations and queries
                    entries.append(DatasetEntry(
                        input_request=question,
                        outputs=gold_queries,
                        context=context_cache[db_file],
                        task_type=TaskType.TEXT_TO_SQL,
                        metadata={
                            "ambiguity_type": row.get("ambig_type", ""),
                            "is_ambiguous": row.get("is_ambiguous", "") == "True",
                            "split": row["split"],
                            "db_id": db_file.split("/")[-1].split(".")[0],
                            "db_file": db_file,
                            "source_file": str(self.csv_path.relative_to(self.base_path)),
                            "interpretations": interpretations
                        }
                    ))
                
                # Process unambiguous questions
                elif row['is_ambiguous'] == "False" and self.data_filter in ["unambiguous_only", "both"]:
                    db_file = row["db_file"].replace("data/", self.base_path.as_posix() + "/")
                    question = row["question"]
                    gold_query = row.get("gold_queries", "")
                    ambig_question = row.get("ambig_question", "")  # Get the ambiguous question this corresponds to
                    
                    if gold_query:  # Only process if there's a gold query
                        # Cache the context to avoid repeated database reads
                        if db_file not in context_cache:
                            context_cache[db_file] = self.get_context(db_file)
                        
                        # Create entry with single gold query (array of length 1)
                        entries.append(DatasetEntry(
                            input_request=question,
                            outputs=[gold_query.strip()],  # Array of length 1
                            context=context_cache[db_file],
                            task_type=TaskType.TEXT_TO_SQL,
                            metadata={
                                "ambiguity_type": row.get("ambig_type", ""),
                                "is_ambiguous": row.get("is_ambiguous", "") == "True",
                                "split": row["split"],
                                "db_id": db_file.split("/")[-1].split(".")[0],
                                "db_file": db_file,
                                "source_file": str(self.csv_path.relative_to(self.base_path)),
                                # For unambiguous questions, use the question itself as the single interpretation
                                "interpretations": [question.strip()],
                                "ambig_question": ambig_question  # Store the ambiguous question this corresponds to
                            }
                        ))
        
        if not entries:
            raise ValueError(f"No entries found for split {self.split} with filter {self.data_filter}")
        
        print(f"Loaded {len(entries)} entries with filter '{self.data_filter}' for split '{self.split}'")
        return entries
    
    def get_context(self, db_file: str) -> Dict[str, Any]:
        """Get the context for a specific database file."""
        # Read the SQLite database
        db_dump = dump_database_raw(db_file)
        db_dump = merge_all_insert_statements(db_file, db_dump)

        return {
            "database_id": db_file.split("/")[-1].split(".")[0],
            "schema": db_dump,
            "database_file": db_file
        }
