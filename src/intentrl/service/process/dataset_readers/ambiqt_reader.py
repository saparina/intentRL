"""Reader for AmbiQT dataset."""

import json
import sqlite3
from pathlib import Path
from typing import Dict, List, Any, Optional
import logging

from intentrl.utils.sql_utils import dump_database_raw, merge_all_insert_statements
from .base_reader import BaseDatasetReader, DatasetEntry, TaskType
from intentrl.metrics.ambrosia_metrics.metrics import duplicate_exact


class AmbiQTReader(BaseDatasetReader):
    """Reader for AmbiQT dataset."""
    
    BENCHMARK_TYPES = [
        "col-synonyms",
        "tbl-agg", 
        "tbl-split",
        "tbl-synonyms"
    ]
    
    def __init__(self, base_path: str, config: Any, split: str = "train", benchmark_types: Optional[List[str]] = None):
        """Initialize the reader.
        
        Args:
            base_path: Path to the dataset directory
            config: Configuration object with dataset settings
            split: Dataset split (train, dev, test)
        """
        self.base_path = Path(base_path)
        self.config = config
        self.split = split

        # Setup paths
        self.benchmark_path = self.base_path / "benchmark"
        self.schema_path = self.base_path / "db-content" / "database"
        self.schema_syn_path = self.base_path / "db-content" / "database_syn"
        self.schema_syn_eval_path = self.base_path / "db-content" / "database_syn_eval"
        
        # Optional filtering of benchmark types; default to all if not provided
        valid_set = set(self.BENCHMARK_TYPES)
        if benchmark_types is None:
            self.benchmark_types = self.BENCHMARK_TYPES
        else:
            filtered = [t for t in benchmark_types if t in valid_set]
            invalid = [t for t in (benchmark_types or []) if t not in valid_set]
            if invalid:
                logging.getLogger(__name__).warning(
                    f"Ignoring invalid AmbiQT benchmark types: {invalid}. Valid: {sorted(valid_set)}"
                )
            self.benchmark_types = filtered if filtered else self.BENCHMARK_TYPES
        
    def read(self) -> List[DatasetEntry]:
        """Read and parse the dataset into a list of DatasetEntry objects."""
        entries = []
        
        # Read data from each benchmark type
        for benchmark_type in self.benchmark_types:
            benchmark_dir = self.benchmark_path / benchmark_type
            if not benchmark_dir.exists():
                continue
            
            # Read only the specified split
            file_path = benchmark_dir / f"{self.split}.json"
            if not file_path.exists():
                continue
            
            try:
                entries.extend(self._read_file(file_path, benchmark_type))
            except Exception as e:
                print(f"Error reading {file_path}: {e}")
        
        return entries
    
    def _read_file(self, file_path: Path, benchmark_type: str) -> List[DatasetEntry]:
        """Read entries from a specific benchmark file."""
        entries = []
        
        with open(file_path, 'r') as f:
            data = json.load(f)

            print("Initial size of data: ", len(data))
            for item in data:
                gold_queries = [item["query1"], item["query2"]]
                
                # Get context (schema and database info)
                context = self.get_context(item["db_id"], benchmark_type=benchmark_type, item=item)
                if context is None:
                    continue
                
                # Validate gold queries against the database
                is_valid = self._validate_gold_queries(gold_queries, context["database_file"])
                if is_valid or benchmark_type in ["tbl-split", "tbl-agg"]:
                    entries.append(DatasetEntry(
                        input_request=item["question"],
                        outputs=gold_queries,
                        context=context,
                        task_type=TaskType.TEXT_TO_SQL,
                        metadata={
                            "benchmark_type": benchmark_type,
                            "split": self.split,
                            "db_id": item["db_id"],
                            "db_file": context["database_file"],
                            "source_file": str(file_path.relative_to(self.base_path))
                        }
                    ))
        print("Size of entries: ", len(entries))
        return entries
    
    def _validate_gold_queries(self, queries: List[str], db_path: str) -> bool:
        """Validate that gold queries execute successfully and return non-empty results."""
        valid_queries_results = []
        try:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            cursor = conn.cursor()
            
            for query in queries:
                try:
                    cursor.execute(query)
                    results = cursor.fetchall()
                    if results:  # Only keep queries that return non-empty results
                        valid_queries_results.append(results)
                    else:
                        return False
                except sqlite3.Error as e:
                    return False
                    
            conn.close()
        except sqlite3.Error as e:
            logging.getLogger(__name__).error(f"Error connecting to database {db_path}: {e}")

        has_duplicates, _, _ = duplicate_exact(valid_queries_results)
        if has_duplicates:
            return False
            
        return True
    
    def get_context(self, context_id: str, benchmark_type: str = None, item: Dict = None) -> Dict[str, Any]:
        """Get the context for a specific database ID with caching."""
        # Determine which schema path to use based on configuration and benchmark type
        if benchmark_type == "tbl-synonyms":
            syn_name = list(item["extra_table_map"].keys())[0]
            new_db_id = f"{context_id}_table_{syn_name}"
            modified_schema_file = self.schema_syn_eval_path / new_db_id / f"{new_db_id}.sqlite"
        elif benchmark_type == "col-synonyms":
            syn_name = list(item["extra_map"].keys())[0]
            col_name = list(item["extra_map"][syn_name].keys())[0]
            new_db_id = f"{context_id}_column_{syn_name}_{col_name}"
            modified_schema_file = self.schema_syn_eval_path / new_db_id / f"{new_db_id}.sqlite"
        elif benchmark_type == "tbl-split":
            split_map = item["split_map"]
            tbl1 = list(split_map.keys())[0]
            tbl2 = list(split_map.values())[0]
            split_map_str = f"{tbl1}_{tbl2}"
            new_db_id = f"{context_id}_split_{split_map_str}"
            modified_schema_file = self.schema_syn_path / new_db_id / f"{new_db_id}.sqlite"
        elif benchmark_type == "tbl-agg":
            tbl1 = item["new_table_name"]
            tbl2 = "_".join(item["all_cols"])
            split_map_str = f"{tbl1}_{tbl2}"
            new_db_id = f"{context_id}_agg_{split_map_str}"
            modified_schema_file = self.schema_syn_path / new_db_id / f"{new_db_id}.sqlite"
        else:
            raise ValueError(f"Unknown benchmark type: {benchmark_type}")

        # Look for the database file
        schema_file = self.schema_path / context_id / f"{context_id}.sqlite"

        if not schema_file.exists():
            return None

        if not modified_schema_file.exists():
            return None

        # Choose database based on configuration
        if hasattr(self.config, 'use_modified_db') and self.config.use_modified_db("AmbiQT"):
            database_file = str(modified_schema_file)
            schema = self._extract_schema_from_db(modified_schema_file)
        else:
            database_file = str(schema_file)
            schema = self._extract_schema_from_db(schema_file)

        # Create context object
        context = {
            "database_id": context_id,
            "schema": schema,
            "database_file": database_file,
            "modified_database_file": str(modified_schema_file)
        }
        
        return context
    
    def _extract_schema_from_db(self, db_path: Path) -> str:
        """Extract schema information from SQLite database."""
        # Use original raw dump format
        db_dump = dump_database_raw(db_path)
        db_dump = merge_all_insert_statements(db_path, db_dump)
        return db_dump