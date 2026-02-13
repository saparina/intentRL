"""Base class for dataset readers."""

from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from enum import Enum


class TaskType(Enum):
    """Supported task types."""
    TEXT_TO_SQL = "text_to_sql"
    PREFERENCE_LEARNING = "preference_learning"


@dataclass
class DatasetEntry:
    """A unified format for dataset entries."""
    input_request: str  # The main input (e.g., question, instruction)
    outputs: List[str]  # The expected outputs (e.g., SQL queries, responses)
    context: Dict[str, Any]  # Additional context (e.g., schema, database info)
    task_type: TaskType
    metadata: Optional[Dict[str, Any]] = None


class BaseDatasetReader(ABC):
    """Base class for all dataset readers."""
    
    @abstractmethod
    def read(self) -> List[DatasetEntry]:
        """Read and parse the dataset into a list of DatasetEntry objects."""
        pass
    
    @abstractmethod
    def get_context(self, context_id: str) -> Dict[str, Any]:
        """Get the context for a specific entry (e.g., schema, database info)."""
        pass
    
    def to_huggingface_format(self, entries: List[DatasetEntry]) -> Dict[str, List]:
        """Convert dataset entries to HuggingFace dataset format."""
        return {
            "input_request": [entry.input_request for entry in entries],
            "outputs": [entry.outputs for entry in entries],
            "context": [entry.context for entry in entries],
            "task_type": [entry.task_type.value for entry in entries],
            "metadata": [entry.metadata for entry in entries]
        }
