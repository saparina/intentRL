"""File utilities for reading and writing data."""

import json
import os
from pathlib import Path
from typing import Dict, Any, List, Union


class FileUtils:
    """Utilities for file operations."""

    @staticmethod
    def read_schema(db_path: Path) -> Dict[str, Any]:
        """Read schema from a database file."""
        # For now, just return a basic schema
        # This should be implemented based on your specific schema format
        return {
            "schema": "",  # Placeholder for schema information
            "database_id": db_path.stem
        }

    @staticmethod
    def load_json(file_path: Union[str, Path]) -> Any:
        """Load JSON data from a file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    @staticmethod
    def dump_json(file_path: Union[str, Path], data: Any, indent: int = 2) -> None:
        """Save data to a JSON file."""
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=indent)

    @staticmethod
    def read_to_text_list(file_path: Union[str, Path]) -> List[str]:
        """Read a text file into a list of lines."""
        with open(file_path, 'r', encoding='utf-8') as f:
            return [line.strip() for line in f]

    @staticmethod
    def save_to_text(file_path: Union[str, Path], text: str) -> None:
        """Save text to a file."""
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(text)

    @staticmethod
    def list_dir(directory: Union[str, Path]) -> List[str]:
        """List contents of a directory."""
        directory = Path(directory)
        return [item.name for item in directory.iterdir() if not item.name.startswith('.')]