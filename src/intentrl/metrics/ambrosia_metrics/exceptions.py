"""
Custom exceptions for SQL query evaluation.
"""

class MetricError(Exception):
    """Raised when there's an error in metric calculation."""
    def __init__(self, pred_output, gold_output, pred_query, gold_query, error):
        self.pred_output = pred_output
        self.gold_output = gold_output
        self.pred_query = pred_query
        self.gold_query = gold_query
        self.error = error
        super().__init__(f"Error comparing queries: {error}")

class DublicatesError(Exception):
    """Raised when duplicate results are found in gold queries."""
    def __init__(self, duplicates, duplicate_idx):
        self.duplicates = duplicates
        self.duplicate_idx = duplicate_idx
        super().__init__(f"Duplicate results found at index {duplicate_idx}")

class GoldQueryExecutionError(Exception):
    """Raised when a gold query fails to execute."""
    def __init__(self, query, error):
        self.query = query
        self.error = error
        super().__init__(f"Gold query execution failed: {error}")

class PredQueryExecutionError(Exception):
    """Raised when a predicted query fails to execute."""
    def __init__(self, query, error):
        self.query = query
        self.error = error
        super().__init__(f"Predicted query execution failed: {error}")
    
    def to_dict(self):
        """Convert error to dictionary format."""
        return {
            "query": self.query,
            "error": str(self.error)
        } 