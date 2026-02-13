"""
Benchmark module for running inference and computing metrics.
"""

from .inference import run_inference
from .run_metric import run_metric

__all__ = [
    'run_inference',
    'run_metric'
]
