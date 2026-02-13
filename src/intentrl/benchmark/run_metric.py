#!/usr/bin/env python3
"""
Script to run metrics on prediction files with Hydra configuration.

This script provides comprehensive wandb logging capabilities including:
1. Individual metric tables for each run
2. Comprehensive tables that aggregate results across runs
3. Standalone tables for manual analysis and comparison

The wandb tables include the following columns:
- dataset_type: Type of dataset being evaluated
- experiment_name: Name of the experiment
- output_name: Output name from configuration
- metric_type: Type of metric being computed
- timestamp: When the evaluation was run
- All metric columns: Automatically extracted from the results dictionary

Usage:
    # Basic usage with wandb enabled
    python -m intentrl.benchmark.run_metric mode=metrics mode.wandb.enabled=true
"""

import hydra
from omegaconf import DictConfig, OmegaConf
from typing import Dict, List
import os
import datetime

from intentrl.metrics.metric_compute import run_eval_ambrosia_ambig_sql_with_dataset
from intentrl.metrics.abgcoqa_metrics import run_eval_abgcoqa_with_dataset, run_eval_abgcoqa_llm_judge_with_dataset
from intentrl.service.process.dataset_processor import DatasetProcessor, DatasetConfig


def log_metrics_to_wandb(metric_name: str, results: Dict, experiment_name: str, 
                         output_name: str, dataset_type: str, config: DictConfig = None):
    """
    Log metric results to wandb with proper grouping.
    
    Args:
        metric_name: Name of the metric (e.g., 'ambrosia_ambig')
        results: Dictionary containing metric results
        experiment_name: Name of the experiment
        output_name: Output name from config
        dataset_type: Type of dataset
        config: Hydra configuration object
    """
    try:
        import wandb
        
        # Create run name: experiment_name + output_name + timestamp
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"{experiment_name}_{output_name}_{timestamp}"
        
        # Initialize wandb run
        project_name = config.mode.get('wandb', {}).get('project', 'intentrl_benchmarks') if config and hasattr(config, 'mode') and hasattr(config.mode, 'wandb') else 'intentrl_benchmarks'
        group_name = f"{dataset_type}_{metric_name}"  # Group by dataset_name_metric_name
        # Convert Hydra config to a plain dict for wandb
        wandb_config = {}
        if config is not None:
            try:
                wandb_config = OmegaConf.to_container(config, resolve=True)
            except Exception:
                try:
                    wandb_config = dict(config)
                except Exception:
                    wandb_config = {}

        wandb.init(
            project=project_name,
            name=run_name,
            group=group_name,  # Group by dataset_name_metric_name
            tags=[dataset_type, experiment_name, output_name],
            config=wandb_config,
            reinit=True  # Allow multiple runs in same process
        )
        
        # Log all metric values
        if results:
            for key, value in results.items():
                if isinstance(value, (int, float)):
                    wandb.log({key: value})
                elif isinstance(value, dict):
                    # Flatten nested dictionaries
                    for nested_key, nested_value in value.items():
                        if isinstance(nested_value, (int, float)):
                            wandb.log({f"{key}_{nested_key}": nested_value})
        
        # Log dataset and experiment info
        wandb.log({
            "dataset_type": dataset_type,
            "experiment_name": experiment_name,
            "output_name": output_name,
            "metric_type": metric_name
        })
        
        # Create and log table visualization
        create_metrics_table(results, metric_name, experiment_name, output_name, dataset_type)
        
        # Also create comprehensive table for aggregation
        create_comprehensive_metrics_table(results, metric_name, experiment_name, output_name, dataset_type, config)
        
        wandb.finish()
        print(f"Logged {metric_name} results to wandb with run name: {run_name}")
        
    except ImportError:
        print("Warning: wandb not installed. Skipping wandb logging.")
    except Exception as e:
        print(f"Warning: Failed to log to wandb: {e}")


def create_metrics_table(results: Dict, metric_name: str, experiment_name: str, 
                        output_name: str, dataset_type: str):
    """
    Create a wandb table with all metric columns plus the specified metadata columns.
    
    Args:
        results: Dictionary containing metric results
        metric_name: Name of the metric
        experiment_name: Name of the experiment
        output_name: Output name from config
        dataset_type: Type of dataset
    """
    try:
        import wandb
        
        # Define the base columns
        columns = [
            "dataset_type",
            "experiment_name", 
            "output_name",
            "metric_type"
        ]
        
        # Extract all metric columns from results
        metric_columns = []
        metric_values = []
        
        def extract_metrics(data, prefix=""):
            """Recursively extract all metric values from nested dictionaries."""
            for key, value in data.items():
                if isinstance(value, (int, float)):
                    col_name = f"{prefix}_{key}" if prefix else key
                    if col_name not in metric_columns:
                        metric_columns.append(col_name)
                        metric_values.append(value)
                elif isinstance(value, dict):
                    new_prefix = f"{prefix}_{key}" if prefix else key
                    extract_metrics(value, new_prefix)
        
        if results:
            extract_metrics(results)
        
        # Add metric columns to the full column list
        all_columns = columns + metric_columns
        
        # Create the data row
        data = [
            [dataset_type, experiment_name, output_name, metric_name] + metric_values
        ]
        
        # Create and log the table
        table = wandb.Table(columns=all_columns, data=data)
        wandb.log({"metrics_table": table})
        
        print(f"Created wandb table with {len(all_columns)} columns: {all_columns}")
        
    except Exception as e:
        print(f"Warning: Failed to create metrics table: {e}")


def create_comprehensive_metrics_table(results: Dict, metric_name: str, experiment_name: str, 
                                     output_name: str, dataset_type: str, config: DictConfig = None):
    """
    Create a comprehensive wandb table that can be used to aggregate results across multiple runs.
    This table includes all metadata columns plus flattened metric columns.
    
    Args:
        results: Dictionary containing metric results
        metric_name: Name of the metric
        experiment_name: Name of the experiment
        output_name: Output name from config
        dataset_type: Type of dataset
        config: Hydra configuration object for additional metadata
    """
    try:
        import wandb
        
        # Define the base columns
        columns = [
            "dataset_type",
            "experiment_name", 
            "output_name",
            "metric_type",
            "timestamp"
        ]
        
        # Extract all metric columns from results
        metric_columns = []
        metric_values = []
        
        def extract_metrics(data, prefix=""):
            """Recursively extract all metric values from nested dictionaries."""
            for key, value in data.items():
                if isinstance(value, (int, float)):
                    col_name = f"{prefix}_{key}" if prefix else key
                    if col_name not in metric_columns:
                        metric_columns.append(col_name)
                        metric_values.append(value)
                elif isinstance(value, dict):
                    new_prefix = f"{prefix}_{key}" if prefix else key
                    extract_metrics(value, new_prefix)
        
        if results:
            extract_metrics(results)
        
        # Add metric columns to the full column list
        all_columns = columns + metric_columns
        
        # Get current timestamp
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Create the data row
        data = [
            [dataset_type, experiment_name, output_name, metric_name, timestamp] + metric_values
        ]
        
        # Create and log the comprehensive table
        comprehensive_table = wandb.Table(columns=all_columns, data=data)
        wandb.log({"comprehensive_metrics_table": comprehensive_table})
        
        # Also log as a summary table for easy comparison
        summary_table = wandb.Table(columns=all_columns, data=data)
        wandb.log({"metrics_summary": summary_table})
        
        print(f"Created comprehensive wandb table with {len(all_columns)} columns: {all_columns}")
        
    except Exception as e:
        print(f"Warning: Failed to create comprehensive metrics table: {e}")


def run_metric(metric_name: str,
              dataset_entries,
              pred_results,
              experiment_name=None,
              output_name=None,
              output_dir=None,
              num_cpus=4,
              timeout=30,
              verbose=False,
              pred_file=None,
              config=None,
              dataset_type=None,
              enable_wandb=False) -> Dict:
    """
    Run a specific metric using dataset entries instead of file paths.
    
    Args:
        metric_name: Name of metric to run ('ambrosia_ambig', 'basic_ambig', or 'major_vote')
        dataset_entries: List of DatasetEntry objects from the dataset
        pred_results: List of prediction results
        experiment_name: Name of the experiment
        output_name: Name for output files (optional)
        output_dir: Directory to save metric results (optional)
        num_cpus: Number of CPU cores for parallel computation (only used by major_vote)
        timeout: Timeout in seconds for SQL execution (only used by major_vote)
        verbose: If true, show detailed examples where recall != 1
        config: Configuration dictionary to save alongside results (optional)
        dataset_type: Type of dataset for wandb logging
        enable_wandb: Whether to enable wandb logging
    
    Returns:
        Dictionary containing metric results
    """
    
    if metric_name == "ambrosia_ambig":
        results = run_eval_ambrosia_ambig_sql_with_dataset(
            dataset_entries=dataset_entries,
            pred_results=pred_results,
            output_name=output_name,
            output_dir=output_dir,
            verbose=verbose,
            experiment_name=experiment_name,
            config=config
        )
    elif metric_name == "abgcoqa":
        results = run_eval_abgcoqa_with_dataset(
            dataset_entries=dataset_entries,
            pred_results=pred_results,
            output_name=output_name,
            output_dir=output_dir,
            verbose=verbose,
            experiment_name=experiment_name,
            config=config
        )
    elif metric_name == "abgcoqa_judge":
        results = run_eval_abgcoqa_llm_judge_with_dataset(
            dataset_entries=dataset_entries,
            pred_results=pred_results,
            output_name=output_name,
            output_dir=output_dir,
            verbose=verbose,
            experiment_name=experiment_name,
            config=config
        )
    elif metric_name == "mcq_accuracy":
        from intentrl.metrics.mcq_metrics import run_eval_mcq_accuracy_with_dataset
        results = run_eval_mcq_accuracy_with_dataset(
            dataset_entries=dataset_entries,
            pred_results=pred_results,
            output_name=output_name,
            output_dir=output_dir,
            verbose=verbose,
            experiment_name=experiment_name,
            config=config
        )
    else:
        raise ValueError(f"Unknown metric: {metric_name}")
    
    # Log to wandb if enabled
    if enable_wandb and results and dataset_type:
        log_metrics_to_wandb(
            metric_name=metric_name,
            results=results,
            experiment_name=experiment_name,
            output_name=output_name or "default",
            dataset_type=dataset_type,
            config=config
        )
    
    return results


@hydra.main(version_base=None, config_path=os.getenv("INTENTRL_CONFIG_PATH", "config"), config_name="main")
def main(cfg: DictConfig):
    """
    Run metrics using Hydra configuration.
    """
    # Extract metric configuration from Hydra config
    metric_cfg = cfg.mode.get('metrics', {})
    
    pred_file = metric_cfg.get('pred_file')
    metrics = metric_cfg.get('metrics', ['ambrosia_ambig'])
    
    if not pred_file:
        raise ValueError("metrics.pred_file must be specified in config")
    
    # Load prediction results
    from intentrl.utils.file_utils import FileUtils
    pred_results = FileUtils.load_json(pred_file)
    print(f"Loaded {len(pred_results)} prediction results from {pred_file}")
    
    # Validate dataset configuration (same as inference.py)
    # Determine which split to use (defaults to 'test' for backward compatibility)
    eval_split_key = getattr(cfg.dataset, 'eval_split', 'test')
    actual_split = cfg.dataset.splits.get(eval_split_key, eval_split_key)
    
    if not cfg.dataset.type or not cfg.dataset.dir:
        raise ValueError("Raw mode requires dataset.type and dataset.dir")
    if eval_split_key not in cfg.dataset.splits and eval_split_key not in ['train', 'test', 'validation']:
        raise ValueError(f"Split '{eval_split_key}' not found in dataset.splits. Available splits: {list(cfg.dataset.splits.keys())}")
    
    # Read dataset using unified processor (same as inference.py)
    dataset_config = DatasetConfig(
        dataset_type=cfg.dataset.type,
        dataset_dir=cfg.dataset.dir,
        split=actual_split,
        use_modified_db=bool(cfg.dataset.use_modified_db),
        use_disambiguation=cfg.dataset.instruction_format_settings.use_disambiguation,
        data_filter=cfg.dataset.processing_options.data_filter
    )
    
    processor = DatasetProcessor(dataset_config)
    dataset_entries = processor.read_dataset()
    
    print(f"Dataset entries: {len(dataset_entries)}")
    print(f"Prediction results: {len(pred_results)}")
    
    # Process dataset entries specifically for metrics evaluation
    # This gives us control over how to handle multiple gold SQL queries
    use_all_gold_outputs = metric_cfg.get('use_all_gold_outputs', False)
    verbose = metric_cfg.get('verbose', False)
    processed_entries = processor.process_for_metric(dataset_entries, use_all_gold_outputs, verbose)
    
    print(f"Final processed entries for metrics: {len(processed_entries)}")
    print(f"Database path: {cfg.dataset.dir}")

    # Run each requested metric
    for metric_name in metrics:
        print(f"\nComputing {metric_name} metric...")

        # For MCQ-style accuracy (GPQA / MMLU-*), we want the original DatasetEntry
        # objects so that gold answers are available via .outputs. The generic
        # process_for_metric() wrapper flattens entries into dicts for SQL tasks,
        # which would hide MCQ gold labels and lead to total=0 in mcq_accuracy.
        if metric_name == "mcq_accuracy":
            entries_for_metric = dataset_entries
        else:
            entries_for_metric = processed_entries

        result = run_metric(
            metric_name=metric_name,
            dataset_entries=entries_for_metric,
            pred_results=pred_results,
            experiment_name=cfg.experiment.name,
            output_name=cfg.mode.get('output_name') if hasattr(cfg, 'mode') else None,
            output_dir=cfg.mode.get('output_dir') if hasattr(cfg, 'mode') else None,
            num_cpus=metric_cfg.get('num_cpus', 30),
            timeout=metric_cfg.get('timeout', 30),
            verbose=metric_cfg.get('verbose', False),
            pred_file=pred_file,
            config=cfg,  # Pass the entire Hydra config as the config parameter
            dataset_type=cfg.dataset.type,  # Pass dataset type for wandb logging
            enable_wandb=cfg.mode.get('wandb', {}).get('enabled', False)  # Pass wandb enable flag from mode config
        )
        if result:
            print(f"{metric_name} metric computation completed.")
            print(f"Results saved to: {metric_name}_metric.json")
        else:
            print(f"Warning: {metric_name} metric computation returned None")


if __name__ == '__main__':
    # Run metrics with Hydra configuration
    main()
