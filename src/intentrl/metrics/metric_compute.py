import json
import os
from typing import List, Dict
from omegaconf import OmegaConf

from intentrl.metrics.ambrosia_metrics.metrics import evaluate_predicted_statements


def save_metric_results(results: Dict, output_name: str, output_dir: str = None, output_file: str = None, experiment_name: str = None, config: Dict = None) -> str:
    """
    Save metric results to a file in the specified directory.
    
    Args:
        results: Dictionary containing metric results
        output_name: Name for the output file (used if output_file is not specified)
        output_dir: Directory to save results (optional)
        output_file: Full path to output file (optional, overrides output_dir + output_name)
        experiment_name: Name of the experiment for subdirectory creation (optional)
        config: Configuration dictionary to save alongside results (optional)
    
    Returns:
        Path to the saved file, or None if not saved
    """
    if not output_dir and not output_file:
        return None
    
    if output_file:
        # Use the specified output file path
        filepath = output_file
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
    else:
        # Use output_dir + output_name
        if not output_dir:
            return None
        # Create directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        # Create experiment subdirectory if experiment_name is provided
        if experiment_name:
            experiment_dir = os.path.join(output_dir, experiment_name)
            os.makedirs(experiment_dir, exist_ok=True)
            # Generate filename with metrics prefix
            filename = f"metrics_{output_name}.json"
            filepath = os.path.join(experiment_dir, filename)
        else:
            # Generate filename
            filename = f"metrics_{output_name}.json"
            filepath = os.path.join(output_dir, filename)
    
    # Save results
    with open(filepath, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Metric results saved to: {filepath}")
    
    # Save configuration alongside results if provided
    if config:
        config_filename = f"config_metrics_{output_name}.yaml"
        if experiment_name:
            config_filepath = os.path.join(output_dir, experiment_name, config_filename)
        else:
            config_filepath = os.path.join(output_dir, config_filename)
        
        # Use OmegaConf.to_yaml to properly save Hydra config (including defaults and interpolations)
        with open(config_filepath, 'w', encoding='utf-8') as f:
            f.write(OmegaConf.to_yaml(config, resolve=True))
        
        print(f"Configuration saved to: {config_filepath}")
    
    return filepath


def run_eval_ambrosia_ambig_sql_with_dataset(dataset_entries: List[Dict], pred_results: List[Dict], output_name: str = None, output_dir: str = None, verbose: bool = False, experiment_name: str = None, config: Dict = None) -> Dict:
    """
    Run Ambrosia ambiguous SQL evaluation using dataset entries directly.
    
    Args:
        dataset_entries: List of processed dataset entries
        pred_results: List of prediction results
        output_name: Name for output files (optional)
        output_dir: Directory to save metric results (optional)
        verbose: If true, show detailed examples where recall != 1
    
    Returns:
        Dictionary containing evaluation results
    """
    # Hardcode pred_sql_key since we know it's always "pred_sqls" from inference.py
    pred_sql_key = "pred_sqls"
    
    # Initialize counters
    total = len(pred_results)
    all_metrics = []
    all_found_count = 0  # samples where all gold SQLs were found
    single_coverage_count = 0  # samples where at least one gold was found
    
    for idx, (pred_data, entry) in enumerate(zip(pred_results, dataset_entries)):
        # Get gold SQLs and db_file directly from the processed entry
        gold_sqls = entry.get('gold_sqls', [])
        db_file_path = entry.get('db_file', '')
        
        if not db_file_path:
            print(f"Warning: No db_file found for entry {idx}")
            continue
            
        pred_sqls = pred_data[pred_sql_key]
        
        # Flatten pred_sqls to a list of str, handle [[]] as []
        if isinstance(pred_sqls, list):
            # If it's a list of lists (e.g., [[]]), flatten and filter out empty strings
            flat_pred_sqls = []
            for item in pred_sqls:
                if isinstance(item, str):
                    flat_pred_sqls.append(item)
                elif isinstance(item, list):
                    flat_pred_sqls.extend([x for x in item if isinstance(x, str)])
            pred_sqls = [x for x in flat_pred_sqls if x.strip()]
        else:
            pred_sqls = [pred_sqls] if isinstance(pred_sqls, str) and pred_sqls.strip() else []

        # Use ambrosia metrics for this sample
        try:
            ambrosia_metrics = evaluate_predicted_statements(db_file_path, pred_sqls, gold_sqls)
        except Exception as e:
            print(f"Error evaluating predicted statements for sample {idx}: {e}")
            ambrosia_metrics = {"recall": 0.0, "all_found": False, "precision": 0.0, "f1_score": 0.0, "one_found": False, "num_queries": 0, "num_unique_queries": 0}

        # Store metrics for this sample
        metric_entry = {
            "id": idx,
            "ambrosia_metrics": ambrosia_metrics,
            "gold_sqls": gold_sqls,
            "pred_sqls": pred_sqls,
            "db_file": db_file_path,
            "num_queries": ambrosia_metrics.get("num_queries", 0),
            "num_unique_queries": ambrosia_metrics.get("num_unique_queries", 0)
        }
        
        # Add question and interpretation if available (from verbose processing)
        if 'question' in entry:
            metric_entry["question"] = entry["question"]
        if 'interpretation' in entry and entry["interpretation"]:
            metric_entry["interpretation"] = entry["interpretation"]
            
        all_metrics.append(metric_entry)


    # Calculate overall recall, precision, and F1 by aggregating ambrosia metrics
    total_ambrosia_recall = 0
    total_ambrosia_precision = 0
    total_ambrosia_f1 = 0
    total_ambrosia_all_found = 0
    total_ambrosia_single_coverage = 0
    total_ambrosia_accuracy = 0
    total_queries = 0
    total_unique_queries = 0
    valid_samples = 0
    
    for metric_detail in all_metrics:
        ambrosia_metrics = metric_detail["ambrosia_metrics"]
        total_ambrosia_accuracy += ambrosia_metrics.get("accuracy", 0.0)
        total_ambrosia_recall += ambrosia_metrics.get("recall", 0.0)
        total_ambrosia_precision += ambrosia_metrics.get("precision", 0.0)
        total_ambrosia_f1 += ambrosia_metrics.get("f1_score", 0.0)
        total_ambrosia_all_found += ambrosia_metrics.get("all_found", 0.0)
        total_ambrosia_single_coverage += ambrosia_metrics.get("one_found", 0.0)
        total_queries += metric_detail.get("num_queries", 0)
        total_unique_queries += metric_detail.get("num_unique_queries", 0)
        valid_samples += 1
    
    recall = total_ambrosia_recall / valid_samples if valid_samples > 0 else 0
    precision = total_ambrosia_precision / valid_samples if valid_samples > 0 else 0
    f1 = total_ambrosia_f1 / valid_samples if valid_samples > 0 else 0
    all_found = total_ambrosia_all_found / valid_samples if valid_samples > 0 else 0
    single_coverage = total_ambrosia_single_coverage / valid_samples if valid_samples > 0 else 0
    accuracy = total_ambrosia_accuracy / valid_samples if valid_samples > 0 else 0
    
    metric = {
        "accuracy": accuracy,
        "single_coverage": single_coverage,
        "all_found": all_found,
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "total": total,
        "avg_queries_per_sample": total_queries / total if total > 0 else 0,
        "avg_unique_queries_per_sample": total_unique_queries / total if total > 0 else 0,
        "all_metrics": all_metrics
    }

    # Print the results
    print(f"Accuracy: {accuracy}")
    print(f"Single coverage: {single_coverage}")
    print(f"All found: {all_found}")
    print(f"Recall: {recall}")
    print(f"Precision: {precision}")
    print(f"F1: {f1}")
    print(f"Total: {total}")
    print(f"Average queries per sample: {(total_queries / total if total > 0 else 0):.2f}")
    print(f"Average unique queries per sample: {(total_unique_queries / total if total > 0 else 0):.2f}")

    # Print the results as a markdown table
    exp_name = experiment_name if experiment_name else "Experiment"
    
    print("| Experiment | Accuracy | Single Coverage | All Found | Recall | Precision | F1 | Total | Queries | Unique Queries |")
    print("|------------|----------|-----------------|-----------|---------|-----------|----|-------|---------|----------------|")
    print(f"| {exp_name} | {accuracy:.4f} | {single_coverage:.4f} | {all_found:.4f} | {recall:.4f} | {precision:.4f} | {f1:.4f} | {total} | {(total_queries / total if total > 0 else 0):.2f} | {(total_unique_queries / total if total > 0 else 0):.2f} |")
    
    # Save results if output_dir is provided
    if output_dir:
        output_name_to_use = output_name if output_name else "ambrosia_ambig"
        experiment_name = None
        if config and hasattr(config, 'experiment') and hasattr(config.experiment, 'name'):
            experiment_name = config.experiment.name
        elif output_dir:
            experiment_name = os.path.basename(output_dir)
        save_metric_results(metric, output_name_to_use, output_dir, experiment_name=experiment_name, config=config)
    
    # Show verbose examples where recall != 1
    if verbose and recall < 1.0:
        print(f"\n{'='*80}")
        print("VERBOSE: Examples where recall != 1 (gold SQLs not fully covered)")
        print(f"{'='*80}")
        
        examples_shown = 0
        for metric_detail in all_metrics:
            if examples_shown >= 3:
                break
                
            ambrosia_recall = metric_detail["ambrosia_metrics"].get("recall", 0.0)
            total_gold_count = len(metric_detail["gold_sqls"])
            
            if ambrosia_recall < 1.0:
                examples_shown += 1
                print(f"\nExample {examples_shown}:")
                print(f"Sample ID: {metric_detail['id']}")
                
                if 'question' in metric_detail:
                    print(f"Question: {metric_detail['question']}")
                if 'interpretation' in metric_detail and metric_detail['interpretation']:
                    print(f"Interpretation: {metric_detail['interpretation']}")
                
                print(f"Ambrosia Recall: {ambrosia_recall:.3f}")
                print(f"Gold SQLs ({total_gold_count}):")
                for gold_sql in metric_detail["gold_sqls"]:
                    print(f"  {gold_sql}")
                print()
                print(f"Predicted SQLs ({len(metric_detail['pred_sqls'])}):")
                for i, pred_sql in enumerate(metric_detail["pred_sqls"]):
                    print(f"  {i}: {pred_sql}")
                print("-" * 60)
    
    return metric


def run_eval_ambrosia_unambig_sql_with_dataset(dataset_entries: List[Dict], pred_results: List[Dict], output_name: str = None, output_dir: str = None, verbose: bool = False, experiment_name: str = None, config: Dict = None) -> Dict:
    """
    Run Ambrosia unambiguous SQL evaluation using dataset entries directly.
    
    Args:
        dataset_entries: List of processed dataset entries
        pred_results: List of prediction results
        output_name: Name for output files (optional)
        output_dir: Directory to save metric results (optional)
        verbose: If true, show detailed examples where recall != 1
    
    Returns:
        Dictionary containing evaluation results
    """
    # Hardcode pred_sql_key since we know it's always "pred_sqls" from inference.py
    pred_sql_key = "pred_sqls"
    
    # Initialize counters
    total = len(pred_results)
    all_metrics = []
    correct_count = 0  # samples where prediction matches the single gold SQL
    
    for idx, (pred_data, entry) in enumerate(zip(pred_results, dataset_entries)):
        # Get gold SQLs and db_file directly from the processed entry
        gold_sqls = entry.get('gold_sqls', [])
        db_file_path = entry.get('db_file', '')
        
        if not db_file_path:
            print(f"Warning: No db_file found for entry {idx}")
            continue
            
        pred_sqls = pred_data[pred_sql_key]
        
        # Flatten pred_sqls to a list of str, handle [[]] as []
        if isinstance(pred_sqls, list):
            flat_pred_sqls = []
            for item in pred_sqls:
                if isinstance(item, str):
                    flat_pred_sqls.append(item)
                elif isinstance(item, list):
                    flat_pred_sqls.extend([x for x in item if isinstance(x, str)])
            pred_sqls = [x for x in flat_pred_sqls if x.strip()]
        else:
            pred_sqls = [pred_sqls] if isinstance(pred_sqls, str) and pred_sqls.strip() else []

        # For unambiguous examples, we expect only one gold SQL
        if len(gold_sqls) != 1:
            print(f"Warning: Expected 1 gold SQL for unambiguous example {idx}, got {len(gold_sqls)}")
            continue
            
        gold_sql = gold_sqls[0]
        
        # Use ambrosia metrics for this sample
        try:
            ambrosia_metrics = evaluate_predicted_statements(db_file_path, pred_sqls, [gold_sql])
        except Exception as e:
            print(f"Error evaluating predicted statements for sample {idx}: {e}")
            ambrosia_metrics = {"recall": 0.0, "all_found": False, "precision": 0.0, "f1_score": 0.0, "one_found": False, "num_queries": 0, "num_unique_queries": 0}

        is_correct = ambrosia_metrics.get("recall", 0.0) == 1.0
        if is_correct:
            correct_count += 1

        metric_entry = {
            "id": idx,
            "ambrosia_metrics": ambrosia_metrics,
            "gold_sql": gold_sql,
            "pred_sqls": pred_sqls,
            "db_file": db_file_path,
            "is_correct": is_correct,
            "num_queries": ambrosia_metrics.get("num_queries", 0),
            "num_unique_queries": ambrosia_metrics.get("num_unique_queries", 0)
        }
        
        if 'question' in entry:
            metric_entry["question"] = entry["question"]
            
        all_metrics.append(metric_entry)

    accuracy = correct_count / total if total > 0 else 0
    
    total_ambrosia_recall = 0
    total_ambrosia_precision = 0
    total_ambrosia_f1 = 0
    total_queries = 0
    total_unique_queries = 0
    valid_samples = 0
    
    for metric_detail in all_metrics:
        ambrosia_metrics = metric_detail["ambrosia_metrics"]
        total_ambrosia_recall += ambrosia_metrics.get("recall", 0.0)
        total_ambrosia_precision += ambrosia_metrics.get("precision", 0.0)
        total_ambrosia_f1 += ambrosia_metrics.get("f1_score", 0.0)
        total_queries += metric_detail.get("num_queries", 0)
        total_unique_queries += metric_detail.get("num_unique_queries", 0)
        valid_samples += 1
    
    avg_recall = total_ambrosia_recall / valid_samples if valid_samples > 0 else 0
    avg_precision = total_ambrosia_precision / valid_samples if valid_samples > 0 else 0
    avg_f1 = total_ambrosia_f1 / valid_samples if valid_samples > 0 else 0
    avg_queries = total_queries / valid_samples if valid_samples > 0 else 0
    avg_unique_queries = total_unique_queries / valid_samples if valid_samples > 0 else 0
    
    metric = {
        "accuracy": accuracy,
        "avg_recall": avg_recall,
        "avg_precision": avg_precision,
        "avg_f1": avg_f1,
        "total": total,
        "correct": correct_count,
        "avg_queries": avg_queries,
        "avg_unique_queries": avg_unique_queries,
        "all_metrics": all_metrics
    }

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Average Recall: {avg_recall:.4f}")
    print(f"Average Precision: {avg_precision:.4f}")
    print(f"Average F1: {avg_f1:.4f}")
    print(f"Total: {total}")
    print(f"Correct: {correct_count}")
    print(f"Average queries per sample: {avg_queries:.2f}")
    print(f"Average unique queries per sample: {avg_unique_queries:.2f}")
    
    if output_dir:
        output_name_to_use = output_name if output_name else "ambrosia_unambig"
        experiment_name = None
        if config and hasattr(config, 'experiment') and hasattr(config.experiment, 'name'):
            experiment_name = config.experiment.name
        elif output_dir:
            experiment_name = os.path.basename(output_dir)
        save_metric_results(metric, output_name_to_use, output_dir, experiment_name=experiment_name, config=config)
    
    return metric


def run_eval_ambrosia_both_sql_with_dataset(dataset_entries: List[Dict], pred_results: List[Dict], output_name: str = None, output_dir: str = None, verbose: bool = False, experiment_name: str = None, config: Dict = None) -> Dict:
    """
    Run Ambrosia evaluation for both ambiguous and unambiguous examples, providing separate results for each.
    
    Args:
        dataset_entries: List of processed dataset entries
        pred_results: List of prediction results
        output_name: Name for output files (optional)
        output_dir: Directory to save metric results (optional)
        verbose: If true, show detailed examples where recall != 1
    
    Returns:
        Dictionary containing evaluation results for both types
    """
    # Separate ambiguous and unambiguous examples
    ambiguous_entries = []
    unambiguous_entries = []
    ambiguous_preds = []
    unambiguous_preds = []
    
    for entry, pred in zip(dataset_entries, pred_results):
        metadata = entry.get('metadata', {})
        is_ambiguous = bool(metadata.get('is_ambiguous', False))
        
        if is_ambiguous:
            ambiguous_entries.append(entry)
            ambiguous_preds.append(pred)
        else:
            unambiguous_entries.append(entry)
            unambiguous_preds.append(pred)
    
    print(f"Found {len(ambiguous_entries)} ambiguous examples and {len(unambiguous_entries)} unambiguous examples")
    
    ambiguous_results = None
    if ambiguous_entries:
        print("\n" + "="*60)
        print("EVALUATING AMBIGUOUS EXAMPLES")
        print("="*60)
        ambiguous_results = run_eval_ambrosia_ambig_sql_with_dataset(
            ambiguous_entries, ambiguous_preds, output_name, output_dir, verbose, experiment_name
        )
    
    unambiguous_results = None
    if unambiguous_entries:
        print("\n" + "="*60)
        print("EVALUATING UNAMBIGUOUS EXAMPLES")
        print("="*60)
        unambiguous_results = run_eval_ambrosia_unambig_sql_with_dataset(
            unambiguous_entries, unambiguous_preds, output_name, output_dir, verbose, experiment_name
        )
    
    combined_results = {
        "ambiguous": ambiguous_results,
        "unambiguous": unambiguous_results,
        "total_ambiguous": len(ambiguous_entries),
        "total_unambiguous": len(unambiguous_entries),
        "total_examples": len(dataset_entries)
    }
    
    print("\n" + "="*60)
    print("COMBINED RESULTS SUMMARY")
    print("="*60)
    print(f"Total examples: {len(dataset_entries)}")
    print(f"Ambiguous examples: {len(ambiguous_entries)}")
    print(f"Unambiguous examples: {len(unambiguous_entries)}")
    
    if ambiguous_results:
        print(f"\nAmbiguous - Accuracy: {ambiguous_results.get('accuracy', 0):.4f}")
    if unambiguous_results:
        print(f"Unambiguous - Accuracy: {unambiguous_results.get('accuracy', 0):.4f}")
    
    if output_dir:
        output_name_to_use = output_name if output_name else "ambrosia_both"
        experiment_name = None
        if config and hasattr(config, 'experiment') and hasattr(config.experiment, 'name'):
            experiment_name = config.experiment.name
        elif output_dir:
            experiment_name = os.path.basename(output_dir)
        save_metric_results(combined_results, output_name_to_use, output_dir, experiment_name=experiment_name, config=config)
    
    return combined_results
