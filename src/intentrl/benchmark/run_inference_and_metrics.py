#!/usr/bin/env python3
"""
Script to run both inference and metrics sequentially using Hydra configuration.
This script reuses the existing entry points from inference.py and run_metric.py.
"""

import os
import sys
import hydra
from omegaconf import DictConfig

# Import the main functions from existing scripts
from intentrl.benchmark.run_metric import main as run_metrics_main


@hydra.main(version_base=None, config_path=os.getenv("INTENTRL_CONFIG_PATH", "config"), config_name="main")
def main(cfg: DictConfig):
    """
    Run both inference and metrics using Hydra configuration.
    """
    print("Starting inference and metrics pipeline...")
    
    # Show which split is being used
    eval_split_key = getattr(cfg.dataset, 'eval_split', 'test')
    actual_split = cfg.dataset.splits.get(eval_split_key, eval_split_key) if hasattr(cfg.dataset, 'splits') else eval_split_key
    print(f"Using dataset split: '{eval_split_key}' -> '{actual_split}'")
    
    # Step 1: Run Inference
    print("Running inference...")
    
    # Run inference and get the output file path
    from intentrl.benchmark.inference import run_inference
    inference_output_file = run_inference(cfg)
    print(f"Inference completed. Results saved to: {inference_output_file}")
    
    cfg.mode.metrics.pred_file = inference_output_file

    # Step 2: Run Metrics
    print("Running metrics...")
   
    # Run metrics using the existing entry point
    run_metrics_main(cfg)
    print("Metrics computation completed.")
        
  
    # Final summary
    print("Pipeline completed successfully!")
    print(f"Inference results: {inference_output_file}")
    
    # Extract metrics info from config
    metrics = cfg.mode.metrics.get('metrics', ['ambrosia_ambig']) if hasattr(cfg, 'metrics') else ['ambrosia_ambig']
    print(f"Metrics computed: {', '.join(metrics)}")
    print(f"Dataset: {cfg.dataset.type} from {cfg.dataset.dir}")
    print(f"Dataset split used: '{eval_split_key}' -> '{actual_split}'")
    
    # Show output configuration from mode config
    if hasattr(cfg, 'mode') and hasattr(cfg.mode, 'output_dir'):
        print(f"Results saved to directory: {cfg.mode.output_dir}")
    if hasattr(cfg, 'mode') and hasattr(cfg.mode, 'output_name'):
        print(f"Output base name: {cfg.mode.output_name}")


if __name__ == '__main__':
    # Run the complete pipeline with Hydra configuration
    main()
