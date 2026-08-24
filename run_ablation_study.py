import os
import subprocess
import json
import numpy as np
import argparse
from pathlib import Path
import sys
import time

# --- Configuration ---
ABLATIONS = ['1A', '1B', '1C', '2A', '2Bi', '2Bii', '2C']
WORKER_SCRIPT = "train_ablation.py"
# We look for the base model results to define the "best" params to ablate
RESULTS_SEARCH_ROOT = "results_complete/parallel_search/base" 
ABLATION_OUTPUT_ROOT = "results_complete/ablation_study"

def get_best_config_for_dataset(dataset_result_dir):
    """
    Given a directory containing trials for a SINGLE dataset file (e.g., .../sergio_...seed=0),
    finds the trial with the best selection metric and returns its full configuration.
    """
    best_metric = -float('inf')
    best_config = None
    found_any = False

    if not os.path.exists(dataset_result_dir):
        return None

    for trial_file in os.listdir(dataset_result_dir):
        if not trial_file.endswith('.json'):
            continue
        
        try:
            with open(os.path.join(dataset_result_dir, trial_file), 'r') as f:
                data = json.load(f)
            
            metrics = data.get('metrics', {})
            # Selection Metric: Intv-AUPRC / E-SHD
            intv_auprc = metrics.get('intv_auprc', 0)
            eshd = metrics.get('eshd', 1)
            # Avoid division by zero or extremely small numbers
            if eshd < 1e-6: eshd = 0.1 
            
            metric = intv_auprc / eshd
            
            if metric > best_metric:
                best_metric = metric
                best_config = data.get('hyperparameters', {})
                found_any = True
        except Exception as e:
            print(f"Error reading {trial_file}: {e}")
            continue
            
    return best_config

def run_ablations():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_workers", type=int, default=4)
    parser.add_argument("--gpu_ids", type=str, default="0")
    args = parser.parse_args()
    
    gpu_list = [int(x) for x in args.gpu_ids.split(',')]
    
    if not os.path.exists(RESULTS_SEARCH_ROOT):
        print(f"❌ Error: Search root not found at {RESULTS_SEARCH_ROOT}")
        return

    # 1. Identify all unique datasets (folders) in the search results
    dataset_dirs = [
        d for d in os.listdir(RESULTS_SEARCH_ROOT) 
        if os.path.isdir(os.path.join(RESULTS_SEARCH_ROOT, d))
    ]
    
    print(f"Found {len(dataset_dirs)} dataset configurations in {RESULTS_SEARCH_ROOT}")

    processes = []
    
    # 2. Iterate through EACH dataset folder
    for dataset_dir_name in sorted(dataset_dirs):
        full_dataset_dir = os.path.join(RESULTS_SEARCH_ROOT, dataset_dir_name)
        
        # Find the specific best params for THIS dataset/seed
        best_config = get_best_config_for_dataset(full_dataset_dir)
        
        if best_config is None:
            print(f"⚠️  No valid trials found in {dataset_dir_name}. Skipping.")
            continue

        # 3. Run all ablation variants for this specific dataset config
        for ablation in ABLATIONS:
            # Create a dedicated config for this ablation run
            ablation_config = best_config.copy()
            ablation_config['ablation_type'] = ablation
            ablation_config['model_type'] = f"ablation_{ablation}"
            
            # Construct a unique save path: results/ablation_study/{ablation_type}/{dataset_name_dir}/result.json
            # Note: We don't need 'trial_XX' since we are doing 1 run per ablation per dataset
            save_dir = os.path.join(ABLATION_OUTPUT_ROOT, ablation, dataset_dir_name)
            save_path = os.path.join(save_dir, "result.json")
            ablation_config['results_save_path'] = save_path
            
            if os.path.exists(save_path):
                # print(f"Skipping existing: {ablation} on {dataset_dir_name}")
                continue

            # Manage Worker Pool
            while len(processes) >= args.max_workers:
                # Poll processes to see if any are finished
                for p in processes:
                    if p.poll() is not None:
                        processes.remove(p)
                        break
                time.sleep(0.1)
            
            gpu = gpu_list[len(processes) % len(gpu_list)]
            
            print(f"🚀 Launching {ablation} | {dataset_dir_name[:30]}... | GPU {gpu}")
            
            cmd = [
                "python", WORKER_SCRIPT,
                "--config_json", json.dumps(ablation_config),
                "--cuda", str(gpu)
            ]
            
            # Start process without blocking
            p = subprocess.Popen(cmd)
            processes.append(p)

    # Wait for remaining jobs
    for p in processes:
        p.wait()
    
    print("\n✅ All ablations completed.")

if __name__ == "__main__":
    run_ablations()