# run_metacadi_experiments.py

import os
import subprocess
import json
import random
import numpy as np
import argparse
import itertools
import multiprocessing
from pathlib import Path
from tqdm import tqdm
import sys

# --- Configuration ---
MODEL_MODULE_MAP = {
    "base": "metacadi_base",
    "intv_maml": "metacadi_intv_maml",
    "full_maml": "metacadi_full_maml",
    "complete_maml" : "metacadi_complete_maml",
}
WORKER_SCRIPT = "train_single_trial_metacadi.py"

# --- Helper Functions ---
def get_hyperparam_space(model_type):
    space = {
        "epochs": {"value": 1000},
        "lr": {"distribution": "log_uniform_values", "min": 1e-4, "max": 5e-2},
        "weight_decay": {"distribution": "log_uniform_values", "min": 1e-5, "max": 1.0},
        "prior_p": {"distribution": "log_uniform_values", "min": 1e-4, "max": 0.1},
        "h_units_to_node_ratio": {"distribution": "uniform", "min": 0.25, "max": 1.5},
        "zeta_h_units_to_node_ratio": {"distribution": "uniform", "min": 0.5, "max": 2.0},
        "elbo_regr": {"distribution": "log_uniform_values", "min": 0.01, "max": 10.0},
        "lambda_independence": {"distribution": "uniform", "min": 0.0, "max": 10.0},
        "lambda_sparsity": {"distribution": "uniform", "min": 0.0, "max": 5.0},
        "lr_plateau_factor": {"distribution": "uniform", "min": 0.1, "max": 0.5},
        "gumbel_temperature_interv": {"distribution": "uniform", "min": 0.5, "max": 2.0},
        "gumbel_temperature_initial_graph": {"distribution": "uniform", "min": 1.0, "max": 5.0},
        "gumbel_temperature_final_graph": {"distribution": "uniform", "min": 0.1, "max": 0.5},
        "gumbel_anneal_epochs_ratio_graph": {"distribution": "uniform", "min": 0.7, "max": 0.9},
        "clip_grad_norm": {"values": [0.0, 0.5, 1.0, 2.0]},
        "n_hidden_layers": {"values": [0, 1, 2, 3]},
        "zeta_n_hidden_layers": {"values": [1, 2, 3, 4]},
        "lr_plateau_patience": {"distribution": "q_uniform", "q": 1, "min": 15, "max": 30},
        "early_stop_patience": {"distribution": "q_uniform", "q": 1, "min": 40, "max": 60},
        "order_type": {"value": "topk"},
        "ho_prediction_samples": {"value": 100},
        "ho_metrics_samples": {"value": 100},
    }
    if "intv_maml" in model_type or "full_maml" in model_type:
        space.update({
            "inner_lr_intv": {"values": [0.005, 0.01, 0.05]}, "num_inner_steps_intv": {"values": [1, 3, 5]}})
    if "full_maml" in model_type:
        space.update({
            "inner_lr_obs": {"values": [0.005, 0.01, 0.05]}, "num_inner_steps_obs": {"values": [1, 3, 5]}})
    if "complete_maml" in model_type:
        space.update({
            "inner_lr_obs": {"values": [0.005, 0.01, 0.05]}, 
            "inner_lr_intv": {"values": [0.005, 0.01, 0.05]},
            "inner_lr_dag": {"values": [0.01, 0.1, 0.5]},  
            "num_inner_steps": {"values": [1, 3, 5]}       
        })
    return space

def sample_random_config(hyperparam_space):
    config = {}
    for name, definition in hyperparam_space.items():
        if "value" in definition: config[name] = definition["value"]
        elif "values" in definition: config[name] = random.choice(definition["values"])
        elif "distribution" in definition:
            dist, min_val, max_val = definition["distribution"], definition["min"], definition["max"]
            if dist == "uniform": config[name] = random.uniform(min_val, max_val)
            elif dist == "log_uniform_values":
                log_min, log_max = np.log(min_val), np.log(max_val)
                config[name] = np.exp(random.uniform(log_min, log_max))
            elif dist == "q_uniform":
                q = definition["q"]; val = random.uniform(min_val, max_val)
                config[name] = int(round(val / q) * q)
    if config["early_stop_patience"] <= config["lr_plateau_patience"]:
        config["early_stop_patience"] = config["lr_plateau_patience"] + random.randint(5, 20)
    return config

def get_gpu_count():
    NVIDIA_SMI_PATH = "/usr/bin/nvidia-smi"
    try:
        if not os.path.exists(NVIDIA_SMI_PATH): return 0
        result = subprocess.run([NVIDIA_SMI_PATH, "--query-gpu=count", "--format=csv,noheader"], capture_output=True, text=True, check=True)
        return int(result.stdout.strip().splitlines()[0])
    except Exception: return 0

def run_job(job_config):
    command, gpu_id, job_identifier, timeout_seconds = job_config
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    
    try:
        process = subprocess.run(command, capture_output=True, text=True, env=env, check=True, timeout=timeout_seconds)
        return (job_identifier, "SUCCESS", process.stdout)
    except subprocess.TimeoutExpired as e:
        return (job_identifier, "FAILED", f"TIMEOUT ({timeout_seconds}s)\nSTDOUT: {e.stdout}\nSTDERR: {e.stderr}")
    except subprocess.CalledProcessError as e:
        return (job_identifier, "FAILED", f"RUNTIME ERROR (Exit {e.returncode})\nSTDOUT: {e.stdout}\nSTDERR: {e.stderr}")
    except Exception as e:
        return (job_identifier, "FAILED", f"LAUNCHER ERROR: {e}")

def main(args):
    if not Path(WORKER_SCRIPT).exists():
        print(f"Error: Worker script '{WORKER_SCRIPT}' not found.")
        sys.exit(1)

    all_known = list(MODEL_MODULE_MAP.keys())
    if args.model_type == "all": models = all_known
    else: models = args.model_type.split('+')

    num_gpus = get_gpu_count()
    if num_gpus == 0:
        print("❌ No GPUs detected.")
        sys.exit(1)
    
    gpu_devices = list(range(num_gpus))
    max_workers = args.max_workers if args.max_workers > 0 else num_gpus
    
    print(f"✅ Detected {num_gpus} GPUs. Using {max_workers} parallel workers.")
    if args.linear_gaussian:
        print("⚠️  Running in LINEAR GAUSSIAN mode (I-CPDAG metrics enabled).")

    dataset_files = sorted(list(Path(args.dataset_dir).glob("*.pk")))
    if not dataset_files:
        print(f"❌ Error: No .pk files found in '{args.dataset_dir}'.")
        sys.exit(1)

    jobs_to_run = []
    gpu_cycle = itertools.cycle(gpu_devices)
    
    for model_type in models:
        for dataset_path in dataset_files:
            dataset_name = dataset_path.stem
            search_results_dir = Path(args.results_dir) / model_type / dataset_name
            search_results_dir.mkdir(parents=True, exist_ok=True)
            hyperparam_space = get_hyperparam_space(model_type)

            for i in range(args.num_trials):
                trial_config = sample_random_config(hyperparam_space)
                trial_identifier = f"{model_type}__{dataset_name}__trial_{i+1:03d}"
                trial_config.update({
                    'trial_num': i + 1, 'trial_identifier': trial_identifier,
                    'model_type': model_type, 'dataset_path': str(dataset_path.resolve()),
                    'skip_sid': args.skip_sid,
                    'linear_gaussian': args.linear_gaussian, # <--- PASSED HERE
                    'results_save_path': str((search_results_dir / f"trial_{i+1:03d}.json").resolve())
                })
                
                assigned_gpu = next(gpu_cycle)
                command = [
                    sys.executable, '-u', WORKER_SCRIPT,
                    '--config_json', json.dumps(trial_config),
                    '--cuda', '0' 
                ]
                jobs_to_run.append((command, assigned_gpu, trial_identifier, args.timeout))

    print(f"\n--- Starting {len(jobs_to_run)} jobs ---")
    failed_count = 0
    with multiprocessing.Pool(processes=max_workers) as pool:
        with tqdm(total=len(jobs_to_run)) as pbar:
            for job_id, status, message in pool.imap_unordered(run_job, jobs_to_run):
                if status == "FAILED":
                    failed_count += 1
                    tqdm.write(f"\n❌ JOB FAILED: {job_id}\n{message}\n")
                pbar.update(1)

    print(f"\nCompleted. Failed jobs: {failed_count}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", type=str, default="store/")
    parser.add_argument("--model_type", type=str, required=True)
    parser.add_argument("--num_trials", type=int, default=100)
    parser.add_argument("--results_dir", type=str, default="results/parallel_search/")
    parser.add_argument("--max_workers", type=int, default=0)
    parser.add_argument("--skip_sid", action="store_true")
    parser.add_argument("--timeout", type=int, default=3600)
    # --- NEW ARGUMENT ---
    parser.add_argument("--linear_gaussian", action="store_true", help="Enable Linear Gaussian metrics (I-CPDAG SHD).")
    main(parser.parse_args())