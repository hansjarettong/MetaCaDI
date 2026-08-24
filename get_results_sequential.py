import os
import subprocess
import multiprocessing
import time
import re
import argparse

DEFAULT_STORE_PATH = "./store"
DEFAULT_RESULTS_PATH = "./results/bacadi_sequential"
WORKER_SCRIPT = "bacadi_sequential_worker.py"

default_configs = {
    "h_latent": 5., "h_interv": 5., "h_theta": 500.,
    "n_steps": 2000, "n_particles": 20, "lambda_regul": 1.0, "lr": 0.005
}

fast_configs = {
    "h_latent": 5., "h_interv": 5., "h_theta": 500.,
    "n_steps": 1, "n_particles": 5, "lambda_regul": 1.0, "lr": 0.005
} # this is just for quick testing (checking if the pipeline completes)

def generate_command(filename_path, config, results_path, linear_gaussian=False):
    abs_file_path = os.path.abspath(filename_path)
    abs_results_path = os.path.abspath(results_path)
    
    cmd_parts = ["python", WORKER_SCRIPT]
    cmd_parts.append(f"--file {abs_file_path}")
    cmd_parts.append(f"--out {abs_results_path}")
    
    if linear_gaussian:
        cmd_parts.append("--linear_gaussian")
    
    for k, v in config.items():
        cmd_parts.append(f"--{k} {v}")
    
    if "sf" in filename_path:
        cmd_parts.append("--graph_prior sf")
    elif "er" in filename_path:
        cmd_parts.append("--graph_prior er")
        
    return " ".join(cmd_parts)

def run_commands_safely(commands, log_dir="logs_sequential"):
    os.makedirs(log_dir, exist_ok=True)
    prepared_cmds = []
    
    for i, cmd in enumerate(commands):
        match = re.search(r'--file (\S+)', cmd)
        dataset_name = match.group(1).split(os.sep)[-1] if match else f"job_{i}"
        log_file = os.path.join(log_dir, f"log_{dataset_name}.out")
        full_cmd = f"nohup {cmd} > {log_file} 2>&1 &"
        prepared_cmds.append(full_cmd)

    total_cores = multiprocessing.cpu_count()
    max_parallel = max(1, total_cores - 2)
    print(f"Running {len(commands)} jobs on {max_parallel} cores...")

    processes = []
    idx = 0
    while idx < len(prepared_cmds) or processes:
        processes = [p for p in processes if p.poll() is None]
        while idx < len(prepared_cmds) and len(processes) < max_parallel:
            print(f"Launching job {idx + 1}/{len(prepared_cmds)}")
            subprocess.Popen(prepared_cmds[idx], shell=True)
            idx += 1
        time.sleep(2)

    print("All jobs completed.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="default", choices=["default", "fast"])
    parser.add_argument("--data_dir", type=str, default=DEFAULT_STORE_PATH)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--linear_gaussian", action="store_true", help="Enable Linear Gaussian metrics (I-CPDAG).")
    
    args = parser.parse_args()

    if args.output_dir:
        res_path = args.output_dir
    else:
        res_path = f"{DEFAULT_RESULTS_PATH}_{args.config}" if args.config == "fast" else DEFAULT_RESULTS_PATH

    if not os.path.exists(args.data_dir):
        print(f"Error: Data directory '{args.data_dir}' not found.")
        exit(1)

    all_files = [f for f in os.listdir(args.data_dir) if f.endswith(".pk")]
    if not all_files:
        print("No .pk files found.")
        exit(0)
    
    cfg = fast_configs if args.config == "fast" else default_configs
    
    # Pass args.linear_gaussian to command generator
    commands = [generate_command(os.path.join(args.data_dir, f), cfg, res_path, args.linear_gaussian) for f in all_files]
    run_commands_safely(commands)