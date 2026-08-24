# run_baseline_experiments_single_task.py

import os
import re
import time
import argparse
import subprocess
from pathlib import Path
from multiprocessing import Pool
import pandas as pd
from tqdm import tqdm
import itertools

# --- Configuration ---
BASELINE_SCRIPTS = {
    "dcdi": "evaluate_dcdi_single_task.py",
    "igsp": "evaluate_igsp_single_task.py",
    "jcipc": "evaluate_jcipc_single_task.py",
}

METRICS_TO_CAPTURE = [
    "AUROC", "AUPRC", "INTV_AUROC", "INTV_AUPRC", "ESHD", "ESID",
]

# --- GPU Management Functions ---
def get_gpu_count() -> int:
    NVIDIA_SMI_PATH = "/usr/bin/nvidia-smi"
    try:
        if not os.path.exists(NVIDIA_SMI_PATH): return 0
        result = subprocess.run([NVIDIA_SMI_PATH, "--query-gpu=count", "--format=csv,noheader"], capture_output=True, text=True, check=True)
        return int(result.stdout.strip().splitlines()[0])
    except Exception: return 0

def get_process_environment(gpu_id: int) -> dict:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    return env

def get_problem_setup(filename: str) -> str:
    if "sergio" in filename: return "sergio"
    if "synthetic" in filename and "graph=er" in filename: return "synthetic_er"
    if "synthetic" in filename and "graph=sf" in filename: return "synthetic_sf"
    if "linear" in filename: return "linear_gaussian" # Simple auto-detection attempt
    return "unknown"


def run_single_experiment(task: dict) -> dict:
    baseline = task['baseline']
    pk_file = task['pk_file']
    problem_setup = task['problem_setup']
    use_gpu = task.get('use_gpu', False)
    gpu_id = task.get('gpu_id', 0)
    linear_gaussian = task.get('linear_gaussian', False)
    eval_script = BASELINE_SCRIPTS.get(baseline)

    if not eval_script or not pk_file.exists():
        return {}

    command = [
        "python", eval_script, str(pk_file), "--run-structural-metrics",
    ]
    
    if linear_gaussian:
        command.append("--linear-gaussian")
    
    if baseline == 'dcdi' and use_gpu:
        command.append("--gpu")
    
    job_description = f"{baseline} on {pk_file.name}"
    
    start_time = time.time()
    full_stdout = []
    
    try:
        proc_env = get_process_environment(gpu_id) if use_gpu and baseline == 'dcdi' else os.environ.copy()
        
        # FIX: Combine stderr into stdout to prevent pipe deadlocks
        with subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=proc_env
        ) as process:
            for line in process.stdout:
                tqdm.write(line.strip())
                full_stdout.append(line)
                
            process.wait() # Ensure the process has completely finished

        if process.returncode != 0:
            raise subprocess.CalledProcessError(process.returncode, process.args, "".join(full_stdout))

    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        tqdm.write(f"--- ERROR during {baseline} on {pk_file.name} ---")
        return {
            "filename": pk_file.name, "baseline": baseline, "problem_setup": problem_setup,
            "runtime": time.time() - start_time, "status": "failed",
            # FIX: Only output the combined stream here
            "error": f"OUTPUT: {''.join(full_stdout[-15:])}" 
        }

    end_time = time.time()
    stdout_str = "".join(full_stdout)
    results = {
        "filename": pk_file.name, "baseline": baseline, "problem_setup": problem_setup,
        "runtime": end_time - start_time, "status": "success",
    }

    for metric in METRICS_TO_CAPTURE:
        match = re.search(rf"^{metric}:\s*([\d\.\-]+)", stdout_str, re.MULTILINE | re.IGNORECASE)
        results[metric] = float(match.group(1)) if match else None

    return results


def main():
    parser = argparse.ArgumentParser(description="Run baseline experiments.")
    parser.add_argument("--data-dir", type=str, default="store", help="Data directory.")
    parser.add_argument("--results-dir", type=str, default="results", help="Results directory.")
    parser.add_argument("--workers", type=int, default=40, help="Parallel processes.")
    parser.add_argument("--baselines", nargs='+', default=["igsp", "jcipc", "dcdi"], choices=BASELINE_SCRIPTS.keys())
    parser.add_argument("--no-gpu", action="store_true", help="Disable GPU.")
    # --- NEW ARGUMENT ---
    parser.add_argument("--linear-gaussian", action="store_true", help="Enable Linear Gaussian metrics (I-CPDAG SHD).")
    
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    use_gpu = not args.no_gpu
    num_workers = args.workers

    if not data_dir.exists():
        print(f"Error: Data directory '{data_dir}' not found.")
        return

    gpu_cycle = itertools.cycle(range(get_gpu_count())) if use_gpu and 'dcdi' in args.baselines else None

    print(f"🔍 Scanning for .pk files in '{data_dir}'...")
    all_pk_files = sorted(list(data_dir.glob("*.pk")))
    tasks = []
    
    for baseline in args.baselines:
        for pk_file in all_pk_files:
            problem_setup = get_problem_setup(pk_file.name)
            task_info = {
                "baseline": baseline, "pk_file": pk_file,
                "problem_setup": problem_setup, "use_gpu": use_gpu,
                "linear_gaussian": args.linear_gaussian 
            }
            if use_gpu and baseline == 'dcdi' and gpu_cycle:
                task_info["gpu_id"] = next(gpu_cycle)
            tasks.append(task_info)

    if not tasks:
        print("No tasks to run.")
        return

    print(f"✅ Created {len(tasks)} tasks. (Linear Gaussian: {args.linear_gaussian})")
    print(f"   Using {num_workers} parallel workers.")

    with Pool(num_workers) as pool:
        pbar = tqdm(pool.imap(run_single_experiment, tasks), total=len(tasks), desc="Running Experiments")
        for result in pbar:
            if not result: continue
            
            baseline = result.get('baseline')
            problem = result.get('problem_setup')
            if not baseline: continue

            output_path = results_dir / baseline / problem
            output_path.mkdir(parents=True, exist_ok=True)
            output_file = output_path / "results.csv"

            cols = ["filename", "runtime", "status"] + METRICS_TO_CAPTURE + ["error"]
            result_df = pd.DataFrame([result]).reindex(columns=[c for c in cols if c in result.keys()])
            result_df.to_csv(output_file, mode='a', header=not output_file.exists(), index=False)
            pbar.set_postfix_str(f"Saved: {baseline}/{problem}")

    print("\n🎉 All experiments finished.")

if __name__ == "__main__":
    main()