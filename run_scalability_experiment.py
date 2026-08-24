import os
import sys
import shutil
import subprocess
import argparse
from pathlib import Path

# --- Configuration ---
NODE_SIZES = [10, 30, 50]
N_SERGIO = 20
N_ER_GP = 20
N_SF_GP = 0

# Number of trials per dataset
NUM_TRIALS_PER_DATASET = 100
TIMEOUT = 7200 

# --- CONCURRENCY SETTING ---
# Number of parallel jobs to run on a SINGLE GPU.
# Set to 2 or 3 depending on VRAM usage.
JOBS_PER_GPU = 10

# Directories
STORE_DIR = Path("store")
BASE_DATA_DIR = Path("datasets_scalability")
BASE_RESULTS_DIR = Path("results_scalability")

# Script paths
GENERATE_SCRIPT = "generate_data.py"
EXPERIMENT_SCRIPT = "run_metacadi_experiments.py"

def run_command(cmd, description):
    print(f"\n▶️  Running: {description}")
    try:
        subprocess.run(cmd, check=True, text=True)
        print(f"✅ Finished: {description}")
    except subprocess.CalledProcessError as e:
        print(f"❌ Error during '{description}' (Exit Code {e.returncode})")
        sys.exit(1)

def get_gpu_count():
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=count", "--format=csv,noheader"], capture_output=True, text=True, check=True)
        return int(result.stdout.strip().splitlines()[0])
    except Exception: return 0

def phase_1_generate_data_all():
    print("\n" + "="*60 + "\n🚀 PHASE 1: DATA GENERATION (Sequential)\n" + "="*60)
    BASE_DATA_DIR.mkdir(parents=True, exist_ok=True)

    for d in NODE_SIZES:
        print(f"\n--- Generating datasets for d={d} ---")
        
        # Original sequential generation (safe)
        cmd = [
            sys.executable, GENERATE_SCRIPT,
            "--n_nodes", str(d),
            "--n_sergio", str(N_SERGIO),
            "--n_er_gp", str(N_ER_GP),
            "--n_sf_gp", str(N_SF_GP),
            "--clear_store"
        ]
        run_command(cmd, f"Data Generation (d={d})")

        dest_dir = BASE_DATA_DIR / f"d{d}"
        dest_dir.mkdir(parents=True, exist_ok=True)

        pk_files = list(STORE_DIR.glob("*.pk"))
        if not pk_files:
            print(f"❌ No .pk files found in {STORE_DIR} for d={d}!")
            sys.exit(1)

        for pk_file in pk_files:
            shutil.move(str(pk_file), str(dest_dir / pk_file.name))
        
        print(f"✅ Moved {len(pk_files)} datasets to {dest_dir}")

def phase_2_run_experiment_for_d(d_val):
    print("\n" + "="*60 + f"\n🚀 PHASE 2: TRAINING (MetaCaDI-Analytical) for d={d_val}\n" + "="*60)

    if d_val not in NODE_SIZES:
        print(f"❌ Error: d={d_val} is not in configured {NODE_SIZES}")
        sys.exit(1)

    gpu_count = get_gpu_count()
    if gpu_count == 0:
        print("❌ Error: No GPUs detected.")
        sys.exit(1)

    # Calculate total workers based on JOBS_PER_GPU multiplier
    max_workers = gpu_count * JOBS_PER_GPU
    print(f"ℹ️  Configuration: {gpu_count} GPUs x {JOBS_PER_GPU} jobs/GPU = {max_workers} total workers.")

    current_data_dir = BASE_DATA_DIR / f"d{d_val}"
    current_results_dir = BASE_RESULTS_DIR / f"d{d_val}"

    if not current_data_dir.exists() or not list(current_data_dir.glob("*.pk")):
        print(f"❌ Error: No data found in {current_data_dir}. Run --generate_only first.")
        sys.exit(1)

    cmd = [
        sys.executable, EXPERIMENT_SCRIPT,
        "--dataset_dir", str(current_data_dir),
        "--model_type", "base",
        "--results_dir", str(current_results_dir),
        "--num_trials", str(NUM_TRIALS_PER_DATASET),
        "--max_workers", str(max_workers),
        "--timeout", str(TIMEOUT)
    ]
    
    run_command(cmd, f"MetaCaDI Experiments (d={d_val})")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--generate_only", action="store_true", help="Generate all datasets (sequentially).")
    group.add_argument("--run_d", type=int, choices=NODE_SIZES, help="Run training for specific d.")
    
    args = parser.parse_args()

    if args.generate_only:
        phase_1_generate_data_all()
    elif args.run_d:
        phase_2_run_experiment_for_d(args.run_d)

    print("\n✅ Done!")