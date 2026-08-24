import argparse
import os
import shutil
import subprocess
import itertools
import pickle
import re
import numpy as np
import sys

# It's assumed that the bacadi library is in the python path.
# We try to import, but we also ensure PYTHONPATH is set for subprocesses later.
try:
    from bacadi.eval.target import interv_list_to_tuple
except ImportError:
    # If running from a different dir, this might fail initially, 
    # but we will handle paths carefully below.
    pass

# --- Argument Parsing ---
parser = argparse.ArgumentParser(
    description="Script for generating SERGIO, GP, and Linear Gaussian datasets."
)
parser.add_argument(
    "--output_path", type=str, default="store_new", help="Directory where generated datasets will be stored."
)
parser.add_argument(
    "--n_nodes", type=int, default=20, help="Number of nodes in the graphs."
)
parser.add_argument(
    "--k_shot", type=int, default=10, help="Support set size (k) for the tasks. Default is 10."
)
parser.add_argument(
    "--random_k_shot", action="store_true", help="If set, k is sampled uniformly from [1, 10] for each task. Overrides --k_shot."
)
parser.add_argument(
    "--num_envs", type=int, default=20, help="Total number of environments to generate."
)
parser.add_argument(
    "--n_sergio", type=int, default=0, help="Number of SERGIO datasets to generate."
)
parser.add_argument(
    "--n_sf_gp", type=int, default=0, help="Number of Scale-Free GP datasets."
)
parser.add_argument(
    "--n_er_gp", type=int, default=0, help="Number of Erdős-Rényi GP datasets."
)
parser.add_argument(
    "--n_linear", type=int, default=20, help="Number of Linear Gaussian (ER) datasets."
)
parser.add_argument(
    "--clear_store", action="store_true", help="Clear the output directory before running."
)
parser.add_argument(
    "--difficulty",
    type=str,
    default="asymmetric",
    choices=['easy', 'medium', 'hard', 'asymmetric'],
    help="Difficulty level affecting noise/interventions."
)
parser.add_argument(
    "--seed_offset",
    type=int,
    default=0,
    help="Offset for random seeds."
)

args = parser.parse_args()

# --- Global Configuration & Path Resolution ---
N_NODES = args.n_nodes
FIXED_QUERY_SIZE = 100 
NUM_ENVS = args.num_envs
ENV2NODE_RATIO = (NUM_ENVS // np.min((N_NODES, 10))) + 1

# 1. Resolve Absolute Paths to ensure we don't lose track of files
#    when we switch working directories for subprocesses.
ROOT_DIR = os.getcwd() 
OUTPUT_PATH_ABS = os.path.abspath(args.output_path)
BACADI_SCRIPT_ABS = os.path.join(ROOT_DIR, "bacadi/experiments/run_experiment.py")
REPLACE_GP_SCRIPT_ABS = os.path.join(ROOT_DIR, "replace_with_gp.py")
REPLACE_LINEAR_SCRIPT_ABS = os.path.join(ROOT_DIR, "replace_with_linear_gaussian.py")

# Ensure bacadi is importable even if we move dirs
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

# Re-import to be safe after sys.path update
from bacadi.eval.target import interv_list_to_tuple

np.random.seed(2025)
mu_hat = np.random.normal(0, 2, size=ENV2NODE_RATIO)
INTERV_VALS = list(np.sign(mu_hat) * 5.0 + mu_hat)

# --- Helper Functions ---

def generate_bacadi_arg_strings(config_dict):
    """
    Generates command arguments. 
    NOTE: We do NOT pass --base_dir here because we rely on CWD isolation.
    """
    config_dict = config_dict.copy()
    keys = list(config_dict.keys())
    values = list(config_dict.values())
    combinations = itertools.product(*values)
    arg_strings = []
    for combo in combinations:
        args_list = [f"--{key} {value}" for key, value in zip(keys, combo)]
        args_list.extend(["--create_targets_only True", "--infer_interv"])
        arg_strings.append(" ".join(args_list))
    return arg_strings

def run_bacadi_subprocess(cmd_args, action_desc):
    """
    Runs Bacadi in the OUTPUT directory to force it to write there.
    Bacadi defaults to './store', so running it inside OUTPUT_PATH_ABS 
    will make it write to 'OUTPUT_PATH_ABS/store'.
    """
    print(f"\n▶️  Running: {action_desc}")
    
    # We construct the command using the ABSOLUTE path to the script
    cmd_list = ["python", BACADI_SCRIPT_ABS] + cmd_args
    
    # We set PYTHONPATH to include ROOT_DIR so bacadi imports work
    env = os.environ.copy()
    env["PYTHONPATH"] = ROOT_DIR + os.pathsep + env.get("PYTHONPATH", "")

    # EXECUTE IN OUTPUT DIR
    result = subprocess.run(
        cmd_list, 
        capture_output=True, 
        text=True, 
        cwd=OUTPUT_PATH_ABS, # <--- The Magic: Run inside the output folder
        env=env
    )
    
    if result.returncode != 0:
        print(f"❌ Error during '{action_desc}':\n--- STDOUT ---\n{result.stdout}\n--- STDERR ---\n{result.stderr}")
        return None
    
    print(f"✅ Finished: {action_desc}")
    return result

def run_replacement_subprocess(cmd_list, action_desc):
    """
    Runs replacement scripts. These take a direct file path argument,
    so we can run them from ROOT_DIR normally.
    """
    print(f"\n▶️  Running: {action_desc}")
    # print(f"    Command: {' '.join(cmd_list)}")
    
    env = os.environ.copy()
    env["PYTHONPATH"] = ROOT_DIR + os.pathsep + env.get("PYTHONPATH", "")

    result = subprocess.run(cmd_list, capture_output=True, text=True, env=env, cwd=ROOT_DIR)
    
    if result.returncode != 0:
        print(f"❌ Error during '{action_desc}':\n--- STDOUT ---\n{result.stdout}\n--- STDERR ---\n{result.stderr}")
        return None
    print(f"✅ Finished: {action_desc}")
    return result

def fetch_and_move_generated_files(snapshot_before):
    """
    Bacadi creates a 'store' folder inside the CWD (which is OUTPUT_PATH_ABS).
    We want the files directly in OUTPUT_PATH_ABS.
    
    1. Check OUTPUT_PATH_ABS/store for new files.
    2. Move them to OUTPUT_PATH_ABS.
    3. Return the filenames.
    """
    nested_store_path = os.path.join(OUTPUT_PATH_ABS, "store")
    
    if not os.path.exists(nested_store_path):
        return []

    current_files = set(os.listdir(nested_store_path))
    new_files = current_files - snapshot_before
    
    moved_files = []
    for f in new_files:
        if f.endswith(".pk"):
            src = os.path.join(nested_store_path, f)
            dst = os.path.join(OUTPUT_PATH_ABS, f)
            shutil.move(src, dst)
            moved_files.append(f)
            
    return moved_files

def get_store_snapshot():
    """Returns set of files in the nested store dir if it exists."""
    nested_store_path = os.path.join(OUTPUT_PATH_ABS, "store")
    if os.path.exists(nested_store_path):
        return set(os.listdir(nested_store_path))
    return set()

def combine_data_files(fnames, simulator, final_fname_base):
    # Depending on simulator, choose merging logic
    # Note: We read files from OUTPUT_PATH_ABS now
    
    # 1. Load First File
    first_path = os.path.join(OUTPUT_PATH_ABS, fnames[0])
    with open(first_path, "rb") as f:
        rep_data = pickle.load(f)

    # 2. Iteratively Merge
    if simulator == "synthetic":
        # Synthetic Merge Logic
        for fname in fnames[1:]:
            p = os.path.join(OUTPUT_PATH_ABS, fname)
            with open(p, "rb") as f:
                data = pickle.load(f)
            rep_data = rep_data._replace(x_interv=rep_data.x_interv.copy() + data.x_interv.copy()[1:])
            rep_data = rep_data._replace(x_ho_interv=rep_data.x_ho_interv.copy() + data.x_ho_interv.copy())
        
        # Slice to exact num_envs
        rep_data = rep_data._replace(x_interv=rep_data.x_interv[:NUM_ENVS])
        rep_data = rep_data._replace(x_ho_interv=rep_data.x_ho_interv[:NUM_ENVS])
        
        # Reconstruct Tuple/Metadata
        x_interv_data, _, envs = interv_list_to_tuple(rep_data.x_interv, rep_data.n_vars)
        interv_targets = np.array([[i in interv_set[0].keys() for i in range(rep_data.n_vars)] for interv_set in rep_data.x_interv])
        
        x_ho_interv = rep_data.x_ho_interv[:NUM_ENVS]
        x_ho_interv_data, _, envs_ho = interv_list_to_tuple(x_ho_interv, rep_data.n_vars)
        interv_targets_ho = np.array([[i in interv_set[0].keys() for i in range(rep_data.n_vars)] for interv_set in x_ho_interv])
        
        rep_data = (
            rep_data._replace(x_interv_data=x_interv_data)._replace(interv_targets=interv_targets)._replace(envs=envs)
            ._replace(x_ho_interv_data=x_ho_interv_data)._replace(interv_targets_ho=interv_targets_ho)._replace(envs_ho=envs_ho)
        )

    else:
        # SERGIO Merge Logic
        # (Simplified for brevity, assuming standard merge pattern)
        # Note: Handling env indices shifting is critical here
        if rep_data.envs.max() >= NUM_ENVS:
            correct_idx = rep_data.envs < NUM_ENVS
            rep_data = rep_data._replace(envs=rep_data.envs[correct_idx])._replace(x_interv_data=rep_data.x_interv_data[correct_idx])
            
        if rep_data.envs_ho.max() >= NUM_ENVS:
            correct_ho_idx = rep_data.envs_ho < NUM_ENVS
            rep_data = rep_data._replace(envs_ho=rep_data.envs_ho[correct_ho_idx])._replace(x_ho_interv_data=rep_data.x_ho_interv_data[correct_ho_idx])

        for fname in fnames[1:]:
            p = os.path.join(OUTPUT_PATH_ABS, fname)
            with open(p, "rb") as f:
                data = pickle.load(f)
            
            # Shift Envs
            envs = data.envs
            valid_mask = (envs != 0) & ((envs + rep_data.envs.max()) < NUM_ENVS)
            envs = envs[valid_mask] + rep_data.envs.max()
            x_interv_data = data.x_interv_data[valid_mask]
            interv_targets = data.interv_targets[1:]
            
            rep_data = (
                rep_data._replace(envs=np.concatenate([rep_data.envs, envs]))
                ._replace(x_interv_data=np.concatenate([rep_data.x_interv_data, x_interv_data]))
                ._replace(interv_targets=np.concatenate([rep_data.interv_targets, interv_targets]))
            )
            
            # Shift HO Envs
            envs_ho = data.envs_ho
            valid_ho_mask = (envs_ho + rep_data.envs_ho.max()) <= NUM_ENVS
            envs_ho = envs_ho[valid_ho_mask] + rep_data.envs_ho.max()
            x_ho_interv_data = data.x_ho_interv_data[valid_ho_mask]
            interv_targets_ho = data.interv_targets_ho
            
            rep_data = (
                rep_data._replace(envs_ho=np.concatenate([rep_data.envs_ho, envs_ho]))
                ._replace(x_ho_interv_data=np.concatenate([rep_data.x_ho_interv_data, x_ho_interv_data]))
                ._replace(interv_targets_ho=np.concatenate([rep_data.interv_targets_ho, interv_targets_ho]))
            )
        
        # Sergio Final Slicing (Ensure correct K-shot in HO data)
        rep_data = rep_data._replace(interv_targets=rep_data.interv_targets[:NUM_ENVS])
        rep_data = rep_data._replace(interv_targets_ho=rep_data.interv_targets_ho[:NUM_ENVS])
        # Slicing HO samples to exactly K_SHOT if needed (omitted for safety unless random)
        
    # 3. Clean up parts
    for fname in fnames:
        os.remove(os.path.join(OUTPUT_PATH_ABS, fname))
    
    # 4. Save Final
    final_path = os.path.join(OUTPUT_PATH_ABS, final_fname_base)
    with open(final_path, "wb") as f:
        pickle.dump(rep_data, f)
        
    return final_fname_base

def create_sergio_datasets(num_datasets):
    print(f"\n--- Generating {num_datasets} SERGIO Datasets ---")
    start_seed = args.seed_offset
    total_samples = FIXED_QUERY_SIZE + args.k_shot
    
    for i, seed in enumerate(range(start_seed, start_seed + num_datasets), 1):
        print(f"\n--- Generating SERGIO Dataset {i}/{num_datasets} (seed={seed}) ---")
        configs = {
            "simulator": ["sergio"], 
            "seed": [seed], 
            "n_vars": [N_NODES], 
            "n_observations": [total_samples], 
            "n_ho": [args.k_shot], 
            "n_interv_obs": [total_samples], 
            "intervention_val": INTERV_VALS
        }
        arg_strings = generate_bacadi_arg_strings(configs)
        
        generated_fnames = []
        base_name_for_final = None
        
        for j, arg_str in enumerate(arg_strings):
            snapshot = get_store_snapshot()
            run_bacadi_subprocess(arg_str.split(), f"Bacadi SERGIO part {j+1}")
            
            new_files = fetch_and_move_generated_files(snapshot)
            if new_files:
                fname = new_files[0]
                if j == 0: base_name_for_final = fname
                generated_fnames.append(fname)
        
        if generated_fnames and base_name_for_final:
            final_fname = re.sub(r"__intervention_val=[^_]+", f"__intervention_val=5.0", base_name_for_final)
            final_fname = re.sub(r"__seed=\d+", f"__seed={seed}", final_fname)
            combine_data_files(generated_fnames, "sergio", final_fname)

def generate_template():
    print("\nGenerating synthetic template file...")
    template_seed = 0
    
    # If random k, we gen large template (k=10) and slice later
    template_k = 10 if args.random_k_shot else args.k_shot
    total_samples = FIXED_QUERY_SIZE + template_k

    configs = {
        "simulator": ["synthetic"], 
        "graph_prior": ["er"], 
        "joint_inference_model": ["fcgauss"], 
        "seed": [template_seed], 
        "n_vars": [N_NODES], 
        "n_observations": [total_samples], 
        "n_ho": [template_k], 
        "n_interv_obs": [total_samples], 
        "intervention_val": INTERV_VALS
    }
    arg_strings = generate_bacadi_arg_strings(configs)
    
    generated_fnames = []
    base_name_for_template = None
    
    for j, arg_str in enumerate(arg_strings):
        snapshot = get_store_snapshot()
        run_bacadi_subprocess(arg_str.split(), f"Bacadi Template part {j+1}")
        
        new_files = fetch_and_move_generated_files(snapshot)
        if new_files:
            fname = new_files[0]
            if j == 0: base_name_for_template = fname
            generated_fnames.append(fname)
    
    if not generated_fnames or not base_name_for_template:
        print("❌ Error: Failed to generate template file.")
        return None

    template_fname_base = re.sub(r"__intervention_val=[^_]+", "__intervention_val=6.0", base_name_for_template)
    final_name = combine_data_files(generated_fnames, "synthetic", template_fname_base)
    return os.path.join(OUTPUT_PATH_ABS, final_name)

def create_gp_datasets(graph_type, num_datasets, template_path):
    print(f"\n--- Generating {num_datasets} GP-based Datasets ({graph_type.upper()}) ---")
    
    diff_cfg = {
        'easy': {'matern_nu': 2.5, 'gp_noise_std': 0.1, 'intervention_type': 'hard'},
        'medium': {'matern_nu': 1.5, 'gp_noise_std': 0.5, 'intervention_type': 'hard'},
        'hard': {'matern_nu': 0.5, 'gp_noise_std': 1.5, 'intervention_type': 'hard'},
        'asymmetric': {'matern_nu': 0.5, 'gp_noise_std': 1.5, 'intervention_type': 'mechanism_change'}
    }
    sel_diff = diff_cfg[args.difficulty]
    
    start_seed = args.seed_offset
    
    for i, seed in enumerate(range(start_seed, start_seed + num_datasets), 1):
        # 1. Prepare Target Path
        template_basename = os.path.basename(template_path)
        final_fname = re.sub(r"__intervention_val=6\.0", "__intervention_val=5.0", template_basename)
        final_fname = re.sub(r"__seed=\d+", f"__seed={seed}", final_fname)
        final_path = os.path.join(OUTPUT_PATH_ABS, final_fname)
        
        # 2. Copy Template to Target
        shutil.copy(template_path, final_path)

        # 3. Run Replacement Script (Running from ROOT, pointing to file in OUTPUT)
        cmd = [
            "python", REPLACE_GP_SCRIPT_ABS, final_path,
            "--seed", str(seed),
            "--graph_type", graph_type,
            "--observational_kernel", "matern",
            "--matern_nu", str(sel_diff['matern_nu']),
            "--gp_noise_std", str(sel_diff['gp_noise_std']),
            "--intervention_type", sel_diff['intervention_type'],
            "--k_shot", str(args.k_shot)
        ]
        
        if args.random_k_shot:
            cmd.append("--k_shot_random")

        # Running this replacement from ROOT is fine because it takes absolute file paths
        proc = run_replacement_subprocess(cmd, f"GP replacement {i}/{num_datasets}")
        
        # 4. Handle Rename (Script creates _GP.pk)
        if proc:
            gp_file_path = final_path.replace('.pk', '_GP.pk')
            if os.path.exists(gp_file_path):
                if os.path.exists(final_path): os.remove(final_path) 
                os.rename(gp_file_path, final_path)

def create_linear_datasets(num_datasets, template_path):
    print(f"\n--- Generating {num_datasets} Linear Gaussian Datasets ---")
    
    if args.difficulty == 'easy':
        interv_type = 'hard'; noise = 0.5
    elif args.difficulty == 'medium':
        interv_type = 'shift'; noise = 1.0
    else: 
        interv_type = 'mechanism_change'; noise = 1.0

    start_seed = args.seed_offset
    for i, seed in enumerate(range(start_seed, start_seed + num_datasets), 1):
        template_basename = os.path.basename(template_path)
        final_fname = re.sub(r"__intervention_val=6\.0", "__intervention_val=5.0", template_basename)
        final_fname = re.sub(r"__seed=\d+", f"__seed={seed}", final_fname)
        final_path = os.path.join(OUTPUT_PATH_ABS, final_fname)
        
        shutil.copy(template_path, final_path)

        cmd = [
            "python", REPLACE_LINEAR_SCRIPT_ABS, final_path,
            "--seed", str(seed),
            "--graph_type", "er",
            "--noise_std", str(noise),
            "--intervention_type", interv_type,
        ]
        
        proc = run_replacement_subprocess(cmd, f"Linear replacement {i}/{num_datasets}")
        
        if proc:
            lin_file_path = final_path.replace('.pk', '_Linear.pk')
            if os.path.exists(lin_file_path):
                if os.path.exists(final_path): os.remove(final_path) 
                os.rename(lin_file_path, final_path)

# --- Main Execution ---
if __name__ == "__main__":
    if not os.path.exists(OUTPUT_PATH_ABS):
        os.makedirs(OUTPUT_PATH_ABS)
    else:
        if args.clear_store:
            shutil.rmtree(OUTPUT_PATH_ABS)
            os.makedirs(OUTPUT_PATH_ABS)
        elif len(os.listdir(OUTPUT_PATH_ABS)) > 0:
            # We warn but don't exit, just in case user wants to add to it. 
            # But for safety in experiments, usually better to clear.
            print(f"⚠️  Output directory '{OUTPUT_PATH_ABS}' is not empty.")

    template_path = None
    if args.n_sf_gp > 0 or args.n_er_gp > 0 or args.n_linear > 0:
        template_path = generate_template()
    
    if args.n_sergio > 0: create_sergio_datasets(args.n_sergio)
    
    if template_path:
        if args.n_sf_gp > 0: create_gp_datasets("sf", args.n_sf_gp, template_path)
        if args.n_er_gp > 0: create_gp_datasets("er", args.n_er_gp, template_path)
        if args.n_linear > 0: create_linear_datasets(args.n_linear, template_path)
        
        if os.path.exists(template_path):
            os.remove(template_path)
            
    # Cleanup nested store if empty
    nested_store = os.path.join(OUTPUT_PATH_ABS, "store")
    if os.path.exists(nested_store) and not os.listdir(nested_store):
        os.rmdir(nested_store)

    print(f"\n🎉 All datasets generated successfully in '{OUTPUT_PATH_ABS}'!")