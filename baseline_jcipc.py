# baseline_jcipc.py

import os
import argparse
import numpy as np
import pandas as pd
import traceback
import random
import sys
import importlib.util # Required for dynamic importing

# --- FIX: Dynamic Import of JCI-PC Wrapper ---
# This ensures we use the local file from the repo, not an installed package.
try:
    repo_root = os.path.dirname(os.path.abspath(__file__))
    # Construct the full path to the pc.py wrapper script
    pc_path = os.path.join(repo_root, 'bacadi', 'baselines', 'jci', 'pc.py')

    # Create a module specification from the file path.
    # The name "pc_local" is an arbitrary internal name for the new module.
    spec = importlib.util.spec_from_file_location("pc_local", pc_path)
    pc_module = importlib.util.module_from_spec(spec)
    
    # Execute the module to make its contents available.
    # This will also handle the imports within pc.py (like `cdt`).
    spec.loader.exec_module(pc_module)
    
    # Get the desired PC class from the dynamically loaded module.
    PC = pc_module.PC
    print("✅ Dynamically loaded JCI-PC class from local repository file.")

except FileNotFoundError:
    print(f"❌ Error: Could not find the local pc.py file at {pc_path}")
    print("Please ensure 'baseline_jcipc.py' is in the root of the repository.")
    exit(1)
except Exception as e:
    print(f"❌ An error occurred during dynamic import of JCI-PC:")
    traceback.print_exc()
    exit(1)
# --- End Fix ---


def run_jcipc_baseline(task_data_list, alpha=1e-2):
    """
    Main function to run the JCI-PC baseline.
    It takes a list of numpy arrays (one for each environment),
    formats them, runs the JCI-PC R script via a Python wrapper,
    and parses the output.
    """
    if not task_data_list or not any(d.size > 0 for d in task_data_list):
        print("⚠️  Warning: JCI-PC received empty data. Skipping.")
        return None, None

    # --- 1. Prepare Data for JCI-PC ---
    all_data_stacked = np.vstack(task_data_list)
    n_system_vars = all_data_stacked.shape[1]
    regimes = np.concatenate([np.full(len(d), i) for i, d in enumerate(task_data_list)])
    data_pd = pd.DataFrame(all_data_stacked)
    regimes_pd = pd.DataFrame(regimes)

    # --- 2. Run the JCI-PC Algorithm ---
    try:
        pc_obj = PC()
        augmented_dag = pc_obj._run_pc(
            data=data_pd, 
            regimes=regimes_pd, 
            alpha=alpha, 
            known=False, 
            verbose=False
        )

        # --- 3. Parse the Output ---
        est_dag = augmented_dag[:n_system_vars, :n_system_vars]
        max_regime = np.max(regimes) if regimes.size > 0 else -1
        num_context_vars = int(max_regime) if max_regime >= 0 else 0
        pred_interv_matrix = augmented_dag[n_system_vars:, :n_system_vars]
        
        num_total_envs = len(task_data_list)
        full_pred_interv = np.zeros((num_total_envs, n_system_vars))
        
        if num_context_vars > 0:
             rows_to_fill = min(num_context_vars, num_total_envs - 1)
             full_pred_interv[1:rows_to_fill+1, :] = pred_interv_matrix[:rows_to_fill, :]
        
        return est_dag, full_pred_interv

    except Exception as e:
        print(f"⚠️  JCI-PC baseline failed. Error Type: {type(e).__name__}, Msg: {e}")
        traceback.print_exc()
        return None, None

if __name__ == "__main__":
    # Example of how to run this script directly (for debugging)
    parser = argparse.ArgumentParser(description="Run JCI-PC baseline.")
    parser.add_argument("data_path", type=str, help="Path to the .pk data file.")
    args = parser.parse_args()

    print("--- Running JCI-PC as a standalone script for debugging ---")
    
    from utils import format_data_for_meta_learning
    
    with open(args.data_path, "rb") as f:
        data = pickle.load(f)

    support_sets, query_sets, _ = format_data_for_meta_learning(data, output_tensors=False)
    combined_train_data = [np.vstack([s, q]) for s, q in zip(support_sets, query_sets) if s.size > 0 and q.size > 0]

    est_dag, pred_interv = run_jcipc_baseline(combined_train_data)

    if est_dag is not None:
        print("\n--- Estimated DAG ---")
        print(est_dag)
    if pred_interv is not None:
        print("\n--- Predicted Interventions (binary matrix) ---")
        print(pred_interv.astype(int))
