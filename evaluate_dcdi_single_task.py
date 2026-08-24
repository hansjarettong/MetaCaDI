# evaluate_dcdi_single_task.py
import os
import sys
import pickle
import argparse
import numpy as np
import tqdm
import torch
import random 

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Import the modified baseline runner
from baseline_dcdi import run_dcdi_baseline_pipeline
from utils import format_data_for_meta_learning, normalize_meta_learning_sets
from metrics import get_all_metrics
from evaluate_dcdi import set_seeds, BootstrapProbabilisticModel, create_bootstrap_sample_from_meta

def main():
    parser = argparse.ArgumentParser(description="Evaluate DCDI-G using the STRICTLY HARDER Single-Task protocol.")
    parser.add_argument("data_path", type=str, help="Path to the .pk data file.")
    parser.add_argument("--n-bootstrap", type=int, default=5, help="Number of bootstrap samples.")
    parser.add_argument("--seed", type=int, default=2025, help="Random seed for reproducibility.")
    parser.add_argument("--gpu", action="store_true", help="If set, enables GPU usage.")
    parser.add_argument("--run-structural-metrics", action="store_true", help="Calculate ESHD/ESID.")
    # --- NEW ARGUMENT ---
    parser.add_argument("--linear-gaussian", action="store_true", help="Use I-CPDAG comparison metrics for Linear Gaussian.")
    args = parser.parse_args()

    set_seeds(args.seed)

    print(f"Loading data from {args.data_path}")
    with open(args.data_path, "rb") as f:
        original_data = pickle.load(f)
    
    true_dag = original_data.g
    true_interv_holdout = original_data.interv_targets_ho

    support_sets, query_sets, holdout_sets = format_data_for_meta_learning(original_data, output_tensors=False)
    support_sets, query_sets, holdout_sets = normalize_meta_learning_sets(support_sets, query_sets, holdout_sets)
    combined_train_data = [np.vstack([s, q]) for s, q in zip(support_sets, query_sets) if s.size > 0 and q.size > 0]

    print(f"\n🚀 Running DCDI-G (Single-Task Mode) on {args.n_bootstrap} bootstraps...")
    
    bootstrapped_dags = []
    bootstrapped_pred_intervs = []

    for i in tqdm.tqdm(range(args.n_bootstrap), desc="Bootstrap"):
        current_seed = args.seed + i
        resampled_train_list = create_bootstrap_sample_from_meta(combined_train_data)
        
        # --- OPTIMIZATION START ---
        # 1. Learn the DAG from the Training Data ONCE for this bootstrap sample
        # We pass an empty list for holdout to trigger only Stage 1
        print(f"  [Boot {i+1}] Stage 1: Pre-training DAG on meta-training sets...")
        dag_stage1, _ = run_dcdi_baseline_pipeline(
            train_task_data_list=resampled_train_list,
            holdout_task_data_list=[], # No holdout, stops after stage 1
            gpu=args.gpu,
            seed=current_seed,
            initial_dag=None
        )
        
        if dag_stage1 is None:
            print(f"  [Boot {i+1}] ⚠️ Stage 1 failed. Skipping.")
            continue

        # 2. Iterate through each holdout task individually using the cached DAG
        task_predictions = []
        
        # We loop over holdout sets. Note: true_interv_holdout corresponds to these indices
        for t_idx, single_holdout_task in enumerate(holdout_sets):
            if single_holdout_task.size == 0:
                # Placeholder for empty task
                task_predictions.append(np.zeros(true_dag.shape[0])) 
                continue

            # Run Stage 2 ONLY (Adaptation)
            _, pred_interv_single = run_dcdi_baseline_pipeline(
                train_task_data_list=[], # Not needed as we provide initial_dag
                holdout_task_data_list=[single_holdout_task], # Single task!
                gpu=args.gpu,
                seed=current_seed,
                initial_dag=dag_stage1 # <--- Reuse the pre-trained DAG
            )
            
            if pred_interv_single is not None and pred_interv_single.shape[0] > 0:
                task_predictions.append(pred_interv_single[0]) # Take the first (and only) row
            else:
                task_predictions.append(np.zeros(true_dag.shape[0]))

        # Stack predictions to recreate the full (N_tasks x N_vars) matrix
        full_pred_interv_matrix = np.vstack(task_predictions)
        
        bootstrapped_dags.append(dag_stage1)
        bootstrapped_pred_intervs.append(full_pred_interv_matrix)
        # --- OPTIMIZATION END ---

    if not bootstrapped_dags:
        print("❌ No valid results.")
        return
        
    print("\nCalculating metrics...")
    prob_dag_model = BootstrapProbabilisticModel(bootstrapped_dags)
    prob_pred_interv = np.mean(np.array(bootstrapped_pred_intervs), axis=0)

    # Align shapes if necessary
    if prob_pred_interv.shape[0] != true_interv_holdout.shape[0]:
         min_envs = min(prob_pred_interv.shape[0], true_interv_holdout.shape[0])
         true_interv_holdout = true_interv_holdout[:min_envs, :]
         prob_pred_interv = prob_pred_interv[:min_envs, :]

    all_metrics = get_all_metrics(
        true_dag=true_dag,
        prob_dag_model=prob_dag_model,
        true_interv=true_interv_holdout,
        pred_interv=prob_pred_interv,
        samples=len(bootstrapped_dags),
        skip_structural_metrics=(not args.run_structural_metrics),
        linear_gaussian=args.linear_gaussian # <--- NEW ARGUMENT
    )

    print("\n--- Final Metrics (Single-Task Protocol) ---")
    for key, value in all_metrics.items():
        if value is not None:
            print(f"{key.upper()}: {value:.4f}")

if __name__ == "__main__":
    main()