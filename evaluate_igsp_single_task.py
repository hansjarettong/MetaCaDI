# evaluate_igsp_single_task.py
import os
import pickle
import argparse
import numpy as np
import tqdm
import torch
import random 

from baseline_igsp import run_igsp_baseline_pipeline
from utils import format_data_for_meta_learning, normalize_meta_learning_sets
from metrics import get_all_metrics
from evaluate_igsp import set_seeds, BootstrapProbabilisticModel, create_bootstrap_sample_from_meta

def main():
    parser = argparse.ArgumentParser(description="Evaluate UT-IGSP (Single-Task Protocol).")
    parser.add_argument("data_path", type=str, help="Path to data.")
    parser.add_argument("--n-bootstrap", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--run-structural-metrics", action="store_true")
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

    print(f"\n🚀 Running IGSP (Single-Task Mode)...")
    bootstrapped_dags = []
    bootstrapped_pred_intervs = []

    for _ in tqdm.tqdm(range(args.n_bootstrap), desc="Bootstrap"):
        resampled_train_list = create_bootstrap_sample_from_meta(combined_train_data)
        
        task_predictions = []
        dag_estimates = []

        # Iterate through each holdout task
        for single_holdout_task in holdout_sets:
            task_data_for_igsp = single_holdout_task
            n_samples, n_vars = single_holdout_task.shape

            # --- REGULARIZATION FIX: DIAGONAL LOADING ---
            MIN_SAMPLES_FOR_CI = n_vars + 2 
            
            if n_samples < MIN_SAMPLES_FOR_CI and n_samples > 0:
                n_needed = MIN_SAMPLES_FOR_CI - n_samples
                current_mean = np.mean(single_holdout_task, axis=0)
                ghost_samples = np.random.normal(
                    loc=current_mean, 
                    scale=1e-5, 
                    size=(n_needed, n_vars)
                )
                task_data_for_igsp = np.vstack([single_holdout_task, ghost_samples])
            # --------------------------------------------

            dag, pred_interv_ho = run_igsp_baseline_pipeline(
                train_task_data=resampled_train_list,
                holdout_task_data=[task_data_for_igsp] 
            )
            
            if dag is not None and pred_interv_ho is not None:
                task_predictions.append(pred_interv_ho[0])
                dag_estimates.append(dag)
            else:
                task_predictions.append(np.zeros(true_dag.shape[0]))

        # Only append to bootstrap results if we got at least one valid DAG
        if len(dag_estimates) > 0:
            avg_dag = np.mean(np.array(dag_estimates), axis=0)
            bootstrapped_dags.append(avg_dag)
            bootstrapped_pred_intervs.append(np.vstack(task_predictions))

    if not bootstrapped_dags:
        print("❌ No valid results.")
        return

    print("\nCalculating metrics...")
    prob_dag_model = BootstrapProbabilisticModel(bootstrapped_dags)
    prob_pred_interv = np.mean(np.array(bootstrapped_pred_intervs), axis=0)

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

    print("\n--- Final Metrics ---")
    for key, value in all_metrics.items():
        if value is not None:
            print(f"{key.upper()}: {value:.4f}")

if __name__ == "__main__":
    main()