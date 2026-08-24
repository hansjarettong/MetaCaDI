# evaluate_jcipc_single_task.py
import os
import pickle
import argparse
import numpy as np
import tqdm
import torch
import random
import contextlib
import signal

from baseline_jcipc import run_jcipc_baseline
from utils import format_data_for_meta_learning, normalize_meta_learning_sets
from metrics import get_all_metrics
from evaluate_jcipc import timeout, BootstrapProbabilisticModel, create_bootstrap_sample_from_meta, set_seeds

def main():
    parser = argparse.ArgumentParser(description="Evaluate JCI-PC (Single-Task Protocol).")
    parser.add_argument("data_path", type=str, help="Path to data.")
    parser.add_argument("--n-bootstrap", type=int, default=5, help="Bootstrap samples.")
    parser.add_argument("--seed", type=int, default=2025, help="Random seed.")
    # Combined: Default set to 30 as requested
    parser.add_argument("--timeout", type=int, default=30, help="Timeout per single task (seconds).")
    # Combined: From file (2) - Train sample size
    parser.add_argument("--train-sample-size", type=int, default=10, help="Training contexts to sample.")
    parser.add_argument("--run-structural-metrics", action="store_true")
    # Combined: From file (1) - Linear Gaussian flag
    parser.add_argument("--linear-gaussian", action="store_true", help="Use I-CPDAG comparison metrics for Linear Gaussian.")
    args = parser.parse_args()

    set_seeds(args.seed)

    print(f"Loading data from {args.data_path}")
    with open(args.data_path, "rb") as f:
        original_data = pickle.load(f)
    
    true_dag = original_data.g
    true_interv_holdout = original_data.interv_targets_ho
    
    support_sets, query_sets, holdout_sets = format_data_for_meta_learning(original_data, output_tensors=False)
    combined_train_data = [np.vstack([s, q]) for s, q in zip(support_sets, query_sets) if s.size > 0 and q.size > 0]

    print(f"\n🚀 Running JCI-PC (Single-Task Mode)...")
    bootstrapped_dags = []
    bootstrapped_pred_intervs = []

    for i in tqdm.tqdm(range(args.n_bootstrap), desc="Bootstrap"):
        resampled_train_list = create_bootstrap_sample_from_meta(combined_train_data)
        
        # Subsample training data ONCE per bootstrap (Feature from file 2)
        if len(resampled_train_list) > args.train_sample_size:
            train_contexts_subset = random.sample(resampled_train_list, args.train_sample_size)
        else:
            train_contexts_subset = resampled_train_list

        task_predictions = []
        dag_estimates = [] 

        # Iterate over each holdout task
        for t_idx, single_holdout_task in enumerate(holdout_sets):
            # Formulate the "Episodic" dataset: Sampled Train + This specific Test Task
            all_contexts = train_contexts_subset + [single_holdout_task]
            num_train = len(train_contexts_subset)
            
            try:
                with timeout(args.timeout, "Timeout"):
                    dag, full_pred_interv = run_jcipc_baseline(task_data_list=all_contexts)
                
                if dag is not None and full_pred_interv is not None:
                    # Robust extraction logic (combining safety check from file 1 with index logic of file 2)
                    if full_pred_interv.shape[0] > num_train:
                         prediction_for_this_task = full_pred_interv[num_train, :]
                    else:
                         # Fallback if dimensions are unexpected; usually the last one is the test task
                         prediction_for_this_task = full_pred_interv[-1, :]

                    task_predictions.append(prediction_for_this_task)
                    dag_estimates.append(dag)
                else:
                    task_predictions.append(np.zeros(true_dag.shape[0]))

            except Exception:
                # If timeout or fail, assume no intervention detected
                task_predictions.append(np.zeros(true_dag.shape[0]))

        # Aggregate results for this bootstrap sample
        if len(dag_estimates) > 0:
            avg_dag = np.mean(np.array(dag_estimates), axis=0)
            bootstrapped_dags.append(avg_dag)
            
            full_pred_interv_matrix = np.vstack(task_predictions)
            bootstrapped_pred_intervs.append(full_pred_interv_matrix)
        else:
            tqdm.tqdm.write(f"⚠️  Bootstrap {i} failed to produce any valid DAGs.")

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
        linear_gaussian=args.linear_gaussian # Feature from file 1
    )

    print("\n--- Final Metrics ---")
    for key, value in all_metrics.items():
        if value is not None:
            print(f"{key.upper()}: {value:.4f}")

if __name__ == "__main__":
    main()