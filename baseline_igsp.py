# baseline_igsp.py (FIXED)

import os
import pickle
import argparse
import numpy as np
import pandas as pd
import importlib.util
import traceback 
import random

# --- Dynamic Import of IGSP functions ---
try:
    repo_root = os.path.dirname(os.path.abspath(__file__))
    igsp_path = os.path.join(repo_root, 'bacadi', 'baselines', 'igsp', 'igsp.py')
    spec = importlib.util.spec_from_file_location("igsp_local", igsp_path)
    igsp_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(igsp_module)
    run_ut_igsp = igsp_module.run_ut_igsp
    print("✅ Dynamically loaded UT-IGSP function from local repository file.")
except Exception as e:
    print(f"❌ An error occurred during dynamic import: {e}")
    exit(1)

def run_igsp_baseline_pipeline(train_task_data, holdout_task_data, alpha=1e-3, alpha_inv=1e-5):
    """
    The full pipeline for a single UT-IGSP run.
    It combines train and holdout data to perform joint inference of the graph
    and all intervention targets, then separates the holdout predictions for evaluation.
    """
    all_tasks = train_task_data + holdout_task_data

    if not all_tasks or not any(d.size > 0 for d in all_tasks):
        print("⚠️  UT-IGSP received empty data. Skipping.")
        return None, None

    n_vars = all_tasks[0].shape[1]
    
    all_data_stacked = np.vstack(all_tasks)
    all_data_stacked += 1e-6 * np.random.randn(*all_data_stacked.shape)
    
    regimes = np.concatenate([np.full(len(d), i) for i, d in enumerate(all_tasks)])

    df_data = pd.DataFrame(all_data_stacked, columns=[f'x{i}' for i in range(n_vars)])
    df_targets = pd.DataFrame(np.zeros_like(all_data_stacked), dtype=int)

    try:
        est_dag_pd, _, _, est_targets_list = run_ut_igsp(
            data=df_data,
            targets=df_targets,
            regimes=regimes,
            alpha=alpha,
            alpha_inv=alpha_inv,
            ci_test="gaussian"
        )
        
        n_total_contexts = len(all_tasks)
        full_pred_interv = np.zeros((n_total_contexts, n_vars), dtype=int)

        for i, targets in enumerate(est_targets_list):
            context_idx = i + 1
            if context_idx < n_total_contexts:
                for target_node in targets:
                    full_pred_interv[context_idx, target_node] = 1

        num_train_contexts = len(train_task_data)
        pred_interv_ho = full_pred_interv[num_train_contexts:, :]
        
        # --- FIXED ---
        # The variable est_dag_pd is already a numpy array, no conversion needed.
        est_dag = est_dag_pd
        
        return est_dag, pred_interv_ho

    except Exception as e:
        print(f"⚠️  UT-IGSP baseline failed. Error Type: {type(e).__name__}, Msg: {e}")
        traceback.print_exc()
        return None, None