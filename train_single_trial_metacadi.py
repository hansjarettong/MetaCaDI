# train_single_trial_metacadi.py

import os
import pickle
import random
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import json
import importlib
import inspect
import time
import sys
from pathlib import Path

# --- Internal Dependencies ---
from utils import format_data_for_meta_learning, normalize_meta_learning_sets
from metrics import get_all_metrics

# --- Configuration ---
SEED = 2025
VAL_SPLIT = 0.2
MODEL_MODULE_MAP = {
    "base": "metacadi_base",
    "intv_maml": "metacadi_intv_maml",
    "full_maml": "metacadi_full_maml",
    "complete_maml": "metacadi_complete_maml",
}

# --- Helper Functions (unchanged) ---
def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_gumbel_temp_annealed(init_temp, final_temp, epoch, anneal_epochs):
    if anneal_epochs == 0 or epoch >= anneal_epochs:
        return final_temp
    return init_temp - (init_temp - final_temp) * (epoch / float(anneal_epochs))


def train_and_evaluate_trial(config, device):
    """
    Core logic to train and evaluate a single hyperparameter configuration.
    This is the heart of the worker script.
    """
    set_seeds(SEED + config['trial_num'])
    trial_identifier = config['trial_identifier']
    is_linear_gaussian = config.get('linear_gaussian', False)
    
    with open(config['dataset_path'], "rb") as f: data = pickle.load(f)
    
    Ds_maml, Dq_maml, D_holdout = format_data_for_meta_learning(data, True)
    if not Ds_maml:
        print(f"[{trial_identifier}] No training task data found. Skipping trial.")
        return

    Ds_maml, Dq_maml, D_holdout = normalize_meta_learning_sets(Ds_maml, Dq_maml, D_holdout)
    indices = list(range(len(Ds_maml)))
    random.shuffle(indices)
    split_pt = int((1 - VAL_SPLIT) * len(Ds_maml))
    train_idx, val_idx = indices[:split_pt], indices[split_pt:]
    Ds_train = [Ds_maml[i].to(device) for i in train_idx]
    Dq_train = [Dq_maml[i].to(device) for i in train_idx]
    Ds_val = [Ds_maml[i].to(device) for i in val_idx]
    Dq_val = [Dq_maml[i].to(device) for i in val_idx]

    model_module_name = MODEL_MODULE_MAP[config['model_type']]
    ModelClass = getattr(importlib.import_module(model_module_name), "MetaCausalDAG")
    sig = inspect.signature(ModelClass.__init__)
    model_args = {k: v for k, v in config.items() if k in sig.parameters}
    model_args["gumbel_temperature"] = config['gumbel_temperature_initial_graph']
    
    meta_dag = ModelClass(n_nodes=data.n_vars, device=str(device), **model_args).to(device)
    optimizer = torch.optim.Adam(meta_dag.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, "min", factor=config['lr_plateau_factor'], patience=config['lr_plateau_patience'])

    start_time = time.time()
    anneal_total_epochs = int(config['epochs'] * config['gumbel_anneal_epochs_ratio_graph'])
    best_val_metric, best_val_recon_loss, epochs_no_improve, best_state = float("inf"), float("inf"), 0, None
    actual_epochs_trained = 0

    for epoch in range(config['epochs']):
        current_graph_temp = get_gumbel_temp_annealed(
            config['gumbel_temperature_initial_graph'], config['gumbel_temperature_final_graph'], epoch, anneal_total_epochs)
        if hasattr(meta_dag, "set_gumbel_temperature"):
            meta_dag.set_gumbel_temperature(current_graph_temp)
        meta_dag.train()
        for Ds_task, Dq_task in zip(Ds_train, Dq_train):
            optimizer.zero_grad()
            pred_on_Dq, interv_probs_Ds = meta_dag(Ds_task, Dq_task)
            loss = meta_dag.ELBO_loss(pred_on_Dq, Dq_task, interv_probs_Ds)
            loss.backward()
            if config['clip_grad_norm'] > 0:
                torch.nn.utils.clip_grad_norm_(meta_dag.parameters(), config['clip_grad_norm'])
            optimizer.step()
        
        meta_dag.eval()
        val_elbo, val_recon = 0.0, 0.0
        with torch.no_grad():
            for Ds_task_val, Dq_task_val in zip(Ds_val, Dq_val):
                pred_val, interv_probs_val = meta_dag(Ds_task_val, Dq_task_val)
                val_elbo += meta_dag.ELBO_loss(pred_val, Dq_task_val, interv_probs_val).item()
                val_recon += F.mse_loss(pred_val, Dq_task_val).item() 
        
        avg_val_elbo = val_elbo / len(Ds_val) if Ds_val else 0
        avg_val_recon = val_recon / len(Ds_val) if Ds_val else 0 
        
        scheduler.step(avg_val_elbo)

        if avg_val_elbo < best_val_metric:
            best_val_metric = avg_val_elbo
            best_val_recon_loss = avg_val_recon
            epochs_no_improve, best_state = 0, meta_dag.state_dict()
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= config['early_stop_patience']:
            actual_epochs_trained = epoch + 1
            break
    else:
        actual_epochs_trained = config['epochs']

    total_training_time = time.time() - start_time
    
    # --- NEW: Evaluate the FINAL model on the validation set for ALL metrics ---
    meta_dag.eval()
    final_val_metrics = {}
    
    # First, calculate final ELBO and Reconstruction loss
    final_val_elbo, final_val_recon = 0.0, 0.0
    if Ds_val:
        with torch.no_grad():
            for Ds_task_val, Dq_task_val in zip(Ds_val, Dq_val):
                pred_val, interv_probs_val = meta_dag(Ds_task_val, Dq_task_val)
                final_val_elbo += meta_dag.ELBO_loss(pred_val, Dq_task_val, interv_probs_val).item()
                final_val_recon += F.mse_loss(pred_val, Dq_task_val).item()
        final_val_metrics["final_validation_elbo"] = final_val_elbo / len(Ds_val)
        final_val_metrics["final_validation_recon_loss"] = final_val_recon / len(Ds_val)

        # Second, calculate detailed metrics (AUROC, AUPRC, etc.)
        if hasattr(data, "interv_targets"):
            try:
                true_interv_val = np.array([data.interv_targets[i] for i in val_idx])
                
                val_preds = []
                with torch.no_grad():
                    for d_val in Ds_val:
                        preds_task, _ = meta_dag.predict_intervention_targets(d_val, n_samples=config['ho_prediction_samples'])
                        val_preds.append(preds_task.detach().cpu().numpy())
                
                detailed_metrics = get_all_metrics(
                    true_dag=data.g, prob_dag_model=meta_dag.prob_dag,
                    true_interv=true_interv_val, pred_interv=np.array(val_preds),
                    samples=config['ho_metrics_samples'], 
                    skip_structural_metrics=config['skip_sid'],
                    linear_gaussian=is_linear_gaussian # <--- NEW ARGUMENT
                )
                
                # Rename keys to avoid conflicts with holdout metrics
                for k, v in detailed_metrics.items():
                    final_val_metrics[f"valid_{k}"] = v
            except (AttributeError, IndexError) as e:
                print(f"[{trial_identifier}] WARNING: Could not calculate detailed validation metrics: {e}")
    # --- END NEW SECTION ---

    if best_state is None: best_state = meta_dag.state_dict()
    meta_dag.load_state_dict(best_state)
    meta_dag.eval()
    
    # Initialize metrics dict with best validation scores and all final validation scores
    metrics = {
        "best_validation_elbo": best_val_metric,
        "best_validation_recon_loss": best_val_recon_loss,
    }
    metrics.update(final_val_metrics)

    # Continue with holdout evaluation on the BEST model
    D_holdout = [d.to(device) for d in D_holdout]
    total_adaptation_time = 0.0 
    if D_holdout and hasattr(data, "interv_targets_ho"):
        all_preds = []
        with torch.no_grad():
            for d in D_holdout:
                preds_task, adapt_time = meta_dag.predict_intervention_targets(d, n_samples=config['ho_prediction_samples'])
                all_preds.append(preds_task.detach().cpu().numpy())
                total_adaptation_time += adapt_time
        ho_metrics = get_all_metrics(
            true_dag=data.g, prob_dag_model=meta_dag.prob_dag,
            true_interv=np.array(data.interv_targets_ho), pred_interv=np.array(all_preds),
            samples=config['ho_metrics_samples'], 
            skip_structural_metrics=config['skip_sid'],
            linear_gaussian=is_linear_gaussian # <--- NEW ARGUMENT
        )
        metrics.update(ho_metrics) # These will have original names like 'auroc'
    
    metrics['total_training_time'] = total_training_time
    metrics['total_adaptation_time'] = total_adaptation_time
    metrics['actual_epochs_trained'] = actual_epochs_trained

    results_to_save = {"hyperparameters": config, "metrics": metrics}
    os.makedirs(os.path.dirname(config['results_save_path']), exist_ok=True)
    for key, value in metrics.items():
        if isinstance(value, np.generic): metrics[key] = value.item()
    with open(config['results_save_path'], 'w') as f:
        json.dump(results_to_save, f, indent=4)
        
    print(f"[{trial_identifier}] SUCCESS: Results saved to {config['results_save_path']}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Worker script for a single trial run.")
    parser.add_argument("--config_json", type=str, required=True, help="JSON string containing the trial's configuration.")
    parser.add_argument("--cuda", type=int, required=True, help="GPU device ID for this trial.")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")
    config = json.loads(args.config_json)
    
    try:
        train_and_evaluate_trial(config, device)
    except Exception as e:
        print(f"ERROR in trial {config.get('trial_identifier', 'unknown')}: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)