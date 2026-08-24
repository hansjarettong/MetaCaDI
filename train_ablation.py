import os
import pickle
import random
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import json
import time
import sys
from pathlib import Path

# --- Internal Dependencies ---
from utils import format_data_for_meta_learning, normalize_meta_learning_sets
from metrics import get_all_metrics
# IMPORT ABLATION MODEL
from metacadi_ablations import MetaCaDI_Ablation

# --- Configuration ---
SEED = 2025
VAL_SPLIT = 0.2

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

def get_relative_dataset_path(raw_path):
    """
    Fixes absolute paths from other machines by making them relative 
    to the MetaCaDI-AAAI project root.
    """
    if "MetaCaDI-AAAI" in raw_path:
        rel_path = raw_path.split("MetaCaDI-AAAI/")[-1]
    elif "store/" in raw_path:
        rel_path = "store/" + raw_path.split("store/", 1)[1]
    else:
        rel_path = raw_path

    if rel_path.startswith('/'):
        rel_path = rel_path[1:]
        
    return rel_path

def train_and_evaluate_ablation(config, device):
    """
    Trains an ablation model given the config.
    Config must contain 'ablation_type'.
    """
    set_seeds(SEED + config.get('trial_num', 0)) 
    
    # 1. Load Data with Path Fix
    dataset_path = get_relative_dataset_path(config['dataset_path'])
    
    if not os.path.exists(dataset_path):
        print(f"Warning: Relative path '{dataset_path}' not found. Trying absolute '{config['dataset_path']}'...")
        if os.path.exists(config['dataset_path']):
            dataset_path = config['dataset_path']
        else:
            raise FileNotFoundError(f"Dataset not found at relative ({dataset_path}) or absolute ({config['dataset_path']}) paths.")

    print(f"Loading dataset from: {dataset_path}")
    with open(dataset_path, 'rb') as f:
        data_obj = pickle.load(f)
    
    D_support_maml_list, D_query_maml_list, D_holdout_tasks_list = \
        format_data_for_meta_learning(data_obj)
    
    # Note: Ablation 2C requires fixed support size. We assume standard setting N=10.
    norm_support, norm_query, norm_ho = normalize_meta_learning_sets(
        D_support_maml_list, D_query_maml_list, D_holdout_tasks_list
    )

    # Use .n_vars (corrected from .d)
    n_nodes = data_obj.n_vars

    n_tasks = len(norm_support)
    val_cut = int(n_tasks * (1 - VAL_SPLIT))
    
    Ds_train, Dq_train = norm_support[:val_cut], norm_query[:val_cut]
    Ds_val, Dq_val = norm_support[val_cut:], norm_query[val_cut:]

    # 2. Initialize Ablation Model
    model = MetaCaDI_Ablation(
        ablation_type=config['ablation_type'],
        n_nodes=n_nodes,
        support_size=config.get('query_size', 10), 
        n_hidden_layers=config['n_hidden_layers'],
        h_units_to_node_ratio=config['h_units_to_node_ratio'],
        zeta_n_hidden_layers=config['zeta_n_hidden_layers'],
        zeta_h_units_to_node_ratio=config['zeta_h_units_to_node_ratio'],
        prior_p=config['prior_p'],
        elbo_regr=config['elbo_regr'],
        device=str(device),
        order_type=config.get('order_type', 'topk'),
        lsq_param=config.get('lsq_param', 1e-6),
        gumbel_temperature=config['gumbel_temperature_initial_graph'],
        lambda_independence=config.get('lambda_independence', 0.0),
        lambda_sparsity=config.get('lambda_sparsity', 0.0),
        gumbel_temperature_interv=config.get('gumbel_temperature_interv', 1.0)
    )

    # Removed clip_grad_norm from Adam constructor
    optimizer = torch.optim.Adam(
        model.parameters(), 
        lr=config['lr'], 
        weight_decay=config['weight_decay']
    )
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', 
        factor=config.get('lr_plateau_factor', 0.5), 
        patience=config.get('lr_plateau_patience', 50)
    )

    # 3. Training Loop
    best_val_elbo = -float('inf')
    epochs_no_improve = 0
    total_training_time = 0.0
    
    for epoch in range(config['epochs']):
        model.train()
        start_time = time.time()
        
        # Anneal Temperature
        curr_temp = get_gumbel_temp_annealed(
            config['gumbel_temperature_initial_graph'],
            config['gumbel_temperature_final_graph'],
            epoch,
            config['gumbel_anneal_epochs_ratio_graph'] * config['epochs']
        )
        model.set_gumbel_temperature(curr_temp)

        # Batch
        task_idx = random.randint(0, len(Ds_train) - 1)
        supp, query = Ds_train[task_idx], Dq_train[task_idx]
        
        optimizer.zero_grad()
        X_pred, interv_probs = model(supp, query)
        loss = model.ELBO_loss(X_pred, query, interv_probs)
        loss.backward()
        
        # Gradient Clipping
        if config.get('clip_grad_norm', 0) > 0:
             torch.nn.utils.clip_grad_norm_(model.parameters(), config['clip_grad_norm'])

        optimizer.step()
        total_training_time += (time.time() - start_time)

        # Validation
        if epoch % 10 == 0:
            model.eval()
            val_elbos = []
            for i in range(len(Ds_val)):
                with torch.no_grad():
                    Xp, ip = model(Ds_val[i], Dq_val[i])
                    val_elbos.append(-model.ELBO_loss(Xp, Dq_val[i], ip).item())
            
            avg_val_elbo = np.mean(val_elbos) if val_elbos else -loss.item()
            scheduler.step(avg_val_elbo)

            if avg_val_elbo > best_val_elbo:
                best_val_elbo = avg_val_elbo
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
            
            if epochs_no_improve >= config.get('early_stop_patience', 100):
                break

    # 4. Evaluation (FIXED)
    model.eval()
    total_adaptation_time = 0.0
    all_preds = []
    
    # 4a. Predict on Holdout Set
    with torch.no_grad():
        for d in norm_ho:
            # Move individual holdout task to device
            d_dev = d.to(device)
            # Default to 100 samples if not specified (common default in meta-learning)
            n_pred_samples = config.get('ho_prediction_samples', 100)
            
            preds_task, adapt_time = model.predict_intervention_targets(d_dev, n_samples=n_pred_samples)
            all_preds.append(preds_task.detach().cpu().numpy())
            total_adaptation_time += adapt_time

    # 4b. Calculate Metrics
    # metrics.get_all_metrics requires explicit ground truth and predictions
    ho_metrics = get_all_metrics(
        true_dag=data_obj.g,
        prob_dag_model=model.prob_dag,
        true_interv=np.array(data_obj.interv_targets_ho),
        pred_interv=np.array(all_preds),
        samples=config.get('ho_metrics_samples', 10),
        skip_structural_metrics=config.get('skip_sid', False)
    )

    metrics = ho_metrics
    metrics['total_training_time'] = total_training_time
    metrics['total_adaptation_time'] = total_adaptation_time
    metrics['actual_epochs_trained'] = epoch + 1
    
    # Save
    results_to_save = {"hyperparameters": config, "metrics": metrics}
    os.makedirs(os.path.dirname(config['results_save_path']), exist_ok=True)
    
    # Convert numpy types
    for k, v in metrics.items():
        if isinstance(v, (np.generic, np.ndarray)): metrics[k] = v.item() if np.ndim(v)==0 else v.tolist()

    with open(config['results_save_path'], 'w') as f:
        json.dump(results_to_save, f, indent=4)
    
    print(f"Ablation [{config['ablation_type']}] Finished. Intv-AUPRC: {metrics.get('intv_auprc', 0):.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_json", type=str, required=True)
    parser.add_argument("--cuda", type=int, required=True)
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")
    config = json.loads(args.config_json)
    
    train_and_evaluate_ablation(config, device)