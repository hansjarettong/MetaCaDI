# baseline_dcdi.py
# Updated for "Single Task" efficiency: Added optional `initial_dag` argument to skip Stage 1.

import os
import sys
import torch
import numpy as np
from argparse import Namespace
import tempfile
import shutil

# Add project root to Python's path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from bacadi.baselines.dcdi.data import DataManagerBaCaDI
from bacadi.baselines.dcdi.models.learnables import LearnableModel_NonLinGaussANM
from bacadi.baselines.dcdi.train import train

def run_dcdi_baseline_pipeline(train_task_data_list,
                               holdout_task_data_list,
                               gpu=False,
                               seed=42,
                               initial_dag=None): # <--- NEW ARGUMENT
    """
    The full pipeline for a single DCDI-G run.
    
    Optimization for Single-Task Evaluation:
    If `initial_dag` is provided, Stage 1 (Learning DAG from Train) is SKIPPED.
    The pipeline proceeds directly to Stage 2 (Adapting to Holdout) using the provided DAG.
    """
    if gpu and torch.cuda.is_available():
        torch.set_default_tensor_type('torch.cuda.DoubleTensor')
    else:
        torch.set_default_tensor_type('torch.DoubleTensor')
    
    # Create a unique temporary directory for this run
    temp_dir = tempfile.mkdtemp(prefix="dcdi_exp_")
    
    try:
        # DCDI Configuration
        opt = Namespace(
            num_train_iter=10_000, train_patience=10, train_patience_post=5,
            mu_mult_factor=5.0, h_threshold=1e-7,
            exp_path=temp_dir,
            random_seed=seed, train=True, model="DCDI-G", lr=1e-2, optimizer="rmsprop",
            train_batch_size=64, stop_crit_win=100, gpu=gpu, intervention=True,
            intervention_type='perfect', callback_every=1000, num_layers=2,
            hid_dim=5, nonlin="leaky-relu", mu_init=1e-8, gamma_init=0.0,
            reg_coeff=0.1, coeff_interv_sparsity=0.001, verbose=False,
            save_to_files=False, plot_freq=1000000, no_w_adjs_log=True,
            normalize_data=False, float=False, dcd=False, retrain=False,
            test_on_new_regimes=False, dag_for_retrain=None, regimes_to_ignore=None,
            lr_reinit=1e-2, omega_gamma=1e-4, omega_mu=0.9,
            flow_num_layers=2, flow_hid_dim=16, plot_density=False
        )
        
        n_vars = 0
        
        # --- Stage 1: Learn Initial DAG from Training Data ---
        # Only run this if we DO NOT have an initial_dag provided
        if initial_dag is None:
            full_train_data = np.vstack(train_task_data_list)
            train_regimes = np.concatenate([np.full(len(d), i) for i, d in enumerate(train_task_data_list)])
            n_vars = full_train_data.shape[1]
            n_train_regimes = len(train_task_data_list)
            
            torch.manual_seed(opt.random_seed)
            np.random.seed(opt.random_seed)

            train_data_mgr = DataManagerBaCaDI(
                adjacency=np.zeros((n_vars, n_vars)), data=full_train_data,
                interv_targets=np.zeros((n_train_regimes, n_vars), dtype=int),
                regimes=train_regimes, num_regimes=n_train_regimes, intervention=True,
                intervention_knowledge="unknown", random_seed=seed
            )
            
            opt.intervention_knowledge = "unknown"
            opt.num_vars = n_vars

            model_dag = LearnableModel_NonLinGaussANM(
                opt.num_vars, opt.num_layers, opt.hid_dim, nonlin=opt.nonlin,
                intervention=True, intervention_type="perfect",
                intervention_knowledge="unknown", num_regimes=train_data_mgr.num_regimes
            )

            final_model_dag = train(
                model=model_dag, gt_adjacency=np.zeros((n_vars, n_vars)),
                gt_interv=train_data_mgr.gt_interv, train_data=train_data_mgr,
                test_data=train_data_mgr, opt=opt,
                metrics_callback=lambda stage, step, metrics: None,
                plotting_callback=lambda name, fig: None
            )
            initial_dag = final_model_dag.adjacency.detach().cpu().numpy() if final_model_dag else None
        
        # Determine n_vars if we skipped stage 1
        if n_vars == 0 and holdout_task_data_list:
            n_vars = holdout_task_data_list[0].shape[1]

        # --- Stage 2: Learn Interventions on Holdout Data ---
        final_dag_tuned, pred_interv_ho = None, None
        
        if holdout_task_data_list and any(d.size > 0 for d in holdout_task_data_list):
            full_holdout_data = np.vstack(holdout_task_data_list)
            holdout_regimes = np.concatenate([np.full(len(d), i) for i, d in enumerate(holdout_task_data_list)])
            n_holdout_regimes = len(holdout_task_data_list)
            
            # Reset seeds for consistency in Stage 2
            torch.manual_seed(opt.random_seed + 1)
            np.random.seed(opt.random_seed + 1)
            
            holdout_data_mgr = DataManagerBaCaDI(
                adjacency=np.zeros((n_vars, n_vars)), data=full_holdout_data,
                interv_targets=np.zeros((n_holdout_regimes, n_vars), dtype=int),
                regimes=holdout_regimes, num_regimes=n_holdout_regimes, intervention=True,
                intervention_knowledge="unknown", random_seed=seed
            )
            
            opt.num_vars = n_vars # Ensure this is set if stage 1 was skipped

            model_ut = LearnableModel_NonLinGaussANM(
                opt.num_vars, opt.num_layers, opt.hid_dim, nonlin=opt.nonlin,
                intervention=True, intervention_type="perfect",
                intervention_knowledge="unknown", num_regimes=holdout_data_mgr.num_regimes
            )

            # Initialize with the DAG from Stage 1 (or the passed one)
            if initial_dag is not None:
                with torch.no_grad():
                    # DCDI uses log_alpha parameterization
                    log_alpha_tensor = torch.tensor(initial_dag * 100.0 - (1 - initial_dag) * 100.0)
                    if gpu and torch.cuda.is_available():
                        log_alpha_tensor = log_alpha_tensor.cuda()
                    model_ut.gumbel_adjacency.log_alpha.copy_(log_alpha_tensor)
            
            final_model_ut = train(
                model=model_ut, gt_adjacency=np.zeros((n_vars, n_vars)),
                gt_interv=holdout_data_mgr.gt_interv, train_data=holdout_data_mgr,
                test_data=holdout_data_mgr, opt=opt,
                metrics_callback=lambda stage, step, metrics: None,
                plotting_callback=lambda name, fig: None
            )
            
            if final_model_ut:
                final_dag_tuned = final_model_ut.adjacency.detach().cpu().numpy()
                interv_probas = 1 - final_model_ut.gumbel_interv_w.get_proba().detach().cpu().numpy()
                pred_interv_ho = interv_probas.T[1:, :]

        if final_dag_tuned is None:
            final_dag_tuned = initial_dag

        return final_dag_tuned, pred_interv_ho

    finally:
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)