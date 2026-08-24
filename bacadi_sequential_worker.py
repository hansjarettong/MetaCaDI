import os
import argparse
import pickle
import time
import sys
import pandas as pd
import jax.numpy as jnp
import numpy as onp
import networkx as nx 
from sklearn.metrics import roc_auc_score, average_precision_score

# --- ROBUST PATH INJECTION ---
# Get the absolute path of the directory containing this worker script
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

from bacadi.inference.bacadi_joint import BaCaDIJoint
from bacadi.eval.metrics import threshold_metrics, expected_shd, expected_sid
from bacadi.eval.target import Target

# Import new metrics
try:
    import metrics
    from metrics import structural_hamming_distance_icpdag, get_unique_intervention_targets
    HAS_METRICS_PY = True
    print(f"DEBUG: Successfully imported metrics from {metrics.__file__}")
except ImportError as e:
    HAS_METRICS_PY = False
    print(f"DEBUG: Failed to import metrics. Path searched: {sys.path}. Error: {e}")

def load_data(filepath):
    with open(filepath, "rb") as f:
        target = pickle.load(f)
    return target

def to_numpy_adj(graph_obj):
    """Safely converts graph to (N, N) numpy int array."""
    if hasattr(graph_obj, "nodes") and hasattr(graph_obj, "edges"):
        return nx.to_numpy_array(graph_obj, dtype=int)
    return onp.array(graph_obj).astype(int)

def robust_flatten_chains(arr, n_particles):
    """
    Smartly flattens MCMC chains only if the dimensions match the expected structure.
    Target: Convert (Chains, Particles, ...) -> (Chains*Particles, ...)
    """
    arr = onp.array(arr)
    if arr.size == 0: return arr

    # Case 1: Standard Multi-Chain Input (C, P, ...) where P == n_particles
    # e.g., (2, 5, 20, 20) -> (10, 20, 20)
    if arr.ndim >= 2 and arr.shape[1] == n_particles:
        return arr.reshape(-1, *arr.shape[2:])

    # Case 2: Single Chain Input (P, ...) where P == n_particles
    # e.g., (5, 20, 20) -> (5, 20, 20) (Do nothing)
    if arr.shape[0] == n_particles:
        return arr

    # Case 3: Log Probs Special Case (C, P) -> (C*P,)
    if arr.ndim == 2 and arr.shape[1] == n_particles:
        return arr.flatten()

    return arr

def run_sequential(args):
    filename = os.path.basename(args.file).replace('.pk', '')
    dataset_out_dir = os.path.join(args.out, filename)
    os.makedirs(dataset_out_dir, exist_ok=True)
    
    print(f"[{filename}] Loading data...")
    try:
        target = load_data(args.file)
    except Exception as e:
        print(f"[{filename}] CRITICAL ERROR: Could not load pickle. {e}")
        return

    # --- 1. Prepare Base Data (Obs + Meta-Train) ---
    x_obs = jnp.array(target.x)
    n_obs = x_obs.shape[0]
    envs_obs = jnp.zeros(n_obs, dtype=int)
    
    x_train_raw = jnp.array(target.x_interv_data)
    envs_train_raw = jnp.array(target.envs, dtype=int)
    
    # --- 2. Identify Meta-Test Tasks ---
    x_test_all = jnp.array(target.x_ho_interv_data)
    envs_test_all = jnp.array(target.envs_ho, dtype=int)
    
    unique_test_envs = sorted([e for e in onp.unique(envs_test_all) if e != 0])
    
    if not unique_test_envs:
        print(f"[{filename}] ERROR: No held-out (meta-test) tasks found!")
        return

    if len(unique_test_envs) > 0:
        selected_env = int(onp.random.choice(unique_test_envs))
        unique_test_envs = [selected_env]
        print(f"[{filename}] Randomly sampled 1 Test Task: EnvID {selected_env}")

    print(f"[{filename}] Protocol: Obs + Train | {len(unique_test_envs)} Test Tasks (Sequential)")
    if args.linear_gaussian:
        print(f"[{filename}] Mode: Linear Gaussian (I-CPDAG Metrics Enabled)")
    
    results_list = []

    model_params = {
        "obs_noise": 0.1,
        "mean_edge": 0.0,
        "sig_edge": 1.0,
        "init_sig_edge": 0.1,
        "interv_mean": 0.0,
        "interv_noise": 0.0
    }

    # --- 3. Sequential Loop over Meta-Test Tasks ---
    for i, test_env_id in enumerate(unique_test_envs):
        print(f"[{filename}] Adapting to Test Task {i+1}/{len(unique_test_envs)} (EnvID {test_env_id})...")

        mask_test = (envs_test_all == test_env_id)
        x_test = x_test_all[mask_test]
        
        unique_train_ids = sorted([e for e in onp.unique(envs_train_raw) if e != 0])
        env_map = {0: 0}
        current_idx = 1
        for t_id in unique_train_ids:
            env_map[t_id] = current_idx
            current_idx += 1
            
        env_map[test_env_id] = current_idx
        mapped_test_env_idx = current_idx
        
        def map_env(e): return env_map.get(int(e), 0)
        vec_map = onp.vectorize(map_env)
        
        envs_train_remapped = jnp.array(vec_map(envs_train_raw))
        envs_test_remapped = jnp.full(x_test.shape[0], mapped_test_env_idx, dtype=int)
        
        x_combined = jnp.concatenate([x_obs, x_train_raw, x_test], axis=0)
        envs_combined = jnp.concatenate([envs_obs, envs_train_remapped, envs_test_remapped], axis=0)
        
        model = BaCaDIJoint(
            graph_prior=args.graph_prior,
            model_prior="lingauss",
            model_param=model_params,
            alpha_linear=0.01,
            beta_linear=1.0,
            edges_per_node=args.edges_per_node,
            h_latent=args.h_latent,
            h_interv=args.h_interv,
            h_theta=args.h_theta,
            lambda_regul=args.lambda_regul,
            n_steps=args.n_steps,
            n_particles=args.n_particles,
            optimizer={'name': 'rmsprop', 'stepsize': args.lr},
            verbose=False
        )

        start_time = time.time()
        model.fit(x_combined, envs_combined)
        run_duration = time.time() - start_time

        # --- Get Mixture and FLATTEN CHAINS safely ---
        ids, adj_mats, particles_I, log_probs = model.particle_mixture()
        
        # Apply robust flattening
        adj_mats = robust_flatten_chains(adj_mats, args.n_particles)
        log_probs = robust_flatten_chains(log_probs, args.n_particles)
        particles_I = robust_flatten_chains(particles_I, args.n_particles)
        
        # --- Handle Mismatches (Truncation Safety) ---
        n_graphs = adj_mats.shape[0]
        n_probs = log_probs.shape[0]

        if n_graphs != n_probs:
            print(f"DEBUG: Mismatch detected. Adj={n_graphs}, Probs={n_probs}.")
            min_len = min(n_graphs, n_probs)
            if min_len > 0:
                print(f"DEBUG: Truncating both to {min_len} to proceed safely.")
                adj_mats = adj_mats[:min_len]
                log_probs = log_probs[:min_len]
                # Note: We don't truncate particles_I as strictly unless needed for indexing
            else:
                print("CRITICAL: One array is empty. Metrics will fail.")

        # Prepare distribution tuple
        # ids is usually not used if we calculate manually, but we fake it for compatibility
        n_total_particles = log_probs.shape[0]
        g_dist = (onp.arange(n_total_particles), log_probs) 
        
        if args.linear_gaussian:
            if not HAS_METRICS_PY:
                print(f"[{filename}] ERROR: metrics.py not found. Cannot compute I-CPDAG metrics.")
                eshd = -1.0
                esid = -1.0
            else:
                try:
                    weights = onp.exp(onp.array(log_probs) - onp.max(onp.array(log_probs)))
                    weights = weights / weights.sum()

                    all_targets_mask = target.interv_targets
                    intervention_sets = get_unique_intervention_targets(all_targets_mask)
                    true_dag_clean = to_numpy_adj(target.g)

                    eshd_weighted = 0.0
                    
                    for p_idx, adj in enumerate(adj_mats):
                        adj_np = onp.array(adj).astype(int)
                        # Remove any extra singleton dims if they leaked through
                        if adj_np.ndim == 3 and adj_np.shape[0] == 1:
                            adj_np = adj_np[0]
                            
                        score = structural_hamming_distance_icpdag(true_dag_clean, adj_np, intervention_sets)
                        eshd_weighted += score * weights[p_idx]
                        
                    eshd = eshd_weighted
                    esid = None 
                    
                except Exception as e:
                    print(f"[{filename}] I-CPDAG Metric FAILED. Error details: {e}")
                    import traceback
                    traceback.print_exc()
                    eshd = -1.0
                    esid = None
        else:
            # Standard Logic
            try:
                 weights = onp.exp(onp.array(log_probs) - onp.max(onp.array(log_probs)))
                 weights = weights / weights.sum()
                 eshd_weighted = 0.0
                 true_dag_clean = to_numpy_adj(target.g)
                 
                 for p_idx, adj in enumerate(adj_mats):
                     adj_np = onp.array(adj).astype(int)
                     # Fallback Simple SHD if metrics.py not used
                     if HAS_METRICS_PY:
                         import metrics
                         score = metrics.structural_hamming_distance(true_dag_clean, adj_np)
                     else:
                         score = onp.sum(onp.abs(true_dag_clean - adj_np)) 
                     eshd_weighted += score * weights[p_idx]
                 eshd = eshd_weighted
            except Exception as e:
                 print(f"[{filename}] Standard ESHD calculation failed: {e}")
                 eshd = -1.0
            esid = -1.0

        try:
            # Threshold metrics (AUROC)
            weights = onp.exp(onp.array(log_probs) - onp.max(onp.array(log_probs)))
            weights = weights / weights.sum()
            
            # Compute posterior mean graph: (N, D, D) -> (D, D)
            prob_matrix = onp.einsum('n,nij->ij', weights, adj_mats)
            
            true_flat = to_numpy_adj(target.g).flatten()
            prob_flat = prob_matrix.flatten()
            
            g_auroc = roc_auc_score(true_flat, prob_flat)
            g_auprc = average_precision_score(true_flat, prob_flat)
        except Exception as e:
             g_auroc, g_auprc = 0.0, 0.0

        pred_intv_array_idx = mapped_test_env_idx - 1
        
        # --- ROBUST PARTICLE INDEXING ---
        intv_auc, intv_auprc = 0.0, 0.0
        
        if particles_I.ndim == 3:
            if pred_intv_array_idx < particles_I.shape[1]:
                pred_particles = particles_I[:, pred_intv_array_idx, :]
            else:
                pred_particles = None
        elif particles_I.ndim == 2:
            pred_particles = particles_I
        else:
            pred_particles = None

        if pred_particles is not None:
            # Ensure pred_particles matches weights length (truncate if needed)
            if pred_particles.shape[0] != weights.shape[0]:
                pred_particles = pred_particles[:weights.shape[0]]

            pred_probs = jnp.sum(pred_particles * weights[:, None], axis=0)
            
            gt_idx = test_env_id - 1
            if 0 <= gt_idx < target.interv_targets_ho.shape[0]:
                gt_intv_vector = target.interv_targets_ho[gt_idx]
            else:
                gt_intv_vector = onp.zeros(target.n_vars)

            try:
                y_true = onp.array(gt_intv_vector).ravel()
                y_score = onp.array(pred_probs).ravel()
                
                if len(onp.unique(y_true)) > 1:
                    intv_auc = roc_auc_score(y_true, y_score)
                    intv_auprc = average_precision_score(y_true, y_score)
                else:
                    intv_auc = 0.5
                    intv_auprc = 0.0
            except Exception as e:
                print(f"[{filename}] Intv Metric Calc Error: {e}")
                
        res = {
            "test_task_env_id": test_env_id,
            "eshd": eshd,
            "esid": esid,
            "auroc": g_auroc,
            "auprc": g_auprc,
            "intv_auroc": intv_auc,
            "intv_auprc": intv_auprc,
            "run_time": run_duration
        }
        results_list.append(res)
        
        pd.DataFrame(results_list).to_csv(os.path.join(dataset_out_dir, "results.csv"), index=False)

    print(f"[{filename}] Finished. Results saved to {dataset_out_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--h_latent", type=float, default=5.)
    parser.add_argument("--h_interv", type=float, default=5.)
    parser.add_argument("--h_theta", type=float, default=500.)
    parser.add_argument("--n_steps", type=int, default=2000)
    parser.add_argument("--n_particles", type=int, default=20)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--lambda_regul", type=float, default=1.0)
    parser.add_argument("--graph_prior", type=str, default="er")
    parser.add_argument("--edges_per_node", type=int, default=1)
    
    parser.add_argument("--linear_gaussian", action="store_true", help="Enable Linear Gaussian metrics (I-CPDAG).")

    args = parser.parse_args()
    run_sequential(args)