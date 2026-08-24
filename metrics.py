import numpy as np
import networkx as nx
from sklearn.metrics import roc_auc_score, average_precision_score
import itertools
import json

# Try importing causaldag for Linear Gaussian cases
try:
    import causaldag as cd
    HAS_CAUSALDAG = True
except ImportError:
    HAS_CAUSALDAG = False

# --- Pure Python Graph Metrics ---

def structural_hamming_distance(true_dag, pred_dag):
    if not isinstance(true_dag, np.ndarray):
        true_dag = np.array(true_dag)
    if not isinstance(pred_dag, np.ndarray):
        pred_dag = np.array(pred_dag)

    diff = true_dag - pred_dag
    fals_neg = np.sum(diff > 0)
    fals_pos = np.sum(diff < 0)
    reversals = np.sum((pred_dag == 1) & (true_dag.T == 1))
    
    shd = fals_pos + fals_neg - reversals
    return int(shd)

def structural_intervention_distance(true_dag, pred_dag):
    if not isinstance(true_dag, np.ndarray):
        true_dag = np.array(true_dag)
    if not isinstance(pred_dag, np.ndarray):
        pred_dag = np.array(pred_dag)

    G_true = nx.from_numpy_array(true_dag, create_using=nx.DiGraph)
    G_est = nx.from_numpy_array(pred_dag, create_using=nx.DiGraph)

    TC_true_graph = nx.transitive_closure(G_true, reflexive=False)
    TC_est_graph = nx.transitive_closure(G_est, reflexive=False)

    TC_true_matrix = nx.to_numpy_array(TC_true_graph, nodelist=range(len(true_dag)))
    TC_est_matrix = nx.to_numpy_array(TC_est_graph, nodelist=range(len(pred_dag)))

    sid = np.sum(TC_true_matrix != TC_est_matrix)
    return int(sid)


# --- Linear Gaussian Metrics (I-CPDAG SHD) ---

def get_unique_intervention_targets(interv_matrix):
    if not isinstance(interv_matrix, np.ndarray):
        interv_matrix = np.array(interv_matrix)
    unique_regimes = np.unique(interv_matrix, axis=0)
    intervention_sets = []
    for row in unique_regimes:
        targets = set(np.where(row)[0])
        intervention_sets.append(targets)
    return intervention_sets

def enforce_dag(adj_matrix):
    """
    Safely removes cycles from an adjacency matrix to prevent causaldag from hanging.
    Converts graph to a DAG by removing edges that cause cycles.
    """
    G = nx.from_numpy_array(adj_matrix, create_using=nx.DiGraph)
    try:
        # If there are cycles, this will safely find and remove them
        while True:
            cycle = nx.find_cycle(G, orientation="original")
            # Remove the last edge in the cycle to break it
            G.remove_edge(cycle[-1][0], cycle[-1][1])
    except nx.NetworkXNoCycle:
        pass # It's a DAG now
    return nx.to_numpy_array(G, nodelist=range(adj_matrix.shape[0]))

def adj_to_arcs(adj_matrix):
    adj_matrix = np.array(adj_matrix)
    if adj_matrix.ndim != 2:
        adj_matrix = np.squeeze(adj_matrix)
        if adj_matrix.ndim != 2:
            raise ValueError(f"Adjacency matrix must be 2D, got shape {adj_matrix.shape}")

    arcs = set()
    rows, cols = np.where(adj_matrix != 0)
    for r, c in zip(rows, cols):
        arcs.add((r, c))
    return arcs

def structural_hamming_distance_icpdag(true_dag_adj, pred_dag_adj, intervention_targets):
    if not HAS_CAUSALDAG:
        raise ImportError("causaldag is required for Linear Gaussian metrics.")

    true_dag_adj = np.squeeze(true_dag_adj) if true_dag_adj.ndim > 2 else true_dag_adj
    pred_dag_adj = np.squeeze(pred_dag_adj) if pred_dag_adj.ndim > 2 else pred_dag_adj

    # FIX: Ensure pred_dag_adj has absolutely no cycles before sending to causaldag
    pred_dag_adj = enforce_dag(pred_dag_adj)

    n_nodes = true_dag_adj.shape[0]
    nodes = set(range(n_nodes))
    
    true_arcs = adj_to_arcs(true_dag_adj)
    pred_arcs = adj_to_arcs(pred_dag_adj)
    
    cd_true_dag = cd.DAG(nodes=nodes, arcs=true_arcs)
    cd_pred_dag = cd.DAG(nodes=nodes, arcs=pred_arcs)

    true_cpdag = cd_true_dag.cpdag()
    pred_cpdag = cd_pred_dag.cpdag()

    true_icpdag = cd_true_dag.interventional_cpdag(intervention_targets, cpdag=true_cpdag)
    pred_icpdag = cd_pred_dag.interventional_cpdag(intervention_targets, cpdag=pred_cpdag)

    return true_icpdag.shd(pred_icpdag)

def ESHD_ICPDAG(true_dag, prob_dag_model, intervention_targets, samples=100):
    shd_scores = []
    for _ in range(samples):
        sampled_dag = prob_dag_model.sample().detach().cpu().numpy()
        score = structural_hamming_distance_icpdag(true_dag, sampled_dag, intervention_targets)
        shd_scores.append(score)
    return np.mean(shd_scores) if shd_scores else None


# --- Wrapper for Sampling-Based Metrics ---

def ESHD(true_dag, prob_dag_model, samples=100):
    shd_scores = [
        structural_hamming_distance(true_dag, prob_dag_model.sample().detach().cpu().numpy())
        for _ in range(samples)
    ]
    return np.mean(shd_scores) if shd_scores else None

def ESID(true_dag, prob_dag_model, samples=100):
    # FIX: Removed joblib.Parallel to prevent nested multiprocessing deadlocks.
    # The parent script is already running in parallel.
    try:
        sid_scores = []
        for _ in range(samples):
            sampled_dag = prob_dag_model.sample().detach().cpu().numpy()
            sid_scores.append(structural_intervention_distance(true_dag, sampled_dag))
        return np.mean(sid_scores) if sid_scores else None
    except Exception as e:
        print(f"Warning: An unexpected error occurred during ESID calculation: {e}")
        return None

# --- Main Metrics Function ---

def get_all_metrics(true_dag, prob_dag_model, true_interv, pred_interv, samples=100, skip_structural_metrics=False, linear_gaussian=False):
    prob_matrix = prob_dag_model.get_prob_mask().detach().cpu().numpy().flatten()
    true_dag_flat = true_dag.flatten()
    pred_interv_flat = pred_interv.flatten()
    true_interv_flat = true_interv.flatten()

    metrics = {
        "auroc": roc_auc_score(true_dag_flat, prob_matrix),
        "auprc": average_precision_score(true_dag_flat, prob_matrix),
        "intv_auroc": roc_auc_score(true_interv_flat, pred_interv_flat),
        "intv_auprc": average_precision_score(true_interv_flat, pred_interv_flat),
    }

    if not skip_structural_metrics:
        if linear_gaussian:
            intervention_targets = get_unique_intervention_targets(true_interv)
            metrics["eshd"] = ESHD_ICPDAG(true_dag, prob_dag_model, intervention_targets, samples)
            metrics["esid"] = None 
        else:
            metrics["esid"] = ESID(true_dag, prob_dag_model, samples)
            metrics["eshd"] = ESHD(true_dag, prob_dag_model, samples)
    else:
        metrics["esid"] = None
        metrics["eshd"] = None
        
    return metrics

def _flatten_without_diagonal(matrix):
    matrix = np.asarray(matrix)
    mask = ~np.eye(matrix.shape[0], dtype=bool)
    return matrix[mask]