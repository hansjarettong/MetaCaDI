import argparse
import os
import pickle

import numpy as np
import jax.numpy as jnp
import networkx as nx
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Matern

try:
    from bacadi.eval.target import Target
except ImportError:
    print("Error: Could not import 'Target' from 'bacadi.eval.target'.")
    print("Please ensure the 'bacadi' library is in your Python path.")
    exit(1)


def generate_random_dag(n_nodes: int, graph_type: str, edges_per_node: float) -> nx.DiGraph:
    """Generates a random Directed Acyclic Graph (DAG)."""
    if graph_type == 'er':
        p = edges_per_node / (n_nodes - 1) if n_nodes > 1 else 0
        G = nx.erdos_renyi_graph(n_nodes, p, directed=True)
    elif graph_type == 'sf':
        G = nx.scale_free_graph(n_nodes)
        G = nx.DiGraph(G)
    else:
        raise ValueError(f"Unknown graph type: {graph_type}")

    for u, v in list(G.edges()):
        if u >= v:
            G.remove_edge(u, v)

    assert nx.is_directed_acyclic_graph(G), "Graph is not a DAG after cycle breaking."
    return G


def sample_from_scm(n_samples: int,
                    n_nodes: int,
                    topological_order: list,
                    dag: nx.DiGraph,
                    gp_scm: dict,
                    intervention_effect: dict = None,
                    intervention_type: str = 'hard',
                    interventional_gps: dict = None) -> np.ndarray:
    """Samples data from the Gaussian Process-based Structural Causal Model (GP-SCM)."""
    if n_samples == 0:
        return np.zeros((0, n_nodes))
        
    if intervention_effect is None:
        intervention_effect = {}
    if interventional_gps is None:
        interventional_gps = {}
        
    data = np.zeros((n_samples, n_nodes))

    for node_idx in topological_order:
        if node_idx in intervention_effect or node_idx in interventional_gps:
            
            if intervention_type == 'hard':
                intervention = intervention_effect[node_idx]
                intervention_noise_std = 1e-5
                data[:, node_idx] = np.random.normal(loc=intervention,
                                                    scale=intervention_noise_std,
                                                    size=n_samples)
            elif intervention_type == 'soft':
                intervention = intervention_effect[node_idx]
                parents = list(dag.predecessors(node_idx))
                gp = gp_scm[node_idx]
                if not parents:
                    mean, std = gp
                    data[:, node_idx] = np.random.normal(mean + intervention, std, size=n_samples)
                else:
                    parent_data = data[:, parents]
                    if not hasattr(gp, 'X_train_'):
                        dummy_X = np.random.rand(10, len(parents)) * 4 - 2
                        dummy_y = gp.sample_y(dummy_X, random_state=None).flatten()
                        gp.fit(dummy_X, dummy_y)
                    mean_preds, std_preds = gp.predict(parent_data, return_std=True)
                    std_preds[std_preds < 1e-6] = 1e-6
                    noise = np.random.normal(0, std_preds, size=n_samples)
                    data[:, node_idx] = mean_preds + intervention + noise

            elif intervention_type == 'mechanism_change':
                parents = list(dag.predecessors(node_idx))
                gp = interventional_gps[node_idx]
                if not parents:
                    mean, std = gp
                    data[:, node_idx] = np.random.normal(mean, std, size=n_samples)
                else:
                    parent_data = data[:, parents]
                    if not hasattr(gp, 'X_train_'):
                        dummy_X = np.random.rand(10, len(parents)) * 4 - 2
                        dummy_y = gp.sample_y(dummy_X, random_state=None).flatten()
                        gp.fit(dummy_X, dummy_y)
                    mean_preds, std_preds = gp.predict(parent_data, return_std=True)
                    std_preds[std_preds < 1e-6] = 1e-6
                    noise = np.random.normal(0, std_preds, size=n_samples)
                    data[:, node_idx] = mean_preds + noise
            else:
                raise ValueError(f"Unknown intervention type: {intervention_type}")

        else:
            parents = list(dag.predecessors(node_idx))
            if not parents:
                mean, std = gp_scm[node_idx]
                data[:, node_idx] = np.random.normal(mean, std, size=n_samples)
            else:
                gp = gp_scm[node_idx]
                parent_data = data[:, parents]
                if not hasattr(gp, 'X_train_'):
                    dummy_X = np.random.rand(10, len(parents)) * 4 - 2
                    dummy_y = gp.sample_y(dummy_X, random_state=None).flatten()
                    gp.fit(dummy_X, dummy_y)
                mean_preds, std_preds = gp.predict(parent_data, return_std=True)
                std_preds[std_preds < 1e-6] = 1e-6
                noise = np.random.normal(0, std_preds, size=n_samples)
                data[:, node_idx] = mean_preds + noise
    return data


def main():
    """Main function to load a template .pk file and replace its data with GP-generated data."""
    parser = argparse.ArgumentParser(
        description="Replaces data in a bacadi-generated .pk file with data from a GP SCM.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("template_path", type=str, help="Path to the template .pk file generated by the original script.")
    parser.add_argument("--seed", type=int, default=1, help="Random seed for reproducibility of the GP data.")
    
    # Graph and SCM parameters
    parser.add_argument("--graph_type", type=str, default="sf", choices=['er', 'sf'], help="Type of random graph for the new data.")
    parser.add_argument("--edges_per_node", type=float, default=2.0, help="Average edges per node for new ER graphs.")
    parser.add_argument("--gp_noise_std", type=float, default=0.5, help="Std deviation of noise in the GP SCM mechanisms (alpha).")
    parser.add_argument("--observational_kernel", type=str, default="matern", choices=['rbf', 'matern'], help="GP kernel for observational mechanisms.")
    parser.add_argument("--interventional_kernel", type=str, default="rbf", choices=['rbf', 'matern'], help="GP kernel for mechanism_change interventions.")
    parser.add_argument("--matern_nu", type=float, default=1.5, help="The nu parameter for the Matérn kernel.")

    # Intervention parameters
    parser.add_argument("--intervention_type", type=str, default="mechanism_change", 
                        choices=['hard', 'soft', 'mechanism_change'], help="Type of intervention.")
    parser.add_argument("--min_intervention_strength", type=float, default=2.0, help="Minimum magnitude of the intervention effect for soft/hard types.")
    parser.add_argument("--max_intervention_strength", type=float, default=5.0, help="Maximum magnitude of the intervention effect for soft/hard types.")
    parser.add_argument("--distractor_prob", type=float, default=0, help="Probability of an environment being a 'distractor' (no intervention).")
    parser.add_argument("--targets_percentage", type=float, default=0.2,
                    help="Percentage of nodes to intervene on in each non-distractor environment (e.g., 0.2 for 20%).")
    
    # Few-shot parameters
    parser.add_argument("--k_shot", type=int, default=10, help="Support set size.")
    parser.add_argument("--k_shot_random", action="store_true", help="If true, sample k uniformly from [1, 10] per task.")

    args = parser.parse_args()
    
    QUERY_SET_SIZE = 100 # Constant query size

    print(f"1. Loading template data from '{args.template_path}'...")
    if not os.path.exists(args.template_path):
        print(f"Error: Template file not found at '{args.template_path}'")
        exit(1)
        
    with open(args.template_path, 'rb') as f:
        template_data = pickle.load(f)

    n_nodes = template_data.n_vars
    num_total_envs = len(template_data.x_interv)
    if num_total_envs == 0:
        print("Error: The template file contains no environments.")
        exit(1)
    num_interv_envs = num_total_envs - 1

    print(f"   -> Template has {n_nodes} nodes, {num_total_envs} environments.")
    if args.k_shot_random:
        print(f"   -> Mode: RANDOM k-shot. Dataset sizes will vary (Query={QUERY_SET_SIZE}, Support=Random[1,10]).")
    else:
        print(f"   -> Mode: FIXED k-shot. Dataset sizes: Query={QUERY_SET_SIZE}, Support={args.k_shot}.")


    np.random.seed(args.seed)
    print("\n2. Generating new data from a Gaussian Process SCM...")
    dag = generate_random_dag(n_nodes, args.graph_type, args.edges_per_node)
    topological_order = list(nx.topological_sort(dag))

    gp_scm = {}
    for i in range(n_nodes):
        parents = list(dag.predecessors(i))
        if not parents:
            gp_scm[i] = (np.random.normal(0, 1), 1.0)
        else:
            input_dim = len(parents)
            if args.observational_kernel == 'rbf':
                kernel = ConstantKernel(1.0) * RBF(length_scale=np.random.uniform(0.5, 2.0, size=input_dim))
            else: # matern
                kernel = ConstantKernel(1.0) * Matern(length_scale=np.random.uniform(0.5, 2.0, size=input_dim), nu=args.matern_nu)
            gp_scm[i] = GaussianProcessRegressor(kernel=kernel, alpha=args.gp_noise_std**2, n_restarts_optimizer=5)

    # Determine K for Observational Environment (Env 0)
    if args.k_shot_random:
        k_obs_train = np.random.randint(1, 11)
        k_obs_ho = np.random.randint(1, 11)
    else:
        k_obs_train = args.k_shot
        k_obs_ho = args.k_shot

    n_train_obs = QUERY_SET_SIZE + k_obs_train
    n_ho_obs = k_obs_ho

    # Generate observational data (env 0)
    obs_data_train = sample_from_scm(n_train_obs, n_nodes, topological_order, dag, gp_scm)
    obs_data_ho = sample_from_scm(n_ho_obs, n_nodes, topological_order, dag, gp_scm)

    all_x_interv_data_np = [obs_data_train]
    all_envs_np = [np.full(n_train_obs, 0)]
    x_interv = [({'n_samples': n_train_obs}, obs_data_train)]
    
    all_x_ho_interv_data_np = [obs_data_ho]
    all_envs_ho_np = [np.full(n_ho_obs, 0)]
    x_ho_interv = [({'n_samples': n_ho_obs}, obs_data_ho)]

    interv_targets_np = np.zeros((num_total_envs, n_nodes), dtype=bool)

    for i in range(num_interv_envs):
        is_distractor = np.random.rand() < args.distractor_prob
        env_idx = i + 1
        
        # Determine K for this Interventional Environment
        if args.k_shot_random:
            k_train = np.random.randint(1, 11)
            k_ho = np.random.randint(1, 11)
        else:
            k_train = args.k_shot
            k_ho = args.k_shot

        n_train_curr = QUERY_SET_SIZE + k_train
        n_ho_curr = k_ho
        
        intervention_effect = None
        current_interventional_gps = None

        if is_distractor:
            interv_targets_np[env_idx, :] = False
        else:
            num_targets = max(1, int(n_nodes * args.targets_percentage))
            interv_nodes = np.random.choice(n_nodes, size=num_targets, replace=False)
            interv_targets_np[env_idx, interv_nodes] = True
            
            if args.intervention_type == 'mechanism_change':
                current_interventional_gps = {}
                for node in interv_nodes:
                    parents = list(dag.predecessors(node))
                    if not parents:
                        current_interventional_gps[node] = (np.random.normal(0, 2), np.random.uniform(1.0, 2.0))
                    else:
                        input_dim = len(parents)
                        if args.interventional_kernel == 'rbf':
                            interv_kernel = ConstantKernel(1.0) * RBF(length_scale=np.random.uniform(0.5, 2.0, size=input_dim))
                        else: # matern
                            interv_kernel = ConstantKernel(1.0) * Matern(length_scale=np.random.uniform(0.5, 2.0, size=input_dim), nu=args.matern_nu)
                        current_interventional_gps[node] = GaussianProcessRegressor(kernel=interv_kernel, alpha=args.gp_noise_std**2, n_restarts_optimizer=5)
            else: # hard or soft
                intervention_effect = {}
                for node in interv_nodes:
                     interv_strength = np.random.uniform(low=args.min_intervention_strength, high=args.max_intervention_strength) * np.random.choice([-1, 1])
                     intervention_effect[node] = interv_strength
        
        # Generate interventional data with dynamic sizes
        env_data_train = sample_from_scm(n_train_curr, n_nodes, topological_order, dag, gp_scm, intervention_effect, args.intervention_type, current_interventional_gps)
        all_x_interv_data_np.append(env_data_train)
        all_envs_np.append(np.full(n_train_curr, env_idx))
        x_interv.append(({'n_samples': n_train_curr}, env_data_train))

        env_data_ho = sample_from_scm(n_ho_curr, n_nodes, topological_order, dag, gp_scm, intervention_effect, args.intervention_type, current_interventional_gps)
        all_x_ho_interv_data_np.append(env_data_ho)
        all_envs_ho_np.append(np.full(n_ho_curr, env_idx))
        x_ho_interv.append(({'n_samples': n_ho_curr}, env_data_ho))

    print("\n3. Replacing data in the loaded object...")
    g_gt_mat_np = nx.to_numpy_array(dag, nodelist=sorted(dag.nodes()))
    
    replaced_data = template_data._replace(
        g=jnp.array(g_gt_mat_np, dtype=jnp.int64),
        n_ho_observations=args.k_shot, # Metadata field (might be inaccurate if random, but array sizes are correct)
        n_observations=QUERY_SET_SIZE + args.k_shot, # FIXED: Changed from QUERY_SIZE to QUERY_SET_SIZE
        x=jnp.array(obs_data_train, dtype=jnp.float64),
        x_ho=jnp.array(obs_data_ho, dtype=jnp.float64),
        x_interv=[(interv, jnp.array(data, dtype=jnp.float64)) for interv, data in x_interv],
        x_interv_data=jnp.array(np.concatenate(all_x_interv_data_np), dtype=jnp.float64),
        interv_targets=jnp.array(interv_targets_np, dtype=jnp.bool_),
        envs=jnp.array(np.concatenate(all_envs_np), dtype=jnp.int32),
        x_ho_interv=[(interv, jnp.array(data, dtype=jnp.float64)) for interv, data in x_ho_interv],
        x_ho_interv_data=jnp.array(np.concatenate(all_x_ho_interv_data_np), dtype=jnp.float64),
        interv_targets_ho=jnp.array(interv_targets_np, dtype=jnp.bool_),
        envs_ho=jnp.array(np.concatenate(all_envs_ho_np), dtype=jnp.int32)
    )

    dir_name = os.path.dirname(args.template_path)
    base_name = os.path.basename(args.template_path)
    
    new_base_name = base_name.replace('.pk', '_GP.pk')
    
    output_path = os.path.join(dir_name, new_base_name)

    print(f"\n4. Saving replaced data to '{output_path}'...")
    with open(output_path, 'wb') as f:
        pickle.dump(replaced_data, f)

    print("\n✅ Successfully replaced data and saved new file!")

if __name__ == "__main__":
    main()