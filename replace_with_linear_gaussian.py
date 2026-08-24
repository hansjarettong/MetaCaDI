import argparse
import os
import pickle
import numpy as np
import jax.numpy as jnp
import networkx as nx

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

    # Ensure the graph is acyclic
    for u, v in list(G.edges()):
        if u >= v:
            G.remove_edge(u, v)

    assert nx.is_directed_acyclic_graph(G), "Graph is not a DAG after cycle breaking."
    return G

def sample_from_linear_scm(n_samples: int,
                           n_nodes: int,
                           topological_order: list,
                           dag: nx.DiGraph,
                           weights: dict,
                           noise_std: float = 1.0,
                           intervention_targets: list = None,
                           intervention_type: str = 'shift',
                           intervention_params: dict = None) -> np.ndarray:
    """Samples data from a Linear Gaussian SCM."""
    if n_samples == 0:
        return np.zeros((0, n_nodes))
        
    if intervention_targets is None:
        intervention_targets = []
    if intervention_params is None:
        intervention_params = {}
        
    data = np.zeros((n_samples, n_nodes))

    for node_idx in topological_order:
        parents = list(dag.predecessors(node_idx))
        
        # Determine if this node is intervened
        is_intervened = node_idx in intervention_targets
        
        # Base noise
        noise = np.random.normal(0, noise_std, size=n_samples)

        if is_intervened:
            if intervention_type == 'hard':
                # X_j = N(mu, sigma) - parents ignored
                mu = intervention_params.get(node_idx, {}).get('mean', 2.0)
                data[:, node_idx] = np.random.normal(mu, 0.1, size=n_samples)
            
            elif intervention_type == 'shift':
                # X_j = W*Parents + Shift + Noise
                parent_contrib = np.zeros(n_samples)
                if parents:
                    for p in parents:
                        w = weights[node_idx][p]
                        parent_contrib += w * data[:, p]
                
                shift = intervention_params.get(node_idx, {}).get('shift', 2.0)
                data[:, node_idx] = parent_contrib + shift + noise
                
            elif intervention_type == 'mechanism_change':
                # X_j = W_new * Parents + Noise
                parent_contrib = np.zeros(n_samples)
                if parents:
                    # Use modified weights for this intervention
                    new_weights = intervention_params.get(node_idx, {}).get('weights', {})
                    for p in parents:
                        w = new_weights.get(p, 0.0) # Default to 0 if edge removed, or specific weight
                        parent_contrib += w * data[:, p]
                data[:, node_idx] = parent_contrib + noise
        else:
            # Observational mechanism
            parent_contrib = np.zeros(n_samples)
            if parents:
                for p in parents:
                    w = weights[node_idx][p]
                    parent_contrib += w * data[:, p]
            data[:, node_idx] = parent_contrib + noise

    return data

def main():
    parser = argparse.ArgumentParser(description="Replaces data in a template .pk file with Linear Gaussian data.")
    parser.add_argument("template_path", type=str, help="Path to the template .pk file.")
    parser.add_argument("--seed", type=int, default=1, help="Random seed.")
    
    # Graph params
    parser.add_argument("--graph_type", type=str, default="er", choices=['er', 'sf'])
    parser.add_argument("--edges_per_node", type=float, default=2.0)
    
    # Linear Gaussian params
    parser.add_argument("--noise_std", type=float, default=1.0, help="Standard deviation of additive noise.")
    parser.add_argument("--weight_min", type=float, default=0.5, help="Min absolute value for edge weights.")
    parser.add_argument("--weight_max", type=float, default=2.0, help="Max absolute value for edge weights.")

    # Intervention params
    parser.add_argument("--intervention_type", type=str, default="shift", choices=['hard', 'shift', 'mechanism_change'])
    parser.add_argument("--intervention_strength", type=float, default=2.0, help="Mean shift magnitude.")
    parser.add_argument("--distractor_prob", type=float, default=0.0)
    parser.add_argument("--targets_percentage", type=float, default=0.2)
    
    args = parser.parse_args()

    print(f"1. Loading template '{args.template_path}'...")
    if not os.path.exists(args.template_path):
        print(f"Error: Template file not found.")
        exit(1)
        
    with open(args.template_path, 'rb') as f:
        template_data = pickle.load(f)

    n_nodes = template_data.n_vars
    num_total_envs = len(template_data.x_interv)
    num_interv_envs = num_total_envs - 1

    # Extract sample sizes
    n_train_obs = template_data.n_observations
    n_train_interv = template_data.x_interv[1][0]['n_samples'] if num_interv_envs > 0 else 0
    n_ho_samples = template_data.n_ho_observations

    np.random.seed(args.seed)
    
    # 2. Generate DAG and Weights
    print(f"2. Generating Linear Gaussian Model ({args.graph_type})...")
    dag = generate_random_dag(n_nodes, args.graph_type, args.edges_per_node)
    topological_order = list(nx.topological_sort(dag))

    # Generate Observational Weights
    # weights[child][parent] = w
    obs_weights = {i: {} for i in range(n_nodes)}
    for j in range(n_nodes):
        for i in dag.predecessors(j):
            # Sample weight in [-max, -min] U [min, max]
            sign = np.random.choice([-1, 1])
            w = np.random.uniform(args.weight_min, args.weight_max) * sign
            obs_weights[j][i] = w

    # 3. Generate Data
    # Observational
    obs_data_train = sample_from_linear_scm(n_train_obs, n_nodes, topological_order, dag, obs_weights, args.noise_std)
    obs_data_ho = sample_from_linear_scm(n_ho_samples, n_nodes, topological_order, dag, obs_weights, args.noise_std)

    all_x_interv_data = [obs_data_train]
    all_envs = [np.full(n_train_obs, 0)]
    x_interv = [({'n_samples': n_train_obs}, obs_data_train)]
    
    all_x_ho_data = [obs_data_ho]
    all_envs_ho = [np.full(n_ho_samples, 0)]
    x_ho_interv = [({'n_samples': n_ho_samples}, obs_data_ho)]

    interv_targets_mask = np.zeros((num_total_envs, n_nodes), dtype=bool)

    for i in range(num_interv_envs):
        env_idx = i + 1
        is_distractor = np.random.rand() < args.distractor_prob
        
        current_interv_targets = []
        current_interv_params = {}

        if not is_distractor:
            num_targets = max(1, int(n_nodes * args.targets_percentage))
            current_interv_targets = np.random.choice(n_nodes, size=num_targets, replace=False).tolist()
            interv_targets_mask[env_idx, current_interv_targets] = True
            
            for target in current_interv_targets:
                if args.intervention_type == 'hard':
                    current_interv_params[target] = {'mean': np.random.uniform(-args.intervention_strength, args.intervention_strength)}
                elif args.intervention_type == 'shift':
                    current_interv_params[target] = {'shift': np.random.choice([-1, 1]) * args.intervention_strength}
                elif args.intervention_type == 'mechanism_change':
                    # Resample weights for the target node
                    new_weights = {}
                    for p in dag.predecessors(target):
                        sign = np.random.choice([-1, 1])
                        w = np.random.uniform(args.weight_min, args.weight_max) * sign
                        new_weights[p] = w
                    current_interv_params[target] = {'weights': new_weights}

        # Generate Interventional Data
        env_train = sample_from_linear_scm(n_train_interv, n_nodes, topological_order, dag, obs_weights, 
                                           args.noise_std, current_interv_targets, args.intervention_type, current_interv_params)
        env_ho = sample_from_linear_scm(n_ho_samples, n_nodes, topological_order, dag, obs_weights, 
                                        args.noise_std, current_interv_targets, args.intervention_type, current_interv_params)

        all_x_interv_data.append(env_train)
        all_envs.append(np.full(n_train_interv, env_idx))
        x_interv.append(({'n_samples': n_train_interv}, env_train))

        all_x_ho_data.append(env_ho)
        all_envs_ho.append(np.full(n_ho_samples, env_idx))
        x_ho_interv.append(({'n_samples': n_ho_samples}, env_ho))

    # 4. Save
    print("3. Saving Linear Gaussian dataset...")
    g_mat = nx.to_numpy_array(dag, nodelist=sorted(dag.nodes()))
    
    replaced_data = template_data._replace(
        g=jnp.array(g_mat, dtype=jnp.int64),
        n_ho_observations=n_ho_samples,
        n_observations=n_train_obs, 
        x=jnp.array(obs_data_train, dtype=jnp.float64),
        x_ho=jnp.array(obs_data_ho, dtype=jnp.float64),
        x_interv=[(meta, jnp.array(d, dtype=jnp.float64)) for meta, d in x_interv],
        x_interv_data=jnp.array(np.concatenate(all_x_interv_data), dtype=jnp.float64),
        interv_targets=jnp.array(interv_targets_mask, dtype=jnp.bool_),
        envs=jnp.array(np.concatenate(all_envs), dtype=jnp.int32),
        x_ho_interv=[(meta, jnp.array(d, dtype=jnp.float64)) for meta, d in x_ho_interv],
        x_ho_interv_data=jnp.array(np.concatenate(all_x_ho_data), dtype=jnp.float64),
        interv_targets_ho=jnp.array(interv_targets_mask, dtype=jnp.bool_),
        envs_ho=jnp.array(np.concatenate(all_envs_ho), dtype=jnp.int32)
    )

    output_path = args.template_path.replace('.pk', '_Linear.pk')
    with open(output_path, 'wb') as f:
        pickle.dump(replaced_data, f)

    print(f"✅ Saved to: {output_path}")

if __name__ == "__main__":
    main()