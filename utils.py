import torch
import numpy as np

device = "cuda" if torch.cuda.is_available() else "cpu"


def format_data_for_meta_learning(data, output_tensors=True):
    """
    Formats raw data into meta-learning sets (support, query, holdout).
    Returns lists of tensors/arrays, robust to varying sample sizes.
    """
    D_support_maml_list, D_query_maml_list = [], []
    adaptation_set_size = data.n_ho_observations
    
    if hasattr(data, 'envs') and data.envs is not None:
        unique_envs = sorted(list(set(data.envs)))
        for env_no in unique_envs:
            arr = data.x_interv_data[data.envs == env_no].copy()
            if arr.shape[0] <= adaptation_set_size:
                continue
            D_support_maml_list.append(arr[-adaptation_set_size:])
            D_query_maml_list.append(arr[:-adaptation_set_size])

    D_holdout_tasks_list = []
    if hasattr(data, 'envs_ho') and data.envs_ho is not None:
        unique_envs_ho = sorted(list(set(data.envs_ho)))
        for env_no in unique_envs_ho:
            arr_ho = data.x_ho_interv_data[data.envs_ho == env_no]
            if arr_ho.shape[0] > 0:
                D_holdout_tasks_list.append(arr_ho)

    if output_tensors:
        D_support_maml = [torch.tensor(arr, device=device, dtype=torch.float32) for arr in D_support_maml_list]
        D_query_maml = [torch.tensor(arr, device=device, dtype=torch.float32) for arr in D_query_maml_list]
        D_holdout_tasks = [torch.tensor(arr, device=device, dtype=torch.float32) for arr in D_holdout_tasks_list]
        return D_support_maml, D_query_maml, D_holdout_tasks
    else:
        return D_support_maml_list, D_query_maml_list, D_holdout_tasks_list


def hsic(X, Y, sigma=1.0):
    """
    Computes the Hilbert-Schmidt Independence Criterion (HSIC) to measure
    the dependence between two random variables.
    
    Args:
        X (torch.Tensor): A tensor of shape (n_samples,).
        Y (torch.Tensor): A tensor of shape (n_samples,).
        sigma (float): The bandwidth of the RBF kernel.
        
    Returns:
        torch.Tensor: The HSIC value (a scalar).
    """
    n = X.shape[0]
    if n < 2:
        return torch.tensor(0.0, device=X.device)

    # Reshape for broadcasting
    X = X.unsqueeze(1)
    Y = Y.unsqueeze(1)

    # Create Gram matrices using the RBF kernel
    K_X = torch.exp(-torch.cdist(X, X)**2 / (2 * sigma**2))
    K_Y = torch.exp(-torch.cdist(Y, Y)**2 / (2 * sigma**2))

    # Centering matrix
    H = torch.eye(n, device=X.device) - 1.0 / n

    # Calculate HSIC
    hsic_val = torch.trace(K_X @ H @ K_Y @ H) / ((n - 1)**2)
    return hsic_val


def average_pairwise_hsic(residuals, sigma=1.0):
    """
    Computes the average pairwise HSIC between all columns of the residuals tensor.
    This is a vectorized implementation for efficiency.

    Args:
        residuals (torch.Tensor): A tensor of shape (n_samples, n_nodes).
        sigma (float): The bandwidth of the RBF kernel.

    Returns:
        torch.Tensor: The average pairwise HSIC value (a scalar).
    """
    n_samples, n_nodes = residuals.shape
    if n_samples < 2 or n_nodes < 2:
        return torch.tensor(0.0, device=residuals.device)

    # Compute all Gram matrices at once.
    # diffs_per_col has shape (n_samples, n_samples, n_nodes)
    diffs_per_col = residuals.unsqueeze(1) - residuals.unsqueeze(0)
    # Ks has shape (n_nodes, n_samples, n_samples)
    Ks = torch.exp(-(diffs_per_col**2) / (2 * sigma**2)).permute(2, 0, 1)

    # Centering matrix
    H = torch.eye(n_samples, device=residuals.device) - 1.0 / n_samples
    
    # Center all Gram matrices
    # Cs has shape (n_nodes, n_samples, n_samples)
    Cs = H @ Ks @ H

    # --- Vectorized calculation of total pairwise HSIC ---
    # This calculation is equivalent to sum_{i<j} Tr(C_i @ C_j)
    sum_K = torch.sum(Ks, dim=0)
    sum_C = torch.sum(Cs, dim=0)

    # Note: torch.sum(A * B) is a fast way to compute Tr(A.T @ B) for symmetric A,B
    term1 = torch.sum(sum_K * sum_C) 
    term2 = torch.sum(Ks * Cs) # This is sum_i Tr(K_i @ C_i)

    # The 0.5 corrects for double-counting pairs (i,j) and (j,i)
    total_hsic_val = 0.5 * (term1 - term2)
    
    # Normalize by the number of samples squared
    total_hsic_normalized = total_hsic_val / ((n_samples - 1)**2)

    # --- Return the average over all pairs ---
    num_pairs = n_nodes * (n_nodes - 1) / 2.0
    return total_hsic_normalized / num_pairs


def normalize_meta_learning_sets(d_support, d_query, d_holdout_tasks, epsilon=1e-8):
    """Performs per-task z-score normalization on lists of tensors or numpy arrays."""
    normalized_d_support, normalized_d_query, normalized_d_holdout_tasks = [], [], []
    
    # --- Process Support and Query Sets ---
    for i, task_data_support in enumerate(d_support):
        is_tensor = isinstance(task_data_support, torch.Tensor)
        # Check if the support set is not empty
        if (is_tensor and task_data_support.numel() > 0) or \
           (not is_tensor and task_data_support.size > 0):
            
            # Calculate mean and std using appropriate library
            mean_s = torch.mean(task_data_support) if is_tensor else np.mean(task_data_support)
            std_s = torch.std(task_data_support) if is_tensor else np.std(task_data_support)
            
            # Normalize and append support data
            normalized_d_support.append((task_data_support - mean_s) / (std_s + epsilon))
            
            # Handle corresponding query data
            if i < len(d_query):
                query_data = d_query[i]
                is_query_tensor = isinstance(query_data, torch.Tensor)
                # Normalize if not empty, otherwise append as is
                if (is_query_tensor and query_data.numel() > 0) or \
                   (not is_query_tensor and query_data.size > 0):
                    normalized_d_query.append((query_data - mean_s) / (std_s + epsilon))
                else:
                    normalized_d_query.append(query_data)
        else:
            # Append empty support data
            normalized_d_support.append(task_data_support)
            # Append corresponding query data
            if i < len(d_query):
                normalized_d_query.append(d_query[i])

    # --- Process Holdout Sets ---
    for task_data_ho in d_holdout_tasks:
        is_tensor = isinstance(task_data_ho, torch.Tensor)
        # Check if the holdout set is not empty
        if (is_tensor and task_data_ho.numel() > 0) or \
           (not is_tensor and task_data_ho.size > 0):
            
            # Calculate mean and std using appropriate library
            mean_ho = torch.mean(task_data_ho) if is_tensor else np.mean(task_data_ho)
            std_ho = torch.std(task_data_ho) if is_tensor else np.std(task_data_ho)
            
            # Normalize and append holdout data
            normalized_d_holdout_tasks.append((task_data_ho - mean_ho) / (std_ho + epsilon))
        else:
            # Append empty holdout data
            normalized_d_holdout_tasks.append(task_data_ho)

    return normalized_d_support, normalized_d_query, normalized_d_holdout_tasks