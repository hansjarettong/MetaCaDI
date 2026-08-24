import torch
import torch.nn as nn
import torch.nn.functional as F
from metacadi_base import MetaCausalDAG, lsqL2b

# --- Ablation 1: Input Feature Variants ---

class GumbelZetaNN_1A_RawOnly(nn.Module):
    """Ablation 1A: Input only raw support set data."""
    def __init__(self, n_nodes, n_hidden_layers=2, h_units_to_node_ratio=2, device_val="cpu", **kwargs):
        super().__init__()
        self.device = torch.device(device_val)
        h_units_size = int(n_nodes * h_units_to_node_ratio)
        input_dim = n_nodes # Only X

        # Outer FNN
        outer_layers = [nn.Linear(input_dim, h_units_size), nn.ReLU()]
        for _ in range(n_hidden_layers):
            outer_layers.extend([nn.Linear(h_units_size, h_units_size), nn.ReLU()])
        outer_layers.append(nn.Linear(h_units_size, n_nodes))
        self.outer_FNN = nn.Sequential(*outer_layers).to(self.device)

        # Final NN
        final_layers = [nn.Linear(2 * n_nodes, h_units_size), nn.ReLU()]
        for _ in range(n_hidden_layers):
            final_layers.extend([nn.Linear(h_units_size, h_units_size), nn.ReLU()])
        final_layers.append(nn.Linear(h_units_size, n_nodes))
        self.final_NN = nn.Sequential(*final_layers).to(self.device)
        self.output_norm = nn.LayerNorm(n_nodes).to(self.device)

    def forward(self, X_task_data, recon_X_obs, recon_X_intv):
        # Ignore recon arguments
        combined = X_task_data
        nn_mean_logits = self.outer_FNN(combined).mean(dim=0, keepdim=True)
        mean_nn_logits = self.outer_FNN(combined.mean(dim=0, keepdim=True))
        final_input = torch.cat([nn_mean_logits, mean_nn_logits], dim=1)
        return self.output_norm(self.final_NN(final_input)).flatten()

class GumbelZetaNN_1B_NoResiduals(nn.Module):
    """Ablation 1B: Input D_s, Mean, Std. No predictions/residuals."""
    def __init__(self, n_nodes, n_hidden_layers=2, h_units_to_node_ratio=2, device_val="cpu", **kwargs):
        super().__init__()
        self.device = torch.device(device_val)
        h_units_size = int(n_nodes * h_units_to_node_ratio)
        input_dim = 3 * n_nodes # X, Mean, Std

        outer_layers = [nn.Linear(input_dim, h_units_size), nn.ReLU()]
        for _ in range(n_hidden_layers):
            outer_layers.extend([nn.Linear(h_units_size, h_units_size), nn.ReLU()])
        outer_layers.append(nn.Linear(h_units_size, n_nodes))
        self.outer_FNN = nn.Sequential(*outer_layers).to(self.device)

        final_layers = [nn.Linear(2 * n_nodes, h_units_size), nn.ReLU()]
        for _ in range(n_hidden_layers):
            final_layers.extend([nn.Linear(h_units_size, h_units_size), nn.ReLU()])
        final_layers.append(nn.Linear(h_units_size, n_nodes))
        self.final_NN = nn.Sequential(*final_layers).to(self.device)
        self.output_norm = nn.LayerNorm(n_nodes).to(self.device)

    def forward(self, X_task_data, recon_X_obs, recon_X_intv):
        combined = torch.cat([
            X_task_data,
            X_task_data.mean(dim=0, keepdim=True).expand_as(X_task_data),
            X_task_data.std(dim=0, keepdim=True).expand_as(X_task_data),
        ], dim=1)
        nn_mean_logits = self.outer_FNN(combined).mean(dim=0, keepdim=True)
        mean_nn_logits = self.outer_FNN(combined.mean(dim=0, keepdim=True))
        final_input = torch.cat([nn_mean_logits, mean_nn_logits], dim=1)
        return self.output_norm(self.final_NN(final_input)).flatten()

class GumbelZetaNN_1C_NoStats(nn.Module):
    """Ablation 1C: Input D_s, Recons, Residuals. No Mean/Std."""
    def __init__(self, n_nodes, n_hidden_layers=2, h_units_to_node_ratio=2, device_val="cpu", **kwargs):
        super().__init__()
        self.device = torch.device(device_val)
        h_units_size = int(n_nodes * h_units_to_node_ratio)
        input_dim = 7 * n_nodes # 9 minus 2 (mean/std)

        outer_layers = [nn.Linear(input_dim, h_units_size), nn.ReLU()]
        for _ in range(n_hidden_layers):
            outer_layers.extend([nn.Linear(h_units_size, h_units_size), nn.ReLU()])
        outer_layers.append(nn.Linear(h_units_size, n_nodes))
        self.outer_FNN = nn.Sequential(*outer_layers).to(self.device)

        final_layers = [nn.Linear(2 * n_nodes, h_units_size), nn.ReLU()]
        for _ in range(n_hidden_layers):
            final_layers.extend([nn.Linear(h_units_size, h_units_size), nn.ReLU()])
        final_layers.append(nn.Linear(h_units_size, n_nodes))
        self.final_NN = nn.Sequential(*final_layers).to(self.device)
        self.output_norm = nn.LayerNorm(n_nodes).to(self.device)

    def forward(self, X_task_data, recon_X_obs, recon_X_intv):
        residuals_obs = X_task_data - recon_X_obs
        residuals_intv = X_task_data - recon_X_intv
        combined = torch.cat([
            X_task_data, recon_X_obs, residuals_obs, residuals_obs**2,
            recon_X_intv, residuals_intv, residuals_intv**2
        ], dim=1)
        
        nn_mean_logits = self.outer_FNN(combined).mean(dim=0, keepdim=True)
        mean_nn_logits = self.outer_FNN(combined.mean(dim=0, keepdim=True))
        final_input = torch.cat([nn_mean_logits, mean_nn_logits], dim=1)
        return self.output_norm(self.final_NN(final_input)).flatten()

# --- Ablation 2: Architecture Variants ---

class GumbelZetaNN_2A_NaiveMean(nn.Module):
    """Ablation 2A: Simple column-wise mean of feature matrix -> Classifier."""
    def __init__(self, n_nodes, n_hidden_layers=2, h_units_to_node_ratio=2, device_val="cpu", **kwargs):
        super().__init__()
        self.device = torch.device(device_val)
        h_units_size = int(n_nodes * h_units_to_node_ratio)
        input_dim = 9 * n_nodes 

        # Final Classifier taking the pooled vector
        layers = [nn.Linear(input_dim, h_units_size), nn.ReLU()]
        for _ in range(n_hidden_layers):
            layers.extend([nn.Linear(h_units_size, h_units_size), nn.ReLU()])
        layers.append(nn.Linear(h_units_size, n_nodes))
        self.final_NN = nn.Sequential(*layers).to(self.device)
        self.output_norm = nn.LayerNorm(n_nodes).to(self.device)

    def forward(self, X_task_data, recon_X_obs, recon_X_intv):
        # Reconstruct standard features
        residuals_obs = X_task_data - recon_X_obs
        residuals_intv = X_task_data - recon_X_intv
        combined = torch.cat([
            X_task_data, recon_X_obs, residuals_obs, residuals_obs**2,
            recon_X_intv, residuals_intv, residuals_intv**2,
            X_task_data.mean(dim=0, keepdim=True).expand_as(X_task_data),
            X_task_data.std(dim=0, keepdim=True).expand_as(X_task_data),
        ], dim=1)
        
        # Naive Pooling: Mean of features
        pooled = combined.mean(dim=0, keepdim=True) 
        return self.output_norm(self.final_NN(pooled)).flatten()

class GumbelZetaNN_2B_SingleBranch(nn.Module):
    """Ablation 2B: Use only z_ME or z_EM."""
    def __init__(self, n_nodes, n_hidden_layers=2, h_units_to_node_ratio=2, branch="ME", device_val="cpu", **kwargs):
        super().__init__()
        self.device, self.branch = torch.device(device_val), branch
        h_units_size = int(n_nodes * h_units_to_node_ratio)
        input_dim = 9 * n_nodes

        # Outer FNN (Same as base)
        outer_layers = [nn.Linear(input_dim, h_units_size), nn.ReLU()]
        for _ in range(n_hidden_layers):
            outer_layers.extend([nn.Linear(h_units_size, h_units_size), nn.ReLU()])
        outer_layers.append(nn.Linear(h_units_size, n_nodes))
        self.outer_FNN = nn.Sequential(*outer_layers).to(self.device)

        # Final NN (Input dim is n_nodes instead of 2*n_nodes)
        final_layers = [nn.Linear(n_nodes, h_units_size), nn.ReLU()]
        for _ in range(n_hidden_layers):
            final_layers.extend([nn.Linear(h_units_size, h_units_size), nn.ReLU()])
        final_layers.append(nn.Linear(h_units_size, n_nodes))
        self.final_NN = nn.Sequential(*final_layers).to(self.device)
        self.output_norm = nn.LayerNorm(n_nodes).to(self.device)

    def forward(self, X_task_data, recon_X_obs, recon_X_intv):
        residuals_obs = X_task_data - recon_X_obs
        residuals_intv = X_task_data - recon_X_intv
        combined = torch.cat([
            X_task_data, recon_X_obs, residuals_obs, residuals_obs**2,
            recon_X_intv, residuals_intv, residuals_intv**2,
            X_task_data.mean(dim=0, keepdim=True).expand_as(X_task_data),
            X_task_data.std(dim=0, keepdim=True).expand_as(X_task_data),
        ], dim=1)

        if self.branch == "ME": # Mean of Embeddings
            final_input = self.outer_FNN(combined).mean(dim=0, keepdim=True)
        else: # EM: Embedding of Means
            final_input = self.outer_FNN(combined.mean(dim=0, keepdim=True))
            
        return self.output_norm(self.final_NN(final_input)).flatten()

class GumbelZetaNN_2C_Flattened(nn.Module):
    """Ablation 2C: Flatten entire feature matrix. Not permutation invariant."""
    def __init__(self, n_nodes, support_size=10, n_hidden_layers=2, h_units_to_node_ratio=2, device_val="cpu", **kwargs):
        super().__init__()
        self.device = torch.device(device_val)
        h_units_size = int(n_nodes * h_units_to_node_ratio)
        # Input dim = Support_Size * 9_Features * N_Nodes
        input_dim = support_size * 9 * n_nodes 

        layers = [nn.Linear(input_dim, h_units_size), nn.ReLU()]
        for _ in range(n_hidden_layers):
            layers.extend([nn.Linear(h_units_size, h_units_size), nn.ReLU()])
        layers.append(nn.Linear(h_units_size, n_nodes))
        self.final_NN = nn.Sequential(*layers).to(self.device)
        self.output_norm = nn.LayerNorm(n_nodes).to(self.device)

    def forward(self, X_task_data, recon_X_obs, recon_X_intv):
        residuals_obs = X_task_data - recon_X_obs
        residuals_intv = X_task_data - recon_X_intv
        combined = torch.cat([
            X_task_data, recon_X_obs, residuals_obs, residuals_obs**2,
            recon_X_intv, residuals_intv, residuals_intv**2,
            X_task_data.mean(dim=0, keepdim=True).expand_as(X_task_data),
            X_task_data.std(dim=0, keepdim=True).expand_as(X_task_data),
        ], dim=1)
        
        # Flatten: (Support, Features) -> (1, Support*Features)
        flat = combined.reshape(1, -1)
        return self.output_norm(self.final_NN(flat)).flatten()


class MetaCaDI_Ablation(MetaCausalDAG):
    """
    Wrapper class that initializes the standard MetaCausalDAG but swaps
    the intervention predictor (zeta_g) with the ablated version.
    """
    def __init__(self, ablation_type, support_size=10, **kwargs):
        # Initialize standard model
        super().__init__(**kwargs)
        
        # Args for submodules
        nn_args = {
            "n_nodes": self.n_nodes,
            "n_hidden_layers": kwargs.get('zeta_n_hidden_layers', 2),
            "h_units_to_node_ratio": kwargs.get('zeta_h_units_to_node_ratio', 2),
            "device_val": self.device,
            "support_size": support_size # Only needed for 2C
        }

        # Swap ZetaG
        if ablation_type == '1A':
            self.zeta_g = GumbelZetaNN_1A_RawOnly(**nn_args)
        elif ablation_type == '1B':
            self.zeta_g = GumbelZetaNN_1B_NoResiduals(**nn_args)
        elif ablation_type == '1C':
            self.zeta_g = GumbelZetaNN_1C_NoStats(**nn_args)
        elif ablation_type == '2A':
            self.zeta_g = GumbelZetaNN_2A_NaiveMean(**nn_args)
        elif ablation_type == '2Bi':
            self.zeta_g = GumbelZetaNN_2B_SingleBranch(branch="ME", **nn_args)
        elif ablation_type == '2Bii':
            self.zeta_g = GumbelZetaNN_2B_SingleBranch(branch="EM", **nn_args)
        elif ablation_type == '2C':
            self.zeta_g = GumbelZetaNN_2C_Flattened(**nn_args)
        else:
            raise ValueError(f"Unknown ablation type: {ablation_type}")