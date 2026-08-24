import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, grad
import warnings
import time

from probabilistic_dag_model.probabilistic_dag import ProbabilisticDAG
from utils import hsic, average_pairwise_hsic

# NOTE: In this MAML version, both ObservationalNN and InterventionalNN
# are defined as end-to-end predictors, as the MAML update requires
# a direct output to calculate the inner loop loss.

class ObservationalNN(nn.Module):
    def __init__(self, n_nodes, n_hidden_layers=2, h_units_to_node_ratio=2, device_val="cpu"):
        super().__init__()
        self.device = torch.device(device_val)
        h_units_size = int(n_nodes * h_units_to_node_ratio)
        layers = [nn.Linear(n_nodes, h_units_size), nn.ReLU()]
        for _ in range(n_hidden_layers):
            layers.extend([nn.Linear(h_units_size, h_units_size), nn.ReLU()])
        layers.append(nn.Linear(h_units_size, 1))
        self.network = nn.Sequential(*layers).to(self.device)
    def forward(self, X): return self.network(X.to(self.device)).flatten()


class InterventionalNN(nn.Module):
    def __init__(self, n_nodes, n_hidden_layers=2, h_units_to_node_ratio=2, device_val="cpu"):
        super().__init__()
        self.device = torch.device(device_val)
        h_units_size = int(n_nodes * h_units_to_node_ratio)
        layers = [nn.Linear(n_nodes, h_units_size), nn.ReLU()]
        for _ in range(n_hidden_layers):
            layers.extend([nn.Linear(h_units_size, h_units_size), nn.ReLU()])
        layers.append(nn.Linear(h_units_size, 1))
        self.network = nn.Sequential(*layers).to(self.device)
    def forward(self, X): return self.network(X.to(self.device)).flatten()


class GumbelZetaNN(nn.Module):
    def __init__(self, n_nodes, n_hidden_layers=2, h_units_to_node_ratio=2, device_val="cpu"):
        super().__init__()
        self.device, self.n_nodes = torch.device(device_val), n_nodes
        h_units_size = int(n_nodes * h_units_to_node_ratio)
        input_dim = 9 * self.n_nodes
        outer_fnn_layers = [nn.Linear(input_dim, h_units_size), nn.ReLU()]
        for _ in range(n_hidden_layers):
            outer_fnn_layers.extend([nn.Linear(h_units_size, h_units_size), nn.ReLU()])
        outer_fnn_layers.append(nn.Linear(h_units_size, n_nodes))
        self.outer_FNN = nn.Sequential(*outer_fnn_layers).to(self.device)
        final_nn_layers = [nn.Linear(2 * n_nodes, h_units_size), nn.ReLU()]
        for _ in range(n_hidden_layers):
            final_nn_layers.extend([nn.Linear(h_units_size, h_units_size), nn.ReLU()])
        final_nn_layers.append(nn.Linear(h_units_size, n_nodes))
        self.final_NN = nn.Sequential(*final_nn_layers).to(self.device)
        self.output_norm = nn.LayerNorm(n_nodes).to(self.device)

    def forward(self, X_task_data, recon_X_obs_tensor, recon_X_intv_tensor):
        residuals_obs = X_task_data - recon_X_obs_tensor
        residuals_intv = X_task_data - recon_X_intv_tensor
        combined = torch.cat(
            [
                X_task_data, recon_X_obs_tensor, residuals_obs, residuals_obs**2,
                recon_X_intv_tensor, residuals_intv, residuals_intv**2,
                X_task_data.mean(dim=0, keepdim=True).expand_as(X_task_data),
                X_task_data.std(dim=0, keepdim=True).expand_as(X_task_data)
            ], dim=1)
        nn_mean_logits = self.outer_FNN(combined).mean(dim=0, keepdim=True)
        mean_nn_logits = self.outer_FNN(combined.mean(dim=0, keepdim=True))
        final_input = torch.cat([nn_mean_logits, mean_nn_logits], dim=1)
        intervention_logits = self.final_NN(final_input)
        norm_output = self.output_norm(intervention_logits)
        return norm_output.flatten()


class MetaCausalDAG(nn.Module):
    def __init__(
        self,
        n_nodes,
        n_hidden_layers=2,
        h_units_to_node_ratio=2,
        zeta_n_hidden_layers=2,
        zeta_h_units_to_node_ratio=2,
        prior_p=0.001,
        elbo_regr=0.01,
        device="cuda",
        order_type="topk",
        gumbel_temperature=1.0,
        lambda_independence=0.0,
        lambda_sparsity=0.0,
        gumbel_temperature_interv=1.0,
        inner_lr_obs=0.01,
        num_inner_steps_obs=1,
        inner_lr_intv=0.01,
        num_inner_steps_intv=1,
    ):
        super().__init__()
        self.device, self.n_nodes, self.prior_p = torch.device(device), n_nodes, prior_p
        self.elbo_regr = elbo_regr
        self.lambda_independence = lambda_independence
        self.lambda_sparsity = lambda_sparsity
        self.gumbel_temperature_interv = gumbel_temperature_interv
        self.gumbel_softmax_hard_interv = True
        self.inner_lr_obs = inner_lr_obs
        self.num_inner_steps_obs = num_inner_steps_obs
        self.inner_lr_intv = inner_lr_intv
        self.num_inner_steps_intv = num_inner_steps_intv

        self.prob_dag = ProbabilisticDAG(n_nodes, order_type=order_type, temperature=gumbel_temperature).to(self.device)
        self.observational_NNs = nn.ModuleList(
            [ObservationalNN(n_nodes, n_hidden_layers, h_units_to_node_ratio, device) for _ in range(n_nodes)])
        self.interventional_NNs = nn.ModuleList(
            [InterventionalNN(n_nodes, n_hidden_layers, h_units_to_node_ratio, device) for _ in range(n_nodes)])
        self.zeta_g = GumbelZetaNN(n_nodes, zeta_n_hidden_layers, zeta_h_units_to_node_ratio, device)

    def _inner_loss(self, params, model_list, A, D_support):
        total_inner_loss = 0
        for i in range(self.n_nodes):
            masked_support = D_support * A[:, i].unsqueeze(0)
            y_pred = functional_call(model_list[i], params[i], (masked_support,))
            total_inner_loss += F.mse_loss(y_pred, D_support[:, i])
        return total_inner_loss

    def _get_adapted_params(self, model_list, A, D_support, inner_lr, num_steps):
        params = tuple(dict(nn.named_parameters()) for nn in model_list)
        for _ in range(num_steps):
            grads = grad(self._inner_loss)(params, model_list, A, D_support)
            params = tuple(
                {k: p - inner_lr * grads_nn[k] for k, p in params_nn.items()}
                for params_nn, grads_nn in zip(params, grads))
        return params

    def set_gumbel_temperature(self, new_temp):
        self.prob_dag.temperature = new_temp

    def forward(self, D_support, D_query):
        D_support, D_query = D_support.to(self.device), D_query.to(self.device)
        A = self.prob_dag.sample()

        # Observational path: MAML update
        adapted_obs_params = self._get_adapted_params(
            self.observational_NNs, A, D_support, self.inner_lr_obs, self.num_inner_steps_obs)
        recon_X_obs_list = [functional_call(self.observational_NNs[i], adapted_obs_params[i], (D_support * A[:, i].unsqueeze(0),)) for i in range(self.n_nodes)]
        recon_X_obs_tensor = torch.stack(recon_X_obs_list, dim=1)

        # Interventional path: MAML update
        adapted_intv_params = self._get_adapted_params(
            self.interventional_NNs, A, D_support, self.inner_lr_intv, self.num_inner_steps_intv)
        recon_X_intv_list = [functional_call(self.interventional_NNs[i], adapted_intv_params[i], (D_support * A[:, i].unsqueeze(0),)) for i in range(self.n_nodes)]
        recon_X_intv_tensor = torch.stack(recon_X_intv_list, dim=1)
        
        interv_logits = self.zeta_g(D_support, recon_X_obs_tensor, recon_X_intv_tensor)
        interv_probs = torch.sigmoid(interv_logits)
        if self.training:
            binary_logits = torch.stack([torch.zeros_like(interv_logits), interv_logits], dim=-1)
            gumbel_samples = F.gumbel_softmax(logits=binary_logits, tau=self.gumbel_temperature_interv, hard=self.gumbel_softmax_hard_interv, dim=-1)
            interventions_adapted = gumbel_samples[:, 1]
        else:
            interventions_adapted = (interv_probs > 0.5).float()
        
        X_pred_nodes = []
        for i in range(self.n_nodes):
            masked_D_query = D_query * A[:, i].unsqueeze(0)
            obs_pred = functional_call(self.observational_NNs[i], adapted_obs_params[i], (masked_D_query,))
            interv_pred = functional_call(self.interventional_NNs[i], adapted_intv_params[i], (masked_D_query,))
            final_pred = (1 - interventions_adapted[i]) * obs_pred + interventions_adapted[i] * interv_pred
            X_pred_nodes.append(final_pred)
            
        return torch.stack(X_pred_nodes, dim=1), interv_probs

    def ELBO_loss(self, X_pred, X_true, interv_probs=None):
        X_true = X_true.to(self.device)
        recon_loss = F.mse_loss(X_pred, X_true)
        probs = torch.sigmoid(self.prob_dag.edge_log_params)
        mask = 1 - torch.eye(self.n_nodes, device=probs.device)
        clamped_probs = torch.clamp(probs * mask, 1e-12, 1.0 - 1e-12)
        clamped_prior = torch.clamp(torch.tensor(self.prior_p, device=probs.device), 1e-12, 1.0 - 1e-12)
        kl_div = clamped_probs * (clamped_probs.log() - clamped_prior.log()) + (1 - clamped_probs) * ((1 - clamped_probs).log() - (1 - clamped_prior).log())
        kl_loss = kl_div.sum() / mask.sum()
        total_loss = recon_loss + self.elbo_regr * kl_loss

        residuals = X_true - X_pred
        if self.lambda_independence > 0 and residuals.shape[1] > 1:
            avg_hsic = average_pairwise_hsic(residuals)
            total_loss += self.lambda_independence * avg_hsic
        
        if self.lambda_sparsity > 0 and interv_probs is not None:
            total_loss += self.lambda_sparsity * torch.mean(interv_probs)

        return total_loss

    def predict_intervention_targets(self, D_support, n_samples=10):
        """
        Predicts intervention targets by averaging over multiple graph samples.
        Now also returns the total adaptation time.
        """
        self.eval()
        D_support = D_support.to(self.device)
        all_interv_probs = []
        total_adaptation_time = 0.0
        for _ in range(n_samples):
            with torch.no_grad():
                A = self.prob_dag.sample()
                
                # --- Measure adaptation time ---
                start_adapt_time = time.time()
                adapted_obs_params = self._get_adapted_params(
                    self.observational_NNs, A, D_support, self.inner_lr_obs, self.num_inner_steps_obs)
                
                adapted_intv_params = self._get_adapted_params(
                    self.interventional_NNs, A, D_support, self.inner_lr_intv, self.num_inner_steps_intv)
                end_adapt_time = time.time()
                total_adaptation_time += (end_adapt_time - start_adapt_time)
                # --- End of measurement ---

                recon_X_obs_list = [functional_call(self.observational_NNs[i], adapted_obs_params[i], (D_support * A[:, i].unsqueeze(0),)) for i in range(self.n_nodes)]
                recon_X_obs_tensor = torch.stack(recon_X_obs_list, dim=1)

                recon_X_intv_list = [functional_call(self.interventional_NNs[i], adapted_intv_params[i], (D_support * A[:, i].unsqueeze(0),)) for i in range(self.n_nodes)]
                recon_X_intv_tensor = torch.stack(recon_X_intv_list, dim=1)

                interv_logits = self.zeta_g(D_support, recon_X_obs_tensor, recon_X_intv_tensor)
                interv_probs = torch.sigmoid(interv_logits)
                all_interv_probs.append(interv_probs)
        
        avg_interv_probs = torch.stack(all_interv_probs).mean(dim=0)
        return avg_interv_probs, total_adaptation_time

    def get_learned_graph(self, threshold=0.5):
        return self.prob_dag.get_threshold_mask(threshold).cpu().detach().numpy().astype(int)
