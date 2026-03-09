# importance_utils.py
import torch

def stochastic_importance_beta(imp_det: torch.Tensor, kappa: float = 20.0, eps: float = 1e-4) -> torch.Tensor:
    mu = (imp_det - 1.0) / 4.0
    mu = mu.clamp(eps, 1.0 - eps)
    a = kappa * mu
    b = kappa * (1.0 - mu)
    dist = torch.distributions.Beta(a, b)
    w = dist.sample()
    return 1.0 + 4.0 * w