"""Cognitive Verification via Injected Monte Carlo (MC) Dropout Epistemic Uncertainty (sigma^2_MC)."""

from typing import Dict, Tuple, Any, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class MCDropoutDenseNet(nn.Module):
    """Wraps DenseNet121 with an injected inference-time dropout layer (p=0.20).
    
    Because the original DenseNet121 checkpoint was trained with drop_rate=0.0,
    an explicit stochastic dropout layer is placed immediately before the linear
    classifier head to allow epistemic uncertainty estimation across T passes.
    """
    def __init__(self, base_model: nn.Module, dropout_p: float = 0.20):
        super().__init__()
        self.base_model = base_model
        self.dropout_p = dropout_p
        self.dropout = nn.Dropout(p=dropout_p)
        
        # Ensure base weights remain frozen
        for p in self.base_model.parameters():
            p.requires_grad = False

    def forward_stochastic(self, x_norm: torch.Tensor) -> torch.Tensor:
        """Executes a single forward pass with active dropout while BatchNorm remains in eval mode."""
        self.base_model.eval()
        self.dropout.train() # Active dropout during inference
        
        if hasattr(self.base_model, 'forward_features'):
            feat_map = self.base_model.forward_features(x_norm)
        else:
            feat_map = self.base_model.features(x_norm)
            feat_map = F.relu(feat_map, inplace=True)
            
        pooled = F.adaptive_avg_pool2d(feat_map, (1, 1))
        z = torch.flatten(pooled, 1)
        z_drop = self.dropout(z)
        
        if hasattr(self.base_model, 'get_classifier'):
            logits = self.base_model.get_classifier()(z_drop)
        elif hasattr(self.base_model, 'classifier'):
            logits = self.base_model.classifier(z_drop)
        else:
            raise AttributeError("Unable to locate model classification layer.")
            
        probs = F.softmax(logits, dim=1)
        return probs

    def estimate_uncertainty(self, x_norm: torch.Tensor, num_passes: int = 15) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Runs T stochastic forward passes.
        
        Returns:
            mean_probs: Mean predictive probability bar{p}(y|X), shape (B, C)
            variance: Predictive variance sigma^2_MC(X), shape (B,)
            entropy: Predictive entropy H(bar{p}), shape (B,)
        """
        stochastic_probs = []
        for _ in range(num_passes):
            p = self.forward_stochastic(x_norm)
            stochastic_probs.append(p)
            
        # Shape: (T, B, C)
        stacked = torch.stack(stochastic_probs, dim=0)
        mean_probs = torch.mean(stacked, dim=0) # (B, C)
        
        # Total variance across all classes: sigma^2 = (1/T) * sum_t || p^(t) - bar{p} ||^2
        diffs = stacked - mean_probs.unsqueeze(0) # (T, B, C)
        var_per_class = torch.mean(diffs ** 2, dim=0) # (B, C)
        total_variance = torch.sum(var_per_class, dim=1) # (B,)
        
        # Predictive entropy: H(p) = - sum_c p_c * log(p_c + 1e-12)
        eps = 1e-12
        entropy = -torch.sum(mean_probs * torch.log(mean_probs + eps), dim=1) # (B,)
        
        return mean_probs, total_variance, entropy
