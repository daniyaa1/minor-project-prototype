"""Feature-Tier Anomaly Scoring via Class-Conditioned Mahalanobis Distance (S_feature)."""

import os
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

try:
    from sklearn.covariance import LedoitWolf
    HAS_SKLEARN_LW = True
except ImportError:
    HAS_SKLEARN_LW = False


class FeatureMahalanobisDetector:
    """Class-conditioned Mahalanobis distance detector on penultimate features.
    
    Given penultimate representation z in R^d:
        S_feature(X) = min_c sqrt( (z - mu_c)^T * Sigma_{LW}^{-1} * (z - mu_c) )
        
    Uses Ledoit-Wolf shrinkage estimator for optimal, numerically well-conditioned
    covariance estimation without unstable direct matrix inversion.
    """
    def __init__(self, num_classes: int = 4, feature_dim: int = 1024, reg_lambda: float = 1e-4):
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        self.reg_lambda = reg_lambda
        
        self.class_means: Optional[torch.Tensor] = None      # (num_classes, feature_dim)
        self.precision_matrix: Optional[torch.Tensor] = None # (feature_dim, feature_dim)
        self.shrinkage_factor: float = 0.0
        self.is_fitted = False

    @staticmethod
    def extract_features(model: nn.Module, x_norm: torch.Tensor) -> torch.Tensor:
        """Extracts penultimate pooled feature vector z in R^1024 from DenseNet121."""
        if hasattr(model, 'forward_features'):
            feat_map = model.forward_features(x_norm) # (B, 1024, 7, 7)
        elif hasattr(model, 'features'):
            feat_map = model.features(x_norm)
            feat_map = nn.functional.relu(feat_map, inplace=True)
        else:
            raise AttributeError("Model does not expose feature extractor methods.")
            
        pooled = nn.functional.adaptive_avg_pool2d(feat_map, (1, 1))
        z = torch.flatten(pooled, 1) # (B, 1024)
        return z

    def fit(self, model: nn.Module, train_loader: DataLoader, device: torch.device):
        """Fits class-conditional empirical means and Ledoit-Wolf shrunk tied covariance matrix on clean train data."""
        model.eval()
        class_features: Dict[int, List[torch.Tensor]] = {c: [] for c in range(self.num_classes)}
        
        with torch.no_grad():
            for batch in train_loader:
                norm_imgs = batch[1].to(device)
                labels = batch[2]
                z = self.extract_features(model, norm_imgs).cpu()
                for i in range(len(labels)):
                    c = int(labels[i].item())
                    class_features[c].append(z[i])
                    
        # Compute class-conditional means mu_c
        means = []
        for c in range(self.num_classes):
            c_feats = torch.stack(class_features[c], dim=0) # (N_c, d)
            mu_c = torch.mean(c_feats, dim=0)
            means.append(mu_c)
        self.class_means = torch.stack(means, dim=0) # (num_classes, d)
        
        # Center features by their respective class means to estimate pooled covariance
        centered_list = []
        for c in range(self.num_classes):
            c_feats = torch.stack(class_features[c], dim=0)
            diff = c_feats - self.class_means[c].unsqueeze(0)
            centered_list.append(diff)
            
        all_centered = torch.cat(centered_list, dim=0).numpy() # (N, d)
        
        if HAS_SKLEARN_LW:
            # Fit Ledoit-Wolf estimator from scikit-learn
            lw = LedoitWolf(assume_centered=True, store_precision=True)
            lw.fit(all_centered)
            self.precision_matrix = torch.from_numpy(lw.precision_).float()
            self.shrinkage_factor = float(lw.shrinkage_)
        else:
            # Analytic Ledoit-Wolf shrinkage computation
            N, p = all_centered.shape
            sample_cov = (all_centered.T @ all_centered) / N
            mu_target = np.trace(sample_cov) / p
            delta = sample_cov - mu_target * np.eye(p)
            gamma = np.linalg.norm(delta, 'fro') ** 2
            
            # Estimate sum of asymptotic variances
            X2 = all_centered ** 2
            phi = np.sum((X2.T @ X2) / N - sample_cov ** 2)
            shrinkage = max(0.0, min(1.0, phi / (gamma * N))) if gamma > 0 else 0.0
            self.shrinkage_factor = float(shrinkage)
            
            shrunk_cov = (1.0 - shrinkage) * sample_cov + (shrinkage * mu_target + self.reg_lambda) * np.eye(p)
            
            # Stable pseudo-inverse to prevent numerical singularity
            shrunk_cov_t = torch.from_numpy(shrunk_cov).float()
            self.precision_matrix = torch.linalg.pinv(shrunk_cov_t)
            
        self.is_fitted = True

    def compute_anomaly_score(self, model: nn.Module, x_norm: torch.Tensor, device: torch.device) -> torch.Tensor:
        """Computes feature anomaly score S_feature(X) = min_c Mahalanobis(z, mu_c)."""
        if not self.is_fitted:
            raise RuntimeError("Mahalanobis detector must be fitted on clean train data before computing scores.")
            
        means = self.class_means.to(device)
        prec = self.precision_matrix.to(device)
        
        with torch.no_grad():
            z = self.extract_features(model, x_norm) # (B, d)
            batch_size = z.size(0)
            
            min_dists = []
            for b in range(batch_size):
                z_b = z[b].unsqueeze(0) # (1, d)
                diffs = z_b - means     # (num_classes, d)
                
                # Mahalanobis distance: sqrt((z - mu)^T * Precision * (z - mu))
                term = torch.mm(diffs, prec)
                dists_sq = torch.sum(term * diffs, dim=1) # (num_classes,)
                dists = torch.sqrt(torch.clamp(dists_sq, min=0.0))
                min_dist = torch.min(dists)
                min_dists.append(min_dist)
                
            s_feature = torch.stack(min_dists, dim=0)
        return s_feature

    def save(self, save_path: str):
        """Saves fitted parameters to disk."""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save({
            "class_means": self.class_means,
            "precision_matrix": self.precision_matrix,
            "num_classes": self.num_classes,
            "feature_dim": self.feature_dim,
            "reg_lambda": self.reg_lambda,
            "shrinkage_factor": self.shrinkage_factor,
            "is_fitted": self.is_fitted
        }, save_path)

    def load(self, load_path: str):
        """Loads fitted parameters from disk."""
        state = torch.load(load_path, map_location='cpu')
        self.class_means = state["class_means"]
        self.precision_matrix = state["precision_matrix"]
        self.num_classes = state["num_classes"]
        self.feature_dim = state["feature_dim"]
        self.reg_lambda = state["reg_lambda"]
        self.shrinkage_factor = state.get("shrinkage_factor", 0.0)
        self.is_fitted = state["is_fitted"]
