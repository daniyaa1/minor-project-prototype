"""Token-Tier Anomaly Scoring via Spatial Patch Isolation Forest (S_token)."""

import os
import pickle
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.ensemble import IsolationForest

EULER_MASCHERONI = 0.5772156649


def c_factor(k: int) -> float:
    """Average path length normalization factor c(K) for BST with K nodes."""
    if k <= 1:
        return 1.0
    return 2.0 * (np.log(k - 1) + EULER_MASCHERONI) - (2.0 * (k - 1) / k)


class SpatialPatchIsolationForest:
    """Ensemble of Isolation Trees over spatial grid patch tokens (K = 7x7 = 49 tokens).
    
    Extracts spatial feature tokens t_k in R^1024 from DenseNet121 features.norm5.
    Computes anomaly score:
        S_token(X) = max_{k in {1, ..., K}} ( 2^{ - E[h(t_k)] / c(K) } )
    """
    def __init__(self, n_estimators: int = 100, max_samples: int = 256, random_state: int = 42):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.random_state = random_state
        self.model = IsolationForest(
            n_estimators=n_estimators,
            max_samples=max_samples,
            contamination=0.01,
            random_state=random_state,
            n_jobs=-1
        )
        self.is_fitted = False

    @staticmethod
    def extract_spatial_tokens(model: nn.Module, x_norm: torch.Tensor) -> torch.Tensor:
        """Extracts spatial patch tokens t_k from DenseNet121 (B, K=49, d=1024)."""
        if hasattr(model, 'forward_features'):
            feat_map = model.forward_features(x_norm) # (B, 1024, 7, 7)
        elif hasattr(model, 'features'):
            feat_map = model.features(x_norm)
            feat_map = nn.functional.relu(feat_map, inplace=True)
        else:
            raise AttributeError("Model does not expose feature extractor methods.")
            
        b, c, h, w = feat_map.shape
        # Permute to (B, H*W, C) -> (B, 49, 1024)
        tokens = feat_map.view(b, c, h * w).permute(0, 2, 1).contiguous()
        return tokens

    def fit(self, model: nn.Module, train_loader: DataLoader, device: torch.device, max_samples_pool: int = 10000):
        """Fits isolation forest on spatial patch tokens extracted from clean train scans."""
        model.eval()
        collected_tokens = []
        
        with torch.no_grad():
            for batch in train_loader:
                norm_imgs = batch[1].to(device)
                tokens = self.extract_spatial_tokens(model, norm_imgs).cpu().numpy() # (B, 49, 1024)
                # Reshape to (B * 49, 1024)
                flat_tokens = tokens.reshape(-1, tokens.shape[-1])
                collected_tokens.append(flat_tokens)
                if sum(len(x) for x in collected_tokens) >= max_samples_pool:
                    break
                    
        all_train_tokens = np.concatenate(collected_tokens, axis=0)
        if len(all_train_tokens) > max_samples_pool:
            np.random.seed(self.random_state)
            indices = np.random.choice(len(all_train_tokens), max_samples_pool, replace=False)
            all_train_tokens = all_train_tokens[indices]
            
        self.model.fit(all_train_tokens)
        self.is_fitted = True

    def compute_anomaly_score(self, model: nn.Module, x_norm: torch.Tensor, device: torch.device) -> torch.Tensor:
        """Computes S_token(X) as the maximum token isolation anomaly score across spatial tokens."""
        if not self.is_fitted:
            raise RuntimeError("SpatialPatchIsolationForest must be fitted before computing anomaly scores.")
            
        with torch.no_grad():
            tokens = self.extract_spatial_tokens(model, x_norm).cpu().numpy() # (B, 49, 1024)
            b, k, d = tokens.shape
            
            flat_tokens = tokens.reshape(-1, d)
            # sklearn score_samples returns opposite of anomaly score: -2^{-E(h)/c}
            scores_raw = -self.model.score_samples(flat_tokens) # in [0, 1] range approximately
            scores_per_img = scores_raw.reshape(b, k)
            
            # Max score across all spatial tokens for each image
            max_scores = np.max(scores_per_img, axis=1)
            
        return torch.tensor(max_scores, dtype=torch.float32, device=device)

    def save(self, save_path: str):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'wb') as f:
            pickle.dump({
                "model": self.model,
                "is_fitted": self.is_fitted,
                "n_estimators": self.n_estimators,
                "max_samples": self.max_samples
            }, f)

    def load(self, load_path: str):
        with open(load_path, 'rb') as f:
            state = pickle.load(f)
        self.model = state["model"]
        self.is_fitted = state["is_fitted"]
        self.n_estimators = state["n_estimators"]
        self.max_samples = state["max_samples"]
