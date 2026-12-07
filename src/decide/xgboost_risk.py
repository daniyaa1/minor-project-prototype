"""Decide Stage: Unified Policy Gating Risk Vector and Meta-Classifier with Grouped Partitioning."""

import os
import pickle
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd
import torch

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    from sklearn.ensemble import GradientBoostingClassifier

from sklearn.model_selection import GroupShuffleSplit, GroupKFold


class XGBoostRiskClassifier:
    """Classifies sample into Operational Risk Tiers based on Risk Vector R in R^4.
    
    Risk Vector:
        R(X) = [ S_pixel(X), S_feature(X), S_token(X), sigma^2_MC(X) ]^T
        
    Operational Policies:
        Class 0 (Low Risk):    Direct pass-through to diagnostic output (unperturbed/clean)
        Class 1 (Medium Risk): Dynamic Wavelet Denoising Filter & Re-classification
        Class 2 (High Risk):   System Quarantine & Human-in-the-Loop (HITL) Escalation
        
    Data Leakage Protection:
        Guarantees that clean, FGSM, and PGD transformed versions of the same original image
        are partitioned strictly together using image-level grouping identifiers.
    """
    FEATURE_NAMES = ["S_pixel", "S_feature", "S_token", "sigma2_MC"]

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        if HAS_XGBOOST:
            self.model = xgb.XGBClassifier(
                n_estimators=100,
                max_depth=4,
                learning_rate=0.05,
                objective='multi:softprob',
                num_class=3,
                random_state=random_state,
                eval_metric='mlogloss',
                n_jobs=-1
            )
        else:
            self.model = GradientBoostingClassifier(
                n_estimators=100,
                max_depth=4,
                learning_rate=0.05,
                random_state=random_state
            )
        self.is_fitted = False

    @classmethod
    def assemble_risk_vector(
        cls,
        s_pixel: torch.Tensor,
        s_feature: torch.Tensor,
        s_token: torch.Tensor,
        sigma2_mc: torch.Tensor
    ) -> np.ndarray:
        """Concatenates 4 anomaly metrics into feature matrix R in R^(B x 4)."""
        r_pixel = s_pixel.detach().cpu().numpy().reshape(-1, 1)
        r_feature = s_feature.detach().cpu().numpy().reshape(-1, 1)
        r_token = s_token.detach().cpu().numpy().reshape(-1, 1)
        r_mc = sigma2_mc.detach().cpu().numpy().reshape(-1, 1)
        
        r_matrix = np.hstack([r_pixel, r_feature, r_token, r_mc])
        return r_matrix

    def fit(self, X_risk: np.ndarray, y_tier: np.ndarray):
        """Fits meta-classifier on risk vectors."""
        self.model.fit(X_risk, y_tier)
        self.is_fitted = True

    def fit_with_groups(
        self,
        X_risk: np.ndarray,
        y_tier: np.ndarray,
        groups: np.ndarray,
        val_size: float = 0.2
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        """Fits meta-classifier ensuring transformed versions of each original image stay in the same partition."""
        gss = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=self.random_state)
        train_idx, val_idx = next(gss.split(X_risk, y_tier, groups=groups))
        
        X_train, y_train = X_risk[train_idx], y_tier[train_idx]
        X_val, y_val = X_risk[val_idx], y_tier[val_idx]
        
        self.model.fit(X_train, y_train)
        self.is_fitted = True
        
        val_preds = self.model.predict(X_val)
        val_acc = float(np.mean(val_preds == y_val))
        
        metrics = {
            "val_accuracy": val_acc,
            "train_samples": len(train_idx),
            "val_samples": len(val_idx),
            "unique_train_groups": len(np.unique(groups[train_idx])),
            "unique_val_groups": len(np.unique(groups[val_idx]))
        }
        return val_idx, val_preds, metrics

    def predict_risk_tier(self, X_risk: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Predicts risk tier (0, 1, 2) and class probability distributions."""
        if not self.is_fitted:
            raise RuntimeError("Risk classifier must be fitted before inference.")
        preds = self.model.predict(X_risk)
        probs = self.model.predict_proba(X_risk)
        return preds, probs

    def get_feature_importances(self) -> Dict[str, float]:
        """Returns relative feature importance weights of the 4 defense metrics."""
        if not self.is_fitted:
            raise RuntimeError("Classifier not fitted.")
        importances = self.model.feature_importances_
        return {name: float(val) for name, val in zip(self.FEATURE_NAMES, importances)}

    def save(self, save_path: str):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'wb') as f:
            pickle.dump({
                "model": self.model,
                "is_fitted": self.is_fitted,
                "has_xgboost": HAS_XGBOOST
            }, f)

    def load(self, load_path: str):
        with open(load_path, 'rb') as f:
            state = pickle.load(f)
        self.model = state["model"]
        self.is_fitted = state["is_fitted"]
