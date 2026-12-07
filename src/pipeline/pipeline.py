"""Integrated Agentic OODA Defense Pipeline Orchestrator."""

import time
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

try:
    from src.observe.dae import MRIDenoisingAutoencoder
    from src.observe.mahalanobis import FeatureMahalanobisDetector
    from src.observe.patch_isolation_forest import SpatialPatchIsolationForest
    from src.orient.mc_dropout import MCDropoutDenseNet
    from src.decide.xgboost_risk import XGBoostRiskClassifier
    from src.act.mitigation import DynamicMitigationActuator, wavelet_denoise_tensor
except ImportError:
    from ..observe.dae import MRIDenoisingAutoencoder
    from ..observe.mahalanobis import FeatureMahalanobisDetector
    from ..observe.patch_isolation_forest import SpatialPatchIsolationForest
    from ..orient.mc_dropout import MCDropoutDenseNet
    from ..decide.xgboost_risk import XGBoostRiskClassifier
    from ..act.mitigation import DynamicMitigationActuator, wavelet_denoise_tensor


class IntegratedOODADefense:
    """Closed-loop Agentic OODA Defense System for Medical Vision."""
    def __init__(
        self,
        base_model: nn.Module,
        dae_model: MRIDenoisingAutoencoder,
        mahalanobis_detector: FeatureMahalanobisDetector,
        token_forest: SpatialPatchIsolationForest,
        risk_classifier: XGBoostRiskClassifier,
        normalize_fn,
        classes: List[str],
        dropout_p: float = 0.20,
        device: torch.device = torch.device('cpu')
    ):
        self.base_model = base_model.to(device)
        self.dae_model = dae_model.to(device)
        self.mahalanobis_detector = mahalanobis_detector
        self.token_forest = token_forest
        self.risk_classifier = risk_classifier
        self.normalize_fn = normalize_fn
        self.classes = classes
        self.device = device
        
        self.mc_wrapper = MCDropoutDenseNet(base_model, dropout_p=dropout_p).to(device)
        self.actuator = DynamicMitigationActuator(base_model, normalize_fn, classes)

    def process_batch(self, x_pixel: torch.Tensor) -> Dict[str, Any]:
        """Executes full Observe-Orient-Decide-Act loop on a batch of MRI images in [0, 1]."""
        x_pixel = x_pixel.to(self.device)
        b = x_pixel.size(0)
        t0 = time.time()
        
        x_norm = self.normalize_fn(x_pixel, self.device)

        # 1. OBSERVE STAGE: Multi-Tier Anomaly Scoring
        s_pixel = self.dae_model.compute_anomaly_score(x_pixel)
        s_feature = self.mahalanobis_detector.compute_anomaly_score(self.base_model, x_norm, self.device)
        s_token = self.token_forest.compute_anomaly_score(self.base_model, x_norm, self.device)

        # 2. ORIENT STAGE: Cognitive Verification via Epistemic Uncertainty
        mean_probs, sigma2_mc, entropy = self.mc_wrapper.estimate_uncertainty(x_norm, num_passes=10)

        # 3. DECIDE STAGE: Policy Gating Vector & Meta-Classification
        R_matrix = XGBoostRiskClassifier.assemble_risk_vector(s_pixel, s_feature, s_token, sigma2_mc)
        predicted_tiers, tier_probs = self.risk_classifier.predict_risk_tier(R_matrix)

        # 4. ACT STAGE: Dynamic Mitigation & Routing
        batch_decisions = []
        final_preds = []
        is_quarantined = []
        is_mitigated = []

        for i in range(b):
            tier = int(predicted_tiers[i])
            img_single = x_pixel[i].unsqueeze(0)
            meta = {
                "S_pixel": float(s_pixel[i].item()),
                "S_feature": float(s_feature[i].item()),
                "S_token": float(s_token[i].item()),
                "sigma2_MC": float(sigma2_mc[i].item()),
                "tier_probs": tier_probs[i].tolist()
            }
            action_res = self.actuator.execute_policy(tier, img_single, self.device, meta)
            batch_decisions.append(action_res)
            final_preds.append(action_res["pred_index"])
            is_quarantined.append(action_res["quarantined"])
            is_mitigated.append(action_res["mitigated"])

        elapsed = time.time() - t0
        return {
            "risk_vector": R_matrix,
            "predicted_tiers": predicted_tiers,
            "tier_probs": tier_probs,
            "final_preds": np.array(final_preds),
            "is_quarantined": np.array(is_quarantined),
            "is_mitigated": np.array(is_mitigated),
            "decisions": batch_decisions,
            "elapsed_seconds": elapsed,
            "latency_ms_per_image": (elapsed / max(b, 1)) * 1000.0
        }
