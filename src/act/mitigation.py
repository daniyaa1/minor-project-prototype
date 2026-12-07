"""Act Stage: Dynamic Mitigation via 2D Wavelet Denoising and Quarantine Telemetry."""

from typing import Dict, Any, Tuple, Optional
import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import pywt
    HAS_PYWT = True
except ImportError:
    HAS_PYWT = False


def wavelet_denoise_tensor(x_pixel: torch.Tensor, wavelet: str = 'db4', level: int = 2) -> torch.Tensor:
    """Applies 2D Discrete Wavelet Transform (DWT) BayesShrink soft-thresholding to strip perturbations.
    
    x_pixel: torch.Tensor in [0, 1], shape (B, C, H, W)
    Returns: Denoised tensor clamped strictly in [0.0, 1.0]
    """
    device = x_pixel.device
    x_np = x_pixel.detach().cpu().numpy()
    b, c, h, w = x_np.shape
    denoised_np = np.zeros_like(x_np)

    if HAS_PYWT:
        for i in range(b):
            for ch in range(c):
                channel_img = x_np[i, ch]
                # Multi-level 2D decomposition
                coeffs = pywt.wavedec2(channel_img, wavelet=wavelet, level=level)
                
                # Estimate noise standard deviation sigma_n from highest frequency subband (HH1)
                hh1 = coeffs[-1][2]
                sigma_n = np.median(np.abs(hh1)) / 0.6745 + 1e-12
                
                # BayesShrink soft thresholding on detail coefficients
                new_coeffs = [coeffs[0]]
                for details in coeffs[1:]:
                    new_details = []
                    for d_sub in details:
                        var_y = np.var(d_sub)
                        sigma_x = np.sqrt(max(var_y - sigma_n**2, 1e-12))
                        t_bayes = (sigma_n**2) / sigma_x
                        # Soft thresholding
                        d_thresh = pywt.threshold(d_sub, value=t_bayes, mode='soft')
                        new_details.append(d_thresh)
                    new_coeffs.append(tuple(new_details))
                    
                rec = pywt.waverec2(new_coeffs, wavelet=wavelet)
                # Ensure dimensions match
                denoised_np[i, ch] = rec[:h, :w]
    else:
        # High-frequency spatial bilateral/Gaussian adaptive smoothing fallback
        kernel = torch.tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=torch.float32, device=device) / 16.0
        kernel = kernel.view(1, 1, 3, 3).repeat(c, 1, 1, 1)
        denoised = F.conv2d(x_pixel, kernel, padding=1, groups=c)
        return torch.clamp(denoised, 0.0, 1.0)

    denoised_tensor = torch.tensor(denoised_np, dtype=torch.float32, device=device)
    return torch.clamp(denoised_tensor, 0.0, 1.0)


class DynamicMitigationActuator:
    """Executes dynamic mitigation policy determined by the Decide stage."""
    def __init__(self, model: nn.Module, normalize_fn, classes: list):
        self.model = model
        self.normalize_fn = normalize_fn
        self.classes = classes

    def execute_policy(
        self,
        policy_tier: int,
        x_pixel: torch.Tensor,
        device: torch.device,
        sample_metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Executes designated policy for a single sample.
        
        Policy 0 (Low Risk):    Pass-through to research pipeline.
        Policy 1 (Medium Risk): Wavelet Denoising Filter & Secondary Re-classification.
        Policy 2 (High Risk):   System Quarantine & HITL Escalation Telemetry.
        """
        sample_metadata = sample_metadata or {}
        
        if policy_tier == 0:
            # Low Risk: Pass-through
            with torch.no_grad():
                x_norm = self.normalize_fn(x_pixel, device)
                logits = self.model(x_norm)
                probs = F.softmax(logits, dim=1)
                pred_idx = int(probs.argmax(dim=1).item())
                confidence = float(probs[0, pred_idx].item())
                
            return {
                "action": "PASS_THROUGH",
                "policy_tier": 0,
                "prediction": self.classes[pred_idx],
                "pred_index": pred_idx,
                "confidence": confidence,
                "quarantined": False,
                "mitigated": False
            }

        elif policy_tier == 1:
            # Medium Risk: Wavelet Denoise & Re-inference
            x_denoised = wavelet_denoise_tensor(x_pixel)
            with torch.no_grad():
                x_norm = self.normalize_fn(x_denoised, device)
                logits = self.model(x_norm)
                probs = F.softmax(logits, dim=1)
                pred_idx = int(probs.argmax(dim=1).item())
                confidence = float(probs[0, pred_idx].item())
                
            return {
                "action": "WAVELET_DENOISING_RECLASSIFICATION",
                "policy_tier": 1,
                "prediction": self.classes[pred_idx],
                "pred_index": pred_idx,
                "confidence": confidence,
                "quarantined": False,
                "mitigated": True,
                "denoised_tensor": x_denoised
            }

        elif policy_tier == 2:
            # High Risk: Security Quarantine & HITL Packet
            telemetry_packet = {
                "action": "SYSTEM_QUARANTINE_HITL_ESCALATION",
                "policy_tier": 2,
                "timestamp_utc": datetime.datetime.utcnow().isoformat() + "Z",
                "quarantined": True,
                "mitigated": False,
                "prediction": "QUARANTINED_PENDING_EXPERT_REVIEW",
                "pred_index": -1,
                "confidence": 0.0,
                "security_alert": "HIGH_CONFIDENCE_ADVERSARIAL_PERTURBATION_DETECTED",
                "triage_recommendation": "Manual expert radiological inspection mandatory."
            }
            telemetry_packet.update(sample_metadata)
            return telemetry_packet
            
        else:
            raise ValueError(f"Unknown policy tier: {policy_tier}")
