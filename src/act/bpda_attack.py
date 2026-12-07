"""Adaptive Attacker Stress-Testing: Backward Pass Differentiable Approximation (BPDA)."""

from typing import Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from .mitigation import wavelet_denoise_tensor


class BPDAWaveletFunction(torch.autograd.Function):
    """Custom autograd function for BPDA.
    
    Forward pass: Applies true non-differentiable 2D Wavelet Denoising g(x).
    Backward pass: Approximates gradient using Identity mapping: grad_x = grad_output.
    """
    @staticmethod
    def forward(ctx, x):
        # Apply true wavelet denoising on forward pass
        return wavelet_denoise_tensor(x)

    @staticmethod
    def backward(ctx, grad_output):
        # Identity approximation on backward pass: d g(x) / d x approx I
        return grad_output


def bpda_adaptive_pgd_attack(
    model: nn.Module,
    x_pixel: torch.Tensor,
    y: torch.Tensor,
    normalize_fn,
    epsilon: float = 8 / 255,
    alpha: float = 2 / 255,
    num_steps: int = 20,
    device: torch.device = torch.device('cpu')
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Executes adaptive BPDA attack against the wavelet-denoising defense layer.
    
    Adversary knows the model is protected by a wavelet filter and circumvents it
    by differentiating through the identity proxy backward pass.
    """
    bpda_filter = BPDAWaveletFunction.apply
    orig = x_pixel.clone().detach().to(device)
    
    # Uniform random start in [-eps, +eps]
    noise = torch.FloatTensor(*orig.shape).uniform_(-epsilon, epsilon).to(device)
    x_adv = torch.clamp(orig + noise, 0.0, 1.0).detach()

    for _ in range(num_steps):
        x_adv.requires_grad = True
        
        # Forward pass through BPDA wavelet proxy
        x_filtered = bpda_filter(x_adv)
        x_norm = normalize_fn(x_filtered, device)
        logits = model(x_norm)
        loss = F.cross_entropy(logits, y.to(device))
        
        model.zero_grad()
        loss.backward()
        
        # Gradient is backpropagated through BPDA identity proxy directly to x_adv
        grad_sign = x_adv.grad.detach().sign()
        adv_step = x_adv.detach() + alpha * grad_sign
        
        # Projection into epsilon ball
        eta = torch.clamp(adv_step - orig, -epsilon, epsilon)
        x_adv = torch.clamp(orig + eta, 0.0, 1.0).detach()

    perturbation = (x_adv - orig).detach()
    return x_adv, perturbation
