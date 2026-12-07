"""Adversarial attack utilities: pixel-space FGSM, PGD-20, and C&W L2 with bounds verification."""

from typing import Tuple, Dict, Any, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

# ImageNet normalization transforms for hook-based evaluation
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def normalize_pixel_tensor(x: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Normalizes a raw [0, 1] pixel tensor with ImageNet mean and std."""
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    return (x - mean) / std


def fgsm_attack_pixel_space(
    model: nn.Module,
    x_pixel: torch.Tensor,
    y: torch.Tensor,
    epsilon: float,
    device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Standardized Fast Gradient Sign Method (FGSM) in pixel space.
    
    x_pixel: clean image tensor in [0, 1], shape (B, C, H, W)
    y: ground-truth class index tensor, shape (B,)
    epsilon: pixel budget (e.g., 2/255, 4/255, 8/255, 16/255)
    
    Formulation:
        x_adv = clip(x + epsilon * sign(grad_x(Loss(model(norm(x)), y))), 0, 1)
    """
    x_adv = x_pixel.clone().detach().to(device)
    x_adv.requires_grad = True

    # Normalize on-the-fly for model forward pass
    x_norm = normalize_pixel_tensor(x_adv, device)
    logits = model(x_norm)
    loss = F.cross_entropy(logits, y.to(device))

    model.zero_grad()
    loss.backward()

    # Gradient with respect to pixel-space input
    grad_sign = x_adv.grad.detach().sign()

    # Pixel perturbation and valid-range clipping
    perturbed = x_pixel.to(device) + epsilon * grad_sign
    x_adv_clipped = torch.clamp(perturbed, 0.0, 1.0).detach()

    perturbation = (x_adv_clipped - x_pixel.to(device)).detach()
    return x_adv_clipped, perturbation


def pgd20_attack_pixel_space(
    model: nn.Module,
    x_pixel: torch.Tensor,
    y: torch.Tensor,
    epsilon: float,
    alpha: Optional[float] = None,
    num_steps: int = 20,
    device: torch.device = torch.device('cpu'),
    random_start: bool = True
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Standardized Projected Gradient Descent (PGD-20) in pixel space.
    
    x_pixel: clean image tensor in [0, 1], shape (B, C, H, W)
    y: true class labels, shape (B,)
    epsilon: maximum perturbation budget in L_infinity
    alpha: step size (defaults to epsilon / 4)
    num_steps: number of gradient iterations (default: 20)
    random_start: uniformly sample inside [-epsilon, +epsilon] ball
    """
    if alpha is None:
        alpha = epsilon / 4.0

    orig = x_pixel.clone().detach().to(device)
    x_adv = orig.clone().detach()

    # Random initialization within epsilon ball
    if random_start:
        noise = torch.FloatTensor(*x_adv.shape).uniform_(-epsilon, epsilon).to(device)
        x_adv = torch.clamp(orig + noise, 0.0, 1.0).detach()

    for _ in range(num_steps):
        x_adv.requires_grad = True
        x_norm = normalize_pixel_tensor(x_adv, device)
        logits = model(x_norm)
        loss = F.cross_entropy(logits, y.to(device))

        model.zero_grad()
        loss.backward()

        grad_sign = x_adv.grad.detach().sign()

        # Step in direction of increasing loss
        adv_step = x_adv.detach() + alpha * grad_sign

        # Project back into epsilon-ball around original image
        eta = torch.clamp(adv_step - orig, -epsilon, epsilon)

        # Enforce pixel range [0, 1]
        x_adv = torch.clamp(orig + eta, 0.0, 1.0).detach()

    perturbation = (x_adv - orig).detach()
    return x_adv, perturbation


def cw_l2_attack_pixel_space(
    model: nn.Module,
    x_pixel: torch.Tensor,
    y: torch.Tensor,
    c: float = 1.0,
    kappa: float = 0.0,
    num_steps: int = 100,
    lr: float = 0.01,
    device: torch.device = torch.device('cpu')
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Mathematically correct Carlini & Wagner (C&W L2) attack in pixel space.
    
    Applies change of variables: x_adv = 1/2 * (tanh(w) + 1), mapping w in R -> [0, 1].
    Normalizes x_adv only during model inference.
    Untargeted loss: f(x) = max(Z(x)_y - max_{i != y} Z(x)_i + kappa, 0).
    """
    orig = x_pixel.clone().detach().to(device)
    batch_size = orig.size(0)

    # Initialize w using inverse tanh on clamped pixel values
    clamped_orig = torch.clamp(orig, 1e-4, 1.0 - 1e-4)
    w = torch.atanh(clamped_orig * 2.0 - 1.0).detach()
    w.requires_grad = True

    optimizer = torch.optim.Adam([w], lr=lr)

    for _ in range(num_steps):
        adv_pixels = (torch.tanh(w) + 1.0) / 2.0
        adv_norm = normalize_pixel_tensor(adv_pixels, device)

        logits = model(adv_norm)

        # L2 distance loss in pixel space
        l2_dist = torch.sum((adv_pixels - orig) ** 2, dim=(1, 2, 3))

        # Untargeted margin loss
        f_loss = torch.zeros(batch_size, device=device)
        for b in range(batch_size):
            y_b = y[b].item()
            true_logit = logits[b, y_b]
            other_logits = logits[b].clone()
            other_logits[y_b] = -1e9
            best_other = other_logits.max()
            f_loss[b] = torch.clamp(true_logit - best_other + kappa, min=0.0)

        total_loss = torch.sum(l2_dist + c * f_loss)

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

    final_adv = (torch.tanh(w) + 1.0) / 2.0
    final_adv = torch.clamp(final_adv, 0.0, 1.0).detach()
    perturbation = (final_adv - orig).detach()
    return final_adv, perturbation


def verify_perturbation_bounds(
    x_clean: torch.Tensor,
    x_adv: torch.Tensor,
    epsilon: float,
    tol: float = 1e-5
) -> Dict[str, Any]:
    """Programmatically verifies that x_adv satisfies L_inf budget and [0, 1] range."""
    diff = (x_adv - x_clean).abs()
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()
    l2_norm = (diff ** 2).sum().sqrt().item()

    min_pixel = x_adv.min().item()
    max_pixel = x_adv.max().item()

    is_within_linf = (max_diff <= epsilon + tol)
    is_valid_range = (min_pixel >= 0.0 - tol) and (max_pixel <= 1.0 + tol)

    return {
        "max_l_inf": max_diff,
        "mean_perturbation": mean_diff,
        "l2_norm": l2_norm,
        "epsilon_target": epsilon,
        "is_within_linf": is_within_linf,
        "min_pixel_value": min_pixel,
        "max_pixel_value": max_pixel,
        "is_valid_range": is_valid_range,
        "passed_verification": (is_within_linf and is_valid_range)
    }

