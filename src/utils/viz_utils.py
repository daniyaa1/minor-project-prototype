"""Visualization utilities for generating publication-quality figures."""

import os
from typing import List, Dict, Any
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def plot_confusion_matrix(
    cm: np.ndarray,
    classes: List[str],
    save_path: str,
    title: str = "DenseNet121 Clean Test Confusion Matrix"
) -> None:
    """Plots and saves an annotated confusion matrix heatmap."""
    plt.figure(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=classes,
        yticklabels=classes,
        cbar=True
    )
    plt.title(title, fontsize=12, fontweight='bold', pad=12)
    plt.xlabel('Predicted Pathology', fontsize=11)
    plt.ylabel('True Ground-Truth Pathology', fontsize=11)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_accuracy_vs_epsilon(
    epsilon_values: List[float],
    fgsm_accuracies: List[float],
    pgd_accuracies: List[float],
    clean_acc: float,
    save_path: str
) -> None:
    """Plots clean baseline accuracy against FGSM and PGD-20 degradation curves across epsilons."""
    plt.figure(figsize=(8, 5))
    eps_labels = [f"{int(e * 255)}/255" for e in epsilon_values]

    plt.axhline(
        y=clean_acc * 100,
        color='forestgreen',
        linestyle='--',
        label=f'Clean Baseline ({clean_acc*100:.2f}%)',
        linewidth=2
    )
    plt.plot(
        eps_labels,
        [a * 100 for a in fgsm_accuracies],
        marker='o',
        linewidth=2,
        color='royalblue',
        label='FGSM (Pixel Space)'
    )
    plt.plot(
        eps_labels,
        [a * 100 for a in pgd_accuracies],
        marker='s',
        linewidth=2,
        color='crimson',
        label='PGD-20 (Pixel Space, 20 steps)'
    )

    plt.title("Adversarial Robustness Degradation: Accuracy vs. Perturbation Budget (ε)", fontsize=12, fontweight='bold', pad=12)
    plt.xlabel("Perturbation Budget ε (Pixel Space)", fontsize=11)
    plt.ylabel("Test Classification Accuracy (%)", fontsize=11)
    plt.ylim(-5, 105)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(frameon=True, facecolor='white', framealpha=0.9)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_attack_visual_comparison(
    clean_img_np: np.ndarray,
    fgsm_adv_np: np.ndarray,
    fgsm_perturb_np: np.ndarray,
    pgd_adv_np: np.ndarray,
    pgd_perturb_np: np.ndarray,
    classes: List[str],
    true_cls: int,
    clean_pred: int,
    fgsm_pred: int,
    pgd_pred: int,
    epsilon: float,
    save_path: str
) -> None:
    """Plots side-by-side comparison of Clean, FGSM, and PGD-20 images with magnified perturbations.
    
    clean_img_np: array of shape (3, H, W) in [0, 1]
    perturbation: array of shape (3, H, W) in [-eps, +eps]
    """
    # Transpose from (C, H, W) to (H, W, C)
    c_img = np.clip(np.transpose(clean_img_np, (1, 2, 0)), 0, 1)
    f_adv = np.clip(np.transpose(fgsm_adv_np, (1, 2, 0)), 0, 1)
    p_adv = np.clip(np.transpose(pgd_adv_np, (1, 2, 0)), 0, 1)

    # Magnify perturbation for human visualization (10x magnification centered at 0.5)
    f_diff = np.clip(np.transpose(fgsm_perturb_np, (1, 2, 0)) * 10.0 + 0.5, 0, 1)
    p_diff = np.clip(np.transpose(pgd_perturb_np, (1, 2, 0)) * 10.0 + 0.5, 0, 1)

    fig, axes = plt.subplots(1, 5, figsize=(18, 4))

    axes[0].imshow(c_img)
    axes[0].set_title(f"Clean MRI\nPred: {classes[clean_pred]}\n(True: {classes[true_cls]})", fontsize=10)
    axes[0].axis('off')

    axes[1].imshow(f_diff)
    axes[1].set_title(f"FGSM Perturb (10x)\nε = {int(epsilon*255)}/255", fontsize=10)
    axes[1].axis('off')

    axes[2].imshow(f_adv)
    axes[2].set_title(f"FGSM Adversarial\nPred: {classes[fgsm_pred]}", fontsize=10)
    axes[2].axis('off')

    axes[3].imshow(p_diff)
    axes[3].set_title(f"PGD Perturb (10x)\n20 steps, ε = {int(epsilon*255)}/255", fontsize=10)
    axes[3].axis('off')

    axes[4].imshow(p_adv)
    axes[4].set_title(f"PGD-20 Adversarial\nPred: {classes[pgd_pred]}", fontsize=10)
    axes[4].axis('off')

    plt.suptitle("MRI Adversarial Attack Visual Comparison (Clean vs. FGSM vs. PGD-20)", fontsize=13, fontweight='bold', y=1.05)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_per_class_robustness(
    classes: List[str],
    clean_recalls: List[float],
    fgsm_recalls: List[float],
    pgd_recalls: List[float],
    epsilon_str: str,
    save_path: str
) -> None:
    """Plots comparative per-class recall/accuracy under attacks."""
    x = np.arange(len(classes))
    width = 0.25

    plt.figure(figsize=(9, 5))
    plt.bar(x - width, [r * 100 for r in clean_recalls], width, label='Clean Baseline', color='forestgreen', alpha=0.85)
    plt.bar(x, [r * 100 for r in fgsm_recalls], width, label=f'FGSM (ε={epsilon_str})', color='royalblue', alpha=0.85)
    plt.bar(x + width, [r * 100 for r in pgd_recalls], width, label=f'PGD-20 (ε={epsilon_str})', color='crimson', alpha=0.85)

    plt.title(f"Per-Class Robustness Comparison (Clean vs. FGSM vs. PGD-20 at ε={epsilon_str})", fontsize=12, fontweight='bold', pad=12)
    plt.xlabel("Brain Tumor MRI Class", fontsize=11)
    plt.ylabel("Accuracy / Recall (%)", fontsize=11)
    plt.xticks(x, classes, fontsize=10)
    plt.ylim(0, 110)
    plt.grid(True, axis='y', linestyle=':', alpha=0.6)
    plt.legend(frameon=True, facecolor='white', framealpha=0.9)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()

