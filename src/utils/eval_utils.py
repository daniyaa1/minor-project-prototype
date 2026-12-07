"""Evaluation utilities for clean baseline and adversarial benchmarking."""

from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)

from .attack_utils import normalize_pixel_tensor, verify_perturbation_bounds


def evaluate_clean_baseline(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    classes: List[str],
    device: torch.device
) -> Dict[str, Any]:
    """Evaluates DenseNet121 on clean test images.
    
    Returns comprehensive metrics including accuracy, weighted/macro F1, per-class metrics,
    confusion matrix, and classification report.
    """
    model.eval()
    all_preds = []
    all_targets = []
    all_confidences = []
    filepaths = []

    with torch.no_grad():
        for pixel_imgs, norm_imgs, labels, paths in dataloader:
            norm_imgs = norm_imgs.to(device)
            logits = model(norm_imgs)
            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(dim=1).cpu().numpy()

            all_preds.extend(preds)
            all_targets.extend(labels.numpy())
            all_confidences.extend(probs.max(dim=1).values.cpu().numpy())
            filepaths.extend(paths)

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_confidences = np.array(all_confidences)

    acc = accuracy_score(all_targets, all_preds)
    correct_count = int(np.sum(all_preds == all_targets))
    total_count = len(all_targets)

    # Weighted metrics
    w_prec, w_rec, w_f1, _ = precision_recall_fscore_support(
        all_targets, all_preds, average='weighted', zero_division=0
    )
    # Macro metrics
    m_prec, m_rec, m_f1, _ = precision_recall_fscore_support(
        all_targets, all_preds, average='macro', zero_division=0
    )
    # Per-class metrics
    class_prec, class_rec, class_f1, class_supp = precision_recall_fscore_support(
        all_targets, all_preds, average=None, zero_division=0
    )

    per_class_metrics = {}
    for i, cls_name in enumerate(classes):
        per_class_metrics[cls_name] = {
            "precision": float(class_prec[i]),
            "recall": float(class_rec[i]),
            "f1_score": float(class_f1[i]),
            "support": int(class_supp[i])
        }

    cm = confusion_matrix(all_targets, all_preds)
    cr_dict = classification_report(all_targets, all_preds, target_names=classes, output_dict=True, zero_division=0)
    cr_df = pd.DataFrame(cr_dict).transpose()

    results = {
        "accuracy": float(acc),
        "correct_predictions": correct_count,
        "total_test_samples": total_count,
        "weighted_precision": float(w_prec),
        "weighted_recall": float(w_rec),
        "weighted_f1": float(w_f1),
        "macro_precision": float(m_prec),
        "macro_recall": float(m_rec),
        "macro_f1": float(m_f1),
        "per_class": per_class_metrics,
        "confusion_matrix": cm.tolist(),
        "predictions": all_preds.tolist(),
        "targets": all_targets.tolist(),
        "confidences": all_confidences.tolist(),
        "filepaths": filepaths,
        "classification_report_df": cr_df
    }
    return results


def evaluate_adversarial_attack(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    attack_fn,
    classes: List[str],
    epsilon: float,
    device: torch.device,
    attack_kwargs: Dict[str, Any] = None,
    clean_predictions: np.ndarray = None
) -> Dict[str, Any]:
    """Runs adversarial attack evaluation across test set in pixel space.
    
    Computes:
    - Overall adversarial accuracy
    - Accuracy drop from clean baseline
    - Attack Success Rate (ASR) strictly among originally correct images
    - Per-class adversarial accuracy
    - Programmatic perturbation bounds verification
    """
    attack_kwargs = attack_kwargs or {}
    model.eval()

    all_adv_preds = []
    all_targets = []
    all_clean_preds = []
    all_max_linf = []
    all_mean_perturb = []
    all_l2_norms = []
    attack_examples_cache = []

    for pixel_imgs, norm_imgs, labels, paths in dataloader:
        pixel_imgs = pixel_imgs.to(device)
        labels = labels.to(device)

        # Baseline clean prediction for this batch
        with torch.no_grad():
            clean_logits = model(norm_imgs.to(device))
            batch_clean_preds = clean_logits.argmax(dim=1).cpu().numpy()
            all_clean_preds.extend(batch_clean_preds)

        # Execute pixel-space attack
        adv_pixels, perturbation = attack_fn(
            model=model,
            x_pixel=pixel_imgs,
            y=labels,
            epsilon=epsilon,
            device=device,
            **attack_kwargs
        )

        # Evaluate model on normalized adversarial image
        with torch.no_grad():
            adv_norm = normalize_pixel_tensor(adv_pixels, device)
            adv_logits = model(adv_norm)
            batch_adv_preds = adv_logits.argmax(dim=1).cpu().numpy()
            all_adv_preds.extend(batch_adv_preds)
            all_targets.extend(labels.cpu().numpy())

        # Verify perturbation bounds
        bounds = verify_perturbation_bounds(pixel_imgs, adv_pixels, epsilon)
        all_max_linf.append(bounds["max_l_inf"])
        all_mean_perturb.append(bounds["mean_perturbation"])
        all_l2_norms.append(bounds["l2_norm"])

        # Cache representative examples for visualization (first batch)
        if len(attack_examples_cache) < 8:
            for b in range(min(len(labels), 8 - len(attack_examples_cache))):
                attack_examples_cache.append({
                    "clean_pixel": pixel_imgs[b].cpu().numpy(),
                    "adv_pixel": adv_pixels[b].cpu().numpy(),
                    "perturbation": perturbation[b].cpu().numpy(),
                    "true_label": int(labels[b].item()),
                    "clean_pred": int(batch_clean_preds[b]),
                    "adv_pred": int(batch_adv_preds[b]),
                    "filepath": paths[b],
                })

    all_adv_preds = np.array(all_adv_preds)
    all_targets = np.array(all_targets)
    all_clean_preds = np.array(all_clean_preds) if clean_predictions is None else np.array(clean_predictions)

    total_samples = len(all_targets)
    adv_acc = float(accuracy_score(all_targets, all_adv_preds))
    clean_acc = float(accuracy_score(all_targets, all_clean_preds))
    acc_drop = float(clean_acc - adv_acc)

    # Attack Success Rate (ASR) strictly on samples that were originally correct
    originally_correct_mask = (all_clean_preds == all_targets)
    originally_correct_count = int(np.sum(originally_correct_mask))

    if originally_correct_count > 0:
        successful_attacks = int(np.sum(originally_correct_mask & (all_adv_preds != all_targets)))
        asr = float(successful_attacks / originally_correct_count)
    else:
        successful_attacks = 0
        asr = 0.0

    # Per-class adversarial accuracy
    per_class_adv = {}
    for i, cls_name in enumerate(classes):
        cls_mask = (all_targets == i)
        cls_total = int(np.sum(cls_mask))
        cls_adv_corr = int(np.sum(cls_mask & (all_adv_preds == all_targets)))
        cls_acc = float(cls_adv_corr / cls_total) if cls_total > 0 else 0.0
        per_class_adv[cls_name] = {
            "adversarial_accuracy": cls_acc,
            "correct_adversarial": cls_adv_corr,
            "total": cls_total
        }

    return {
        "epsilon": float(epsilon),
        "clean_accuracy": clean_acc,
        "adversarial_accuracy": adv_acc,
        "accuracy_drop": acc_drop,
        "originally_correct_count": originally_correct_count,
        "successful_attacks_count": successful_attacks,
        "attack_success_rate": asr,
        "max_linf_observed": float(max(all_max_linf)),
        "mean_perturbation_observed": float(np.mean(all_mean_perturb)),
        "mean_l2_norm_observed": float(np.mean(all_l2_norms)),
        "per_class": per_class_adv,
        "sample_cache": attack_examples_cache
    }

