"""Data utilities for dataset verification, dual-space image transforms, and validation."""

import os
from pathlib import Path
from typing import Dict, List, Tuple, Any
from PIL import Image
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import transforms

# Audited ground-truth dataset distributions
AUDITED_DATASET_COUNTS = {
    "train": {"glioma": 1534, "meningioma": 1035, "pituitary": 1040, "no_tumor": 551, "total": 4160},
    "val":   {"glioma": 329,  "meningioma": 222,  "pituitary": 223,  "no_tumor": 118, "total": 892},
    "test":  {"glioma": 328,  "meningioma": 221,  "pituitary": 222,  "no_tumor": 118, "total": 889},
}
TOTAL_AUDITED_IMAGES = 5941

# Standard ImageNet normalization parameters
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
IMG_SIZE = 224


def get_eval_transforms() -> Tuple[transforms.Compose, transforms.Normalize]:
    """Returns pixel-space [0, 1] transform and separate ImageNet normalization transform.
    
    This separation is essential:
    - pixel_transform produces x in [0, 1] where adversarial attacks are computed.
    - normalize_transform normalizes x -> x_norm before forwarding to DenseNet121.
    """
    pixel_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),  # Outputs torch.float32 in [0.0, 1.0]
    ])
    normalize_transform = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    return pixel_transform, normalize_transform


class DualSpaceMRIDataset(Dataset):
    """MRI Dataset yielding raw [0, 1] pixel tensor, normalized tensor, label, and filepath."""
    def __init__(self, samples: List[Tuple[str, int]], pixel_transform=None, normalize_transform=None):
        self.samples = samples
        self.pixel_transform = pixel_transform or transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
        ])
        self.normalize_transform = normalize_transform or transforms.Normalize(
            mean=IMAGENET_MEAN, std=IMAGENET_STD
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int, str]:
        path, label = self.samples[idx]
        with Image.open(path) as img:
            rgb_img = img.convert('RGB')
        pixel_tensor = self.pixel_transform(rgb_img)            # in [0, 1]
        norm_tensor = self.normalize_transform(pixel_tensor.clone()) # ImageNet normalized
        return pixel_tensor, norm_tensor, label, path


def audit_dataset_split(dataset_root: str, split_name: str, expected_classes: List[str]) -> Tuple[Dict[str, int], List[str], List[Tuple[str, int]]]:
    """Inspects a dataset split, checks file accessibility, and returns counts and sample pairs."""
    split_dir = Path(dataset_root) / split_name
    if not split_dir.exists():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    counts = {}
    corrupted_files = []
    samples = []

    for cls_name in expected_classes:
        cls_dir = split_dir / cls_name
        if not cls_dir.exists():
            raise FileNotFoundError(f"Class folder not found: {cls_dir}")

        image_files = sorted([f for f in cls_dir.iterdir() if f.is_file() and not f.name.startswith('.')])
        cls_count = 0

        for fpath in image_files:
            try:
                with Image.open(fpath) as img:
                    img.verify()  # Verify image integrity
                samples.append((str(fpath), expected_classes.index(cls_name)))
                cls_count += 1
            except Exception as e:
                corrupted_files.append(f"{fpath}: {str(e)}")

        counts[cls_name] = cls_count

    counts["total"] = sum(counts[c] for c in expected_classes)
    return counts, corrupted_files, samples


def verify_dataset_integrity(dataset_root: str, expected_classes: List[str]) -> Tuple[pd.DataFrame, bool, str]:
    """Verifies all splits against the audited ground truth.
    
    Returns (summary_df, is_consistent, message).
    """
    records = []
    all_consistent = True
    notes = []

    for split in ["train", "val", "test"]:
        actual_counts, corrupt, _ = audit_dataset_split(dataset_root, split, expected_classes)
        expected = AUDITED_DATASET_COUNTS[split]

        for cls in expected_classes + ["total"]:
            act_val = actual_counts.get(cls, 0)
            exp_val = expected.get(cls, 0)
            diff = act_val - exp_val
            match = (diff == 0)
            if not match:
                all_consistent = False

            records.append({
                "Split": split,
                "Class": cls,
                "Actual_Count": act_val,
                "Expected_Audited_Count": exp_val,
                "Difference": diff,
                "Matches_Expected": match,
                "Corrupted_Files_Count": len(corrupt) if cls == "total" else 0
            })

        if corrupt:
            notes.append(f"{split} has {len(corrupt)} unreadable images.")

    df = pd.DataFrame(records)
    status_msg = "Dataset verification PASSED (exact match with audited ground truth)." if all_consistent \
                 else "Dataset verification FAILED (mismatch found, see diffs)."
    if notes:
        status_msg += " " + " ".join(notes)
    return df, all_consistent, status_msg

