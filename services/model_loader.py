"""Load the project's trained artifacts without substituting untrained models."""

from __future__ import annotations

import os
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


APP_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = APP_DIR if (APP_DIR / "src").is_dir() else APP_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
EXTERNAL_PROJECT_ROOT = Path.home() / "Documents" / "Minor Project" / "Minor Project Implementation"


@dataclass
class ModelBundle:
    device: Any
    classifier: Any | None
    classes: list[str]
    dae: Any | None
    mahalanobis: Any | None
    spatial_forest: Any | None
    risk_classifier: Any | None
    errors: dict[str, str]

    @property
    def baseline_ready(self) -> bool:
        return self.classifier is not None

    @property
    def defense_ready(self) -> bool:
        return "Wavelet denoising" not in self.errors and all(
            item is not None
            for item in (
                self.classifier,
                self.dae,
                self.mahalanobis,
                self.spatial_forest,
                self.risk_classifier,
            )
        )


def artifact_paths() -> dict[str, Path]:
    """Resolve artifact locations; each can be overridden with an environment variable."""
    defaults = {
        "DenseNet-121 checkpoint": PROJECT_ROOT / "models" / "DenseNet121_brain_tumor.pth",
        "MRIDAE checkpoint": PROJECT_ROOT / "results" / "master_pipeline" / "checkpoints" / "dae_weights.pth",
        "Mahalanobis statistics": PROJECT_ROOT / "results" / "master_pipeline" / "checkpoints" / "mahalanobis_stats.pth",
        "Spatial Isolation Forest": PROJECT_ROOT / "results" / "master_pipeline" / "checkpoints" / "spatial_isolation_forest.pkl",
        "XGBoost risk classifier": PROJECT_ROOT / "results" / "notebook_03" / "checkpoints" / "xgboost_meta_classifier.pkl",
    }
    fallbacks = {
        "DenseNet-121 checkpoint": [EXTERNAL_PROJECT_ROOT / "original" / "DenseNet121_brain_tumor.pth"],
        "MRIDAE checkpoint": [EXTERNAL_PROJECT_ROOT / "results" / "master_pipeline" / "checkpoints" / "dae_weights.pth"],
        "Mahalanobis statistics": [EXTERNAL_PROJECT_ROOT / "results" / "master_pipeline" / "checkpoints" / "mahalanobis_stats.pth"],
        "Spatial Isolation Forest": [EXTERNAL_PROJECT_ROOT / "results" / "master_pipeline" / "checkpoints" / "spatial_isolation_forest.pkl"],
        "XGBoost risk classifier": [EXTERNAL_PROJECT_ROOT / "results" / "notebook_03" / "checkpoints" / "xgboost_meta_classifier.pkl"],
    }
    env_names = {
        "DenseNet-121 checkpoint": "OODAD_DENSENET_CHECKPOINT",
        "MRIDAE checkpoint": "OODAD_DAE_CHECKPOINT",
        "Mahalanobis statistics": "OODAD_MAHALANOBIS_CHECKPOINT",
        "Spatial Isolation Forest": "OODAD_ISOLATION_FOREST_CHECKPOINT",
        "XGBoost risk classifier": "OODAD_XGBOOST_CHECKPOINT",
    }
    resolved = {}
    for label, default in defaults.items():
        configured = os.environ.get(env_names[label])
        if configured:
            resolved[label] = Path(configured).expanduser()
            continue
        candidates = [default, *fallbacks[label]]
        resolved[label] = next((candidate for candidate in candidates if candidate.is_file()), default)
    return resolved


def _torch_load(torch, path: Path, device):
    # Explicit weights_only=False is needed for the notebook's trusted checkpoint dicts.
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # PyTorch versions before the weights_only argument.
        return torch.load(path, map_location=device)


def _state_dict(torch, artifact):
    if isinstance(artifact, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            value = artifact.get(key)
            if isinstance(value, dict):
                return value
    return artifact


def load_bundle() -> ModelBundle:
    """Load available real artifacts and record missing or incompatible components."""
    import torch

    from src.models.dae import MRIDenoisingAutoencoder
    from src.observe.mahalanobis import FeatureMahalanobisDetector
    from src.observe.patch_isolation_forest import SpatialPatchIsolationForest

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths = artifact_paths()
    errors: dict[str, str] = {}
    classifier = dae = mahalanobis = spatial_forest = risk_classifier = None
    classes = ["glioma", "meningioma", "no_tumor", "pituitary"]

    def missing(label: str) -> str:
        return f"Not found: {paths[label]}"

    label = "DenseNet-121 checkpoint"
    try:
        if not paths[label].is_file():
            raise FileNotFoundError(missing(label))
        import timm

        checkpoint = _torch_load(torch, paths[label], device)
        if not isinstance(checkpoint, dict) or not all(key in checkpoint for key in ("model_state_dict", "classes", "num_classes")):
            raise ValueError("Checkpoint must contain model_state_dict, classes, and num_classes.")
        if int(checkpoint["num_classes"]) != 4:
            raise ValueError(f"Expected 4 classifier outputs, found {checkpoint['num_classes']}.")
        classifier = timm.create_model("densenet121", pretrained=False, num_classes=4)
        # Strict key and shape validation ensures inference uses only the supplied trained weights.
        classifier.load_state_dict(checkpoint["model_state_dict"], strict=True)
        normalize = lambda name: str(name).strip().lower().replace(" ", "_").replace("-", "_")
        expected = ["glioma", "meningioma", "no_tumor", "pituitary"]
        if [normalize(x) for x in checkpoint["classes"]] != expected:
            raise ValueError(f"Checkpoint class order {checkpoint['classes']!r} does not match {expected!r}.")
        classes = expected
        classifier.to(device).eval()
        for parameter in classifier.parameters():
            parameter.requires_grad = False
    except Exception as exc:
        errors[label] = str(exc)

    label = "MRIDAE checkpoint"
    try:
        if not paths[label].is_file():
            raise FileNotFoundError(missing(label))
        dae = MRIDenoisingAutoencoder(in_channels=3, latent_dim=128)
        dae.load_state_dict(_state_dict(torch, _torch_load(torch, paths[label], device)), strict=True)
        dae.to(device).eval()
    except Exception as exc:
        dae = None
        errors[label] = str(exc)

    label = "Mahalanobis statistics"
    try:
        if not paths[label].is_file():
            raise FileNotFoundError(missing(label))
        mahalanobis = FeatureMahalanobisDetector(num_classes=4, feature_dim=1024, reg_lambda=1e-4)
        mahalanobis.load(str(paths[label]))
        if not mahalanobis.is_fitted:
            raise ValueError("The supplied Mahalanobis statistics are not marked fitted.")
    except Exception as exc:
        mahalanobis = None
        errors[label] = str(exc)

    label = "Spatial Isolation Forest"
    try:
        if not paths[label].is_file():
            raise FileNotFoundError(missing(label))
        spatial_forest = SpatialPatchIsolationForest(n_estimators=100, max_samples=256, random_state=42)
        spatial_forest.load(str(paths[label]))
        if not spatial_forest.is_fitted:
            raise ValueError("The supplied Isolation Forest is not marked fitted.")
    except Exception as exc:
        spatial_forest = None
        errors[label] = str(exc)

    label = "XGBoost risk classifier"
    try:
        if not paths[label].is_file():
            raise FileNotFoundError(missing(label))
        with paths[label].open("rb") as handle:
            artifact = pickle.load(handle)
        from src.decide.xgboost_risk import XGBoostRiskClassifier

        if isinstance(artifact, dict) and "model" in artifact:
            risk_classifier = XGBoostRiskClassifier()
            risk_classifier.load(str(paths[label]))
        elif hasattr(artifact, "predict") and hasattr(artifact, "predict_proba"):
            # The executed research notebook serialized the fitted estimator directly.
            class FittedEstimatorAdapter:
                def __init__(self, model):
                    self.model = model

                def predict_risk_tier(self, matrix):
                    return self.model.predict(matrix).astype(int), self.model.predict_proba(matrix)

            risk_classifier = FittedEstimatorAdapter(artifact)
        else:
            raise ValueError("Unsupported XGBoost artifact format.")
        fitted_model = getattr(risk_classifier, "model", risk_classifier)
        action_classes = getattr(fitted_model, "classes_", None)
        if action_classes is not None and sorted(int(value) for value in action_classes) != [0, 1, 2]:
            raise ValueError(f"XGBoost checkpoint action classes are {list(action_classes)!r}; expected [0, 1, 2].")
    except Exception as exc:
        risk_classifier = None
        errors[label] = str(exc)

    try:
        import pywt  # noqa: F401
    except Exception as exc:
        errors["Wavelet denoising"] = f"PyWavelets is required for the configured db4 BayesShrink action: {exc}"

    return ModelBundle(device, classifier, classes, dae, mahalanobis, spatial_forest, risk_classifier, errors)
