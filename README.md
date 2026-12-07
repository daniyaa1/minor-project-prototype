# OODA Medical Vision Defense — Local Prototype

Streamlit interface for the existing DenseNet-121 and OODA research implementation in the project's `src/` package. In the original nested checkout, `src/` is in the parent directory; in this standalone prototype repository, it is at the repository root. Uploaded images are processed by the server running this app and are not written to disk by the application.

> Research demonstration only. This prototype is not a medical diagnostic tool and must not be used for clinical decisions. In local mode, uploads are processed on this computer. In a cloud deployment, uploads are sent to and processed by the hosting server; use local mode for medical images unless that data flow is explicitly approved.

## Run locally

From this application directory, create and activate a Python environment, then install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Launch with one command:

```bash
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Open [http://localhost:8501](http://localhost:8501). Streamlit is also configured to bind to `127.0.0.1` and disable usage statistics in `.streamlit/config.toml`.

## Model files

The app imports the existing reusable implementation from `../src/`. It does not initialize substitute weights, retrain components, or estimate detector statistics from the uploaded image. The original DenseNet-121 and MRIDAE checkpoints were found outside Git in `~/Documents/Minor Project/Minor Project Implementation/`; the loader discovers those two files automatically when the configured default files are absent.

Default artifact locations, relative to the parent project root:

| Component | Default path | Expected artifact |
| --- | --- | --- |
| DenseNet-121 | `models/DenseNet121_brain_tumor.pth` | Original checkpoint dict with `model_state_dict`, `classes`, and `num_classes` |
| MRIDAE | `results/master_pipeline/checkpoints/dae_weights.pth` | Trained MRIDAE state dict (or wrapper with `state_dict` / `model_state_dict`) |
| Mahalanobis | `results/master_pipeline/checkpoints/mahalanobis_stats.pth` | State produced by `FeatureMahalanobisDetector.save()` |
| Spatial Isolation Forest | `results/master_pipeline/checkpoints/spatial_isolation_forest.pkl` | State produced by `SpatialPatchIsolationForest.save()` |
| XGBoost policy | `results/notebook_03/checkpoints/xgboost_meta_classifier.pkl` | Fitted estimator pickle from the research notebook, or `XGBoostRiskClassifier.save()` artifact |

For portability, the loader also checks the sibling `~/Documents/Minor Project/Minor Project Implementation/` copy for the original DenseNet and DAE files. Environment variables take precedence over both default and fallback paths.

You can point each component at a different existing artifact without moving files:

```bash
export OODAD_DENSENET_CHECKPOINT="/absolute/path/DenseNet121_brain_tumor.pth"
export OODAD_DAE_CHECKPOINT="/absolute/path/dae_weights.pth"
export OODAD_MAHALANOBIS_CHECKPOINT="/absolute/path/mahalanobis_stats.pth"
export OODAD_ISOLATION_FOREST_CHECKPOINT="/absolute/path/spatial_isolation_forest.pkl"
export OODAD_XGBOOST_CHECKPOINT="/absolute/path/xgboost_meta_classifier.pkl"
```

Then launch Streamlit from the same shell. Use trusted local pickle files only. The model status sidebar shows each artifact's resolved path and any loading or compatibility error. Baseline inference and attack generation require the DenseNet checkpoint. OODA defense additionally requires all four trained defense components. Missing artifacts disable the relevant operation; the app does not fabricate a score or decision.

The project contains the detector, policy, attack, wavelet, and integrated pipeline source modules. The local sibling folder contains the trained DenseNet and DAE files, but no fitted Mahalanobis statistics, spatial forest, or XGBoost policy checkpoint were found. The executed notebook exports the DAE; the XGBoost training notebook describes its pickle output, but it is not present locally. The inspected master notebook does not export the fitted Mahalanobis or spatial forest artifacts. Supply these fitted artifacts from the completed research run; this app will not refit them because the required training/reference outputs are not available locally.

## Demonstration workflow

1. Upload a PNG, JPG, or JPEG image up to 8 MB and 6000 pixels per side. The app validates the image, converts it to RGB, and resizes it to 224 × 224.
2. Run the trained DenseNet-121 baseline. Input pixels are held in `[0,1]`; ImageNet normalization is applied once at model inference. Class order is checked against Glioma, Meningioma, No Tumor, and Pituitary.
3. Optionally generate FGSM or PGD with epsilon 2/255, 4/255, 8/255, or 16/255. The app uses the baseline predicted class as an attack-label surrogate because no ground truth is supplied for an individual upload. PGD allows 10 steps (integrated-defense evaluation setting) or 20 steps (benchmark setting), with random start and `alpha=epsilon/4`.
4. Run OODA on the uploaded or generated adversarial image. Observe uses trained MRIDAE, class-conditioned Mahalanobis statistics, and the trained spatial forest. Orient runs 10 MC Dropout passes at `p=0.20`. Decide uses the fitted XGBoost policy. Act executes the selected pass, db4 level-2 BayesShrink repair, or quarantine.
5. Review the actual scores, decision probabilities, and final response. Quarantine withholds automated output and does not imply a human review has occurred.

Model confidence is the classifier's softmax output and is not calibrated diagnostic certainty. MC Dropout variance is a stochastic inference estimate, not a calibrated Bayesian posterior. The app does not make clinical recommendations.

## Action implementation checks

The **Developer-only action checks** section can execute each of the three existing actuator branches when the trained DenseNet checkpoint is available. This selection is explicitly separate from XGBoost inference and never changes the model's predicted action. It supports implementation checks when the risk classifier naturally selects only a subset of actions.

## History and privacy

The experiment history exists only in the current Streamlit session and can be cleared in the interface. Uploaded bytes are not written to disk or logged. The app binds only to `127.0.0.1`; do not change the bind address when using medical or research images.

Public hosting changes this privacy boundary: an evaluator's browser sends an uploaded image to the hosting provider's server for inference. This repository is not deployed to a cloud host yet. Keep the local-only flow unless the project team approves that transfer and has supplied the model artifacts required by the hosted service.

## Research benchmark reference

The separate benchmark panel contains the project-reported values for clean accuracy, FGSM, PGD-20, PGD-10 defense, and adaptive BPDA. These are reference results from the evaluation set and are never presented as predictions for the uploaded image.
