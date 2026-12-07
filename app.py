from __future__ import annotations

import io
import hashlib
import sys
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR if (APP_DIR / "src").is_dir() else APP_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(page_title="OODA Medical Vision Defense", page_icon="◈", layout="wide")
st.markdown(
    """
    <style>
      :root { --navy:#183153; --teal:#167d83; --ink:#253247; --muted:#5d6b7d; }
      .stApp { background:#f7f9fb; color:var(--ink); }
      .block-container { max-width:1220px; padding-top:1.7rem; }
      h1,h2,h3 { color:var(--navy); }
      .hero { border-bottom:1px solid #dbe2e9; padding:0 0 1.2rem; margin-bottom:1.2rem; }
      .eyebrow { color:var(--teal); font-weight:700; letter-spacing:.08em; text-transform:uppercase; font-size:.76rem; }
      .small-muted { color:var(--muted); font-size:.92rem; }
      .status { border-left:4px solid var(--teal); background:#edf6f5; padding:.8rem 1rem; border-radius:4px; }
      .warning { border-left:4px solid #b27618; background:#fff8eb; padding:.8rem 1rem; border-radius:4px; }
      footer { visibility:hidden; }
      div[data-testid="stMetric"] { background:#fff; border:1px solid #dbe2e9; padding:12px; border-radius:7px; }
    </style>
    """,
    unsafe_allow_html=True,
)

CLASSES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
EPSILONS = {"2/255": 2 / 255, "4/255": 4 / 255, "8/255": 8 / 255, "16/255": 16 / 255}
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_SIDE = 6000


@st.cache_resource(show_spinner=False)
def get_bundle():
    from services.model_loader import load_bundle

    return load_bundle()


def tensor_from_rgb(image: Image.Image, torch):
    import numpy as np

    pixels = np.asarray(image, dtype=np.float32) / 255.0
    if pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError("Image could not be converted to three RGB channels.")
    return torch.from_numpy(pixels.copy()).permute(2, 0, 1).unsqueeze(0).contiguous()


def classify_pixel_tensor(bundle, pixels):
    import torch
    import torch.nn.functional as F
    from src.utils.attack_utils import normalize_pixel_tensor

    with torch.inference_mode():
        logits = bundle.classifier(normalize_pixel_tensor(pixels.to(bundle.device), bundle.device))
        scores = F.softmax(logits, dim=1)[0].detach().cpu().tolist()
    index = int(max(range(len(scores)), key=scores.__getitem__))
    return {"index": index, "class": CLASSES[index], "score": scores[index], "scores": scores}


def image_array(pixel_tensor):
    return pixel_tensor.detach().float().cpu()[0].permute(1, 2, 0).clamp(0, 1).numpy()


def run_attack(bundle, pixels, prediction, attack_name, epsilon, steps):
    import torch
    from src.utils.attack_utils import fgsm_attack_pixel_space, pgd20_attack_pixel_space

    labels = torch.tensor([prediction["index"]], dtype=torch.long, device=bundle.device)
    if attack_name == "FGSM":
        adversarial, _ = fgsm_attack_pixel_space(bundle.classifier, pixels, labels, epsilon, bundle.device)
        count = 1
    else:
        adversarial, _ = pgd20_attack_pixel_space(
            bundle.classifier,
            pixels,
            labels,
            epsilon,
            alpha=epsilon / 4,
            num_steps=steps,
            device=bundle.device,
            random_start=True,
        )
        count = steps
    return adversarial, count


def status_name(tier):
    return {0: "PASS — No mitigation applied.", 1: "REPAIR — Wavelet denoising applied and image re-evaluated.", 2: "QUARANTINE — Human review required."}[int(tier)]


def show_prediction(prediction, title="Model output"):
    st.subheader(title)
    st.markdown(f"**{prediction['class']}** · model softmax score **{prediction['score']:.4f}**")
    st.caption("Model output score; this is not calibrated diagnostic certainty.")
    st.bar_chart({name: value for name, value in zip(CLASSES, prediction["scores"])}, height=180)


st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Local research prototype · Amity University Kolkata</div>
      <h1>Securing Medical Vision Classifiers via Multi-Tiered Agentic OODA Defense Frameworks</h1>
      <div class="small-muted">Spatial manifold anomaly detection and epistemic triage for DenseNet-121 MRI classification</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="warning"><b>Research demonstration only.</b> This prototype is not a medical diagnostic tool and must not be used for clinical decisions. In local mode, uploaded images are processed on this computer. A cloud deployment processes uploads on its hosting server; do not upload medical images to a cloud instance unless that data flow is approved.</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Local model status")
    st.caption("Models load once per app session. No image or prediction is sent to an external service.")
    if st.button("Reload model files", use_container_width=True):
        get_bundle.clear()
        st.rerun()
    try:
        bundle = get_bundle()
        st.write(f"Compute device: **{bundle.device}**")
        for name, error in bundle.errors.items():
            st.error(f"{name}: {error}")
        if bundle.baseline_ready:
            st.success("DenseNet-121 loaded from checkpoint.")
        else:
            st.warning("Baseline inference unavailable until its trained checkpoint is configured.")
        if bundle.defense_ready:
            st.success("All OODA model components loaded.")
        else:
            st.warning("OODA decision path unavailable until every trained defense artifact is configured.")
    except Exception as exc:
        bundle = None
        st.error(f"Model dependencies could not be loaded: {exc}")
        st.caption("Install prototype/requirements.txt, then restart the local app.")

st.header("1 · Image input")
uploaded = st.file_uploader("Upload one brain MRI image", type=["png", "jpg", "jpeg"], help="PNG, JPG, or JPEG; maximum 8 MB and 6000 pixels per side.")

if uploaded is not None:
    try:
        if uploaded.size > MAX_UPLOAD_BYTES:
            raise ValueError("The file is larger than the 8 MB upload limit.")
        raw = uploaded.getvalue()
        upload_key = hashlib.sha256(raw).hexdigest()
        if st.session_state.get("upload_key") != upload_key:
            for state_key in ("baseline", "clean_pixels", "adv_pixels", "adv_prediction", "attack_meta", "ooda_result"):
                st.session_state.pop(state_key, None)
            st.session_state.upload_key = upload_key
        with Image.open(io.BytesIO(raw)) as opened:
            opened.verify()
        with Image.open(io.BytesIO(raw)) as opened:
            if opened.width > MAX_SIDE or opened.height > MAX_SIDE:
                raise ValueError(f"Image dimensions must not exceed {MAX_SIDE} × {MAX_SIDE} pixels.")
            original_image = ImageOps.exif_transpose(opened).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
        pixels = tensor_from_rgb(original_image, __import__("torch"))
        left, right = st.columns([1, 1.2], gap="large")
        with left:
            st.image(original_image, caption=f"{uploaded.name} · resized to 224 × 224 RGB", use_container_width=True)
        with right:
            st.markdown("**Preprocessing**  ")
            st.caption("RGB · pixel values [0, 1] · ImageNet mean/std applied once at model inference.")
            if bundle is not None and bundle.baseline_ready:
                if st.button("Run DenseNet-121 baseline", type="primary"):
                    try:
                        st.session_state.baseline = classify_pixel_tensor(bundle, pixels)
                        st.session_state.clean_pixels = pixels.cpu()
                        st.session_state.upload_name = uploaded.name
                        st.session_state.adv_pixels = None
                        st.session_state.ooda_result = None
                    except Exception as exc:
                        st.error(f"DenseNet inference failed: {exc}")
            elif bundle is None or not bundle or not bundle.baseline_ready:
                st.info("Baseline prediction will be enabled when the original trained DenseNet checkpoint is available.")
            if st.session_state.get("baseline") is not None and st.session_state.get("upload_key") == upload_key:
                show_prediction(st.session_state.baseline, "Baseline prediction")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        st.error(f"This upload could not be processed as a valid MRI image: {exc}")
    except Exception as exc:
        st.error(f"Image preprocessing failed: {exc}")

st.divider()
st.header("2 · Adversarial Attack Simulation")
st.caption("Controlled pixel-space demonstration. The predicted class is used as the untargeted attack label because this single-image workflow has no ground-truth label.")
baseline = st.session_state.get("baseline")
if uploaded is None:
    st.info("Upload an image and run the baseline before generating an attack.")
elif not bundle or not bundle.baseline_ready:
    st.info("Attack generation requires the original trained DenseNet-121 checkpoint.")
elif baseline is None:
    st.info("Run the baseline prediction first.")
else:
    attack_col, epsilon_col, steps_col, button_col = st.columns([1, 1, 1, 1.1])
    with attack_col:
        attack_name = st.selectbox("Attack method", ["FGSM", "PGD"])
    with epsilon_col:
        epsilon_name = st.selectbox("Epsilon (pixel space)", list(EPSILONS))
    with steps_col:
        pgd_steps = st.selectbox("PGD iterations", [10, 20], index=0, disabled=attack_name != "PGD")
    with button_col:
        st.write("")
        generate = st.button("Generate adversarial image", type="primary", disabled=st.session_state.get("clean_pixels") is None)
    if generate:
        try:
            with st.spinner(f"Running {attack_name} on the local classifier…"):
                adv, count = run_attack(bundle, st.session_state.clean_pixels.to(bundle.device), baseline, attack_name, EPSILONS[epsilon_name], pgd_steps)
                adv_pred = classify_pixel_tensor(bundle, adv)
            st.session_state.adv_pixels = adv.detach().cpu()
            st.session_state.adv_prediction = adv_pred
            st.session_state.attack_meta = {"attack": attack_name, "epsilon": epsilon_name, "steps": count}
            st.session_state.ooda_result = None
        except Exception as exc:
            st.error(f"Attack generation failed: {exc}")
    if st.session_state.get("adv_pixels") is not None and st.session_state.get("upload_key") == hashlib.sha256(uploaded.getvalue()).hexdigest():
        original_col, adv_col = st.columns(2)
        with original_col:
            st.image(image_array(st.session_state.clean_pixels), caption=f"Original · {baseline['class']}", use_container_width=True)
        with adv_col:
            st.image(image_array(st.session_state.adv_pixels), caption=f"Adversarial · {st.session_state.adv_prediction['class']}", use_container_width=True)
        meta = st.session_state.attack_meta
        st.caption(f"{meta['attack']} · ε={meta['epsilon']} · {meta['steps']} iteration(s). Prediction on adversarial image: **{st.session_state.adv_prediction['class']}** (softmax {st.session_state.adv_prediction['score']:.4f}). The attack is not guaranteed to change the prediction.")
        with st.expander("Show perturbation (×8 visualization only)"):
            import numpy as np

            diff = np.abs(image_array(st.session_state.adv_pixels) - image_array(st.session_state.clean_pixels))
            st.image(np.clip(diff * 8, 0, 1), caption="Absolute pixel difference multiplied by 8 for visibility; this is not the attack input.", use_container_width=True)

st.divider()
st.header("3 · OODA Defense")
st.markdown("**Decision path:** Uploaded MRI → DenseNet-121 → optional adversarial attack → Observe (DAE, Mahalanobis, spatial Isolation Forest) → Orient (MC Dropout) → Decide (trained XGBoost) → Act (pass, repair, or quarantine).")
if uploaded is not None and bundle and bundle.defense_ready and st.session_state.get("clean_pixels") is not None:
    source_options = ["Current uploaded image"]
    if st.session_state.get("adv_pixels") is not None:
        source_options.insert(0, "Generated adversarial image")
    source_name = st.radio("Image sent into the defense", source_options, horizontal=True)
    if st.button("Run OODA Defense", type="primary"):
        try:
            import torch
            from src.pipeline.pipeline import IntegratedOODADefense
            from src.utils.attack_utils import normalize_pixel_tensor

            defended_input = st.session_state.adv_pixels if source_name == "Generated adversarial image" else st.session_state.clean_pixels
            defended_input = defended_input.to(bundle.device)
            input_prediction = classify_pixel_tensor(bundle, defended_input)
            pipeline = IntegratedOODADefense(
                base_model=bundle.classifier,
                dae_model=bundle.dae,
                mahalanobis_detector=bundle.mahalanobis,
                token_forest=bundle.spatial_forest,
                risk_classifier=bundle.risk_classifier,
                normalize_fn=normalize_pixel_tensor,
                classes=CLASSES,
                dropout_p=0.20,
                device=bundle.device,
            )
            with st.spinner("Running the trained OODA components locally…"):
                result = pipeline.process_batch(defended_input)
                norm = normalize_pixel_tensor(defended_input, bundle.device)
                with torch.inference_mode():
                    reconstruction = bundle.dae(defended_input).detach().cpu()
                    feature_map = bundle.spatial_forest.extract_spatial_tokens(bundle.classifier, norm)[0]
                spatial_scores = -bundle.spatial_forest.model.score_samples(feature_map.detach().cpu().numpy())
            st.session_state.ooda_result = {
                "result": result,
                "reconstruction": reconstruction,
                "spatial_scores": spatial_scores.reshape(7, 7),
                "source": source_name,
                "input_prediction": input_prediction,
            }
        except Exception as exc:
            st.error(f"OODA pipeline stopped safely: {exc}")
elif uploaded is not None and bundle and bundle.defense_ready:
    st.info("Run the DenseNet-121 baseline first to prepare the current upload for the defense pipeline.")
elif uploaded is not None:
    st.warning("The full OODA run is disabled until the DAE, fitted Mahalanobis statistics, trained spatial forest, and trained XGBoost policy are all available. No substitute scores or policy decisions are generated.")

saved = st.session_state.get("ooda_result")
if saved is not None and uploaded is not None:
    result = saved["result"]
    action = int(result["predicted_tiers"][0])
    decision = result["decisions"][0]
    reconstruction = saved["reconstruction"]
    risk = result["risk_vector"][0]
    st.subheader("Observe · anomaly signals")
    c1, c2, c3 = st.columns(3)
    c1.metric("Pixel reconstruction MSE", f"{float(risk[0]):.6g}")
    c2.metric("Mahalanobis feature distance", f"{float(risk[1]):.6g}")
    c3.metric("Spatial Isolation Forest", f"{float(risk[2]):.6g}")
    rec_left, rec_right = st.columns(2)
    with rec_left:
        st.image(image_array(st.session_state.adv_pixels if saved["source"] == "Generated adversarial image" else st.session_state.clean_pixels), caption="Input to defense", use_container_width=True)
    with rec_right:
        st.image(image_array(reconstruction), caption="MRIDAE reconstruction", use_container_width=True)
    st.caption("Reconstruction error is the input-to-reconstruction mean squared error. Mahalanobis distance measures the nearest class-conditioned pooled feature distance. Spatial score is the maximum Isolation Forest anomaly score over the 49 DenseNet feature locations.")
    with st.expander("View the 7 × 7 spatial anomaly scores"):
        import pandas as pd

        st.dataframe(pd.DataFrame(saved["spatial_scores"], index=[f"row {i}" for i in range(1, 8)], columns=[f"col {i}" for i in range(1, 8)]), use_container_width=True)
        st.caption("Each cell is the fitted Isolation Forest score for one of the 49 actual DenseNet spatial feature vectors.")

    st.subheader("Orient · MC Dropout")
    st.metric("Predictive class variance", f"{float(risk[3]):.6g}", help="Total variance over 10 stochastic forward passes with p=0.20 dropout.")
    st.caption("MC Dropout estimates predictive uncertainty from repeated stochastic inference; it is not a calibrated Bayesian posterior.")

    st.subheader("Decide · trained XGBoost policy")
    st.dataframe({"Risk input": ["Pixel reconstruction", "Mahalanobis feature", "Spatial forest", "MC Dropout variance"], "Value": [float(x) for x in risk]}, hide_index=True, use_container_width=True)
    probabilities = result["tier_probs"][0]
    st.write(f"XGBoost action: **{action} · {['Pass-through', 'Repair', 'Quarantine'][action]}**")
    st.bar_chart({"Pass-through": float(probabilities[0]), "Repair": float(probabilities[1]), "Quarantine": float(probabilities[2])}, height=180)

    st.subheader("Act · selected response")
    st.markdown(f'<div class="status"><b>{status_name(action)}</b></div>', unsafe_allow_html=True)
    st.write(f"Selected action result: **{decision.get('prediction', 'Quarantined for human review')}**")
    st.caption(f"Prediction on the image entering Act: {saved['input_prediction']['class']} · softmax score {saved['input_prediction']['score']:.4f}.")
    if action == 0:
        st.caption("The input passed through unchanged to the original DenseNet-121.")
        st.write(f"Input prediction: **{saved['input_prediction']['class']}** → final prediction: **{decision['prediction']}** · final softmax score: **{decision['confidence']:.4f}**.")
    elif action == 1:
        wavelet_result = decision.get("denoised_tensor")
        if wavelet_result is not None:
            wa, wb = st.columns(2)
            with wa:
                st.image(image_array(st.session_state.adv_pixels if saved["source"] == "Generated adversarial image" else st.session_state.clean_pixels), caption="Before repair", use_container_width=True)
            with wb:
                st.image(image_array(wavelet_result), caption="After db4 level-2 BayesShrink", use_container_width=True)
            before = saved["input_prediction"]
            st.write(f"Prediction before repair: **{before['class']}** · after repair: **{decision['prediction']}** · final model score: **{decision['confidence']:.4f}**.")
    else:
        st.write("Automated output is withheld. The image is marked for human review; no reviewer or clinical assessment is represented here.")
        st.json({"unverified_model_prediction": saved["input_prediction"]["class"], "anomaly_signals": [float(x) for x in risk[:3]], "mc_variance": float(risk[3])})

    st.subheader("Session experiment history")
    history = st.session_state.setdefault("history", [])
    record = {
        "filename": uploaded.name,
        "attack": st.session_state.get("attack_meta", {}).get("attack", "None"),
        "epsilon": st.session_state.get("attack_meta", {}).get("epsilon", "—"),
        "original_prediction": baseline["class"] if baseline else "Unavailable",
        "adversarial_prediction": st.session_state.get("adv_prediction", {}).get("class", "—"),
        "S_pixel": float(risk[0]),
        "S_feature": float(risk[1]),
        "S_spatial": float(risk[2]),
        "sigma2_MC": float(risk[3]),
        "XGBoost_action": action,
        "final_action": ["Pass", "Repair", "Quarantine"][action],
        "final_prediction": decision.get("prediction", "Quarantined"),
    }
    if not history or history[-1] != record:
        history.append(record)
    st.dataframe(history, hide_index=True, use_container_width=True)
    if st.button("Clear session history"):
        st.session_state.history = []
        st.rerun()

with st.expander("Developer-only action checks"):
    st.caption("This independent action implementation check does not call or alter XGBoost. Its selected tier must not be presented as a model prediction.")
    if uploaded is not None and bundle and bundle.baseline_ready:
        test_tier = st.selectbox("Action path to execute", [0, 1, 2], format_func=lambda x: ["0 · Pass-through", "1 · Repair", "2 · Quarantine"][x], key="developer_tier")
        if st.button("Execute developer action check"):
            try:
                from src.act.mitigation import DynamicMitigationActuator, HAS_PYWT
                from src.utils.attack_utils import normalize_pixel_tensor

                if test_tier == 1 and not HAS_PYWT:
                    raise RuntimeError("PyWavelets is unavailable; refusing the source module's non-wavelet fallback for this action check.")

                test_image = st.session_state.get("adv_pixels")
                if test_image is None:
                    test_image = st.session_state.get("clean_pixels")
                actuator = DynamicMitigationActuator(bundle.classifier, normalize_pixel_tensor, CLASSES)
                test_result = actuator.execute_policy(test_tier, test_image.to(bundle.device), bundle.device, {"developer_test_only": True})
                st.info(f"Developer action check · tier {test_tier}: {test_result['action']}")
                if test_result.get("denoised_tensor") is not None:
                    st.image(image_array(test_result["denoised_tensor"]), caption="Developer-only repaired output", use_container_width=True)
            except Exception as exc:
                st.error(f"Developer action check failed: {exc}")
    else:
        st.caption("This check needs a valid upload and the original trained DenseNet checkpoint.")

st.divider()
st.header("Experimental Benchmark Reference")
st.caption("Reported research benchmark values. They describe the evaluation set and are not predictions about the current upload.")
bench_a, bench_b = st.columns(2)
with bench_a:
    st.markdown("**Baseline**")
    st.dataframe([{"Measure": "Clean accuracy", "Result": "98.76%"}, {"Measure": "Correct predictions", "Result": "878/889"}, {"Measure": "Weighted F1", "Result": "98.76%"}], hide_index=True, use_container_width=True)
    st.markdown("**FGSM**")
    st.dataframe([{"Epsilon": e, "Adversarial accuracy": a, "ASR": s} for e, a, s in [("2/255", "43.53%", "55.92%"), ("4/255", "18.45%", "81.32%"), ("8/255", "13.61%", "86.33%"), ("16/255", "13.27%", "86.67%")]], hide_index=True, use_container_width=True)
with bench_b:
    st.markdown("**PGD-20**")
    st.dataframe([{"Epsilon": e, "Adversarial accuracy": "0.00%", "ASR": "100.00%"} for e in ["2/255", "4/255", "8/255", "16/255"]], hide_index=True, use_container_width=True)
    st.markdown("**Integrated defense**")
    st.dataframe([{"Evaluation": "PGD-10, epsilon 8/255", "Safeguard rate": "97.75%"}, {"Evaluation": "Adaptive BPDA, epsilon 8/255", "Safeguard rate": "95.39%"}], hide_index=True, use_container_width=True)
st.caption("Safeguard rate = correct classification OR quarantine. These benchmark values are research references; the current run displays only values calculated from the uploaded image.")

st.markdown("---")
st.caption("Ameera Nausin · Daniya Ishteyaque | Amity School of Engineering & Technology · Amity University, Kolkata")
