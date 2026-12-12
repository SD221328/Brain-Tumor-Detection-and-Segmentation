"""
Brain Tumor Detection — Streamlit App
--------------------------------------
Upload an MRI slice -> get Tumor / Healthy + confidence, and if a tumor is
found, a segmentation overlay, severity assessment, and Grad-CAM map.

Run:
    pip install -r requirements.txt
    streamlit run streamlit_app.py
"""

import streamlit as st
import inference as inf

st.set_page_config(
    page_title="NeuroScan · MRI Tumor Detection",
    page_icon="◈",
    layout="wide",
)

# --- Minimal styling to match the clinical/dark viewer look -------------
st.markdown(
    """
    <style>
    .stApp { background-color: #0A0E17; color: #E7EBF3; }
    .block-container { padding-top: 2.5rem; max-width: 1080px; }
    h1, h2, h3 { font-weight: 600; }
    .metric-box {
        background: #10151F; border: 1px solid #1D2532; border-radius: 10px;
        padding: 14px 16px; margin-bottom: 8px;
    }
    .disclaimer {
        text-align: center; color: #7C879E; font-size: 12px; margin-top: 30px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("◈ NeuroScan")
st.caption("FLAIR / T1 · axial slice classifier — runs your BraTS-2020-trained CNN")

# --- Model status ---------------------------------------------------------
with st.spinner("Checking models…"):
    inf.get_model()
    inf.get_unet_model()
status = inf.get_model_status()

col_a, col_b = st.columns(2)
with col_a:
    if status["model_loaded"]:
        st.success("Classifier: ready")
    else:
        st.error(f"Classifier: {status['error']}")
with col_b:
    if status["segmentation_loaded"]:
        st.success("Segmentation (U-Net): ready")
    else:
        st.warning(f"Segmentation: {status['segmentation_error']}")

st.divider()

# --- Upload ---------------------------------------------------------------
uploaded = st.file_uploader(
    "Drop an MRI slice image (JPG, PNG, BMP, TIFF)",
    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
)

if uploaded is not None:
    file_bytes = uploaded.read()

    left, right = st.columns([1, 1])
    with left:
        st.image(file_bytes, caption="Uploaded slice", use_container_width=True)

    analyze = st.button("Analyze Scan", type="primary", disabled=not status["model_loaded"])

    if analyze:
        with st.spinner("Running inference…"):
            x = inf.preprocess_image(file_bytes)
            try:
                result = inf.classify(x)
            except RuntimeError as e:
                st.error(str(e))
                result = None

        if result:
            with right:
                if result["has_tumor"]:
                    st.error(f"⚠ {result['label']}")
                else:
                    st.success(f"✓ {result['label']}")
                st.metric("Confidence", f"{result['confidence']}%")
                st.progress(result["confidence"] / 100)
                st.caption(f"P(tumor) = {result['raw_probability']:.4f}")

            if result["has_tumor"]:
                st.divider()
                st.subheader("Tumor localization & severity")

                seg = inf.run_segmentation(x)
                gc = inf.run_gradcam(x)

                c1, c2, c3 = st.columns(3)

                with c1:
                    st.markdown("**Segmentation · Whole Tumor Mask**")
                    if seg:
                        st.image(seg["overlay_image"], use_container_width=True)
                        st.caption(f"Tumor region ≈ {seg['area_pct']}% of slice")
                    else:
                        st.info(status["segmentation_error"] or "Segmentation unavailable.")

                with c2:
                    st.markdown("**Grad-CAM · Model Attention**")
                    if gc:
                        st.image(gc["overlay_image"], use_container_width=True)
                        st.caption(f'Attention from layer "{gc["layer"]}"')
                    else:
                        st.info("Grad-CAM unavailable for this model.")

                with c3:
                    st.markdown("**Severity Assessment**")
                    if seg:
                        risk_colors = {
                            "Minimal": "🟢", "Low": "🟢",
                            "Moderate": "🟡",
                            "High": "🔴", "Critical": "🔴",
                        }
                        st.markdown(f"""
<div class="metric-box">
<b>Coverage</b> · {seg['area_pct']}%<br>
<b>Size class</b> · {seg['size_classification']}<br>
<b>Risk level</b> · {risk_colors.get(seg['risk_level'], '')} {seg['risk_level']}
</div>
""", unsafe_allow_html=True)
                        st.info(seg["recommendation"])
                    else:
                        st.info("Add best_unet_brats2020.h5 to model/ to enable this.")

st.markdown(
    '<p class="disclaimer">Research / educational tool only — not a medical '
    "device and not a diagnosis. Always consult a qualified radiologist or "
    "physician for clinical decisions.</p>",
    unsafe_allow_html=True,
)
