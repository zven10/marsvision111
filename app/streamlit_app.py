"""MarsVision-AI — NASA-mission-control style Streamlit dashboard.

Run with:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# Make src/ importable when Streamlit runs this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from marsvision.config import load_config                       # noqa: E402
from marsvision.detection.detector import CraterDetector        # noqa: E402
from marsvision.analysis.statistics import compute_statistics   # noqa: E402
from marsvision.analysis.heatmap import density_heatmap, colorize_heatmap  # noqa: E402
from marsvision.analysis.terrain import classify_terrain        # noqa: E402
from marsvision.analysis.summary import generate_summary        # noqa: E402
from marsvision.utils.viz import draw_detections                # noqa: E402

# ---------------------------------------------------------------------------
# Page + theme
# ---------------------------------------------------------------------------
st.set_page_config(page_title="MarsVision AI", page_icon="🛰️", layout="wide")

# NASA mission-control-ish dark theme via injected CSS.
st.markdown(
    """
    <style>
      .stApp { background: radial-gradient(circle at 20% 10%, #1a0e0a 0%, #0b0a0f 60%); }
      h1, h2, h3 { color: #ff7b54 !important; font-family: 'Trebuchet MS', sans-serif; }
      .metric-card { background: rgba(255,123,84,0.08); border: 1px solid #ff7b54;
                     border-radius: 12px; padding: 14px; text-align: center; }
      .metric-value { font-size: 30px; font-weight: 700; color: #ffd6a5; }
      .metric-label { font-size: 13px; color: #c9c9c9; letter-spacing: 1px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading detector…")
def get_detector(weights: str, conf: float, iou: float, imgsz: int):
    """Cache the model so it loads once, not on every interaction."""
    return CraterDetector(weights=weights, conf=conf, iou=iou, imgsz=imgsz)


def metric_card(label: str, value: str) -> str:
    return (f'<div class="metric-card"><div class="metric-value">{value}</div>'
            f'<div class="metric-label">{label}</div></div>')


def main() -> None:
    cfg = load_config()

    st.title("🛰️ MarsVision AI — Crater Detection & Exploration")
    st.caption("Upload a Mars satellite image. The AI detects craters, measures them, "
               "and produces a scientific summary.")

    # ---- Sidebar controls (mission parameters) ----
    with st.sidebar:
        st.header("⚙️ Mission Parameters")
        conf = st.slider("Confidence threshold", 0.05, 0.95, float(cfg.detection.conf_threshold), 0.05)
        iou = st.slider("NMS IoU threshold", 0.1, 0.9, float(cfg.detection.iou_threshold), 0.05)
        mpp = st.number_input("Metres per pixel (GSD)", 0.1, 1000.0,
                              float(cfg.scale.meters_per_pixel), 0.1,
                              help="CTX ≈ 6 m/px, THEMIS ≈ 100 m/px")
        sigma = st.slider("Heatmap smoothing (σ px)", 5, 100, 25, 5)
        use_llm = st.toggle("LLM summary (needs ANTHROPIC_API_KEY)", value=bool(cfg.summary.use_llm))

    uploaded = st.file_uploader("Upload Mars image", type=["jpg", "jpeg", "png", "tif", "tiff"])
    if uploaded is None:
        st.info("⬆️ Upload a Mars surface image to begin analysis.")
        return

    # Decode the uploaded bytes into an RGB numpy array.
    file_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
    img = cv2.cvtColor(cv2.imdecode(file_bytes, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    # ---- Run the pipeline ----
    detector = get_detector(cfg.paths.weights, conf, iou, cfg.detection.imgsz)
    detector.conf, detector.iou = conf, iou  # apply live slider values
    with st.spinner("Scanning surface for impact craters…"):
        detections = detector.detect(img)
        stats = compute_statistics(detections, img.shape, mpp)
        terrain, terrain_scores = classify_terrain(img, stats.total_craters)
        summary = generate_summary(stats, terrain, use_llm=use_llm, model=cfg.summary.model)

    # ---- Top metric row ----
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.markdown(metric_card("TOTAL CRATERS", f"{stats.total_craters}"), unsafe_allow_html=True)
    c2.markdown(metric_card("AVG DIAMETER", f"{stats.avg_diameter_m:.0f} m"), unsafe_allow_html=True)
    c3.markdown(metric_card("LARGEST", f"{stats.max_diameter_m:.0f} m"), unsafe_allow_html=True)
    c4.markdown(metric_card("DENSITY /km²", f"{stats.crater_density_per_km2:.1f}"), unsafe_allow_html=True)
    c5.markdown(metric_card("TERRAIN", terrain.upper()), unsafe_allow_html=True)

    st.divider()

    # ---- Image tabs ----
    tab1, tab2, tab3, tab4 = st.tabs(["🔍 Detections", "🌡️ Density Heatmap",
                                      "📊 Statistics", "🪐 Terrain"])

    with tab1:
        left, right = st.columns(2)
        left.image(img, caption="Original", use_container_width=True)
        annotated = draw_detections(img, detections, meters_per_pixel=mpp)
        right.image(annotated, caption=f"{stats.total_craters} craters detected",
                    use_container_width=True)

    with tab2:
        density = density_heatmap(detections, img.shape, sigma=sigma)
        overlay = colorize_heatmap(density, img, alpha=0.55)
        st.image(overlay, caption="Crater-density heatmap (red = high impact density)",
                 use_container_width=True)

    with tab3:
        if stats.diameters_m:
            df = pd.DataFrame({"diameter_m": stats.diameters_m})
            fig = px.histogram(df, x="diameter_m", nbins=20,
                               title="Crater size–frequency distribution",
                               labels={"diameter_m": "Diameter (m)"},
                               color_discrete_sequence=["#ff7b54"])
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                              font_color="#eee")
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(df.describe().T, use_container_width=True)
        else:
            st.warning("No craters detected to plot.")

    with tab4:
        st.subheader(f"Dominant terrain: **{terrain}**")
        tdf = pd.DataFrame({"terrain": list(terrain_scores), "score": list(terrain_scores.values())})
        fig = px.bar(tdf, x="terrain", y="score", color="score",
                     color_continuous_scale="Oranges", title="Terrain classification scores")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font_color="#eee")
        st.plotly_chart(fig, use_container_width=True)

    # ---- Scientific summary ----
    st.divider()
    st.subheader("🧬 AI Scientific Summary")
    st.markdown(summary)

    # ---- Download annotated result ----
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
    if ok:
        st.download_button("⬇️ Download annotated image", buf.tobytes(),
                           file_name="marsvision_detections.jpg", mime="image/jpeg")


if __name__ == "__main__":
    main()
