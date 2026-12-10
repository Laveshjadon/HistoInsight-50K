"""
dashboard.py
Streamlit frontend for HistoInsight-50K. It only talks to the FastAPI backend over HTTP.

Run: uvicorn src.app:app --port 8000      (backend)
     streamlit run src/dashboard.py       (frontend)
"""

import os
import time
from urllib.parse import quote

import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

DEFAULT_API = os.getenv("HISTOINSIGHT_API", "http://127.0.0.1:8000")

st.set_page_config(page_title="HistoInsight-50K", page_icon="🔬", layout="wide")


def api(method: str, path: str, **kwargs):
    resp = requests.request(method, f"{st.session_state.api_url}{path}", timeout=30, **kwargs)
    resp.raise_for_status()
    return resp.json()


def run_analysis(slide: str, max_rois: int) -> None:
    """Queues a job and follows it until it finishes, showing the stage the backend is on."""
    job = api("POST", f"/api/v1/analyze/{quote(slide)}", params={"max_rois": max_rois})
    with st.status(f"Analyzing {slide}", expanded=True) as box:
        while job["status"] in ("queued", "running"):
            box.update(label=f"{job['status'].capitalize()}: {job['stage']}")
            time.sleep(3)
            job = api("GET", f"/api/v1/jobs/{job['job_id']}")
        if job["status"] == "done":
            box.update(label=f"Done in {job['inference_time_ms'] / 1000:.0f} s (audit #{job['audit_id']})", state="complete")
        else:
            box.update(label="Analysis failed", state="error")
            st.error(job.get("error", "Unknown error"))


def show_image(results: dict, key: str, caption: str) -> None:
    if key in results:
        st.image(f"{st.session_state.api_url}{results[key]}", caption=caption, width="stretch")
    else:
        st.caption(f"{caption}: not generated for this slide")


# ---- sidebar: backend connection, slide choice and the run button
st.sidebar.title("HistoInsight-50K")
st.sidebar.caption("Gigapixel tumor detection and nuclei quantification")
st.session_state.api_url = st.sidebar.text_input("Backend URL", DEFAULT_API).rstrip("/")

try:
    slides = api("GET", "/api/v1/slides")
except requests.RequestException:
    st.error(f"Cannot reach the backend at {st.session_state.api_url}. Start it with: uvicorn src.app:app --port 8000")
    st.stop()

if not slides:
    st.warning("No slides found. Put a .svs / .tif file in data/sample_slides/.")
    st.stop()

wanted = st.query_params.get("slide")  # e.g. http://localhost:8501/?slide=test_001.tif
slide = st.sidebar.selectbox("Slide", slides, index=slides.index(wanted) if wanted in slides else 0)
max_rois = st.sidebar.slider("Max 40x regions", 10, 300, 100, 10, help="More regions means more nuclei but a longer run.")
if st.sidebar.button("Run analysis", type="primary", width="stretch"):
    run_analysis(slide, max_rois)

results = api("GET", f"/api/v1/slides/{quote(slide)}/results")

# ---- main area
overview, viewer, audit = st.tabs(["Overview", "Slide viewer", "Audit log"])

with overview:
    if not results["analyzed"]:
        st.info("This slide has not been analyzed yet. Press **Run analysis** in the sidebar (a full run takes several minutes).")
    else:
        m, s = results["metrics"], results["stage1"]
        if "error" in m:
            st.warning(m["error"])
        else:
            c = st.columns(4)
            c[0].metric("Nuclei segmented", f"{m['total_segmented_nuclei']:,}")
            c[1].metric("Tumor cellularity", f"{m['tumor_cellularity_pct']}%")
            c[2].metric("TIL edge ratio", m["til_edge_ratio"], help="Share of Delaunay edges (<= 50 um) joining a tumor cell and a lymphocyte.")
            risk = m.get("xgboost_risk")
            c[3].metric("Risk score", f"{risk['risk_score']:.2f}" if risk else "n/a", help="Needs a trained XGBoost model (outcome labels).")

        c = st.columns(3)
        c[0].metric("Tumor tiles kept", f"{s['retained_40x_tumor_rois']} / {s['evaluated_10x_tiles']}")
        c[1].metric("Compute saved at 40x", f"{s['stage2_compute_saved_pct']}%")
        c[2].metric("Slide size", f"{s['slide_dimensions'][0]:,} x {s['slide_dimensions'][1]:,} px")

        left, right = st.columns(2)
        with left:
            show_image(results, "overlay_url", "Tumor probability overlay (10x)")
            show_image(results, "preprocessing_url", "Tissue mask and stain normalization")
        with right:
            show_image(results, "cell_graph_url", "Delaunay cell graph (red: tumor, blue: lymphocyte, green: tumor-immune edge)")
            if "error" not in m:
                st.dataframe(
                    pd.DataFrame({"feature": list(m), "value": [str(v) for v in m.values()]}),
                    hide_index=True, width="stretch",
                )

with viewer:
    st.caption("Drag to pan, scroll to zoom. Nuclei contours appear once you zoom in.")
    components.iframe(f"{st.session_state.api_url}/?slide={quote(slide)}", height=700)

with audit:
    logs = api("GET", "/api/v1/audit-logs", params={"limit": 100})
    if logs:
        st.dataframe(pd.DataFrame(logs), hide_index=True, width="stretch")
    else:
        st.info("No analyses recorded yet.")
