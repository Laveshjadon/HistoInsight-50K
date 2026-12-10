"""
HistoInsight-50K demo for Streamlit Community Cloud.

The full project analyses gigapixel slides through a FastAPI backend and needs a GPU, which a free
hosting plan can't provide. This demo runs the real trained nuclei model (stage 3) on CPU on a small
tissue image, and shows the results of the full pipeline from the README.

Run locally:  streamlit run demo/streamlit_app.py
Deploy:       Streamlit Community Cloud, main file path = demo/streamlit_app.py
"""

import os
import sys
import time
import importlib

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from scipy import ndimage as ndi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
IMAGES = os.path.join(ROOT, "docs", "images")
SAMPLE = os.path.join(ROOT, "demo", "sample_patch.jpg")
WEIGHTS = os.path.join(ROOT, "models", "nuclei_seg_40x.pth")
MAX_SIDE = 1024  # keeps CPU inference to a few seconds

st.set_page_config(page_title="HistoInsight-50K demo", page_icon="🔬", layout="wide")


@st.cache_resource(show_spinner="Loading the trained nuclei model...")
def load_models():
    """Stage files start with a digit, so they're imported by name. Cached: loaded once per server."""
    pre = importlib.import_module("01_preprocessing")
    seg = importlib.import_module("03_nuclei_seg")
    model = seg.HighResNucleiSegmenter(weights_path=WEIGHTS, device="cpu", tta=False)
    return pre, seg, model


def prepare(img: np.ndarray) -> np.ndarray:
    """RGB uint8, longest side at most MAX_SIDE."""
    h, w = img.shape[:2]
    if max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(img)


def segment(model, img: np.ndarray, tta: bool):
    """The model needs sides divisible by 32: pad by reflection, segment, crop back."""
    h, w = img.shape[:2]
    ph, pw = (-h) % 32, (-w) % 32
    padded = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
    model.tta = tta
    inst, classes = model.segment_patch(padded)
    inst = inst[:h, :w]
    present = set(np.unique(inst)) - {0}
    return inst, {k: v for k, v in classes.items() if k in present}


def draw_outlines(img: np.ndarray, inst: np.ndarray, classes: dict, cell_classes: dict) -> np.ndarray:
    out = img.copy()
    for label, sl in enumerate(ndi.find_objects(inst), start=1):
        if sl is None or label not in classes:
            continue
        mask = (inst[sl] == label).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        color = tuple(int(c) for c in cell_classes[classes[label]]["color"])
        cv2.drawContours(out[sl], contours, -1, color, 2)
    return out


# ---------------------------------------------------------------- page
st.title("🔬 HistoInsight-50K")
st.caption("Tumor detection and nuclei segmentation for gigapixel pathology slides · "
           "[GitHub](https://github.com/Laveshjadon/HistoInsight-50K)")

demo_tab, how_tab, results_tab = st.tabs(["Live nuclei demo", "How it works", "Results"])

with demo_tab:
    st.markdown(
        "This runs the project's **trained nuclei model** (ResNet34 U-Net + watershed) on a small tissue image, "
        "on CPU. The full pipeline works on whole slides of ~50,000 x 50,000 px with a GPU; see *How it works*."
    )
    left, right = st.columns([1, 2])
    with left:
        source = st.radio("Image", ["Sample tissue patch", "Upload my own"], horizontal=True)
        upload = None
        if source == "Upload my own":
            upload = st.file_uploader("H&E tissue image at ~40x (PNG or JPG)", type=["png", "jpg", "jpeg"])
            st.caption(f"Larger images are shrunk to {MAX_SIDE} px on the longest side. "
                       "Best results at 40x, where an immune cell is about 25-30 px across.")
        norm = st.selectbox("Color normalization", ["None", "Macenko", "HSV brightness"])
        tta = st.checkbox("Test-time augmentation (4 flips, slower, slightly better)")
        run = st.button("Find nuclei", type="primary", width="stretch")

    if source == "Sample tissue patch":
        image = np.array(Image.open(SAMPLE).convert("RGB"))
        st.caption("Sample: a lymph node tissue patch from the project's own figure (CAMELYON16 slide test_001).")
    elif upload is not None:
        image = np.array(Image.open(upload).convert("RGB"))
    else:
        image = None

    if image is not None:
        image = prepare(image)
        if run:
            pre, seg, model = load_models()
            if norm == "Macenko":
                image = pre.MacenkoStainNormalizer().normalize(image)
            elif norm == "HSV brightness":
                image = pre.HSVNormalizer().normalize(image)
            t0 = time.perf_counter()
            with st.spinner("Segmenting nuclei on CPU..."):
                inst, classes = segment(model, image, tta)
            seconds = time.perf_counter() - t0

            counts = pd.Series([seg.CELL_CLASSES[c]["name"] for c in classes.values()]).value_counts()
            total = int(counts.sum())
            with right:
                a, b = st.columns(2)
                a.image(image, caption="Input", width="stretch")
                b.image(draw_outlines(image, inst, classes, seg.CELL_CLASSES),
                        caption="Nuclei found, colored by type", width="stretch")
            m1, m2, m3 = st.columns(3)
            m1.metric("Nuclei found", total)
            m2.metric("Tumor cells (neoplastic)", f"{100 * counts.get('Neoplastic', 0) / max(1, total):.1f}%")
            m3.metric("Time on CPU", f"{seconds:.1f} s")
            legend = pd.DataFrame({
                "Cell type": [v["name"] for v in seg.CELL_CLASSES.values()],
                "Color": ["red", "blue", "green", "yellow", "pink"],
                "Count": [int(counts.get(v["name"], 0)) for v in seg.CELL_CLASSES.values()],
            })
            st.dataframe(legend, hide_index=True)
        else:
            with right:
                st.image(image, caption="Input (press Find nuclei)", width="stretch")
    else:
        with right:
            st.info("Upload an image to start.")

with how_tab:
    st.markdown(
        "A slide is too big to process at full zoom, so the pipeline works **coarse to fine**: "
        "look at low zoom first, then zoom in only where the tumor is."
    )
    st.image(os.path.join(IMAGES, "pipeline.jpg"), width="stretch")
    st.markdown(
        "1. **Find the tissue:** HSV + Otsu mask removes empty glass; Macenko normalization evens out stain colors.\n"
        "2. **Tumor scan at 10x:** a fast MobileNetV2 U-Net scores every tile; only likely tumor goes on (~90% skipped).\n"
        "3. **Nuclei at 40x:** a ResNet34 U-Net predicts nuclei, cell types and distance maps; watershed splits touching nuclei.\n"
        "4. **Cells to numbers:** a Delaunay graph gives tumor cellularity and how close immune cells sit to tumor cells.\n"
        "5. **App:** FastAPI backend, Streamlit dashboard, audit log, Docker."
    )
    st.image(os.path.join(IMAGES, "preprocessing.jpg"), caption="Step 1: slide, tissue mask, raw vs normalized patch",
             width="stretch")
    c1, c2 = st.columns(2)
    c1.image(os.path.join(IMAGES, "tumor_heatmap.jpg"),
             caption="Step 2: tumor heatmap; green line = pathologist's outline", width="stretch")
    c2.image(os.path.join(IMAGES, "cell_graph.jpg"),
             caption="Step 4: red = tumor, blue = immune cells, green = close pairs", width="stretch")

with results_tab:
    st.markdown("Tested on CAMELYON16 slide **test_001** (86,016 x 89,600 px), never seen during training.")
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Tumor detection AUC", "0.998")
    r2.metric("Tissue skipped before 40x", "90.5%")
    r3.metric("Nuclei found", "26,340")
    r4.metric("Nuclei model bPQ", "0.555", "+0.130 vs v1")
    st.image(os.path.join(IMAGES, "validation.jpg"), width="stretch")
    st.markdown(
        "**Why a 2D U-Net and not a 3D V-Net?** A slide is one flat section, and on synthetic inputs V-Net needed "
        "**2.7x the parameters** and **~1.8x the CPU time per voxel**. (Cost only; accuracy was not compared.)\n\n"
        "**Limitations:** the nuclei model is below published HoVer-Net (0.555 vs ~0.66 bPQ), slide results come "
        "from one slide, and the tumor model only knows lymph node metastases."
    )
