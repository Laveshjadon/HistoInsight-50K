"""
04_quantification.py
Builds a 2D Delaunay Triangulation spatial graph over segmented nuclei centroids
to compute clinical pathology metrics:
1. Tumor Cellularity (%)
2. Tumor-Infiltrating Lymphocyte (TIL) Spatial Interaction Density
3. Nuclear Pleomorphism Statistics
4. Slide-Level Risk Stratification via XGBoost (+ exact TreeSHAP feature contributions)

Usage: python src/04_quantification.py data/sample_slides/CMU-1.svs
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.spatial import Delaunay
from typing import List, Dict, Optional

NEOPLASTIC, INFLAMMATORY, STROMAL = 1, 2, 3
RISK_FEATURES = ["mean_nuclear_area_um2", "neoplastic_area_variance_um4", "tumor_cellularity_pct", "til_edge_ratio"]
RISK_MODEL_PATH = "models/risk_xgb.json"


class SpatialBiomarkerQuantifier:
    def __init__(self, mpp: float = 0.25, max_interaction_dist_um: float = 50.0):
        """
        mpp: Microns per level-0 pixel of the slide the centroids are expressed in.
        max_interaction_dist_um: Maximum biological cell-cell interaction radius (50 um = 200 px at 0.25 um/px).
        """
        self.mpp = mpp
        self.max_dist_px = max_interaction_dist_um / mpp

    def delaunay_edges(self, centroids: np.ndarray) -> np.ndarray:
        """Unique Delaunay edges (i < j) no longer than the interaction radius."""
        indptr, indices = Delaunay(centroids).vertex_neighbor_vertices
        src = np.repeat(np.arange(len(centroids)), np.diff(indptr))
        edges = np.stack([src, indices], 1)
        edges = edges[edges[:, 0] < edges[:, 1]]
        lengths = np.linalg.norm(centroids[edges[:, 0]] - centroids[edges[:, 1]], axis=1)
        return edges[lengths <= self.max_dist_px]

    def compute_spatial_metrics(self, nuclei_list: List[Dict]) -> Dict:
        total_cells = len(nuclei_list)
        if total_cells < 4:
            return {"error": "Insufficient nuclei count for Delaunay triangulation."}

        centroids = np.array([n["centroid"] for n in nuclei_list], dtype=np.float64)
        classes = np.array([n["class_id"] for n in nuclei_list], dtype=np.int32)
        areas = np.array([n["area_um2"] for n in nuclei_list])
        tumor = classes == NEOPLASTIC

        # 1. Tumor Cellularity Ratio (%)
        n_tumor = int(tumor.sum())
        tumor_cellularity_pct = round(n_tumor / total_cells * 100.0, 2)

        # 2. Delaunay graph: edges between a Neoplastic and an Inflammatory node within 50 um
        edges = self.delaunay_edges(centroids)
        ci, cj = classes[edges[:, 0]], classes[edges[:, 1]]
        til = ((ci == NEOPLASTIC) & (cj == INFLAMMATORY)) | ((ci == INFLAMMATORY) & (cj == NEOPLASTIC))
        tumor_tumor = (ci == NEOPLASTIC) & (cj == NEOPLASTIC)

        return {
            "total_segmented_nuclei": total_cells,
            "neoplastic_nuclei_count": n_tumor,
            "lymphocyte_nuclei_count": int((classes == INFLAMMATORY).sum()),
            "stromal_nuclei_count": int((classes == STROMAL).sum()),
            "tumor_cellularity_pct": tumor_cellularity_pct,
            "delaunay_edges": int(len(edges)),
            "delaunay_tumor_til_edges": int(til.sum()),
            "delaunay_tumor_tumor_edges": int(tumor_tumor.sum()),
            # 3. TIL edge ratio: tumor-lymphocyte edges / all edges within the interaction radius
            "til_edge_ratio": round(float(til.sum()) / max(1, len(edges)), 4),
            # 4. Nuclear morphometry / pleomorphism
            "mean_nuclear_area_um2": round(float(areas.mean()), 2),
            "std_nuclear_area_um2": round(float(areas.std()), 2),
            "neoplastic_area_variance_um4": round(float(areas[tumor].var()) if n_tumor > 1 else 0.0, 2),
            "mean_eccentricity": round(float(np.mean([n["eccentricity"] for n in nuclei_list])), 4),
            "mean_solidity": round(float(np.mean([n["solidity"] for n in nuclei_list])), 4),
        }


def train_risk_model(csv_path: str, label_col: str = "high_risk") -> None:
    """
    Trains the slide-level XGBoost risk model from a CSV with one row per slide: the RISK_FEATURES columns
    (from compute_spatial_metrics) plus a binary outcome label, e.g. from TCGA clinical data.
    """
    df = pd.read_csv(csv_path)
    model = xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8)
    model.fit(df[RISK_FEATURES], df[label_col])
    model.save_model(RISK_MODEL_PATH)


def score_risk(metrics: Dict, model_path: str = RISK_MODEL_PATH) -> Optional[Dict]:
    """Risk probability + per-feature SHAP contributions (log-odds), or None if no model is trained."""
    if not os.path.exists(model_path):
        return None
    booster = xgb.Booster()
    booster.load_model(model_path)
    dm = xgb.DMatrix(pd.DataFrame([[metrics[f] for f in RISK_FEATURES]], columns=RISK_FEATURES))
    contribs = booster.predict(dm, pred_contribs=True)[0]  # exact TreeSHAP; last column is the bias term
    return {
        "risk_score": round(float(booster.predict(dm)[0]), 4),
        "shap": {f: round(float(v), 4) for f, v in zip(RISK_FEATURES, contribs[:-1])},
    }


def plot_cell_graph(slide, nuclei_list: List[Dict], x0: int, y0: int, size: int, mpp: float, out_path: str) -> None:
    """Delaunay cell graph on one tumor region: red = neoplastic, blue = lymphocytes, green = tumor-immune edges."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sub = [n for n in nuclei_list if x0 <= n["centroid"][0] < x0 + size and y0 <= n["centroid"][1] < y0 + size]
    pts = np.array([n["centroid"] for n in sub]) - [x0, y0]
    cls = np.array([n["class_id"] for n in sub])
    edges = SpatialBiomarkerQuantifier(mpp=mpp).delaunay_edges(pts)
    img = slide.read_region((x0, y0), 0, (size, size)).convert("RGB")

    fig, ax = plt.subplots(figsize=(8, 8), dpi=120)
    ax.imshow(img)
    for i, j in edges:
        til = {cls[i], cls[j]} == {NEOPLASTIC, INFLAMMATORY}
        ax.plot(*pts[[i, j]].T, color="lime" if til else "white", lw=1.6 if til else 0.5, alpha=0.9 if til else 0.5)
    colors = {NEOPLASTIC: "red", INFLAMMATORY: "blue", STROMAL: "gray"}
    ax.scatter(pts[:, 0], pts[:, 1], s=14, c=[colors.get(c, "orange") for c in cls], edgecolors="white", linewidths=0.4)
    ax.set_title("Delaunay cell graph (red: neoplastic, blue: lymphocyte, green: tumor-immune edge <= 50 um)", fontsize=8)
    ax.axis("off")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    import openslide

    slide_path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_slides/CMU-1.svs"
    slide = openslide.OpenSlide(slide_path)
    mpp = float(slide.properties.get(openslide.PROPERTY_NAME_MPP_X, 0.25))
    prefix = os.path.join("data/outputs", os.path.splitext(os.path.basename(slide_path))[0])
    with open(f"{prefix}_nuclei.json", encoding="utf-8") as f:
        nuclei = json.load(f)  # written by 03_nuclei_seg.py

    metrics = SpatialBiomarkerQuantifier(mpp=mpp).compute_spatial_metrics(nuclei)
    metrics["xgboost_risk"] = score_risk(metrics)
    with open(f"{prefix}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))

    # Plot the cell graph of the ROI with the most nuclei (ROI origins lie on a tile_size_level0 grid).
    with open(f"{prefix}_tumor_rois.json", encoding="utf-8") as f:
        size = json.load(f)["tile_size_level0"]
    cx = np.array([n["centroid"] for n in nuclei])
    keys, counts = np.unique((cx // size).astype(int), axis=0, return_counts=True)
    bx, by = keys[counts.argmax()] * size
    plot_cell_graph(slide, nuclei, int(bx), int(by), size, mpp, f"{prefix}_cell_graph.png")
