"""
eval_camelyon_slide.py
Scores the Stage 1 tumor heatmap / pruning gate of 02_tumor_detect.py against a CAMELYON16 expert
annotation (ASAP XML, level-0 polygons; groups _0/_1 are tumor, _2 are non-tumor exclusions).
A 10x tile counts as tumor when >= 10% of its area is annotated tumor.

Usage: python src/eval_camelyon_slide.py data/sample_slides/test_001.tif data/annotations/test_001.xml
"""

import os
import sys
import json
import xml.etree.ElementTree as ET
import cv2
import numpy as np
import openslide
from sklearn.metrics import roc_auc_score


def annotation_mask(xml_path: str, shape, downsample: float) -> np.ndarray:
    tumor = np.zeros(shape, dtype=np.uint8)
    excluded = np.zeros(shape, dtype=np.uint8)
    for ann in ET.parse(xml_path).getroot().iter("Annotation"):
        pts = sorted(ann.iter("Coordinate"), key=lambda c: int(c.get("Order")))
        poly = np.array([[float(c.get("X")), float(c.get("Y"))] for c in pts]) / downsample
        target = excluded if ann.get("PartOfGroup") == "_2" else tumor
        cv2.fillPoly(target, [np.round(poly).astype(np.int32)], 1)
    return tumor & (1 - excluded)


def main():
    slide_path, xml_path = sys.argv[1], sys.argv[2]
    slide = openslide.OpenSlide(slide_path)
    level = slide.get_best_level_for_downsample(32)  # same thumbnail level as the 02 heatmap
    ds = slide.level_downsamples[level]
    w, h = slide.level_dimensions[level]
    mask = annotation_mask(xml_path, (h, w), ds)

    prefix = os.path.join("data/outputs", os.path.splitext(os.path.basename(slide_path))[0])
    with open(f"{prefix}_tumor_rois.json", encoding="utf-8") as f:
        stage1 = json.load(f)
    t = max(1, int(round(stage1["tile_size_level0"] / ds)))
    scores, labels = [], []
    for x0, y0, p in stage1["heatmap_scores"]:
        tx, ty = int(x0 / ds), int(y0 / ds)
        labels.append(mask[ty : ty + t, tx : tx + t].mean() >= 0.10)
        scores.append(p)
    scores, labels = np.array(scores), np.array(labels)
    kept = scores > 0.65
    print(json.dumps({
        "tissue_tiles": int(len(scores)),
        "annotated_tumor_tiles": int(labels.sum()),
        "tile_auc": round(float(roc_auc_score(labels, scores)), 4),
        "tumor_tiles_kept_pct (sensitivity)": round(float(kept[labels].mean() * 100), 2),
        "normal_tiles_pruned_pct (specificity)": round(float((~kept[~labels]).mean() * 100), 2),
        "tissue_tiles_pruned_pct": round(float((~kept).mean() * 100), 2),
    }, indent=2))


if __name__ == "__main__":
    main()
