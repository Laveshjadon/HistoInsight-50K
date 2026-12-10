"""
pipeline.py
Runs the four analysis stages on one slide and writes everything under the output folder.
The API calls this from a background job; it can also be used from a script.
"""

import os
import sys
import json
import importlib
from typing import Callable, Optional

import numpy as np
import openslide

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# The stage files start with a digit, so they can't be imported with a normal `import` statement.
pre = importlib.import_module("01_preprocessing")
det = importlib.import_module("02_tumor_detect")
seg = importlib.import_module("03_nuclei_seg")
quant = importlib.import_module("04_quantification")

TUMOR_WEIGHTS = "models/tumor_seg_10x.pth"


def output_prefix(output_dir: str, slide_file: str) -> str:
    return os.path.join(output_dir, os.path.splitext(slide_file)[0])


def run_pipeline(
    path: str,
    output_dir: str,
    max_rois: int = 100,
    progress: Optional[Callable[[str], None]] = None,
) -> dict:
    """Stages 1-4 on one slide. `progress` gets a short status string whenever a stage starts."""
    say = progress or (lambda _msg: None)
    prefix = output_prefix(output_dir, os.path.basename(path))

    say("Indexing tissue tiles")
    wsi = pre.WSIPreprocessor(path)
    ds = max(1, round(det.target_downsample(wsi.slide)))
    tile_level0 = wsi.tile_size * ds
    index_stats = wsi.index_valid_tiles(target_downsample=ds)
    coords = wsi.quadtree.query_region(wsi.quadtree.boundary)
    pre.plot_preprocessing_figure(path, f"{prefix}_preprocessing.png")

    say("Scoring tiles for tumor at 10x")
    detector = det.CoarseTumorDetector(weights_path=TUMOR_WEIGHTS)
    stage1 = detector.filter_tumor_rois(wsi.slide, coords, pre.MacenkoStainNormalizer())
    detector.save_heatmap(wsi.slide, stage1["heatmap_scores"], tile_level0, prefix)
    with open(f"{prefix}_tumor_rois.json", "w", encoding="utf-8") as f:
        json.dump({**index_stats, **stage1, "tile_size_level0": tile_level0}, f)

    # Only the highest-scoring tumor tiles go to the (slow) 40x stage.
    rois = sorted(stage1["tumor_rois"], key=lambda r: -r[2])[: max_rois or None]
    say(f"Segmenting nuclei at 40x ({len(rois)} regions)")
    segmenter = seg.HighResNucleiSegmenter()
    nuclei = segmenter.segment_rois(wsi.slide, rois, tile_level0)
    segmenter.export_to_geojson(nuclei, f"{prefix}_nuclei.geojson")

    say("Computing spatial biomarkers")
    mpp = float(wsi.slide.properties.get(openslide.PROPERTY_NAME_MPP_X, 0.25))
    metrics = quant.SpatialBiomarkerQuantifier(mpp=mpp).compute_spatial_metrics(nuclei)
    metrics["xgboost_risk"] = quant.score_risk(metrics) if "error" not in metrics else None
    with open(f"{prefix}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    if "error" not in metrics:
        # Draw the cell graph for the region holding the most nuclei.
        cells = np.array([n["centroid"] for n in nuclei])
        keys, counts = np.unique((cells // tile_level0).astype(int), axis=0, return_counts=True)
        bx, by = keys[counts.argmax()] * tile_level0
        quant.plot_cell_graph(wsi.slide, nuclei, int(bx), int(by), tile_level0, mpp, f"{prefix}_cell_graph.png")

    # Share of candidate tiles that never reached the 40x stage (background plus non-tumor tissue).
    total = max(1, index_stats["total_candidate_tiles"])
    tiles_pruned_pct = round((1 - len(rois) / total) * 100, 2)
    return {"metrics": metrics, "tiles_pruned_pct": tiles_pruned_pct, "segmented_rois": len(rois), **index_stats}
