"""
02_tumor_detect.py
Scans valid 10x tissue tiles using a lightweight MobileNetV2-UNet semantic segmentation
model, builds a whole-slide Tumor Probability Heatmap, and prunes normal stroma tiles.

Usage: python src/02_tumor_detect.py data/sample_slides/CMU-1.svs [--normalization macenko|hsv]
"""

import os
import sys
import json
import argparse
import importlib
import cv2
import torch
import numpy as np
import openslide
from typing import List, Tuple, Dict
import segmentation_models_pytorch as smp

TARGET_MPP_10X = 1.0  # PCam training patches are ~0.97 um/px


def target_downsample(slide: openslide.OpenSlide) -> float:
    """Level-0 downsample that yields ~10x, from the slide's own microns-per-pixel."""
    mpp = float(slide.properties.get(openslide.PROPERTY_NAME_MPP_X, 0.25))
    return max(1.0, TARGET_MPP_10X / mpp)


class CoarseTumorDetector:
    def __init__(self, weights_path: str = None, threshold: float = 0.65, device: str = None, tile_size: int = 256):
        self.threshold = threshold
        self.tile_size = tile_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Lightweight MobileNetV2 U-Net for fast 10x tile evaluation
        self.model = smp.Unet(
            encoder_name="mobilenet_v2",
            encoder_weights=None if weights_path else "imagenet",
            in_channels=3,
            classes=1,
            activation=None,
        ).to(self.device)

        if weights_path:
            self.model.load_state_dict(torch.load(weights_path, map_location=self.device))
        self.model.eval()

    @torch.no_grad()
    def predict_tile_batch(self, tiles_rgb: List[np.ndarray]) -> List[float]:
        """
        Runs batch inference on 256x256 RGB tiles and returns P(Tumor) per tile.
        """
        batch = np.stack(tiles_rgb, axis=0).astype(np.float32) / 255.0
        # Normalize with ImageNet mean/std
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        batch = (batch - mean) / std
        tensor = torch.from_numpy(batch).permute(0, 3, 1, 2).to(self.device)

        # 8-way dihedral test-time augmentation (PCam test AUC 0.963 -> 0.967)
        probs = 0
        for k in range(8):
            t = torch.rot90(tensor, k % 4, (2, 3))
            t = t.flip(3) if k >= 4 else t
            p = torch.sigmoid(self.model(t))
            p = p.flip(3) if k >= 4 else p
            probs = probs + torch.rot90(p, -(k % 4), (2, 3)) / 8
        # Spatial 90th-percentile tumor probability, same score the training script validates
        tile_scores = torch.quantile(probs.view(probs.size(0), -1), 0.90, dim=1)
        return tile_scores.cpu().numpy().tolist()

    def read_10x_tile(self, slide: openslide.OpenSlide, x0: int, y0: int, ds: float) -> np.ndarray:
        """Reads a tile_size x tile_size 10x tile whose top-left is (x0, y0) in level-0 coordinates."""
        level = slide.get_best_level_for_downsample(ds)
        size = int(round(self.tile_size * ds / slide.level_downsamples[level]))
        region = np.array(slide.read_region((x0, y0), level, (size, size)).convert("RGB"))
        if size != self.tile_size:
            region = cv2.resize(region, (self.tile_size, self.tile_size), interpolation=cv2.INTER_AREA)
        return region

    def filter_tumor_rois(
        self,
        slide: openslide.OpenSlide,
        valid_coords: List[Tuple[int, int, float]],
        normalizer,
        batch_size: int = 32,
    ) -> Dict:
        """
        Evaluates valid 10x tiles and retains only high-probability tumor regions (P > threshold)
        for downstream 40x nuclei instance segmentation.
        """
        ds = target_downsample(slide)
        all_scored_coords: List[Tuple[int, int, float]] = []

        for start in range(0, len(valid_coords), batch_size):
            chunk = valid_coords[start : start + batch_size]
            imgs = [normalizer.normalize(self.read_10x_tile(slide, x0, y0, ds)) for x0, y0, _ in chunk]
            for (x0, y0, _), score in zip(chunk, self.predict_tile_batch(imgs)):
                all_scored_coords.append((x0, y0, round(float(score), 4)))

        high_prob_tumor_coords = [c for c in all_scored_coords if c[2] > self.threshold]
        pruned_ratio = 1.0 - (len(high_prob_tumor_coords) / max(1, len(valid_coords)))
        return {
            "evaluated_10x_tiles": len(valid_coords),
            "retained_40x_tumor_rois": len(high_prob_tumor_coords),
            "stage2_compute_saved_pct": round(pruned_ratio * 100.0, 2),
            "tumor_rois": high_prob_tumor_coords,
            "heatmap_scores": all_scored_coords,
        }

    def save_heatmap(
        self, slide: openslide.OpenSlide, scored: List[Tuple[int, int, float]], tile_level0: int, out_prefix: str
    ) -> None:
        """Stitches tile probabilities onto the ~32x-downsampled thumbnail level and saves heatmap + overlay PNGs."""
        level = slide.get_best_level_for_downsample(32)  # same thumbnail level as 01_preprocessing.thumbnail_level
        thumb = np.array(slide.read_region((0, 0), level, slide.level_dimensions[level]).convert("RGB"))
        ds = slide.level_downsamples[level]
        heat = np.zeros(thumb.shape[:2], dtype=np.float32)
        scored_mask = np.zeros(thumb.shape[:2], dtype=bool)
        t = max(1, int(round(tile_level0 / ds)))
        for x0, y0, p in scored:
            tx, ty = int(x0 / ds), int(y0 / ds)
            heat[ty : ty + t, tx : tx + t] = p
            scored_mask[ty : ty + t, tx : tx + t] = True

        color = cv2.cvtColor(cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        overlay = thumb.copy()
        overlay[scored_mask] = (0.5 * thumb[scored_mask] + 0.5 * color[scored_mask]).astype(np.uint8)
        # Alpha channel: tiles that were never scored stay see-through, so the viewer shows the slide underneath.
        bgra = np.dstack([cv2.cvtColor(color, cv2.COLOR_RGB2BGR), scored_mask.astype(np.uint8) * 255])
        cv2.imwrite(f"{out_prefix}_tumor_heatmap.png", bgra)
        cv2.imwrite(f"{out_prefix}_tumor_overlay.png", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("slide", nargs="?", default="data/sample_slides/CMU-1.svs")
    ap.add_argument("--normalization", choices=["macenko", "hsv"], default="macenko")
    args = ap.parse_args()
    slide_path = args.slide
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    pre = importlib.import_module("01_preprocessing")

    wsi = pre.WSIPreprocessor(slide_path)
    ds_int = max(1, round(target_downsample(wsi.slide)))
    index_stats = wsi.index_valid_tiles(target_downsample=ds_int)
    coords = wsi.quadtree.query_region(wsi.quadtree.boundary)
    print(json.dumps(index_stats))

    detector = CoarseTumorDetector(weights_path="models/tumor_seg_10x.pth")
    normalizer = pre.HSVNormalizer() if args.normalization == "hsv" else pre.MacenkoStainNormalizer()
    result = detector.filter_tumor_rois(wsi.slide, coords, normalizer)

    os.makedirs("data/outputs", exist_ok=True)
    prefix = os.path.join("data/outputs", os.path.splitext(os.path.basename(slide_path))[0])
    detector.save_heatmap(wsi.slide, result["heatmap_scores"], wsi.tile_size * ds_int, prefix)
    with open(f"{prefix}_tumor_rois.json", "w", encoding="utf-8") as f:
        json.dump({**index_stats, **result, "tile_size_level0": wsi.tile_size * ds_int}, f)
    print(json.dumps({k: v for k, v in result.items() if k not in ("tumor_rois", "heatmap_scores")}))
