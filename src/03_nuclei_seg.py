"""
03_nuclei_seg.py
Executes 40x high-resolution nuclei instance segmentation exclusively inside detected tumor ROIs.
The Stage 2 U-Net (train_nuclei_40x.py) predicts a nucleus type map plus horizontal/vertical distance
maps; HoVer-Net style marker-controlled Watershed on those maps splits touching nuclei into instances.
Each nucleus gets a class by majority vote of the type map, regionprops morphometry, and a polygon
in global WSI level-0 coordinates, exported to QuPath/OpenSeadragon-compatible GeoJSON.

Usage: python src/03_nuclei_seg.py data/sample_slides/CMU-1.svs --max-rois 100
"""

import os
import json
import argparse
import cv2
import torch
import torchvision.transforms.functional as TF
import numpy as np
import openslide
import segmentation_models_pytorch as smp
from scipy import ndimage as ndi
from skimage.segmentation import watershed
from skimage.measure import regionprops_table
from skimage.morphology import remove_small_objects
from typing import List, Dict, Tuple

# PanNuke type ids, as predicted by the model.
CELL_CLASSES = {
    1: {"name": "Neoplastic", "color": [255, 0, 0]},       # Red
    2: {"name": "Inflammatory", "color": [0, 120, 255]},   # Blue (Lymphocytes)
    3: {"name": "Stromal", "color": [0, 200, 80]},         # Green (Connective)
    4: {"name": "Dead_Mitotic", "color": [255, 215, 0]},   # Yellow
    5: {"name": "Epithelial", "color": [255, 128, 255]},   # Pink (non-neoplastic epithelium)
}
NUM_CLASSES = 6
MPP_40X = 0.25  # PanNuke training resolution
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class HighResNucleiSegmenter:
    def __init__(self, weights_path: str = "models/nuclei_seg_40x.pth", device: str = None,
                 min_nucleus_area: int = 18, max_nucleus_area: int = 1200, tta: bool = True):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.min_area = min_nucleus_area
        self.max_area = max_nucleus_area
        self.tta = tta
        # Watershed parameters, tuned for PQ on the folds 1+2 hold-out by eval_nuclei_pq.py --tune.
        self.sobel_ksize, self.edge_thr, self.open_k, self.marker_min = 5, 0.6, 5, 5
        # Output channels: 0 nucleus logit, 1-6 type logits, 7-8 HV maps (see train_nuclei_40x.py)
        self.model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=NUM_CLASSES + 3)
        self.model.load_state_dict(torch.load(weights_path, map_location="cpu"))
        self.model.to(self.device).eval()

    @torch.no_grad()
    def predict(self, patch_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns (foreground prob, class prob maps [5,H,W] for types 1-5, HV maps) for a 40x RGB patch with
        sides divisible by 32. With TTA, averages 4 flips; flipping x negates the H map, flipping y the V map.
        """
        # to_tensor divides by 255 only for uint8 input, so require uint8 to keep exactly one /255.
        assert patch_rgb.dtype == np.uint8, f"expected uint8 RGB patch, got {patch_rgb.dtype}"
        x = TF.to_tensor(patch_rgb)  # HWC uint8 -> CHW float32 in [0, 1]
        x = ((x - torch.from_numpy(MEAN).view(3, 1, 1)) / torch.from_numpy(STD).view(3, 1, 1))[None].to(self.device)
        flips = [(), (3,), (2,), (2, 3)] if self.tta else [()]
        fg_sum, prob_sum, hv_sum = 0, 0, 0
        for dims in flips:
            xi = x.flip(dims) if dims else x
            with torch.autocast(device_type=self.device, enabled=self.device == "cuda"):
                out = self.model(xi).float()[0]
            out = out.flip([d - 1 for d in dims]) if dims else out
            hv = torch.tanh(out[NUM_CLASSES + 1 :])
            sign = torch.tensor([-1.0 if 3 in dims else 1.0, -1.0 if 2 in dims else 1.0], device=hv.device).view(2, 1, 1)
            fg_sum = fg_sum + torch.sigmoid(out[0])
            prob_sum = prob_sum + out[1 : NUM_CLASSES + 1].softmax(0)
            hv_sum = hv_sum + hv * sign
        n = len(flips)
        return (fg_sum / n).cpu().numpy(), (prob_sum[1:] / n).cpu().numpy(), (hv_sum / n).cpu().numpy()

    def hv_watershed(self, fg_prob: np.ndarray, hv: np.ndarray) -> np.ndarray:
        """
        HoVer-Net post-processing: Sobel gradients of the HV maps peak at boundaries between touching
        nuclei, so nucleus interiors (low gradient) become watershed markers.
        """
        fg = remove_small_objects(fg_prob > 0.5, max_size=self.min_area)
        h = cv2.normalize(hv[0], None, 0, 1, cv2.NORM_MINMAX)
        v = cv2.normalize(hv[1], None, 0, 1, cv2.NORM_MINMAX)
        sh = cv2.normalize(np.abs(cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=self.sobel_ksize)), None, 0, 1, cv2.NORM_MINMAX)
        sv = cv2.normalize(np.abs(cv2.Sobel(v, cv2.CV_32F, 0, 1, ksize=self.sobel_ksize)), None, 0, 1, cv2.NORM_MINMAX)
        edge = np.clip(np.maximum(sh, sv) - (1 - fg), 0, None)
        dist = -cv2.GaussianBlur((1.0 - edge) * fg, (3, 3), 0)

        markers = fg & (edge < self.edge_thr)
        if self.open_k > 1:
            markers = cv2.morphologyEx(markers.astype(np.uint8), cv2.MORPH_OPEN, np.ones((self.open_k, self.open_k), np.uint8)) > 0
        markers, _ = ndi.label(remove_small_objects(markers, max_size=self.marker_min))
        return watershed(dist, markers, mask=fg)

    def segment_patch(self, patch_rgb: np.ndarray) -> Tuple[np.ndarray, Dict[int, int]]:
        """Instance map (nuclei outside the area limits removed) and {instance id: class id 1-5}."""
        fg, class_probs, hv = self.predict(patch_rgb)
        inst = self.hv_watershed(fg, hv)
        classes = {}
        for label, sl in enumerate(ndi.find_objects(inst), start=1):
            if sl is None:
                continue
            mask = inst[sl] == label
            if not self.min_area <= mask.sum() <= self.max_area:
                inst[sl][mask] = 0
                continue
            # Class = highest summed type probability over the nucleus pixels
            classes[label] = int(class_probs[:, sl[0], sl[1]][:, mask].sum(1).argmax()) + 1
        return inst, classes

    def process_40x_patch(self, patch_rgb: np.ndarray, global_x0: int, global_y0: int, scale: float = 1.0) -> List[Dict]:
        """
        Segments one 40x patch. `scale` = level-0 pixels per 40x patch pixel, used to map local
        (x, y) to global WSI coordinates: X = global_x0 + x * scale.
        """
        inst, classes = self.segment_patch(patch_rgb)
        props = regionprops_table(
            inst, properties=("label", "area", "perimeter", "eccentricity", "solidity", "centroid", "bbox")
        )
        um = MPP_40X
        detected_nuclei = []
        for i, label in enumerate(props["label"]):
            area = float(props["area"][i])
            r0, c0, r1, c1 = (int(props[f"bbox-{k}"][i]) for k in range(4))
            mask = (inst[r0:r1, c0:c1] == label).astype(np.uint8)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours or len(contours[0]) < 3:
                continue
            cell_class = classes[int(label)]
            perimeter = max(1.0, float(props["perimeter"][i]))

            # Convert local contour to global WSI polygon coordinates
            poly = [[int(round(global_x0 + (c0 + p[0][0]) * scale)), int(round(global_y0 + (r0 + p[0][1]) * scale))] for p in contours[0]]
            poly.append(poly[0])  # Close ring for GeoJSON
            detected_nuclei.append(
                {
                    "centroid": [round(global_x0 + props["centroid-1"][i] * scale, 1), round(global_y0 + props["centroid-0"][i] * scale, 1)],
                    "class_id": cell_class,
                    "class_name": CELL_CLASSES[cell_class]["name"],
                    "area_um2": round(area * um * um, 2),
                    "perimeter_um": round(perimeter * um, 2),
                    "eccentricity": round(float(props["eccentricity"][i]), 4),
                    "solidity": round(float(props["solidity"][i]), 4),
                    "circularity": round(min(1.0, 4.0 * np.pi * area / perimeter ** 2), 4),
                    "polygon": poly,
                }
            )
        return detected_nuclei

    def segment_rois(self, slide: openslide.OpenSlide, rois: List[Tuple[int, int, float]], roi_size_level0: int,
                     patch_size: int = 256) -> List[Dict]:
        """
        Reads each 10x tumor ROI from level 0 and resamples it to 40x (0.25 um/px), then segments it
        in patch_size x patch_size patches.
        """
        mpp = float(slide.properties.get(openslide.PROPERTY_NAME_MPP_X, MPP_40X))
        n_patches = max(1, int(round(roi_size_level0 * mpp / MPP_40X / patch_size)))
        side_40x = n_patches * patch_size
        scale = roi_size_level0 / side_40x  # level-0 px per 40x px (~0.5 for a 20x slide, 1.0 for 40x)
        nuclei = []
        for x0, y0, _ in rois:
            roi = np.array(slide.read_region((x0, y0), 0, (roi_size_level0, roi_size_level0)).convert("RGB"))
            if side_40x != roi_size_level0:
                roi = cv2.resize(roi, (side_40x, side_40x), interpolation=cv2.INTER_CUBIC)
            for py in range(0, side_40x, patch_size):
                for px in range(0, side_40x, patch_size):
                    patch = roi[py : py + patch_size, px : px + patch_size]
                    nuclei.extend(self.process_40x_patch(patch, x0 + int(px * scale), y0 + int(py * scale), scale))
        return nuclei

    @staticmethod
    def export_to_geojson(nuclei_list: List[Dict], output_path: str) -> None:
        features = []
        for idx, nuc in enumerate(nuclei_list):
            features.append(
                {
                    "type": "Feature",
                    "id": f"cell_{idx}",
                    "geometry": {"type": "Polygon", "coordinates": [nuc["polygon"]]},
                    "properties": {
                        "objectType": "detection",
                        "classification": {
                            "name": nuc["class_name"],
                            "color": CELL_CLASSES[nuc["class_id"]]["color"],
                        },
                        "measurements": {
                            "Area_um2": nuc["area_um2"],
                            "Perimeter_um": nuc["perimeter_um"],
                            "Eccentricity": nuc["eccentricity"],
                            "Solidity": nuc["solidity"],
                            "Circularity": nuc["circularity"],
                        },
                    },
                }
            )
        geojson_obj = {"type": "FeatureCollection", "features": features}
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(geojson_obj, f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("slide", nargs="?", default="data/sample_slides/CMU-1.svs")
    ap.add_argument("--max-rois", type=int, default=100, help="Top-scoring tumor ROIs to segment (0 = all)")
    args = ap.parse_args()

    prefix = os.path.join("data/outputs", os.path.splitext(os.path.basename(args.slide))[0])
    with open(f"{prefix}_tumor_rois.json", encoding="utf-8") as f:
        stage1 = json.load(f)  # written by 02_tumor_detect.py
    rois = sorted(stage1["tumor_rois"], key=lambda r: -r[2])[: args.max_rois or None]
    slide = openslide.OpenSlide(args.slide)
    seg = HighResNucleiSegmenter()
    nuclei = seg.segment_rois(slide, rois, stage1["tile_size_level0"])
    seg.export_to_geojson(nuclei, f"{prefix}_nuclei.geojson")
    with open(f"{prefix}_nuclei.json", "w", encoding="utf-8") as f:
        json.dump(nuclei, f)
    counts = {CELL_CLASSES[c]["name"]: sum(n["class_id"] == c for n in nuclei) for c in CELL_CLASSES}
    print(json.dumps({"segmented_rois": len(rois), "nuclei": len(nuclei), **counts}))
