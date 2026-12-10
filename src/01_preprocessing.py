"""
01_preprocessing.py
Handles pyramidal WSI ingestion, HSV/Otsu tissue masking, Quadtree spatial indexing,
and SVD-based Macenko Hematoxylin & Eosin (H&E) stain normalization.
"""

import os
import cv2
import json
import numpy as np
import openslide
from dataclasses import dataclass
from typing import List, Tuple, Optional


@dataclass
class BoundingBox:
    x: int
    y: int
    w: int
    h: int

    def contains(self, px: int, py: int) -> bool:
        return (self.x <= px < self.x + self.w) and (self.y <= py < self.y + self.h)

    def intersects(self, other: "BoundingBox") -> bool:
        return not (
            other.x >= self.x + self.w
            or other.x + other.w <= self.x
            or other.y >= self.y + self.h
            or other.y + other.h <= self.y
        )


class TileQuadtree:
    """
    2D Spatial Quadtree Index for O(log N) storage and region querying
    of valid tissue tile coordinates across ~50K x 50K Whole-Slide Images.
    """

    def __init__(self, boundary: BoundingBox, capacity: int = 16):
        self.boundary = boundary
        self.capacity = capacity
        self.tiles: List[Tuple[int, int, float]] = []  # (x, y, tissue_ratio)
        self.divided = False
        self.nw: Optional["TileQuadtree"] = None
        self.ne: Optional["TileQuadtree"] = None
        self.sw: Optional["TileQuadtree"] = None
        self.se: Optional["TileQuadtree"] = None

    def subdivide(self) -> None:
        x, y, w, h = self.boundary.x, self.boundary.y, self.boundary.w, self.boundary.h
        hw, hh = max(1, w // 2), max(1, h // 2)
        self.nw = TileQuadtree(BoundingBox(x, y, hw, hh), self.capacity)
        self.ne = TileQuadtree(BoundingBox(x + hw, y, w - hw, hh), self.capacity)
        self.sw = TileQuadtree(BoundingBox(x, y + hh, hw, h - hh), self.capacity)
        self.se = TileQuadtree(BoundingBox(x + hw, y + hh, w - hw, h - hh), self.capacity)
        self.divided = True

    def insert(self, x: int, y: int, tissue_ratio: float) -> bool:
        if not self.boundary.contains(x, y):
            return False
        if len(self.tiles) < self.capacity:
            self.tiles.append((x, y, tissue_ratio))
            return True
        if not self.divided:
            self.subdivide()
        return (
            self.nw.insert(x, y, tissue_ratio)
            or self.ne.insert(x, y, tissue_ratio)
            or self.sw.insert(x, y, tissue_ratio)
            or self.se.insert(x, y, tissue_ratio)
        )

    def query_region(self, region: BoundingBox) -> List[Tuple[int, int, float]]:
        found = []
        if not self.boundary.intersects(region):
            return found
        for tx, ty, ratio in self.tiles:
            if region.contains(tx, ty):
                found.append((tx, ty, ratio))
        if self.divided:
            found.extend(self.nw.query_region(region))
            found.extend(self.ne.query_region(region))
            found.extend(self.sw.query_region(region))
            found.extend(self.se.query_region(region))
        return found


class MacenkoStainNormalizer:
    """
    SVD-based Optical Density stain normalization (Macenko et al.)
    to standardize H&E variations across hospital scanners.
    """

    def __init__(self, Io: int = 240, alpha: float = 1.0, beta: float = 0.15):
        self.Io = Io
        self.alpha = alpha
        self.beta = beta
        # Standard reference H&E stain matrix and max concentrations
        self.HERef = np.array([[0.5626, 0.2159], [0.7201, 0.8012], [0.4062, 0.5581]])
        self.maxCRef = np.array([1.9705, 1.0308])

    def normalize(self, img_rgb: np.ndarray) -> np.ndarray:
        h, w, c = img_rgb.shape
        img = img_rgb.reshape((-1, 3)).astype(np.float32)

        # Convert RGB to Optical Density (OD)
        OD = -np.log10((img + 1.0) / self.Io)
        ODhat = OD[~np.any(OD < self.beta, axis=1)]

        if ODhat.shape[0] < 15:
            return img_rgb  # Fallback if tile has insufficient stain density

        # Compute eigenvectors via SVD/covariance
        _, eigvecs = np.linalg.eigh(np.cov(ODhat.T))
        eigvecs = eigvecs[:, [1, 2]]

        That = ODhat.dot(eigvecs)
        phi = np.arctan2(That[:, 1], That[:, 0])

        minPhi = np.percentile(phi, self.alpha)
        maxPhi = np.percentile(phi, 100 - self.alpha)

        vMin = eigvecs.dot(np.array([(np.cos(minPhi), np.sin(minPhi))]).T)
        vMax = eigvecs.dot(np.array([(np.cos(maxPhi), np.sin(maxPhi))]).T)

        if vMin[0] > vMax[0]:
            HE = np.array((vMin[:, 0], vMax[:, 0])).T
        else:
            HE = np.array((vMax[:, 0], vMin[:, 0])).T

        # Least squares estimation of concentrations
        Y = np.reshape(OD, (-1, 3)).T
        C = np.linalg.lstsq(HE, Y, rcond=None)[0]

        maxC = np.array([np.percentile(C[0, :], 99), np.percentile(C[1, :], 99)])
        tmp = np.divide(maxC, self.maxCRef, out=np.ones_like(maxC), where=self.maxCRef != 0)
        C2 = np.divide(C, tmp[:, np.newaxis], out=C, where=tmp[:, np.newaxis] != 0)

        # Recreate normalized RGB patch
        Inorm = np.multiply(self.Io, np.exp(-self.HERef.dot(C2)))
        Inorm = np.clip(Inorm, 0, 255).T.reshape((h, w, 3)).astype(np.uint8)
        return Inorm


class HSVNormalizer:
    """
    Brightness-only normalization: scales the HSV value channel (V) of tissue pixels so their median
    matches a fixed reference. Hue and saturation are kept; background glass is returned untouched.
    Same normalize(rgb_patch) interface as MacenkoStainNormalizer.
    """

    def __init__(self, target_v_median: int = 180, min_saturation: int = 20, min_tissue_pixels: int = 15):
        self.target_v = target_v_median / 255.0
        self.min_s = min_saturation / 255.0
        self.min_pixels = min_tissue_pixels

    def normalize(self, img_rgb: np.ndarray) -> np.ndarray:
        # Float HSV (H 0-360, S/V 0-1) avoids OpenCV's 8-bit hue quantization.
        hsv = cv2.cvtColor(img_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2HSV)
        # Tissue = saturated pixels, the same cue as compute_hsv_otsu_mask; glass is near-grey.
        tissue = hsv[:, :, 1] >= self.min_s
        if np.count_nonzero(tissue) < self.min_pixels:
            return img_rgb  # blank patch: nothing to normalize (mirrors the Macenko fallback)

        median_v = float(np.median(hsv[:, :, 2][tissue]))
        if median_v <= 0:
            return img_rgb  # all-black tissue: scale factor undefined

        hsv[:, :, 2][tissue] = np.clip(hsv[:, :, 2][tissue] * (self.target_v / median_v), 0.0, 1.0)
        rgb = np.clip(np.rint(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB) * 255.0), 0, 255).astype(np.uint8)
        out = img_rgb.copy()
        out[tissue] = rgb[tissue]
        return out


def thumbnail_level(slide: openslide.OpenSlide) -> int:
    """Pyramid level closest to 32x downsampling: detailed enough for masks/heatmaps, small enough for RAM."""
    return slide.get_best_level_for_downsample(32)


class WSIPreprocessor:
    def __init__(self, slide_path: str, tile_size: int = 256, min_tissue_ratio: float = 0.25):
        self.slide_path = slide_path
        self.slide = openslide.OpenSlide(slide_path)
        self.tile_size = tile_size
        self.min_tissue_ratio = min_tissue_ratio
        self.w0, self.h0 = self.slide.dimensions
        self.quadtree = TileQuadtree(BoundingBox(0, 0, self.w0, self.h0))

    def compute_hsv_otsu_mask(self, mask_level: int = -1) -> Tuple[np.ndarray, float]:
        """
        Extracts low-resolution thumbnail and applies HSV Saturation + Otsu thresholding
        and morphological closing to reject background glass and artifacts.
        """
        if mask_level < 0:
            mask_level = thumbnail_level(self.slide)
        dims = self.slide.level_dimensions[mask_level]
        downsample = self.slide.level_downsamples[mask_level]

        thumb_rgba = self.slide.read_region((0, 0), mask_level, dims)
        thumb_rgb = np.array(thumb_rgba.convert("RGB"))

        # Convert to HSV and isolate Saturation channel
        hsv = cv2.cvtColor(thumb_rgb, cv2.COLOR_RGB2HSV)
        saturation = hsv[:, :, 1]

        # Gaussian smoothing + Otsu thresholding
        blurred = cv2.GaussianBlur(saturation, (7, 7), 0)
        _, binary_mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Morphological closing to fill small lumen gaps and remove noise specks
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        clean_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_OPEN, kernel)

        return clean_mask, downsample

    def index_valid_tiles(self, target_downsample: int = 4) -> dict:
        """
        Scans slide at 10x magnification (downsample=4 for 40x base slide)
        and inserts valid tissue tiles into the Quadtree index.
        """
        mask, mask_ds = self.compute_hsv_otsu_mask()
        step_level0 = self.tile_size * target_downsample

        total_tiles = 0
        valid_tiles = 0

        for y0 in range(0, self.h0 - step_level0 + 1, step_level0):
            for x0 in range(0, self.w0 - step_level0 + 1, step_level0):
                total_tiles += 1
                mx = int(x0 / mask_ds)
                my = int(y0 / mask_ds)
                mw = max(1, int(step_level0 / mask_ds))
                mh = max(1, int(step_level0 / mask_ds))

                patch_mask = mask[my : my + mh, mx : mx + mw]
                if patch_mask.size == 0:
                    continue

                tissue_ratio = float(np.count_nonzero(patch_mask)) / patch_mask.size
                if tissue_ratio >= self.min_tissue_ratio:
                    self.quadtree.insert(x0, y0, round(tissue_ratio, 4))
                    valid_tiles += 1

        pruned_pct = round((1.0 - (valid_tiles / max(1, total_tiles))) * 100.0, 2)
        return {
            "slide_dimensions": (self.w0, self.h0),
            "total_candidate_tiles": total_tiles,
            "valid_tissue_tiles": valid_tiles,
            "background_pruned_pct": pruned_pct,
        }


def plot_preprocessing_figure(slide_path: str, out_path: str) -> None:
    """README figure: slide thumbnail -> HSV/Otsu tissue mask -> raw vs Macenko-normalized tissue patch."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pre = WSIPreprocessor(slide_path)
    level = thumbnail_level(pre.slide)
    thumb = np.array(pre.slide.read_region((0, 0), level, pre.slide.level_dimensions[level]).convert("RGB"))
    mask, ds = pre.compute_hsv_otsu_mask()

    # Patch centered on the densest tissue point of the mask
    dist = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    my, mx = np.unravel_index(dist.argmax(), dist.shape)
    raw = np.array(pre.slide.read_region((int(mx * ds) - 256, int(my * ds) - 256), 0, (512, 512)).convert("RGB"))
    norm = MacenkoStainNormalizer().normalize(raw)

    fig, axes = plt.subplots(1, 4, figsize=(18, 5), dpi=110)
    for ax, img, title in zip(
        axes, (thumb, mask, raw, norm),
        ("Slide thumbnail", "HSV saturation + Otsu tissue mask", "Raw level-0 patch", "Macenko-normalized patch"),
    ):
        ax.imshow(img, cmap="gray" if img.ndim == 2 else None)
        ax.set_title(title)
        ax.axis("off")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    import sys

    slide = sys.argv[1] if len(sys.argv) > 1 else "data/sample_slides/CMU-1.svs"
    os.makedirs("data/outputs", exist_ok=True)
    out = os.path.join("data/outputs", os.path.splitext(os.path.basename(slide))[0] + "_preprocessing.png")
    plot_preprocessing_figure(slide, out)
    print(json.dumps(WSIPreprocessor(slide).index_valid_tiles()))
    print(f"saved {out}")
