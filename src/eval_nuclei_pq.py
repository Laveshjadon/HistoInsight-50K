"""
eval_nuclei_pq.py
Evaluates the full Stage 2 pipeline of 03_nuclei_seg.py (model + HV watershed + class vote) with
Panoptic Quality, the PanNuke benchmark metric:
  bPQ: class-agnostic PQ per image, averaged over images
  mPQ: per image, mean PQ over the classes present, averaged over images
Instances match when IoU > 0.5.

  python src/eval_nuclei_pq.py --tune                       # sweep watershed params on the folds 1+2 hold-out
  python src/eval_nuclei_pq.py                              # final numbers on PanNuke fold 3 (never trained on)
  python src/eval_nuclei_pq.py --weights models/nuclei_seg_40x_v1.pth --no-tta
"""

import os
import sys
import itertools
import argparse
import importlib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
seg_mod = importlib.import_module("03_nuclei_seg")
train_mod = importlib.import_module("train_nuclei_40x")
CLASS_NAMES = ["neoplastic", "inflammatory", "connective", "dead", "epithelial"]


def pq(gt: np.ndarray, pred: np.ndarray) -> float:
    """PQ between two instance maps; NaN when both are empty."""
    gt_ids, pred_ids = np.unique(gt)[1:], np.unique(pred)[1:]
    if len(gt_ids) == 0 and len(pred_ids) == 0:
        return np.nan
    gt_area = dict(zip(*np.unique(gt[gt > 0], return_counts=True)))
    pred_area = dict(zip(*np.unique(pred[pred > 0], return_counts=True)))
    both = (gt > 0) & (pred > 0)
    pairs, inter = np.unique(np.stack([gt[both], pred[both]]), axis=1, return_counts=True)
    iou_sum, tp = 0.0, 0
    for (g, p), n in zip(pairs.T, inter):
        iou = n / (gt_area[g] + pred_area[p] - n)
        if iou > 0.5:  # IoU > 0.5 makes the match unique
            iou_sum += iou
            tp += 1
    fp, fn = len(pred_ids) - tp, len(gt_ids) - tp
    return iou_sum / (tp + 0.5 * fp + 0.5 * fn)


def class_inst(inst: np.ndarray, classes: dict, c: int) -> np.ndarray:
    keep = np.array([classes.get(i, 0) == c for i in range(inst.max() + 1)])
    return np.where(keep[inst], inst, 0)


def score(seg, preds, gts) -> dict:
    b, per_class, m = [], [], []
    for (fg, class_probs, hv), (gt_inst, gt_types) in zip(preds, gts):
        inst = seg.hv_watershed(fg, hv)
        classes = {}
        for label in np.unique(inst)[1:]:
            mask = inst == label
            if not seg.min_area <= mask.sum() <= seg.max_area:
                inst[mask] = 0
                continue
            classes[label] = int(class_probs[:, mask].sum(1).argmax()) + 1
        b.append(pq(gt_inst, inst))
        gt_classes = {i: int(gt_types[gt_inst == i][0]) for i in np.unique(gt_inst)[1:]}
        row = [pq(class_inst(gt_inst, gt_classes, c), class_inst(inst, classes, c)) for c in range(1, 6)]
        per_class.append(row)
        m.append(np.nan if np.all(np.isnan(row)) else np.nanmean(row))
    pc = np.nanmean(np.array(per_class, dtype=float), axis=0)
    return {"bPQ": round(float(np.nanmean(b)), 4), "mPQ": round(float(np.nanmean(m)), 4),
            **{f"PQ_{n}": round(float(v), 4) for n, v in zip(CLASS_NAMES, pc)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="models/nuclei_seg_40x.pth")
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--tune", action="store_true", help="Sweep watershed params on the folds 1+2 hold-out")
    args = ap.parse_args()

    if args.tune:
        folds = [train_mod.load_fold(p) for p in (1, 2)]
        x, inst, types = (np.concatenate([f[k] for f in folds]) for k in range(3))
        _, idx = train_mod.train_tune_split(len(x))
    else:
        x, inst, types = train_mod.load_fold(3)
        idx = np.arange(len(x))

    seg = seg_mod.HighResNucleiSegmenter(args.weights, tta=not args.no_tta)
    preds = [seg.predict(x[i]) for i in idx]
    gts = [(inst[i], types[i]) for i in idx]
    print(f"{'tuning hold-out' if args.tune else 'PanNuke fold 3'}: {len(idx)} tiles, weights {args.weights}, TTA {not args.no_tta}", flush=True)

    if not args.tune:
        print(score(seg, preds, gts))
        return
    results = []
    for ksize, thr, open_k, marker_min in itertools.product((5, 11, 21), (0.3, 0.4, 0.5, 0.6), (1, 3, 5), (5, 10)):
        seg.sobel_ksize, seg.edge_thr, seg.open_k, seg.marker_min = ksize, thr, open_k, marker_min
        s = score(seg, preds, gts)
        results.append((s["bPQ"] + s["mPQ"], (ksize, thr, open_k, marker_min), s))
        print((ksize, thr, open_k, marker_min), s, flush=True)
    best = max(results, key=lambda r: r[0])
    print("best (sobel_ksize, edge_thr, open_k, marker_min):", best[1], best[2])


if __name__ == "__main__":
    main()
