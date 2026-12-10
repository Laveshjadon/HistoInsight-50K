"""
train_nuclei_40x.py
Fine-tunes a Stage 2 ResNet34 U-Net on PanNuke (256x256 40x tiles) with three heads (HoVer-Net style):
  - channel 0: nucleus vs background logit
  - channels 1-6: per-pixel nucleus type logits (0 background + 5 PanNuke classes)
  - channels 7-8: horizontal / vertical distance maps (in [-1, 1] inside each nucleus)
The distance maps let 03_nuclei_seg.py split touching nuclei with marker-controlled watershed.

Data protocol: trains on PanNuke folds 1+2 (minus a 10% tuning hold-out); fold 3 is never touched here and is
used only by eval_nuclei_pq.py for the final PQ numbers. Recipe: dihedral + stain/color jitter augmentation,
oversampling of tiles containing rare classes (dead, epithelial), class-weighted CE + Dice + HV loss,
fixed one-cycle schedule (no early stopping on the test fold).
Exports models/nuclei_seg_40x.pth + models/nuclei_seg_40x.onnx.

PanNuke type ids: 1 Neoplastic, 2 Inflammatory, 3 Connective/Stromal, 4 Dead, 5 Epithelial.

Usage: python src/train_nuclei_40x.py --epochs 40
"""

import os
import argparse
import time
import numpy as np
import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from scipy import ndimage as ndi

NUM_CLASSES = 6
# Output channels: 0 nucleus-vs-background logit (unweighted, HoVer-Net "NP" branch), 1-6 type logits, 7-8 HV maps.
NP, TYPE, HV = 0, slice(1, 1 + NUM_CLASSES), slice(1 + NUM_CLASSES, 3 + NUM_CLASSES)
OUT_CHANNELS = NUM_CLASSES + 3
CACHE_DIR = "data/pannuke_cache"
# Kaggle: andrewmvd/cancer-inst-segmentation-and-classification (fold 1), ...-2 and ...-3 (folds 2, 3)
FOLD_DIRS = {1: "data/pannuke/extracted/Part 1", 2: "data/pannuke2/extracted", 3: "data/pannuke3/extracted"}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def hv_maps(inst: np.ndarray) -> np.ndarray:
    """Per-nucleus x/y offsets from its centroid, each scaled to [-1, 1] (HoVer-Net targets)."""
    hv = np.zeros((2,) + inst.shape, dtype=np.float32)
    for inst_id, sl in enumerate(ndi.find_objects(inst), start=1):
        if sl is None:
            continue
        ys, xs = np.nonzero(inst[sl] == inst_id)
        for ch, d in ((0, xs - xs.mean()), (1, ys - ys.mean())):
            neg, pos = -d.min() if d.min() < 0 else 1, d.max() if d.max() > 0 else 1
            hv[ch][sl][ys, xs] = np.where(d < 0, d / neg, d / pos)
    return hv


def load_fold(part: int):
    """
    PanNuke fold as (images uint8 [N,256,256,3], instance map int32 [N,256,256], type map uint8 [N,256,256]).
    Raw masks hold one instance map per class (channels 0-4) plus background (5); instances are relabelled
    to unique consecutive ids. Converted folds are cached as .npz.
    """
    cache = f"{CACHE_DIR}/fold{part}.npz"
    if os.path.exists(cache):
        d = np.load(cache)
        return d["images"], d["inst"].astype(np.int32), d["types"]
    root = FOLD_DIRS[part]
    images = np.load(f"{root}/Images/images.npy", mmap_mode="r")
    masks = np.load(f"{root}/Masks/masks.npy", mmap_mode="r")
    inst = np.zeros(masks.shape[:3], dtype=np.int32)
    types = np.zeros(masks.shape[:3], dtype=np.uint8)
    for i in range(len(masks)):
        m = np.asarray(masks[i, ..., :5], dtype=np.int32)
        next_id = 1
        for c in range(5):
            for old_id in np.unique(m[..., c])[1:]:
                px = m[..., c] == old_id
                inst[i][px] = next_id
                types[i][px] = c + 1
                next_id += 1
    images = np.asarray(images, dtype=np.uint8)
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez(cache, images=images, inst=inst.astype(np.int16), types=types)
    return images, inst, types


def to_unit(x_uint8: np.ndarray, device: str) -> torch.Tensor:
    return torch.from_numpy(x_uint8).to(device).permute(0, 3, 1, 2).float() / 255.0


def normalize(x: torch.Tensor) -> torch.Tensor:
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def color_jitter(x: torch.Tensor) -> torch.Tensor:
    """Per-sample stain/color jitter on [0, 1] RGB: channel gain/bias, brightness, contrast, saturation."""
    n = x.size(0)
    r = lambda lo, hi, *shape: torch.empty(n, *shape, 1, 1, device=x.device).uniform_(lo, hi)
    x = x * r(0.9, 1.1, 3) + r(-0.05, 0.05, 3)
    x = x * r(0.8, 1.2, 1) + r(-0.1, 0.1, 1)
    gray = x.mean(1, keepdim=True)
    x = gray + (x - gray) * r(0.7, 1.3, 1)
    mean = x.mean((1, 2, 3), keepdim=True)
    x = mean + (x - mean) * r(0.8, 1.2, 1)
    return x.clamp(0, 1)


def augment(x, y, hv):
    """Dihedral flips/transposes; HV channels are swapped/negated to stay consistent with the geometry."""
    if torch.rand(1) < 0.5:
        x, y = x.transpose(2, 3), y.transpose(1, 2)
        hv = hv.transpose(2, 3).flip(1)
    if torch.rand(1) < 0.5:
        x, y, hv = x.flip(3), y.flip(2), hv.flip(3)
        hv = torch.stack([-hv[:, 0], hv[:, 1]], 1)
    if torch.rand(1) < 0.5:
        x, y, hv = x.flip(2), y.flip(1), hv.flip(2)
        hv = torch.stack([hv[:, 0], -hv[:, 1]], 1)
    return x, y, hv


@torch.no_grad()
def evaluate(model, vx, vy, vhv, device: str, batch_size: int):
    model.eval()
    inter = np.zeros(NUM_CLASSES)
    union = np.zeros(NUM_CLASSES)
    fg_inter = fg_union = 0
    hv_err = []
    for s in range(0, len(vx), batch_size):
        with torch.autocast(device_type=device, enabled=device == "cuda"):
            out = model(normalize(to_unit(vx[s : s + batch_size], device))).float()
        pred = out[:, TYPE].argmax(1).cpu().numpy()
        fg_pred = (out[:, NP] > 0).cpu().numpy()
        gt = vy[s : s + batch_size]
        for c in range(NUM_CLASSES):
            inter[c] += np.sum((pred == c) & (gt == c))
            union[c] += np.sum((pred == c) | (gt == c))
        fg_inter += np.sum(fg_pred & (gt > 0))
        fg_union += np.sum(fg_pred | (gt > 0))
        hv_err.append(F.mse_loss(torch.tanh(out[:, HV]).cpu(), torch.from_numpy(vhv[s : s + batch_size]).float()).item())
    model.train()
    return fg_inter / max(1, fg_union), inter[1:] / np.maximum(1, union[1:]), float(np.mean(hv_err))


def train_tune_split(n: int, seed: int = 0):
    """Fixed 90/10 split of folds 1+2: the 10% hold-out is used for monitoring and watershed tuning."""
    perm = np.random.default_rng(seed).permutation(n)
    return np.sort(perm[n // 10 :]), np.sort(perm[: n // 10])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    folds = [load_fold(p) for p in (1, 2)]
    x_all = np.concatenate([f[0] for f in folds])
    inst_all = np.concatenate([f[1] for f in folds])
    y_all = np.concatenate([f[2] for f in folds]).astype(np.int64)
    hv_all = np.stack([hv_maps(i) for i in inst_all]).astype(np.float16)
    tr, tu = train_tune_split(len(x_all))
    tx, ty, thv = x_all[tr], y_all[tr], hv_all[tr]
    vx, vy, vhv = x_all[tu], y_all[tu], hv_all[tu]
    print(f"train {len(tx)} tiles, tuning hold-out {len(vx)} tiles", flush=True)

    # Oversample tiles that contain the rare classes so each batch sees them more often.
    has = lambda c: (ty == c).reshape(len(ty), -1).any(1)
    sample_p = 1.0 + 3.0 * has(4) + 1.0 * has(5)
    sample_p /= sample_p.sum()

    # Class weights ~ inverse sqrt frequency; background is down-weighted.
    freq = np.bincount(ty.ravel(), minlength=NUM_CLASSES).astype(np.float64)
    weights = torch.tensor(np.clip((freq.sum() / (freq + 1)) ** 0.5, 1, 50), dtype=torch.float32, device=device)
    weights = weights / weights.mean()

    model = smp.Unet("resnet34", encoder_weights="imagenet", in_channels=3, classes=OUT_CHANNELS).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = len(tx) // args.batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * steps_per_epoch)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    t0 = time.time()
    for epoch in range(args.epochs):
        for _ in range(steps_per_epoch):
            idx = np.sort(np.random.choice(len(tx), args.batch_size, p=sample_p))
            x = normalize(color_jitter(to_unit(tx[idx], device)))
            x, y, hv = augment(x, torch.from_numpy(ty[idx]).to(device), torch.from_numpy(thv[idx]).to(device).float())
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                out = model(x).float()
            np_logit, logits, hv_pred = out[:, NP], out[:, TYPE], torch.tanh(out[:, HV])
            fg = (y > 0).float()
            # Nucleus mask: unweighted BCE + Dice, so class weighting cannot bloat nuclei into each other.
            np_prob = torch.sigmoid(np_logit)
            np_loss = F.binary_cross_entropy_with_logits(np_logit, fg) + 1 - (2 * (np_prob * fg).sum() + 1) / (np_prob.sum() + fg.sum() + 1)
            prob = logits.softmax(1)
            onehot = F.one_hot(y, NUM_CLASSES).permute(0, 3, 1, 2).float()
            dice = 1 - ((2 * (prob * onehot).sum((0, 2, 3)) + 1) / (prob.sum((0, 2, 3)) + onehot.sum((0, 2, 3)) + 1)).mean()
            fg = fg.unsqueeze(1)
            hv_loss = F.mse_loss(hv_pred, hv) + 2 * ((hv_pred - hv) ** 2 * fg).sum() / (2 * fg.sum() + 1)
            loss = np_loss + F.cross_entropy(logits, y, weight=weights) + dice + hv_loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        fg_iou, cls_iou, hv_mse = evaluate(model, vx, vy, vhv, device, args.batch_size)
        print(
            f"epoch {epoch} loss {loss.item():.4f} tune nuclei IoU {fg_iou:.4f} "
            f"class IoU {np.round(cls_iou, 3).tolist()} HV MSE {hv_mse:.4f} {time.time() - t0:.0f}s",
            flush=True,
        )

    model.eval().cpu()
    torch.save(model.state_dict(), "models/nuclei_seg_40x.pth")
    torch.onnx.export(
        model, torch.randn(1, 3, 256, 256), "models/nuclei_seg_40x.onnx",
        input_names=["image"], output_names=["logits"], opset_version=17, dynamo=False,
        dynamic_axes={"image": {0: "batch", 2: "h", 3: "w"}, "logits": {0: "batch", 2: "h", 3: "w"}},
    )
    print("saved models/nuclei_seg_40x.pth and models/nuclei_seg_40x.onnx")


if __name__ == "__main__":
    main()
