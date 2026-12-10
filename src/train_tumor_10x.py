"""
train_tumor_10x.py
Fine-tunes the Stage 1 MobileNetV2 U-Net on PatchCamelyon (96x96 10x patches with pixel tumor masks).
Kaggle "Histopathologic Cancer Detection" recipe: dihedral + stain/color jitter augmentation, one-cycle LR,
best-epoch selection on validation AUC, and 8-way dihedral test-time augmentation (TTA).
Reports AUC on the held-out PCam test split, scoring both the PCam label region (center 32x32) and the
whole-patch 90th-percentile score used by 02_tumor_detect.py.
Exports models/tumor_seg_10x.pth + models/tumor_seg_10x.onnx.

Usage: python src/train_tumor_10x.py --epochs 5
"""

import argparse
import time
import h5py
import numpy as np
import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from sklearn.metrics import roc_auc_score

PCAM = "data/pcam/extracted"
TRAIN_X = f"{PCAM}/pcam/training_split.h5"
TRAIN_MASK = f"{PCAM}/camelyonpatch_level_2_split_train_mask/camelyonpatch_level_2_split_train_mask.h5"
SPLITS = {
    "valid": (f"{PCAM}/pcam/validation_split.h5", f"{PCAM}/Labels/Labels/camelyonpatch_level_2_split_valid_y.h5"),
    "test": (f"{PCAM}/pcam/test_split.h5", f"{PCAM}/Labels/Labels/camelyonpatch_level_2_split_test_y.h5"),
}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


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


def dihedral(x: torch.Tensor, k: int) -> torch.Tensor:
    x = torch.rot90(x, k % 4, (2, 3))
    return x.flip(3) if k >= 4 else x


def undo_dihedral(x: torch.Tensor, k: int) -> torch.Tensor:
    x = x.flip(3) if k >= 4 else x
    return torch.rot90(x, -(k % 4), (2, 3))


@torch.no_grad()
def predict_probs(model, x: torch.Tensor, tta: bool) -> torch.Tensor:
    ks = range(8) if tta else [0]
    with torch.autocast(device_type=x.device.type, enabled=x.device.type == "cuda"):
        return torch.stack([undo_dihedral(torch.sigmoid(model(dihedral(x, k)).float()), k) for k in ks]).mean(0)


@torch.no_grad()
def evaluate(model, split: str, device: str, batch_size: int, limit: int = 0, tta: bool = False) -> dict:
    model.eval()
    xs, ys = h5py.File(SPLITS[split][0], "r")["x"], h5py.File(SPLITS[split][1], "r")["y"]
    n = min(limit or xs.shape[0], xs.shape[0])
    center, q90 = [], []
    for s in range(0, n, batch_size):
        probs = predict_probs(model, normalize(to_unit(xs[s : s + batch_size], device)), tta)
        center.append(probs[:, :, 32:64, 32:64].amax((1, 2, 3)).cpu().numpy())
        q90.append(torch.quantile(probs.flatten(1), 0.90, dim=1).cpu().numpy())
    model.train()
    y = ys[:n].ravel()
    return {
        "auc_center": float(roc_auc_score(y, np.concatenate(center))),
        "auc_q90": float(roc_auc_score(y, np.concatenate(q90))),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-steps", type=int, default=0, help="Stop early after N steps (0 = full epochs)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = smp.Unet("mobilenet_v2", encoder_weights="imagenet", in_channels=3, classes=1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    tx, tm = h5py.File(TRAIN_X, "r")["x"], h5py.File(TRAIN_MASK, "r")["mask"]
    # Contiguous h5 slices are far faster than random indexing, so shuffle batch order instead of samples.
    starts = np.arange(0, tx.shape[0] - args.batch_size + 1, args.batch_size)
    total_steps = args.epochs * len(starts) if not args.max_steps else args.max_steps
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=total_steps)

    step, best_auc, t0 = 0, -1.0, time.time()
    for epoch in range(args.epochs):
        for s in np.random.permutation(starts):
            k = int(torch.randint(0, 8, (1,)))
            x = dihedral(normalize(color_jitter(to_unit(tx[s : s + args.batch_size], device))), k)
            y = dihedral(torch.from_numpy(tm[s : s + args.batch_size]).to(device).permute(0, 3, 1, 2).float(), k)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                logits = model(x)
            prob = torch.sigmoid(logits.float())
            dice = 1 - (2 * (prob * y).sum() + 1) / (prob.sum() + y.sum() + 1)
            loss = F.binary_cross_entropy_with_logits(logits.float(), y) + dice
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if step % 500 == 0:
                print(f"epoch {epoch} step {step}/{total_steps} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
            if step >= total_steps:
                break
        val = evaluate(model, "valid", device, 256)
        print(f"epoch {epoch} valid {val}", flush=True)
        if val["auc_center"] > best_auc:
            best_auc = val["auc_center"]
            torch.save(model.state_dict(), "models/tumor_seg_10x.pth")
        if step >= total_steps:
            break

    model.load_state_dict(torch.load("models/tumor_seg_10x.pth", map_location=device))
    print(f"test (no TTA) {evaluate(model, 'test', device, 256)}", flush=True)
    print(f"test (8x TTA) {evaluate(model, 'test', device, 128, tta=True)}", flush=True)

    model.eval().cpu()
    torch.onnx.export(
        model, torch.randn(1, 3, 256, 256), "models/tumor_seg_10x.onnx",
        input_names=["image"], output_names=["logits"], opset_version=17, dynamo=False,
        dynamic_axes={"image": {0: "batch", 2: "h", 3: "w"}, "logits": {0: "batch", 2: "h", 3: "w"}},
    )
    print("saved models/tumor_seg_10x.pth and models/tumor_seg_10x.onnx")


if __name__ == "__main__":
    main()
