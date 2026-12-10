"""
Architecture trade-off check: the project's 2D U-Net vs a 3D V-Net (Milletari et al., 2016).

Whole-slide images are 2D, so the pipeline uses a 2D U-Net. This script backs that choice with numbers:
it builds both networks and compares parameter count, approximate activation memory and median CPU/GPU
forward time on a typical input for each.

  2D U-Net : the exact nuclei model used in 03_nuclei_seg.py (ResNet34 encoder, 9 output channels),
             input = one 256x256 RGB tile.
  3D V-Net : the original V-Net layout (5x5x5 convs, residual stages, strided-conv downsampling, PReLU),
             input = a stack of D adjacent tissue sections, e.g. 16 x 128 x 128 (what a 3D model would need).

No dataset or trained weights are needed; models are randomly initialised.

  python src/compare_unet_vnet.py
  python src/compare_unet_vnet.py --depth 16 --size3d 128 --size2d 256 --runs 10
"""
import argparse
import statistics
import time

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

OUT_CHANNELS = 9  # same as the nuclei model: 1 nucleus logit + 6 type logits + 2 HV maps


# ---------------------------------------------------------------- 3D V-Net
def conv_block(ch: int, n_convs: int) -> nn.Sequential:
    layers = []
    for _ in range(n_convs):
        layers += [nn.Conv3d(ch, ch, 5, padding=2), nn.BatchNorm3d(ch), nn.PReLU(ch)]
    return nn.Sequential(*layers)


class Down(nn.Module):
    """Strided 2x2x2 conv halves the volume and doubles channels, then a residual conv stage."""

    def __init__(self, in_ch: int, n_convs: int):
        super().__init__()
        out_ch = in_ch * 2
        self.down = nn.Sequential(nn.Conv3d(in_ch, out_ch, 2, stride=2), nn.BatchNorm3d(out_ch), nn.PReLU(out_ch))
        self.convs = conv_block(out_ch, n_convs)

    def forward(self, x):
        d = self.down(x)
        return self.convs(d) + d  # residual connection, the key V-Net idea


class Up(nn.Module):
    """Transposed conv doubles the volume, concatenates the skip feature, then a residual conv stage."""

    def __init__(self, in_ch: int, out_ch: int, n_convs: int):
        super().__init__()
        self.up = nn.Sequential(nn.ConvTranspose3d(in_ch, out_ch // 2, 2, stride=2),
                                nn.BatchNorm3d(out_ch // 2), nn.PReLU(out_ch // 2))
        self.convs = conv_block(out_ch, n_convs)

    def forward(self, x, skip):
        u = torch.cat([self.up(x), skip], dim=1)
        return self.convs(u) + u


class VNet3D(nn.Module):
    def __init__(self, in_ch: int = 3, out_ch: int = OUT_CHANNELS):
        super().__init__()
        self.inp = nn.Sequential(nn.Conv3d(in_ch, 16, 5, padding=2), nn.BatchNorm3d(16), nn.PReLU(16))
        self.d1, self.d2, self.d3, self.d4 = Down(16, 2), Down(32, 3), Down(64, 3), Down(128, 3)
        self.u4, self.u3, self.u2, self.u1 = Up(256, 256, 3), Up(256, 128, 3), Up(128, 64, 2), Up(64, 32, 1)
        self.out = nn.Conv3d(32, out_ch, 1)

    def forward(self, x):
        x0 = self.inp(x) + x.repeat(1, 16 // x.shape[1] + 1, 1, 1, 1)[:, :16]  # residual input stage
        x1 = self.d1(x0)
        x2 = self.d2(x1)
        x3 = self.d3(x2)
        x4 = self.d4(x3)
        y = self.u4(x4, x3)
        y = self.u3(y, x2)
        y = self.u2(y, x1)
        y = self.u1(y, x0)
        return self.out(y)


# ---------------------------------------------------------------- measurement helpers
def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def activation_mb(model: nn.Module, x: torch.Tensor) -> float:
    """Sum of every leaf layer's output size (fp32). Roughly what training must keep for backprop."""
    total = [0]
    hooks = [m.register_forward_hook(lambda _m, _i, o: total.__setitem__(0, total[0] + o.numel()))
             for m in model.modules() if len(list(m.children())) == 0]
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    return total[0] * 4 / 1024 ** 2


def forward_seconds(model: nn.Module, x: torch.Tensor, runs: int) -> float:
    """Median of `runs` timed forward passes after a warm-up; the median ignores one-off slow runs."""
    times = []
    with torch.no_grad():
        model(x)  # warm-up
        for _ in range(runs):
            if x.is_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(x)
            if x.is_cuda:
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
    return statistics.median(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size2d", type=int, default=256, help="2D tile side in pixels")
    ap.add_argument("--size3d", type=int, default=128, help="3D volume side in pixels (multiple of 16)")
    ap.add_argument("--depth", type=int, default=16, help="number of stacked sections (multiple of 16)")
    ap.add_argument("--runs", type=int, default=10, help="timed forward passes; the median is reported")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    unet = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=OUT_CHANNELS).to(device).eval()
    vnet = VNet3D().to(device).eval()
    x2d = torch.randn(1, 3, args.size2d, args.size2d, device=device)
    x3d = torch.randn(1, 3, args.depth, args.size3d, args.size3d, device=device)

    rows = []
    for name, model, x, n_px in [("2D U-Net (ResNet34)", unet, x2d, args.size2d ** 2),
                                 ("3D V-Net", vnet, x3d, args.depth * args.size3d ** 2)]:
        with torch.no_grad():
            out = model(x)
        assert out.shape[2:] == x.shape[2:], f"{name}: output {tuple(out.shape)} vs input {tuple(x.shape)}"
        sec = forward_seconds(model, x, args.runs)
        rows.append((name, "x".join(map(str, x.shape[2:])), count_params(model) / 1e6,
                     activation_mb(model, x), sec * 1000, sec / n_px * 1e9))

    print(f"\ndevice: {device}\n")
    print(f"{'model':<22}{'input':>14}{'params (M)':>12}{'activ. MB':>12}{'fwd ms':>10}{'ns/pixel':>10}")
    for name, shape, p, mb, ms, ns in rows:
        print(f"{name:<22}{shape:>14}{p:>12.1f}{mb:>12.0f}{ms:>10.0f}{ns:>10.1f}")
    (_, _, p2, mb2, _, ns2), (_, _, p3, mb3, _, ns3) = rows
    print(f"\nV-Net vs U-Net: {p3 / p2:.1f}x params, {mb3 / mb2:.1f}x activation memory per input, "
          f"{ns3 / ns2:.1f}x forward time per pixel/voxel (median of {args.runs} runs).")


if __name__ == "__main__":
    main()
