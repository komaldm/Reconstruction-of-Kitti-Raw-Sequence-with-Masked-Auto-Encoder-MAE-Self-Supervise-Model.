import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: F401
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kitti_mae import MAE                      # noqa: E402
from train_kitti_mae import KittiImages, interpolation_baseline   # noqa: E402

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.linestyle": "--", "grid.alpha": 0.30, "grid.linewidth": 0.6,
    "lines.linewidth": 2.0, "figure.dpi": 100, "savefig.bbox": "tight",
})
C_TRAIN, C_VAL, C_LR, C_BEST, C_BASE = "#2E7D32", "#C62828", "#5D4037", "#00695C", "#757575"
MASK_SEED = 12345          # same masks as the training previews
ERR_MAX = 0.4              # fixed colour range of the error maps (absolute RGB error)


def _save(fig, out_dir, stem):
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=200)
    plt.close(fig)

# Training history
def load_history(csv_path):
    df = pd.read_csv(csv_path)
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    start = df[df["epoch"] == -1]                 # evaluation of the starting weights
    df = df[df["epoch"] >= 0].dropna(subset=["train_loss"]).reset_index(drop=True)
    if df.empty:
        raise ValueError(f"{csv_path} has no finished epochs yet")
    return df, (start.iloc[0] if len(start) else None)


def plot_loss_curves(df, out_dir):
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    ax.plot(df["epoch"], df["train_loss"], color=C_TRAIN, label="train (augmented, epoch mean)")
    ax.plot(df["epoch"], df["val_loss"], color=C_VAL, label="val (fixed masks)")
    ax.set_xlabel("epoch"); ax.set_ylabel("masked MSE (normalised pixels)")
    ax.set_title("KITTI MAE pretraining loss  ↓")
    ax.legend(loc="upper right")
    _save(fig, out_dir, "01_loss_curves")


def plot_lr_schedule(df, out_dir):
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    ax.plot(df["epoch"], df["lr"], color=C_LR)
    ax.set_yscale("log"); ax.set_xlabel("epoch"); ax.set_ylabel("learning rate (log)")
    ax.set_title("Learning-rate schedule (warm-up + cosine)")
    _save(fig, out_dir, "02_lr_schedule")


def plot_val_smoothed(df, out_dir):
    x, y = df["epoch"].values, df["val_loss"].values
    sm = pd.Series(y).rolling(3, min_periods=1, center=True).mean().values
    best = int(np.nanargmin(y))
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    ax.plot(x, y, alpha=0.35, color=C_VAL, linewidth=1.2, label="val per epoch")
    ax.plot(x, sm, color=C_VAL, linewidth=2.5, label="val smoothed (3 epochs)")
    ax.axhline(y[best], linestyle=":", color=C_BEST, alpha=0.6)
    ax.plot(x[best], y[best], "o", color=C_BEST, markersize=8, label=f"best {y[best]:.4f} @ ep {int(x[best])}")
    ax.set_xlabel("epoch"); ax.set_ylabel("validation loss"); ax.set_title("Validation loss  ↓")
    ax.legend(loc="upper right")
    _save(fig, out_dir, "03_val_smoothed")


def plot_psnr_progress(df, start, out_dir):
    x = df["epoch"].values
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    ax.plot(x, df["train_probe_psnr"], color=C_TRAIN, label="train")
    ax.plot(x, df["val_psnr"], color=C_VAL, label="validation")
    best = int(np.nanargmax(df["val_psnr"].values))
    ax.plot(x[best], df["val_psnr"].iloc[best], "o", color=C_BEST, markersize=8,
            label=f"best: {df['val_psnr'].iloc[best]:.2f} dB (epoch {int(x[best])})")
    if start is not None:
        if pd.notna(start.get("val_interp_psnr")):
            ax.axhline(start["val_interp_psnr"], color=C_BASE, linestyle="--",
                       label=f"simple interpolation: {start['val_interp_psnr']:.2f} dB")
        if pd.notna(start.get("val_psnr")):
            ax.axhline(start["val_psnr"], color=C_BASE, linestyle=":",
                       label=f"before training: {start['val_psnr']:.2f} dB")
    ax.set_xlabel("epoch"); ax.set_ylabel("PSNR (dB)  ↑")
    ax.set_title("Reconstruction quality")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.legend(loc="best", fontsize=9)
    _save(fig, out_dir, "07_psnr_progress")

# Model, data and reconstructions
def load_model(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = MAE(cfg["size"], tuple(cfg["img_size"]), cfg.get("patch_size", 16),
                cfg["decoder_dim"], cfg["decoder_depth"], cfg["decoder_heads"],
                cfg["mask_ratio"], cfg["norm_pix_loss"])
    model.load_state_dict(ckpt["model"])
    if model.norm_pix_loss:
        raise ValueError("This run used --norm_pix_loss; its predictions cannot be shown as images")
    return model.to(device).eval(), ckpt.get("epoch")


@torch.no_grad()
def reconstruct(model, rgb, seed):
    """rgb (B,3,H,W) in [0,1] -> dict of (B,3,H,W) images and the patch mask."""
    gen = torch.Generator(device=rgb.device).manual_seed(seed)
    pred, mask = model(model.normalize(rgb), generator=gen)
    pred = model.to_rgb(pred.float()).clamp(0, 1)
    target, m = model.patchify(rgb), mask.unsqueeze(-1)
    recon = model.unpatchify(target * (1 - m) + pred * m)
    err = (recon - rgb).abs().mean(1, keepdim=True)              # zero on visible patches
    hidden = (target - pred).square().mean(-1)
    psnr = -10 * torch.log10((hidden * mask).sum(1) / mask.sum(1))
    return dict(original=rgb, masked=model.unpatchify(target * (1 - m) + 0.5 * m),
                recon=recon, error=err, mask=mask, psnr=psnr)


def to_np(x):
    return x.permute(1, 2, 0).clamp(0, 1).cpu().numpy()


def plot_reconstruction_rows(model, rgb, out_dir, stem, title):
    out = reconstruct(model, rgb, MASK_SEED)
    n = len(rgb)
    fig, axes = plt.subplots(n, 3, figsize=(16, 1.9 * n + 0.8), constrained_layout=True, squeeze=False)
    titles = ["Original", "Input (75% hidden)", "Reconstruction"]
    for r in range(n):
        panels = [out["original"][r], out["masked"][r], out["recon"][r]]
        for c, img in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(to_np(img))
            ax.axis("off")
            if r == 0:
                ax.set_title(titles[c], fontsize=11, fontweight="bold")
        axes[r, 2].text(4, 14, f"{out['psnr'][r].item():.2f} dB", color="white", fontsize=9,
                        bbox=dict(facecolor="black", alpha=0.55, pad=1.5, edgecolor="none"))
    fig.suptitle(title, fontsize=13)
    _save(fig, out_dir, stem)


def plot_error_maps(model, rgb, out_dir):
    """Separate figure: absolute error of the reconstruction. Visible patches are copied
    from the input, so they are black (zero error)."""
    out = reconstruct(model, rgb, MASK_SEED)
    n = len(rgb)
    fig, axes = plt.subplots(n, 1, figsize=(9, 1.9 * n + 0.8), constrained_layout=True, squeeze=False)
    for r in range(n):
        ax = axes[r, 0]
        im = ax.imshow(out["error"][r, 0].cpu().numpy(), cmap="inferno", vmin=0, vmax=ERR_MAX)
        ax.set_title(f"Image {r + 1}: {out['psnr'][r].item():.2f} dB", fontsize=10)
        ax.axis("off")
    fig.colorbar(im, ax=axes[:, 0], shrink=0.6, label="error (0 = perfect)")
    fig.suptitle("Reconstruction error (bright = larger error)", fontsize=13)
    _save(fig, out_dir, "06_error_maps")
# Edges and SSIM
def edge_map(rgb):
    gray = cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    return cv2.Canny(gray, 30, 100).astype(np.float32) / 255.0


def ssim(a, b, data_range=1.0):
    """Standard windowed SSIM (Gaussian window 11, sigma 1.5) on one channel, averaged."""
    a, b = a.astype(np.float64), b.astype(np.float64)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    blur = lambda z: cv2.GaussianBlur(z, (11, 11), 1.5)
    mu_a, mu_b = blur(a), blur(b)
    var_a, var_b = blur(a * a) - mu_a ** 2, blur(b * b) - mu_b ** 2
    cov = blur(a * b) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))
    return float(s.mean())


def plot_edge_comparison(model, rgb, out_dir):
    out = reconstruct(model, rgb, MASK_SEED)
    n = len(rgb)
    fig, axes = plt.subplots(n, 4, figsize=(20, 1.9 * n + 0.8), constrained_layout=True, squeeze=False)
    fig.suptitle("Structural evidence: edge maps of original vs reconstruction", fontsize=12, fontweight="bold")
    for r in range(n):
        orig, rec = to_np(out["original"][r]), to_np(out["recon"][r])
        e_o, e_r = edge_map(orig), edge_map(rec)
        img_ssim = ssim(cv2.cvtColor(orig.astype(np.float32), cv2.COLOR_RGB2GRAY),
                        cv2.cvtColor(rec.astype(np.float32), cv2.COLOR_RGB2GRAY))
        panels = [(orig, None, "Original"), (e_o, "hot", "Edges (original)"),
                  (rec, None, f"Reconstruction\nimage SSIM {img_ssim:.3f}"),
                  (e_r, "hot", f"Edges (reconstruction)\nedge SSIM {ssim(e_o, e_r):.3f}")]
        for c, (arr, cmap, ttl) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(arr, cmap=cmap) if cmap else ax.imshow(arr)
            ax.axis("off")
            ax.set_title(ttl, fontsize=9)
    _save(fig, out_dir, "09_edge_comparison")
# Attention
@torch.no_grad()
def attention_maps(model, rgb):
    """Last encoder block, all patches visible: attention each patch receives from all
    patch queries, averaged over heads. Returns (B, H, W) in [0, 1]."""
    store = []

    def hook(module, inputs, _output):
        x = inputs[0]
        b, n, d = x.shape
        qkv = module.qkv(x).reshape(b, n, 3, module.num_heads, d // module.num_heads).permute(2, 0, 3, 1, 4)
        q, k, _ = qkv.unbind(0)
        q, k = module.q_norm(q), module.k_norm(k)
        store.append(((q @ k.transpose(-2, -1)) * module.scale).softmax(-1).mean(1).float().cpu())

    handle = model.blocks[-1].attn.register_forward_hook(hook)
    model.encode(model.normalize(rgb))
    handle.remove()
    attn = store[0][:, 1:, 1:].mean(1)                            # drop CLS, average over queries
    gh, gw = model.grid
    maps = []
    for a in attn:
        a = ((a - a.min()) / (a.max() - a.min() + 1e-8)).reshape(gh, gw).numpy()
        maps.append(cv2.resize(a, (model.img_size[1], model.img_size[0]), interpolation=cv2.INTER_LINEAR))
    return maps


def plot_attention_maps(model, rgb, out_dir):
    maps = attention_maps(model, rgb)
    n = len(rgb)
    fig, axes = plt.subplots(n, 3, figsize=(16, 1.9 * n + 0.6), constrained_layout=True, squeeze=False)
    for r in range(n):
        orig = to_np(rgb[r])
        heat = cv2.cvtColor(cv2.applyColorMap((maps[r] * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted((orig * 255).astype(np.uint8), 0.55, heat, 0.45, 0)
        for c, (arr, cmap, ttl) in enumerate([(orig, None, "Original"), (maps[r], "hot", "Encoder attention"),
                                              (overlay, None, "Attention overlay")]):
            ax = axes[r, c]
            ax.imshow(arr, cmap=cmap) if cmap else ax.imshow(arr)
            ax.axis("off")
            if r == 0:
                ax.set_title(ttl, fontsize=10, fontweight="bold")
    _save(fig, out_dir, "10_attention_maps")


def plot_attention_edge_alignment(model, rgb, out_dir):
    maps = attention_maps(model, rgb)
    n = len(rgb)
    fig, axes = plt.subplots(n, 3, figsize=(16, 1.9 * n + 0.8), constrained_layout=True, squeeze=False)
    fig.suptitle("Attention heat map vs edge map", fontsize=12, fontweight="bold")
    for r in range(n):
        orig = to_np(rgb[r])
        edges = edge_map(orig)
        # fraction of attention mass on (slightly dilated) edge pixels vs the edge pixel fraction
        near = cv2.dilate(edges, np.ones((5, 5), np.uint8)) > 0
        share = maps[r][near].sum() / maps[r].sum()
        axes[r, 0].imshow(orig); axes[r, 0].set_title("Original", fontsize=9)
        axes[r, 1].imshow(edges, cmap="gray"); axes[r, 1].set_title("Canny edges", fontsize=9)
        axes[r, 2].imshow(maps[r], cmap="hot")
        axes[r, 2].contour(edges, levels=[0.5], colors="cyan", linewidths=0.4)
        axes[r, 2].set_title(f"Attention + edges | attention on edges {100 * share:.0f}% "
                             f"(edge area {100 * near.mean():.0f}%)", fontsize=9)
        for ax in axes[r]:
            ax.axis("off")
    _save(fig, out_dir, "11_alignment_check")
# Error statistics over the whole validation set
@torch.no_grad()
def collect_statistics(model, paths, device, batch_size):
    data = KittiImages(paths, model.img_size)
    image_psnr, patch_err, base_err, base_cnt = [], [], 0.0, 0.0
    for start in range(0, len(paths), batch_size):
        rgb = torch.stack([data[i] for i in range(start, min(start + batch_size, len(paths)))]).to(device)
        out = reconstruct(model, rgb, MASK_SEED + start)
        image_psnr += out["psnr"].cpu().tolist()
        target = model.patchify(rgb)
        pred = model.patchify(out["recon"])
        err = (pred - target).square().mean(-1)                   # (B, N)
        patch_err.append(err[out["mask"] > 0].cpu().numpy())
        e, c = interpolation_baseline(target, out["mask"], model.grid, model.patch_size)
        base_err, base_cnt = base_err + e, base_cnt + c
    patch_err = np.concatenate(patch_err)
    return dict(image_psnr=np.array(image_psnr), patch_mse=patch_err,
                hidden_psnr=-10 * math.log10(patch_err.mean()),
                interp_psnr=-10 * math.log10(base_err / base_cnt))


def plot_error_statistics(stats, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), constrained_layout=True)
    fig.suptitle("Reconstruction error over the validation set", fontsize=13, fontweight="bold")
    p = stats["image_psnr"]
    ax = axes[0]
    ax.hist(p, bins=40, color="#1565C0", alpha=0.75, edgecolor="black")
    ax.axvline(stats["hidden_psnr"], color=C_VAL, linestyle="-", label=f"overall {stats['hidden_psnr']:.2f} dB")
    ax.axvline(stats["interp_psnr"], color=C_BASE, linestyle="--", label=f"interpolation {stats['interp_psnr']:.2f} dB")
    ax.set_title(f"Per-image PSNR on hidden patches (n={len(p)}; min {p.min():.1f}, "
                 f"median {np.median(p):.1f}, max {p.max():.1f} dB)", fontsize=10)
    ax.set_xlabel("PSNR (dB)"); ax.set_ylabel("images"); ax.legend(fontsize=9)
    ax = axes[1]
    patch_psnr = -10 * np.log10(np.clip(stats["patch_mse"], 1e-6, None))
    ax.hist(patch_psnr, bins=60, color="#6A1B9A", alpha=0.75, edgecolor="black")
    ax.set_title(f"Per-patch PSNR of hidden patches (n={len(patch_psnr):,}; median {np.median(patch_psnr):.1f} dB)",
                 fontsize=10)
    ax.set_xlabel("PSNR (dB)"); ax.set_ylabel("patches")
    _save(fig, out_dir, "12_error_statistics")
# Latency and summary card
@torch.no_grad()
def benchmark(model, device, iters=100):
    h, w = model.img_size
    x = model.normalize(torch.rand(1, 3, h, w, device=device))
    results = {}
    for name, fn in (("encoder", lambda: model.encode(x)), ("mae", lambda: model(x))):
        for _ in range(10):
            fn()
        times = []
        for _ in range(iters):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
        arr = np.array(times)
        results[name] = dict(median_ms=float(np.median(arr)), p99_ms=float(np.percentile(arr, 99)))
    results["device"] = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    return results


def plot_summary_card(df, start, split, stats, latency, model, best_epoch, out_dir):
    fig = plt.figure(figsize=(11.5, 8.2), constrained_layout=True)
    ax = fig.add_subplot(1, 1, 1)
    ax.axis("off")
    ax.set_title("KITTI MAE — evaluation summary card", fontsize=13, fontweight="bold", loc="left", pad=8)

    def section(header, rows, y, gap=0.036):
        ax.text(0.02, y, header, fontsize=11, fontweight="bold", color="#1A237E", transform=ax.transAxes)
        y -= gap
        for label, value in rows:
            ax.text(0.04, y, label, fontsize=10, transform=ax.transAxes)
            ax.text(0.50, y, str(value), fontsize=10, family="monospace", transform=ax.transAxes)
            y -= gap
        return y - 0.012

    best_i = int(np.nanargmax(df["val_psnr"].values))
    last = df.iloc[-1]
    gap_db = last["train_probe_psnr"] - last["val_psnr"]
    y = section("Data and model", [
        ("Images (train / val / dropped gap)", f"{len(split['train']):,} / {len(split['val']):,} / {len(split['dropped']):,}"),
        ("Input / patch grid", f"{model.img_size[0]}x{model.img_size[1]} / {model.grid[0]}x{model.grid[1]} patches"),
        ("Model", f"MAE ViT-{model.size}, decoder {model.decoder_cfg['decoder_dim']}-d x {model.decoder_cfg['decoder_depth']}"),
        ("Mask ratio", f"{model.mask_ratio:.0%} random patches"),
    ], 0.95)
    y = section("Training history", [
        ("Epochs completed", int(last["epoch"]) + 1),
        ("Train loss (first -> last)", f"{df['train_loss'].iloc[0]:.4f} -> {last['train_loss']:.4f}"),
        ("Val loss (first -> best)", f"{df['val_loss'].iloc[0]:.4f} -> {df['val_loss'].min():.4f}"),
        ("Best val PSNR (epoch)", f"{df['val_psnr'].iloc[best_i]:.2f} dB (epoch {int(df['epoch'].iloc[best_i])})"),
        ("Final train / val PSNR (gap)", f"{last['train_probe_psnr']:.2f} / {last['val_psnr']:.2f} dB ({gap_db:+.2f} dB)"),
    ], y)
    rows = [("Checkpoint evaluated", f"mae_best.pth (epoch {best_epoch})"),
            ("Hidden-patch PSNR, all val images", f"{stats['hidden_psnr']:.2f} dB"),
            ("Same, whole image (visible kept)", f"{stats['hidden_psnr'] + 10 * math.log10(1 / model.mask_ratio):.2f} dB"),
            ("Interpolation baseline", f"{stats['interp_psnr']:.2f} dB")]
    if start is not None and pd.notna(start.get("val_psnr")):
        rows.append(("ImageNet MAE before KITTI training", f"{start['val_psnr']:.2f} dB"))
    y = section("Reconstruction quality (validation)", rows, y)
    section("Inference latency (batch 1)", [
        ("Encoder only, unmasked (VO path)", f"{latency['encoder']['median_ms']:.2f} ms median, "
                                             f"{latency['encoder']['p99_ms']:.2f} ms p99"),
        ("Full MAE, 75% masked", f"{latency['mae']['median_ms']:.2f} ms median"),
        ("Encoder throughput", f"{1000 / latency['encoder']['median_ms']:.0f} images/s"),
        ("Hardware", latency["device"]),
    ], y)
    _save(fig, out_dir, "08_summary_table")


# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_dir", required=True, help="output_dir of train_kitti_mae.py")
    p.add_argument("--ckpt", help="default: <run_dir>/mae_best.pth")
    p.add_argument("--n_samples", type=int, default=4)
    p.add_argument("--stat_images", type=int, default=0, help="validation images for statistics (0 = all)")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--latency_iters", type=int, default=100)
    p.add_argument("--out", default="figures/kitti_mae")
    args = p.parse_args()

    run = Path(args.run_dir)
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df, start = load_history(run / "metrics.csv")
    plot_loss_curves(df, out_dir)
    plot_lr_schedule(df, out_dir)
    plot_val_smoothed(df, out_dir)
    plot_psnr_progress(df, start, out_dir)
    print(f"[csv] {len(df)} epochs plotted")

    model, best_epoch = load_model(args.ckpt or run / "mae_best.pth", device)
    split = json.loads((run / "split.json").read_text())
    val = split["val"]
    picks = np.linspace(0, len(val) - 1, min(args.n_samples, len(val))).astype(int)
    data = KittiImages(val, model.img_size)
    rgb = torch.stack([data[int(i)] for i in picks]).to(device)
    print(f"[ckpt] epoch {best_epoch}; samples {list(picks)} of {len(val)} validation images")

    plot_reconstruction_rows(model, rgb[:1], out_dir, "04_reconstruction_single", "MAE reconstruction")
    plot_reconstruction_rows(model, rgb, out_dir, "05_reconstruction_grid", "MAE reconstructions")
    plot_error_maps(model, rgb, out_dir)
    plot_edge_comparison(model, rgb, out_dir)
    plot_attention_maps(model, rgb, out_dir)
    plot_attention_edge_alignment(model, rgb, out_dir)

    stat_paths = val if args.stat_images <= 0 else [val[int(i)] for i in np.linspace(0, len(val) - 1, args.stat_images)]
    stats = collect_statistics(model, stat_paths, device, args.batch_size)
    plot_error_statistics(stats, out_dir)
    latency = benchmark(model, device, args.latency_iters)
    plot_summary_card(df, start, split, stats, latency, model, best_epoch, out_dir)
    print(f"[done] hidden-patch PSNR {stats['hidden_psnr']:.2f} dB on {len(stat_paths)} images; "
          f"figures in {out_dir}")


if __name__ == "__main__":
    main()