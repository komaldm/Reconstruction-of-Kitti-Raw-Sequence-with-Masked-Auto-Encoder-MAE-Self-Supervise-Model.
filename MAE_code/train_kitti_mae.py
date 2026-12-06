import argparse
import copy
import csv
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset

from kitti_mae import MAE, init_model

SUFFIXES = (".png", ".jpg", ".jpeg")

def split_images(sources, val_fraction, gap, val_sequences, stride):
    """A sequence is one image folder. Validation = whole sequences named in val_sequences,
    or else the last val_fraction of every sequence with `gap` frames dropped before it."""
    groups = {}
    for index, (root, pattern) in enumerate(sources):
        root = Path(root).expanduser().resolve()
        hits = [p for p in sorted(root.glob(pattern)) if p.is_file() and p.suffix.lower() in SUFFIXES]
        if not hits:
            raise ValueError(f"No images under {root} matching {pattern!r}")
        for p in hits:
            groups.setdefault((index, str(p.parent.relative_to(root))), []).append(str(p))
    train, val, dropped, matched = [], [], [], set()
    for (_, folder), paths in sorted(groups.items()):
        if val_sequences:
            names = {s for s in val_sequences if s in Path(folder).parts}
            matched |= names
            (val if names else train).extend(paths)
            continue
        n_val = max(1, round(len(paths) * val_fraction))
        end = len(paths) - n_val
        if end - gap < 1:
            print(f"[split] {folder}: only {len(paths)} images, kept for training")
            train.extend(paths)
            continue
        train += paths[:end - gap]
        dropped += paths[end - gap:end]
        val += paths[end:]
    if set(val_sequences) - matched:
        raise ValueError(f"Validation sequences not found: {sorted(set(val_sequences) - matched)}")
    train = train[::stride]
    if not train or not val:
        raise ValueError("Training and validation both need images")
    return dict(train=train, val=val, dropped=dropped)


class KittiImages(Dataset):
    """RGB in [0,1] at (H, W). Crops keep the target aspect ratio, so nothing is stretched."""

    def __init__(self, paths, size, augment=False, crop_scale=(0.35, 1.0), hflip=0.5):
        self.paths, self.size, self.augment = paths, size, augment
        self.crop_scale, self.hflip = crop_scale, hflip

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as f:
            im = f.convert("RGB")
        h_out, w_out = self.size
        w, h = im.size
        aspect = w_out / h_out
        cw, ch = (h * aspect, h) if w / h > aspect else (w, w / aspect)   # largest crop with target aspect
        if self.augment:
            s = math.sqrt(random.uniform(*self.crop_scale))
            cw, ch = cw * s, ch * s
            x0, y0 = random.uniform(0, w - cw), random.uniform(0, h - ch)
        else:
            x0, y0 = (w - cw) / 2, (h - ch) / 2
        im = im.resize((w_out, h_out), Image.Resampling.BICUBIC, box=(x0, y0, x0 + cw, y0 + ch))
        if self.augment and random.random() < self.hflip:
            im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        return torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)


def seed_worker(_):
    seed = torch.initial_seed() % 2 ** 32
    random.seed(seed)
    np.random.seed(seed)


def make_loader(paths, args, augment):
    dataset = KittiImages(paths, tuple(args.img_size), augment, tuple(args.crop_scale), args.hflip)
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=augment, drop_last=augment,
                      num_workers=args.workers, pin_memory=torch.cuda.is_available(),
                      worker_init_fn=seed_worker, persistent_workers=args.workers > 0)


# ----------------------------------------------------------------------------
# Metrics and previews
# ----------------------------------------------------------------------------
@torch.no_grad()
def interpolation_baseline(target_rgb, mask, grid, patch):
    """Non-learned reference: fill hidden patches from visible patch colours by diffusion,
    then bilinear upsampling. Returns hidden-pixel squared-error sum and pixel count."""
    b, n, _ = target_rgb.shape
    gh, gw = grid
    means = target_rgb.reshape(b, n, -1, 3).mean(2).transpose(1, 2).reshape(b, 3, gh, gw)
    known = (1 - mask).reshape(b, 1, gh, gw)
    values = means * known
    k3 = torch.ones(3, 1, 3, 3, device=values.device)
    k1 = torch.ones(1, 1, 3, 3, device=values.device)
    for _ in range(max(gh, gw)):
        num = F.conv2d(values, k3, padding=1, groups=3)
        den = F.conv2d(known, k1, padding=1)
        new = ((den > 0) & (known == 0)).float()
        values = values + new * num / den.clamp_min(1e-6)
        known = known + new
    up = F.interpolate(values, size=(gh * patch, gw * patch), mode="bilinear", align_corners=False)
    up = torch.einsum("nchpwq->nhwpqc", up.reshape(b, 3, gh, patch, gw, patch)).reshape(b, n, -1)
    err = (up - target_rgb).square().mean(-1)
    return (err * mask).sum().item(), mask.sum().item()


@torch.no_grad()
def evaluate(model, loader, device, amp_dtype, n_masks, with_baseline=False):
    """Hidden-patch metrics with fixed masks. PSNR uses the aggregate hidden-pixel MSE in RGB [0,1]."""
    model.eval()
    loss_sum = sq_err = count = base_err = base_count = 0.0
    for b_index, rgb in enumerate(loader):
        rgb = rgb.to(device, non_blocking=True)
        x = model.normalize(rgb)
        for j in range(n_masks):
            gen = torch.Generator(device=device).manual_seed(1000 * j + b_index)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                pred, mask = model(x, generator=gen)
            loss_sum += model.loss(x, pred, mask).item() * len(rgb)
            count += len(rgb)
            if not model.norm_pix_loss:
                target = model.patchify(rgb)
                pred_rgb = model.to_rgb(pred.float()).clamp(0, 1)
                err = (pred_rgb - target).square().mean(-1)
                sq_err += (err * mask).sum().item()
                base_count += mask.sum().item()
                if with_baseline:
                    e, _ = interpolation_baseline(target, mask, model.grid, model.patch_size)
                    base_err += e
    out = {"loss": loss_sum / count}
    if not model.norm_pix_loss:
        mse = sq_err / base_count
        out.update(mse=mse, psnr=-10 * math.log10(max(mse, 1e-12)))
        if with_baseline:
            out["interp_psnr"] = -10 * math.log10(max(base_err / base_count, 1e-12))
    return out


@torch.no_grad()
def save_preview(model, paths, out_path, device, img_size, rows=5):
    if model.norm_pix_loss:
        return
    model.eval()
    data = KittiImages(paths, tuple(img_size))
    picks = np.linspace(0, len(paths) - 1, min(rows, len(paths))).astype(int)
    rgb = torch.stack([data[int(i)] for i in picks]).to(device)
    gen = torch.Generator(device=device).manual_seed(12345)
    pred, mask = model(model.normalize(rgb), generator=gen)
    pred = model.to_rgb(pred.float()).clamp(0, 1)
    target, m = model.patchify(rgb), mask.unsqueeze(-1)
    panels = [rgb, model.unpatchify(target * (1 - m) + 0.5 * m),
              model.unpatchify(target * (1 - m) + pred * m), model.unpatchify(pred)]
    titles = ["original", "input (grey = hidden 75%)", "visible + reconstructed", "raw prediction"]
    h, w = img_size
    canvas = Image.new("RGB", (w * 2, 20 + h * 2 * len(picks)), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 4), " | ".join(titles) + "  (2x2 per image)", fill="black")
    for i in range(len(picks)):
        for j, panel in enumerate(panels):
            arr = (panel[i].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
            canvas.paste(Image.fromarray(arr), (w * (j % 2), 20 + h * (2 * i + j // 2)))
    canvas.save(out_path)


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def lr_at(step, total, warmup, args):
    if step < warmup:
        return args.lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return args.min_lr + (args.lr - args.min_lr) * 0.5 * (1 + math.cos(math.pi * progress))


def param_groups(model, weight_decay, encoder_lr_scale):
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        decoder = name.startswith(("decoder_", "mask_token"))
        no_decay = p.ndim <= 1 or name in ("cls_token", "mask_token")
        groups.setdefault((decoder, no_decay), []).append(p)
    return [{"params": ps, "weight_decay": 0.0 if nd else weight_decay,
             "lr_scale": 1.0 if dec else encoder_lr_scale} for (dec, nd), ps in groups.items()]


def atomic_save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def pick_amp(choice, device):
    if device.type != "cuda" or choice == "off":
        return None
    # Native bf16 needs Ampere or newer (compute capability >= 8). PyTorch reports bf16 as
    # "supported" on older GPUs through slow emulation, so check the hardware instead.
    native_bf16 = torch.cuda.get_device_capability(device)[0] >= 8
    if choice == "bf16" or (choice == "auto" and native_bf16):
        if not native_bf16:
            print("[amp] WARNING: this GPU has no native bf16; training will be slow. Use --amp fp16.")
        return torch.bfloat16
    return torch.float16   # Turing GPUs (e.g. Quadro RTX 5000): fp16 tensor cores + grad scaling


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.output_dir)
    ckpt = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        if ckpt.get("format") != "kitti_mae_v1":
            raise ValueError("--resume needs mae_last.pth written by this script")
        keep = {"resume", "epochs", "workers", "output_dir"}
        for k, v in ckpt["args"].items():
            if k not in keep:
                setattr(args, k, v)
    elif out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; use --resume {out}/mae_last.pth or a new --output_dir")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    split = ckpt["split"] if ckpt else split_images(args.source, args.val_fraction, args.split_gap,
                                                    args.val_sequences, args.stride)
    model = MAE(args.model, tuple(args.img_size), mask_ratio=args.mask_ratio,
                norm_pix_loss=args.norm_pix_loss, drop_path=args.drop_path)
    if ckpt:
        model.load_state_dict(ckpt["model"])
    else:
        init_model(model, args.init, args.init_path)
    model.to(device)
    # EMA: a slowly moving average of the weights. It is what gets evaluated and saved; it
    # smooths out step-to-step noise, so validation keeps improving as the LR decays.
    ema = None
    if args.ema > 0:
        ema = copy.deepcopy(model).eval()
        for q in ema.parameters():
            q.requires_grad_(False)
        if ckpt and ckpt.get("ema"):
            ema.load_state_dict(ckpt["ema"])
    eval_model = ema if ema is not None else model

    amp_dtype = pick_amp(args.amp, device)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    optimizer = torch.optim.AdamW(param_groups(model, args.weight_decay, args.encoder_lr_scale),
                                  lr=args.lr, betas=(0.9, 0.95))
    start, best = 0, -float("inf")
    if ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt["scaler"] and scaler.is_enabled():   # empty when saved without fp16
            scaler.load_state_dict(ckpt["scaler"])
        start, best = ckpt["epoch"] + 1, ckpt["best"]
        random.setstate(ckpt["python_rng"])
        torch.set_rng_state(ckpt["torch_rng"])

    out.mkdir(parents=True, exist_ok=True)
    (out / "split.json").write_text(json.dumps(split, indent=1))
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    train_loader = make_loader(split["train"], args, augment=True)
    val_loader = make_loader(split["val"], args, augment=False)
    probe = [split["train"][i] for i in np.linspace(0, len(split["train"]) - 1,
                                                     min(len(split["train"]), len(split["val"]))).astype(int)]
    probe_loader = make_loader(probe, args, augment=False)
    steps_per_epoch = len(train_loader) // args.accum
    total, warmup = args.epochs * steps_per_epoch, args.warmup_epochs * steps_per_epoch
    if steps_per_epoch < 1:
        raise ValueError("Fewer training batches than --accum; reduce --batch_size or --accum")

    print(f"[data] train={len(split['train'])} val={len(split['val'])} dropped={len(split['dropped'])} "
          f"| input {args.img_size[0]}x{args.img_size[1]} -> {model.grid[0]}x{model.grid[1]} patches")
    print(f"[model] MAE-{args.model} | init={'resume' if ckpt else args.init} | mask {args.mask_ratio} | "
          f"{'norm-pix' if args.norm_pix_loss else 'pixel'} loss | amp={amp_dtype} | "
          f"effective batch {args.batch_size * args.accum} | drop_path {args.drop_path} | "
          f"EMA {args.ema if args.ema > 0 else 'off'}")

    log_path = out / "metrics.csv"
    fields = ["epoch", "train_loss", "train_probe_psnr", "val_loss", "val_psnr", "val_interp_psnr", "lr"]
    new_log = not log_path.exists()
    with log_path.open("a", newline="") as log:
        writer = csv.DictWriter(log, fieldnames=fields)
        if new_log:
            writer.writeheader()
        if start == 0:   # zero-shot quality of the starting weights on KITTI
            v = evaluate(model, val_loader, device, amp_dtype, args.eval_masks, with_baseline=True)
            p = evaluate(model, probe_loader, device, amp_dtype, 1)
            writer.writerow({"epoch": -1, "train_probe_psnr": p.get("psnr"), "val_loss": v["loss"],
                             "val_psnr": v.get("psnr"), "val_interp_psnr": v.get("interp_psnr")})
            log.flush()
            save_preview(model, split["val"], out / "reconstruction_start.png", device, args.img_size)
            print(f"[start] val loss {v['loss']:.4f} | val PSNR {v.get('psnr', float('nan')):.2f} dB | "
                  f"interpolation baseline {v.get('interp_psnr', float('nan')):.2f} dB")

        for epoch in range(start, args.epochs):
            random.seed(args.seed + epoch)
            torch.manual_seed(args.seed + epoch)
            model.train()
            loss_sum = seen = 0.0
            optimizer.zero_grad(set_to_none=True)
            for i, rgb in enumerate(train_loader):
                step = epoch * steps_per_epoch + i // args.accum
                if step >= (epoch + 1) * steps_per_epoch:
                    break   # incomplete accumulation group at the end of the epoch
                rgb = rgb.to(device, non_blocking=True)
                x = model.normalize(rgb)
                with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    pred, mask = model(x)
                loss = model.loss(x, pred, mask)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss at epoch {epoch} step {i}")
                scaler.scale(loss / args.accum).backward()
                loss_sum += loss.item() * len(rgb)
                seen += len(rgb)
                if (i + 1) % args.accum == 0:
                    lr = lr_at(step, total, warmup, args)
                    for g in optimizer.param_groups:
                        g["lr"] = lr * g["lr_scale"]
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    if ema is not None:
                        decay = min(args.ema, (1 + step) / (10 + step))
                        with torch.no_grad():
                            for e, q in zip(ema.parameters(), model.parameters()):
                                e.lerp_(q, 1 - decay)
                if (i + 1) % args.print_every == 0:
                    print(f"  ep {epoch} | {i + 1}/{len(train_loader)} | loss {loss.item():.4f}", flush=True)

            v = evaluate(eval_model, val_loader, device, amp_dtype, args.eval_masks)
            p = evaluate(eval_model, probe_loader, device, amp_dtype, 1)
            score = v.get("psnr", -v["loss"])
            improved = score > best
            best = max(best, score)
            writer.writerow({"epoch": epoch, "train_loss": loss_sum / seen, "train_probe_psnr": p.get("psnr"),
                             "val_loss": v["loss"], "val_psnr": v.get("psnr"), "lr": lr})
            log.flush()

            state = {"format": "kitti_mae_v1", "epoch": epoch, "best": best, "args": vars(args),
                     "config": model.config(), "split": split, "model": model.state_dict(),
                     "ema": ema.state_dict() if ema is not None else None,
                     "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                     "python_rng": random.getstate(), "torch_rng": torch.get_rng_state()}
            atomic_save(state, out / "mae_last.pth")
            if improved:
                atomic_save({"format": state["format"], "epoch": epoch, "config": state["config"],
                             "model": eval_model.state_dict()}, out / "mae_best.pth")
                atomic_save({"format": "kitti_mae_encoder_v1", "epoch": epoch, "config": model.config(),
                             "val_psnr": v.get("psnr"), "encoder": eval_model.encoder_state_dict(),
                             "usage": "MAE.load_encoder_for_vo(path).encode(model.normalize(rgb01)) -> (B, N, D)"},
                            out / "mae_encoder_best.pth")
            if improved or epoch % 5 == 0 or epoch == args.epochs - 1:
                save_preview(eval_model, split["val"], out / f"reconstruction_{epoch:03d}.png", device, args.img_size)
            print(f"[ep {epoch}] train loss {loss_sum / seen:.4f} | train PSNR {p.get('psnr', float('nan')):.2f} | "
                  f"val loss {v['loss']:.4f} | val PSNR {v.get('psnr', float('nan')):.2f} dB"
                  + (" BEST" if improved else ""), flush=True)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", nargs=2, action="append", metavar=("ROOT", "GLOB"), required=False,
                   help="image root and glob, repeatable")
    p.add_argument("--val_sequences", nargs="*", default=[], help="folder names held out as validation")
    p.add_argument("--val_fraction", type=float, default=0.1)
    p.add_argument("--split_gap", type=int, default=32)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--img_size", type=int, nargs=2, default=[192, 640], metavar=("H", "W"))
    p.add_argument("--model", choices=["base", "large"], default="base")
    p.add_argument("--init", choices=["mae", "mae_gan", "timm_encoder", "scratch"], default="mae",
                   help="mae: Meta MAE encoder+decoder (default); mae_gan: large only, sharper; "
                        "timm_encoder: timm MAE encoder with a new decoder")
    p.add_argument("--init_path", help="local copy of the pretrained weights (Meta .pth or HF file)")
    p.add_argument("--mask_ratio", type=float, default=0.75)
    p.add_argument("--norm_pix_loss", action="store_true", help="better features, but no PSNR/previews")
    p.add_argument("--crop_scale", type=float, nargs=2, default=[0.35, 1.0])
    p.add_argument("--hflip", type=float, default=0.5)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--accum", type=int, default=1, help="gradient accumulation steps")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--min_lr", type=float, default=1e-6)
    p.add_argument("--encoder_lr_scale", type=float, default=1.0)
    p.add_argument("--warmup_epochs", type=int, default=5)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--clip_grad", type=float, default=3.0)
    p.add_argument("--drop_path", type=float, default=0.0, help="stochastic depth in the encoder, e.g. 0.1")
    p.add_argument("--ema", type=float, default=0.0, help="EMA decay of the evaluated weights, e.g. 0.9995; 0 = off")
    p.add_argument("--amp", choices=["auto", "fp16", "bf16", "off"], default="auto")
    p.add_argument("--eval_masks", type=int, default=2)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--print_every", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output_dir", default="weights/kitti_mae_base")
    p.add_argument("--resume")
    return p


if __name__ == "__main__":
    arguments = build_parser().parse_args()
    if not arguments.resume and not arguments.source:
        raise SystemExit("--source ROOT GLOB is required (unless --resume)")
    train(arguments)