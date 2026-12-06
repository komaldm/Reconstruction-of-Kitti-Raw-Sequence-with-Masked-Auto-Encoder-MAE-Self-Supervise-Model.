
import argparse
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]


def read(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    col = lambda k: np.array([float(r[k]) if r.get(k) not in (None, "") else np.nan for r in rows])
    return {k: col(k) for k in ("epoch", "train_loss", "val_loss", "val_trans_rmse_m", "val_rot_rmse_deg")}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True, help='"Label=path/to/metrics.csv" pairs')
    p.add_argument("--out", default="figures/losses")
    p.add_argument("--skip_epoch0", action="store_true", help="leave out the epoch-0 evaluation before training")
    a = p.parse_args()
    runs = [(lab, read(path)) for lab, path in (r.split("=", 1) for r in a.runs)]
    os.makedirs(a.out, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.size": 9})

    def draw(ax, kind):
        for i, (lab, m) in enumerate(runs):
            c = COLORS[i % len(COLORS)]
            ep = m["epoch"]
            keep = ep >= (1 if a.skip_epoch0 else 0)
            best = int(np.nanargmin(np.where(ep >= 1, m["val_loss"], np.nan)))
            if kind == "loss":
                ax.plot(ep[keep & ~np.isnan(m["train_loss"])], m["train_loss"][keep & ~np.isnan(m["train_loss"])],
                        color=c, lw=1.3, label=f"{lab}, training")
                ax.plot(ep[keep], m["val_loss"][keep], color=c, lw=1.3, ls="--", label=f"{lab}, validation")
                y, ylab = m["val_loss"], "Loss (MSE, normalised)"
            elif kind == "trans":
                y, ylab = m["val_trans_rmse_m"] * 100, "Validation translation RMSE (cm)"
                ax.plot(ep[keep], y[keep], color=c, lw=1.3, label=lab)
            else:
                y, ylab = m["val_rot_rmse_deg"], "Validation rotation RMSE (deg)"
                ax.plot(ep[keep], y[keep], color=c, lw=1.3, label=lab)
            ax.plot(ep[best], y[best], "o", color=c, ms=5)
            ax.axvline(ep[best], color=c, ls=":", lw=0.9)
            ax.set_ylabel(ylab)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, framealpha=0.85)

    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, kind, tag in zip(axs, ("loss", "trans", "rot"), ("(a)", "(b)", "(c)")):
        draw(ax, kind)
        ax.set_title(tag, loc="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(a.out, f"curves.{ext}"), dpi=300)
    for kind, name in (("loss", "loss"), ("trans", "val_trans"), ("rot", "val_rot")):
        f, ax = plt.subplots(figsize=(5, 3.8))
        draw(ax, kind)
        f.tight_layout()
        for ext in ("png", "pdf"):
            f.savefig(os.path.join(a.out, f"{name}.{ext}"), dpi=300)
        plt.close(f)
    for lab, m in runs:
        b = int(np.nanargmin(np.where(m["epoch"] >= 1, m["val_loss"], np.nan)))
        print(f"[{lab}] best epoch {int(m['epoch'][b])}: val loss {m['val_loss'][b]:.4f}, "
              f"trans {m['val_trans_rmse_m'][b] * 100:.2f} cm, rot {m['val_rot_rmse_deg'][b]:.3f} deg")
    print(f"[saved] {a.out}/curves.png and the single panels")


if __name__ == "__main__":
    main()