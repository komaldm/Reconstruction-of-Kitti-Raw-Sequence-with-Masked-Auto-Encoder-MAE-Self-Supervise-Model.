
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STYLES = [  # GT is drawn separately in black
    dict(color="#1f77b4", ls="-", lw=1.4),    # run 1
    dict(color="#d62728", ls="-", lw=1.4),    # run 2
    dict(color="#2ca02c", ls="--", lw=1.4),   # run 3
    dict(color="#9467bd", ls="-.", lw=1.4),   # run 4
]


def read_kitti(path):
    """KITTI pose file -> (N, 4, 4)."""
    m = np.loadtxt(path).reshape(-1, 3, 4)
    T = np.tile(np.eye(4), (len(m), 1, 1))
    T[:, :3, :] = m
    return T


def from_repo_npy(path, n_frames=None):
    """Window predictions of the original repo -> (N, 4, 4) trajectory, frame 0 at the identity."""
    from vo_data import denormalize_label, vector_to_relative
    pred = np.load(path)                                   # (n_windows, w-1, 6)
    w1 = pred.shape[1]
    # stride-1 windows of w frames: average every frame pair over the windows that contain it
    n_pairs = pred.shape[0] + w1 - 1
    acc, cnt = np.zeros((n_pairs, 6)), np.zeros(n_pairs)
    for i in range(pred.shape[0]):
        acc[i:i + w1] += pred[i]
        cnt[i:i + w1] += 1
    pairs = acc / cnt[:, None]
    T = [np.eye(4)]
    for v in denormalize_label(pairs):
        T.append(T[-1] @ vector_to_relative(v))
    return np.stack(T)


def load_run(folder, seq):
    txt = os.path.join(folder, "pred_poses", f"{seq}.txt")
    npy = os.path.join(folder, f"pred_poses_{seq}.npy")
    if os.path.exists(txt):
        return read_kitti(txt)
    if os.path.exists(npy):
        return from_repo_npy(npy)
    raise FileNotFoundError(f"no pred_poses/{seq}.txt or pred_poses_{seq}.npy in {folder}")


def umeyama(src, dst, with_scale=True):
    """Similarity transform (s, R, t) that maps src (N,3) onto dst (N,3) in the least-squares sense."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = (np.trace(np.diag(D) @ S) / (xs ** 2).sum(1).mean()) if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True, help='"Label=folder" pairs, drawn in this order')
    p.add_argument("--gt_dir", required=True)
    p.add_argument("--sequences", nargs="+", default=["01", "03", "04", "06", "07", "10"])
    p.add_argument("--out", default="figures/trajectories")
    p.add_argument("--no_ate", action="store_true", help="leave the ATE out of the legend")
    a = p.parse_args()
    runs = [r.split("=", 1) for r in a.runs]
    os.makedirs(a.out, exist_ok=True)

    plt.rcParams.update({"font.family": "serif", "font.size": 9})
    ncol = min(3, len(a.sequences))
    nrow = int(np.ceil(len(a.sequences) / ncol))
    fig_all, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.9 * nrow), squeeze=False)

    for k, seq in enumerate(a.sequences):
        gt = read_kitti(os.path.join(a.gt_dir, f"{seq}.txt"))
        gt = np.linalg.inv(gt[0]) @ gt                       # frame 0 at the identity, as for the metrics
        gpos = gt[:, :3, 3]
        fig, ax = plt.subplots(figsize=(4.6, 4.2))
        for target in (ax, axes[k // ncol][k % ncol]):
            target.plot(gpos[:, 0], gpos[:, 2], color="black", lw=1.6, label="Ground truth")
            target.plot(gpos[0, 0], gpos[0, 2], "ks", ms=4)
        for i, (label, folder) in enumerate(runs):
            T = load_run(folder, seq)
            n = min(len(T), len(gt))
            pos = T[:n, :3, 3]
            s, R, t = umeyama(pos, gpos[:n])
            aligned = (s * (R @ pos.T)).T + t
            ate = float(np.sqrt(((aligned - gpos[:n]) ** 2).sum(1).mean()))
            name = label if a.no_ate else f"{label} (ATE {ate:.1f} m)"
            for target in (ax, axes[k // ncol][k % ncol]):
                target.plot(aligned[:, 0], aligned[:, 2], label=name, **STYLES[i % len(STYLES)])
        for target in (ax, axes[k // ncol][k % ncol]):
            target.set_title(f"Sequence {seq}")
            target.set_xlabel("x (m)")
            target.set_ylabel("z (m)")
            target.set_aspect("equal", adjustable="datalim")
            target.grid(alpha=0.3)
            target.legend(fontsize=7, loc="best", framealpha=0.85)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(a.out, f"traj_{seq}.{ext}"), dpi=300)
        plt.close(fig)
        print(f"[saved] {a.out}/traj_{seq}.png")

    for k in range(len(a.sequences), nrow * ncol):
        axes[k // ncol][k % ncol].axis("off")
    fig_all.tight_layout()
    for ext in ("png", "pdf"):
        fig_all.savefig(os.path.join(a.out, f"traj_all.{ext}"), dpi=300)
    print(f"[saved] {a.out}/traj_all.png")


if __name__ == "__main__":
    main()