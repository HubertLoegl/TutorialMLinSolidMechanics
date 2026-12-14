import numpy as np
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 14})

BATCH_SIZE = 32  # standard batch size for NN training

rng = np.random.default_rng(seed=42)

# 32 random 2D points drawn from a shifted, anisotropic Gaussian so that
# the effect of batch normalization is clearly visible (all points inside
# the fixed plotting domain [-6, 6] x [-6, 6])
batch = rng.normal(loc=[2.0, -1.0], scale=[1.8, 0.9], size=(BATCH_SIZE, 2))


def batch_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Normalize each feature (column) across the batch (rows)."""
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    return (x - mean) / (std + eps)


batch_normed = batch_normalize(batch)

print(f"before batch norm: mean = {batch.mean(axis=0).round(3)}, "
      f"std = {batch.std(axis=0).round(3)}")
print(f"after  batch norm: mean = {batch_normed.mean(axis=0).round(3)}, "
      f"std = {batch_normed.std(axis=0).round(3)}")

# identical plotting area (axes rectangle) in both figures
AXES_RECT = [0.125, 0.11, 0.75, 0.77]
marker_size= 100
for points, title in ((batch, "before batch normalization"),
                      (batch_normed, "after batch normalization")):
    fig, ax = plt.subplots(figsize=(8, 8), tight_layout=True)
    ax.set_position(AXES_RECT)
    ax.scatter(points[:, 0], points[:, 1], alpha=0.7, label="batch points", s=marker_size)
    ax.scatter(*points.mean(axis=0), marker="x", s=200, c="red",
               linewidths=3, label="batch mean", zorder=5)
    ax.axhline(0, color="gray", lw=0.8)
    ax.axvline(0, color="gray", lw=0.8)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title)
    ax.grid()
    # fixed domain so before/after can be compared directly
    ax.set_xlim(-6, 6)
    ax.set_ylim(-6, 6)
    ax.set_aspect("equal")  # identical limits -> identical axes box

    # if title.startswith("after"):
    #     # dashed lines at +/-1: after batch norm the point cloud has
    #     # per-feature standard deviation 1
    #     for v in (1, -1):
    #         ax.axhline(v, ls="--", color="red",
    #                    label=r"$\pm 1$ (unit std)" if v == 1 else None)
    #         ax.axvline(v, ls="--", color="red")
    ax.legend()

plt.show()
