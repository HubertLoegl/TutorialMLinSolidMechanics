"""Relative stress error of the naive FFNN (C -> P), unweighted vs. weighted (1/w) loss.

Each variant is trained N_RUNS times with different random seeds. For every
load path the relative error

    e_rel = ||P_model - P_data||_F / ||P_data||_F      (over all samples of the path)

is computed (same definition as in generalization.py) and averaged over the runs.

Output:
    - table on the console (mean ± std in %)
    - images/naive_ffnn/rel_stress_error_weighting.csv   (data for the bar plot)
    - images/naive_ffnn/rel_stress_error_weighting.png   (bar plot, log scale)

Template: naive_ffnn.py
"""

import csv
import datetime
import time

import jax
import jax.numpy as jnp
import jax.random as jrandom
import klax
import matplotlib.pyplot as plt
import numpy as np
from data_import import (
    IMAGES_DIR,
    TEST_DIR,
    calculate_load_path_weights,
    read_data_from_file,
)
from models import FFNN

from tmlsm.losses import WeightedMSE

# ============================================================================
# Parameters (same as naive_ffnn.py)
# ============================================================================

input_dim = 6
output_dim = 9
nodes_per_layer = 16
number_hidden_layers = 2
activation_fct = jax.nn.softplus
batch_size = 32
number_training_steps = 50_000

N_RUNS = 5  # trainings per variant
VARIANTS = {"unweighted": False, "weighted (1/w)": True}

CALIBRATION_FILES = ["uniaxial", "biaxial", "pure_shear"]
TEST_FILES = ["biax", "mixed"]
CASE_LABELS = ["Uniaxial\n(cal.)", "Biaxial\n(cal.)", "Pure shear\n(cal.)", "Biax test", "Mixed test"]

OUT_DIR = IMAGES_DIR / "naive_ffnn"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================================
# Data
# ============================================================================

def to_input_output(deformation, stress):
    """F, P -> (C in Voigt notation [6], P row-major [9])."""
    C = deformation.transpose(0, 2, 1) @ deformation
    x = jnp.stack((C[:, 0, 0], C[:, 1, 1], C[:, 2, 2],
                   C[:, 1, 2], C[:, 0, 2], C[:, 0, 1]), axis=-1)
    y = jnp.asarray(stress.reshape(-1, 9))
    return x, y


cal_x, cal_y, cal_stress = [], [], []
for file in CALIBRATION_FILES:
    F, P, _ = read_data_from_file(file)
    x, y = to_input_output(F, P)
    cal_x.append(x)
    cal_y.append(y)
    cal_stress.append(P)

test_x, test_y = [], []
for file in TEST_FILES:
    F, P, _ = read_data_from_file(TEST_DIR / f"{file}_test.txt", is_path=True)
    x, y = to_input_output(F, P)
    test_x.append(x)
    test_y.append(y)

# all evaluation cases in plot order
eval_x = cal_x + test_x
eval_y = cal_y + test_y

x_train = jnp.concatenate(cal_x, axis=0)
y_train = jnp.concatenate(cal_y, axis=0)


def sample_weights(weighted: bool):
    if weighted:
        lp_weights = calculate_load_path_weights(cal_stress)
    else:
        lp_weights = jnp.ones(len(cal_stress))
    return jnp.concatenate([jnp.full((x.shape[0],), w) for x, w in zip(cal_x, lp_weights)])


def relative_error(model, x, y):
    y_pred = jax.vmap(model)(x)
    return float(jnp.linalg.norm(y_pred - y) / jnp.linalg.norm(y))


# ============================================================================
# Training loop: N_RUNS per variant
# ============================================================================

# errors[variant] -> array (N_RUNS, n_cases)
errors = {name: np.zeros((N_RUNS, len(CASE_LABELS))) for name in VARIANTS}
base_seed = time.time_ns() % (2**31)

t_start = datetime.datetime.now()
for name, weighted in VARIANTS.items():
    w_train = sample_weights(weighted)
    for run in range(N_RUNS):
        # same seeds for both variants -> identical initialisations, fair comparison
        key = jrandom.PRNGKey(base_seed + run)
        k_model, k_fit = jrandom.split(key)

        model = FFNN(input_dim, output_dim, nodes_per_layer, number_hidden_layers,
                     activation_fct, key=k_model)

        t1 = time.time()
        model, _ = klax.fit(
            model,
            (x_train, (y_train, w_train)),
            batch_size=batch_size,
            steps=number_training_steps,
            loss_fn=WeightedMSE(),
            history=klax.HistoryCallback(log_every=1000, verbose=False),
            key=k_fit,
        )
        model = klax.finalize(model)

        for c, (x, y) in enumerate(zip(eval_x, eval_y)):
            errors[name][run, c] = relative_error(model, x, y)

        err_str = ", ".join(f"{100 * e:.2f}" for e in errors[name][run])
        print(f"[{name}] run {run + 1}/{N_RUNS} ({time.time() - t1:.0f} s): rel. errors [%] = {err_str}")

print(f"\nTotal time: {datetime.datetime.now() - t_start}")


# ============================================================================
# Mean over runs -> table + CSV
# ============================================================================

mean = {name: 100 * errors[name].mean(axis=0) for name in VARIANTS}
std = {name: 100 * errors[name].std(axis=0) for name in VARIANTS}

print(f"\nMean relative stress error over {N_RUNS} runs [%]:")
print(f"{'case':<22}" + "".join(f"{name:>24}" for name in VARIANTS))
for c, label in enumerate(CASE_LABELS):
    row = "".join(f"{mean[n][c]:>14.2f} ± {std[n][c]:<7.2f}" for n in VARIANTS)
    print(f"{label.replace(chr(10), ' '):<22}{row}")

csv_path = OUT_DIR / "rel_stress_error_weighting.csv"
with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["case"]
                    + [f"{n} mean [%]" for n in VARIANTS]
                    + [f"{n} std [%]" for n in VARIANTS]
                    + [f"{n} run{r + 1} [%]" for n in VARIANTS for r in range(N_RUNS)])
    for c, label in enumerate(CASE_LABELS):
        writer.writerow([label.replace("\n", " ")]
                        + [f"{mean[n][c]:.4f}" for n in VARIANTS]
                        + [f"{std[n][c]:.4f}" for n in VARIANTS]
                        + [f"{100 * errors[n][r, c]:.4f}" for n in VARIANTS for r in range(N_RUNS)])
print(f"\nData saved to {csv_path}")


# ============================================================================
# Bar plot (same layout as the slide)
# ============================================================================

colors = {"unweighted": "#a0c4f0", "weighted (1/w)": "#2a7de1"}
legend = {"unweighted": "unweighted", "weighted (1/w)": r"weighted ($1/w$)"}
x_pos = np.arange(len(CASE_LABELS))
bar_w = 0.38

fig, ax = plt.subplots(figsize=(10, 4.2))
ax.axvspan(len(CALIBRATION_FILES) - 0.5, len(CASE_LABELS) - 0.5, color="0.95", zorder=0)
for i, name in enumerate(VARIANTS):
    offset = (i - 0.5) * (bar_w + 0.02)
    bars = ax.bar(x_pos + offset, mean[name], bar_w, color=colors[name], label=legend[name], zorder=2)
    for b, val in zip(bars, mean[name]):
        ax.text(b.get_x() + b.get_width() / 2, val * 1.15, f"{val:.1f}",
                ha="center", va="bottom", fontsize=9, color="0.25")

ax.set_yscale("log")
ax.set_ylim(1e-1, 1e2 if 1.5 * max(m.max() for m in mean.values()) < 1e2 else 1e3)
ax.set_ylabel("rel. stress error [%]")
ax.set_xticks(x_pos, CASE_LABELS)
ax.set_xlim(-0.5, len(CASE_LABELS) - 0.5)
ax.grid(axis="y", color="0.88", zorder=1)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()

png_path = OUT_DIR / "rel_stress_error_weighting.png"
fig.savefig(png_path, dpi=300, bbox_inches="tight")
print(f"Plot saved to {png_path}")
plt.show()
