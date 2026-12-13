import numpy as np
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from pathlib import Path

DATA_DIR = Path(__file__).parent  # the 15 .txt files sit next to this script
plt.rcParams.update({'font.size': 14})

# Define the Okabe-Ito palette
okabe_ito = ['#E69F00', '#56B4E9', '#009E73', '#F0E442',
             '#0072B2', '#D55E00', '#CC79A7', '#000000']
plt.rcParams['axes.prop_cycle'] = plt.cycler(color=okabe_ito)

N_RUNS = 5

# ---- load the 15 files ---------------------------------------------------
runs = []  # each entry: (number_files, loss_ffnn, loss_pann)
for i in range(N_RUNS):
    x = np.loadtxt(DATA_DIR / f"number_files_{i}.txt")
    # first loss entry is inf (initial epoch) -> drop it so x and y align
    loss_ffnn = np.loadtxt(DATA_DIR / f"test_loss_FFNN_{i}.txt")[1:]
    loss_pann = np.loadtxt(DATA_DIR / f"test_loss_PANN_{i}.txt")[1:]
    runs.append((x, loss_ffnn, loss_pann))

# ---- common x values -----------------------------------------------------
# All runs share the same x grid (10, 12, 14, ...), only the lengths differ,
# so truncating to the shortest run aligns all 5 runs exactly.
min_len = min(len(x) for x, _, _ in runs)
x = runs[0][0][:min_len]
assert all(np.allclose(r[0][:min_len], x) for r in runs), "x grids differ between runs"

ffnn = np.stack([y[:min_len] for _, y, _ in runs], axis=1)  # (n_points, 5)
pann = np.stack([y[:min_len] for _, _, y in runs], axis=1)  # (n_points, 5)

# ---- mean and std over the 5 repetitions --------------------------------
mean_ffnn, std_ffnn = ffnn.mean(axis=1), ffnn.std(axis=1, ddof=1)
mean_pann, std_pann = pann.mean(axis=1), pann.std(axis=1, ddof=1)

# ---- plot ----------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 4.5), tight_layout=True)

# individual runs, faint
for i, (xi, y_ffnn, y_pann) in enumerate(runs):
    ax.plot(xi, y_ffnn, color=okabe_ito[i], alpha=0.3, ls="-")
    ax.plot(xi, y_pann, color=okabe_ito[i], alpha=0.3, ls="--")

# mean +/- std over the 5 runs
ffnn_line, = ax.plot(x, mean_ffnn, color="#0072B2", ls="-", lw=2)
ffnn_band = ax.fill_between(x, mean_ffnn - std_ffnn, mean_ffnn + std_ffnn,
                            color="#0072B2", alpha=0.2)
pann_line, = ax.plot(x, mean_pann, color="#D55E00", ls="-", lw=2)
pann_band = ax.fill_between(x, mean_pann - std_pann, mean_pann + std_pann,
                            color="#D55E00", alpha=0.2)

ax.set_yscale('log')
ax.set_xlabel("number of training files")
ax.set_ylabel("test loss")
ax.set_title("Nodes per layer: 16, Number hidden layers: 5")
# one legend entry per model: line symbol overlaid with the std band
ax.legend([(ffnn_line, ffnn_band), (pann_line, pann_band)], ["FFNN", "PANN"],
          handler_map={tuple: HandlerTuple(ndivide=None)})
plt.show()
