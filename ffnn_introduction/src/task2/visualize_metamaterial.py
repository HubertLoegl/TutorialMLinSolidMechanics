import numpy as np
import matplotlib.pyplot as plt
from data_import import read_metamaterial_data, METAMATERIAL_DIR

CELL = "BCC"

files = ("uniaxial", "biaxial", "planar", "shear", "volumetric", "test1", "test2", "test3")
# files = ("uniaxial", "shear",)

paths = [METAMATERIAL_DIR / f"{CELL}_{f}.txt" for f in files]

# Okabe-Ito palette: one color per load path
okabe_ito = ['#E69F00', '#56B4E9', '#009E73', '#F0E442',
             '#0072B2', '#D55E00', '#CC79A7', '#000000']
plt.rcParams['axes.prop_cycle'] = plt.cycler(color=okabe_ito)

data = [read_metamaterial_data(p, is_path=True) for p in paths]  # (F, P, W) per load path

# cubic symmetry: the normal components plus one shear component suffice
components = [(0, 0), (1, 1), (2, 2), (0, 1)]

fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True, sharex=True)
for (i, j), ax in zip(components, axes.flat):
    for name, (F, P, W) in zip(files, data):
        ax.plot(F[:, i, j], P[:, i, j], lw=1, marker="o", ms=3, markevery=15, label=name)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_yscale("symlog", linthresh=10)
    ax.set_title(rf"$P_{{{i+1}{j+1}}}$ vs $F_{{{i+1}{j+1}}}$")
    ax.set_xlabel(r"deformation gradient $F$")
    ax.set_ylabel(r"stress $P$")
    ax.grid()
handles, labels = axes.flat[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside right center", title="load path")

# energy density vs deformation magnitude (works for shear too, where F11 is constant)
fig2, ax2 = plt.subplots(figsize=(7, 5), constrained_layout=True)
for name, (F, P, W) in zip(files, data):
    ax2.plot(np.linalg.norm(F - np.eye(3), axis=(1, 2)), W,
             lw=1, marker="o", ms=3, markevery=15, label=name)
ax2.set_xlabel(r"$\|F - I\|$")
ax2.set_ylabel(r"energy density $W$")
ax2.grid()
ax2.legend()

plt.show()
