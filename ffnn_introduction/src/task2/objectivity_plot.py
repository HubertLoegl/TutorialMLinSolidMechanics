import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({'font.size': 14})
# objectivity errors (see pann_objectivity.py):
# invariant-based model (W, P), deformation-gradient-based model (W, P)
y = np.array([4.54e-8, 4.96e-7, 112.8e3, 188.4e3, 82.8e3,128.4e3])
labels = ["invariant-based\n$W$", "invariant-based\n$P$",
          "$F$-based\n$W$", "$F$-based\n$P$","$F$-based\n$W$ - test", "$F$-based\n$P$ - test"]

fig, ax = plt.subplots(figsize=(16, 9), tight_layout=True)

bars = ax.bar(labels, y, color=["#009E73", "#56B4E9", "#D55E00", "#E69F00"])

# value labels on top of each bar
for bar, value in zip(bars, y):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.2e}",
            ha="center", va="bottom", fontsize=9)

ax.set_yscale("log")  # values span 1e-8 ... 1e5
ax.set_ylabel("objectivity error")
ax.set_title("Objectivity error: invariant-based vs $F$-based model")
ax.grid(axis="y", alpha=0.3)

plt.show()
