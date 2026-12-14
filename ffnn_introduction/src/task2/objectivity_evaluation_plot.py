import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({'font.size': 14})

# objectivity errors over training steps (see pann_objectivity.py):
# column 0: error in W, column 1: error in P (deformation-gradient-based model, rotated test data)
# note: files are saved every 25 steps, so the latest available is test_error_W_P_175.txt
data = np.loadtxt("test_error_W_P_175.txt")
steps = np.arange(data.shape[0])
error_W = data[:, 0]
error_P = data[:, 1]

fig, ax = plt.subplots(figsize=(16, 9), tight_layout=True)

ax.plot(steps, error_W, color="#0072B2", ls="-", lw=2, label="error in $W$")
ax.plot(steps, error_P, color="#D55E00", ls="--", lw=2, label="error in $P$")

ax.set_yscale("log")  # values span ~1e6 ... 1e9
ax.set_xlabel("training step")
ax.set_ylabel("objectivity error")
ax.set_title("Objectivity error evaluation: $F$-based model on rotated test data")
ax.grid(alpha=0.3)
ax.legend()

fig.savefig("images/objectivity_evaluation.png", dpi=150)
plt.show()
