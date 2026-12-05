import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from data_import import CALIBRATION_DIR, TEST_DIR, read_data_from_file

font = {'size'   : 8}
matplotlib.rc('font', **font)

train_data_files = ("uniaxial", "biaxial")
train_data_files = ("uniaxial", "biaxial", "pure_shear")
test_file = "biax_test"
test_file = "mixed_test"

# select components to plot:
components = [(0, 0), (1, 1), (2, 2), (0, 1), ]
test_data_path = TEST_DIR / f"{test_file}.txt"



paths = tuple(CALIBRATION_DIR / f"{f}.txt" for f in train_data_files) + (test_data_path,)
names = ("uniaxial", "biaxial", "test")
names = ("uniaxial", "biaxial", "pure_shear", "test")


# one subplot per component; use plt.subplots(len(components), 1) for stacked instead
fig, axes = plt.subplots(1, len(components), figsize=(15, 4))

for idx, path in enumerate(paths):
    deformation, stress, energy_density = read_data_from_file(path, is_path=True)

    # STRAIN COMPUTATION:
    unity = np.broadcast_to(np.identity(deformation.shape[1]), deformation.shape)
    displacement = deformation - unity
    strain = 0.5 * (displacement + np.transpose(displacement, axes=(0, 2, 1)))

    for k, (r, c) in enumerate(components):
        axes[k].scatter(strain[:, r, c], stress[:, r, c],
                        label=f"{names[idx]} " + rf"$\sigma {r + 1,c + 1}$")

for ax, (r, c) in zip(axes, components):
    ax.set_title(rf"$\sigma {r+1,c+1}$")
    ax.set_xlabel(r"strain $\epsilon$")
    ax.grid()
    ax.legend()
axes[0].set_ylabel(r"stress $\sigma$")

plt.show()
