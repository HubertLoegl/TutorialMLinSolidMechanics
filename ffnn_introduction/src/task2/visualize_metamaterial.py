import matplotlib.pyplot as plt
from data_import import read_metamaterial_data, METAMATERIAL_DIR
import jax.numpy as jnp

CELL = "BCC"

files = ("uniaxial", "biaxial", "planar", "shear", "volumetric", "test1", "test2", "test3")
files = ("uniaxial","shear",)

paths = tuple(METAMATERIAL_DIR / f"{CELL}_{f}.txt" for f in files)

components = [(0, 0), (0, 1), (0,2), (1,0), (1, 1), (1,2), (2,0), (2,1), (2, 2), ]

fig, axes = plt.subplots(3, 3, figsize=(12, 12), constrained_layout=True)

for idx, path in enumerate(paths):
    deformation_grad, pk_stress, energy_density = read_metamaterial_data(path, is_path=True)

    # # STRAIN COMPUTATION:
    # unity = jnp.broadcast_to(jnp.identity(deformation_grad.shape[1]), deformation_grad.shape)
    # displacement = deformation_grad - unity
    # strain = 0.5 * (displacement + jnp.transpose(displacement, axes=(0, 2, 1)))
    # strain = deformation_grad
    for i in range(3):
        for j in range(3):
            ax = axes[i, j]
            ax.scatter(deformation_grad[:, i, j], pk_stress[:, i, j], label=f"{files[idx]} "+ rf"$P$ {i + 1,j + 1}")

for i in range(3):
    for j in range(3):
        ax = axes[i, j]
        ax.set_title(rf"P {i + 1, j + 1}")
        ax.set_xlabel(r"deformation gradient $F$")
        ax.grid()
        ax.legend()
        ax.set_ylabel(r"stress $P$")

plt.show()