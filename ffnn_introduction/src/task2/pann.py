from models import PANN, Sobolev
from tmlsm.losses import SobolevMSE
from data_import import read_data_from_file

import jax
import jax.numpy as jnp
import jax.random as jrandom
import time
import datetime
import klax
import matplotlib
import matplotlib.pyplot as plt




# ============================================================================
# Model Parameters
# ============================================================================

nodes_per_layer = 16
number_hidden_layers = 2
activation_fct = jax.nn.softplus
batch_size = 32
number_training_steps = 10_000
weight_function = 1.0
weight_gradient = 1.0

# model key
key = jrandom.PRNGKey(time.time_ns())
keys = jrandom.split(key, 2)

# create ICNN
model = Sobolev(PANN(nodes_per_layer, number_hidden_layers, activation_fct, key=keys[0]))


# ============================================================================
# Load calibration data and compute invariants
# ============================================================================

file = ("uniaxial", "biaxial", "pure_shear")
# all_inv1 = []
# all_inv2 = []
# all_inv3 = []
# all_inv4 = []
# all_inv5 = []
# all_pot = []
# all_stress = []
# for f in file:
#     deformation_grad, stress, energy_density = read_data_from_file(f)
#
#     inv1, inv2, inv3, inv4, inv5, pot = bulk_compute_invariants(deformation_grad)
#     all_inv1.append(jnp.asarray(inv1))
#     all_inv2.append(jnp.asarray(inv2))
#     all_inv3.append(jnp.asarray(inv3))
#     all_inv4.append(jnp.asarray(inv4))
#     all_inv5.append(jnp.asarray(inv5))
#     all_pot.append(jnp.asarray(pot))
#     all_stress.append(jnp.asarray(stress))
#
#
# input_data = jnp.stack((all_inv1, all_inv3, -1*jnp.array(all_inv3), all_inv4, all_inv5))

all_deformation_grad = []
all_stress = []
all_energy_density = []
for f in file:
    deformation_grad, stress, energy_density = read_data_from_file(f)
    all_deformation_grad.append(jnp.asarray(deformation_grad).reshape((-1,9)))
    all_stress.append(jnp.asarray(stress).reshape((-1,9)))
    all_energy_density.append(jnp.asarray(energy_density))

input_data = jnp.asarray(jnp.concat((all_deformation_grad[0], all_deformation_grad[1], all_deformation_grad[2])))
print(input_data.shape)

output_data = jnp.asarray(jnp.concat((all_energy_density[0], all_energy_density[1], all_energy_density[2])))
output_grad = jnp.asarray(jnp.concat((all_stress[0], all_stress[1], all_stress[2])))

t1 = datetime.datetime.now()
print(f"\nStarting training at: {t1}")


model, history = klax.fit(model,
                    (input_data, (output_data, output_grad)),
                    batch_size=batch_size,
                    steps=number_training_steps,
                    loss_fn=SobolevMSE(weight_function, weight_gradient),
                    key= keys[1])

t2 = datetime.datetime.now()
print(f"Training completed at: {t2}")
print(f"It took {t2 - t1} (sec) to calibrate the model")

# Plot training history
history.plot()

# Finalize model
model = klax.finalize(model)

# ============================================================================
# Evaluation on Interpolation Data
# ============================================================================

# Evaluate model interpolation for each load path
components = [(0,0), (0,1), (0,2), (1,0), (1,1), (1,2), (2,0), (2,1), (2,2)]

fig, axes = plt.subplots(3,3,figsize=(16,14), squeeze=False)

for idx,f in enumerate(file):
    model_energy_density, model_stress = jax.vmap(model)(all_deformation_grad[idx])

    for i in range(3):
        for j in range(3):
            ax = axes[i,j]
            ax.scatter(
                all_deformation_grad[idx][:, i],
                all_stress[idx][:,i],
                label=f"{f}-calibration",
                s=6,
                marker="s"
            )
            ax.scatter(
                all_deformation_grad[idx][:, i],
                model_stress[:, i],
                label=f"{f}-model",
                s=6,
                marker="."
            )
            ax.set_xlabel(r"strain in $\epsilon$" + str(components[i]) + "-direction")
            ax.set_ylabel(r"stress in $\sigma$"  + str(components[i]) + "-direction")
            # ax.set_title(f"{str(components[])}")
            ax.legend()

plt.show()
# for idx, file in enumerate(file):
#     model_energy_density, model_stress = jax.vmap(model)(all_deformation_grad[idx])
#
#     for i in range(all_stress[idx].shape[1]):
#         fig, ax = plt.subplots()
#         ax.scatter(
#             all_deformation_grad[idx][:, i],
#             all_stress[idx][:,i],
#             label="calibration data",
#             s=6,
#             marker="s"
#         )
#         ax.scatter(
#             all_deformation_grad[idx][:, i],
#             model_stress[:,i],
#             label="model data",
#             s=6,
#             marker="."
#         )
#         ax.set_xlabel(r"strain in $\epsilon$" + str(components[i]) + "-direction")
#         ax.set_ylabel(r"stress in $\sigma$"  + str(components[i]) + "-direction")
#         ax.set_title(f"{file} - { str(components[i])}")
#         ax.legend()
        # plt.savefig(
        #     f"images/naive_ffnn/interpolation_{"weighted_" if load_path_weighting else ""}{file}_stress_in_{i + 1}{j + 1}.png",
        #     bbox_inches='tight',
        #     dpi=300,  # Higher resolution
        #     transparent=False  # White background
        #     )
        # plt.close()
plt.show()