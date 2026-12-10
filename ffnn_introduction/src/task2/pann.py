import datetime
import time

import jax
import jax.numpy as jnp
import jax.random as jrandom
import klax
import matplotlib.pyplot as plt
from data_import import TEST_DIR, calculate_load_path_weights, read_data_from_file
from models import PANN, Sobolev

from tmlsm.losses import WeightedSobolevMSE

plt.rcParams.update({'font.size': 14})
# ============================================================================
# Model Parameters
# ============================================================================

nodes_per_layer = 16
number_hidden_layers = 2
activation_fct = jax.nn.softplus
batch_size = 32
number_training_steps = 30_000
weight_function = 0.0
weight_gradient = 1.0
load_path_weighting = True

# calibration data files
file = ("uniaxial", "biaxial", "pure_shear")

# model key
key = jrandom.PRNGKey(time.time_ns())
keys = jrandom.split(key, 2)

# create ICNN
model = Sobolev(PANN(nodes_per_layer, number_hidden_layers, activation_fct, key=keys[0]))


# ============================================================================
# Load calibration data and compute load path weights
# ============================================================================


all_deformation_grad = []
all_stress = []
all_energy_density = []
weights = []
for f in file:
    deformation_grad, stress, energy_density = read_data_from_file(f)

    all_deformation_grad.append(jnp.asarray(deformation_grad).reshape((-1,9)))
    all_stress.append(jnp.asarray(stress).reshape((-1,9)))
    all_energy_density.append(jnp.asarray(energy_density))
    weights.append(calculate_load_path_weights(stress))

weights = jnp.asarray(weights).flatten()
print(f"Load path weights (1/w): {weights}")


# ============================================================================
# Create per-sample weights by repeating each load path's weight
# ============================================================================
sample_weights = []
for i, input_data in enumerate(all_deformation_grad):
    n_samples = input_data.shape[0]
    # Repeat the load path weight for all samples in that path
    sample_weights.append(jnp.full((n_samples,), weights[i]))


sample_weights_combined = jnp.concatenate(sample_weights, axis=0)

# ============================================================================
# Create input data, output data and output gradient data
# ============================================================================
input_data = jnp.asarray(jnp.concatenate(all_deformation_grad, axis=0))
output_data = jnp.asarray(jnp.concat(all_energy_density, axis=0))
output_grad = jnp.asarray(jnp.concat(all_stress, axis=0))

t1 = datetime.datetime.now()
print(f"\nStarting training at: {t1}")


model, history = klax.fit(model,
                    (input_data, (output_data, output_grad, sample_weights_combined)),
                    batch_size=batch_size,
                    steps=number_training_steps,
                    loss_fn=WeightedSobolevMSE(weight_function, weight_gradient),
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
# components = [(0,0), (0,1), (0,2), (1,0), (1,1), (1,2), (2,0), (2,1), (2,2)]
components = [(0,0), (2,2)]

colors_calibration = ["#56B4E9",  "#009E73",  "#FFB558"]
colors_test = ["#0072B2", "#0B4F4A", "#D55E00"]
marker_size = 30 # 18
marker = ["o", "^","s", "P"]
take_every = 4

# fig, axes = plt.subplots(3,3,figsize=(15,14), squeeze=False,constrained_layout=True)
fig_energy, axes_energy = plt.subplots( figsize=(8, 4.5), constrained_layout=True)
fig1, ax1 = plt.subplots( figsize=(8, 4.5), constrained_layout=True)
fig2, ax2 = plt.subplots( figsize=(8, 4.5), constrained_layout=True)
axes = [ax1, ax2]

for idx,f in enumerate(file):
    model_energy_density, model_stress = jax.vmap(model)(all_deformation_grad[idx])
    for k,(i,j) in enumerate(components):
        ax = axes[k]
        ax.scatter(
            all_deformation_grad[idx][:, 3 * i + j][::take_every],
            all_stress[idx][:, 3 * i + j][::take_every],
            label=f"{f}-calibration",
            s=marker_size,
            marker=marker[0],
            color=colors_calibration[idx]
        )
        ax.scatter(
            all_deformation_grad[idx][:, 3 * i + j][::take_every],
            model_stress[:, 3 * i + j][::take_every],
            label=f"{f}-model",
            s=marker_size,
            marker=marker[1+ idx],
            facecolors='none',
            color=colors_test[idx]
        )
        ax.set_xlabel(r"deformation gradient $F$")
        ax.set_ylabel(r"stress $P$")
        ax.set_title(f"({i + 1},{j + 1})-direction")
        ax.legend()

    # for i in range(3):
    #     for j in range(3):
    #         ax = axes[i,j]
    #         ax.scatter(
    #             all_deformation_grad[idx][:, 3*i+j][::take_every],
    #             all_stress[idx][:,3*i+j][::take_every],
    #             label=f"{f}-calibration",
    #             s=marker_size,
    #             marker=marker[0],
    #             color = colors_calibration[idx]
    #         )
    #         ax.scatter(
    #             all_deformation_grad[idx][:, 3*i+j][::take_every],
    #             model_stress[:, 3*i+j][::take_every],
    #             label=f"{f}-model",
    #             s=marker_size,
    #             marker=marker[1],
    #             facecolors='none',
    #             color=colors_test[idx]
    #         )
    #         ax.set_xlabel(r"deformation gradient $F$")
    #         ax.set_ylabel(r"stress $P$")
    #         ax.set_title(f"({i+1},{j+1})")
    #         ax.legend()

    # compare strain energy density
    F = all_deformation_grad[idx].reshape(-1,3,3)
    C = jnp.einsum('...ji,...jk->...ik', F, F.transpose(0, 2, 1))
    inv_1 = jnp.trace(C, axis1=1, axis2=2)
    axes_energy.plot(inv_1, model_energy_density, label=f"{f}-model", color=colors_test[idx], marker=marker[idx])
    axes_energy.plot(inv_1, all_energy_density[idx], label=f"{f}-calibration", color=colors_calibration[idx], ls ="--")
    axes_energy.legend()
    axes_energy.set_xlabel(r"$I_1 = trace(F^TF)$")
    axes_energy.set_ylabel("strain energy density")
# fig1.savefig("images/stress_strain_11_calibration.png", dpi=300)
# fig2.savefig("images/stress_strain_33_calibration.png", dpi=300)
# fig_energy.savefig("images/strain_energy_calibration.png", dpi=300)

# ============================================================================
# Evaluation on Test Data
# ============================================================================

identity = jnp.eye(3).reshape(-1,9)
w_I,P_I = jax.vmap(model)(identity)

test_files = ["biax", "mixed"]
all_test_deformation_grad = []
all_test_stress_data = []
all_test_energy_density = []

# get test data:
for file in test_files:
    test_data_path = TEST_DIR / f"{file}_test.txt"
    test_deformation, test_pk_stress, test_energy_density = read_data_from_file(test_data_path, is_path=True)

    all_test_stress_data.append(jnp.asarray(test_pk_stress).reshape((-1,9)))
    all_test_deformation_grad.append(jnp.asarray(test_deformation).reshape((-1,9)))
    all_test_energy_density.append(jnp.asarray(test_energy_density))



# fig, axes_test = plt.subplots(3,3,figsize=(15,14), squeeze=False,constrained_layout=True)
fig_energy, axes_test_energy = plt.subplots(figsize=(8, 4.5), constrained_layout=True)

fig3, ax3 = plt.subplots( figsize=(8, 4.5), constrained_layout=True)
fig4, ax4 = plt.subplots( figsize=(8, 4.5), constrained_layout=True)
axes_test = [ax3, ax4]

marker_test = [["o", "^"], ["s", "D"]]
for idx,f in enumerate(test_files):
    model_energy_density, model_stress = jax.vmap(model)(all_test_deformation_grad[idx])
    for k, (i,j) in enumerate(components):
        ax = axes_test[k]
        ax.scatter(
            all_test_deformation_grad[idx][:, 3 * i + j][::take_every],
            all_test_stress_data[idx][:, 3 * i + j][::take_every],
            label=f"{f}-expected",
            s=marker_size,
            marker=marker_test[idx][0],
            color=colors_calibration[idx]
        )
        ax.scatter(
            all_test_deformation_grad[idx][:, 3 * i + j][::take_every],
            model_stress[:, 3 * i + j][::take_every],
            label=f"{f}-model",
            s=marker_size,
            marker=marker_test[idx][1],
            facecolors='none',
            color=colors_test[idx]
        )
        ax.set_xlabel(r"deformation gradient $F$")
        ax.set_ylabel(r"stress $P$")
        ax.set_title(f"({i + 1},{j + 1})-direction")
        ax.legend()
    # for i in range(3):
    #     for j in range(3):
    #         ax = axes_test[i,j]
    #         ax.scatter(
    #             all_test_deformation_grad[idx][:, 3*i+j][::take_every],
    #             all_test_stress_data[idx][:,3*i+j][::take_every],
    #             label=f"{f}-expected",
    #             s=marker_size,
    #             marker=marker_test[idx][0],
    #             color = colors_calibration[idx]
    #         )
    #         ax.scatter(
    #             all_test_deformation_grad[idx][:, 3*i+j][::take_every],
    #             model_stress[:, 3*i+j][::take_every],
    #             label=f"{f}-model",
    #             s=marker_size,
    #             marker=marker_test[idx][1],
    #             facecolors='none',
    #             color=colors_test[idx]
    #         )
    #         ax.set_xlabel(r"deformation gradient $F$")
    #         ax.set_ylabel(r"stress $P$")
    #         ax.set_title(f"({i+1},{j+1})-direction")
    #         ax.legend()

    # compare strain energy density
    F = all_test_deformation_grad[idx].reshape(-1,3,3)
    C = jnp.einsum('...ji,...jk->...ik', F, F.transpose(0, 2, 1))
    inv_1 = jnp.trace(C, axis1=1, axis2=2)
    axes_test_energy.plot(inv_1, model_energy_density, label=f"{f}-model", color=colors_test[idx], marker=marker_test[idx][1])
    axes_test_energy.plot(inv_1, all_test_energy_density[idx], label=f"{f}-expected", color=colors_calibration[idx], ls ="--")
    axes_test_energy.set_xlabel(r"$I_1 = trace(F^TF)$")
    axes_test_energy.set_ylabel("strain energy density")

axes_test_energy.scatter(jnp.trace(identity.reshape(3,3)@identity.reshape(3,3)),w_I, label=r"$NN(F=I)$",
                         color="red", marker="x", s=10*marker_size, zorder=10)
axes_test_energy.axhline(y=0, color="gray", ls="--")
axes_test_energy.legend()
plt.show()
