from models import PANN, Sobolev
from tmlsm.losses import WeightedSobolevMSE
from data_import import read_data_from_file, TEST_DIR, calculate_load_path_weights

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
number_training_steps = 50_000
weight_function = 1.0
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
input_data = jnp.asarray(jnp.concat((all_deformation_grad[0], all_deformation_grad[1], all_deformation_grad[2])))
output_data = jnp.asarray(jnp.concat((all_energy_density[0], all_energy_density[1], all_energy_density[2])))
output_grad = jnp.asarray(jnp.concat((all_stress[0], all_stress[1], all_stress[2])))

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
components = [(0,0), (0,1), (0,2), (1,0), (1,1), (1,2)]

colors_calibration = ["#56B4E9",  "#009E73",  "#FFB558"]
colors_test = ["#0072B2", "#0B4F4A", "#D55E00"]
marker_size = 12
marker = ["o", "^"]
take_every = 4

fig, axes = plt.subplots(2,3,figsize=(15,14), squeeze=False,constrained_layout=True)
fig_energy, axes_energy = plt.subplots(1,3, figsize=(16, 14), constrained_layout=True)

for idx,f in enumerate(file):
    model_energy_density, model_stress = jax.vmap(model)(all_deformation_grad[idx])

    for i in range(2):
        for j in range(3):
            ax = axes[i,j]
            ax.scatter(
                all_deformation_grad[idx][:, i][::take_every],
                all_stress[idx][:,i][::take_every],
                label=f"{f}-calibration",
                s=marker_size,
                marker=marker[0],
                color = colors_calibration[idx]
            )
            ax.scatter(
                all_deformation_grad[idx][:, i][::take_every],
                model_stress[:, i][::take_every],
                label=f"{f}-model",
                s=marker_size,
                marker=marker[1],
                facecolors='none',
                color=colors_test[idx]
            )
            ax.set_xlabel(r"strain $\epsilon$")
            ax.set_ylabel(r"stress $\sigma$")
            ax.set_title(f"{str(components[i*3 + j])}")
            ax.legend()

    # compare strain energy density
    axes_energy[idx].plot(model_energy_density, label=f"{f}-model", color=colors_test[idx])
    axes_energy[idx].plot(all_energy_density[idx], label=f"{f}-calibration", color=colors_calibration[idx])
    axes_energy[idx].legend()
    axes_energy[idx].set_xlabel("Strain energy density")
    axes_energy[idx].set_title(f"{f}-case")

# ============================================================================
# Evaluation on Test Data
# ============================================================================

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



fig, axes_test = plt.subplots(2,3,figsize=(15,14), squeeze=False,constrained_layout=True)
fig_energy, axes_test_energy = plt.subplots(1,(len(test_files)), figsize=(16, 14), constrained_layout=True)

marker_test = [["o", "^"], ["s", "D"]]

for idx,f in enumerate(test_files):
    model_energy_density, model_stress = jax.vmap(model)(all_test_deformation_grad[idx])

    for i in range(2):
        for j in range(3):
            ax = axes_test[i,j]
            ax.scatter(
                all_test_deformation_grad[idx][:, i][::take_every],
                all_test_stress_data[idx][:,i][::take_every],
                label=f"{f}-expected",
                s=marker_size,
                marker=marker_test[idx][0],
                color = colors_calibration[idx]
            )
            ax.scatter(
                all_test_deformation_grad[idx][:, i][::take_every],
                model_stress[:, i][::take_every],
                label=f"{f}-model",
                s=marker_size,
                marker=marker_test[idx][1],
                facecolors='none',
                color=colors_test[idx]
            )
            ax.set_xlabel(r"strain $\epsilon$")
            ax.set_ylabel(r"stress $\sigma$")
            ax.set_title(f"{str(components[i*3 + j])}")
            ax.legend()

    # compare strain energy density
    axes_test_energy[idx].plot(model_energy_density, label=f"{f}-model", color=colors_test[idx])
    axes_test_energy[idx].plot(all_energy_density[idx], label=f"{f}-expected", color=colors_calibration[idx])
    axes_test_energy[idx].legend()
    axes_test_energy[idx].set_xlabel("Strain energy density")
    axes_test_energy[idx].set_title(f"{f}-case")


plt.show()
