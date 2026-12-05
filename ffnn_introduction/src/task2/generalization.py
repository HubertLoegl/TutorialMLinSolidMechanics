import jax.numpy as jnp
import jax.random as jrandom
import jax
import time
import numpy as np
from data_import import read_data_from_file, read_concentric_data, calculate_load_path_weights
from models import Sobolev, PANN, FFNN
from invariants import compute_hyperelastic_potential




# ============================================================================
# Model Parameters
# ============================================================================
input_dimension = 5
output_dimension = 1
nodes_per_layer = 16
number_hidden_layers = 2
activation_fct = jax.nn.softplus
batch_size = 32
number_training_steps = 50_000
weight_function = 1.0
weight_gradient = 1.0
load_path_weighting = True


# model key
key = jrandom.PRNGKey(time.time_ns())
keys = jrandom.split(key, 2)

# create PANN
model_PANN = Sobolev(PANN(nodes_per_layer, number_hidden_layers, activation_fct, key=keys[0]))
model_FFNN = FFNN(input_dimension, output_dimension, nodes_per_layer, number_hidden_layers, activation_fct, key=keys[1])

# ============================================================================
# Load calibration data and compute load path weights
# ============================================================================

# Random unique numbers in [1, 100].
key, subkey = jrandom.split(key)
number_calibration_files = int(jrandom.randint(subkey, shape=(), minval=1, maxval=101))  # number_calibration_files in [1, 100]

key, subkey = jrandom.split(key)
file_indices = jrandom.choice(subkey, 100, shape=(number_calibration_files,), replace=False) + 1  # number_calibration_files unique ints in [1, 100]

print(f"n = {number_calibration_files}")
print(f"unique numbers in [1, 100]: {file_indices}")

all_deformation_grad = []
all_stress_data = []
all_energy_density = []
load_path_weights = []
for idx in file_indices:
    deformation_grad = read_concentric_data(str(idx))
    # compute energy densities
    energy_density = [compute_hyperelastic_potential(deformation_grad[i]) for i in range(len(deformation_grad))]
    all_energy_density.append(jnp.asarray(energy_density))
    # compute corresponding P.K. stress
    stress = [jax.grad(compute_hyperelastic_potential)(deformation_grad[i]) for i in range(len(deformation_grad))]
    stress_array = jnp.asarray(stress)
    # compute load path weight
    load_path_weights.append(calculate_load_path_weights(stress_array))
    # append data
    all_stress_data.append(stress_array.reshape(-1,9))
    all_deformation_grad.append(jnp.asarray(deformation_grad).reshape(-1,9))

load_path_weights = jnp.asarray(load_path_weights).flatten()
print(f"Load path weights (1/w): {load_path_weights}")


# ============================================================================
# Create per-sample weights by repeating each load path's weight
# ============================================================================
sample_weights = []
for i, input_data in enumerate(all_deformation_grad):
    n_samples = input_data.shape[0]
    # Repeat the load path weight for all samples in that path
    sample_weights.append(jnp.full((n_samples,), load_path_weights[i]))


sample_weights_combined = jnp.concatenate(sample_weights, axis=0)


# ============================================================================
# Create input data, output data and output gradient data
# ============================================================================
input_data = jnp.asarray(jnp.concatenate(all_deformation_grad, axis=0))
output_data = jnp.asarray(jnp.concat(all_energy_density, axis=0))
output_grad = jnp.asarray(jnp.concat(all_stress_data, axis=0))

print(input_data.shape)
print(output_data.shape)
print(output_grad.shape)