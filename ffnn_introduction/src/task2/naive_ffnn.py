from models import FFNN
import jax
import jax.numpy as jnp
import jax.random as jrandom
import time
import datetime
import klax
import matplotlib
import matplotlib.pyplot as plt
from data_import import read_data_from_file, TEST_DIR, IMAGES_DIR
from tmlsm.losses import MSE, WeightedMSE
import numpy as np

font = {'size'   : 22}
matplotlib.rc('font', **font)

# ============================================================================
# Weighting Strategy Implementation
# ============================================================================

def calculate_load_path_weights(stress_data_list):
    """
    Calculate L² norm weights for multiple load paths.
    
    Args:
        stress_data_list: List of stress tensors (each of shape [n_samples, 3, 3])
        
    Returns:
        List of weights (1/w) for each load path, where:
        w = (1/#(D)) * Σ ||P^j||  (Frobenius norm)
        """
    weights = []
    for stress in stress_data_list:
        # stress shape: [n_samples, 3, 3]
        n_elements = stress.shape[0]
        
        # Calculate Frobenius norm for each stress tensor
        # ||P^j|| = sqrt(sum of squares of all elements)
        frobenius_norms = jnp.sqrt(jnp.sum(jnp.square(stress), axis=(1, 2)))
        
        # w = (1/#(D)) * Σ ||P^j||
        w = jnp.sum(frobenius_norms) / n_elements
        
        # Use inverse as weight
        weight = 1.0 / w
        weights.append(weight)
    
    return weights


# ============================================================================
# Model Parameters
# ============================================================================

input_dim = 6
output_dim = 9
nodes_per_layer = 16
number_hidden_layers = 2
activation_fct = jax.nn.softplus
batch_size = 32
number_training_steps = 50_000

load_path_weighting = False

# model key
key = jrandom.PRNGKey(time.time_ns())
keys = jrandom.split(key, 2)

# create FFNN
model = FFNN(input_dim, output_dim, nodes_per_layer, number_hidden_layers, activation_fct, key=keys[0])

# ============================================================================
# Load All Load Paths
# ============================================================================

load_path_files = ["biaxial", "pure_shear", "uniaxial"]
all_input_data = []
all_output_data = []
all_stress_data = []
all_cauchy_green = []

for file in load_path_files:
    deformation, piola_kirchhoff_stress, _ = read_data_from_file(file)
    all_stress_data.append(piola_kirchhoff_stress)
    
    # Compute Cauchy-Green deformation tensor: C = F^T @ F
    cauchy_green = deformation.transpose(0, 2, 1) @ deformation
    all_cauchy_green.append(cauchy_green)
    
    # Extract 6 independent components of symmetric C (Voigt order: 11, 22, 33, 23, 13, 12)
    input_data = jnp.stack((
        cauchy_green[:, 0, 0], cauchy_green[:, 1, 1], cauchy_green[:, 2, 2],
        cauchy_green[:, 1, 2], cauchy_green[:, 0, 2], cauchy_green[:, 0, 1]
    ), axis=-1)
    
    # All 9 components of P (row-major: P11, P12, P13, P21, P22, P23, P31, P32, P33)
    output_data = jnp.asarray(piola_kirchhoff_stress.reshape(-1, 9))
    
    all_input_data.append(input_data)
    all_output_data.append(output_data)

# ============================================================================
# Calculate Load Path Weights
# ============================================================================

# Calculate weights for each load path
if load_path_weighting:
    load_path_weights = calculate_load_path_weights(all_stress_data)
else:
    load_path_weights = jnp.ones(len(all_stress_data))

print(f"Load path weights (1/w): {load_path_weights}")

# Create per-sample weights by repeating each load path's weight
sample_weights = []
for i, (input_data, output_data) in enumerate(zip(all_input_data, all_output_data)):
    n_samples = input_data.shape[0]
    # Repeat the load path weight for all samples in that path
    sample_weights.append(jnp.full((n_samples,), load_path_weights[i]))

# Concatenate all data and weights
input_data_combined = jnp.concatenate(all_input_data, axis=0)
output_data_combined = jnp.concatenate(all_output_data, axis=0)
sample_weights_combined = jnp.concatenate(sample_weights, axis=0)

print(f"Total samples: {input_data_combined.shape[0]}")
print(f"Input shape: {input_data_combined.shape}")
print(f"Output shape: {output_data_combined.shape}")


# ============================================================================
# Calibrate Model with Weighted Loss
# ============================================================================

t1 = datetime.datetime.now()
print(f"\nStarting training at: {t1}")

# Pass data as (x, (y, weights)) - klax expects a 2-tuple
model, history = klax.fit(
    model,
    (input_data_combined, (output_data_combined, sample_weights_combined)),
    batch_size=batch_size,
    steps=number_training_steps,
    loss_fn=WeightedMSE(),
    history=klax.HistoryCallback(log_every=1),
    key=keys[1],
)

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
for idx, file in enumerate(load_path_files):
    model_stress = jax.vmap(model)(all_input_data[idx])
    
    for i in range(all_stress_data[idx].shape[1]):
        for j in range(all_stress_data[idx].shape[2]):
            fig, ax = plt.subplots()
            ax.scatter(
                all_cauchy_green[idx][:, i, j], 
                all_stress_data[idx][:, i, j], 
                label="calibration data", 
                s=6,
                marker="s"
            )
            ax.scatter(
                all_cauchy_green[idx][:, i, j], 
                model_stress[:, i*all_stress_data[idx].shape[1] + j], 
                label="model data", 
                s=6,
                marker="."
            )
            ax.set_xlabel(r"strain in $\epsilon$" + str(i+1) + str(j+1) + "-direction")
            ax.set_ylabel(r"stress in $\sigma$" + str(i+1) + str(j+1) + "-direction")
            ax.set_title(f"{file} - {str(i) + str(j)}")
            ax.legend()
            plt.savefig(IMAGES_DIR / "naive_ffnn" / f"interpolation_{"weighted_" if load_path_weighting else ""}{file}_stress_in_{i+1}{j+1}.png",
                        bbox_inches='tight',
                        dpi=300,  # Higher resolution
                        transparent=False  # White background
                        )
            plt.close()

# ============================================================================
# Evaluation on Unseen Test Data
# ============================================================================

# Test with biaxial test data
files = ["biax", "mixed"]
all_test_input_data = []
all_test_output_data = []
all_test_stress_data = []
all_test_cauchy_green = []

for file in files:
    test_data_path = TEST_DIR / f"{file}_test.txt"
    test_deformation, test_pk_stress, _ = read_data_from_file(test_data_path, is_path=True)
    all_test_stress_data.append(test_pk_stress)

    # Compute Cauchy-Green deformation tensor: C = F^T @ F
    cauchy_green = test_deformation.transpose(0, 2, 1) @ test_deformation
    all_test_cauchy_green.append(cauchy_green)

    # Extract 6 independent components of symmetric C (Voigt order: 11, 22, 33, 23, 13, 12)
    input_data = jnp.stack((
        cauchy_green[:, 0, 0], cauchy_green[:, 1, 1], cauchy_green[:, 2, 2],
        cauchy_green[:, 1, 2], cauchy_green[:, 0, 2], cauchy_green[:, 0, 1]
    ), axis=-1)

    # All 9 components of P (row-major: P11, P12, P13, P21, P22, P23, P31, P32, P33)
    output_data = jnp.asarray(test_pk_stress.reshape(-1, 9))

    all_test_input_data.append(input_data)
    all_test_output_data.append(output_data)

# Evaluate model on unseen data for each load path
for idx, file in enumerate(files):
    model_stress = jax.vmap(model)(all_test_input_data[idx])

    for i in range(all_test_stress_data[idx].shape[1]):
        for j in range(all_test_stress_data[idx].shape[2]):
            fig, ax = plt.subplots()
            ax.scatter(
                all_test_cauchy_green[idx][:, i, j],
                all_test_stress_data[idx][:, i, j],
                label="expected behavior",
                s=6,
                marker="s"
            )
            ax.scatter(
                all_test_cauchy_green[idx][:, i, j],
                model_stress[:, i * all_stress_data[idx].shape[1] + j],
                label="model",
                s=6,
                marker="."
            )
            ax.set_xlabel(r"strain in $\epsilon$" + str(i + 1) + str(j + 1) + "-direction")
            ax.set_ylabel(r"stress in $\sigma$" + str(i + 1) + str(j + 1) + "-direction")
            ax.set_title(f"{file} - {str(i) + str(j)}")
            ax.legend()
            plt.savefig(IMAGES_DIR / "naive_ffnn" / f"test_data_{"weighted_" if load_path_weighting else ""}{file}_stress_in_{i+1}{j+1}.png",
                        bbox_inches='tight',
                        dpi=300,  # Higher resolution
                        transparent=False  # White background
                        )
            plt.close()

plt.show()
