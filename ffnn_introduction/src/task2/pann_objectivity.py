import datetime
import time

import jax
import jax.numpy as jnp
import jax.random as jrandom
import klax
import matplotlib.pyplot as plt
import numpy as np

from data_import import METAMATERIAL_DIR, calculate_load_path_weights, read_data_from_file
from models import PANN, Sobolev
from task2.data_import import read_metamaterial_data

from tmlsm.losses import WeightedSobolevMSE

def evaluate_model_objectivity(model, observers, test_data, scaling=1.0):
    """ model: finalized model
        observers: list of observers (3x3 rotation matrices)
        test_data: test data (X)
    """
    x = test_data
    model_y, model_dy = jax.vmap(model)(x)

    model_y *= 1.0/scaling
    model_dy *= 1.0/scaling

    def check_observer(observer):
        q_x = (observer @ x.reshape(-1, 3, 3)).reshape(-1, 9)
        model_qy, model_qdy = jax.vmap(model)(q_x)
        model_qdy *= 1.0/scaling
        model_qy *= 1.0/scaling

        rotated_stress = (observer @ model_dy.reshape(-1, 3, 3)).reshape(-1, 9)
        err_y = jnp.mean((model_y - model_qy) ** 2)
        err_dy = jnp.mean((rotated_stress - model_qdy) ** 2)
        return err_y, err_dy

    err_y, err_dy = jax.vmap(check_observer)(observers)
    err_y *= 1.0/scaling
    err_dy *= 1.0/scaling
    return jnp.mean(err_y), jnp.mean(err_dy)


def random_rotations(key, n):
    """ Use random quaternions to generate random rotation matrices"""
    q = jrandom.normal(key, (n, 4))
    q = q / jnp.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]

    row0 = jnp.stack([1-2*(y*y+z*z), 2*(x*y-w*z),  2*(x*z+w*y)], axis=-1)
    row1 = jnp.stack([2*(x*y+w*z),  1-2*(x*x+z*z), 2*(y*z-w*x)], axis=-1)
    row2 = jnp.stack([2*(x*z-w*y),  2*(y*z+w*x),  1-2*(x*x+y*y)], axis=-1)
    return jnp.stack([row0, row1, row2], axis=-2)  # shape (n, 3, 3)


# ============================================================================
# Model Parameters
# ============================================================================

nodes_per_layer = 16
number_hidden_layers = 3
activation_fct = jax.nn.softplus
batch_size = 32
number_training_steps = 50_000
weight_function = 1.0
weight_gradient = 1.0
load_path_weighting = True
data_augmentation = True
scaling_bool = False


# model key
key = jrandom.PRNGKey(time.time_ns())
keys = jrandom.split(key, 5) #5 keys:
# 1 & 2 model
# 3 & 4 model calibration
# 5 random observers

calibration_files = ("uniaxial", "shear")
test_files = ("test3",)
cal_paths = tuple(METAMATERIAL_DIR / f"BCC_{f}.txt" for f in calibration_files)
test_paths = tuple(METAMATERIAL_DIR / f"BCC_{f}.txt" for f in test_files)

# create PANNs
model_F = Sobolev(PANN(nodes_per_layer, number_hidden_layers, activation_fct, inv_set="deformation grad",key=keys[0])) # W-I
model_inv = Sobolev(PANN(nodes_per_layer, number_hidden_layers, activation_fct, inv_set="meta material",key=keys[1])) # W-F


# ============================================================================
# Load calibration data and compute load path weights
# ============================================================================


all_deformation_grad = []
all_stress = []
all_energy_density = []
weights = []
for f in cal_paths:
    deformation_grad, stress, energy_density = read_metamaterial_data(f, is_path=True)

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
output_data = jnp.asarray(jnp.concatenate(all_energy_density, axis=0))
output_grad = jnp.asarray(jnp.concatenate(all_stress, axis=0))

# ============================================================================
# Normalization
# ============================================================================
if scaling_bool:
    frobenius_norms = jnp.sqrt(jnp.sum(jnp.square(output_grad.reshape(-1,3,3)), axis=(1, 2)))
    w = jnp.sum(frobenius_norms) / output_grad.shape[0]
    scaling = 1.0 / w
else:
    scaling = 1.0

# ============================================================================
# Train model F
# ============================================================================
t1 = datetime.datetime.now()
print(f"\nStarting training at: {t1}")


model_F, history = klax.fit(model_F,
                    (input_data, (scaling*output_data, scaling*output_grad, sample_weights_combined)),
                    batch_size=batch_size,
                    steps=number_training_steps,
                    loss_fn=WeightedSobolevMSE(weight_function, weight_gradient),
                    key= keys[2])

t2 = datetime.datetime.now()
print(f"Training completed at: {t2}")
print(f"It took {t2 - t1} (sec) to calibrate the new model")

# Plot training history
# history.plot()

# Finalize model
model_F_fin = klax.finalize(model_F)

# ============================================================================
# Train model inv
# ============================================================================
t1 = datetime.datetime.now()
print(f"\nStarting training at: {t1}")


model_inv, history = klax.fit(model_inv,
                    (input_data, (scaling*output_data, scaling*output_grad, sample_weights_combined)),
                    batch_size=batch_size,
                    steps=number_training_steps,
                    loss_fn=WeightedSobolevMSE(weight_function, weight_gradient),
                    key= keys[3])

t2 = datetime.datetime.now()
print(f"Training completed at: {t2}")
print(f"It took {t2 - t1} (sec) to calibrate the invariant based model")

# Plot training history
# history.plot()

# Finalize model
model_inv_fin = klax.finalize(model_inv)

# plt.show()

# ============================================================================
# Evaluate model objectivity
# ============================================================================
number_observers = 100
observers = random_rotations(keys[4], number_observers)

err_F_W, err_F_P = evaluate_model_objectivity(model_F_fin, observers, input_data, scaling = scaling)
err_inv_W, err_inv_P = evaluate_model_objectivity(model_inv_fin, observers, input_data, scaling = scaling)


print(f"Objectivity error for invariant based model (reference):")
print(f"Error in W: {err_inv_W}")
print(f"Error in P: {err_inv_P}")
print(f"Objectivity error for deformation gradient based model:")
print(f"Error in W: {err_F_W}")
print(f"Error in P: {err_F_P}")


# ============================================================================
# Evaluation on Test Data
# ============================================================================

all_test_deformation_grad = []
all_test_stress_data = []
all_test_energy_density = []

# get test data:
for file in test_paths:
    test_deformation, test_pk_stress, test_energy_density = read_metamaterial_data(file, is_path=True)

    all_test_stress_data.append(jnp.asarray(test_pk_stress).reshape((-1,9)))
    all_test_deformation_grad.append(jnp.asarray(test_deformation).reshape((-1,9)))
    all_test_energy_density.append(jnp.asarray(test_energy_density))

test_err_F_W, test_err_F_P = evaluate_model_objectivity(model_F_fin, observers,
                                                        jnp.concatenate(all_test_deformation_grad, axis=0),
                                                        scaling=scaling)
print("\n Evaluation on TEST-DATA:")
print(f"Objectivity error for deformation gradient based model:")
print(f"Error in W: {test_err_F_W}")
print(f"Error in P: {test_err_F_P}")

# ============================================================================
# Data augmentation
# ============================================================================
if not data_augmentation:
    exit()

# new keys
keys = jrandom.split(key, 3)
# model creation 1
# model training 2
# random observer generation 0
test_error_W = []
test_error_P = []

number_cal_observers = 200
cal_observers = random_rotations(keys[0], number_cal_observers)
for i in range(number_cal_observers):
    obj_error = []
    augmented_input_data = [input_data]
    augmented_output_data = [output_data]
    augmented_output_grad = [output_grad]
    augmented_weights = [sample_weights_combined]

    for j in range(i):
        rotated_input = (cal_observers[j] @ input_data.reshape(-1,3,3)).reshape(-1,9)
        rotated_grad = (cal_observers[j] @ output_grad.reshape(-1,3,3)).reshape(-1,9)
        augmented_input_data.append(rotated_input)
        augmented_output_data.append(output_data)
        augmented_output_grad.append(rotated_grad)
        augmented_weights.append(sample_weights_combined)

    augmented_input_data = jnp.asarray(jnp.concatenate(augmented_input_data, axis=0))
    augmented_output_data = jnp.asarray(jnp.concatenate(augmented_output_data, axis=0))
    augmented_output_grad = jnp.asarray(jnp.concatenate(augmented_output_grad, axis=0))
    augmented_weights = jnp.asarray(jnp.concatenate(augmented_weights, axis=0))

    model_aug_F = Sobolev(PANN(nodes_per_layer, number_hidden_layers, activation_fct, inv_set="deformation grad",key=keys[1]))

    # ============================================================================
    # Train model F
    # ============================================================================
    t1 = datetime.datetime.now()
    print(f"\nStarting training at: {t1}")


    model_aug_F, history = klax.fit(model_aug_F,
                        (augmented_input_data, (scaling*augmented_output_data, scaling*augmented_output_grad, augmented_weights)),
                        batch_size=batch_size,
                        steps=number_training_steps,
                        loss_fn=WeightedSobolevMSE(weight_function, weight_gradient),
                        history=klax.HistoryCallback(log_every=1000),
                        key= keys[2])

    t2 = datetime.datetime.now()
    print(f"Training completed at: {t2}")
    print(f"It took {t2 - t1} (sec) to calibrate the new model")

    # Plot training history
    # history.plot()

    # Finalize model
    model_aug_F_fin = klax.finalize(model_aug_F)


    test_err_F_W, test_err_F_P = evaluate_model_objectivity(model_aug_F_fin, observers,
                                                            jnp.concatenate(all_test_deformation_grad, axis=0), scaling=scaling)
    test_error_W.append(test_err_F_W)
    test_error_P.append(test_err_F_P)
    print(f"Objectivity error on rotated test data for deformation gradient based model:")
    print(f"Error in W: {test_err_F_W}")
    print(f"Error in P: {test_err_F_P}")
    if i%25 == 0:
        np.savetxt(f"test_error_W_P_{i}.txt", np.column_stack((test_error_W, test_error_P)))


np.savetxt(f"test_error_W_P.txt", np.column_stack((test_error_W, test_error_P)))


# thermodynamic consistency - due to hyperelastic potential
# symmetric Cauchy green?
# objectivity?
# material symmetry?
# polyconvexity - fulfilled by construction

#check normalisation: P(I) = 0
# _, pk_stress = jax.vmap(model_F_fin)(jnp.eye(3).reshape(-1,9))
#
# if jnp.allclose(pk_stress, jnp.zeros((9,)), rtol=1e-5):
#     print("Normalisation condition P(I) = 0 is satisfied.")
# else:
#     print("Normalisation condition P(I) = 0 is not satisfied.")
#     print(f"P(I) = {pk_stress}")
#
#
# # check growth condition
#
# F_test = lambda s: jnp.asarray([[s, 0,0], [0,1,0], [0,0,1]], dtype=jnp.float32).reshape(-1,9)
# s = np.linspace(-6.0,6, 100)
# test_potential = []
# det_F_test = []
#
# for i in range(s.shape[0]):
#     test_potential.append(jax.vmap(model_F_fin)(F_test(10.0**s[i]))[0])
#     det_F_test.append(jnp.linalg.det(F_test(10.0**s[i]).reshape(3,3)))
#
# det_F_test = jnp.asarray(det_F_test)
# test_potential = jnp.asarray(test_potential).flatten()
#
# fig, ax = plt.subplots()
# ax.scatter(det_F_test, jnp.abs(test_potential))
# ax.set_title("Growth condition")
# ax.set_xlabel("det(F)")
# ax.set_ylabel(r"|$\Psi$|")
# ax.grid()
# ax.set_yscale("log")
# ax.set_xscale("log")
# plt.show()
# ============================================================================
# Evaluation on Interpolation Data
# ============================================================================
#
# # Evaluate model interpolation for each load path
# components = [(0,0), (0,1), (0,2), (1,0), (1,1), (1,2)]
#
# colors_calibration = ["#56B4E9",  "#009E73",  "#FFB558"]
# colors_test = ["#0072B2", "#0B4F4A", "#D55E00"]
# marker_size = 12
# marker = ["o", "^"]
# take_every = 4
#
# fig, axes = plt.subplots(2,3,figsize=(15,14), squeeze=False,constrained_layout=True)
# fig_energy, axes_energy = plt.subplots(1,3, figsize=(16, 14), constrained_layout=True)
#
# for idx,f in enumerate(file):
#     model_energy_density, model_stress = jax.vmap(model)(all_deformation_grad[idx])
#
#     for i in range(2):
#         for j in range(3):
#             ax = axes[i,j]
#             ax.scatter(
#                 all_deformation_grad[idx][:, i][::take_every],
#                 all_stress[idx][:,i][::take_every],
#                 label=f"{f}-calibration",
#                 s=marker_size,
#                 marker=marker[0],
#                 color = colors_calibration[idx]
#             )
#             ax.scatter(
#                 all_deformation_grad[idx][:, i][::take_every],
#                 model_stress[:, i][::take_every],
#                 label=f"{f}-model",
#                 s=marker_size,
#                 marker=marker[1],
#                 facecolors='none',
#                 color=colors_test[idx]
#             )
#             ax.set_xlabel(r"strain $\epsilon$")
#             ax.set_ylabel(r"stress $\sigma$")
#             ax.set_title(f"{components[i*3 + j]!s}")
#             ax.legend()
#
#     # compare strain energy density
#     axes_energy[idx].plot(model_energy_density, label=f"{f}-model", color=colors_test[idx])
#     axes_energy[idx].plot(all_energy_density[idx], label=f"{f}-calibration", color=colors_calibration[idx])
#     axes_energy[idx].legend()
#     axes_energy[idx].set_xlabel("Strain energy density")
#     axes_energy[idx].set_title(f"{f}-case")
#
# # ============================================================================
# # Evaluation on Test Data
# # ============================================================================
#
# test_files = ["biax", "mixed"]
# all_test_deformation_grad = []
# all_test_stress_data = []
# all_test_energy_density = []
#
# # get test data:
# for file in test_files:
#     test_data_path = TEST_DIR / f"{file}_test.txt"
#     test_deformation, test_pk_stress, test_energy_density = read_data_from_file(test_data_path, is_path=True)
#
#     all_test_stress_data.append(jnp.asarray(test_pk_stress).reshape((-1,9)))
#     all_test_deformation_grad.append(jnp.asarray(test_deformation).reshape((-1,9)))
#     all_test_energy_density.append(jnp.asarray(test_energy_density))
#
#
#
# fig, axes_test = plt.subplots(2,3,figsize=(15,14), squeeze=False,constrained_layout=True)
# fig_energy, axes_test_energy = plt.subplots(1,(len(test_files)), figsize=(16, 14), constrained_layout=True)
#
# marker_test = [["o", "^"], ["s", "D"]]
#
# for idx,f in enumerate(test_files):
#     model_energy_density, model_stress = jax.vmap(model)(all_test_deformation_grad[idx])
#
#     for i in range(2):
#         for j in range(3):
#             ax = axes_test[i,j]
#             ax.scatter(
#                 all_test_deformation_grad[idx][:, i][::take_every],
#                 all_test_stress_data[idx][:,i][::take_every],
#                 label=f"{f}-expected",
#                 s=marker_size,
#                 marker=marker_test[idx][0],
#                 color = colors_calibration[idx]
#             )
#             ax.scatter(
#                 all_test_deformation_grad[idx][:, i][::take_every],
#                 model_stress[:, i][::take_every],
#                 label=f"{f}-model",
#                 s=marker_size,
#                 marker=marker_test[idx][1],
#                 facecolors='none',
#                 color=colors_test[idx]
#             )
#             ax.set_xlabel(r"strain $\epsilon$")
#             ax.set_ylabel(r"stress $\sigma$")
#             ax.set_title(f"{components[i*3 + j]!s}")
#             ax.legend()
#
#     # compare strain energy density
#     axes_test_energy[idx].plot(model_energy_density, label=f"{f}-model", color=colors_test[idx])
#     axes_test_energy[idx].plot(all_test_energy_density[idx], label=f"{f}-expected", color=colors_calibration[idx])
#     axes_test_energy[idx].legend()
#     axes_test_energy[idx].set_xlabel("Strain energy density")
#     axes_test_energy[idx].set_title(f"{f}-case")
#
#
# plt.show()
