import datetime
import time

import jax
import jax.numpy as jnp
import numpy as np
import jax.random as jrandom
import klax
from matplotlib import pyplot as plt

from data_import import (
    calculate_load_path_weights,
    read_concentric_data,
)
from invariants import compute_hyperelastic_potential
from models import FFNN, PANN, Sobolev
from tmlsm.losses import WeightedMSE, WeightedSobolevMSE, MSE

def process_concentric_files(indices: jnp.ndarray):
    all_deformation_grad = []
    all_stress_data = []
    all_energy_density = []
    load_path_weights = []
    for idx in indices:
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
        all_stress_data.append(stress_array.reshape(-1, 9))
        all_deformation_grad.append(jnp.asarray(deformation_grad).reshape(-1, 9))

    load_path_weights = jnp.asarray(load_path_weights).flatten()

    return all_stress_data, all_deformation_grad, all_energy_density, load_path_weights

# ============================================================================
# Model Parameters
# ============================================================================
input_dimension = 9
output_dimension = 9
nodes_per_layer = 16
number_hidden_layers = 5
activation_fct = jax.nn.softplus
batch_size = 32
number_training_steps = 80_000

for run in range(1):
    # model key
    key = jrandom.PRNGKey(time.time_ns())
    # initialize test loss
    test_loss_FFNN = [jnp.inf]
    test_loss_PANN = [jnp.inf]
    number_files = []

    # Random unique numbers in [1, 100].
    key, subkey = jrandom.split(key)
    number_calibration_files = 95 # number_calibration_files in [1, 100]
    # number_calibration_files = int(jrandom.randint(subkey, shape=(), minval=1, maxval=101))  # number_calibration_files in [1, 100]

    key, subkey = jrandom.split(key)
    permutation = jrandom.permutation(subkey, 100) + 1 # numbers from 1 to 100 in random order
    print(f"Permutation of concentric files: {permutation}")

    # ============================================================================
    # Load all data and compute load path weights
    # ============================================================================
    all_stress_data, all_deformation_grad, all_energy_density, load_path_weights = process_concentric_files(permutation)


    while number_calibration_files < 100 and (test_loss_FFNN[-1] > 10e-2 or test_loss_PANN[-1] > 10e-2): #5% tolerance
        # create PANN
        key, subkey = jrandom.split(key)  # advance the key every round
        keys = jrandom.split(subkey, 4)  # [PANN init, FFNN init, FFNN fit, PANN fit]

        model_PANN = Sobolev(PANN(nodes_per_layer, number_hidden_layers, activation_fct, key=keys[0]))
        model_FFNN = FFNN(input_dimension, output_dimension, nodes_per_layer, number_hidden_layers, activation_fct,
                          key=keys[1])

        file_indices = permutation[:number_calibration_files] # take the first n indices for calibration
        test_file_indices= permutation[number_calibration_files:] # and the remaining ones for testing

        print(f"\n==================================================================")
        print(f"Taking the first {number_calibration_files} files for calibration.")

        cal_stress_data = all_stress_data[:number_calibration_files]
        cal_deformation_grad = all_deformation_grad[:number_calibration_files]
        cal_energy_density = all_energy_density[:number_calibration_files]
        cal_load_path_weights = load_path_weights[:number_calibration_files]
        cal_cauchy_green = [(F.reshape(-1, 3, 3).transpose(0, 2, 1) @ F.reshape(-1, 3, 3)).reshape(-1, 9)
                            for F in cal_deformation_grad]
        # print(f"Load path weights (1/w): {load_path_weights}")


        # ============================================================================
        # Create per-sample weights by repeating each load path's weight
        # ============================================================================
        sample_weights = []
        for i, input_data in enumerate(cal_deformation_grad):
            n_samples = input_data.shape[0]
            # Repeat the load path weight for all samples in that path
            sample_weights.append(jnp.full((n_samples,), cal_load_path_weights[i]))


        sample_weights_combined = jnp.concatenate(sample_weights, axis=0)


        # ============================================================================
        # Create input data, output data and output gradient data
        # ============================================================================
        input_cauchy_green = jnp.asarray(jnp.concatenate(cal_cauchy_green, axis=0))
        input_data = jnp.asarray(jnp.concatenate(cal_deformation_grad, axis=0))
        output_data = jnp.asarray(jnp.concat(cal_energy_density, axis=0))
        output_grad = jnp.asarray(jnp.concat(cal_stress_data, axis=0))

        # ============================================================================
        # Calibrate FFNN with Weighted Loss
        # ============================================================================

        t1 = datetime.datetime.now()
        print(f"\nStarting training of FFNN at: {t1}")

        # Pass data as (x, (y, weights)) - klax expects a 2-tuple
        model_FFNN, history = klax.fit(
            model_FFNN,
            (input_cauchy_green, (output_grad, sample_weights_combined)),
            batch_size=batch_size,
            steps=number_training_steps,
            loss_fn=WeightedMSE(),
            history=klax.HistoryCallback(log_every=5000),
            key=keys[2],
        )

        t2 = datetime.datetime.now()
        print(f"Training completed at: {t2}")
        print(f"It took {t2 - t1} (sec) to calibrate the FFNN model")

        # Plot training history
        history.plot()

        # Finalize model
        model_FFNN_fin = klax.finalize(model_FFNN)



        # ============================================================================
        # Calibrate PANN with Weighted Loss
        # ============================================================================

        t1 = datetime.datetime.now()
        print(f"\nStarting training of PANN at: {t1}")

        # Pass data as (x, (y, weights)) - klax expects a 2-tuple
        model_PANN, history = klax.fit(
            model_PANN,
            (input_data, (output_data, output_grad, sample_weights_combined)),
            batch_size=batch_size,
            steps=number_training_steps,
            loss_fn=WeightedSobolevMSE(),
            history=klax.HistoryCallback(log_every=5000),
            key=keys[3],
        )

        t2 = datetime.datetime.now()
        print(f"Training completed at: {t2}")
        print(f"It took {t2 - t1} (sec) to calibrate the PANN model")

        # Plot training history
        history.plot()

        # Finalize model
        model_PANN_fin = klax.finalize(model_PANN)

        # plt.show()
        # ============================================================================
        # Evaluate FFNN and PANN
        # ============================================================================
        all_test_stress_data = all_stress_data[number_calibration_files:]
        all_test_deformation_grad = all_deformation_grad[number_calibration_files:]
        all_test_energy_density = all_energy_density[number_calibration_files:]

        fig, axes_test = plt.subplots(3, 3, figsize=(15, 14), squeeze=False, constrained_layout=True)

        PANN_energy_density, PANN_stress = jax.vmap(model_PANN_fin)(all_test_deformation_grad[0])
        FFNN_stress = jax.vmap(model_FFNN_fin)(all_test_deformation_grad[0])

        colors_calibration = ["#56B4E9", "#009E73", "#FFB558"]
        colors_test = ["#0072B2", "#0B4F4A", "#D55E00"]
        marker_size = 12
        marker = ["o", "^"]
        take_every = 1
        marker_test = [["o", "^"], ["s", "D"]]
        idx = 0
        for i in range(3):
            for j in range(3):
                ax = axes_test[i, j]
                ax.scatter(
                    all_test_deformation_grad[0][:, 3*i +j][::take_every],
                    all_test_stress_data[0][:, 3*i+j][::take_every],
                    label="expected",
                    s=marker_size,
                    marker=marker_test[0][0],
                    color=colors_calibration[0]
                )
                ax.scatter(
                    all_test_deformation_grad[0][:, 3*i +j][::take_every],
                    FFNN_stress[:, 3*i + j][::take_every],
                    label=f"FFNN",
                    s=marker_size,
                    marker=marker_test[0][1],
                    facecolors='none',
                    color=colors_calibration[1]
                )
                ax.scatter(
                    all_test_deformation_grad[0][:, 3*i +j][::take_every],
                    PANN_stress[:, 3 * i + j][::take_every],
                    label=f"PANN",
                    s=marker_size,
                    marker=marker_test[0][1],
                    facecolors='none',
                    color= colors_calibration[2]
                )
                ax.set_xlabel(r"deformation gradient $F$")
                ax.set_ylabel(r"stress $P$")
                # ax.set_title(f"{components[i * 3 + j]!s}")
                ax.legend()
        plt.show()
        # ============================================================================
        # Compute test loss FFNN and PANN
        # ============================================================================
        # loss_fct= MSE()
        loss_PANN = []
        loss_FFNN = []
        for idx in range(len(test_file_indices)):
            _, PANN_stress = jax.vmap(model_PANN_fin)(all_test_deformation_grad[idx])
            FFNN_stress = jax.vmap(model_FFNN_fin)(all_test_deformation_grad[idx])


            err = jnp.asarray(PANN_stress) - all_test_stress_data[idx]
            loss_PANN.append(jnp.linalg.norm(err) / jnp.linalg.norm(all_test_stress_data[idx]))




            err = jnp.asarray(FFNN_stress) - all_test_stress_data[idx]
            loss_FFNN.append(jnp.linalg.norm(err) / jnp.linalg.norm(all_test_stress_data[idx]))
            # use relative error that can not have zero denominator!!!!

        test_loss_FFNN.append(jnp.mean(jnp.asarray(loss_FFNN)))
        test_loss_PANN.append(jnp.mean(jnp.asarray(loss_PANN)))
        number_files.append(number_calibration_files)

        print(f"Test loss (FFNN, PANN): {test_loss_FFNN}, {test_loss_PANN}")
        if test_loss_FFNN[-1] > 1e-1 or test_loss_PANN[-1] > 1e-1:
            # print("Test loss is too high, increase number of calibration files by 5")
            number_calibration_files += 2
        else:
            number_calibration_files += 2

    test_loss_FFNN = np.asarray(test_loss_FFNN)
    test_loss_PANN = np.asarray(test_loss_PANN)

    np.savetxt(f"test_loss_FFNN_{run}.txt", test_loss_FFNN)
    np.savetxt(f"test_loss_PANN_{run}.txt", test_loss_PANN)
    np.savetxt(f"number_files_{run}.txt", number_files)

