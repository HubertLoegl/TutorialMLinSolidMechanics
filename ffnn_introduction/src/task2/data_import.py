from pathlib import Path

import jax.numpy as jnp
import numpy as np

# Paths relative to this file -> independent of the current working directory
TASK_DIR = Path(__file__).resolve().parent
DATA_DIR = TASK_DIR.parents[2] / "hyperelasticity"
METAMATERIAL_DIR = TASK_DIR.parents[2] / "soft_beam_lattice_metamaterials" / "data"
CALIBRATION_DIR = DATA_DIR / "calibration"
CONCENTRIC_DIR = DATA_DIR / "concentric"
TEST_DIR = DATA_DIR / "test"
INVARIANTS_DIR = DATA_DIR / "invariants"
IMAGES_DIR = TASK_DIR / "images"

def read_data_from_file(filename: str | Path, is_path: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if filename == "" or filename is None:
        raise ValueError("Filename cannot be empty")
    if is_path:
        path = Path(filename)
    else:
        path = CALIBRATION_DIR / f"{filename}.txt"


    with open(path, "r") as f:
        num_lines = sum(1 for _ in f)

    deformation = np.empty(shape=(num_lines,3,3), dtype=np.float64)
    stress = np.empty(shape=(num_lines,3,3), dtype=np.float64)
    energy_density = np.empty(shape=num_lines, dtype=np.float64)
    with open(path, "r") as file:
        for i, line in enumerate(file):
            F11, F12, F13, F21, F22, F23, F31, F32, F33, P11, P12, P13, P21, P22, P23, P31, P32, P33, W  = line.split(" ")
            deformation[i] = np.array([[F11, F12, F13], [F21, F22, F23], [F31, F32, F33]], dtype=np.float64)
            stress[i] = np.array([[P11, P12, P13], [P21, P22, P23], [P31, P32, P33]], dtype=np.float64)
            energy_density[i] = float(W)

    return deformation, stress, energy_density


# ============================================================================
# Weighting Strategy Implementation
# ============================================================================

def calculate_load_path_weights(stress_data):
    """
    Calculate L² norm weights for one or more load paths.

    Args:
        stress_data: a single stress array of shape (number_calibration_files, 3, 3) for one load path,
                     or a list of such arrays (one per load path)

    Returns:
        List of weights (1/w), one per load path, where:
        w = (1/#(D)) * Σ ||P^j||  (Frobenius norm)
        A single (number_calibration_files, 3, 3) input therefore returns a list with one weight.
        """
    # A single load path passed directly as an array has ndim == 3 -> wrap it in a list
    if hasattr(stress_data, "ndim") and stress_data.ndim == 3:
        stress_data = [stress_data]

    weights = []
    for stress in stress_data:
        stress = jnp.asarray(stress)
        if stress.ndim != 3 or stress.shape[1:] != (3, 3):
            raise ValueError(f"Each load path must have shape (number_calibration_files, 3, 3), got {tuple(stress.shape)}")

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


def read_concentric_data(filename: str | Path, is_path: bool = False) -> np.ndarray:
    if filename == "" or filename is None:
        raise ValueError("Filename cannot be empty")
    if is_path:
        path = Path(filename)
    else:
        path = CONCENTRIC_DIR / f"{filename}.txt"

    with open(path, "r") as f:
        num_lines = sum(1 for _ in f)

    deformation_grad = np.empty(shape=(num_lines,3,3), dtype=np.float64)

    with open(path, "r") as file:
        for i, line in enumerate(file):
            F11, F12, F13, F21, F22, F23, F31, F32, F33 = line.split(" ")
            deformation_grad[i] = np.array([[F11, F12, F13], [F21, F22, F23], [F31, F32, F33]], dtype=np.float64)

    return deformation_grad


def read_metamaterial_data(filename: str | Path, is_path: bool = False):
    if filename == "" or filename is None:
        raise ValueError("Filename cannot be empty")
    if is_path:
        path = Path(filename)
    else:
        path = METAMATERIAL_DIR / f"{filename}.txt"

    data = np.loadtxt(path)
    deformation_grad = data[:,0:9].reshape([-1,3,3])
    stress = data[:,9:18].reshape([-1,3,3])
    energy_density = data[:,18]

    return deformation_grad, stress, energy_density
