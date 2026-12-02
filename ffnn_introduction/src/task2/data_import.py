from pathlib import Path

import numpy as np

# Paths relative to this file -> independent of the current working directory
TASK_DIR = Path(__file__).resolve().parent
DATA_DIR = TASK_DIR.parents[2] / "hyperelasticity"
CALIBRATION_DIR = DATA_DIR / "calibration"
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
