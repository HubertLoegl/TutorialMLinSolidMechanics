import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from data_import import INVARIANTS_DIR, read_data_from_file


def calc_invariants(tensor:np.ndarray):
    tensor = tensor.reshape((3,3))
    C = tensor.T @ tensor
    G_ti = jnp.diag(jnp.array([4, 0.5, 0.5]))

    inv_1 = jnp.trace(C)
    inv_2 = jnp.linalg.det(tensor)
    inv_3 = jnp.linalg.det(C)
    inv_4 = jnp.trace(C @ G_ti)
    inv_5 = jnp.trace(inv_3 * jnp.linalg.inv(C.T) @ G_ti)
    return inv_1, inv_2, inv_3, inv_4, inv_5

def compute_hyperelastic_potential(tensor: np.ndarray, output_invs = False):
    """Computes the invariants I1 - I5 for a single given 3x3 deformation gradient tensor."""
    assert tensor.shape == (3, 3)

    C = tensor.T @ tensor
    G_ti = jnp.diag(jnp.array([4, 0.5, 0.5]))

    inv_1 = jnp.trace(C)
    inv_2 = jnp.linalg.det(tensor)
    inv_3 = jnp.linalg.det(C)
    inv_4 = jnp.trace(C @ G_ti)
    inv_5 = jnp.trace(inv_3 * jnp.linalg.inv(C.T)@G_ti)

    pot = 8 * inv_1 + 10 *inv_2**2 - 56 * jnp.log(inv_2) + 0.2 *(inv_4**2 + inv_5**2) - 44

    if output_invs:
        return pot, inv_1, inv_2, inv_3, inv_4, inv_5
    else:
        return pot

def bulk_compute_invariants(deformation_grad_data: np.ndarray):
    num_entries = deformation_grad_data.shape[0]
    C = np.einsum('...ji,...jk->...ik', deformation_grad_data, deformation_grad_data.transpose(0, 2, 1))
    G_ti = np.diag(np.array([4, 0.5, 0.5]))
    inv1 = np.linalg.trace(C)
    inv_J = np.zeros(num_entries)
    inv3 = np.zeros(num_entries)
    inv4 = np.empty(num_entries)
    inv5 = np.zeros(num_entries)
    for idx in range(num_entries):
        inv_J[idx] = jnp.linalg.det(deformation_grad_data[idx])
        inv3[idx] = jnp.linalg.det(C[idx])
        inv4[idx] = jnp.trace(C[idx] @ G_ti)
        inv5[idx] = jnp.trace(inv3[idx] * jnp.linalg.inv(np.transpose(C[idx])) @ G_ti)


    pot = 8 * inv1 + 10 *inv_J**2 - 56 * jnp.log(inv_J) + 0.2 *(inv4**2 + inv5**2) - 44

    return inv1, inv_J, inv3, inv4, inv5, pot

def _double_contraction(A, G, B):
    # A : G : B  (A_ij G_ijkl B_kl)
    return np.einsum('ij,ijkl,kl->', A, G, B)

def calc_polyconvex_invariants(tensor:np.ndarray):
    tensor = tensor.reshape((3,3))
    J = jnp.linalg.det(tensor)
    cof_F = (J * jnp.linalg.inv(tensor.T)).reshape(9)
    return cof_F, J

def calc_metamaterial_invariants(tensor:np.ndarray):
    tensor = tensor.reshape((3, 3))
    C = tensor.T @ tensor
    inv_1 = jnp.trace(C)
    J = jnp.linalg.det(tensor)
    inv_3 = jnp.linalg.det(C)

    cof = inv_3 * jnp.linalg.inv(C.T)
    inv_2 = jnp.trace(cof)
    I = jnp.identity(3)
    G = jnp.einsum('ai,bi,ci,di->abcd', I, I, I, I)

    # inv_7= _double_contraction(C, G, C)
    # inv_11 = _double_contraction(cof, G, cof)
    inv_7 = jnp.sum(jnp.diag(C) ** 2)
    inv_11 = jnp.sum(jnp.diag(cof) ** 2)
    return inv_1, inv_2, J, inv_7, inv_11

if __name__=="__main__":

    file = "biaxial"
    deformation_grad, stress, energy_density = read_data_from_file(file)

    n_rows = deformation_grad.shape[0]
    matrix_size = deformation_grad.shape[1:]

    invariants = np.zeros(shape=(n_rows, 5), dtype=float)
    hyperelastic_potential = np.zeros(shape=n_rows, dtype=float)
    piola_kirchhoff = np.zeros(shape=(n_rows, 3, 3), dtype=float)

    piola_kirchhoff_fun = jax.grad(compute_hyperelastic_potential)


    for i in range(n_rows):
        hyperelastic_potential[i], invariants[i, 0], invariants[i, 1], invariants[i, 2], invariants[i, 3], invariants[i, 4] \
            = compute_hyperelastic_potential(deformation_grad[i], output_invs=True)
        piola_kirchhoff[i] = piola_kirchhoff_fun(deformation_grad[i])




    reference_path = INVARIANTS_DIR / f"I_{file}.txt"

    with open(reference_path, 'r') as f:
        reference_data = np.loadtxt(f, delimiter=' ')

    atol = 1e-5
    np.testing.assert_allclose(invariants[:, 0], reference_data[:, 0], atol=atol) # I_1
    np.testing.assert_allclose(invariants[:, 1], reference_data[:, 1], atol=atol) # J
    np.testing.assert_allclose(invariants[:, 3], reference_data[:, 2], atol=atol) # I_4
    np.testing.assert_allclose(invariants[:, 4], reference_data[:, 3], atol=atol) # I_5

    np.testing.assert_allclose(piola_kirchhoff, stress, atol=10*atol)

    fig, ax = plt.subplots()
    ax.plot(energy_density, label="reference")
    ax.plot(hyperelastic_potential, label="hyperelastic potential")
    ax.legend()
    plt.savefig("invariants.png")
    plt.show()
