from collections.abc import Callable

import equinox as eqx
import jax
import klax
from invariants import calc_invariants
from jax.nn.initializers import he_normal
from jaxtyping import PRNGKeyArray


class FFNN(eqx.Module):
    """A custom trainable `equinox.Module`."""

    layers: tuple[Callable, ...]
    activations: tuple[Callable, ...]

    def __init__(self, in_features: int, out_features: int, width: int = 16, depth: int = 2,
                 activation= jax.nn.softplus,*, key: PRNGKeyArray):
        sizes = [in_features] + [width] * depth + [out_features]
        keys = jax.random.split(key, depth + 1)
        self.layers = tuple(
            klax.nn.Linear(sizes[i], sizes[i + 1], weight_init=he_normal(), key=keys[i])
            for i in range(depth + 1)
        )


        self.activations = (activation,) * depth + (lambda x: x,)

    def __call__(self, x):
        for layer, activation in zip(self.layers, self.activations):
            x = activation(layer(x))
        return x


class PANN(eqx.Module):
    """Physics augmented neural network R^6 -> R^1
    monotonically increasing input convex NN

    """

    # Input-convex NN R^d -> R
    layers: tuple[Callable, ...]
    activations: tuple[Callable, ...]

    def __init__(self, width: int = 16, depth: int = 2,
                 activation= jax.nn.softplus,*, key: PRNGKeyArray):
        in_features = 5
        out_features = "scalar"
        keys = jax.random.split(key, depth + 1)
        sizes = [in_features] + [width] * depth + [out_features]
        self.layers = tuple(
            klax.nn.Linear(
                sizes[i], sizes[i + 1], weight_init=he_normal(),
                weight_wrap=klax.NonNegative,  # ab Layer 2: W >= 0
                key=keys[i],
            )
            for i in range(depth + 1)
        )
        self.activations = (activation,) * depth + (lambda z: z,)

    def __call__(self, x):
        # calc invariants here!!
        # Then model is able to perform chain rule w.r.t deformation gradient

        inv1, inv2, inv3, inv4, inv5 = calc_invariants(x)
        x = jax.numpy.asarray([inv1, inv2, -inv2, inv4, inv5])

        for layer, act in zip(self.layers, self.activations):
            x = act(layer(x))
        return x


class Sobolev(eqx.Module):
    # Differential-Layer: x -> (NN(x), dNN/dx)
    net: eqx.Module

    def __call__(self, x):
        return jax.value_and_grad(self.net)(x)
