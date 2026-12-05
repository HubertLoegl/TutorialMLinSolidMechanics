"""Implementations of objective functions."""

import jax
import jax.numpy as jnp
import klax


class MSE(klax.Loss):
    """Reimplementation of `klax.MSE` loss function."""

    def __call__(self, model, batch, batch_axis):
        x, y = batch
        y_pred = jax.vmap(model)(x)
        return jnp.mean(jnp.square(y - y_pred))

class SobolevMSE(klax.Loss):
    w_f: float
    w_g: float

    def __init__(self, w_f=1.0, w_g=1.0):
        self.w_f, self.w_g = w_f, w_g

    def __call__(self, model, batch, batch_axis):
        x, (y, dy) = batch
        return self._loss(model, x, y, dy, weights=None)

    def _loss(self, model, x, y, dy, weights):
        y_p, dy_p = jax.vmap(model)(x)
        if weights is None:
            weights = jnp.ones(y.shape[0])
        weights = weights[:,jnp.newaxis]
        return (self.w_f * jnp.mean(weights * jnp.square(y - y_p))
                + self.w_g * jnp.mean(weights * jnp.square(dy - dy_p)))


class WeightedSobolevMSE(SobolevMSE):
    def __call__(self, model, batch, batch_axis):
        x, (y, dy, weights) = batch
        return self._loss(model, x, y, dy, weights=weights)



class WeightedMSE(klax.Loss):
    """Weighted MSE loss that accounts for different load path magnitudes.
    
    Uses per-sample weights to ensure load paths with smaller stress values
    contribute equally to the loss function.
    
    The batch should be a tuple of (x, (y, weights)) where weights are per-sample.
    This matches klax's expectation of a 2-tuple where the second element can be nested.
    """
    
    def __call__(self, model, batch, batch_axis):
        x, (y, weights) = batch
        y_pred = jax.vmap(model)(x)
        
        # Calculate squared errors: shape (batch_size, output_dim)
        squared_errors = jnp.square(y - y_pred)
        
        # Apply weights: reshape weights to (batch_size, 1) for proper broadcasting
        # weights shape: (batch_size,) -> (batch_size, 1)
        # squared_errors shape: (batch_size, output_dim)
        # Result: (batch_size, output_dim)
        weighted_errors = weights[:, jnp.newaxis] * squared_errors
        return jnp.mean(weighted_errors)
