"""Distribuciones para los espacios de búsqueda (RandomizedSearchCV / ParameterSampler)."""
import numpy as np
from scipy.stats import loguniform


class loguniform_int:
    """Enteros en escala log entre a y b (inclusive)."""

    def __init__(self, a: int, b: int):
        self.a, self.b = a, b
        self._d = loguniform(a, b + 1)

    def rvs(self, size=None, random_state=None):
        x = np.floor(self._d.rvs(size=size, random_state=random_state)).astype(int)
        return np.clip(x, self.a, self.b) if size is not None else int(min(max(x, self.a), self.b))

    def __repr__(self):
        return f"loguniform_int({self.a}, {self.b})"
