"""Baselines fijos y candidatos clásicos para pipeline.modelo y RandomizedSearchCV.

Los candidatos llevan los hiperparámetros por DEFECTO de scikit-learn (solo `random_state`); el
tuning vive en `espacio`. Escala de cada distribución: log para tasas, regularización y tamaños
(C, profundidad, hoja mínima); uniforme para rangos acotados a menos de un orden de magnitud
(n_estimators, max_features). Sin `class_weight`: `ap` y `p_at_3` solo miden el orden.
"""
import numpy as np
from scipy.special import expit
from scipy.stats import loguniform, randint, uniform
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from src import contrato as C
from src.espacios import loguniform_int

N_FEATURES_REGLA = 5


class ReglaNegocio(ClassifierMixin, BaseEstimator):
    """Traducción de la línea base del PSet 1 ("filtro de requisitos + coincidencia explícita de área").

    Aquí el filtro de requisitos es el conjunto de candidatos del par y la coincidencia de área es
    la coincidencia temática, de más a menos específica (topic > subfield > field > domain), con
    desempate por país del funder entre los países de los autores. Los pesos 16/8/4/2/1 hacen que
    cada nivel pese más que la suma de todos los inferiores, o sea un orden lexicográfico. No
    aprende nada de los datos: `fit` solo registra las clases.
    """

    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=float)
        self._revisar(X)
        self.n_features_in_ = X.shape[1]
        self.classes_ = np.unique(y)
        return self

    @staticmethod
    def _revisar(X):
        if X.shape[1] != N_FEATURES_REGLA:
            raise ValueError(f"ReglaNegocio espera {N_FEATURES_REGLA} columnas (pipeline.FEATURES_REGLA)")

    def decision_function(self, X):
        check_is_fitted(self, "classes_")
        X = check_array(X, dtype=float)
        self._revisar(X)
        # Orden de FEATURES_REGLA: topic, subfield, field, domain y país.
        return X @ np.array([16, 8, 4, 2, 1]) - 1.5

    def predict_proba(self, X):
        """Devuelve probabilidades heurísticas sin calibrar y conserva el ranking."""
        positiva = expit(self.decision_function(X))
        return np.column_stack((1 - positiva, positiva))

    def predict(self, X):
        # Para una predicción binaria se exige al menos una coincidencia temática.
        return (self.decision_function(X) >= 0).astype(int)


def _espacio_bagging() -> dict:
    return {
        "modelo__n_estimators": randint(100, 501),
        "modelo__max_depth": loguniform_int(4, 40),
        "modelo__min_samples_leaf": loguniform_int(1, 50),
        "modelo__max_features": uniform(0.2, 0.8),
    }


def candidatos() -> dict[str, dict]:
    return {
        "dummy_prior": {
            "familia": "dummy",
            "estimador": DummyClassifier(strategy="prior"),
            "espacio": {},
        },
        "regla_negocio": {
            "familia": "regla",
            "estimador": ReglaNegocio(),
            "espacio": {},
        },
        "logistica": {
            "familia": "lineal",
            "estimador": LogisticRegression(random_state=C.SEMILLA),
            "espacio": {"modelo__C": loguniform(1e-3, 1e2)},
        },
        "random_forest": {
            "familia": "bagging",
            "estimador": RandomForestClassifier(random_state=C.SEMILLA),
            "espacio": _espacio_bagging(),
        },
        "extra_trees": {
            "familia": "bagging",
            "estimador": ExtraTreesClassifier(random_state=C.SEMILLA),
            "espacio": _espacio_bagging(),
        },
    }
