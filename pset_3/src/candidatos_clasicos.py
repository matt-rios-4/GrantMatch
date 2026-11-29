"""Baselines fijos y candidatos clásicos para pipeline.modelo y RandomizedSearchCV."""
import numpy as np
from scipy.special import expit
from scipy.stats import loguniform
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.utils.validation import check_is_fitted

from src import contrato as C


class ReglaNegocio(ClassifierMixin, BaseEstimator):
    """Prioriza los niveles temáticos más específicos y desempata por país."""

    def fit(self, X, y):
        _, y = self._validate_data(X, y, dtype=float)
        self.classes_ = np.unique(y)
        return self

    def decision_function(self, X):
        check_is_fitted(self, "classes_")
        X = self._validate_data(X, reset=False, dtype=float)
        # Orden de FEATURES_REGLA: topic, subfield, field, domain y país.
        # Cada nivel pesa más que la suma de todos los niveles inferiores.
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
        "modelo__n_estimators": [100, 200, 350],
        "modelo__max_depth": [8, 16, 24, None],
        "modelo__min_samples_leaf": [2, 5, 10, 25],
        "modelo__max_features": ["sqrt", 0.5, 1.0],
        "modelo__class_weight": [None, "balanced"],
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
            "estimador": LogisticRegression(max_iter=1000, random_state=C.SEMILLA),
            "espacio": {
                "modelo__C": loguniform(1e-3, 1e2),
                "modelo__class_weight": [None, "balanced"],
            },
        },
        "random_forest": {
            "familia": "bagging",
            "estimador": RandomForestClassifier(
                n_estimators=100, min_samples_leaf=5, random_state=C.SEMILLA, n_jobs=1,
            ),
            "espacio": _espacio_bagging(),
        },
        "extra_trees": {
            "familia": "bagging",
            "estimador": ExtraTreesClassifier(
                n_estimators=100, min_samples_leaf=5, random_state=C.SEMILLA, n_jobs=1,
            ),
            "espacio": _espacio_bagging(),
        },
    }
