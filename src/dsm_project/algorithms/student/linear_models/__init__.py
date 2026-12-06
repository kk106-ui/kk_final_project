"""Linear models: least-squares regression and softmax logistic regression.

``LinearRegression`` predicts a number (calories) as a weighted sum of the
inputs. ``LogisticRegression`` predicts class probabilities (low / medium /
high burn) by passing weighted sums through the softmax function. Both are
convex problems, so their solutions are unique up to tolerances and can be
checked against closed forms and trusted libraries.
"""

from dsm_project.algorithms.student.linear_models.linear_regression import (
    LinearRegression,
)
from dsm_project.algorithms.student.linear_models.logistic_regression import (
    LogisticRegression,
    sigmoid,
    softmax,
)

__all__ = ["LinearRegression", "LogisticRegression", "sigmoid", "softmax"]
