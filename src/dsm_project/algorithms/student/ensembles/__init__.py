"""Tree ensembles: random forests (bagging) and gradient boosting.

Both combine many CART trees, but in opposite ways. A random forest grows
deep, independent trees on bootstrap samples and *averages* them to cut
variance. Gradient boosting grows shallow trees *one after another*, each
fitted to the errors of the model so far, to cut bias.
"""

from dsm_project.algorithms.student.ensembles.gradient_boosting import (
    GradientBoostingRegressor,
)
from dsm_project.algorithms.student.ensembles.random_forest import (
    RandomForestClassifier,
    RandomForestRegressor,
)

__all__ = [
    "GradientBoostingRegressor",
    "RandomForestClassifier",
    "RandomForestRegressor",
]
