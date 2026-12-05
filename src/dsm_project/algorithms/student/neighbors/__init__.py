"""k-nearest neighbours: predictions from the most similar past sessions.

KNN makes almost no assumptions about the shape of the relationship between
inputs and output; it only assumes that sessions that are close in feature
space burn similar calories. That makes it a useful contrast with the linear
models, at the price of slow predictions and sensitivity to feature scaling.
"""

from dsm_project.algorithms.student.neighbors.knn import (
    KNeighborsClassifier,
    KNeighborsRegressor,
    pairwise_distances,
)

__all__ = ["KNeighborsClassifier", "KNeighborsRegressor", "pairwise_distances"]
