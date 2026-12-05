"""Multilayer perceptrons trained with backpropagation and Adam.

A neural network stacks linear maps and simple non-linear functions, so it can
represent smooth curved relationships (calories rising faster for long *and*
intense sessions) without hand-made interaction features. The price is a
non-convex objective: results depend on the random initialisation, which is
why every network here takes a ``random_state``.
"""

from dsm_project.algorithms.student.neural_networks.mlp import (
    MLPClassifier,
    MLPRegressor,
)

__all__ = ["MLPClassifier", "MLPRegressor"]
