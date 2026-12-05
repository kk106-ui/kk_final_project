"""Classification and regression trees (CART).

A tree asks a sequence of yes/no questions about the inputs ("is the session
longer than 15.5 minutes?") and predicts with the average of the training
sessions that answered the same way. Trees capture interactions such as
"long *and* intense" without being told about them, and they are the building
block of the random forest and gradient boosting ensembles.
"""

from dsm_project.algorithms.student.trees.cart import (
    BinMapper,
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    Tree,
    TreeBuilder,
    resolve_max_features,
)

__all__ = [
    "BinMapper",
    "DecisionTreeClassifier",
    "DecisionTreeRegressor",
    "Tree",
    "TreeBuilder",
    "resolve_max_features",
]
