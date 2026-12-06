"""Student-implemented machine-learning algorithms.

Every estimator here is written from scratch with NumPy. scikit-learn is used
only for its ``BaseEstimator`` plumbing (``get_params``/``set_params`` so the
models fit into ``Pipeline`` and ``clone``); none of the fitting or prediction
logic is delegated to it. Trusted scikit-learn models appear only in tests and
notebooks, clearly labelled, as measuring instruments.

=====================  ==========================================  ===========
Subpackage             Estimators                                  Notebook
=====================  ==========================================  ===========
``linear_models``      LinearRegression, LogisticRegression        02, 03
``neighbors``          KNeighborsRegressor, KNeighborsClassifier   03
``trees``              DecisionTreeRegressor, DecisionTreeClassifier  04
``ensembles``          RandomForestRegressor/Classifier,           04
                       GradientBoostingRegressor
``neural_networks``    MLPRegressor, MLPClassifier                 05
``decomposition``      PCA                                         06
``clustering``         KMeans, DBSCAN                              06
=====================  ==========================================  ===========
"""

from dsm_project.algorithms.student._validation import NotFittedError
from dsm_project.algorithms.student.clustering import DBSCAN, KMeans
from dsm_project.algorithms.student.decomposition import PCA
from dsm_project.algorithms.student.ensembles import (
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from dsm_project.algorithms.student.linear_models import (
    LinearRegression,
    LogisticRegression,
)
from dsm_project.algorithms.student.neighbors import (
    KNeighborsClassifier,
    KNeighborsRegressor,
)
from dsm_project.algorithms.student.neural_networks import MLPClassifier, MLPRegressor
from dsm_project.algorithms.student.trees import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
)

__all__ = [
    "DBSCAN",
    "PCA",
    "DecisionTreeClassifier",
    "DecisionTreeRegressor",
    "GradientBoostingRegressor",
    "KMeans",
    "KNeighborsClassifier",
    "KNeighborsRegressor",
    "LinearRegression",
    "LogisticRegression",
    "MLPClassifier",
    "MLPRegressor",
    "NotFittedError",
    "RandomForestClassifier",
    "RandomForestRegressor",
]
