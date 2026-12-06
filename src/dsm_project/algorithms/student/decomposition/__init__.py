"""Principal component analysis.

PCA rotates the standardised inputs onto new axes ordered by how much of the
data's variation they capture. In this project it answers whether the seven
inputs really carry seven independent pieces of information, or whether a
couple of combinations (body size and workout effort) summarise most sessions.
"""

from dsm_project.algorithms.student.decomposition.pca import PCA

__all__ = ["PCA"]
