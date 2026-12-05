"""Clustering: K-means (centroid-based) and DBSCAN (density-based).

K-means asks "if every session had to belong to one of K typical workout
profiles, what would those profiles be?" DBSCAN asks a different question:
"which sessions sit in dense, ordinary regions, and which are isolated?" The
project uses K-means to describe workout profiles and DBSCAN to flag unusual
sessions worth checking before trusting a calorie estimate.
"""

from dsm_project.algorithms.student.clustering.dbscan import DBSCAN, radius_neighbors
from dsm_project.algorithms.student.clustering.kmeans import KMeans, squared_distances

__all__ = ["DBSCAN", "KMeans", "radius_neighbors", "squared_distances"]
