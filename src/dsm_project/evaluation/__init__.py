"""Metrics, uncertainty, and diagnostics that preserve task-specific meaning."""

from dsm_project.evaluation.comparison import comparison_table
from dsm_project.evaluation.diagnostics import (
    compare_estimators,
    error_by_group,
    permutation_importance,
)
from dsm_project.evaluation.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    log_loss,
    macro_f1_score,
    mean_absolute_error,
    per_class_precision_recall_f1,
    r2_score,
    root_mean_squared_error,
)
from dsm_project.evaluation.uncertainty import (
    ConfidenceInterval,
    bootstrap_metric,
    paired_bootstrap_difference,
)

__all__ = [
    "ConfidenceInterval",
    "accuracy_score",
    "balanced_accuracy_score",
    "bootstrap_metric",
    "compare_estimators",
    "comparison_table",
    "confusion_matrix",
    "error_by_group",
    "log_loss",
    "macro_f1_score",
    "mean_absolute_error",
    "paired_bootstrap_difference",
    "permutation_importance",
    "per_class_precision_recall_f1",
    "r2_score",
    "root_mean_squared_error",
]
