"""Model-grounded SHAP explainability and deterministic fallback explanation helpers."""

from src.explainability.fallback_explainer import (
    explain_fallback_decision,
    inspect_feature_completeness,
)
from src.explainability.shap_explainer import (
    ExplainerFailureError,
    PreparednessExplainer,
    UnsupportedExplainerError,
)

__all__ = [
    "ExplainerFailureError",
    "PreparednessExplainer",
    "UnsupportedExplainerError",
    "explain_fallback_decision",
    "inspect_feature_completeness",
]
