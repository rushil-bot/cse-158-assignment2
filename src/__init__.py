"""CSE 158/258 Assignment 2: Skytrax Airline Recommendations package."""

from .data_loader import (
    SUBRATING_COLS,
    METADATA_COLS,
    load_skytrax_dataset,
    make_synthetic_skytrax,
    make_splits,
)
from .baselines import (
    MajorityBaseline,
    AirlineRateBaseline,
    MetadataBiasClassifier,
    TfidfTextClassifier,
    TfidfRatingRegressor,
)
from .models import (
    HybridRecommendationClassifier,
    AirlineSegmentLatentFactor,
    analyze_subrating_drivers,
)
from .evaluate import (
    compute_classification_metrics,
    compute_regression_metrics,
    evaluate_by_segment,
    extract_top_text_features,
    plot_model_comparison,
    plot_roc_curves,
    plot_subrating_drivers,
)

__all__ = [
    "SUBRATING_COLS",
    "METADATA_COLS",
    "load_skytrax_dataset",
    "make_synthetic_skytrax",
    "make_splits",
    "MajorityBaseline",
    "AirlineRateBaseline",
    "MetadataBiasClassifier",
    "TfidfTextClassifier",
    "TfidfRatingRegressor",
    "HybridRecommendationClassifier",
    "AirlineSegmentLatentFactor",
    "analyze_subrating_drivers",
    "compute_classification_metrics",
    "compute_regression_metrics",
    "evaluate_by_segment",
    "extract_top_text_features",
    "plot_model_comparison",
    "plot_roc_curves",
    "plot_subrating_drivers",
]
