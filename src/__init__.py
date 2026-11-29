"""CSE 158/258 Assignment 2: Airline Recommendations package."""

from .data_loader import (
    SUBRATING_COLS,
    METADATA_COLS,
    TASK1_LEAKAGE_COLS,
    assert_no_task1_leakage,
    select_task1_dataframe,
    load_airline_reviews_dataset,
    make_synthetic_airline_reviews,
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
    plot_eda_airlines,
    plot_eda_missingness_and_ratings,
    plot_eda_segments,
    plot_eda_temporal_and_length,
    plot_model_comparison,
    plot_roc_curves,
    plot_subrating_drivers,
)

__all__ = [
    "SUBRATING_COLS",
    "METADATA_COLS",
    "TASK1_LEAKAGE_COLS",
    "assert_no_task1_leakage",
    "select_task1_dataframe",
    "load_airline_reviews_dataset",
    "make_synthetic_airline_reviews",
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
    "plot_eda_airlines",
    "plot_eda_missingness_and_ratings",
    "plot_eda_segments",
    "plot_eda_temporal_and_length",
    "plot_model_comparison",
    "plot_roc_curves",
    "plot_subrating_drivers",
]
