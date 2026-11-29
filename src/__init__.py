"""CSE 158/258 Assignment 2: Airline Recommendations package."""

from .data_loader import (
    SUBRATING_COLS,
    METADATA_COLS,
    TASK1_LEAKAGE_COLS,
    REPAIRED_RATING_COL,
    add_repaired_overall_rating,
    assert_no_task1_leakage,
    is_task1_forbidden,
    select_task1_dataframe,
    task1_inputs,
    load_airline_reviews_dataset,
    make_synthetic_airline_reviews,
    make_splits,
)
from .baselines import (
    MajorityBaseline,
    AirlineRateBaseline,
    MetadataBiasClassifier,
    TfidfTextClassifier,
    RatingGlobalMeanBaseline,
    RatingAirlineMeanBaseline,
    MetadataBiasRegressor,
    TfidfRatingRegressor,
)
from .models import (
    HybridRecommendationClassifier,
    AirlineSegmentLatentFactor,
    SubratingDriverModel,
    analyze_subrating_drivers,
    bootstrap_driver_coefficients,
    driver_segment_contrast,
    subrating_predictive_contribution,
)
from .evaluate import (
    airline_volume_tiers,
    assert_no_split_overlap,
    check_rating_invariance,
    check_split_integrity,
    collect_error_cases,
    compute_classification_metrics,
    compute_regression_metrics,
    evaluate_by_segment,
    extract_top_text_features,
    find_disagreement_cases,
    lexicon_mention_rates,
    log_odds_terms,
    mask_recommendation_phrases,
    paired_bootstrap_difference,
    plot_calibration_curves,
    plot_driver_intervals,
    plot_eda_airlines,
    plot_eda_missingness_and_ratings,
    plot_eda_segments,
    plot_eda_temporal_and_length,
    plot_lexicon_weights,
    plot_model_comparison,
    plot_pr_curves,
    plot_roc_curves,
    plot_subrating_drivers,
    plot_top_ngrams,
    select_threshold,
)
from .tuning import SEARCH_SPACES, tune_model, tune_on_validation

__all__ = [name for name in dir() if not name.startswith("_")]
