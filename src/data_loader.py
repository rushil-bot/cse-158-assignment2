"""Data loading, schema normalization, synthetic fallback, and leakage-safe splits."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SUBRATING_COLS: List[str] = [
    "seat_comfort",
    "cabin_service",
    "food_beverages",
    "inflight_entertainment",
    "ground_service",
    "wifi_connectivity",
    "value_for_money",
]

METADATA_COLS: List[str] = [
    "airline",
    "cabin_type",
    "traveller_type",
    "route",
    "aircraft",
    "verified",
]

TASK1_LEAKAGE_COLS: List[str] = [*SUBRATING_COLS, "overall_rating"]


def assert_no_task1_leakage(feature_cols: Iterable[str], allow_target: bool = False) -> None:
    """Raise ValueError if any Task 1 feature/DataFrame includes post-hoc rating columns (or target unless allowed)."""
    forbidden = set(TASK1_LEAKAGE_COLS)
    if not allow_target:
        forbidden.add("recommended")
    leaked = sorted(forbidden.intersection(feature_cols))
    if leaked:
        raise ValueError(f"Task 1 anti-leakage violation! Forbidden columns present: {leaked}")


def select_task1_dataframe(df: pd.DataFrame, include_target: bool = False) -> pd.DataFrame:
    """Return a copy of df with all post-hoc rating columns removed for rating-excluded Task 1 modeling."""
    drop_cols = list(TASK1_LEAKAGE_COLS)
    if not include_target:
        drop_cols.append("recommended")
    return df.drop(columns=[c for c in drop_cols if c in df.columns]).copy()

COLUMN_ALIASES: Dict[str, List[str]] = {
    "airline": ["airline", "airline_name", "airline name"],
    "review_title": ["review_title", "header", "title", "review title"],
    "review_text": [
        "review_text",
        "customer_review",
        "content",
        "review",
        "reviews",
        "comment",
    ],
    "traveller_type": ["traveller_type", "type_of_traveller", "type of traveller"],
    "cabin_type": ["cabin_type", "seat_type", "cabin_flown", "cabin", "seat type"],
    "route": ["route"],
    "aircraft": ["aircraft"],
    "date": ["date", "review_date", "date_published", "date flown", "date_flown"],
    "seat_comfort": ["seat_comfort", "seat comfort"],
    "cabin_service": [
        "cabin_service",
        "cabin_staff_service",
        "cabin staff service",
        "cabin service",
    ],
    "food_beverages": [
        "food_beverages",
        "food_&_beverages",
        "food & beverages",
        "food and beverages",
    ],
    "inflight_entertainment": [
        "inflight_entertainment",
        "inflight entertainment",
        "entertainment",
    ],
    "ground_service": ["ground_service", "ground service"],
    "wifi_connectivity": [
        "wifi_connectivity",
        "wifi_&_connectivity",
        "wifi & connectivity",
        "wifi and connectivity",
    ],
    "value_for_money": ["value_for_money", "value for money"],
    "overall_rating": ["overall_rating", "overall", "overall rating", "rating"],
    "recommended": ["recommended", "recommend"],
    "verified": ["verified", "trip_verified"],
}

_VERIFIED_PREFIX_RE = re.compile(
    r"^\s*(?:✅\s*)?(Trip Verified|Not Verified|Verified Review)\s*\|\s*",
    flags=re.IGNORECASE,
)


def _normalize_col_name(col: str) -> str:
    return re.sub(r"[\s-]+", "_", col.strip().lower())


def _parse_recommended(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return (series.astype(float) > 0).astype("Int64")
    cleaned = series.astype(str).str.strip().str.lower()
    mapping = {
        "yes": 1,
        "y": 1,
        "true": 1,
        "1": 1,
        "recommended": 1,
        "no": 0,
        "n": 0,
        "false": 0,
        "0": 0,
        "not recommended": 0,
    }
    return cleaned.map(mapping).astype("Int64")


def _extract_verified_and_clean_text(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    texts = df["review_text"].fillna("").astype(str)

    if "verified" not in df.columns:
        extracted = texts.str.extract(_VERIFIED_PREFIX_RE, expand=False)
        df["verified"] = (
            extracted.fillna("unknown")
            .str.lower()
            .map(
                lambda v: "verified"
                if "trip verified" in v or "verified review" in v
                else ("not_verified" if "not verified" in v else "unknown")
            )
        )
    else:
        df["verified"] = (
            df["verified"]
            .fillna("unknown")
            .astype(str)
            .str.strip()
            .str.lower()
            .replace({"true": "verified", "1": "verified", "false": "not_verified", "0": "not_verified"})
        )

    df["review_text"] = texts.str.replace(_VERIFIED_PREFIX_RE, "", regex=True).str.strip()
    return df


def find_dataset_csv(dataset_dir: str | Path = "dataset") -> Optional[Path]:
    """Return the first CSV (or single-CSV ZIP) file found in dataset_dir or repo root fallback."""
    path = Path(dataset_dir)
    if path.exists():
        csv_files = sorted(path.glob("*.csv"))
        if csv_files:
            return csv_files[0]
        zip_files = sorted(path.glob("*.zip"))
        if zip_files:
            return zip_files[0]

    # Fallback: check parent directory (e.g., Airline_review.csv placed at repo root)
    parent = path.resolve().parent
    root_csv = parent / "Airline_review.csv"
    if root_csv.exists():
        return root_csv
    parent_csvs = sorted(parent.glob("*airline*review*.csv"))
    if parent_csvs:
        return parent_csvs[0]
    return None


def load_airline_reviews_dataset(
    csv_path: Optional[str | Path] = None,
    dataset_dir: str | Path = "dataset",
    deduplicate: bool = True,
    deduplicate_review_text: bool = True,
) -> pd.DataFrame:
    """Load and standardize a Kaggle Airline Reviews CSV into canonical columns."""
    if csv_path is None:
        csv_path = find_dataset_csv(dataset_dir)
        if csv_path is None:
            raise FileNotFoundError(
                f"No .csv or .zip file found in '{dataset_dir}'. Download juhibhojani/airline-reviews "
                "from Kaggle into dataset/ or call make_synthetic_airline_reviews() for smoke testing."
            )

    raw = pd.read_csv(csv_path, low_memory=False)
    norm_to_raw = {_normalize_col_name(c): c for c in raw.columns}

    df = pd.DataFrame(index=raw.index)
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            norm_alias = _normalize_col_name(alias)
            if norm_alias in norm_to_raw:
                df[canonical] = raw[norm_to_raw[norm_alias]]
                break

    if "review_text" not in df.columns:
        raise ValueError(f"Could not find review text column in {csv_path}. Columns: {list(raw.columns)}")
    if "recommended" not in df.columns:
        raise ValueError(f"Could not find 'recommended' column in {csv_path}. Columns: {list(raw.columns)}")

    df["recommended"] = _parse_recommended(df["recommended"])
    df = df.dropna(subset=["recommended"]).copy()
    df["recommended"] = df["recommended"].astype(int)

    if "review_title" not in df.columns:
        df["review_title"] = ""
    df["review_title"] = df["review_title"].fillna("").astype(str).str.strip()

    df = _extract_verified_and_clean_text(df)
    df["full_text"] = (df["review_title"] + " " + df["review_text"]).str.strip()
    df = df[df["full_text"].str.len() > 0].copy()

    for col in ["airline", "cabin_type", "traveller_type", "route", "aircraft"]:
        if col not in df.columns:
            df[col] = "Unknown"
        df[col] = df[col].fillna("Unknown").astype(str).str.strip().replace({"": "Unknown"})

    for col in SUBRATING_COLS + ["overall_rating"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "date" in df.columns:
        cleaned_dates = (
            df["date"]
            .astype(str)
            .str.replace(r"(\d+)(st|nd|rd|th)", r"\1", regex=True)
            .str.strip()
        )
        df["date_parsed"] = pd.to_datetime(cleaned_dates, format="mixed", errors="coerce")
        df["year"] = df["date_parsed"].dt.year
    else:
        df["date_parsed"] = pd.NaT
        df["year"] = np.nan

    if deduplicate:
        df = df.drop_duplicates(subset=["airline", "full_text"]).reset_index(drop=True)
        if deduplicate_review_text:
            df = df.drop_duplicates(subset=["airline", "review_text"]).reset_index(drop=True)

    return df


RECOMMENDATION_MASK_PATTERN = re.compile(
    r"""
    (?:
        \b(?:i|we)\s+(?:would|will|do|did|can|could)?\s*(?:not|n['’]t|never|definitely|highly|strongly|certainly|absolutely|totally|really)?\s*(?:not\s+)?recommend(?:ed|ing|s)?(?:\s+(?:this|the|that)?\s*(?:airline|carrier|flight|them|it))?\b
        | \b(?:would|will|do|did|can|could)\s+(?:not|n['’]t|never|definitely|highly|strongly)?\s*(?:not\s+)?recommend(?:ed|ing|s)?(?:\s+(?:this|the|that)?\s*(?:airline|carrier|flight|them|it))?\b
        | \b(?:not|never|highly|strongly|definitely)\s+recommend(?:ed|ing)?\b
        | \brecommend(?:ed|ing)?\s+(?:this\s+airline|them|it|flying\s+with)\b
        | \b(?:(?:i|we)\s+)?(?:will\s+never|would\s+never|will\s+not|would\s+not|won['’]t|wouldn['’]t|never)\s+(?:ever\s+)?fly(?:\s+(?:with\s+)?(?:them|this\s+airline|this\s+carrier))?(?:\s+again)?\b
        | \b(?:stay\s+away(?:\s+from(?:\s+(?:this\s+airline|them))?)?|avoid\s+(?:this\s+airline|flying\s+with\s+them|them\s+at\s+all\s+costs))\b
    )
    """,
    flags=re.IGNORECASE | re.VERBOSE,
)


def mask_recommendation_language(
    texts: pd.Series,
    pattern: re.Pattern[str] = RECOMMENDATION_MASK_PATTERN,
) -> Tuple[pd.Series, pd.Series]:
    """
    Remove narrow explicit recommendation and boycott phrases from review text
    without substituting a mask token (avoiding mask-token frequency leakage).

    Returns (masked_texts, changed_mask).
    """
    orig_norm = texts.fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    masked = (
        orig_norm.str.replace(pattern, " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    changed = masked != orig_norm
    return masked, changed


def make_synthetic_airline_reviews(n_samples: int = 1200, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic synthetic Airline Reviews DataFrame for pipeline smoke testing."""
    rng = np.random.default_rng(seed)

    airlines = [
        ("Qatar Airways", 0.78),
        ("Singapore Airlines", 0.80),
        ("Delta Air Lines", 0.56),
        ("British Airways", 0.48),
        ("United Airlines", 0.42),
        ("Spirit Airlines", 0.24),
        ("Ryanair", 0.30),
    ]
    cabins = ["Economy Class", "Premium Economy", "Business Class", "First Class"]
    travellers = ["Solo Leisure", "Couple Leisure", "Family Leisure", "Business"]
    routes = ["LAX to LHR", "JFK to DOH", "ORD to SFO", "LHR to SIN", "ATL to MIA", "DUB to STN"]
    aircrafts = ["Boeing 777", "Airbus A350", "Boeing 737", "Airbus A320", "Boeing 787"]

    pos_phrases = [
        "friendly crew and smooth boarding",
        "comfortable legroom and great food",
        "on time departure and clean cabin",
        "excellent inflight entertainment and attentive staff",
        "good value for money and seamless connection",
    ]
    neg_phrases = [
        "three hour delay and rude ground staff",
        "cramped seats and lost baggage at arrival",
        "cancelled flight with zero communication",
        "hidden fees and terrible customer service",
        "broken seat recline and inedible meal",
    ]

    rows = []
    start_date = pd.Timestamp("2018-01-01")
    for i in range(n_samples):
        airline, base_prob = airlines[rng.integers(0, len(airlines))]
        cabin = cabins[rng.choice(len(cabins), p=[0.65, 0.12, 0.18, 0.05])]
        traveller = travellers[rng.integers(0, len(travellers))]
        route = routes[rng.integers(0, len(routes))]
        aircraft = aircrafts[rng.integers(0, len(aircrafts))]

        cabin_shift = {"Economy Class": -0.05, "Premium Economy": 0.03, "Business Class": 0.12, "First Class": 0.15}[cabin]
        latent_quality = np.clip(base_prob + cabin_shift + rng.normal(0, 0.22), 0.02, 0.98)
        recommended = int(rng.random() < latent_quality)

        def _score(shift: float = 0.0) -> int:
            raw = 1.0 + 4.0 * np.clip(latent_quality + shift + rng.normal(0, 0.12), 0, 1)
            return int(np.clip(np.round(raw), 1, 5))

        seat = _score(0.05 if cabin in ("Business Class", "First Class") else -0.05)
        crew = _score(0.05)
        food = _score()
        ife = _score() if rng.random() > 0.5 else np.nan
        ground = _score(-0.05 if traveller == "Business" else 0.0)
        wifi = _score() if rng.random() > 0.7 else np.nan
        value = _score(0.1 if airline in ("Ryanair", "Spirit Airlines") and recommended else 0.0)
        overall = (
            float(np.clip(np.round(1 + 8 * latent_quality + rng.normal(0, 0.8)), 1, 9))
            if rng.random() > 0.03
            else np.nan
        )

        p1 = pos_phrases[rng.integers(0, len(pos_phrases))] if recommended else neg_phrases[rng.integers(0, len(neg_phrases))]
        p2 = pos_phrases[rng.integers(0, len(pos_phrases))] if rng.random() < latent_quality else neg_phrases[rng.integers(0, len(neg_phrases))]
        title = f"{'Great' if recommended else 'Disappointing'} flight on {airline}"
        body = f"Flew {cabin} as {traveller} on {route}. Experience had {p1} and {p2}."
        dt = start_date + pd.Timedelta(days=int(rng.integers(0, 2500)))

        rows.append(
            {
                "airline": airline,
                "review_title": title,
                "review_text": body,
                "full_text": f"{title} {body}",
                "traveller_type": traveller,
                "cabin_type": cabin,
                "route": route,
                "aircraft": aircraft,
                "verified": "verified" if rng.random() > 0.25 else "not_verified",
                "date_parsed": dt,
                "year": dt.year,
                "seat_comfort": seat,
                "cabin_service": crew,
                "food_beverages": food,
                "inflight_entertainment": ife,
                "ground_service": ground,
                "wifi_connectivity": wifi,
                "value_for_money": value,
                "overall_rating": overall,
                "recommended": recommended,
            }
        )

    return pd.DataFrame(rows)


def make_splits(
    df: pd.DataFrame,
    strategy: str = "stratified",
    test_size: float = 0.2,
    val_size: float = 0.15,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create train / val / test splits using stratified random or chronological ordering."""
    if strategy == "temporal":
        if "date_parsed" not in df.columns or df["date_parsed"].isna().all():
            raise ValueError("Temporal split requested, but 'date_parsed' has no valid dates.")
        dated = df.dropna(subset=["date_parsed"]).sort_values(["date_parsed", "airline", "full_text"], kind="mergesort").reset_index(drop=True)
        n = len(dated)
        n_test = int(round(n * test_size))
        n_val = int(round(n * val_size))
        n_train = n - n_val - n_test
        return (
            dated.iloc[:n_train].copy(),
            dated.iloc[n_train : n_train + n_val].copy(),
            dated.iloc[n_train + n_val :].copy(),
        )

    if strategy == "stratified":
        train_val, test = train_test_split(
            df, test_size=test_size, random_state=seed, stratify=df["recommended"]
        )
        rel_val = val_size / (1.0 - test_size)
        train, val = train_test_split(
            train_val, test_size=rel_val, random_state=seed, stratify=train_val["recommended"]
        )
        return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)

    raise ValueError(f"Unknown split strategy '{strategy}'. Choose 'stratified' or 'temporal'.")
