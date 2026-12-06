"""wearscreen: within-person association screening for longitudinal consumer wearable data."""

from .context import audit_reading_context
from .core import (
    benjamini_hochberg,
    circular_shift_p,
    monthly_shift_screen,
    phase_surrogate_p,
    rank_partial_corr,
    rolling_zscore,
    screen_pooled,
    screen_within_person,
)
from .io import (
    align_daily_table,
    format_summary,
    load_daily_csv,
    screen_csv,
    screen_dataframe,
    write_results_csv,
    write_results_json,
)
from .presets import (
    APPLE_WATCH_PRESET,
    FITBIT_PMDATA_PRESET,
    get_preset,
    list_presets,
)
from .synthetic import simulate_wearable_record

__version__ = "0.1.0"
__all__ = [
    "rolling_zscore",
    "rank_partial_corr",
    "circular_shift_p",
    "phase_surrogate_p",
    "benjamini_hochberg",
    "screen_within_person",
    "screen_pooled",
    "monthly_shift_screen",
    "audit_reading_context",
    "align_daily_table",
    "load_daily_csv",
    "screen_csv",
    "screen_dataframe",
    "format_summary",
    "write_results_json",
    "write_results_csv",
    "APPLE_WATCH_PRESET",
    "FITBIT_PMDATA_PRESET",
    "get_preset",
    "list_presets",
    "simulate_wearable_record",
]
