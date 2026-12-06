"""Device-specific metric-family and mechanism-filter presets matching the paper."""
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

PresetDict = Dict[str, object]

APPLE_WATCH_PRESET: PresetDict = {
    "description": (
        "Apple Watch + paired iPhone + weather preset (supports both manuscript shorthand "
        "and snake_case column names)."
    ),
    "steps_metric": "steps",
    "families": {
        # Cardiac
        "hrv": "cardiac",
        "hrv_sdnn": "cardiac",
        "rhr": "cardiac",
        "resting_hr": "cardiac",
        "walkHR": "cardiac",
        "walk_hr": "cardiac",
        # Blood oxygen
        "spo2": "spo2",
        # Gait (primarily iPhone mobility estimates)
        "walkSpeed": "gait",
        "walk_speed": "gait",
        "stepLen": "gait",
        "step_len": "gait",
        "doubleSupport": "gait",
        "double_support": "gait",
        "walkAsym": "gait",
        "walk_asym": "gait",
        "stairUp": "gait",
        "stair_up": "gait",
        # Activity
        "steps": "activity",
        "exercise": "activity",
        "stand": "activity",
        "flights": "activity",
        # Audio
        "env": "audio",
        "ambient_noise": "audio",
        "phones": "audio",
        "headphone_db": "audio",
        # Weather & light
        "tmax": "weather",
        "humidity": "weather",
        "sunshine": "weather",
        "daylight": "light",
    },
    # Apple counts brisk walking as exercise minutes, creating algorithmic overlap with gait/walking HR
    "definitional_rules": [
        (
            {"exercise"},
            {
                "walkSpeed", "walk_speed",
                "stepLen", "step_len",
                "doubleSupport", "double_support",
                "walkHR", "walk_hr",
                "stairUp", "stair_up",
            },
        ),
    ],
    # Outdoor commuting raises both walking activity and ambient/headphone audio exposure
    "contextual_rules": [
        (
            {"env", "ambient_noise", "phones", "headphone_db"},
            {"steps", "stand", "walkSpeed", "walk_speed", "stepLen", "step_len"},
        ),
    ],
}

FITBIT_PMDATA_PRESET: PresetDict = {
    "description": (
        "Fitbit Versa 2 + PMSys wellness/training + intake preset matching the PMData external validation."
    ),
    "steps_metric": "steps",
    "families": {
        "rhr": "cardiac",
        "steps": "activity",
        "exercise": "activity",
        "light": "activity",
        "sedentary": "activity",
        "zone": "activity",
        "load": "activity",
        "sleep_dur": "sleep",
        "sleep_eff": "sleep",
        "deep": "sleep",
        "sleep_score": "sleep",
        "fatigue": "self_report",
        "mood": "self_report",
        "readiness": "self_report",
        "sleep_quality": "self_report",
        "soreness": "self_report",
        "stress": "self_report",
        "sleep_h_self": "self_report",
        "fluid": "intake",
        "alcohol": "intake",
    },
    "definitional_rules": [
        ({"sleep_score"}, {"rhr"}),
        ({"zone"}, {"rhr"}),
        ({"sedentary"}, {"sleep_dur", "sleep_eff", "deep", "sleep_score"}),
        ({"sleep_h_self"}, {"sleep_dur", "sleep_eff", "deep", "sleep_score"}),
    ],
    "contextual_rules": [
        ({"fluid", "alcohol"}, {"steps", "exercise", "light", "sedentary", "zone", "load"}),
    ],
}

_PRESETS: Dict[str, PresetDict] = {
    "apple_watch": APPLE_WATCH_PRESET,
    "fitbit_pmdata": FITBIT_PMDATA_PRESET,
}


def list_presets() -> List[str]:
    """Return available built-in device preset names."""
    return sorted(_PRESETS.keys())


def get_preset(name: str) -> PresetDict:
    """Return a shallow copy of a named built-in preset (`'apple_watch'` or `'fitbit_pmdata'`)."""
    key = name.strip().lower()
    if key not in _PRESETS:
        raise ValueError(f"Unknown preset {name!r}. Available presets: {', '.join(list_presets())}")
    src = _PRESETS[key]
    def_rules: Sequence[Tuple[Iterable[str], Iterable[str]]] = src["definitional_rules"]  # type: ignore[assignment]
    ctx_rules: Sequence[Tuple[Iterable[str], Iterable[str]]] = src["contextual_rules"]  # type: ignore[assignment]
    return {
        "description": src["description"],
        "steps_metric": src["steps_metric"],
        "families": dict(src["families"]),  # type: ignore[arg-type]
        "definitional_rules": [(set(a), set(b)) for a, b in def_rules],
        "contextual_rules": [(set(a), set(b)) for a, b in ctx_rules],
    }
