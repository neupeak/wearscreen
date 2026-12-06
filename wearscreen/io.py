"""Zero-dependency CSV/DataFrame ingestion, calendar-day alignment, and report formatting."""
from __future__ import annotations

import collections
import csv
import json
import pathlib
from datetime import date, datetime, timedelta
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .core import screen_within_person
from .presets import get_preset

PathLike = Union[str, pathlib.Path]
DEFAULT_NA = {"", "na", "nan", "n/a", "null", "none", "."}


def _parse_date(val: object) -> date:
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    s = str(val).strip()
    if "T" in s:
        s = s.split("T", 1)[0]
    elif " " in s:
        s = s.split(" ", 1)[0]
    for fmt in ("%Y-%m-%d", "%Y/%m/%d"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Cannot parse calendar date from {val!r}; expected YYYY-MM-DD.")


def _parse_float(val: object, na_lower: set[str]) -> float:
    if val is None:
        return float("nan")
    if isinstance(val, (int, float, np.number)):
        return float(val)
    s = str(val).strip()
    if s.lower() in na_lower:
        return float("nan")
    return float(s)


def align_daily_table(
    dates: Sequence[object],
    columns: Mapping[str, Sequence[object]],
    na_values: Iterable[str] = DEFAULT_NA,
) -> Dict[str, object]:
    """Align irregular daily rows onto a contiguous calendar-day grid.

    Missing calendar days are filled with NaN so 30-day rolling standardization always
    references the true preceding 30 calendar days rather than 30 worn rows. Duplicate
    dates, if present, are combined by taking the per-day median of non-missing values.
    """
    if len(dates) == 0:
        raise ValueError("Input contains zero rows.")
    metric_names = list(columns.keys())
    if not metric_names:
        raise ValueError("Input contains no metric columns.")

    na_lower = {str(v).strip().lower() for v in na_values}
    parsed_dates = [_parse_date(d) for d in dates]
    for name in metric_names:
        if len(columns[name]) != len(parsed_dates):
            raise ValueError(f"Column {name!r} has {len(columns[name])} rows, expected {len(parsed_dates)}.")

    d_min, d_max = min(parsed_dates), max(parsed_dates)
    n_days = (d_max - d_min).days + 1
    full_dates = [d_min + timedelta(days=i) for i in range(n_days)]
    weekdays = np.array([d.weekday() for d in full_dates], dtype=int)

    by_day: Dict[int, List[int]] = collections.defaultdict(list)
    for row_idx, d in enumerate(parsed_dates):
        by_day[(d - d_min).days].append(row_idx)

    raw = np.full((n_days, len(metric_names)), np.nan, dtype=float)
    for j, name in enumerate(metric_names):
        col_vals = [_parse_float(v, na_lower) for v in columns[name]]
        for day_offset, row_indices in by_day.items():
            if len(row_indices) == 1:
                raw[day_offset, j] = col_vals[row_indices[0]]
            else:
                vals = [col_vals[r] for r in row_indices if not np.isnan(col_vals[r])]
                if vals:
                    raw[day_offset, j] = float(np.median(vals))

    return {
        "raw": raw,
        "metric_names": metric_names,
        "dates": full_dates,
        "weekdays": weekdays,
        "n_input_rows": len(parsed_dates),
        "n_calendar_days": n_days,
        "n_filled_gap_days": n_days - len(by_day),
        "date_range": (d_min.isoformat(), d_max.isoformat()),
    }


def load_daily_csv(
    path: PathLike,
    date_col: str = "date",
    metric_cols: Optional[Sequence[str]] = None,
    na_values: Iterable[str] = DEFAULT_NA,
) -> Dict[str, object]:
    """Load a daily wearable summary CSV and align it onto a contiguous calendar-day grid."""
    p = pathlib.Path(path)
    na_lower = {str(v).strip().lower() for v in na_values}
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV file {p} has no header row.")
        if date_col not in reader.fieldnames:
            raise ValueError(f"Date column {date_col!r} not found in {p}; columns are {reader.fieldnames}.")
        rows = list(reader)

    if not rows:
        raise ValueError(f"CSV file {p} contains no data rows.")

    candidate_cols = list(metric_cols) if metric_cols is not None else [c for c in reader.fieldnames if c != date_col]
    missing = [c for c in candidate_cols if c not in reader.fieldnames]
    if missing:
        raise ValueError(f"Requested metric columns not found in {p}: {missing}")

    selected_cols: List[str] = []
    for c in candidate_cols:
        if metric_cols is not None:
            selected_cols.append(c)
            continue
        # Auto-select columns whose non-missing entries parse as numbers
        is_num = True
        has_any = False
        for row in rows:
            s = (row.get(c) or "").strip()
            if s.lower() in na_lower:
                continue
            has_any = True
            try:
                float(s)
            except ValueError:
                is_num = False
                break
        if is_num and has_any:
            selected_cols.append(c)

    dates = [row[date_col] for row in rows]
    cols = {c: [row[c] for row in rows] for c in selected_cols}
    return align_daily_table(dates, cols, na_values=na_values)


def _merge_preset_kwargs(preset: Optional[str], kwargs: Dict[str, object]) -> Dict[str, object]:
    merged = dict(kwargs)
    if preset is not None:
        cfg = get_preset(preset)
        merged.setdefault("families", cfg["families"])
        merged.setdefault("steps_metric", cfg["steps_metric"])
        merged.setdefault("definitional_rules", cfg["definitional_rules"])
        merged.setdefault("contextual_rules", cfg["contextual_rules"])
    return merged


def screen_csv(
    path: PathLike,
    date_col: str = "date",
    metric_cols: Optional[Sequence[str]] = None,
    preset: Optional[str] = None,
    **kwargs: object,
) -> Dict[str, object]:
    """Load a daily CSV, align to contiguous calendar days, and run the six-step screen."""
    loaded = load_daily_csv(path, date_col=date_col, metric_cols=metric_cols)
    call_kwargs = _merge_preset_kwargs(preset, kwargs)
    result = screen_within_person(
        raw_matrix=loaded["raw"],  # type: ignore[arg-type]
        metric_names=loaded["metric_names"],  # type: ignore[arg-type]
        weekdays=loaded["weekdays"],  # type: ignore[arg-type]
        **call_kwargs,  # type: ignore[arg-type]
    )
    result["date_range"] = loaded["date_range"]
    result["n_calendar_days"] = loaded["n_calendar_days"]
    result["n_filled_gap_days"] = loaded["n_filled_gap_days"]
    result["n_metrics"] = len(loaded["metric_names"])  # type: ignore[arg-type]
    return result


def screen_dataframe(
    df: object,
    date_col: str = "date",
    metric_cols: Optional[Sequence[str]] = None,
    preset: Optional[str] = None,
    **kwargs: object,
) -> Dict[str, object]:
    """Run the six-step screen on any DataFrame-like object (e.g., pandas or polars) without requiring pandas."""
    if not hasattr(df, "columns"):
        raise TypeError("Expected a DataFrame-like object with a `.columns` attribute.")
    cols_all = [str(c) for c in getattr(df, "columns")]
    if date_col not in cols_all:
        raise ValueError(f"Date column {date_col!r} not found in DataFrame columns: {cols_all}")

    def _to_list(col_obj: object) -> List[object]:
        if hasattr(col_obj, "tolist"):
            return list(col_obj.tolist())
        return list(col_obj)  # type: ignore[arg-type]

    dates = _to_list(df[date_col])  # type: ignore[index]
    candidates = list(metric_cols) if metric_cols is not None else [c for c in cols_all if c != date_col]
    col_map: Dict[str, List[object]] = {}
    for c in candidates:
        vals = _to_list(df[c])  # type: ignore[index]
        if metric_cols is not None:
            col_map[c] = vals
            continue
        ok_num = True
        has_any = False
        for v in vals:
            if v is None or (isinstance(v, float) and np.isnan(v)):
                continue
            s = str(v).strip().lower()
            if s in DEFAULT_NA:
                continue
            has_any = True
            try:
                float(v)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                ok_num = False
                break
        if ok_num and has_any:
            col_map[c] = vals

    loaded = align_daily_table(dates, col_map)
    call_kwargs = _merge_preset_kwargs(preset, kwargs)
    result = screen_within_person(
        raw_matrix=loaded["raw"],  # type: ignore[arg-type]
        metric_names=loaded["metric_names"],  # type: ignore[arg-type]
        weekdays=loaded["weekdays"],  # type: ignore[arg-type]
        **call_kwargs,  # type: ignore[arg-type]
    )
    result["date_range"] = loaded["date_range"]
    result["n_calendar_days"] = loaded["n_calendar_days"]
    result["n_filled_gap_days"] = loaded["n_filled_gap_days"]
    result["n_metrics"] = len(loaded["metric_names"])  # type: ignore[arg-type]
    return result


def format_summary(result: Mapping[str, object], max_rows: int = 30) -> str:
    """Format a screening result dictionary into a clean human-readable summary table."""
    lines: List[str] = []
    if "date_range" in result:
        dr = result["date_range"]
        lines.append(
            f"Date range:          {dr[0]} to {dr[1]} "  # type: ignore[index]
            f"({result.get('n_calendar_days')} calendar days, "
            f"{result.get('n_filled_gap_days', 0)} gap days filled with NaN)"
        )
    if "n_metrics" in result:
        lines.append(f"Metrics analysed:    {result['n_metrics']}")
    lines.append(f"Tests evaluated:     {result['n_tests']}")
    lines.append(f"Pass BH-FDR:         {result['n_pass_fdr']}")
    by_cat = result.get("by_category")
    cat_str = f" ({dict(by_cat)})" if isinstance(by_cat, Mapping) and by_cat else ""
    lines.append(f"Stable survivors:    {result['n_survived']}{cat_str}")

    survivors: Sequence[Mapping[str, object]] = result.get("survivors", [])  # type: ignore[assignment]
    if not survivors:
        lines.append("\nNo associations survived all screening stages.")
        return "\n".join(lines)

    ordered = sorted(survivors, key=lambda r: -abs(float(r["rho"])))
    lines.append("")
    lines.append(
        f"{'Category':<14} {'Association':<38} {'rho':>7} {'1st/2nd half':>15} {'p':>8} {'n':>6}"
    )
    lines.append("-" * 92)
    for row in ordered[:max_rows]:
        arrow = "-> next-day" if row["lag"] else "<->"
        pair_label = f"{row['x']} {arrow} {row['y']}"
        halves = f"{float(row['rho_half1']):+.2f} / {float(row['rho_half2']):+.2f}"
        lines.append(
            f"{str(row['category']):<14} {pair_label:<38} "
            f"{float(row['rho']):>+7.2f} {halves:>15} {float(row['p']):>8.4f} {int(row['n_days']):>6d}"
        )
    if len(ordered) > max_rows:
        lines.append(f"... ({len(ordered) - max_rows} more surviving rows omitted)")
    return "\n".join(lines)


def write_results_json(result: Mapping[str, object], path: PathLike, include_all_tests: bool = False) -> None:
    """Save screening results as clean JSON."""
    payload = dict(result)
    if not include_all_tests and "all_tests" in payload:
        payload.pop("all_tests")
    pathlib.Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_results_csv(result: Mapping[str, object], path: PathLike, survivors_only: bool = True) -> None:
    """Save surviving (or all) tested pairs as a flat CSV table."""
    rows: Sequence[Mapping[str, object]] = (
        result.get("survivors", []) if survivors_only else result.get("all_tests", [])  # type: ignore[assignment]
    )
    fields = [
        "category", "x", "y", "lag", "n_days", "rho", "p",
        "rho_half1", "rho_half2", "pass_fdr", "survived",
    ]
    with pathlib.Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in sorted(rows, key=lambda item: -abs(float(item["rho"]))):
            writer.writerow(r)
