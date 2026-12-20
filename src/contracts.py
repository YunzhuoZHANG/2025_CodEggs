"""Validate archive coverage against the configured design before comparison."""
from collections import Counter
from itertools import product
import json
import math
from numbers import Integral, Real

from core import CFG, CLASS_NAMES, REGIONAL_PERIODS, REGION_NAMES

PERIODS = [f"{lo}-{hi}" for lo, hi in REGIONAL_PERIODS]
TAIL = "{}-{}".format(*CFG["tail"])
ALL_PERIODS = PERIODS + [TAIL]
TAIL_LABEL = f"{TAIL} (4-year tail)"
METRICS = ("Severe", "High + severe")
BASELINES = CFG["baselines"]
CELL_SUFFIXES = ("", "_mean", "_sd", "_ci_low", "_ci_high", "_n")


def read_reference(path):
    """Standard JSON decoding would silently discard duplicate field names."""
    def unique_fields(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{path.name}: duplicate field {key!r}")
            result[key] = value
        return result

    return json.loads(path.read_text(), object_pairs_hook=unique_fields)


def check_keys(label, actual, expected, size):
    expected = set(expected)
    if len(expected) != size:
        raise ValueError(f"{label}: invalid design, expected {size} unique keys")
    counts = Counter(actual)
    duplicates = [k for k, n in counts.items() if n > 1]
    missing = expected - counts.keys()
    unknown = counts.keys() - expected
    if duplicates or missing or unknown:
        raise ValueError(
            f"{label}: duplicates={duplicates[:3]}, missing={list(missing)[:3]}, "
            f"unknown={list(unknown)[:3]}"
        )


def index_table(rows, periods, label, peaks):
    check_keys(label, (row.get("region") for row in rows), REGION_NAMES, 8)
    fields = {"region", "spawning_months", "season_days", "peak_period"}
    fields.update(period + suffix for period in periods for suffix in CELL_SUFFIXES)
    for row in rows:
        name = row["region"]
        if set(row) != fields:
            raise ValueError(f"{label} {name}: missing or unknown fields {set(row) ^ fields}")
        if row["peak_period"] not in peaks:
            raise ValueError(f"{label} {name}: invalid peak_period")
        for period in periods:
            if not isinstance(row[period], str):
                raise ValueError(f"{label} {name}: invalid display for {period}")
            for suffix in CELL_SUFFIXES[1:]:
                value = row[period + suffix]
                if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                    raise ValueError(f"{label} {name}: invalid {period}{suffix}")
    return {row["region"]: row for row in rows}


def table_pairs(table, main, tail):
    """Match by identity. The archive's single tail period has its own peak label."""
    if len(ALL_PERIODS) != 6 or len(set(ALL_PERIODS)) != 6:
        raise ValueError("Expected five distinct main periods and one separate tail")
    current = index_table(table, ALL_PERIODS, "computed S1", PERIODS)
    primary = index_table(main, PERIODS, "main S1", PERIODS)
    last = index_table(tail, [TAIL], "tail S1", [TAIL])
    return [(current[name], primary[name], last[name]) for name in REGION_NAMES]


def check_overall(rows, periods, label):
    if len(periods) not in (1, 5, 6):
        raise ValueError(f"{label}: invalid period count")
    keys = ((row["baseline"], row["metric"], row["period"]) for row in rows)
    check_keys(label, keys, product(BASELINES, METRICS, periods), 4 * len(periods))


def check_categories(frame):
    keys = zip(frame.baseline, frame.metric, frame.period)
    check_keys("categories", keys, product(BASELINES, CLASS_NAMES, ALL_PERIODS), 60)


def check_months(frame):
    for month in frame.month:
        if isinstance(month, bool) or not isinstance(month, Integral) or not 1 <= month <= 12:
            raise ValueError(f"Invalid month: {month!r}")
    periods = [tuple(pair) for pair in REGIONAL_PERIODS + [CFG["tail"]]]
    keys = zip(frame.baseline, zip(frame.start, frame.end), frame.region, frame.month)
    expected = product(BASELINES, periods, REGION_NAMES, range(1, 13))
    check_keys("monthly samples", keys, expected, 1152)
