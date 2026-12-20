"""Regression guards against incomplete archives with plausible row counts."""
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from contracts import (ALL_PERIODS, BASELINES, CELL_SUFFIXES, METRICS, PERIODS,
                       TAIL, TAIL_LABEL, check_categories, check_months,
                       check_overall, read_reference, table_pairs)
from core import CFG, CLASS_NAMES, REGION_NAMES, REGIONAL_PERIODS


def s1_rows(periods):
    rows = []
    for name in REGION_NAMES:
        row = dict(region=name, spawning_months="1", season_days=31, peak_period=periods[0])
        for period in periods:
            row[period] = "0.0 (0.0-0.0)"
            for key in ("mean", "sd", "ci_low", "ci_high", "n"):
                row[f"{period}_{key}"] = 0
            row[period + "_n"] = 4 if period == TAIL else 20
        rows.append(row)
    return rows


class TableCoverage(unittest.TestCase):
    def setUp(self):
        self.current = s1_rows(ALL_PERIODS)
        self.main = s1_rows(PERIODS)
        self.tail = s1_rows([TAIL])

    def pairs(self):
        return table_pairs(self.current, self.main, self.tail)

    def test_region_order_independent(self):
        self.main.reverse()
        self.tail.reverse()
        pairs = self.pairs()
        self.assertEqual(len(pairs), 8)
        for current, main, tail in pairs:
            self.assertEqual(current["region"], main["region"])
            self.assertEqual(current["region"], tail["region"])

    def test_missing_cell(self):
        for part, period in ((self.main, PERIODS[-1]), (self.tail, TAIL)):
            with self.subTest(period=period):
                saved = part[0].copy()
                for suffix in CELL_SUFFIXES:
                    del part[0][period + suffix]
                with self.assertRaisesRegex(ValueError, "missing"):
                    self.pairs()
                part[0] = saved

    def test_missing_single_field(self):
        for part, period in ((self.main, PERIODS[2]), (self.tail, TAIL), (self.current, TAIL)):
            for suffix in ("", "_mean", "_sd", "_ci_low", "_ci_high", "_n"):
                field = period + suffix
                with self.subTest(field=field):
                    value = part[-1].pop(field)
                    with self.assertRaisesRegex(ValueError, "missing"):
                        self.pairs()
                    part[-1][field] = value

    def test_missing_peak(self):
        for row in self.main:
            del row["peak_period"]
        with self.assertRaisesRegex(ValueError, "peak_period"):
            self.pairs()

    def test_tail_cannot_be_main_peak(self):
        self.main[0]["peak_period"] = TAIL
        with self.assertRaisesRegex(ValueError, "invalid peak"):
            self.pairs()

    def test_duplicate_region_replaces_missing_region(self):
        self.tail[-1] = self.tail[0].copy()
        with self.assertRaisesRegex(ValueError, "duplicates"):
            self.pairs()

    def test_unknown_region(self):
        self.main[0]["region"] = "Elsewhere"
        with self.assertRaisesRegex(ValueError, "unknown"):
            self.pairs()

    def test_unknown_field(self):
        self.main[1]["2090-2099_n"] = 10
        with self.assertRaisesRegex(ValueError, "unknown fields"):
            self.pairs()

    def test_duplicate_json_field(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"duplicate.json"
            path.write_text('[{"region":"A","region":"B"}]')
            with self.assertRaisesRegex(ValueError, "duplicate field"):
                read_reference(path)


class GridCoverage(unittest.TestCase):
    def setUp(self):
        self.periods = PERIODS + [TAIL_LABEL]
        self.overall = [dict(baseline=b, metric=m, period=p)
                        for b,m,p in product(BASELINES, METRICS, self.periods)]
        self.categories = pd.DataFrame(product(BASELINES, CLASS_NAMES, ALL_PERIODS),
                                       columns=["baseline","metric","period"])
        self.monthly = pd.DataFrame(
            [(b,lo,hi,r,m) for b,(lo,hi),r,m in product(
                BASELINES, REGIONAL_PERIODS+[CFG["tail"]], REGION_NAMES, range(1,13))],
            columns=["baseline","start","end","region","month"])

    def overall_check(self):
        check_overall(self.overall, self.periods, "overall.csv")

    def test_complete_keys(self):
        self.assertEqual((len(self.overall),len(self.categories),len(self.monthly)), (24,60,1152))
        self.overall_check()
        check_categories(self.categories)
        check_months(self.monthly)

    def test_overall_duplicate_replacement(self):
        self.overall[-1] = self.overall[0].copy()
        with self.assertRaisesRegex(ValueError, "duplicates=.*missing="):
            self.overall_check()

    def test_category_duplicate_replacement(self):
        self.categories.iloc[-1] = self.categories.iloc[0]
        with self.assertRaisesRegex(ValueError, "duplicates=.*missing="):
            check_categories(self.categories)

    def test_monthly_duplicate_replacement(self):
        self.monthly.iloc[-1] = self.monthly.iloc[0]
        with self.assertRaisesRegex(ValueError, "duplicates=.*missing="):
            check_months(self.monthly)

    def test_missing_combinations(self):
        self.overall.pop()
        with self.assertRaisesRegex(ValueError, "missing"):
            self.overall_check()
        with self.assertRaisesRegex(ValueError, "missing"):
            check_categories(self.categories.iloc[1:])
        with self.assertRaisesRegex(ValueError, "missing"):
            check_months(self.monthly.iloc[1:])

    def test_unknown_metrics(self):
        self.overall[0]["metric"] = "Severe + high"
        self.categories.loc[0,"metric"] = "Hot"
        with self.assertRaisesRegex(ValueError, "unknown"):
            self.overall_check()
        with self.assertRaisesRegex(ValueError, "unknown"):
            check_categories(self.categories)

    def test_unknown_period_or_baseline(self):
        self.overall[0]["period"] = TAIL
        self.categories.loc[0,"baseline"] = "historical"
        self.monthly.loc[0,"end"] = 2000
        with self.assertRaisesRegex(ValueError, "unknown"):
            self.overall_check()
        with self.assertRaisesRegex(ValueError, "unknown"):
            check_categories(self.categories)
        with self.assertRaisesRegex(ValueError, "unknown"):
            check_months(self.monthly)

    def test_invalid_months(self):
        for month in (0,13,-1,1.5):
            with self.subTest(month=month):
                self.monthly.loc[0,"month"] = month
                with self.assertRaisesRegex(ValueError, "Invalid month"):
                    check_months(self.monthly)
