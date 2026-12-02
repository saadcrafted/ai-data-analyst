import json

import pandas as pd
import pytest

from helpers import (
    TREND_TYPES, find_errors, make_analyzer, make_full_df, monthly_df,
)


# ---------- numeric_summary ----------

def test_numeric_summary_finds_the_outlier():
    # sorted: Q1 = 12.25, Q3 = 16.75, IQR = 4.5 -> bounds 5.5 and 23.5
    df = pd.DataFrame({"v": [10, 11, 12, 13, 14, 15, 16, 17, 18, 100]})
    result = make_analyzer(df, {"v": "numeric"}).numeric_summary("v")

    assert result["status"] == "ok"
    assert result["min"] == 10.0
    assert result["max"] == 100.0
    assert result["mean"] == pytest.approx(22.6)
    assert result["median"] == pytest.approx(14.5)
    assert result["outliers"]["count"] == 1
    assert result["outliers"]["lower_threshold"] == pytest.approx(5.5)
    assert result["outliers"]["upper_threshold"] == pytest.approx(23.5)


def test_numeric_summary_iqr_zero_does_not_flag_everything():
    df = pd.DataFrame({"v": [0, 0, 0, 0, 0, 0, 0, 0, 5, 7]})
    result = make_analyzer(df, {"v": "numeric"}).numeric_summary("v")

    assert result["status"] == "ok"
    assert result["outliers"]["count"] is None
    assert "IQR is 0" in result["outliers"]["note"]


def test_numeric_summary_rejects_bad_columns():
    df = pd.DataFrame({"city": ["A", "B"], "v": [1, 2]})
    analyzer = make_analyzer(df, {"city": "categorical", "v": "numeric"})

    wrong_type = analyzer.numeric_summary("city")
    assert wrong_type["status"] == "skipped"
    assert "categorical" in wrong_type["reason"]

    missing = analyzer.numeric_summary("does_not_exist")
    assert missing["status"] == "skipped"


# ---------- category_breakdown ----------

def test_category_breakdown_counts_and_percentages():
    df = pd.DataFrame({"city": ["A"] * 5 + ["B"] * 3 + ["C"] * 2})
    result = make_analyzer(df, {"city": "categorical"}).category_breakdown("city", top_n=2)

    assert result["status"] == "ok"
    assert result["total_non_null"] == 10
    assert result["unique_categories"] == 3
    assert list(result["top_categories"].keys()) == ["A", "B"]
    assert result["top_categories"]["A"] == {"count": 5, "percentage": 50.0}
    assert result["top_categories"]["B"] == {"count": 3, "percentage": 30.0}
    assert result["top_3_share_pct"] == 100.0


def test_category_breakdown_rejects_text_columns():
    df = pd.DataFrame({"notes": ["a", "b", "c"]})
    result = make_analyzer(df, {"notes": "text"}).category_breakdown("notes")
    assert result["status"] == "skipped"


# ---------- correlations ----------

def test_correlations_finds_strong_pair_and_ignores_weak_and_id():
    n = 40
    df = pd.DataFrame({
        "row_id": list(range(n)),                 # identical to x, must be ignored
        "x": list(range(n)),
        "y": [2 * i + 1 for i in range(n)],       # perfect correlation with x
        "z": [(-1) ** i for i in range(n)],       # alternating, correlation about -0.04
    })
    types = {"row_id": "id", "x": "numeric", "y": "numeric", "z": "numeric"}
    result = make_analyzer(df, types).correlations(threshold=0.5)

    assert result["status"] == "ok"
    assert len(result["pairs"]) == 1
    pair = result["pairs"][0]
    assert (pair["column_1"], pair["column_2"]) == ("x", "y")
    assert pair["correlation"] == pytest.approx(1.0)
    assert pair["rows_used"] == n
    assert all("row_id" not in (p["column_1"], p["column_2"]) for p in result["pairs"])


def test_correlations_detects_negative_relationship():
    n = 40
    df = pd.DataFrame({"x": list(range(n)), "w": [-i for i in range(n)]})
    result = make_analyzer(df, {"x": "numeric", "w": "numeric"}).correlations()

    assert result["pairs"][0]["correlation"] == pytest.approx(-1.0)


def test_correlations_skips_small_samples():
    df = pd.DataFrame({"x": list(range(10)), "y": [2 * i for i in range(10)]})
    result = make_analyzer(df, {"x": "numeric", "y": "numeric"}).correlations()

    assert result["status"] == "ok"
    assert result["pairs"] == []
    assert result["pairs_skipped_small_sample"] == 1


def test_correlations_needs_two_numeric_columns():
    df = pd.DataFrame({"x": [1, 2, 3]})
    result = make_analyzer(df, {"x": "numeric"}).correlations()
    assert result["status"] == "skipped"


# ---------- group_comparison ----------

def test_group_comparison_matches_hand_calculation():
    # A: 10, 20 -> mean 15, median 15 | B: 30, 40, 50 -> mean 40, median 40
    df = pd.DataFrame({
        "city": ["A", "A", "B", "B", "B"],
        "sales": [10, 20, 30, 40, 50],
    })
    result = make_analyzer(
        df, {"city": "categorical", "sales": "numeric"}
    ).group_comparison("city", "sales")

    assert result["status"] == "ok"
    assert result["total_groups"] == 2
    assert result["groups"]["A"] == {"mean": 15.0, "median": 15.0, "count": 2}
    assert result["groups"]["B"] == {"mean": 40.0, "median": 40.0, "count": 3}


def test_group_comparison_keeps_only_biggest_groups():
    df = pd.DataFrame({
        "city": ["a"] * 5 + ["b"] * 4 + ["c"] * 3 + ["d"] * 2 + ["e"],
        "sales": list(range(15)),
    })
    analyzer = make_analyzer(df, {"city": "categorical", "sales": "numeric"})
    result = analyzer.group_comparison("city", "sales", max_groups=2)

    assert result["total_groups"] == 5
    assert result["groups_shown"] == 2
    assert set(result["groups"].keys()) == {"a", "b"}


# ---------- time_trend ----------

def test_time_trend_doubling_is_up_100_percent():
    df = monthly_df([100, 120, 140, 160, 180, 200])
    result = make_analyzer(df, TREND_TYPES).time_trend("date", "sales")

    assert result["status"] == "ok"
    assert result["period"] == "month"
    assert result["periods_count"] == 6
    assert result["direction"] == "up"
    assert result["pct_change"] == 100.0
    assert result["series"]["2024-01"] == 100.0
    assert result["series"]["2024-06"] == 200.0


def test_time_trend_halving_is_down_50_percent():
    df = monthly_df([200, 180, 160, 140, 120, 100])
    result = make_analyzer(df, TREND_TYPES).time_trend("date", "sales")

    assert result["direction"] == "down"
    assert result["pct_change"] == -50.0


def test_time_trend_small_change_is_flat():
    df = monthly_df([100, 101, 99, 100, 101, 102])
    result = make_analyzer(df, TREND_TYPES).time_trend("date", "sales")

    assert result["direction"] == "flat"
    assert result["pct_change"] == 2.0


def test_time_trend_first_value_zero_does_not_crash():
    df = monthly_df([0, 10, 20, 30, 40, 50])
    result = make_analyzer(df, TREND_TYPES).time_trend("date", "sales")

    assert result["status"] == "ok"
    assert result["pct_change"] is None
    assert result["direction"] == "up"


def test_time_trend_uses_daily_periods_for_short_ranges():
    df = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=10, freq="D"),
        "sales": [1] * 10,
    })
    result = make_analyzer(df, TREND_TYPES).time_trend("date", "sales")

    assert result["period"] == "day"
    assert result["periods_count"] == 10


def test_time_trend_skips_when_not_enough_data():
    too_few_rows = monthly_df([1, 2])
    result = make_analyzer(too_few_rows, TREND_TYPES).time_trend("date", "sales")
    assert result["status"] == "skipped"

    only_two_days = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"]),
        "sales": [1, 2, 3, 4],
    })
    result = make_analyzer(only_two_days, TREND_TYPES).time_trend("date", "sales")
    assert result["status"] == "skipped"
    assert "at least 3" in result["reason"]


def test_time_trend_rejects_bad_input():
    analyzer = make_analyzer(monthly_df([1, 2, 3, 4]), TREND_TYPES)

    assert analyzer.time_trend("sales", "sales")["status"] == "skipped"   # not a date
    assert analyzer.time_trend("date", "date")["status"] == "skipped"     # not numeric
    assert analyzer.time_trend("date", "sales", agg="max")["status"] == "skipped"


# ---------- data_quality ----------

def test_data_quality_flags_missing_constant_and_id_sorted_by_severity():
    df = pd.DataFrame({
        "a": [1, 2, 3, 4] + [None] * 6,   # 60% missing -> high
        "k": [5] * 10,                    # constant -> medium
        "row_id": list(range(10)),        # id -> low
    })
    types = {"a": "numeric", "k": "numeric", "row_id": "id"}
    result = make_analyzer(df, types).data_quality()

    assert result["status"] == "ok"
    assert result["issue_count"] == 3
    assert [i["severity"] for i in result["issues"]] == ["high", "medium", "low"]
    assert [i["column"] for i in result["issues"]] == ["a", "k", "row_id"]


def test_data_quality_flags_duplicate_rows():
    # 3 of 10 rows are repeats -> 30% -> high
    df = pd.DataFrame({"x": [1, 1, 1, 1, 2, 3, 4, 5, 6, 7]})
    result = make_analyzer(df, {"x": "numeric"}).data_quality()

    assert result["issue_count"] == 1
    assert result["issues"][0]["column"] is None
    assert result["issues"][0]["severity"] == "high"


def test_data_quality_clean_data_has_no_issues():
    df = pd.DataFrame({"x": [1, 2, 3, 4, 5]})
    result = make_analyzer(df, {"x": "numeric"}).data_quality()
    assert result["issue_count"] == 0


# ---------- run_all ----------

def test_run_all_covers_every_applicable_analysis():
    df, types = make_full_df()
    result = make_analyzer(df, types).run_all()

    assert find_errors(result) == []
    assert "sales" in result["numeric_summaries"]
    assert "qty" in result["numeric_summaries"]
    assert "row_id" not in result["numeric_summaries"]
    assert "city" in result["category_breakdowns"]
    assert result["correlations"]["status"] == "ok"
    assert result["group_comparisons"]["sales_by_city"]["status"] == "ok"
    assert result["time_trends"]["sales_over_date"]["status"] == "ok"
    assert result["data_quality"]["status"] == "ok"


def test_run_all_output_is_json_safe():
    df, types = make_full_df()
    result = make_analyzer(df, types).run_all()
    json.dumps(result)  # raises TypeError if a numpy type leaked through


def test_run_all_works_without_numeric_or_date_columns():
    df = pd.DataFrame({"city": ["A", "B"] * 5})
    result = make_analyzer(df, {"city": "categorical"}).run_all()

    assert find_errors(result) == []
    assert result["numeric_summaries"] == {}
    assert result["correlations"]["status"] == "skipped"
    assert result["time_trends"] == {}


def test_run_all_survives_a_crashing_method(monkeypatch):
    df, types = make_full_df()
    analyzer = make_analyzer(df, types)

    def boom(col):
        raise ValueError("boom")

    monkeypatch.setattr(analyzer, "numeric_summary", boom)
    result = analyzer.run_all()

    assert result["numeric_summaries"]["sales"]["status"] == "error"
    assert "boom" in result["numeric_summaries"]["sales"]["reason"]
    assert result["category_breakdowns"]["city"]["status"] == "ok"