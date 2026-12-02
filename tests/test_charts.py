import os

import pandas as pd

from charts import Charts
from helpers import make_full_df, make_profile
from analyzer import Analyzer


def build(tmp_path, df=None, types=None):
    if df is None:
        df, types = make_full_df()
    profile = make_profile(df, types)
    analyzer = Analyzer(df, profile)
    charts = Charts(df, profile, output_dir=str(tmp_path))
    return df, analyzer, charts


def assert_file_created(result):
    assert result["status"] == "ok"
    assert os.path.exists(result["path"])
    assert os.path.getsize(result["path"]) > 0


def test_histogram_creates_file(tmp_path):
    _, _, charts = build(tmp_path)
    assert_file_created(charts.histogram("sales"))


def test_histogram_rejects_non_numeric(tmp_path):
    _, _, charts = build(tmp_path)
    assert charts.histogram("city")["status"] == "skipped"
    assert charts.histogram("missing_col")["status"] == "skipped"


def test_category_bar_creates_file(tmp_path):
    _, analyzer, charts = build(tmp_path)
    assert_file_created(charts.category_bar(analyzer.category_breakdown("city")))


def test_group_chart_creates_file(tmp_path):
    _, analyzer, charts = build(tmp_path)
    assert_file_created(charts.group_chart(analyzer.group_comparison("city", "sales")))


def test_trend_chart_creates_file(tmp_path):
    _, analyzer, charts = build(tmp_path)
    assert_file_created(charts.trend_chart(analyzer.time_trend("date", "sales")))


def test_chart_methods_skip_when_given_a_failed_result(tmp_path):
    _, _, charts = build(tmp_path)
    failed = {"status": "skipped", "reason": "nope"}
    assert charts.category_bar(failed)["status"] == "skipped"
    assert charts.group_chart(failed)["status"] == "skipped"
    assert charts.trend_chart(failed)["status"] == "skipped"


def test_heatmap_needs_two_numeric_columns(tmp_path):
    df = pd.DataFrame({"x": [1, 2, 3]})
    _, _, charts = build(tmp_path, df, {"x": "numeric"})
    assert charts.correlation_heatmap()["status"] == "skipped"


def test_heatmap_creates_file(tmp_path):
    _, _, charts = build(tmp_path)
    assert_file_created(charts.correlation_heatmap())


def test_generate_all_creates_every_chart_type(tmp_path):
    _, analyzer, charts = build(tmp_path)
    result = charts.generate_all(analyzer.run_all())

    assert_file_created(result["histograms"]["sales"])
    assert_file_created(result["category_bars"]["city"])
    assert_file_created(result["group_charts"]["sales_by_city"])
    assert_file_created(result["trends"]["sales_over_date"])
    assert_file_created(result["correlation_heatmap"])


def test_generate_all_works_on_data_with_nothing_to_chart(tmp_path):
    df = pd.DataFrame({"notes": ["a", "b", "c"]})
    _, analyzer, charts = build(tmp_path, df, {"notes": "text"})
    result = charts.generate_all(analyzer.run_all())

    assert result["histograms"] == {}
    assert result["trends"] == {}
    assert result["correlation_heatmap"]["status"] == "skipped"