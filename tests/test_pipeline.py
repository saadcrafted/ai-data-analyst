import json
import os

import pandas as pd
import pytest

from pipeline import cleaning_summary, run_pipeline
from report_html import build_html

PLAN = {
    "column_meanings": {"sales": "revenue per order"},
    "analyses": [
        {"method": "time_trend",
         "args": {"date_col": "date", "num_col": "sales", "agg": "sum"}, "reason": "Trend."},
        {"method": "group_comparison",
         "args": {"cat_col": "city", "num_col": "sales"}, "reason": "Compare cities."},
        {"method": "numeric_summary", "args": {"col": "sales"}, "reason": "Spread."},
    ],
}

REPORT = {
    "summary": "The data covers sales across several cities.",
    "insights": ["Sales are trending upward over the period.",
                 "One city stands out in average sales."],
    "caveats": ["Results come from a single file."],
}


def fake_llm(prompt):
    if "planning an analysis" in prompt:
        return json.dumps(PLAN)
    return json.dumps(REPORT)


def broken_llm(prompt):
    raise ConnectionError("API down")


def make_csv(tmp_path):
    n = 60
    df = pd.DataFrame({
        "row_id": list(range(1, n + 1)),
        "date": pd.date_range("2024-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
        "city": ["Lahore", "Karachi", "Multan"] * (n // 3),
        "sales": [round(100 + (i % 7) * 13.5 + i * 0.7, 2) for i in range(n)],
        "qty": [i % 5 + 1 for i in range(n)],
    })
    path = tmp_path / "sales.csv"
    df.to_csv(path, index=False)
    return str(path)


def test_pipeline_creates_all_outputs(tmp_path):
    out_dir = tmp_path / "out"
    out = run_pipeline(make_csv(tmp_path), output_dir=str(out_dir), llm_fn=fake_llm)

    assert out["plan_mode"] == "llm"
    assert out["report_mode"] == "llm"
    for path in out["paths"].values():
        assert os.path.getsize(path) > 0
    assert any(name.endswith(".png") for name in os.listdir(out_dir / "charts"))
    assert "Data analysis report" in out["html"]
    assert "data:image/png;base64," in out["html"]
    assert "sales.csv" in out["html"]


def test_pipeline_survives_llm_outage(tmp_path):
    out = run_pipeline(make_csv(tmp_path), output_dir=str(tmp_path / "out"), llm_fn=broken_llm)

    assert out["plan_mode"] == "fallback"
    assert out["report_mode"] == "fallback"
    assert "fixed template" in out["html"]
    assert len(out["report"]["insights"]) > 0


def test_pipeline_rejects_unsupported_file(tmp_path):
    bad = tmp_path / "notes.txt"
    bad.write_text("hello")
    with pytest.raises(ValueError):
        run_pipeline(str(bad), output_dir=str(tmp_path / "out"), llm_fn=fake_llm)


def test_pipeline_rejects_empty_file(tmp_path):
    empty = tmp_path / "empty.csv"
    empty.write_text("a,b\n")
    with pytest.raises(ValueError):
        run_pipeline(str(empty), output_dir=str(tmp_path / "out"), llm_fn=fake_llm)


def test_cleaning_summary_counts_changes():
    raw = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", None]})
    summary = cleaning_summary(raw, raw.drop_duplicates())

    assert summary["rows_before"] == 3
    assert summary["rows_after"] == 2
    assert summary["rows_removed"] == 1
    assert summary["duplicates_before"] == 1
    assert summary["missing_before"] == 1


def test_html_escapes_untrusted_text():
    report = {
        "mode": "fallback", "summary": "s",
        "insights": ["<script>alert(1)</script>"], "caveats": [],
        "verification": {"retried": False, "removed": []},
    }
    results = {
        "dataset_summary": {"rows": 1, "columns": 1},
        "data_quality": {"status": "ok", "issues": []},
        "plan": {"mode": "fallback"},
    }
    summary = {"rows_before": 1, "rows_after": 1, "rows_removed": 0,
               "missing_before": 0, "missing_after": 0, "duplicates_before": 0}
    page = build_html(report, results, {}, summary, title="<b>x</b>")

    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;" in page
    assert "<b>x</b>" not in page