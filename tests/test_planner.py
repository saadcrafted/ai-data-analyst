import json

from helpers import make_analyzer, make_full_df
from planner import (
    build_prompt, clean_meanings, parse_json, run_planned, validate_plan,
)


def full_analyzer():
    df, types = make_full_df()
    return make_analyzer(df, types)


GOOD_PLAN = {
    "column_meanings": {"sales": "revenue per order", "made_up_col": "ignored"},
    "analyses": [
        {"method": "time_trend",
         "args": {"date_col": "date", "num_col": "sales", "agg": "sum"},
         "reason": "Shows growth."},
        {"method": "group_comparison",
         "args": {"cat_col": "city", "num_col": "sales"},
         "reason": "Compare cities."},
        {"method": "numeric_summary", "args": {"col": "qty"}, "reason": "Spread."},
        {"method": "correlations", "args": {}, "reason": "Relationships."},
    ],
}


def fake_llm(plan):
    return lambda prompt: json.dumps(plan)


def test_parse_json_handles_code_fences():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('{"a": 1}') == {"a": 1}


def test_prompt_contains_profile_and_rules():
    analyzer = full_analyzer()
    prompt = build_prompt(analyzer.profile)
    assert "sales" in prompt
    assert "Never invent columns" in prompt


def test_valid_plan_runs_only_requested_analyses():
    analyzer = full_analyzer()
    results = run_planned(analyzer, fake_llm(GOOD_PLAN))

    assert results["plan"]["mode"] == "llm"
    assert results["time_trends"]["sales_over_date"]["status"] == "ok"
    assert results["group_comparisons"]["sales_by_city"]["status"] == "ok"
    assert results["numeric_summaries"]["qty"]["status"] == "ok"
    assert results["correlations"]["status"] == "ok"
    # not requested, so not run
    assert "sales" not in results["numeric_summaries"]
    assert results["category_breakdowns"] == {}


def test_hallucinated_columns_and_methods_are_rejected():
    analyzer = full_analyzer()
    plan = {"analyses": [
        {"method": "numeric_summary", "args": {"col": "revenue"}},          # no such column
        {"method": "delete_everything", "args": {}},                        # not whitelisted
        {"method": "numeric_summary", "args": {"col": "sales", "x": 1}},    # extra arg
        {"method": "group_comparison", "args": {"cat_col": "city"}},        # missing arg
        {"method": "numeric_summary", "args": {"col": "sales"}},            # the one good step
    ]}
    steps, rejected = validate_plan(plan, set(analyzer.df.columns))

    assert len(steps) == 1
    assert len(rejected) == 4


def test_column_meanings_drop_unknown_columns():
    analyzer = full_analyzer()
    meanings = clean_meanings(GOOD_PLAN, set(analyzer.df.columns))
    assert meanings == {"sales": "revenue per order"}


def test_garbage_reply_falls_back_to_run_all():
    analyzer = full_analyzer()
    results = run_planned(analyzer, lambda prompt: "sorry, I can't help with that")

    assert results["plan"]["mode"] == "fallback"
    assert "sales" in results["numeric_summaries"]   # run_all ran everything


def test_llm_exception_falls_back_to_run_all():
    analyzer = full_analyzer()

    def broken(prompt):
        raise ConnectionError("API down")

    results = run_planned(analyzer, broken)
    assert results["plan"]["mode"] == "fallback"
    assert "ConnectionError" in results["plan"]["reason"]
    assert results["time_trends"]["sales_over_date"]["status"] == "ok"


def test_plan_with_no_valid_steps_falls_back():
    analyzer = full_analyzer()
    plan = {"analyses": [{"method": "numeric_summary", "args": {"col": "nope"}}]}
    results = run_planned(analyzer, fake_llm(plan))
    assert results["plan"]["mode"] == "fallback"


def test_planned_output_is_json_safe():
    analyzer = full_analyzer()
    json.dumps(run_planned(analyzer, fake_llm(GOOD_PLAN)))