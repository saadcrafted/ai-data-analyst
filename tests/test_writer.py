import json

from helpers import make_analyzer, make_full_df
from writer import (
    collect_numbers, compact_results, find_failures,
    template_report, unverified_numbers, write_report,
)


def make_results():
    df, types = make_full_df()
    return make_analyzer(df, types).run_all()


def make_facts():
    return compact_results(make_results())


def good_report(facts):
    t = facts["time_trends"]["sales_over_date"]
    return {
        "summary": f"The data has {facts['dataset_summary']['rows']} rows.",
        "insights": [
            f"Daily sales moved {t['direction']} by {t['pct_change']}% "
            f"from {t['first_value']} to {t['last_value']}.",
            "Cities A and B have the same number of rows.",
        ],
        "caveats": ["Only one date range was available."],
    }


def bad_report(facts):
    report = good_report(facts)
    report["insights"][0] = "Sales rose 77.7% over the period."   # 77.7 is not in the results
    return report


def sequence_llm(*replies):
    """Fake LLM: returns replies in order, repeating the last one. Records prompts."""
    queue, prompts = list(replies), []

    def fn(prompt):
        prompts.append(prompt)
        return queue.pop(0) if len(queue) > 1 else queue[0]

    fn.prompts = prompts
    return fn


# ---------- the number checker ----------

def test_collect_numbers_reads_values_strings_and_uses_absolute():
    allowed = collect_numbers({"pct": -50.0, "label": "2024-Q1", "n": 7, "flag": True})
    assert 50.0 in allowed
    assert 2024.0 in allowed
    assert 7.0 in allowed
    assert collect_numbers({"flag": True}) == set()   # booleans are not numbers


def test_unverified_numbers_flags_only_numbers_not_in_results():
    allowed = collect_numbers({"mean": 22.6, "big": 12143.0, "pct": -50.0})

    assert unverified_numbers("The mean is 22.6.", allowed) == []
    assert unverified_numbers("The mean is about 23.", allowed) == []     # fair rounding
    assert unverified_numbers("The mean is 22.7.", allowed) == ["22.7"]   # wrong digits
    assert unverified_numbers("Total was 12,143.", allowed) == []         # thousand separator
    assert unverified_numbers("It fell 50%.", allowed) == []              # sign is ignored
    assert unverified_numbers("There were 8 groups.", allowed) == []      # small integers ignored
    assert unverified_numbers("There were 11 groups.", allowed) == ["11"]


def test_compact_results_keeps_trend_summary_but_drops_series():
    trend = make_facts()["time_trends"]["sales_over_date"]
    assert "series" not in trend
    assert trend["first_period"] == "2024-01-01"
    assert trend["last_period"] == "2024-02-09"


# ---------- the writer ----------

def test_verified_report_passes_untouched():
    facts = make_facts()
    llm = sequence_llm(json.dumps(good_report(facts)))
    report = write_report(make_results(), llm)

    assert report["mode"] == "llm"
    assert report["verification"] == {"retried": False, "removed": []}
    assert len(report["insights"]) == 2
    assert len(llm.prompts) == 1


def test_wrong_number_is_fixed_on_retry():
    facts = make_facts()
    llm = sequence_llm(json.dumps(bad_report(facts)), json.dumps(good_report(facts)))
    report = write_report(make_results(), llm)

    assert report["mode"] == "llm"
    assert report["verification"]["retried"] is True
    assert report["verification"]["removed"] == []
    assert "77.7" in llm.prompts[1]            # the retry told the LLM what was wrong
    assert all("77.7" not in text for text in report["insights"])


def test_wrong_number_that_persists_is_removed():
    facts = make_facts()
    llm = sequence_llm(json.dumps(bad_report(facts)))   # same bad answer every time
    report = write_report(make_results(), llm)

    assert report["mode"] == "llm"
    assert len(report["insights"]) == 1                 # only the clean insight survives
    assert len(report["verification"]["removed"]) == 1
    assert report["verification"]["removed"][0]["unverified"] == ["77.7"]


def test_summary_with_wrong_number_is_replaced_by_template():
    facts = make_facts()
    report_data = good_report(facts)
    report_data["summary"] = "The data has 999 rows."
    report = write_report(make_results(), sequence_llm(json.dumps(report_data)))

    assert "999" not in report["summary"]
    assert report["summary"] == template_report(facts)["summary"]


def test_garbage_reply_falls_back_to_template():
    report = write_report(make_results(), lambda prompt: "I cannot do that")
    assert report["mode"] == "fallback"
    assert len(report["insights"]) > 0


def test_llm_exception_falls_back_to_template():
    def broken(prompt):
        raise ConnectionError("API down")

    report = write_report(make_results(), broken)
    assert report["mode"] == "fallback"
    assert "ConnectionError" in report["reason"]


def test_wrong_report_structure_falls_back():
    bad_shape = json.dumps({"summary": "ok", "insights": "not a list"})
    report = write_report(make_results(), lambda prompt: bad_shape)
    assert report["mode"] == "fallback"


def test_template_report_contains_only_verified_numbers():
    facts = make_facts()
    allowed = collect_numbers(facts)
    assert find_failures(template_report(facts), allowed) == []


def test_report_is_json_safe():
    facts = make_facts()
    report = write_report(make_results(), sequence_llm(json.dumps(good_report(facts))))
    json.dumps(report)