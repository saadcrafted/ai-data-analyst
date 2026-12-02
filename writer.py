import json
import re

from planner import call_llm, parse_json

NUMBER_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")


# ---------- 1. number extraction and checking ----------

def numbers_in_text(text):
    """Returns [(as_written, value, decimals)] for every number in a string."""
    found = []
    for match in NUMBER_RE.findall(text):
        clean = match.replace(",", "")
        decimals = len(clean.split(".")[1]) if "." in clean else 0
        found.append((match, float(clean), decimals))
    return found


def collect_numbers(obj):
    """Every number that appears anywhere in the results (absolute values)."""
    numbers = set()

    def walk(x):
        if x is None or isinstance(x, bool):
            return
        if isinstance(x, (int, float)):
            numbers.add(abs(float(x)))
        elif isinstance(x, str):
            for _, value, _ in numbers_in_text(x):
                numbers.add(value)
        elif isinstance(x, dict):
            for key, value in x.items():
                walk(str(key))
                walk(value)
        elif isinstance(x, (list, tuple)):
            for value in x:
                walk(value)

    walk(obj)
    return numbers


def unverified_numbers(text, allowed, ignore_small_ints=True):
    """Numbers written in the text that do not match any real result."""
    bad = []
    for written, value, decimals in numbers_in_text(text):
        if ignore_small_ints and decimals == 0 and value <= 10:
            continue
        if not any(abs(round(a, decimals) - value) < 1e-9 for a in allowed):
            bad.append(written)
    return bad


# ---------- 2. shrinking the results for the LLM ----------

def compact_results(results):
    """Keeps only the facts the writer needs. The checker uses this same set."""
    def ok(r):
        return isinstance(r, dict) and r.get("status") == "ok"

    def strip(r, drop=()):
        return {k: v for k, v in r.items() if k != "status" and k not in drop}

    facts = {
        "dataset_summary": results.get("dataset_summary"),
        "column_meanings": (results.get("plan") or {}).get("column_meanings", {}),
        "numeric_summaries": {
            c: strip(r) for c, r in results.get("numeric_summaries", {}).items() if ok(r)
        },
        "category_breakdowns": {
            c: strip(r) for c, r in results.get("category_breakdowns", {}).items() if ok(r)
        },
        "group_comparisons": {},
        "time_trends": {},
        "correlations": [],
        "data_quality": [],
    }

    for name, r in results.get("group_comparisons", {}).items():
        if ok(r):
            g = strip(r)
            g["groups"] = dict(list(r["groups"].items())[:5])
            facts["group_comparisons"][name] = g

    for name, r in results.get("time_trends", {}).items():
        if ok(r):
            t = strip(r, drop=("series",))
            labels = list(r["series"].keys())
            t["first_period"], t["last_period"] = labels[0], labels[-1]
            facts["time_trends"][name] = t

    corr = results.get("correlations")
    if ok(corr):
        facts["correlations"] = corr["pairs"][:5]

    quality = results.get("data_quality")
    if ok(quality):
        facts["data_quality"] = quality["issues"][:8]

    return facts


# ---------- 3. prompts ----------

def build_writer_prompt(facts):
    return f"""You are writing a short report for a business owner who is not technical.
All numbers below were computed by code and are correct. You only explain them.

Rules:
- Use ONLY numbers that appear in RESULTS. Copy them exactly. You may round to fewer
  decimals, but never change a value. Never write abbreviations like 12k or 1.2M.
- Do NOT calculate anything new: no sums, differences, ratios or averages of your own.
- Do not claim causes. Say what the data shows, not why it happened.
- Use column_meanings to describe columns in plain language.
- Write 3 to 6 insights, most important first, 1 or 2 sentences each.
- Write 1 to 3 caveats about data quality, small samples or limits of the analysis.
- Return JSON only, in exactly this shape:
{{"summary": "one or two sentences", "insights": ["..."], "caveats": ["..."]}}

RESULTS:
{json.dumps(facts, indent=2)}
"""


def build_retry_prompt(original_prompt, report, failures):
    problems = "\n".join(
        f"- In {f['field']}: \"{f['text']}\" -> numbers not in RESULTS: {f['unverified']}"
        for f in failures
    )
    return f"""{original_prompt}

Your previous answer was:
{json.dumps(report, indent=2)}

These statements contain numbers that do NOT appear in RESULTS:
{problems}

Rewrite the complete report. Fix those statements by using only numbers from RESULTS,
or remove them. Return JSON in the same shape."""


# ---------- 4. parsing and verifying the report ----------

def parse_report(text):
    data = parse_json(text)
    if not isinstance(data, dict):
        raise ValueError("Report is not a JSON object.")

    summary = data.get("summary")
    insights = data.get("insights")
    caveats = data.get("caveats", [])

    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("Report has no summary.")
    if not isinstance(insights, list) or not all(isinstance(i, str) for i in insights):
        raise ValueError("Insights must be a list of strings.")
    if not isinstance(caveats, list) or not all(isinstance(c, str) for c in caveats):
        raise ValueError("Caveats must be a list of strings.")

    return {
        "summary": summary.strip(),
        "insights": [i.strip() for i in insights if i.strip()][:8],
        "caveats": [c.strip() for c in caveats if c.strip()][:5],
    }


def find_failures(report, allowed):
    failures = []

    bad = unverified_numbers(report["summary"], allowed)
    if bad:
        failures.append({"field": "summary", "index": 0,
                         "text": report["summary"], "unverified": bad})

    for field in ("insights", "caveats"):
        for i, text in enumerate(report[field]):
            bad = unverified_numbers(text, allowed)
            if bad:
                failures.append({"field": field, "index": i,
                                 "text": text, "unverified": bad})
    return failures


def drop_failures(report, failures, facts):
    bad_positions = {(f["field"], f["index"]) for f in failures}

    cleaned = {
        "summary": report["summary"],
        "insights": [t for i, t in enumerate(report["insights"])
                     if ("insights", i) not in bad_positions],
        "caveats": [t for i, t in enumerate(report["caveats"])
                    if ("caveats", i) not in bad_positions],
    }
    if ("summary", 0) in bad_positions:
        cleaned["summary"] = template_report(facts)["summary"]

    removed = [{"field": f["field"], "text": f["text"], "unverified": f["unverified"]}
               for f in failures]
    return cleaned, removed


# ---------- 5. fallback that needs no LLM ----------

def template_report(facts):
    """Every number here comes straight from the results, so it is verified by design."""
    ds = facts.get("dataset_summary") or {}
    summary = f"The dataset has {ds.get('rows')} rows and {ds.get('columns')} columns."
    insights, caveats = [], []

    for t in facts["time_trends"].values():
        change = "" if t.get("pct_change") is None else f", a change of {t['pct_change']}%"
        insights.append(
            f"{t['numeric_column']} went {t['direction']} per {t['period']} "
            f"from {t['first_value']} to {t['last_value']}{change}."
        )

    for col, b in facts["category_breakdowns"].items():
        top = next(iter(b["top_categories"].items()), None)
        if top:
            insights.append(
                f"In {col}, '{top[0]}' is the most common value with "
                f"{top[1]['count']} rows ({top[1]['percentage']}%)."
            )

    for pair in facts["correlations"][:3]:
        insights.append(
            f"{pair['column_1']} and {pair['column_2']} are related "
            f"(correlation {pair['correlation']})."
        )

    for issue in facts["data_quality"]:
        if issue["severity"] in ("high", "medium"):
            where = issue["column"] or "dataset"
            caveats.append(f"{where}: {issue['issue']}")

    if not insights:
        insights.append("The analyses did not produce enough results for insights.")

    return {"summary": summary, "insights": insights, "caveats": caveats}


# ---------- 6. the whole flow ----------

def write_report(results, llm_fn=call_llm):
    facts = compact_results(results)
    allowed = collect_numbers(facts)

    try:
        prompt = build_writer_prompt(facts)
        report = parse_report(llm_fn(prompt))
        failures = find_failures(report, allowed)

        retried = False
        if failures:
            retried = True
            report = parse_report(llm_fn(build_retry_prompt(prompt, report, failures)))
            failures = find_failures(report, allowed)

        report, removed = drop_failures(report, failures, facts)
        if not report["insights"]:
            raise ValueError("No verified insights left.")
    except Exception as e:
        return {
            "mode": "fallback",
            "reason": f"{type(e).__name__}: {e}",
            **template_report(facts),
            "verification": {"retried": False, "removed": []},
        }

    return {
        "mode": "llm",
        **report,
        "verification": {"retried": retried, "removed": removed},
    }


def to_markdown(report):
    lines = ["# Data analysis report", "", report["summary"], "", "## Key insights", ""]
    lines += [f"- {text}" for text in report["insights"]]
    if report["caveats"]:
        lines += ["", "## Caveats", ""]
        lines += [f"- {text}" for text in report["caveats"]]
    lines += ["", "*Every number in this report was checked against the computed results.*"]
    return "\n".join(lines)


# if __name__ == "__main__":
#     from analyzer import Analyzer
#     from datacleaning import CleanData
#     from dataset import Dataset
#     from planner import run_planned
#     from profiler import Profiler

#     raw_path = input(
#         "(Right click on your Data file and click copy path)\nEnter your file path: "
#     ).strip('"').strip("'")

#     df = Dataset(raw_path).load_dataset()
#     cleaned_df = CleanData(df).clean_data()
#     profile = Profiler(cleaned_df).profile_all()
#     results = run_planned(Analyzer(cleaned_df, profile))

#     report = write_report(results)
#     markdown = to_markdown(report)
#     print(markdown)

#     with open("report.md", "w", encoding="utf-8") as f:
#         f.write(markdown)
#     with open("report.json", "w", encoding="utf-8") as f:
#         json.dump(report, f, indent=2)

#     print(f"\nMode: {report['mode']} | retried: {report['verification']['retried']} "
#           f"| removed: {len(report['verification']['removed'])}")
#     print("Saved report.md and report.json")