import json
import os
import re
from dotenv import load_dotenv
load_dotenv()  # reads .env into the environment

MODEL = "gemini-3.5-flash-lite"  
MAX_STEPS = 15

# the only things the LLM is allowed to ask for
ALLOWED_ARGS = {
    "numeric_summary": {"col"},
    "category_breakdown": {"col"},
    "group_comparison": {"cat_col", "num_col"},
    "time_trend": {"date_col", "num_col", "agg"},
    "correlations": set(),
}
OPTIONAL_ARGS = {"agg"}
COLUMN_ARGS = {"col", "cat_col", "num_col", "date_col"}


# ---------- 1. talking to the LLM ----------

def call_llm(prompt):
    """Sends the prompt to Gemini and returns the raw text. Swapped out in tests."""
    from google import genai  # imported here so tests don't need the package

    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config={"response_mime_type": "application/json", "temperature": 0.2},
    )
    return response.text


def build_prompt(profile):
    return f"""You are a data analyst planning an analysis of an unseen dataset.
You only see a statistical profile of the data, never the raw rows.

Choose the most useful analyses to run. You can ONLY use these methods:
- numeric_summary: args {{"col"}}
- category_breakdown: args {{"col"}}
- group_comparison: args {{"cat_col", "num_col"}}
- time_trend: args {{"date_col", "num_col", "agg"}} where agg is sum, mean, median or count
- correlations: no args

Rules:
- Use only exact column names from the profile. Never invent columns.
- Match types: numeric columns for num_col/col in numeric_summary, categorical columns
  for cat_col, datetime columns for date_col.
- Skip columns whose type is "id" or "text".
- Choose at most {MAX_STEPS} analyses, prioritising what a business owner would care about.
- For each column, guess its real-world meaning in a few words.
- Return JSON only, in exactly this shape:
{{
  "column_meanings": {{"column_name": "short guess of what it means"}},
  "analyses": [
    {{"method": "time_trend",
      "args": {{"date_col": "...", "num_col": "...", "agg": "sum"}},
      "reason": "one short sentence"}}
  ]
}}

PROFILE:
{json.dumps(profile, indent=2)}
"""


def parse_json(text):
    """Parses the LLM reply, tolerating ```json fences around it."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    return json.loads(text)


# ---------- 2. validating the plan ----------

def validate_plan(plan, df_columns):
    """Returns (valid_steps, rejected). Nothing the LLM says is trusted."""
    if not isinstance(plan, dict) or not isinstance(plan.get("analyses"), list):
        return [], [{"step": None, "reason": "Plan has no 'analyses' list."}]

    valid, rejected = [], []
    for step in plan["analyses"][:MAX_STEPS]:
        if not isinstance(step, dict):
            rejected.append({"step": step, "reason": "Step is not an object."})
            continue

        method = step.get("method")
        args = step.get("args", {})

        if method not in ALLOWED_ARGS:
            rejected.append({"step": step, "reason": f"Unknown method '{method}'."})
            continue
        if not isinstance(args, dict):
            rejected.append({"step": step, "reason": "Args must be an object."})
            continue

        extra = set(args) - ALLOWED_ARGS[method]
        if extra:
            rejected.append({"step": step, "reason": f"Unexpected args: {sorted(extra)}."})
            continue

        missing = ALLOWED_ARGS[method] - OPTIONAL_ARGS - set(args)
        if missing:
            rejected.append({"step": step, "reason": f"Missing args: {sorted(missing)}."})
            continue

        unknown_cols = [
            v for k, v in args.items()
            if k in COLUMN_ARGS and v not in df_columns
        ]
        if unknown_cols:
            rejected.append({"step": step, "reason": f"Unknown columns: {unknown_cols}."})
            continue

        valid.append({
            "method": method,
            "args": args,
            "reason": str(step.get("reason", ""))[:200],
        })

    return valid, rejected


def clean_meanings(plan, df_columns):
    meanings = plan.get("column_meanings") if isinstance(plan, dict) else None
    if not isinstance(meanings, dict):
        return {}
    return {
        col: str(text)[:200]
        for col, text in meanings.items()
        if col in df_columns
    }


# ---------- 3. running the approved steps ----------

def execute_plan(analyzer, steps):
    """Runs validated steps. Output has the same shape as Analyzer.run_all()."""
    results = {
        "dataset_summary": analyzer.profile.get("dataset_summary"),
        "numeric_summaries": {},
        "category_breakdowns": {},
        "correlations": None,
        "group_comparisons": {},
        "time_trends": {},
        "data_quality": analyzer._safe(analyzer.data_quality),
    }

    for step in steps:
        method, a = step["method"], step["args"]

        if method == "numeric_summary":
            results["numeric_summaries"][a["col"]] = analyzer._safe(
                analyzer.numeric_summary, a["col"])
        elif method == "category_breakdown":
            results["category_breakdowns"][a["col"]] = analyzer._safe(
                analyzer.category_breakdown, a["col"])
        elif method == "group_comparison":
            key = f"{a['num_col']}_by_{a['cat_col']}"
            results["group_comparisons"][key] = analyzer._safe(
                analyzer.group_comparison, a["cat_col"], a["num_col"])
        elif method == "time_trend":
            key = f"{a['num_col']}_over_{a['date_col']}"
            results["time_trends"][key] = analyzer._safe(
                analyzer.time_trend, a["date_col"], a["num_col"], a.get("agg", "sum"))
        elif method == "correlations":
            results["correlations"] = analyzer._safe(analyzer.correlations)

    return results


# ---------- 4. the whole flow, with fallback ----------

def run_planned(analyzer, llm_fn=call_llm):
    try:
        plan = parse_json(llm_fn(build_prompt(analyzer.profile)))
        columns = set(analyzer.df.columns)
        steps, rejected = validate_plan(plan, columns)
        if not steps:
            raise ValueError("No valid steps in the plan.")
    except Exception as e:
        results = analyzer.run_all()
        results["plan"] = {
            "mode": "fallback",
            "reason": f"{type(e).__name__}: {e}",
            "rejected": [],
        }
        return results

    results = execute_plan(analyzer, steps)
    results["plan"] = {
        "mode": "llm",
        "column_meanings": clean_meanings(plan, columns),
        "steps": steps,
        "rejected": rejected,
    }
    return results


# if __name__ == "__main__":
#     from analyzer import Analyzer
#     from datacleaning import CleanData
#     from dataset import Dataset
#     from profiler import Profiler

#     raw_path = input(
#         "(Right click on your Data file and click copy path)\nEnter your file path: "
#     ).strip('"').strip("'")

#     df = Dataset(raw_path).load_dataset()
#     cleaned_df = CleanData(df).clean_data()
#     profile = Profiler(cleaned_df).profile_all()
#     analyzer = Analyzer(cleaned_df, profile)

#     results = run_planned(analyzer)

#     output = json.dumps(results, indent=2)
#     print(output)
#     with open("planned_output.json", "w", encoding="utf-8") as f:
#         f.write(output)
#     print(f"\nMode: {results['plan']['mode']}. Saved to planned_output.json")