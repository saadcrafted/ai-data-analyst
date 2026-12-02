import json
import os

from analyzer import Analyzer
from charts import Charts
from datacleaning import CleanData
from dataset import Dataset
from planner import call_llm, run_planned
from profiler import Profiler
from report_html import build_html
from writer import to_markdown, write_report


def cleaning_summary(raw_df, clean_df):
    return {
        "rows_before": int(len(raw_df)),
        "rows_after": int(len(clean_df)),
        "rows_removed": int(len(raw_df) - len(clean_df)),
        "missing_before": int(raw_df.isna().sum().sum()),
        "missing_after": int(clean_df.isna().sum().sum()),
        "duplicates_before": int(raw_df.duplicated().sum()),
    }


def run_pipeline(file_path, output_dir="output", title=None, llm_fn=call_llm):
    os.makedirs(output_dir, exist_ok=True)

    raw_df = Dataset(file_path).load_dataset()
    if raw_df.empty:
        raise ValueError("The file has no data rows.")

    cleaned_df = CleanData(raw_df).clean_data()
    if cleaned_df.empty:
        raise ValueError("No data left after cleaning.")

    profile = Profiler(cleaned_df).profile_all()
    analyzer = Analyzer(cleaned_df, profile)

    results = run_planned(analyzer, llm_fn)
    charts = Charts(cleaned_df, profile, os.path.join(output_dir, "charts")).generate_all(results)
    report = write_report(results, llm_fn)
    summary = cleaning_summary(raw_df, cleaned_df)

    html_text = build_html(
        report, results, charts, summary,
        title=title or os.path.basename(file_path),
    )

    paths = {
        "html": os.path.join(output_dir, "report.html"),
        "markdown": os.path.join(output_dir, "report.md"),
        "report_json": os.path.join(output_dir, "report.json"),
        "results_json": os.path.join(output_dir, "results.json"),
    }
    with open(paths["html"], "w", encoding="utf-8") as f:
        f.write(html_text)
    with open(paths["markdown"], "w", encoding="utf-8") as f:
        f.write(to_markdown(report))
    with open(paths["report_json"], "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(paths["results_json"], "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return {
        "html": html_text,
        "paths": paths,
        "report": report,
        "results": results,
        "plan_mode": results["plan"]["mode"],
        "report_mode": report["mode"],
    }


# if __name__ == "__main__":
#     raw_path = input(
#         "(Right click on your Data file and click copy path)\nEnter your file path: "
#     ).strip('"').strip("'")

#     out = run_pipeline(raw_path)
#     print(f"Plan: {out['plan_mode']} | Report: {out['report_mode']}")
#     print(f"Open {out['paths']['html']} in your browser.")