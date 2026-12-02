import base64
import html
import os

CSS = """
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;max-width:900px;margin:0 auto;padding:24px;color:#1f2937;line-height:1.55;background:#fff}
h1{margin-bottom:4px} h2{margin-top:32px;border-bottom:1px solid #e5e7eb;padding-bottom:6px}
.muted{color:#6b7280;font-size:0.9em}
.card{background:#f9fafb;border:1px solid #e5e7eb;border-radius:8px;padding:14px 18px;margin:12px 0}
.stats{display:flex;gap:12px;flex-wrap:wrap;margin:12px 0}
.stat{flex:1;min-width:140px;background:#f3f4f6;border-radius:8px;padding:12px;text-align:center;font-size:0.9em}
.stat b{display:block;font-size:1.4em}
.badge{display:inline-block;padding:1px 8px;border-radius:10px;font-size:0.8em;color:#fff;margin-right:6px}
.high{background:#dc2626}.medium{background:#d97706}.low{background:#6b7280}
img{max-width:100%;border:1px solid #e5e7eb;border-radius:6px;margin:8px 0}
li{margin:6px 0}
"""


def esc(value):
    return html.escape(str(value))


def stat(value, label):
    shown = "-" if value is None else value
    return f'<div class="stat"><b>{esc(shown)}</b>{esc(label)}</div>'


def collect_charts(charts):
    """Successful charts as [(name, path)], most useful first."""
    items = []
    for group in ("trends", "group_charts", "category_bars", "histograms"):
        for name, result in (charts.get(group) or {}).items():
            if isinstance(result, dict) and result.get("status") == "ok":
                items.append((name, result["path"]))
    heat = charts.get("correlation_heatmap")
    if isinstance(heat, dict) and heat.get("status") == "ok":
        items.append(("correlation", heat["path"]))
    return items


def embed_image(name, path):
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode("ascii")
    return f'<img alt="{esc(name)}" src="data:image/png;base64,{data}">'


def build_html(report, results, charts, summary, title="Dataset"):
    plan = results.get("plan") or {}
    verification = report.get("verification") or {}
    ds = results.get("dataset_summary") or {}
    parts = []

    # header and headline numbers
    parts.append(f'<h1>Data analysis report</h1><p class="muted">{esc(title)}</p>')
    parts.append(
        '<div class="stats">'
        + stat(ds.get("rows"), "rows")
        + stat(ds.get("columns"), "columns")
        + stat(summary.get("duplicates_before"), "duplicate rows in upload")
        + "</div>"
    )

    # summary, insights, caveats
    parts.append(f'<div class="card">{esc(report.get("summary", ""))}</div>')
    parts.append("<h2>Key insights</h2><ul>")
    parts += [f"<li>{esc(text)}</li>" for text in report.get("insights", [])]
    parts.append("</ul>")

    if report.get("caveats"):
        parts.append("<h2>Caveats</h2><ul>")
        parts += [f"<li>{esc(text)}</li>" for text in report["caveats"]]
        parts.append("</ul>")

    # charts
    chart_items = collect_charts(charts)
    if chart_items:
        parts.append("<h2>Charts</h2>")
        parts += [embed_image(name, path) for name, path in chart_items]

    # data health
    parts.append("<h2>Data health</h2>")
    quality = results.get("data_quality") or {}
    issues = quality.get("issues", []) if quality.get("status") == "ok" else []
    if issues:
        parts.append("<ul>")
        for issue in issues:
            sev = issue.get("severity")
            sev = sev if sev in ("high", "medium", "low") else "low"
            where = issue.get("column") or "dataset"
            parts.append(
                f'<li><span class="badge {sev}">{sev}</span>'
                f'<b>{esc(where)}</b>: {esc(issue.get("issue", ""))}</li>'
            )
        parts.append("</ul>")
    else:
        parts.append("<p>No data quality problems were found after cleaning.</p>")

    # cleaning summary
    parts.append("<h2>What cleaning changed</h2>")
    parts.append(
        '<div class="stats">'
        + stat(f'{summary.get("rows_before")} to {summary.get("rows_after")}', "rows (before to after)")
        + stat(summary.get("rows_removed"), "rows removed")
        + stat(f'{summary.get("missing_before")} to {summary.get("missing_after")}', "missing values (before to after)")
        + "</div>"
        '<p class="muted">Compares the file as uploaded with the data used for the analysis.</p>'
    )

    # how this was made
    parts.append("<h2>How this report was made</h2><ul>")
    if plan.get("mode") == "llm":
        parts.append("<li>An AI planner chose the analyses. It saw only a statistical "
                     "profile of the columns, never the full rows.</li>")
        for step in plan.get("steps", []):
            reason = f': {step["reason"]}' if step.get("reason") else ""
            parts.append(f"<li>{esc(step['method'])}{esc(reason)}</li>")
    else:
        parts.append("<li>All standard analyses were run (the AI planning step was unavailable).</li>")
    parts.append("<li>All numbers were calculated by code, not by the AI.</li>")

    if report.get("mode") == "llm":
        removed = len(verification.get("removed", []))
        parts.append("<li>The wording was written by an AI, and every number in the text "
                     "was checked against the computed results.</li>")
        if verification.get("retried"):
            parts.append("<li>The first draft contained unverified numbers and was rewritten once.</li>")
        if removed:
            parts.append(f"<li>{esc(removed)} statement(s) with unverifiable numbers were removed.</li>")
    else:
        parts.append("<li>The written summary was generated from a fixed template because "
                     "the AI step was unavailable.</li>")
    parts.append("</ul>")

    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>Data analysis report - {esc(title)}</title><style>{CSS}</style></head>"
        f"<body>{''.join(parts)}</body></html>"
    )