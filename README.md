# AI Data Analyst

Upload any CSV or Excel file, whatever its columns, and get a clear analysis report with
insights, charts and a data-health check.

**Key idea:** code does all the calculations, the AI only explains them, and a checker
verifies every number in the text against the computed results.

![Report preview](report-preview.png)
▶️ [Watch the 90-second demo]https://youtu.be/HboddbeNgh0?si=4SVCtUL97q6R7UpU

## What it does
- Loads and cleans CSV and Excel files, then profiles each column by its data, not its name
- An AI planner chooses which analyses to run, and its plan is validated before it is used
- Runs the analyses in code: summaries, outliers, correlations, group comparisons, trends
- Writes plain-English insights, then checks every number in them against the real results
- Exports a self-contained HTML report that can be emailed
- Keeps working if the AI is unavailable (standard analysis plus a template summary)

## How it works
file, then load, clean, profile, plan (AI, validated), analyze (code), charts,
write insights (AI, number-checked), HTML report

The AI sees only a statistical profile of the columns, never the full rows.

## Run it
    pip install -r requirements.txt
    # create a .env file containing: GEMINI_API_KEY=your-key
    streamlit run app.py

A small example file is in `sample_data/`.

## Tests
    python -m pytest -v

62 tests, all running without an API key (the AI is replaced by a fake in the tests).

## Known limitations
- Single-table files only (no multi-sheet Excel yet)
- The number checker verifies figures, not meaning, so it can miss a wrong claim
  that uses correct numbers
- Large files will be slow
- Column type detection is rule-based and can mislabel unusual columns

## Built with
Python, pandas, matplotlib, Streamlit, Gemini API

## Share Your Experience

If you tried this project, I'd love to hear how it went.

Post about it on Instagram, Facebook, X or any platform you like, and tag **@saadcrafted** so I can find it. With your permission, I'll share your post.

Your feedback shows me how the tool works on real data, what is useful and what needs fixing, and it helps me make the next version better.

Thank you for trying it.

---

Developed by SaadCrafted · © 2026 Saad
