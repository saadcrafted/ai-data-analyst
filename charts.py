import json
import os
import re

import matplotlib
matplotlib.use("Agg")  # draw to files only, no pop-up windows
import matplotlib.pyplot as plt


class Charts:
    def __init__(self, df, profile, output_dir="charts"):
        self.df = df
        self.col_profiles = profile.get("columns", {})
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    # ---------- helpers ----------

    @staticmethod
    def _ok(**data):
        return {"status": "ok", **data}

    @staticmethod
    def _skipped(reason):
        return {"status": "skipped", "reason": reason}

    def _get_col_type(self, col):
        if col not in self.col_profiles:
            return None
        return self.col_profiles[col].get("inferred_type")

    @staticmethod
    def _safe_name(text):
        return re.sub(r"[^a-zA-Z0-9_-]+", "_", str(text)).strip("_")

    def _save(self, fig, name):
        path = os.path.join(self.output_dir, f"{self._safe_name(name)}.png")
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    def _safe(self, func, *args, **kwargs):
        """Runs one chart; if it crashes, records the error instead of stopping."""
        try:
            return func(*args, **kwargs)
        except Exception as e:
            plt.close("all")
            return {"status": "error", "reason": f"{type(e).__name__}: {e}"}

    # ---------- 1. histogram (from raw data) ----------

    def histogram(self, col, bins=20):
        if col not in self.df.columns:
            return self._skipped(f"Column '{col}' not found in dataset.")
        if self._get_col_type(col) != "numeric":
            return self._skipped(f"Column '{col}' is not numeric.")

        data = self.df[col].dropna()
        if len(data) == 0:
            return self._skipped(f"Column '{col}' has no valid values.")

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(data, bins=bins, color="#4C72B0", edgecolor="white")
        ax.axvline(data.median(), color="#C44E52", linestyle="--",
                   label=f"Median: {data.median():,.2f}")
        ax.set_title(f"Distribution of {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Number of rows")
        ax.legend()

        path = self._save(fig, f"hist_{col}")
        return self._ok(chart="histogram", column=col, path=path)

    # ---------- 2. category bar (from category_breakdown result) ----------

    def category_bar(self, breakdown):
        if breakdown.get("status") != "ok":
            return self._skipped("Category breakdown was not successful.")

        col = breakdown["column"]
        cats = breakdown["top_categories"]
        labels = list(cats.keys())
        counts = [v["count"] for v in cats.values()]
        pcts = [v["percentage"] for v in cats.values()]

        fig, ax = plt.subplots(figsize=(8, 5))
        bars = ax.barh(labels, counts, color="#55A868")
        ax.invert_yaxis()  # biggest category on top
        for bar, count, pct in zip(bars, counts, pcts):
            ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2,
                    f" {count} ({pct}%)", va="center")
        ax.set_title(f"Top categories in {col}")
        ax.set_xlabel("Number of rows")
        ax.margins(x=0.2)

        path = self._save(fig, f"categories_{col}")
        return self._ok(chart="category_bar", column=col, path=path)

    # ---------- 3. group chart (from group_comparison result) ----------

    def group_chart(self, comparison):
        if comparison.get("status") != "ok":
            return self._skipped("Group comparison was not successful.")

        cat = comparison["category_column"]
        num = comparison["numeric_column"]
        groups = comparison["groups"]

        # sort by average, highest first, show at most 10 bars
        items = sorted(groups.items(), key=lambda kv: kv[1]["mean"], reverse=True)[:10]
        labels = [k for k, _ in items]
        means = [v["mean"] for _, v in items]

        fig, ax = plt.subplots(figsize=(8, 5))
        bars = ax.barh(labels, means, color="#8172B3")
        ax.invert_yaxis()
        for bar, (_, v) in zip(bars, items):
            ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2,
                    f" {v['mean']:,.2f} (n={v['count']})", va="center")
        ax.set_title(f"Average {num} by {cat}")
        ax.set_xlabel(f"Average {num}")
        ax.margins(x=0.25)

        path = self._save(fig, f"group_{num}_by_{cat}")
        return self._ok(chart="group_chart", category_column=cat,
                        numeric_column=num, path=path)

    # ---------- 4. trend line (from time_trend result) ----------

    def trend_chart(self, trend):
        if trend.get("status") != "ok":
            return self._skipped("Time trend was not successful.")

        num = trend["numeric_column"]
        labels = list(trend["series"].keys())
        values = list(trend["series"].values())

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(range(len(values)), values, marker="o", color="#4C72B0")

        # show at most ~12 x labels so they stay readable
        step = max(1, len(labels) // 12)
        ax.set_xticks(range(0, len(labels), step))
        ax.set_xticklabels(labels[::step], rotation=45, ha="right")

        pct = trend["pct_change"]
        pct_text = "n/a" if pct is None else f"{pct:+.1f}%"
        ax.set_title(f"{trend['aggregation'].capitalize()} of {num} per "
                     f"{trend['period']} ({trend['direction']}, {pct_text})")
        ax.set_ylabel(num)
        ax.grid(alpha=0.3)

        path = self._save(fig, f"trend_{num}_over_{trend['date_column']}")
        return self._ok(chart="trend", numeric_column=num, path=path)

    # ---------- 5. correlation heatmap (from raw data) ----------

    def correlation_heatmap(self, max_cols=12):
        num_cols = [
            c for c, info in self.col_profiles.items()
            if info.get("inferred_type") == "numeric" and c in self.df.columns
        ][:max_cols]
        if len(num_cols) < 2:
            return self._skipped("Fewer than 2 numeric columns.")

        corr = self.df[num_cols].corr()

        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(num_cols)))
        ax.set_yticks(range(len(num_cols)))
        ax.set_xticklabels(num_cols, rotation=45, ha="right")
        ax.set_yticklabels(num_cols)
        for i in range(len(num_cols)):
            for j in range(len(num_cols)):
                value = corr.iloc[i, j]
                if value == value:  # skip NaN
                    ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8)
        fig.colorbar(im, ax=ax)
        ax.set_title("Correlation between numeric columns")

        path = self._save(fig, "correlation_heatmap")
        return self._ok(chart="correlation_heatmap", columns=num_cols, path=path)

    # ---------- draw everything that applies ----------

    def generate_all(self, results, max_charts=5):
        charts = {
            "histograms": {},
            "category_bars": {},
            "group_charts": {},
            "trends": {},
            "correlation_heatmap": None,
        }

        numeric_ok = [
            c for c, r in results.get("numeric_summaries", {}).items()
            if r.get("status") == "ok"
        ]
        for col in numeric_ok[:max_charts]:
            charts["histograms"][col] = self._safe(self.histogram, col)

        for col, r in list(results.get("category_breakdowns", {}).items())[:max_charts]:
            charts["category_bars"][col] = self._safe(self.category_bar, r)

        for name, r in list(results.get("group_comparisons", {}).items())[:max_charts]:
            charts["group_charts"][name] = self._safe(self.group_chart, r)

        for name, r in list(results.get("time_trends", {}).items())[:max_charts]:
            charts["trends"][name] = self._safe(self.trend_chart, r)

        charts["correlation_heatmap"] = self._safe(self.correlation_heatmap)
        return charts


if __name__ == "__main__":
    from analyzer import Analyzer
    from datacleaning import CleanData
    from dataset import Dataset
    from profiler import Profiler

    raw_path = input(
        "(Right click on your Data file and click copy path)\nEnter your file path: "
    ).strip('"').strip("'")

    df = Dataset(raw_path).load_dataset()
    cleaned_df = CleanData(df).clean_data()
    profile = Profiler(cleaned_df).profile_all()
    results = Analyzer(cleaned_df, profile).run_all()

    charts = Charts(cleaned_df, profile).generate_all(results)
    print(json.dumps(charts, indent=2))
    print("\nCharts saved in the 'charts' folder.")