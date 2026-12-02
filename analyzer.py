import pandas as pd
import json


class Analyzer:
    MIN_CORR_ROWS = 30  # minimum overlapping rows needed to trust a correlation

    def __init__(self, df, profile):
        self.df = df
        self.profile = profile
        self.col_profiles = profile.get("columns", {})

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

    def _check_column(self, col, allowed_types):
        """Returns a 'skipped' result if the column can't be used, otherwise None."""
        if col not in self.df.columns:
            return self._skipped(f"Column '{col}' not found in dataset.")
        col_type = self._get_col_type(col)
        if col_type not in allowed_types:
            expected = " or ".join(allowed_types)
            return self._skipped(
                f"Column '{col}' is '{col_type}', expected {expected}."
            )
        return None

    # ---------- 1. numeric stats plus IQR outliers ----------

    def numeric_summary(self, col):
        problem = self._check_column(col, ["numeric"])
        if problem:
            return problem

        series = self.df[col].dropna()
        if len(series) == 0:
            return self._skipped(f"Column '{col}' has no valid numeric values.")

        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        stats = self.col_profiles[col]

        if iqr == 0:
            # Most values are identical, so the IQR rule would flag everything else
            outliers = {
                "count": None,
                "lower_threshold": None,
                "upper_threshold": None,
                "note": "IQR is 0, outlier rule not reliable for this column.",
            }
        else:
            lower_bound = q1 - (1.5 * iqr)
            upper_bound = q3 + (1.5 * iqr)
            outlier_values = series[(series < lower_bound) | (series > upper_bound)]
            outliers = {
                "count": int(len(outlier_values)),
                "lower_threshold": round(lower_bound, 4),
                "upper_threshold": round(upper_bound, 4),
            }

        return self._ok(
            column=col,
            min=stats.get("min"),
            max=stats.get("max"),
            mean=stats.get("mean"),
            median=stats.get("median"),
            std=stats.get("std"),
            outliers=outliers,
        )

    # ---------- 2. category counts, percentages, top 3 share ----------

    def category_breakdown(self, col, top_n=5):
        problem = self._check_column(col, ["categorical"])
        if problem:
            return problem

        series = self.df[col].dropna()
        total = len(series)
        if total == 0:
            return self._skipped(f"Column '{col}' has no valid values.")

        counts = series.value_counts()
        top_counts = counts.head(top_n)

        breakdown = {}
        for key, count in top_counts.items():
            breakdown[str(key)] = {
                "count": int(count),
                "percentage": float(round((count / total) * 100, 2)),
            }

        top_3_count = int(counts.head(3).sum())
        top_3_pct = round((top_3_count / total) * 100, 2)

        return self._ok(
            column=col,
            total_non_null=int(total),
            unique_categories=int(len(counts)),
            top_categories=breakdown,
            top_3_share_pct=float(top_3_pct),
        )

    # ---------- 3. strong correlations between numeric columns ----------

    def correlations(self, threshold=0.5):
        # profile type "numeric" already excludes id columns
        num_cols = [
            col for col, info in self.col_profiles.items()
            if info.get("inferred_type") == "numeric" and col in self.df.columns
        ]

        if len(num_cols) < 2:
            return self._skipped("Fewer than 2 numeric columns.")

        strong_pairs = []
        skipped_small_sample = 0

        # upper triangle only, so we don't duplicate (a, b) and (b, a)
        for i in range(len(num_cols)):
            for j in range(i + 1, len(num_cols)):
                col_a = num_cols[i]
                col_b = num_cols[j]

                # only rows where both values exist
                pair_df = self.df[[col_a, col_b]].dropna()
                if len(pair_df) < self.MIN_CORR_ROWS:
                    skipped_small_sample += 1
                    continue

                val = pair_df[col_a].corr(pair_df[col_b])
                if pd.notna(val) and abs(val) >= threshold:
                    strong_pairs.append({
                        "column_1": col_a,
                        "column_2": col_b,
                        "correlation": round(float(val), 4),
                        "rows_used": int(len(pair_df)),
                    })

        strong_pairs.sort(key=lambda x: abs(x["correlation"]), reverse=True)

        return self._ok(
            method="pearson",
            threshold=float(threshold),
            min_rows_required=self.MIN_CORR_ROWS,
            pairs_skipped_small_sample=skipped_small_sample,
            pairs=strong_pairs,
        )

    # ---------- 4. compare numeric stats across categories ----------

    def group_comparison(self, cat_col, num_col, max_groups=20):
        problem = self._check_column(cat_col, ["categorical"])
        if problem:
            return problem
        problem = self._check_column(num_col, ["numeric"])
        if problem:
            return problem

        grouped = self.df.groupby(cat_col)[num_col].agg(["mean", "median", "count"])
        grouped = grouped[grouped["count"] > 0]
        if grouped.empty:
            return self._skipped("No groups with valid values.")

        total_groups = int(len(grouped))
        # keep only the biggest groups so the output stays readable
        grouped = grouped.sort_values("count", ascending=False).head(max_groups)

        results = {}
        for category, row in grouped.iterrows():
            results[str(category)] = {
                "mean": round(float(row["mean"]), 4),
                "median": round(float(row["median"]), 4),
                "count": int(row["count"]),
            }

        return self._ok(
            category_column=cat_col,
            numeric_column=num_col,
            total_groups=total_groups,
            groups_shown=int(len(results)),
            groups=results,
        )
    # ---------- 5. trend over time ----------

    def time_trend(self, date_col, num_col, agg="sum"):
        problem = self._check_column(date_col, ["datetime"])
        if problem:
            return problem
        problem = self._check_column(num_col, ["numeric"])
        if problem:
            return problem
        if agg not in ("sum", "mean", "median", "count"):
            return self._skipped(f"Unsupported aggregation '{agg}'.")

        data = self.df[[date_col, num_col]].copy()
        if not pd.api.types.is_datetime64_any_dtype(data[date_col]):
            data[date_col] = pd.to_datetime(
                data[date_col], errors="coerce", format="mixed"
            )
        data = data.dropna()
        if len(data) < 3:
            return self._skipped("Not enough valid rows for a trend.")

        # choose the period size from the length of the date range
        span_days = (data[date_col].max() - data[date_col].min()).days
        if span_days < 60:
            rule, period = "D", "day"
        elif span_days < 730:
            rule, period = "MS", "month"
        elif span_days < 3650:
            rule, period = "QS", "quarter"
        else:
            rule, period = "YS", "year"

        series = (
            data.set_index(date_col)[num_col]
            .sort_index()
            .resample(rule)
            .agg(agg)
            .dropna()
        )
        if len(series) < 3:
            return self._skipped(
                f"Only {len(series)} {period} period(s) found, need at least 3."
            )

        def label(ts):
            if period == "day":
                return ts.strftime("%Y-%m-%d")
            if period == "month":
                return ts.strftime("%Y-%m")
            if period == "quarter":
                return f"{ts.year}-Q{ts.quarter}"
            return str(ts.year)

        first = float(series.iloc[0])
        last = float(series.iloc[-1])

        if first == 0:
            pct_change = None
            direction = "up" if last > first else "down" if last < first else "flat"
        else:
            pct_change = round((last - first) / abs(first) * 100, 2)
            if pct_change > 5:
                direction = "up"
            elif pct_change < -5:
                direction = "down"
            else:
                direction = "flat"

        return self._ok(
            date_column=date_col,
            numeric_column=num_col,
            aggregation=agg,
            period=period,
            periods_count=int(len(series)),
            first_value=round(first, 4),
            last_value=round(last, 4),
            pct_change=pct_change,
            direction=direction,
            series={label(ts): round(float(v), 4) for ts, v in series.items()},
        )

    # ---------- 6. data quality report ----------

    def data_quality(self):
        issues = []
        total_rows = len(self.df)

        def add(column, issue, severity):
            issues.append({"column": column, "issue": issue, "severity": severity})

        # dataset-level: duplicate rows
        dup_count = int(self.df.duplicated().sum())
        if dup_count > 0 and total_rows > 0:
            share = dup_count / total_rows * 100
            if share > 20:
                severity = "high"
            elif share > 5:
                severity = "medium"
            else:
                severity = "low"
            add(None, f"{dup_count} duplicate rows ({share:.1f}% of data).", severity)

        # column-level checks
        for col, info in self.col_profiles.items():
            missing_pct = info.get("missing_pct", 0) or 0
            if missing_pct > 50:
                add(col, f"{missing_pct}% of values are missing.", "high")
            elif missing_pct > 20:
                add(col, f"{missing_pct}% of values are missing.", "medium")
            elif missing_pct > 5:
                add(col, f"{missing_pct}% of values are missing.", "low")

            if info.get("unique_count") == 1:
                add(col, "Column has only one unique value (constant).", "medium")

            if info.get("inferred_type") == "id":
                add(col, "Looks like an ID column, excluded from analysis.", "low")

        severity_order = {"high": 0, "medium": 1, "low": 2}
        issues.sort(key=lambda x: severity_order[x["severity"]])

        return self._ok(issue_count=len(issues), issues=issues)

    # ---------- 7. run everything that applies ----------

    def _safe(self, func, *args, **kwargs):
        """Runs one analysis; if it crashes, records the error instead of stopping."""
        try:
            return func(*args, **kwargs)
        except Exception as e:
            return {"status": "error", "reason": f"{type(e).__name__}: {e}"}

    def run_all(self, max_cols=3):
        cols = {
            c: info.get("inferred_type")
            for c, info in self.col_profiles.items()
            if c in self.df.columns
        }
        num_cols = [c for c, t in cols.items() if t == "numeric"]
        cat_cols = [c for c, t in cols.items() if t == "categorical"]
        date_cols = [c for c, t in cols.items() if t == "datetime"]

        results = {
            "dataset_summary": self.profile.get("dataset_summary"),
            "numeric_summaries": {
                c: self._safe(self.numeric_summary, c) for c in num_cols
            },
            "category_breakdowns": {
                c: self._safe(self.category_breakdown, c) for c in cat_cols
            },
            "correlations": self._safe(self.correlations),
            "group_comparisons": {},
            "time_trends": {},
            "data_quality": self._safe(self.data_quality),
        }

        # capped so wide files don't explode into hundreds of results
        for cat in cat_cols[:max_cols]:
            for num in num_cols[:max_cols]:
                results["group_comparisons"][f"{num}_by_{cat}"] = self._safe(
                    self.group_comparison, cat, num
                )

        if date_cols:
            for num in num_cols[:max_cols]:
                results["time_trends"][f"{num}_over_{date_cols[0]}"] = self._safe(
                    self.time_trend, date_cols[0], num
                )

        return results