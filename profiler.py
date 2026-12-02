import pandas as pd
import numpy as np
import json
from dataset import Dataset


class Profiler:
    def __init__(self, df):
        self.df = df

    # dataset summary
    def get_dataset_summary(self):
        return {
            "rows": int(len(self.df)),
            "columns": int(len(self.df.columns)),
            "duplicate_rows": int(self.df.duplicated().sum()),
        }

    # missing and unique counts
    def get_column_health(self, series):
        total = len(series)
        missing_count = int(series.isna().sum())
        missing_pct = round((missing_count / total) * 100, 2) if total > 0 else 0.0
        unique_count = int(series.nunique(dropna=True))

        return {
            "missing_count": missing_count,
            "missing_pct": float(missing_pct),
            "unique_count": unique_count,
        }

    # guess column type from values
    def infer_column_type(self, series):
        if pd.api.types.is_datetime64_any_dtype(series):
            return "datetime"

        non_null = series.dropna()
        if len(non_null) == 0:
            return "text"

        unique_ratio = non_null.nunique() / len(non_null)

        # check text columns for dates
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            parsed = pd.to_datetime(non_null, errors="coerce", format="mixed")
            parse_rate = parsed.notna().sum() / len(non_null)
            if parse_rate > 0.90:
                return "datetime"

        # check numeric vs id
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            is_integer_like = (non_null % 1 == 0).all()
            if is_integer_like and unique_ratio > 0.95 and len(non_null) > 1:
                diffs = non_null.sort_values().diff().dropna()
                is_sequential = (diffs == 1).mean() > 0.80
                if is_sequential or non_null.is_monotonic_increasing:
                    return "id"
            return "numeric"

        # split remaining into categorical or text
        if unique_ratio < 0.50:
            return "categorical"
        return "text"

    # numeric stats
    def get_numeric_stats(self, series):
        clean = series.dropna()
        if len(clean) == 0:
            return {"min": None, "max": None, "mean": None, "median": None, "std": None}

        return {
            "min": float(clean.min()),
            "max": float(clean.max()),
            "mean": round(float(clean.mean()), 4),
            "median": float(clean.median()),
            "std": round(float(clean.std()), 4) if len(clean) > 1 else 0.0,
        }

    # datetime stats
    def get_datetime_stats(self, series):
        parsed = pd.to_datetime(series.dropna(), errors="coerce", format="mixed").dropna()
        if len(parsed) == 0:
            return {"earliest": None, "latest": None}

        return {
            "earliest": str(parsed.min()),
            "latest": str(parsed.max()),
        }

    # categorical stats
    def get_categorical_stats(self, series):
        top_5 = series.dropna().value_counts().head(5)
        return {
            "top_5_values": {str(key): int(val) for key, val in top_5.items()}
        }

    # single column profile
    def profile_column(self, col_name):
        series = self.df[col_name]
        inferred_type = self.infer_column_type(series)

        col_profile = {"inferred_type": inferred_type}
        col_profile.update(self.get_column_health(series))

        if inferred_type == "numeric":
            col_profile.update(self.get_numeric_stats(series))
        elif inferred_type == "datetime":
            col_profile.update(self.get_datetime_stats(series))
        elif inferred_type == "categorical":
            col_profile.update(self.get_categorical_stats(series))

        return col_profile

    # full dataset profile
    def profile_all(self):
        return {
            "dataset_summary": self.get_dataset_summary(),
            "columns": {
                col: self.profile_column(col) for col in self.df.columns
            },
        }
