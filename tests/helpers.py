import pandas as pd

from analyzer import Analyzer


def make_profile(df, types):
    """Builds a profile by hand so tests don't depend on profiler.py."""
    columns = {}
    for col, col_type in types.items():
        s = df[col]
        info = {
            "inferred_type": col_type,
            "missing_count": int(s.isna().sum()),
            "missing_pct": float(round(s.isna().mean() * 100, 2)),
            "unique_count": int(s.nunique()),
        }
        if col_type == "numeric":
            info.update({
                "min": float(s.min()),
                "max": float(s.max()),
                "mean": round(float(s.mean()), 4),
                "median": float(s.median()),
                "std": round(float(s.std()), 4),
            })
        columns[col] = info
    return {
        "dataset_summary": {
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "duplicate_rows": int(df.duplicated().sum()),
        },
        "columns": columns,
    }


def make_analyzer(df, types):
    return Analyzer(df, make_profile(df, types))


def monthly_df(values):
    return pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=len(values), freq="MS"),
        "sales": values,
    })


TREND_TYPES = {"date": "datetime", "sales": "numeric"}


def make_full_df():
    n = 40
    df = pd.DataFrame({
        "row_id": list(range(1, n + 1)),
        "date": pd.date_range("2024-01-01", periods=n, freq="D"),
        "city": ["A", "B"] * (n // 2),
        "sales": list(range(100, 100 + n)),
        "qty": [i % 5 + 1 for i in range(n)],
    })
    types = {
        "row_id": "id",
        "date": "datetime",
        "city": "categorical",
        "sales": "numeric",
        "qty": "numeric",
    }
    return df, types


def find_errors(obj, path=""):
    errors = []
    if isinstance(obj, dict):
        if obj.get("status") == "error":
            errors.append(path)
        for key, value in obj.items():
            errors += find_errors(value, f"{path}/{key}")
    return errors