import pandas as pd 
import numpy as np 
from dataset import Dataset

class CleanData():
    def __init__(self, df):
        self.df = df.copy()
        self.log = []
    def clean_data(self, num_strategy="none", ignore_keywords=None):
        if ignore_keywords is None:
            ignore_keywords = ["id", "code", "zip", "postal", "phone", "ssn"]
        self.log = []
        self.df.columns = (
            self.df.columns.str.strip()
            .str.lower()
            .str.replace(" ", "_", regex=False)
        )
        self.log.append("Standardized column names (lowercase, underscores)")
        #remove duplicates
        before_dups = len(self.df)
        self.df = self.df.drop_duplicates()
        dups_removed = before_dups - len(self.df)
        if dups_removed > 0:
            self.log.append(f"Removed {dups_removed} duplicate rows")
        # cleaning text 
        text_cols = self.df.select_dtypes(include=["object", "string"]).columns
        for col in text_cols:
            self.df[col] = self.df[col].str.strip()
        if len(text_cols) > 0:
            self.log.append(f"Stripped extra whitespace from {len(text_cols)} text columns")
        #Dropping NAN
        before_empty = len(self.df)
        self.df = self.df.dropna(how="all")
        empty_removed = before_empty - len(self.df)
        if empty_removed > 0:
            self.log.append(f"Removed {empty_removed} completely empty rows")
        #filling missing numbers with the column median
        num_cols = self.df.select_dtypes(include=[np.number]).columns
        measurement_cols = [
            col for col in num_cols
            if not any(word in ignore_keywords for word in col.split("_"))
        ]
        if num_strategy == "drop":
            before_drop = len(self.df)
            self.df = self.df.dropna(subset=measurement_cols)
            rows_dropped = before_drop - len(self.df)
            if rows_dropped > 0:
                self.log.append(f"Dropped {rows_dropped} rows with missing numeric values")
        elif num_strategy in ["median", "mean"]:
            for col in measurement_cols:
                missing_count = int(self.df[col].isna().sum())
                if missing_count > 0:
                    fill_val = (
                        self.df[col].median()
                        if num_strategy == "median"
                        else self.df[col].mean()
                    )
                    self.df[col] = self.df[col].fillna(fill_val)
                    self.log.append(
                        f"Filled {missing_count} missing values in '{col}' with {num_strategy} ({fill_val:.2f})"
                    )
        #filling missing text with unkown
        for col in text_cols:
            missing_count = int(self.df[col].isna().sum())
            if missing_count > 0:
                self.df[col] = self.df[col].fillna("unknown")
                self.log.append(f"Filled {missing_count} missing values in '{col}' with 'unknown'")

        #Fix data types (example: convert any column with "date" in its name)
        for col in self.df.columns:
            if "date" in col.split("_"):
                self.df[col] = pd.to_datetime(self.df[col], errors="coerce")
                self.log.append(f"Converted '{col}' to datetime format")

        self.df = self.df.reset_index(drop=True)
        return self.df

    def get_report(self):
        return "\n".join(f"- {entry}" for entry in self.log)
