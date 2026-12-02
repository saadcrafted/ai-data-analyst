import pandas as pd 
from pathlib import Path

class Dataset:
    def __init__(self, file_path):
        self.filepath = Path(file_path)
        if not self.filepath.is_file():
            raise FileNotFoundError(f"File not found: {self.filepath}")
        self.extension = self.filepath.suffix.lower()
        self.data = None
    def load_dataset(self):
        if self.extension == ".csv":
            self.data = pd.read_csv(self.filepath)
        elif self.extension in [".xlsx", ".xls"]:
            self.data = pd.read_excel(self.filepath)
        else:
            raise ValueError(f"Unsupported file extension: {self.extension}")
        return self.data