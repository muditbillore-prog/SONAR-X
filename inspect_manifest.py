
import pandas as pd
from pathlib import Path

file_path = Path("manifest_train.csv")

df = pd.read_csv(file_path, nrows=10)

print("\nSONAR-X — Training Manifest Inspection")
print("=" * 50)

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 10 rows:")
print(df.to_string(index=False))

print("\nData types:")
print(df.dtypes.to_string())

print("\nInspection complete. No model trained.")
