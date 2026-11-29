
import pandas as pd

FILE = "vtuad_metadata.csv"

df = pd.read_csv(FILE)

print("\nSONAR-X — VTUAD Metadata Inspection")
print("=" * 60)

print(f"Total records: {len(df)}")
print(f"Total columns: {len(df.columns)}")

print("\nColumn names:")
print(df.columns.tolist())

print("\nRecords per label:")
print(df["label"].value_counts(dropna=False).to_string())

print("\nSample rates:")
if "sample_rate" in df.columns:
    print(df["sample_rate"].value_counts(dropna=False).to_string())

print("\nDuration summary:")
if "duration_sec" in df.columns:
    print(df["duration_sec"].describe().round(2).to_string())

print("\nMissing values in important columns:")
for column in ["label", "path", "sample_rate", "duration_sec", "clip_uid"]:
    if column in df.columns:
        print(f"{column}: {df[column].isna().sum()}")

print("\nFirst five rows:")
print(df.head().to_string(index=False))

print("\nNo audio files were downloaded.")
