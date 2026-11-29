
import pandas as pd

df = pd.read_csv("vtuad_metadata.csv")

print("\nSONAR-X — Split and Path Check")
print("=" * 55)

print("\nDuplicate clip IDs:", df["clip_uid"].duplicated().sum())
print("Duplicate paths:", df["path"].duplicated().sum())

print("\nPath examples:")
print(df["path"].head(10).to_string(index=False))

print("\nPossible split-related columns:")
for column in df.columns:
    if any(word in column.lower() for word in ["split", "train", "test", "valid"]):
        print(column, ":", df[column].head().tolist())

print("\nLabel counts:")
print(df["label"].value_counts().to_string())

print("\nMetadata check complete. No files downloaded.")
