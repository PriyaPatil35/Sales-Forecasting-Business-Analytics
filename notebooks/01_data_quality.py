import pandas as pd
from pathlib import Path

# ============================================================
# PROJECT PATH
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "raw" / "superstore.csv"


# ============================================================
# DATASET VALIDATION
# ============================================================

print("=" * 60)
print("SALES DATASET VALIDATION")
print("=" * 60)

print("\nDataset path:")
print(DATA_PATH)


# ============================================================
# CHECK WHETHER FILE EXISTS
# ============================================================

if not DATA_PATH.exists():

    print("\nERROR: Dataset file was not found.")

    print("\nExpected location:")
    print(DATA_PATH)

    print("\nPlease make sure your dataset is located at:")
    print(
        r"C:\Users\hp\OneDrive\Desktop\Sales-Forecasting-Business-Analytics\data\raw\superstore.csv"
    )

    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )


print("\nDataset file found successfully!")


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(DATA_PATH, encoding="latin1")

print("\nDataset loaded successfully!")


# ============================================================
# DATASET SHAPE
# ============================================================

print("\n" + "=" * 60)
print("DATASET SHAPE")
print("=" * 60)

print("Rows:", df.shape[0])
print("Columns:", df.shape[1])


# ============================================================
# COLUMN NAMES
# ============================================================

print("\n" + "=" * 60)
print("COLUMN NAMES")
print("=" * 60)

for i, column in enumerate(df.columns, start=1):
    print(f"{i}. {column}")


# ============================================================
# FIRST 5 ROWS
# ============================================================

print("\n" + "=" * 60)
print("FIRST 5 ROWS")
print("=" * 60)

print(df.head())


# ============================================================
# DATA TYPES
# ============================================================

print("\n" + "=" * 60)
print("DATA TYPES")
print("=" * 60)

print(df.dtypes)


# ============================================================
# MISSING VALUES
# ============================================================

print("\n" + "=" * 60)
print("MISSING VALUES")
print("=" * 60)

missing = df.isnull().sum()

missing_values = missing[missing > 0]

if len(missing_values) == 0:
    print("No missing values found.")
else:
    print(missing_values)


# ============================================================
# DUPLICATE ROWS
# ============================================================

print("\n" + "=" * 60)
print("DUPLICATE ROWS")
print("=" * 60)

duplicate_count = df.duplicated().sum()

print("Duplicate rows:", duplicate_count)


# ============================================================
# NUMERICAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("NUMERICAL SUMMARY")
print("=" * 60)

print(df.describe())


# ============================================================
# DATASET INFORMATION
# ============================================================

print("\n" + "=" * 60)
print("DATASET INFORMATION")
print("=" * 60)

df.info()


# ============================================================
# VALIDATION COMPLETED
# ============================================================

print("\n" + "=" * 60)
print("DATASET VALIDATION COMPLETED")
print("=" * 60)