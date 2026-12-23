#python
import pandas as pd
from pathlib import Path


# ============================================================
# SALES FORECASTING & BUSINESS ANALYTICS
# DATA QUALITY + CLEANING
# ============================================================

print("=" * 70)
print("SALES DATA QUALITY & CLEANING")
print("=" * 70)


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "superstore.csv"
)

PROCESSED_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
)

PROCESSED_DATA_PATH = (
    PROCESSED_DIR
    / "superstore_cleaned.csv"
)


# Create processed directory if it doesn't exist
PROCESSED_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. CHECK DATASET
# ============================================================

print("\n" + "=" * 70)
print("1. DATASET CHECK")
print("=" * 70)

print("\nDataset path:")
print(RAW_DATA_PATH)

if not RAW_DATA_PATH.exists():

    print("\nERROR: Dataset not found!")
    print("\nExpected location:")
    print(RAW_DATA_PATH)

    raise FileNotFoundError(
        f"Dataset not found: {RAW_DATA_PATH}"
    )

print("\nDataset file found successfully!")


# ============================================================
# 3. LOAD DATASET
# ============================================================

print("\n" + "=" * 70)
print("2. LOADING DATASET")
print("=" * 70)

try:

    df = pd.read_csv(
        RAW_DATA_PATH
    )

except UnicodeDecodeError:

    print(
        "\nUTF-8 encoding failed."
    )

    print(
        "Trying Latin-1 encoding..."
    )

    df = pd.read_csv(
        RAW_DATA_PATH,
        encoding="latin1"
    )

print("\nDataset loaded successfully!")

print(
    f"Original rows    : {df.shape[0]}"
)

print(
    f"Original columns : {df.shape[1]}"
)


# ============================================================
# 4. DISPLAY ORIGINAL COLUMNS
# ============================================================

print("\n" + "=" * 70)
print("3. ORIGINAL COLUMNS")
print("=" * 70)

for number, column in enumerate(
    df.columns,
    start=1
):

    print(
        f"{number:2}. {column}"
    )


# ============================================================
# 5. REMOVE EXACT DUPLICATE ROWS
# ============================================================

print("\n" + "=" * 70)
print("4. DUPLICATE CHECK")
print("=" * 70)

duplicate_rows = df.duplicated().sum()

print(
    f"\nDuplicate rows found: "
    f"{duplicate_rows}"
)

if duplicate_rows > 0:

    df = df.drop_duplicates()

    print(
        f"Removed {duplicate_rows} duplicate rows."
    )

else:

    print(
        "No duplicate rows found."
    )


# ============================================================
# 6. CHECK DUPLICATE ORDER IDs
# ============================================================

print("\n" + "=" * 70)
print("5. ORDER ID CHECK")
print("=" * 70)

if "Order ID" in df.columns:

    duplicate_order_ids = (
        df["Order ID"].duplicated().sum()
    )

    print(
        f"\nDuplicate Order IDs: "
        f"{duplicate_order_ids}"
    )

    print(
        "\nNote:"
    )

    print(
        "Multiple rows can belong to the same Order ID "
        "because one order may contain multiple products."
    )


# ============================================================
# 7. DATE CONVERSION
# ============================================================

print("\n" + "=" * 70)
print("6. DATE CONVERSION")
print("=" * 70)

date_columns = [
    "Order Date",
    "Ship Date"
]

for column in date_columns:

    if column in df.columns:

        # IMPORTANT:
        # format="mixed" handles different date formats
        # such as:
        # 10/13/2010
        # 10-01-2012
        # 07-10-2011
        # 8/28/2010

        df[column] = pd.to_datetime(
            df[column],
            format="mixed",
            errors="coerce"
        )

        invalid_dates = (
            df[column].isna().sum()
        )

        print(
            f"\n{column}"
        )

        print(
            f"Invalid dates: {invalid_dates}"
        )

        if invalid_dates == 0:

            print(
                f"Minimum date: "
                f"{df[column].min().date()}"
            )

            print(
                f"Maximum date: "
                f"{df[column].max().date()}"
            )


# ============================================================
# 8. MISSING VALUE CHECK BEFORE TREATMENT
# ============================================================

print("\n" + "=" * 70)
print("7. MISSING VALUES BEFORE TREATMENT")
print("=" * 70)

missing_before = df.isnull().sum()

missing_before = missing_before[
    missing_before > 0
]

if missing_before.empty:

    print(
        "\nNo missing values found."
    )

else:

    print(
        "\nMissing values:"
    )

    print(
        missing_before
    )


# ============================================================
# 9. HANDLE PRODUCT BASE MARGIN
# ============================================================

print("\n" + "=" * 70)
print("8. PRODUCT BASE MARGIN")
print("=" * 70)

if "Product Base Margin" in df.columns:

    missing_margin = (
        df["Product Base Margin"]
        .isna()
        .sum()
    )

    print(
        f"\nMissing Product Base Margin: "
        f"{missing_margin}"
    )

    if missing_margin > 0:

        median_margin = (
            df["Product Base Margin"]
            .median()
        )

        df["Product Base Margin"] = (
            df["Product Base Margin"]
            .fillna(median_margin)
        )

        print(
            f"Median used for missing values: "
            f"{median_margin:.4f}"
        )

        print(
            "Missing Product Base Margin values "
            "filled successfully."
        )

    else:

        print(
            "No missing Product Base Margin values."
        )


# ============================================================
# 10. NUMERIC COLUMN CONVERSION
# ============================================================

print("\n" + "=" * 70)
print("9. NUMERIC COLUMN VALIDATION")
print("=" * 70)

numeric_columns = [
    "Row ID",
    "Order ID",
    "Order Quantity",
    "Sales",
    "Discount",
    "Profit",
    "Unit Price",
    "Shipping Cost",
    "Product Base Margin"
]

for column in numeric_columns:

    if column in df.columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        invalid_values = (
            df[column]
            .isna()
            .sum()
        )

        print(
            f"{column:25} "
            f"Invalid values: {invalid_values}"
        )


# ============================================================
# 11. TEXT STANDARDIZATION
# ============================================================

print("\n" + "=" * 70)
print("10. TEXT STANDARDIZATION")
print("=" * 70)

text_columns = [
    "Order Priority",
    "Ship Mode",
    "Customer Name",
    "Province",
    "Region",
    "Customer Segment",
    "Product Category",
    "Product Sub-Category",
    "Product Name",
    "Product Container"
]

for column in text_columns:

    if column in df.columns:

        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
        )

        print(
            f"{column}: cleaned"
        )


# ============================================================
# 12. CREATE DATE FEATURES
# ============================================================

print("\n" + "=" * 70)
print("11. DATE FEATURES")
print("=" * 70)

if "Order Date" in df.columns:

    df["Order Year"] = (
        df["Order Date"].dt.year
    )

    df["Order Month"] = (
        df["Order Date"].dt.month
    )

    df["Order Month Name"] = (
        df["Order Date"]
        .dt.month_name()
    )

    df["Order Quarter"] = (
        "Q"
        + df["Order Date"]
        .dt.quarter
        .astype("string")
    )

    df["Order Week"] = (
        df["Order Date"]
        .dt.isocalendar()
        .week
    )

    df["Order Day"] = (
        df["Order Date"].dt.day
    )

    df["Order Day Name"] = (
        df["Order Date"]
        .dt.day_name()
    )

    print(
        "Order date features created successfully."
    )


# ============================================================
# 13. CALCULATE SHIPPING DAYS
# ============================================================

print("\n" + "=" * 70)
print("12. SHIPPING DAYS")
print("=" * 70)

if (
    "Order Date" in df.columns
    and "Ship Date" in df.columns
):

    df["Shipping Days"] = (
        df["Ship Date"]
        - df["Order Date"]
    ).dt.days

    invalid_shipping_days = (
        df["Shipping Days"] < 0
    ).sum()

    print(
        f"Invalid negative shipping days: "
        f"{invalid_shipping_days}"
    )

    print(
        "\nShipping Days statistics:"
    )

    print(
        df["Shipping Days"]
        .describe()
    )


# ============================================================
# 14. CREATE SALES PER UNIT
# ============================================================

print("\n" + "=" * 70)
print("13. SALES FEATURES")
print("=" * 70)

if (
    "Sales" in df.columns
    and "Order Quantity" in df.columns
):

    df["Sales per Unit"] = (
        df["Sales"]
        / df["Order Quantity"]
    )

    print(
        "Sales per Unit created successfully."
    )


# ============================================================
# 15. CREATE PROFIT MARGIN
# ============================================================

if (
    "Profit" in df.columns
    and "Sales" in df.columns
):

    df["Profit Margin"] = (
        df["Profit"]
        / df["Sales"]
    ) * 100

    print(
        "Profit Margin created successfully."
    )


# ============================================================
# 16. INVALID VALUE CHECK
# ============================================================

print("\n" + "=" * 70)
print("14. INVALID VALUE CHECK")
print("=" * 70)


# Order Quantity
if "Order Quantity" in df.columns:

    invalid_quantity = (
        df["Order Quantity"] <= 0
    ).sum()

    print(
        f"\nInvalid Order Quantity: "
        f"{invalid_quantity}"
    )


# Sales
if "Sales" in df.columns:

    invalid_sales = (
        df["Sales"] <= 0
    ).sum()

    print(
        f"Zero/negative Sales: "
        f"{invalid_sales}"
    )


# Discount
if "Discount" in df.columns:

    invalid_discount = (
        (df["Discount"] < 0)
        |
        (df["Discount"] > 1)
    ).sum()

    print(
        f"Invalid Discount values: "
        f"{invalid_discount}"
    )


# Shipping Cost
if "Shipping Cost" in df.columns:

    invalid_shipping_cost = (
        df["Shipping Cost"] < 0
    ).sum()

    print(
        f"Negative Shipping Cost: "
        f"{invalid_shipping_cost}"
    )


# ============================================================
# 17. FINAL MISSING VALUE CHECK
# ============================================================

print("\n" + "=" * 70)
print("15. FINAL MISSING VALUE CHECK")
print("=" * 70)

final_missing = df.isnull().sum()

final_missing = final_missing[
    final_missing > 0
]

if final_missing.empty:

    print(
        "\nNo missing values remain."
    )

else:

    print(
        "\nRemaining missing values:"
    )

    print(
        final_missing
    )


# ============================================================
# 18. FINAL DATASET INFORMATION
# ============================================================

print("\n" + "=" * 70)
print("16. FINAL DATASET INFORMATION")
print("=" * 70)

print(
    f"\nFinal rows    : "
    f"{df.shape[0]}"
)

print(
    f"Final columns : "
    f"{df.shape[1]}"
)


# ============================================================
# 19. SAVE CLEANED DATASET
# ============================================================

print("\n" + "=" * 70)
print("17. SAVING CLEANED DATASET")
print("=" * 70)

df.to_csv(
    PROCESSED_DATA_PATH,
    index=False
)

print(
    "\nCleaned dataset saved successfully!"
)

print(
    f"\nSaved to:"
)

print(
    PROCESSED_DATA_PATH
)


# ============================================================
# 20. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("DATA CLEANING COMPLETED")
print("=" * 70)

print(
    f"\nFinal rows    : {df.shape[0]}"
)

print(
    f"Final columns : {df.shape[1]}"
)

print(
    "\nThe cleaned dataset is ready for EDA."
)

print("=" * 70)
