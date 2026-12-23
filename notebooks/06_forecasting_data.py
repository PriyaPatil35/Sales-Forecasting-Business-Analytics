import os
import pandas as pd
import numpy as np


# ============================================================
# SALES FORECASTING & BUSINESS ANALYTICS
# STEP 6 - FORECASTING DATA PREPARATION
# ============================================================

print("=" * 75)
print("SALES FORECASTING & BUSINESS ANALYTICS - FORECASTING DATA")
print("=" * 75)


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_FILE = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "superstore_cleaned.csv"
)

FORECAST_DIR = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "forecasting"
)

os.makedirs(FORECAST_DIR, exist_ok=True)


# ============================================================
# 2. LOAD DATA
# ============================================================

print("\n" + "=" * 75)
print("1. LOADING CLEANED DATA")
print("=" * 75)

df = pd.read_csv(INPUT_FILE)

print("\nDataset loaded successfully.")
print(f"Rows    : {len(df):,}")
print(f"Columns : {len(df.columns)}")


# ============================================================
# 3. CONVERT ORDER DATE
# ============================================================

print("\n" + "=" * 75)
print("2. PREPARING DATE COLUMN")
print("=" * 75)

df["Order Date"] = pd.to_datetime(
    df["Order Date"],
    errors="coerce"
)

invalid_dates = df["Order Date"].isna().sum()

print(f"\nInvalid Order Dates: {invalid_dates}")

if invalid_dates > 0:
    print("Removing rows with invalid dates...")
    df = df.dropna(subset=["Order Date"])

print("Order Date prepared successfully.")


# ============================================================
# 4. CREATE MONTH COLUMN
# ============================================================

df["Month"] = df["Order Date"].dt.to_period("M")

print(f"Date range: {df['Order Date'].min().date()} "
      f"to {df['Order Date'].max().date()}")


# ============================================================
# 5. MONTHLY SALES AGGREGATION
# ============================================================

print("\n" + "=" * 75)
print("3. CREATING MONTHLY FORECASTING DATASET")
print("=" * 75)

monthly_sales = (
    df.groupby("Month")
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum"),
        Quantity=("Order Quantity", "sum"),
        Orders=("Order ID", "nunique"),
        Customers=("Customer Name", "nunique")
    )
    .reset_index()
)

monthly_sales["Month"] = monthly_sales["Month"].dt.to_timestamp()

monthly_sales = monthly_sales.sort_values("Month").reset_index(drop=True)


# ============================================================
# 6. ADD TIME FEATURES
# ============================================================

monthly_sales["Year"] = monthly_sales["Month"].dt.year
monthly_sales["Month_Number"] = monthly_sales["Month"].dt.month
monthly_sales["Month_Name"] = monthly_sales["Month"].dt.month_name()
monthly_sales["Quarter"] = monthly_sales["Month"].dt.quarter

monthly_sales["Profit_Margin"] = np.where(
    monthly_sales["Sales"] != 0,
    (monthly_sales["Profit"] / monthly_sales["Sales"]) * 100,
    0
)

monthly_sales["Average_Order_Value"] = np.where(
    monthly_sales["Orders"] != 0,
    monthly_sales["Sales"] / monthly_sales["Orders"],
    0
)


# ============================================================
# 7. CHECK MONTH CONTINUITY
# ============================================================

print("\n" + "=" * 75)
print("4. CHECKING MONTHLY CONTINUITY")
print("=" * 75)

expected_months = pd.date_range(
    start=monthly_sales["Month"].min(),
    end=monthly_sales["Month"].max(),
    freq="MS"
)

actual_months = pd.DatetimeIndex(monthly_sales["Month"])

missing_months = expected_months.difference(actual_months)

print(f"\nExpected months : {len(expected_months)}")
print(f"Actual months   : {len(actual_months)}")
print(f"Missing months  : {len(missing_months)}")

if len(missing_months) > 0:
    print("\nMissing months:")
    for month in missing_months:
        print(f" - {month.strftime('%Y-%m')}")

    print("\nAdding missing months with zero values...")

    complete_months = pd.DataFrame({
        "Month": expected_months
    })

    monthly_sales = complete_months.merge(
        monthly_sales,
        on="Month",
        how="left"
    )

    numeric_columns = [
        "Sales",
        "Profit",
        "Quantity",
        "Orders",
        "Customers"
    ]

    for column in numeric_columns:
        monthly_sales[column] = monthly_sales[column].fillna(0)

    monthly_sales["Year"] = monthly_sales["Month"].dt.year
    monthly_sales["Month_Number"] = monthly_sales["Month"].dt.month
    monthly_sales["Month_Name"] = (
        monthly_sales["Month"].dt.month_name()
    )
    monthly_sales["Quarter"] = monthly_sales["Month"].dt.quarter

    monthly_sales["Profit_Margin"] = np.where(
        monthly_sales["Sales"] != 0,
        (monthly_sales["Profit"] / monthly_sales["Sales"]) * 100,
        0
    )

    monthly_sales["Average_Order_Value"] = np.where(
        monthly_sales["Orders"] != 0,
        monthly_sales["Sales"] / monthly_sales["Orders"],
        0
    )

else:
    print("\nNo missing months found.")


# ============================================================
# 8. DISPLAY MONTHLY DATA
# ============================================================

print("\n" + "=" * 75)
print("5. MONTHLY DATASET PREVIEW")
print("=" * 75)

print("\nFirst 10 months:")
print(
    monthly_sales[
        [
            "Month",
            "Sales",
            "Profit",
            "Quantity",
            "Orders",
            "Customers"
        ]
    ].head(10).to_string(index=False)
)

print("\nLast 10 months:")
print(
    monthly_sales[
        [
            "Month",
            "Sales",
            "Profit",
            "Quantity",
            "Orders",
            "Customers"
        ]
    ].tail(10).to_string(index=False)
)


# ============================================================
# 9. DATASET SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("6. FORECASTING DATASET SUMMARY")
print("=" * 75)

print(f"\nNumber of months : {len(monthly_sales)}")

print(
    f"Date range       : "
    f"{monthly_sales['Month'].min().strftime('%Y-%m')} "
    f"to "
    f"{monthly_sales['Month'].max().strftime('%Y-%m')}"
)

print(
    f"Total Sales      : "
    f"${monthly_sales['Sales'].sum():,.2f}"
)

print(
    f"Total Profit     : "
    f"${monthly_sales['Profit'].sum():,.2f}"
)

print(
    f"Average Monthly Sales : "
    f"${monthly_sales['Sales'].mean():,.2f}"
)

print(
    f"Minimum Monthly Sales : "
    f"${monthly_sales['Sales'].min():,.2f}"
)

print(
    f"Maximum Monthly Sales : "
    f"${monthly_sales['Sales'].max():,.2f}"
)


# ============================================================
# 10. TRAIN / TEST SPLIT
# ============================================================

print("\n" + "=" * 75)
print("7. CREATING TRAIN / TEST DATA")
print("=" * 75)

# Use the final 12 months as test data.
test_months = 12

if len(monthly_sales) <= test_months:
    raise ValueError(
        "Not enough monthly observations to create "
        "a 12-month test set."
    )

train_data = monthly_sales.iloc[:-test_months].copy()
test_data = monthly_sales.iloc[-test_months:].copy()

print(f"\nTotal months : {len(monthly_sales)}")
print(f"Training months : {len(train_data)}")
print(f"Testing months  : {len(test_data)}")

print(
    f"\nTraining period: "
    f"{train_data['Month'].min().strftime('%Y-%m')} "
    f"to "
    f"{train_data['Month'].max().strftime('%Y-%m')}"
)

print(
    f"Testing period : "
    f"{test_data['Month'].min().strftime('%Y-%m')} "
    f"to "
    f"{test_data['Month'].max().strftime('%Y-%m')}"
)


# ============================================================
# 11. SAVE FORECASTING DATASET
# ============================================================

print("\n" + "=" * 75)
print("8. SAVING FORECASTING DATA")
print("=" * 75)

monthly_file = os.path.join(
    FORECAST_DIR,
    "monthly_sales_forecasting.csv"
)

train_file = os.path.join(
    FORECAST_DIR,
    "train_data.csv"
)

test_file = os.path.join(
    FORECAST_DIR,
    "test_data.csv"
)

monthly_sales.to_csv(
    monthly_file,
    index=False
)

train_data.to_csv(
    train_file,
    index=False
)

test_data.to_csv(
    test_file,
    index=False
)

print(f"\nSaved monthly dataset:")
print(monthly_file)

print("\nSaved training dataset:")
print(train_file)

print("\nSaved testing dataset:")
print(test_file)


# ============================================================
# 12. FINAL VALIDATION
# ============================================================

print("\n" + "=" * 75)
print("9. FINAL VALIDATION")
print("=" * 75)

print(
    f"\nMonthly dataset rows : "
    f"{len(monthly_sales)}"
)

print(
    f"Training rows        : "
    f"{len(train_data)}"
)

print(
    f"Testing rows         : "
    f"{len(test_data)}"
)

print(
    f"Missing values       : "
    f"{monthly_sales.isna().sum().sum()}"
)

print(
    f"Duplicate rows       : "
    f"{monthly_sales.duplicated().sum()}"
)


# ============================================================
# 13. FINAL MESSAGE
# ============================================================

print("\n" + "=" * 75)
print("FORECASTING DATA PREPARATION COMPLETED")
print("=" * 75)

print("""
Created files:

1. monthly_sales_forecasting.csv
2. train_data.csv
3. test_data.csv

Location:
data/processed/forecasting/

Next Stage:
SALES FORECASTING MODEL DEVELOPMENT
""")

print("=" * 75)