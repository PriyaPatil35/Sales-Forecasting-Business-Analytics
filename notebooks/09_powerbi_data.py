import os
import pandas as pd
import numpy as np


# ============================================================
# SALES FORECASTING & BUSINESS ANALYTICS
# STEP 9 - POWER BI DATA PREPARATION
# ============================================================

print("=" * 75)
print("SALES FORECASTING & BUSINESS ANALYTICS")
print("STEP 9 - POWER BI DATA PREPARATION")
print("=" * 75)


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

INPUT_FILE = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "superstore_cleaned.csv"
)

FORECAST_FILE = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "forecasting",
    "next_12_month_sales_forecast.csv"
)

POWERBI_DIR = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "powerbi"
)

os.makedirs(
    POWERBI_DIR,
    exist_ok=True
)


# ============================================================
# 2. LOAD CLEANED DATA
# ============================================================

print("\n" + "=" * 75)
print("1. LOADING CLEANED DATA")
print("=" * 75)

df = pd.read_csv(
    INPUT_FILE
)

df["Order Date"] = pd.to_datetime(
    df["Order Date"],
    errors="coerce"
)

df["Ship Date"] = pd.to_datetime(
    df["Ship Date"],
    errors="coerce"
)

print(
    f"\nRows    : {len(df):,}"
)

print(
    f"Columns : {len(df.columns)}"
)


# ============================================================
# 3. CREATE ADDITIONAL POWER BI COLUMNS
# ============================================================

print("\n" + "=" * 75)
print("2. CREATING POWER BI FIELDS")
print("=" * 75)

df["Year"] = (
    df["Order Date"].dt.year
)

df["Month Number"] = (
    df["Order Date"].dt.month
)

df["Month Name"] = (
    df["Order Date"].dt.month_name()
)

df["Quarter"] = (
    "Q"
    + df["Order Date"]
    .dt.quarter
    .astype(str)
)

df["Year Month"] = (
    df["Order Date"]
    .dt.to_period("M")
    .astype(str)
)

df["Year Month Date"] = (
    df["Order Date"]
    .dt.to_period("M")
    .dt.to_timestamp()
)

df["Profit Margin"] = np.where(
    df["Sales"] != 0,
    (
        df["Profit"]
        / df["Sales"]
    ) * 100,
    0
)

df["Loss Flag"] = np.where(
    df["Profit"] < 0,
    "Loss",
    "Profit"
)

df["Discount Band"] = pd.cut(
    df["Discount"],
    bins=[
        -0.001,
        0.05,
        0.10,
        0.15,
        0.20,
        0.25
    ],
    labels=[
        "0-5%",
        "6-10%",
        "11-15%",
        "16-20%",
        "21-25%"
    ]
)

print(
    "\nPower BI fields created successfully."
)


# ============================================================
# 4. SALES DETAIL TABLE
# ============================================================

print("\n" + "=" * 75)
print("3. CREATING SALES DETAIL TABLE")
print("=" * 75)

sales_detail_columns = [
    "Row ID",
    "Order ID",
    "Order Date",
    "Ship Date",
    "Order Priority",
    "Order Quantity",
    "Sales",
    "Discount",
    "Ship Mode",
    "Profit",
    "Unit Price",
    "Shipping Cost",
    "Customer Name",
    "Province",
    "Region",
    "Customer Segment",
    "Product Category",
    "Product Sub-Category",
    "Product Name",
    "Product Container",
    "Product Base Margin",
    "Year",
    "Month Number",
    "Month Name",
    "Quarter",
    "Year Month",
    "Year Month Date",
    "Profit Margin",
    "Loss Flag",
    "Discount Band"
]

sales_detail = df[
    sales_detail_columns
].copy()

sales_detail_file = os.path.join(
    POWERBI_DIR,
    "sales_detail.csv"
)

sales_detail.to_csv(
    sales_detail_file,
    index=False
)

print(
    f"\nSaved:"
    f"\n{sales_detail_file}"
)


# ============================================================
# 5. MONTHLY SALES SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("4. CREATING MONTHLY SALES TABLE")
print("=" * 75)

monthly_sales = (
    df.groupby(
        [
            "Year Month Date",
            "Year",
            "Month Number",
            "Month Name",
            "Quarter"
        ]
    )
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum"),
        Quantity=("Order Quantity", "sum"),
        Orders=("Order ID", "nunique"),
        Customers=("Customer Name", "nunique"),
        Shipping_Cost=("Shipping Cost", "sum")
    )
    .reset_index()
)

monthly_sales["Profit Margin"] = np.where(
    monthly_sales["Sales"] != 0,
    (
        monthly_sales["Profit"]
        / monthly_sales["Sales"]
    ) * 100,
    0
)

monthly_sales["Average Order Value"] = np.where(
    monthly_sales["Orders"] != 0,
    monthly_sales["Sales"]
    / monthly_sales["Orders"],
    0
)

monthly_sales = monthly_sales.sort_values(
    "Year Month Date"
)

monthly_sales_file = os.path.join(
    POWERBI_DIR,
    "monthly_sales.csv"
)

monthly_sales.to_csv(
    monthly_sales_file,
    index=False
)

print(
    f"\nSaved:"
    f"\n{monthly_sales_file}"
)


# ============================================================
# 6. CATEGORY SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("5. CREATING CATEGORY SUMMARY")
print("=" * 75)

category_summary = (
    df.groupby(
        "Product Category"
    )
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum"),
        Quantity=("Order Quantity", "sum"),
        Orders=("Order ID", "nunique"),
        Customers=("Customer Name", "nunique")
    )
    .reset_index()
)

category_summary["Profit Margin"] = np.where(
    category_summary["Sales"] != 0,
    (
        category_summary["Profit"]
        / category_summary["Sales"]
    ) * 100,
    0
)

category_file = os.path.join(
    POWERBI_DIR,
    "category_summary.csv"
)

category_summary.to_csv(
    category_file,
    index=False
)

print(
    f"\nSaved:"
    f"\n{category_file}"
)


# ============================================================
# 7. SUBCATEGORY SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("6. CREATING SUBCATEGORY SUMMARY")
print("=" * 75)

subcategory_summary = (
    df.groupby(
        "Product Sub-Category"
    )
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum"),
        Quantity=("Order Quantity", "sum"),
        Orders=("Order ID", "nunique")
    )
    .reset_index()
)

subcategory_summary["Profit Margin"] = np.where(
    subcategory_summary["Sales"] != 0,
    (
        subcategory_summary["Profit"]
        / subcategory_summary["Sales"]
    ) * 100,
    0
)

subcategory_file = os.path.join(
    POWERBI_DIR,
    "subcategory_summary.csv"
)

subcategory_summary.to_csv(
    subcategory_file,
    index=False
)

print(
    f"\nSaved:"
    f"\n{subcategory_file}"
)


# ============================================================
# 8. CUSTOMER SEGMENT SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("7. CREATING CUSTOMER SEGMENT SUMMARY")
print("=" * 75)

segment_summary = (
    df.groupby(
        "Customer Segment"
    )
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum"),
        Quantity=("Order Quantity", "sum"),
        Orders=("Order ID", "nunique"),
        Customers=("Customer Name", "nunique")
    )
    .reset_index()
)

segment_summary["Profit Margin"] = np.where(
    segment_summary["Sales"] != 0,
    (
        segment_summary["Profit"]
        / segment_summary["Sales"]
    ) * 100,
    0
)

segment_file = os.path.join(
    POWERBI_DIR,
    "segment_summary.csv"
)

segment_summary.to_csv(
    segment_file,
    index=False
)

print(
    f"\nSaved:"
    f"\n{segment_file}"
)


# ============================================================
# 9. REGION SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("8. CREATING REGION SUMMARY")
print("=" * 75)

region_summary = (
    df.groupby(
        "Region"
    )
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum"),
        Quantity=("Order Quantity", "sum"),
        Orders=("Order ID", "nunique")
    )
    .reset_index()
)

region_summary["Profit Margin"] = np.where(
    region_summary["Sales"] != 0,
    (
        region_summary["Profit"]
        / region_summary["Sales"]
    ) * 100,
    0
)

region_file = os.path.join(
    POWERBI_DIR,
    "region_summary.csv"
)

region_summary.to_csv(
    region_file,
    index=False
)

print(
    f"\nSaved:"
    f"\n{region_file}"
)


# ============================================================
# 10. SHIPPING MODE SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("9. CREATING SHIPPING MODE SUMMARY")
print("=" * 75)

shipmode_summary = (
    df.groupby(
        "Ship Mode"
    )
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum"),
        Orders=("Order ID", "nunique"),
        Shipping_Cost=("Shipping Cost", "sum"),
        Average_Shipping_Days=("Shipping Days", "mean")
    )
    .reset_index()
)

shipmode_summary["Profit Margin"] = np.where(
    shipmode_summary["Sales"] != 0,
    (
        shipmode_summary["Profit"]
        / shipmode_summary["Sales"]
    ) * 100,
    0
)

shipmode_file = os.path.join(
    POWERBI_DIR,
    "shipmode_summary.csv"
)

shipmode_summary.to_csv(
    shipmode_file,
    index=False
)

print(
    f"\nSaved:"
    f"\n{shipmode_file}"
)


# ============================================================
# 11. PRODUCT SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("10. CREATING PRODUCT SUMMARY")
print("=" * 75)

product_summary = (
    df.groupby(
        [
            "Product Name",
            "Product Category",
            "Product Sub-Category"
        ]
    )
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum"),
        Quantity=("Order Quantity", "sum"),
        Orders=("Order ID", "nunique")
    )
    .reset_index()
)

product_summary["Profit Margin"] = np.where(
    product_summary["Sales"] != 0,
    (
        product_summary["Profit"]
        / product_summary["Sales"]
    ) * 100,
    0
)

product_file = os.path.join(
    POWERBI_DIR,
    "product_summary.csv"
)

product_summary.to_csv(
    product_file,
    index=False
)

print(
    f"\nSaved:"
    f"\n{product_file}"
)


# ============================================================
# 12. FORECAST TABLE
# ============================================================

print("\n" + "=" * 75)
print("11. CREATING FORECAST TABLE")
print("=" * 75)

forecast = pd.read_csv(
    FORECAST_FILE
)

forecast["Month"] = pd.to_datetime(
    forecast["Month"]
)

forecast["Year"] = (
    forecast["Month"].dt.year
)

forecast["Month Number"] = (
    forecast["Month"].dt.month
)

forecast["Month Name"] = (
    forecast["Month"].dt.month_name()
)

forecast["Quarter"] = (
    "Q"
    + forecast["Month"]
    .dt.quarter
    .astype(str)
)

forecast_file = os.path.join(
    POWERBI_DIR,
    "forecast_2013.csv"
)

forecast.to_csv(
    forecast_file,
    index=False
)

print(
    f"\nSaved:"
    f"\n{forecast_file}"
)


# ============================================================
# 13. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("POWER BI DATA PREPARATION COMPLETED")
print("=" * 75)

print(
    "\nFiles created:"
)

files_created = [
    "sales_detail.csv",
    "monthly_sales.csv",
    "category_summary.csv",
    "subcategory_summary.csv",
    "segment_summary.csv",
    "region_summary.csv",
    "shipmode_summary.csv",
    "product_summary.csv",
    "forecast_2013.csv"
]

for filename in files_created:
    print(
        f" - {filename}"
    )

print(
    "\nLocation:"
)

print(
    POWERBI_DIR
)

print(
    "\nNext Stage:"
)

print(
    "POWER BI DASHBOARD CREATION"
)

print(
    "=" * 75
)