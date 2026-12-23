#python
import pandas as pd
import numpy as np
from pathlib import Path


# ============================================================
# SALES FORECASTING & BUSINESS ANALYTICS
# EXPLORATORY DATA ANALYSIS
# ============================================================

print("=" * 70)
print("SALES FORECASTING & BUSINESS ANALYTICS - EDA")
print("=" * 70)


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "superstore_cleaned.csv"
)

REPORTS_DIR = (
    PROJECT_ROOT
    / "reports"
)

REPORTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. LOAD CLEANED DATA
# ============================================================

print("\n" + "=" * 70)
print("1. LOADING CLEANED DATA")
print("=" * 70)

if not DATA_PATH.exists():

    raise FileNotFoundError(
        f"Cleaned dataset not found:\n{DATA_PATH}"
    )

df = pd.read_csv(
    DATA_PATH,
    parse_dates=[
        "Order Date",
        "Ship Date"
    ]
)

print(
    "\nCleaned dataset loaded successfully."
)

print(
    f"Rows    : {df.shape[0]}"
)

print(
    f"Columns : {df.shape[1]}"
)


# ============================================================
# 3. BASIC BUSINESS KPIs
# ============================================================

print("\n" + "=" * 70)
print("2. KEY BUSINESS KPIs")
print("=" * 70)

total_sales = df["Sales"].sum()

total_profit = df["Profit"].sum()

total_quantity = df["Order Quantity"].sum()

total_orders = df["Order ID"].nunique()

total_customers = df["Customer Name"].nunique()

average_order_value = (
    total_sales / total_orders
)

overall_profit_margin = (
    total_profit / total_sales
) * 100

average_discount = (
    df["Discount"].mean()
) * 100


print(
    f"\nTotal Sales           : ${total_sales:,.2f}"
)

print(
    f"Total Profit          : ${total_profit:,.2f}"
)

print(
    f"Total Quantity        : {total_quantity:,}"
)

print(
    f"Unique Orders         : {total_orders:,}"
)

print(
    f"Unique Customers      : {total_customers:,}"
)

print(
    f"Average Order Value   : ${average_order_value:,.2f}"
)

print(
    f"Overall Profit Margin : {overall_profit_margin:.2f}%"
)

print(
    f"Average Discount      : {average_discount:.2f}%"
)


# ============================================================
# 4. DATE RANGE
# ============================================================

print("\n" + "=" * 70)
print("3. SALES PERIOD")
print("=" * 70)

minimum_date = df["Order Date"].min()

maximum_date = df["Order Date"].max()

print(
    f"\nFirst Order Date : {minimum_date.date()}"
)

print(
    f"Last Order Date  : {maximum_date.date()}"
)


# ============================================================
# 5. YEARLY SALES ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("4. YEARLY SALES ANALYSIS")
print("=" * 70)

yearly_sales = (
    df.groupby("Order Year")
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum"),
        Quantity=("Order Quantity", "sum"),
        Orders=("Order ID", "nunique")
    )
    .reset_index()
)

yearly_sales["Profit Margin %"] = (
    yearly_sales["Profit"]
    / yearly_sales["Sales"]
) * 100

yearly_sales = yearly_sales.round(2)

print(
    "\n"
    + yearly_sales.to_string(index=False)
)


# ============================================================
# 6. YEAR-OVER-YEAR SALES GROWTH
# ============================================================

print("\n" + "=" * 70)
print("5. YEAR-OVER-YEAR SALES GROWTH")
print("=" * 70)

yearly_sales["Sales Growth %"] = (
    yearly_sales["Sales"]
    .pct_change()
    * 100
)

print(
    "\n"
    + yearly_sales[
        [
            "Order Year",
            "Sales",
            "Sales Growth %"
        ]
    ]
    .round(2)
    .to_string(index=False)
)


# ============================================================
# 7. MONTHLY SALES TREND
# ============================================================

print("\n" + "=" * 70)
print("6. MONTHLY SALES TREND")
print("=" * 70)

monthly_sales = (
    df.groupby(
        [
            "Order Year",
            "Order Month"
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

monthly_sales["Year-Month"] = (
    monthly_sales["Order Year"].astype(str)
    + "-"
    + monthly_sales["Order Month"]
    .astype(str)
    .str.zfill(2)
)

monthly_sales["Profit Margin %"] = (
    monthly_sales["Profit"]
    / monthly_sales["Sales"]
) * 100

print(
    "\n"
    + monthly_sales.tail(20)
    .round(2)
    .to_string(index=False)
)


# ============================================================
# 8. CATEGORY ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("7. PRODUCT CATEGORY ANALYSIS")
print("=" * 70)

category_analysis = (
    df.groupby("Product Category")
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum"),
        Quantity=("Order Quantity", "sum"),
        Orders=("Order ID", "nunique")
    )
    .reset_index()
)

category_analysis["Profit Margin %"] = (
    category_analysis["Profit"]
    / category_analysis["Sales"]
) * 100

category_analysis = (
    category_analysis
    .sort_values(
        "Sales",
        ascending=False
    )
)

print(
    "\n"
    + category_analysis
    .round(2)
    .to_string(index=False)
)


# ============================================================
# 9. SUB-CATEGORY ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("8. PRODUCT SUB-CATEGORY ANALYSIS")
print("=" * 70)

subcategory_analysis = (
    df.groupby("Product Sub-Category")
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum"),
        Quantity=("Order Quantity", "sum"),
        Orders=("Order ID", "nunique")
    )
    .reset_index()
)

subcategory_analysis["Profit Margin %"] = (
    subcategory_analysis["Profit"]
    / subcategory_analysis["Sales"]
) * 100

subcategory_analysis = (
    subcategory_analysis
    .sort_values(
        "Sales",
        ascending=False
    )
)

print(
    "\n"
    + subcategory_analysis
    .round(2)
    .to_string(index=False)
)


# ============================================================
# 10. CUSTOMER SEGMENT ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("9. CUSTOMER SEGMENT ANALYSIS")
print("=" * 70)

segment_analysis = (
    df.groupby("Customer Segment")
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum"),
        Quantity=("Order Quantity", "sum"),
        Orders=("Order ID", "nunique"),
        Customers=("Customer Name", "nunique")
    )
    .reset_index()
)

segment_analysis["Profit Margin %"] = (
    segment_analysis["Profit"]
    / segment_analysis["Sales"]
) * 100

print(
    "\n"
    + segment_analysis
    .round(2)
    .to_string(index=False)
)


# ============================================================
# 11. REGION ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("10. REGION ANALYSIS")
print("=" * 70)

region_analysis = (
    df.groupby("Region")
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum"),
        Quantity=("Order Quantity", "sum"),
        Orders=("Order ID", "nunique"),
        Customers=("Customer Name", "nunique")
    )
    .reset_index()
)

region_analysis["Profit Margin %"] = (
    region_analysis["Profit"]
    / region_analysis["Sales"]
) * 100

print(
    "\n"
    + region_analysis
    .round(2)
    .to_string(index=False)
)


# ============================================================
# 12. SHIP MODE ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("11. SHIP MODE ANALYSIS")
print("=" * 70)

ship_mode_analysis = (
    df.groupby("Ship Mode")
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum"),
        Orders=("Order ID", "nunique"),
        Average_Shipping_Days=("Shipping Days", "mean")
    )
    .reset_index()
)

print(
    "\n"
    + ship_mode_analysis
    .round(2)
    .to_string(index=False)
)


# ============================================================
# 13. ORDER PRIORITY ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("12. ORDER PRIORITY ANALYSIS")
print("=" * 70)

priority_analysis = (
    df.groupby("Order Priority")
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum"),
        Orders=("Order ID", "nunique"),
        Quantity=("Order Quantity", "sum")
    )
    .reset_index()
)

print(
    "\n"
    + priority_analysis
    .round(2)
    .to_string(index=False)
)


# ============================================================
# 14. TOP 10 PRODUCTS BY SALES
# ============================================================

print("\n" + "=" * 70)
print("13. TOP 10 PRODUCTS BY SALES")
print("=" * 70)

top_products_sales = (
    df.groupby("Product Name")
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum"),
        Quantity=("Order Quantity", "sum")
    )
    .reset_index()
    .sort_values(
        "Sales",
        ascending=False
    )
    .head(10)
)

print(
    "\n"
    + top_products_sales
    .round(2)
    .to_string(index=False)
)


# ============================================================
# 15. TOP 10 PRODUCTS BY PROFIT
# ============================================================

print("\n" + "=" * 70)
print("14. TOP 10 PRODUCTS BY PROFIT")
print("=" * 70)

top_products_profit = (
    df.groupby("Product Name")
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum"),
        Quantity=("Order Quantity", "sum")
    )
    .reset_index()
    .sort_values(
        "Profit",
        ascending=False
    )
    .head(10)
)

print(
    "\n"
    + top_products_profit
    .round(2)
    .to_string(index=False)
)


# ============================================================
# 16. LOSS-MAKING PRODUCTS
# ============================================================

print("\n" + "=" * 70)
print("15. TOP 10 LOSS-MAKING PRODUCTS")
print("=" * 70)

loss_products = (
    df.groupby("Product Name")
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum")
    )
    .reset_index()
    .sort_values(
        "Profit",
        ascending=True
    )
    .head(10)
)

print(
    "\n"
    + loss_products
    .round(2)
    .to_string(index=False)
)


# ============================================================
# 17. DISCOUNT ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("16. DISCOUNT ANALYSIS")
print("=" * 70)

discount_analysis = (
    df.groupby("Discount")
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum"),
        Quantity=("Order Quantity", "sum"),
        Orders=("Order ID", "nunique")
    )
    .reset_index()
)

discount_analysis["Profit Margin %"] = (
    discount_analysis["Profit"]
    / discount_analysis["Sales"]
) * 100

print(
    "\n"
    + discount_analysis
    .round(2)
    .to_string(index=False)
)


# ============================================================
# 18. PROVINCE ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("17. PROVINCE ANALYSIS")
print("=" * 70)

province_analysis = (
    df.groupby("Province")
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum"),
        Orders=("Order ID", "nunique")
    )
    .reset_index()
)

top_provinces = (
    province_analysis
    .sort_values(
        "Sales",
        ascending=False
    )
    .head(10)
)

print(
    "\nTop 10 Provinces by Sales:"
)

print(
    top_provinces
    .round(2)
    .to_string(index=False)
)


# ============================================================
# 19. CUSTOMER ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("18. TOP 10 CUSTOMERS BY SALES")
print("=" * 70)

customer_analysis = (
    df.groupby("Customer Name")
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum"),
        Orders=("Order ID", "nunique"),
        Quantity=("Order Quantity", "sum")
    )
    .reset_index()
)

top_customers = (
    customer_analysis
    .sort_values(
        "Sales",
        ascending=False
    )
    .head(10)
)

print(
    "\n"
    + top_customers
    .round(2)
    .to_string(index=False)
)


# ============================================================
# 20. PROFITABILITY ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("19. PROFITABILITY ANALYSIS")
print("=" * 70)

negative_profit_rows = (
    df["Profit"] < 0
).sum()

positive_profit_rows = (
    df["Profit"] > 0
).sum()

zero_profit_rows = (
    df["Profit"] == 0
).sum()

print(
    f"\nLoss-making transactions : "
    f"{negative_profit_rows:,}"
)

print(
    f"Profitable transactions   : "
    f"{positive_profit_rows:,}"
)

print(
    f"Zero-profit transactions  : "
    f"{zero_profit_rows:,}"
)


# ============================================================
# 21. SHIPPING PERFORMANCE
# ============================================================

print("\n" + "=" * 70)
print("20. SHIPPING PERFORMANCE")
print("=" * 70)

shipping_summary = (
    df["Shipping Days"]
    .describe()
)

print(
    "\n"
    + shipping_summary
    .round(2)
    .to_string()
)


# ============================================================
# 22. OUTLIER ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("21. OUTLIER ANALYSIS")
print("=" * 70)


def calculate_outliers(data, column):

    Q1 = data[column].quantile(0.25)

    Q3 = data[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR

    upper_bound = Q3 + 1.5 * IQR

    outliers = data[
        (data[column] < lower_bound)
        |
        (data[column] > upper_bound)
    ]

    return {
        "Q1": Q1,
        "Q3": Q3,
        "IQR": IQR,
        "Lower Bound": lower_bound,
        "Upper Bound": upper_bound,
        "Outlier Count": len(outliers)
    }


for column in [
    "Sales",
    "Profit",
    "Order Quantity",
    "Unit Price",
    "Shipping Cost"
]:

    result = calculate_outliers(
        df,
        column
    )

    print(
        f"\n{column}"
    )

    print(
        f"Q1           : {result['Q1']:.2f}"
    )

    print(
        f"Q3           : {result['Q3']:.2f}"
    )

    print(
        f"IQR          : {result['IQR']:.2f}"
    )

    print(
        f"Lower Bound  : {result['Lower Bound']:.2f}"
    )

    print(
        f"Upper Bound  : {result['Upper Bound']:.2f}"
    )

    print(
        f"Outlier Count: {result['Outlier Count']:,}"
    )


# ============================================================
# 23. SAVE EDA TABLES
# ============================================================

print("\n" + "=" * 70)
print("22. SAVING EDA RESULTS")
print("=" * 70)


yearly_sales.to_csv(
    REPORTS_DIR / "yearly_sales.csv",
    index=False
)

monthly_sales.to_csv(
    REPORTS_DIR / "monthly_sales.csv",
    index=False
)

category_analysis.to_csv(
    REPORTS_DIR / "category_analysis.csv",
    index=False
)

subcategory_analysis.to_csv(
    REPORTS_DIR / "subcategory_analysis.csv",
    index=False
)

segment_analysis.to_csv(
    REPORTS_DIR / "segment_analysis.csv",
    index=False
)

region_analysis.to_csv(
    REPORTS_DIR / "region_analysis.csv",
    index=False
)

ship_mode_analysis.to_csv(
    REPORTS_DIR / "ship_mode_analysis.csv",
    index=False
)

discount_analysis.to_csv(
    REPORTS_DIR / "discount_analysis.csv",
    index=False
)

customer_analysis.to_csv(
    REPORTS_DIR / "customer_analysis.csv",
    index=False
)


print(
    "\nEDA result files saved to:"
)

print(
    REPORTS_DIR
)


# ============================================================
# 24. FINAL MESSAGE
# ============================================================

print("\n" + "=" * 70)
print("EDA COMPLETED SUCCESSFULLY")
print("=" * 70)

print(
    "\nThe dataset has been analyzed across:"
)

print(
    "- Overall KPIs"
)

print(
    "- Yearly sales"
)

print(
    "- Monthly sales"
)

print(
    "- Product categories"
)

print(
    "- Product sub-categories"
)

print(
    "- Customer segments"
)

print(
    "- Regions"
)

print(
    "- Ship modes"
)

print(
    "- Order priorities"
)

print(
    "- Products"
)

print(
    "- Customers"
)

print(
    "- Discounts"
)

print(
    "- Provinces"
)

print(
    "- Profitability"
)

print(
    "- Shipping performance"
)

print(
    "- Outliers"
)

print(
    "\nNext stage: Business Analysis + Visualization"
)

print("=" * 70)
