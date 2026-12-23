import os
import pandas as pd
import numpy as np


# ============================================================
# SALES FORECASTING & BUSINESS ANALYTICS
# BUSINESS ANALYSIS
# ============================================================

print("=" * 75)
print("SALES FORECASTING & BUSINESS ANALYTICS - BUSINESS ANALYSIS")
print("=" * 75)


# ============================================================
# 1. PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "superstore_cleaned.csv"
)

REPORT_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(REPORT_DIR, exist_ok=True)


# ============================================================
# 2. LOAD DATA
# ============================================================

print("\n" + "=" * 75)
print("1. LOADING CLEANED DATA")
print("=" * 75)

if not os.path.exists(DATA_PATH):
    print("ERROR: Cleaned dataset not found.")
    print(DATA_PATH)
    raise FileNotFoundError(DATA_PATH)

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["Order Date", "Ship Date"]
)

print("\nDataset loaded successfully.")
print(f"Rows    : {len(df):,}")
print(f"Columns : {len(df.columns)}")


# ============================================================
# 3. BASIC BUSINESS KPIs
# ============================================================

print("\n" + "=" * 75)
print("2. BUSINESS KPIs")
print("=" * 75)

total_sales = df["Sales"].sum()
total_profit = df["Profit"].sum()
total_quantity = df["Order Quantity"].sum()
unique_orders = df["Order ID"].nunique()
unique_customers = df["Customer Name"].nunique()

average_order_value = total_sales / unique_orders
profit_margin = (total_profit / total_sales) * 100

print(f"\nTotal Sales       : ${total_sales:,.2f}")
print(f"Total Profit      : ${total_profit:,.2f}")
print(f"Total Quantity    : {total_quantity:,}")
print(f"Unique Orders     : {unique_orders:,}")
print(f"Unique Customers  : {unique_customers:,}")
print(f"Average Order     : ${average_order_value:,.2f}")
print(f"Profit Margin     : {profit_margin:.2f}%")


# ============================================================
# 4. YEARLY PERFORMANCE
# ============================================================

print("\n" + "=" * 75)
print("3. YEARLY BUSINESS PERFORMANCE")
print("=" * 75)

yearly = (
    df.groupby("Order Year")
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum"),
        Quantity=("Order Quantity", "sum"),
        Orders=("Order ID", "nunique"),
        Customers=("Customer Name", "nunique")
    )
    .reset_index()
)

yearly["Profit Margin %"] = (
    yearly["Profit"] / yearly["Sales"] * 100
)

yearly["YoY Sales Growth %"] = (
    yearly["Sales"].pct_change() * 100
)

print("\n")
print(yearly.round(2).to_string(index=False))

yearly.to_csv(
    os.path.join(REPORT_DIR, "business_yearly_performance.csv"),
    index=False
)


# ============================================================
# 5. MONTHLY PERFORMANCE
# ============================================================

print("\n" + "=" * 75)
print("4. MONTHLY BUSINESS PERFORMANCE")
print("=" * 75)

monthly = (
    df.groupby(["Order Year", "Order Month"])
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum"),
        Quantity=("Order Quantity", "sum"),
        Orders=("Order ID", "nunique")
    )
    .reset_index()
)

monthly["Profit Margin %"] = (
    monthly["Profit"] / monthly["Sales"] * 100
)

monthly["Month"] = pd.to_datetime(
    monthly["Order Year"].astype(str)
    + "-"
    + monthly["Order Month"].astype(str)
    + "-01"
)

monthly = monthly.sort_values("Month")

monthly["MoM Sales Growth %"] = (
    monthly["Sales"].pct_change() * 100
)

print("\nHighest Sales Month:")

best_month = monthly.loc[
    monthly["Sales"].idxmax()
]

print(
    f"{best_month['Month'].strftime('%Y-%m')} "
    f"-> ${best_month['Sales']:,.2f}"
)

print("\nLowest Sales Month:")

worst_month = monthly.loc[
    monthly["Sales"].idxmin()
]

print(
    f"{worst_month['Month'].strftime('%Y-%m')} "
    f"-> ${worst_month['Sales']:,.2f}"
)

monthly.to_csv(
    os.path.join(REPORT_DIR, "business_monthly_performance.csv"),
    index=False
)


# ============================================================
# 6. CATEGORY PROFITABILITY
# ============================================================

print("\n" + "=" * 75)
print("5. CATEGORY PROFITABILITY")
print("=" * 75)

category = (
    df.groupby("Product Category")
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum"),
        Quantity=("Order Quantity", "sum"),
        Orders=("Order ID", "nunique")
    )
    .reset_index()
)

category["Profit Margin %"] = (
    category["Profit"] / category["Sales"] * 100
)

category["Sales Share %"] = (
    category["Sales"] / total_sales * 100
)

print("\n")
print(
    category
    .sort_values("Sales", ascending=False)
    .round(2)
    .to_string(index=False)
)

category.to_csv(
    os.path.join(REPORT_DIR, "business_category_analysis.csv"),
    index=False
)


# ============================================================
# 7. SUB-CATEGORY PROFITABILITY
# ============================================================

print("\n" + "=" * 75)
print("6. SUB-CATEGORY PROFITABILITY")
print("=" * 75)

subcategory = (
    df.groupby("Product Sub-Category")
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum"),
        Quantity=("Order Quantity", "sum"),
        Orders=("Order ID", "nunique")
    )
    .reset_index()
)

subcategory["Profit Margin %"] = (
    subcategory["Profit"] / subcategory["Sales"] * 100
)

subcategory["Sales Share %"] = (
    subcategory["Sales"] / total_sales * 100
)

print("\nTop 10 Sub-Categories by Sales:")

print(
    subcategory
    .sort_values("Sales", ascending=False)
    .head(10)
    .round(2)
    .to_string(index=False)
)

print("\nLoss-Making Sub-Categories:")

loss_subcategories = subcategory[
    subcategory["Profit"] < 0
].sort_values("Profit")

print(
    loss_subcategories
    .round(2)
    .to_string(index=False)
)

subcategory.to_csv(
    os.path.join(REPORT_DIR, "business_subcategory_analysis.csv"),
    index=False
)


# ============================================================
# 8. CUSTOMER SEGMENT ANALYSIS
# ============================================================

print("\n" + "=" * 75)
print("7. CUSTOMER SEGMENT ANALYSIS")
print("=" * 75)

segment = (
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

segment["Profit Margin %"] = (
    segment["Profit"] / segment["Sales"] * 100
)

segment["Sales Share %"] = (
    segment["Sales"] / total_sales * 100
)

segment["Revenue per Customer"] = (
    segment["Sales"] / segment["Customers"]
)

print("\n")
print(
    segment
    .sort_values("Sales", ascending=False)
    .round(2)
    .to_string(index=False)
)

segment.to_csv(
    os.path.join(REPORT_DIR, "business_segment_analysis.csv"),
    index=False
)


# ============================================================
# 9. REGIONAL ANALYSIS
# ============================================================

print("\n" + "=" * 75)
print("8. REGIONAL ANALYSIS")
print("=" * 75)

region = (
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

region["Profit Margin %"] = (
    region["Profit"] / region["Sales"] * 100
)

region["Sales Share %"] = (
    region["Sales"] / total_sales * 100
)

print("\n")
print(
    region
    .sort_values("Sales", ascending=False)
    .round(2)
    .to_string(index=False)
)

region.to_csv(
    os.path.join(REPORT_DIR, "business_region_analysis.csv"),
    index=False
)


# ============================================================
# 10. PRODUCT PROFITABILITY
# ============================================================

print("\n" + "=" * 75)
print("9. PRODUCT PROFITABILITY")
print("=" * 75)

product = (
    df.groupby("Product Name")
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum"),
        Quantity=("Order Quantity", "sum"),
        Orders=("Order ID", "nunique")
    )
    .reset_index()
)

product["Profit Margin %"] = (
    product["Profit"] / product["Sales"] * 100
)

# ------------------------------------------------------------
# High revenue + high profit
# ------------------------------------------------------------

sales_median = product["Sales"].median()
profit_median = product["Profit"].median()

high_revenue_high_profit = product[
    (product["Sales"] >= sales_median)
    &
    (product["Profit"] >= profit_median)
].sort_values(
    ["Sales", "Profit"],
    ascending=False
)

print("\nHigh Revenue + High Profit Products:")

print(
    high_revenue_high_profit
    .head(15)
    .round(2)
    .to_string(index=False)
)

# ------------------------------------------------------------
# High revenue + low profit
# ------------------------------------------------------------

high_revenue_low_profit = product[
    (product["Sales"] >= sales_median)
    &
    (product["Profit"] < profit_median)
].sort_values(
    "Profit"
)

print("\nHigh Revenue + Low Profit Products:")

print(
    high_revenue_low_profit
    .head(15)
    .round(2)
    .to_string(index=False)
)

# ------------------------------------------------------------
# Loss-making products
# ------------------------------------------------------------

loss_products = product[
    product["Profit"] < 0
].sort_values(
    "Profit"
)

print("\nTop 15 Loss-Making Products:")

print(
    loss_products
    .head(15)
    .round(2)
    .to_string(index=False)
)

product.to_csv(
    os.path.join(REPORT_DIR, "business_product_analysis.csv"),
    index=False
)

high_revenue_high_profit.to_csv(
    os.path.join(REPORT_DIR, "high_revenue_high_profit_products.csv"),
    index=False
)

high_revenue_low_profit.to_csv(
    os.path.join(REPORT_DIR, "high_revenue_low_profit_products.csv"),
    index=False
)

loss_products.to_csv(
    os.path.join(REPORT_DIR, "loss_making_products.csv"),
    index=False
)


# ============================================================
# 11. CUSTOMER PROFITABILITY
# ============================================================

print("\n" + "=" * 75)
print("10. CUSTOMER PROFITABILITY")
print("=" * 75)

customer = (
    df.groupby("Customer Name")
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum"),
        Quantity=("Order Quantity", "sum"),
        Orders=("Order ID", "nunique")
    )
    .reset_index()
)

customer["Profit Margin %"] = (
    customer["Profit"] / customer["Sales"] * 100
)

print("\nTop Customers by Sales:")

print(
    customer
    .sort_values("Sales", ascending=False)
    .head(10)
    .round(2)
    .to_string(index=False)
)

print("\nHigh Sales but Low Profit Customers:")

high_sales_low_profit_customers = customer[
    (customer["Sales"] >= customer["Sales"].quantile(0.75))
    &
    (customer["Profit"] < customer["Profit"].median())
].sort_values(
    "Profit"
)

print(
    high_sales_low_profit_customers
    .head(15)
    .round(2)
    .to_string(index=False)
)

customer.to_csv(
    os.path.join(REPORT_DIR, "business_customer_analysis.csv"),
    index=False
)


# ============================================================
# 12. DISCOUNT AND PROFITABILITY
# ============================================================

print("\n" + "=" * 75)
print("11. DISCOUNT & PROFITABILITY")
print("=" * 75)

discount = (
    df.groupby("Discount")
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum"),
        Quantity=("Order Quantity", "sum"),
        Orders=("Order ID", "nunique")
    )
    .reset_index()
)

discount["Profit Margin %"] = (
    discount["Profit"] / discount["Sales"] * 100
)

print("\n")
print(
    discount
    .round(2)
    .to_string(index=False)
)

discount.to_csv(
    os.path.join(REPORT_DIR, "business_discount_analysis.csv"),
    index=False
)


# ============================================================
# 13. SHIPPING PERFORMANCE
# ============================================================

print("\n" + "=" * 75)
print("12. SHIPPING PERFORMANCE")
print("=" * 75)

shipping = (
    df.groupby("Ship Mode")
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum"),
        Orders=("Order ID", "nunique"),
        Average_Shipping_Days=("Shipping Days", "mean")
    )
    .reset_index()
)

shipping["Profit Margin %"] = (
    shipping["Profit"] / shipping["Sales"] * 100
)

print("\n")
print(
    shipping
    .round(2)
    .to_string(index=False)
)

shipping.to_csv(
    os.path.join(REPORT_DIR, "business_shipping_analysis.csv"),
    index=False
)


# ============================================================
# 14. PROFITABILITY FLAGS
# ============================================================

print("\n" + "=" * 75)
print("13. PROFITABILITY BREAKDOWN")
print("=" * 75)

loss_count = (df["Profit"] < 0).sum()
profit_count = (df["Profit"] > 0).sum()
zero_profit_count = (df["Profit"] == 0).sum()

loss_sales = df.loc[
    df["Profit"] < 0,
    "Sales"
].sum()

loss_profit = df.loc[
    df["Profit"] < 0,
    "Profit"
].sum()

print(f"\nLoss-making transactions : {loss_count:,}")
print(f"Profitable transactions  : {profit_count:,}")
print(f"Zero-profit transactions : {zero_profit_count:,}")

print(f"\nSales from loss-making transactions : ${loss_sales:,.2f}")
print(f"Profit impact from loss transactions: ${loss_profit:,.2f}")


# ============================================================
# 15. OUTLIER BUSINESS REVIEW
# ============================================================

print("\n" + "=" * 75)
print("14. OUTLIER BUSINESS REVIEW")
print("=" * 75)


def iqr_analysis(column):

    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    outliers = df[
        (df[column] < lower)
        |
        (df[column] > upper)
    ]

    return {
        "Metric": column,
        "Q1": q1,
        "Q3": q3,
        "IQR": iqr,
        "Lower Bound": lower,
        "Upper Bound": upper,
        "Outlier Count": len(outliers),
        "Outlier Sales": outliers["Sales"].sum(),
        "Outlier Profit": outliers["Profit"].sum()
    }


outlier_results = pd.DataFrame([
    iqr_analysis("Sales"),
    iqr_analysis("Profit"),
    iqr_analysis("Order Quantity"),
    iqr_analysis("Unit Price"),
    iqr_analysis("Shipping Cost")
])

print("\n")
print(
    outlier_results
    .round(2)
    .to_string(index=False)
)

outlier_results.to_csv(
    os.path.join(REPORT_DIR, "business_outlier_analysis.csv"),
    index=False
)


# ============================================================
# 16. EXECUTIVE BUSINESS SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("15. EXECUTIVE BUSINESS SUMMARY")
print("=" * 75)

best_category = category.loc[
    category["Profit"].idxmax()
]

worst_category = category.loc[
    category["Profit"].idxmin()
]

best_segment = segment.loc[
    segment["Profit Margin %"].idxmax()
]

worst_region = region.loc[
    region["Profit Margin %"].idxmin()
]

most_profitable_subcategory = subcategory.loc[
    subcategory["Profit"].idxmax()
]

most_lossmaking_subcategory = subcategory.loc[
    subcategory["Profit"].idxmin()
]

print(f"""
1. Overall revenue is ${total_sales:,.2f}.
2. Overall profit is ${total_profit:,.2f}.
3. Overall profit margin is {profit_margin:.2f}%.
4. Highest-profit category: {best_category['Product Category']}
   Profit: ${best_category['Profit']:,.2f}
5. Lowest-profit category: {worst_category['Product Category']}
   Profit: ${worst_category['Profit']:,.2f}
6. Highest-margin customer segment:
   {best_segment['Customer Segment']}
   Margin: {best_segment['Profit Margin %']:.2f}%
7. Lowest-margin region:
   {worst_region['Region']}
   Margin: {worst_region['Profit Margin %']:.2f}%
8. Most profitable sub-category:
   {most_profitable_subcategory['Product Sub-Category']}
   Profit: ${most_profitable_subcategory['Profit']:,.2f}
9. Most loss-making sub-category:
   {most_lossmaking_subcategory['Product Sub-Category']}
   Profit: ${most_lossmaking_subcategory['Profit']:,.2f}
10. Loss-making transactions:
    {loss_count:,}
""")


# ============================================================
# 17. SAVE EXECUTIVE SUMMARY
# ============================================================

summary = pd.DataFrame({
    "Metric": [
        "Total Sales",
        "Total Profit",
        "Profit Margin %",
        "Total Quantity",
        "Unique Orders",
        "Unique Customers",
        "Average Order Value",
        "Loss-Making Transactions"
    ],
    "Value": [
        total_sales,
        total_profit,
        profit_margin,
        total_quantity,
        unique_orders,
        unique_customers,
        average_order_value,
        loss_count
    ]
})

summary.to_csv(
    os.path.join(REPORT_DIR, "executive_summary.csv"),
    index=False
)


# ============================================================
# 18. COMPLETION
# ============================================================

print("\n" + "=" * 75)
print("BUSINESS ANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 75)

print("\nBusiness analysis files saved to:")
print(REPORT_DIR)

print("\nNext stage:")
print("Visualization & Dashboard Preparation")

print("=" * 75)