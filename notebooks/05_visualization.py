import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# SALES FORECASTING & BUSINESS ANALYTICS
# VISUALIZATION
# ============================================================

print("=" * 75)
print("SALES FORECASTING & BUSINESS ANALYTICS - VISUALIZATION")
print("=" * 75)


# ============================================================
# 1. PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "superstore_cleaned.csv"
)

REPORT_DIR = os.path.join(
    BASE_DIR,
    "reports"
)

CHART_DIR = os.path.join(
    REPORT_DIR,
    "charts"
)

os.makedirs(CHART_DIR, exist_ok=True)


# ============================================================
# 2. LOAD DATA
# ============================================================

print("\n" + "=" * 75)
print("1. LOADING DATA")
print("=" * 75)

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset not found:\n{DATA_PATH}"
    )

df = pd.read_csv(
    DATA_PATH,
    parse_dates=[
        "Order Date",
        "Ship Date"
    ]
)

print("\nDataset loaded successfully.")
print(f"Rows    : {len(df):,}")
print(f"Columns : {len(df.columns)}")


# ============================================================
# 3. GENERAL PLOT SETTINGS
# ============================================================

sns.set_theme(
    style="whitegrid"
)

plt.rcParams["figure.figsize"] = (12, 7)
plt.rcParams["axes.titlesize"] = 15
plt.rcParams["axes.labelsize"] = 11


# ============================================================
# HELPER FUNCTION
# ============================================================

def save_chart(filename):

    path = os.path.join(
        CHART_DIR,
        filename
    )

    plt.tight_layout()
    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {filename}")


# ============================================================
# 4. YEARLY SALES TREND
# ============================================================

print("\nCreating yearly sales trend...")

yearly = (
    df.groupby("Order Year")
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum")
    )
    .reset_index()
)

plt.figure()

plt.plot(
    yearly["Order Year"],
    yearly["Sales"],
    marker="o",
    linewidth=2.5,
    label="Sales"
)

plt.title(
    "Yearly Sales Trend"
)

plt.xlabel("Year")
plt.ylabel("Sales ($)")

plt.xticks(
    yearly["Order Year"]
)

plt.legend()

save_chart(
    "01_yearly_sales_trend.png"
)


# ============================================================
# 5. YEARLY PROFIT TREND
# ============================================================

print("\nCreating yearly profit trend...")

plt.figure()

plt.plot(
    yearly["Order Year"],
    yearly["Profit"],
    marker="o",
    linewidth=2.5
)

plt.title(
    "Yearly Profit Trend"
)

plt.xlabel("Year")
plt.ylabel("Profit ($)")

plt.xticks(
    yearly["Order Year"]
)

save_chart(
    "02_yearly_profit_trend.png"
)


# ============================================================
# 6. MONTHLY SALES TREND
# ============================================================

print("\nCreating monthly sales trend...")

monthly = (
    df.groupby(
        [
            "Order Year",
            "Order Month"
        ]
    )
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum")
    )
    .reset_index()
)

monthly["Month"] = pd.to_datetime(
    monthly["Order Year"].astype(str)
    + "-"
    + monthly["Order Month"].astype(str)
    + "-01"
)

monthly = monthly.sort_values(
    "Month"
)

plt.figure()

plt.plot(
    monthly["Month"],
    monthly["Sales"],
    linewidth=2
)

plt.title(
    "Monthly Sales Trend"
)

plt.xlabel("Date")
plt.ylabel("Sales ($)")

plt.xticks(
    rotation=45
)

save_chart(
    "03_monthly_sales_trend.png"
)


# ============================================================
# 7. MONTHLY PROFIT TREND
# ============================================================

print("\nCreating monthly profit trend...")

plt.figure()

plt.plot(
    monthly["Month"],
    monthly["Profit"],
    linewidth=2
)

plt.title(
    "Monthly Profit Trend"
)

plt.xlabel("Date")
plt.ylabel("Profit ($)")

plt.xticks(
    rotation=45
)

save_chart(
    "04_monthly_profit_trend.png"
)


# ============================================================
# 8. CATEGORY SALES
# ============================================================

print("\nCreating category sales chart...")

category = (
    df.groupby("Product Category")
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum")
    )
    .reset_index()
)

category = category.sort_values(
    "Sales",
    ascending=False
)

plt.figure()

sns.barplot(
    data=category,
    x="Product Category",
    y="Sales"
)

plt.title(
    "Sales by Product Category"
)

plt.xlabel("Product Category")
plt.ylabel("Sales ($)")

save_chart(
    "05_category_sales.png"
)


# ============================================================
# 9. CATEGORY PROFIT
# ============================================================

print("\nCreating category profit chart...")

category_profit = category.sort_values(
    "Profit",
    ascending=False
)

plt.figure()

sns.barplot(
    data=category_profit,
    x="Product Category",
    y="Profit"
)

plt.title(
    "Profit by Product Category"
)

plt.xlabel("Product Category")
plt.ylabel("Profit ($)")

save_chart(
    "06_category_profit.png"
)


# ============================================================
# 10. SUB-CATEGORY PROFIT
# ============================================================

print("\nCreating sub-category profit chart...")

subcategory = (
    df.groupby("Product Sub-Category")
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum")
    )
    .reset_index()
)

subcategory = subcategory.sort_values(
    "Profit",
    ascending=True
)

plt.figure(
    figsize=(12, 8)
)

sns.barplot(
    data=subcategory,
    x="Profit",
    y="Product Sub-Category"
)

plt.title(
    "Profit by Product Sub-Category"
)

plt.xlabel("Profit ($)")
plt.ylabel("Product Sub-Category")

plt.axvline(
    x=0,
    linestyle="--"
)

save_chart(
    "07_subcategory_profit.png"
)


# ============================================================
# 11. CUSTOMER SEGMENT SALES
# ============================================================

print("\nCreating customer segment sales chart...")

segment = (
    df.groupby("Customer Segment")
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum")
    )
    .reset_index()
)

plt.figure()

sns.barplot(
    data=segment,
    x="Customer Segment",
    y="Sales"
)

plt.title(
    "Sales by Customer Segment"
)

plt.xlabel("Customer Segment")
plt.ylabel("Sales ($)")

plt.xticks(
    rotation=20
)

save_chart(
    "08_segment_sales.png"
)


# ============================================================
# 12. CUSTOMER SEGMENT PROFIT MARGIN
# ============================================================

print("\nCreating customer segment margin chart...")

segment["Profit Margin %"] = (
    segment["Profit"]
    / segment["Sales"]
    * 100
)

segment = segment.sort_values(
    "Profit Margin %",
    ascending=False
)

plt.figure()

sns.barplot(
    data=segment,
    x="Customer Segment",
    y="Profit Margin %"
)

plt.title(
    "Profit Margin by Customer Segment"
)

plt.xlabel("Customer Segment")
plt.ylabel("Profit Margin (%)")

plt.xticks(
    rotation=20
)

save_chart(
    "09_segment_margin.png"
)


# ============================================================
# 13. REGION SALES
# ============================================================

print("\nCreating regional sales chart...")

region = (
    df.groupby("Region")
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum")
    )
    .reset_index()
)

region = region.sort_values(
    "Sales",
    ascending=True
)

plt.figure(
    figsize=(12, 7)
)

sns.barplot(
    data=region,
    x="Sales",
    y="Region"
)

plt.title(
    "Sales by Region"
)

plt.xlabel("Sales ($)")
plt.ylabel("Region")

save_chart(
    "10_region_sales.png"
)


# ============================================================
# 14. REGION PROFIT MARGIN
# ============================================================

print("\nCreating regional profit margin chart...")

region["Profit Margin %"] = (
    region["Profit"]
    / region["Sales"]
    * 100
)

region = region.sort_values(
    "Profit Margin %"
)

plt.figure(
    figsize=(12, 7)
)

sns.barplot(
    data=region,
    x="Profit Margin %",
    y="Region"
)

plt.title(
    "Profit Margin by Region"
)

plt.xlabel("Profit Margin (%)")
plt.ylabel("Region")

save_chart(
    "11_region_margin.png"
)


# ============================================================
# 15. TOP 10 PRODUCTS BY SALES
# ============================================================

print("\nCreating top products by sales chart...")

products = (
    df.groupby("Product Name")
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum")
    )
    .reset_index()
)

top_sales_products = (
    products
    .nlargest(10, "Sales")
    .sort_values("Sales")
)

plt.figure(
    figsize=(12, 8)
)

sns.barplot(
    data=top_sales_products,
    x="Sales",
    y="Product Name"
)

plt.title(
    "Top 10 Products by Sales"
)

plt.xlabel("Sales ($)")
plt.ylabel("Product")

save_chart(
    "12_top10_products_sales.png"
)


# ============================================================
# 16. TOP 10 PRODUCTS BY PROFIT
# ============================================================

print("\nCreating top products by profit chart...")

top_profit_products = (
    products
    .nlargest(10, "Profit")
    .sort_values("Profit")
)

plt.figure(
    figsize=(12, 8)
)

sns.barplot(
    data=top_profit_products,
    x="Profit",
    y="Product Name"
)

plt.title(
    "Top 10 Products by Profit"
)

plt.xlabel("Profit ($)")
plt.ylabel("Product")

save_chart(
    "13_top10_products_profit.png"
)


# ============================================================
# 17. TOP 10 LOSS-MAKING PRODUCTS
# ============================================================

print("\nCreating loss-making products chart...")

loss_products = (
    products[
        products["Profit"] < 0
    ]
    .nsmallest(10, "Profit")
    .sort_values("Profit")
)

plt.figure(
    figsize=(12, 8)
)

sns.barplot(
    data=loss_products,
    x="Profit",
    y="Product Name"
)

plt.title(
    "Top 10 Loss-Making Products"
)

plt.xlabel("Profit ($)")
plt.ylabel("Product")

plt.axvline(
    x=0,
    linestyle="--"
)

save_chart(
    "14_loss_making_products.png"
)


# ============================================================
# 18. DISCOUNT VS PROFIT
# ============================================================

print("\nCreating discount vs profit chart...")

discount = (
    df.groupby("Discount")
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum")
    )
    .reset_index()
)

discount = discount[
    discount["Sales"] > 10000
]

plt.figure()

plt.scatter(
    discount["Discount"],
    discount["Profit"],
    s=100
)

plt.title(
    "Discount vs Profit"
)

plt.xlabel("Discount")
plt.ylabel("Profit ($)")

save_chart(
    "15_discount_vs_profit.png"
)


# ============================================================
# 19. SALES VS PROFIT
# ============================================================

print("\nCreating sales vs profit chart...")

plt.figure()

plt.scatter(
    df["Sales"],
    df["Profit"],
    alpha=0.4
)

plt.axhline(
    y=0,
    linestyle="--"
)

plt.title(
    "Sales vs Profit"
)

plt.xlabel("Sales ($)")
plt.ylabel("Profit ($)")

save_chart(
    "16_sales_vs_profit.png"
)


# ============================================================
# 20. SHIPPING DAYS DISTRIBUTION
# ============================================================

print("\nCreating shipping days distribution...")

plt.figure()

sns.histplot(
    df["Shipping Days"],
    bins=30,
    kde=True
)

plt.title(
    "Shipping Days Distribution"
)

plt.xlabel("Shipping Days")
plt.ylabel("Number of Transactions")

save_chart(
    "17_shipping_days_distribution.png"
)


# ============================================================
# 21. SHIP MODE SALES
# ============================================================

print("\nCreating ship mode sales chart...")

ship_mode = (
    df.groupby("Ship Mode")
    .agg(
        Sales=("Sales", "sum"),
        Profit=("Profit", "sum")
    )
    .reset_index()
)

plt.figure()

sns.barplot(
    data=ship_mode,
    x="Ship Mode",
    y="Sales"
)

plt.title(
    "Sales by Ship Mode"
)

plt.xlabel("Ship Mode")
plt.ylabel("Sales ($)")

plt.xticks(
    rotation=20
)

save_chart(
    "18_ship_mode_sales.png"
)


# ============================================================
# 22. SHIP MODE PROFIT MARGIN
# ============================================================

print("\nCreating ship mode margin chart...")

ship_mode["Profit Margin %"] = (
    ship_mode["Profit"]
    / ship_mode["Sales"]
    * 100
)

plt.figure()

sns.barplot(
    data=ship_mode,
    x="Ship Mode",
    y="Profit Margin %"
)

plt.title(
    "Profit Margin by Ship Mode"
)

plt.xlabel("Ship Mode")
plt.ylabel("Profit Margin (%)")

plt.xticks(
    rotation=20
)

save_chart(
    "19_ship_mode_margin.png"
)


# ============================================================
# 23. PROFIT DISTRIBUTION
# ============================================================

print("\nCreating profit distribution...")

plt.figure()

sns.histplot(
    df["Profit"],
    bins=50,
    kde=True
)

plt.axvline(
    x=0,
    linestyle="--"
)

plt.title(
    "Profit Distribution"
)

plt.xlabel("Profit ($)")
plt.ylabel("Number of Transactions")

save_chart(
    "20_profit_distribution.png"
)


# ============================================================
# 24. SALES DISTRIBUTION
# ============================================================

print("\nCreating sales distribution...")

plt.figure()

sns.histplot(
    df["Sales"],
    bins=50,
    kde=True
)

plt.title(
    "Sales Distribution"
)

plt.xlabel("Sales ($)")
plt.ylabel("Number of Transactions")

save_chart(
    "21_sales_distribution.png"
)


# ============================================================
# 25. CORRELATION HEATMAP
# ============================================================

print("\nCreating correlation heatmap...")

numeric_columns = [
    "Order Quantity",
    "Sales",
    "Discount",
    "Profit",
    "Unit Price",
    "Shipping Cost",
    "Product Base Margin",
    "Shipping Days",
    "Sales per Unit",
    "Profit Margin"
]

correlation = df[
    numeric_columns
].corr()

plt.figure(
    figsize=(12, 9)
)

sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0
)

plt.title(
    "Correlation Heatmap"
)

save_chart(
    "22_correlation_heatmap.png"
)


# ============================================================
# 26. CHART SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("VISUALIZATION COMPLETED")
print("=" * 75)

chart_files = [
    file
    for file in os.listdir(CHART_DIR)
    if file.endswith(".png")
]

print(
    f"\nTotal charts created: {len(chart_files)}"
)

print("\nCharts saved in:")

print(CHART_DIR)

print("\nChart files:")

for file in sorted(chart_files):
    print(
        " -",
        file
    )

print("\n" + "=" * 75)
print("NEXT STAGE: FORECASTING DATA PREPARATION")
print("=" * 75)