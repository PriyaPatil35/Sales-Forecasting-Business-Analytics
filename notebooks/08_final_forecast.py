import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor

warnings.filterwarnings("ignore")


# ============================================================
# SALES FORECASTING & BUSINESS ANALYTICS
# STEP 8 - FINAL FORECAST & MODEL EVALUATION
# ============================================================

print("=" * 75)
print("SALES FORECASTING & BUSINESS ANALYTICS")
print("STEP 8 - FINAL FORECAST & MODEL EVALUATION")
print("=" * 75)


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

FORECAST_DIR = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "forecasting"
)

CHART_DIR = os.path.join(
    BASE_DIR,
    "reports",
    "charts"
)

MONTHLY_FILE = os.path.join(
    FORECAST_DIR,
    "monthly_sales_forecasting.csv"
)

MODEL_RESULTS_FILE = os.path.join(
    FORECAST_DIR,
    "forecast_model_results.csv"
)

FORECAST_COMPARISON_FILE = os.path.join(
    FORECAST_DIR,
    "forecast_comparison.csv"
)

os.makedirs(
    FORECAST_DIR,
    exist_ok=True
)

os.makedirs(
    CHART_DIR,
    exist_ok=True
)


# ============================================================
# 2. LOAD DATA
# ============================================================

print("\n" + "=" * 75)
print("1. LOADING FORECASTING DATA")
print("=" * 75)

monthly_data = pd.read_csv(
    MONTHLY_FILE
)

model_results = pd.read_csv(
    MODEL_RESULTS_FILE
)

forecast_comparison = pd.read_csv(
    FORECAST_COMPARISON_FILE
)

monthly_data["Month"] = pd.to_datetime(
    monthly_data["Month"]
)

forecast_comparison["Month"] = pd.to_datetime(
    forecast_comparison["Month"]
)

print(
    f"\nMonthly observations: "
    f"{len(monthly_data)}"
)

print(
    f"Forecast comparison rows: "
    f"{len(forecast_comparison)}"
)


# ============================================================
# 3. DISPLAY MODEL PERFORMANCE
# ============================================================

print("\n" + "=" * 75)
print("2. MODEL PERFORMANCE")
print("=" * 75)

print(
    "\nModel performance on the 12-month test period:"
)

display_results = model_results.copy()

display_results["MAE"] = (
    display_results["MAE"]
    .map(lambda x: f"${x:,.2f}")
)

display_results["RMSE"] = (
    display_results["RMSE"]
    .map(lambda x: f"${x:,.2f}")
)

display_results["MAPE"] = (
    display_results["MAPE"]
    .map(lambda x: f"{x:.2f}%")
)

print(
    display_results.to_string(
        index=False
    )
)


# ============================================================
# 4. IDENTIFY SELECTED MODEL
# ============================================================

print("\n" + "=" * 75)
print("3. SELECTING MODEL")
print("=" * 75)

# Random Forest was selected based on the
# lowest MAPE in the holdout test.

selected_model = (
    model_results
    .sort_values("MAPE")
    .iloc[0]["Model"]
)

selected_mape = (
    model_results
    .sort_values("MAPE")
    .iloc[0]["MAPE"]
)

selected_mae = (
    model_results
    .sort_values("MAPE")
    .iloc[0]["MAE"]
)

selected_rmse = (
    model_results
    .sort_values("MAPE")
    .iloc[0]["RMSE"]
)

print(
    f"\nSelected model: "
    f"{selected_model}"
)

print(
    f"Test MAPE: "
    f"{selected_mape:.2f}%"
)

print(
    f"Test MAE: "
    f"${selected_mae:,.2f}"
)

print(
    f"Test RMSE: "
    f"${selected_rmse:,.2f}"
)


# ============================================================
# 5. MONTHLY ERROR ANALYSIS
# ============================================================

print("\n" + "=" * 75)
print("4. MONTHLY ERROR ANALYSIS")
print("=" * 75)

if selected_model == "Random Forest":

    forecast_comparison["Forecast"] = (
        forecast_comparison[
            "Random_Forest_Forecast"
        ]
    )

elif selected_model == "Naive Forecast":

    forecast_comparison["Forecast"] = (
        forecast_comparison[
            "Naive_Forecast"
        ]
    )

elif selected_model == "Moving Average":

    forecast_comparison["Forecast"] = (
        forecast_comparison[
            "Moving_Average_Forecast"
        ]
    )

elif selected_model == "Linear Regression":

    forecast_comparison["Forecast"] = (
        forecast_comparison[
            "Linear_Regression_Forecast"
        ]
    )

elif selected_model == "SARIMA":

    forecast_comparison["Forecast"] = (
        forecast_comparison[
            "SARIMA_Forecast"
        ]
    )


forecast_comparison["Error"] = (
    forecast_comparison["Actual_Sales"]
    - forecast_comparison["Forecast"]
)

forecast_comparison["Absolute_Error"] = (
    forecast_comparison["Error"]
    .abs()
)

forecast_comparison["Percentage_Error"] = (
    forecast_comparison["Absolute_Error"]
    / forecast_comparison["Actual_Sales"]
    * 100
)

print(
    "\nMonthly forecast errors:"
)

print(
    forecast_comparison[
        [
            "Month",
            "Actual_Sales",
            "Forecast",
            "Error",
            "Percentage_Error"
        ]
    ].to_string(
        index=False,
        formatters={
            "Actual_Sales": "${:,.2f}".format,
            "Forecast": "${:,.2f}".format,
            "Error": "${:,.2f}".format,
            "Percentage_Error": "{:.2f}%".format
        }
    )
)


# ============================================================
# 6. ERROR SUMMARY
# ============================================================

average_absolute_error = (
    forecast_comparison[
        "Absolute_Error"
    ].mean()
)

average_percentage_error = (
    forecast_comparison[
        "Percentage_Error"
    ].mean()
)

max_error_row = (
    forecast_comparison
    .loc[
        forecast_comparison[
            "Absolute_Error"
        ].idxmax()
    ]
)

print(
    "\nAverage Absolute Error:"
    f" ${average_absolute_error:,.2f}"
)

print(
    "\nAverage Percentage Error:"
    f" {average_percentage_error:.2f}%"
)

print(
    "\nLargest absolute forecast error:"
)

print(
    f"Month: "
    f"{max_error_row['Month'].strftime('%Y-%m')}"
)

print(
    f"Actual Sales: "
    f"${max_error_row['Actual_Sales']:,.2f}"
)

print(
    f"Forecast: "
    f"${max_error_row['Forecast']:,.2f}"
)

print(
    f"Error: "
    f"${max_error_row['Error']:,.2f}"
)


# ============================================================
# 7. SAVE ERROR ANALYSIS
# ============================================================

error_file = os.path.join(
    FORECAST_DIR,
    "forecast_error_analysis.csv"
)

forecast_comparison.to_csv(
    error_file,
    index=False
)

print(
    f"\nError analysis saved to:"
    f"\n{error_file}"
)


# ============================================================
# 8. PREPARE ALL DATA FOR FINAL MODEL
# ============================================================

print("\n" + "=" * 75)
print("5. PREPARING FINAL MODEL")
print("=" * 75)

final_data = monthly_data.copy()

final_data["Year"] = (
    final_data["Month"].dt.year
)

final_data["Month_Number"] = (
    final_data["Month"].dt.month
)

final_data["Time_Index"] = np.arange(
    len(final_data)
)

final_data["Month_Sin"] = np.sin(
    2
    * np.pi
    * final_data["Month_Number"]
    / 12
)

final_data["Month_Cos"] = np.cos(
    2
    * np.pi
    * final_data["Month_Number"]
    / 12
)


feature_columns = [
    "Time_Index",
    "Month_Number",
    "Month_Sin",
    "Month_Cos"
]

X_final = final_data[
    feature_columns
]

y_final = final_data[
    "Sales"
]


print(
    f"\nFinal training observations: "
    f"{len(final_data)}"
)

print(
    f"Final training period: "
    f"{final_data['Month'].min().strftime('%Y-%m')} "
    f"to "
    f"{final_data['Month'].max().strftime('%Y-%m')}"
)


# ============================================================
# 9. TRAIN FINAL RANDOM FOREST
# ============================================================

print("\n" + "=" * 75)
print("6. TRAINING FINAL RANDOM FOREST")
print("=" * 75)

final_model = RandomForestRegressor(
    n_estimators=300,
    max_depth=8,
    random_state=42,
    min_samples_leaf=2
)

final_model.fit(
    X_final,
    y_final
)

print(
    "\nFinal Random Forest trained successfully."
)


# ============================================================
# 10. CREATE FUTURE DATES
# ============================================================

print("\n" + "=" * 75)
print("7. CREATING NEXT 12 MONTHS")
print("=" * 75)

last_month = (
    final_data["Month"].max()
)

future_months = pd.date_range(
    start=last_month + pd.DateOffset(months=1),
    periods=12,
    freq="MS"
)

future_data = pd.DataFrame({
    "Month": future_months
})

future_data["Year"] = (
    future_data["Month"].dt.year
)

future_data["Month_Number"] = (
    future_data["Month"].dt.month
)

future_data["Time_Index"] = np.arange(
    len(final_data),
    len(final_data) + len(future_data)
)

future_data["Month_Sin"] = np.sin(
    2
    * np.pi
    * future_data["Month_Number"]
    / 12
)

future_data["Month_Cos"] = np.cos(
    2
    * np.pi
    * future_data["Month_Number"]
    / 12
)


print(
    f"\nForecast period:"
)

print(
    f"{future_data['Month'].min().strftime('%Y-%m')}"
    f" to "
    f"{future_data['Month'].max().strftime('%Y-%m')}"
)


# ============================================================
# 11. GENERATE FUTURE FORECAST
# ============================================================

print("\n" + "=" * 75)
print("8. GENERATING 12-MONTH SALES FORECAST")
print("=" * 75)

X_future = future_data[
    feature_columns
]

future_predictions = (
    final_model.predict(
        X_future
    )
)

future_data["Forecasted_Sales"] = (
    future_predictions
)

future_data["Forecasted_Sales"] = (
    future_data[
        "Forecasted_Sales"
    ].clip(lower=0)
)


# ============================================================
# 12. DISPLAY FUTURE FORECAST
# ============================================================

print(
    "\n12-Month Sales Forecast:"
)

print(
    future_data[
        [
            "Month",
            "Forecasted_Sales"
        ]
    ].to_string(
        index=False,
        formatters={
            "Forecasted_Sales":
                "${:,.2f}".format
        }
    )
)


# ============================================================
# 13. FORECAST SUMMARY
# ============================================================

total_forecast_sales = (
    future_data[
        "Forecasted_Sales"
    ].sum()
)

average_forecast_sales = (
    future_data[
        "Forecasted_Sales"
    ].mean()
)

minimum_forecast_sales = (
    future_data[
        "Forecasted_Sales"
    ].min()
)

maximum_forecast_sales = (
    future_data[
        "Forecasted_Sales"
    ].max()
)

highest_forecast_month = (
    future_data
    .loc[
        future_data[
            "Forecasted_Sales"
        ].idxmax()
    ]
)

lowest_forecast_month = (
    future_data
    .loc[
        future_data[
            "Forecasted_Sales"
        ].idxmin()
    ]
)


print(
    "\n" + "=" * 75
)

print(
    "9. FORECAST SUMMARY"
)

print(
    "=" * 75
)

print(
    f"\nTotal forecasted sales:"
    f" ${total_forecast_sales:,.2f}"
)

print(
    f"Average monthly forecast:"
    f" ${average_forecast_sales:,.2f}"
)

print(
    f"Minimum monthly forecast:"
    f" ${minimum_forecast_sales:,.2f}"
)

print(
    f"Maximum monthly forecast:"
    f" ${maximum_forecast_sales:,.2f}"
)

print(
    f"\nHighest forecast month:"
    f" {highest_forecast_month['Month'].strftime('%Y-%m')}"
)

print(
    f"Forecast:"
    f" ${highest_forecast_month['Forecasted_Sales']:,.2f}"
)

print(
    f"\nLowest forecast month:"
    f" {lowest_forecast_month['Month'].strftime('%Y-%m')}"
)

print(
    f"Forecast:"
    f" ${lowest_forecast_month['Forecasted_Sales']:,.2f}"
)


# ============================================================
# 14. SAVE FINAL FORECAST
# ============================================================

future_forecast_file = os.path.join(
    FORECAST_DIR,
    "next_12_month_sales_forecast.csv"
)

future_data[
    [
        "Month",
        "Forecasted_Sales"
    ]
].to_csv(
    future_forecast_file,
    index=False
)

print(
    f"\nFinal forecast saved to:"
    f"\n{future_forecast_file}"
)


# ============================================================
# 15. CREATE HISTORICAL + FUTURE FORECAST CHART
# ============================================================

print("\n" + "=" * 75)
print("10. CREATING FINAL FORECAST CHART")
print("=" * 75)

plt.figure(
    figsize=(15, 7)
)

plt.plot(
    final_data["Month"],
    final_data["Sales"],
    label="Historical Sales",
    linewidth=2
)

plt.plot(
    future_data["Month"],
    future_data["Forecasted_Sales"],
    label="12-Month Forecast",
    linestyle="--",
    linewidth=3
)

plt.axvline(
    x=last_month,
    linestyle=":",
    linewidth=2,
    label="Forecast Start"
)

plt.title(
    "Historical Monthly Sales and 12-Month Forecast"
)

plt.xlabel(
    "Month"
)

plt.ylabel(
    "Sales"
)

plt.legend()

plt.grid(
    alpha=0.3
)

plt.tight_layout()

final_chart = os.path.join(
    CHART_DIR,
    "25_final_12_month_sales_forecast.png"
)

plt.savefig(
    final_chart,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(
    f"\nSaved:"
    f"\n{final_chart}"
)


# ============================================================
# 16. CREATE FORECAST TABLE CHART
# ============================================================

plt.figure(
    figsize=(14, 6)
)

plt.bar(
    future_data["Month"].dt.strftime("%Y-%m"),
    future_data["Forecasted_Sales"]
)

plt.title(
    "Next 12 Months Sales Forecast"
)

plt.xlabel(
    "Forecast Month"
)

plt.ylabel(
    "Forecasted Sales"
)

plt.xticks(
    rotation=45,
    ha="right"
)

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

monthly_forecast_chart = os.path.join(
    CHART_DIR,
    "26_monthly_sales_forecast.png"
)

plt.savefig(
    monthly_forecast_chart,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(
    f"Saved:"
    f"\n{monthly_forecast_chart}"
)


# ============================================================
# 17. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("FINAL FORECAST COMPLETED")
print("=" * 75)

print(
    "\nSelected model:"
)

print(
    selected_model
)

print(
    f"\nTest MAPE:"
    f" {selected_mape:.2f}%"
)

print(
    f"\nForecast horizon:"
    f" 12 months"
)

print(
    f"\nForecast period:"
    f" {future_data['Month'].min().strftime('%Y-%m')}"
    f" to "
    f"{future_data['Month'].max().strftime('%Y-%m')}"
)

print(
    "\nCreated files:"
)

print(
    " - forecast_error_analysis.csv"
)

print(
    " - next_12_month_sales_forecast.csv"
)

print(
    " - 25_final_12_month_sales_forecast.png"
)

print(
    " - 26_monthly_sales_forecast.png"
)

print(
    "\nNext Stage:"
)

print(
    "POWER BI DASHBOARD PREPARATION"
)

print(
    "=" * 75
)