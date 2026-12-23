import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

warnings.filterwarnings("ignore")


# ============================================================
# SALES FORECASTING & BUSINESS ANALYTICS
# STEP 7 - FORECASTING MODEL DEVELOPMENT
# ============================================================

print("=" * 75)
print("SALES FORECASTING & BUSINESS ANALYTICS - FORECASTING MODELS")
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
    "forecasting",
    "monthly_sales_forecasting.csv"
)

TRAIN_FILE = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "forecasting",
    "train_data.csv"
)

TEST_FILE = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "forecasting",
    "test_data.csv"
)

OUTPUT_DIR = os.path.join(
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

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHART_DIR, exist_ok=True)


# ============================================================
# 2. LOAD DATA
# ============================================================

print("\n" + "=" * 75)
print("1. LOADING FORECASTING DATA")
print("=" * 75)

monthly_data = pd.read_csv(INPUT_FILE)
train_data = pd.read_csv(TRAIN_FILE)
test_data = pd.read_csv(TEST_FILE)

monthly_data["Month"] = pd.to_datetime(
    monthly_data["Month"]
)

train_data["Month"] = pd.to_datetime(
    train_data["Month"]
)

test_data["Month"] = pd.to_datetime(
    test_data["Month"]
)

print("\nMonthly dataset:")
print(f"Rows : {len(monthly_data)}")

print("\nTraining dataset:")
print(f"Rows : {len(train_data)}")

print("\nTesting dataset:")
print(f"Rows : {len(test_data)}")


# ============================================================
# 3. PREPARE SALES SERIES
# ============================================================

print("\n" + "=" * 75)
print("2. PREPARING SALES TIME SERIES")
print("=" * 75)

y_train = train_data["Sales"].values
y_test = test_data["Sales"].values

print(
    f"\nTraining observations : {len(y_train)}"
)

print(
    f"Testing observations  : {len(y_test)}"
)

print(
    f"Training period : "
    f"{train_data['Month'].min().strftime('%Y-%m')} "
    f"to "
    f"{train_data['Month'].max().strftime('%Y-%m')}"
)

print(
    f"Testing period  : "
    f"{test_data['Month'].min().strftime('%Y-%m')} "
    f"to "
    f"{test_data['Month'].max().strftime('%Y-%m')}"
)


# ============================================================
# 4. EVALUATION FUNCTIONS
# ============================================================

def calculate_mae(actual, predicted):
    return np.mean(
        np.abs(
            actual - predicted
        )
    )


def calculate_rmse(actual, predicted):
    return np.sqrt(
        np.mean(
            (actual - predicted) ** 2
        )
    )


def calculate_mape(actual, predicted):

    actual = np.array(actual)
    predicted = np.array(predicted)

    mask = actual != 0

    if mask.sum() == 0:
        return np.nan

    return (
        np.mean(
            np.abs(
                (
                    actual[mask]
                    - predicted[mask]
                )
                / actual[mask]
            )
        )
        * 100
    )


def evaluate_model(
    model_name,
    actual,
    predicted
):

    mae = calculate_mae(
        actual,
        predicted
    )

    rmse = calculate_rmse(
        actual,
        predicted
    )

    mape = calculate_mape(
        actual,
        predicted
    )

    return {
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape
    }


# ============================================================
# 5. NAIVE FORECAST
# ============================================================

print("\n" + "=" * 75)
print("3. MODEL 1 - NAIVE FORECAST")
print("=" * 75)

last_training_value = y_train[-1]

naive_predictions = np.repeat(
    last_training_value,
    len(y_test)
)

print(
    f"\nLast training month sales: "
    f"${last_training_value:,.2f}"
)

print(
    "Naive forecast created successfully."
)


# ============================================================
# 6. MOVING AVERAGE FORECAST
# ============================================================

print("\n" + "=" * 75)
print("4. MODEL 2 - MOVING AVERAGE")
print("=" * 75)

window = 3

moving_average_predictions = []

history = list(y_train)

for _ in range(len(y_test)):

    prediction = np.mean(
        history[-window:]
    )

    moving_average_predictions.append(
        prediction
    )

    history.append(
        prediction
    )

moving_average_predictions = np.array(
    moving_average_predictions
)

print(
    f"\nMoving average window: "
    f"{window} months"
)

print(
    "Moving average forecast created successfully."
)


# ============================================================
# 7. CREATE TIME FEATURES
# ============================================================

print("\n" + "=" * 75)
print("5. CREATING TIME FEATURES")
print("=" * 75)


def create_time_features(data):

    result = data.copy()

    result["Year"] = (
        result["Month"].dt.year
    )

    result["Month_Number"] = (
        result["Month"].dt.month
    )

    result["Month_Sin"] = np.sin(
        2
        * np.pi
        * result["Month_Number"]
        / 12
    )

    result["Month_Cos"] = np.cos(
        2
        * np.pi
        * result["Month_Number"]
        / 12
    )

    return result


# ============================================================
# 8. LINEAR REGRESSION
# ============================================================

print("\n" + "=" * 75)
print("6. MODEL 3 - LINEAR REGRESSION")
print("=" * 75)


# Create training features
train_features = create_time_features(
    train_data
)

# Create test features directly
test_features = create_time_features(
    test_data
)

# IMPORTANT:
# Time_Index must continue from training data
# rather than restarting from zero.

train_features["Time_Index"] = np.arange(
    len(train_features)
)

test_features["Time_Index"] = np.arange(
    len(train_features),
    len(train_features) + len(test_features)
)


feature_columns = [
    "Time_Index",
    "Month_Number",
    "Month_Sin",
    "Month_Cos"
]


X_train = train_features[
    feature_columns
]

X_test = test_features[
    feature_columns
]


print(
    f"\nTraining feature rows: "
    f"{len(X_train)}"
)

print(
    f"Testing feature rows : "
    f"{len(X_test)}"
)


linear_model = LinearRegression()

linear_model.fit(
    X_train,
    y_train
)

linear_predictions = linear_model.predict(
    X_test
)

print(
    "\nLinear Regression trained successfully."
)


# ============================================================
# 9. RANDOM FOREST
# ============================================================

print("\n" + "=" * 75)
print("7. MODEL 4 - RANDOM FOREST")
print("=" * 75)

rf_model = RandomForestRegressor(
    n_estimators=300,
    max_depth=8,
    random_state=42,
    min_samples_leaf=2
)

rf_model.fit(
    X_train,
    y_train
)

rf_predictions = rf_model.predict(
    X_test
)

print(
    "\nRandom Forest trained successfully."
)


# ============================================================
# 10. SARIMA
# ============================================================

print("\n" + "=" * 75)
print("8. MODEL 5 - SARIMA")
print("=" * 75)

sarima_predictions = None

try:

    from statsmodels.tsa.statespace.sarimax import (
        SARIMAX
    )

    print(
        "\nStatsmodels detected."
    )

    print(
        "Training SARIMA model..."
    )

    sarima_model = SARIMAX(
        y_train,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 12),
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    sarima_result = sarima_model.fit(
        disp=False
    )

    sarima_predictions = (
        sarima_result.forecast(
            steps=len(y_test)
        )
    )

    sarima_predictions = np.array(
        sarima_predictions
    )

    print(
        "SARIMA model trained successfully."
    )

except ImportError:

    print(
        "\nStatsmodels is not installed."
    )

    print(
        "SARIMA model will be skipped."
    )

except Exception as error:

    print(
        "\nSARIMA model could not be trained."
    )

    print(
        f"Reason: {error}"
    )

    print(
        "Continuing with other models."
    )


# ============================================================
# 11. MODEL EVALUATION
# ============================================================

print("\n" + "=" * 75)
print("9. MODEL EVALUATION")
print("=" * 75)

results = []


results.append(
    evaluate_model(
        "Naive Forecast",
        y_test,
        naive_predictions
    )
)


results.append(
    evaluate_model(
        "Moving Average",
        y_test,
        moving_average_predictions
    )
)


results.append(
    evaluate_model(
        "Linear Regression",
        y_test,
        linear_predictions
    )
)


results.append(
    evaluate_model(
        "Random Forest",
        y_test,
        rf_predictions
    )
)


if sarima_predictions is not None:

    results.append(
        evaluate_model(
            "SARIMA",
            y_test,
            sarima_predictions
        )
    )


results_df = pd.DataFrame(
    results
)

results_df = results_df.sort_values(
    "MAPE"
).reset_index(drop=True)


# ============================================================
# 12. DISPLAY RESULTS
# ============================================================

print(
    "\nForecasting Model Performance:"
)

display_results = results_df.copy()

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
# 13. SAVE MODEL RESULTS
# ============================================================

results_file = os.path.join(
    OUTPUT_DIR,
    "forecast_model_results.csv"
)

results_df.to_csv(
    results_file,
    index=False
)

print(
    f"\nModel results saved to:"
    f"\n{results_file}"
)


# ============================================================
# 14. CREATE FORECAST COMPARISON DATASET
# ============================================================

forecast_comparison = test_data[
    ["Month", "Sales"]
].copy()

forecast_comparison.rename(
    columns={
        "Sales": "Actual_Sales"
    },
    inplace=True
)


forecast_comparison[
    "Naive_Forecast"
] = naive_predictions


forecast_comparison[
    "Moving_Average_Forecast"
] = moving_average_predictions


forecast_comparison[
    "Linear_Regression_Forecast"
] = linear_predictions


forecast_comparison[
    "Random_Forest_Forecast"
] = rf_predictions


if sarima_predictions is not None:

    forecast_comparison[
        "SARIMA_Forecast"
    ] = sarima_predictions


forecast_file = os.path.join(
    OUTPUT_DIR,
    "forecast_comparison.csv"
)

forecast_comparison.to_csv(
    forecast_file,
    index=False
)

print(
    f"\nForecast comparison saved to:"
    f"\n{forecast_file}"
)


# ============================================================
# 15. ACTUAL VS FORECAST CHART
# ============================================================

print("\n" + "=" * 75)
print("10. CREATING FORECAST COMPARISON CHART")
print("=" * 75)

plt.figure(
    figsize=(14, 7)
)


plt.plot(
    train_data["Month"],
    train_data["Sales"],
    label="Training Sales",
    linewidth=2
)


plt.plot(
    test_data["Month"],
    test_data["Sales"],
    label="Actual Sales",
    linewidth=3
)


plt.plot(
    test_data["Month"],
    linear_predictions,
    label="Linear Regression",
    linestyle="--",
    linewidth=2
)


plt.plot(
    test_data["Month"],
    rf_predictions,
    label="Random Forest",
    linestyle="--",
    linewidth=2
)


if sarima_predictions is not None:

    plt.plot(
        test_data["Month"],
        sarima_predictions,
        label="SARIMA",
        linestyle="--",
        linewidth=2
    )


plt.title(
    "Actual vs Forecasted Monthly Sales"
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


forecast_chart = os.path.join(
    CHART_DIR,
    "23_actual_vs_forecast_sales.png"
)

plt.savefig(
    forecast_chart,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(
    f"\nSaved:"
    f"\n{forecast_chart}"
)


# ============================================================
# 16. MODEL COMPARISON CHART
# ============================================================

plt.figure(
    figsize=(10, 6)
)

plt.bar(
    results_df["Model"],
    results_df["MAPE"]
)

plt.title(
    "Forecasting Model Comparison - MAPE"
)

plt.xlabel(
    "Model"
)

plt.ylabel(
    "MAPE (%)"
)

plt.xticks(
    rotation=25,
    ha="right"
)

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()


mape_chart = os.path.join(
    CHART_DIR,
    "24_forecasting_model_comparison.png"
)

plt.savefig(
    mape_chart,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(
    f"Saved:"
    f"\n{mape_chart}"
)


# ============================================================
# 17. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("FORECASTING MODEL DEVELOPMENT COMPLETED")
print("=" * 75)

print(
    "\nModels evaluated:"
)

for model in results_df["Model"]:
    print(
        f" - {model}"
    )


print(
    "\nOutput files:"
)

print(
    " - forecast_model_results.csv"
)

print(
    " - forecast_comparison.csv"
)

print(
    " - 23_actual_vs_forecast_sales.png"
)

print(
    " - 24_forecasting_model_comparison.png"
)


print(
    "\nLocation:"
)

print(
    OUTPUT_DIR
)


print(
    "\nCharts:"
)

print(
    CHART_DIR
)


print(
    "\nNext Stage:"
)

print(
    "MODEL EVALUATION & FINAL FORECAST"
)


print(
    "=" * 75
)