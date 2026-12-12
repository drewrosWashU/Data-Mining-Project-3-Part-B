# Python version: 3.15.2
# Data source: Divvy system data, October 2026 trip file
# (https://divvybikes.com/system-data)
# Place 202610-divvy-tripdata.csv in the same directory
# (unzip the downloaded file and keep this exact file name).
# Install dependencies: python3 -m pip install -r requirements.txt
# Run the script: python3 partB.py
# Note: the full script can take a long time to run because of the
# grid searches (Random Forest is the slowest).

import pandas as pd
from sklearn.model_selection import train_test_split
import time

# Section 1: Data Preprocessing

# Load the dataset
df = pd.read_csv("202610-divvy-tripdata.csv")

# Explore the dataset
print("Dataset dimensions:", df.shape)
print("\nColumn names:", df.columns.tolist())
print("\nFirst five rows:")
print(df.head())

# Examine data types and non-null counts
print("\nDataset information:")
df.info()

# Examine missing values
print("\nMissing values:")
print(df.isnull().sum())

# Examine duplicate rows
print("\nDuplicate rows:")
print(df.duplicated().sum())

# Convert timestamps to datetime objects
df["started_at"] = pd.to_datetime(df["started_at"])
df["ended_at"] = pd.to_datetime(df["ended_at"])

# Calculate trip duration in minutes
df["trip_duration"] = (
    df["ended_at"] - df["started_at"]
).dt.total_seconds() / 60

# Examine trip duration statistics
print("\nTrip duration statistics (minutes):")
print(df["trip_duration"].describe())

# Examine trip duration percentiles
print("\nTrip duration percentiles:")
print(df["trip_duration"].quantile(
    [0.01, 0.05, 0.50, 0.90, 0.95, 0.99, 0.999]
))

# Identify potentially invalid trip durations
print("\nTrips with non-positive duration:")
print((df["trip_duration"] <= 0).sum())

# Investigate potentially abnormal trip durations
print("\nTrips shorter than 1 minute:")
print((df["trip_duration"] < 1).sum())

print("\nTrips longer than 60 minutes:")
print((df["trip_duration"] > 60).sum())

print("\nTrips longer than 120 minutes:")
print((df["trip_duration"] > 120).sum())

print("\nTrips longer than 180 minutes:")
print((df["trip_duration"] > 180).sum())

print("\nTrips longer than 24 hours:")
print((df["trip_duration"] > 1440).sum())

# Remove trips shorter than 60 seconds, consistent
# with Divvy's documented data preprocessing policy.
# Also remove trips longer than 24 hours as Divvy treats these as lost or stolen bikes.

original_size = len(df)

df = df[
    (df["trip_duration"] >= 1) &
    (df["trip_duration"] <= 1440)
].copy()

print("\nCleaned dataset dimensions:")
print(df.shape)

print("\nNumber of observations removed:")
print(original_size - len(df))

print("\nCleaned trip duration statistics:")
print(df["trip_duration"].describe())


# Feature engineering

# Extract departure hour and day of week
df["hour"] = df["started_at"].dt.hour
df["day_of_week"] = df["started_at"].dt.day_of_week

# Identify weekend trips
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

# Identify weekday rush hour trips
df["is_rush_hour"] = (
    (df["is_weekend"] == 0) &
    (
        df["hour"].between(7, 9) |
        df["hour"].between(16, 18)
    )
).astype(int)

# Identify whether starting station information is available
df["has_start_station"] = (
    df["start_station_id"].notna()
).astype(int)

# Examine engineered features
print("\nEngineered features:")
print(df[[
    "started_at",
    "hour",
    "day_of_week",
    "is_weekend",
    "is_rush_hour",
    "has_start_station"
]].head(10))

print("\nEngineered feature statistics:")
print(df[[
    "hour",
    "day_of_week",
    "is_weekend",
    "is_rush_hour",
    "has_start_station"
]].describe())

print("\nDataset dimensions after feature engineering:")
print(df.shape)


# Select predictive features
features = [
    "rideable_type",
    "member_casual",
    "start_lat",
    "start_lng",
    "hour",
    "day_of_week",
    "is_weekend",
    "is_rush_hour",
    "has_start_station"
]

# Separate independent and dependent variables
X = df[features].copy()
y = df["trip_duration"].copy()

print("\nPredictive feature dimensions:")
print(X.shape)

print("\nTarget variable dimensions:")
print(y.shape)

print("\nMissing values in predictive features:")
print(X.isnull().sum())

# Examine categorical variables
print("\nBicycle types:")
print(X["rideable_type"].value_counts())

print("\nMembership types:")
print(X["member_casual"].value_counts())

# Split data into training and final hold-out test sets
# 90% training, 10% testing

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.10,
    random_state=42
)

# Examine dataset splits
print("\nTraining set dimensions:")
print(X_train.shape, y_train.shape)

print("\nTest set dimensions:")
print(X_test.shape, y_test.shape)


# Encode categorical variables

bike_mapping = {"classic_bike": 0, "electric_bike": 1}
member_mapping = {"casual": 0, "member": 1}

# Encode training data
X_train["rideable_type"] = X_train["rideable_type"].map(bike_mapping)
X_train["member_casual"] = X_train["member_casual"].map(member_mapping)

# Encode test data using identical mappings
X_test["rideable_type"] = X_test["rideable_type"].map(bike_mapping)
X_test["member_casual"] = X_test["member_casual"].map(member_mapping)

# Check that every category was mapped (no unexpected values became NaN)
assert X_train[["rideable_type", "member_casual"]].notna().all().all()
assert X_test[["rideable_type", "member_casual"]].notna().all().all()

# Verify categorical encoding
print("\nEncoded training data:")
print(X_train.head())

print("\nTraining feature data types:")
print(X_train.dtypes)

print("\nMissing values after encoding (training):")
print(X_train.isnull().sum())

print("\nMissing values after encoding (testing):")
print(X_test.isnull().sum())


# Section 2: Baseline Evaluation

from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    root_mean_squared_error,
    mean_absolute_error,
    r2_score
)

from sklearn.model_selection import GridSearchCV

# Baseline 1: Decision Tree Regressor

dt_model = DecisionTreeRegressor(random_state=42)

dt_param_grid = {
    "max_depth": [5, 10, 15, 20, 30, None],
    "min_samples_leaf": [1, 10, 25, 50, 100]
}

dt_grid_search = GridSearchCV(
    estimator=dt_model,
    param_grid=dt_param_grid,
    scoring="neg_root_mean_squared_error",
    cv=5,
    n_jobs=-1,
    verbose=2
)

dt_grid_search.fit(X_train, y_train)

# Display best hyperparameters
print("\nBest Decision Tree hyperparameters:")
print(dt_grid_search.best_params_)

# Display best cross-validation RMSE
print("\nBest Decision Tree cross-validation RMSE:")
print(-dt_grid_search.best_score_)

# Store the best fitted Decision Tree model
best_dt_model = dt_grid_search.best_estimator_


# Refine Decision Tree hyperparameter search
dt_refined_param_grid = {
    "max_depth": [8, 9, 10, 11, 12],
    "min_samples_leaf": [100, 200, 300, 500]
}

dt_refined_grid_search = GridSearchCV(
    estimator=dt_model,
    param_grid=dt_refined_param_grid,
    scoring="neg_root_mean_squared_error",
    cv=5,
    n_jobs=-1,
    verbose=2
)

dt_refined_grid_search.fit(X_train, y_train)

print("\nRefined Decision Tree hyperparameters:")
print(dt_refined_grid_search.best_params_)

print("\nRefined Decision Tree cross-validation RMSE:")
print(-dt_refined_grid_search.best_score_)

# Select the best Decision Tree model from both searches
if dt_refined_grid_search.best_score_ > dt_grid_search.best_score_:
    best_dt_model = dt_refined_grid_search.best_estimator_
    dt_cv_rmse = -dt_refined_grid_search.best_score_
else:
    best_dt_model = dt_grid_search.best_estimator_
    dt_cv_rmse = -dt_grid_search.best_score_

# Baseline 2: Random Forest Regressor

rf_model = RandomForestRegressor(random_state=42)
# Note: due to long training times, Random Forest was tuned with a
# single grid search. Some best values fell at the edge of this grid,
# so further tuning could slightly improve its performance.
rf_param_grid = {
    "n_estimators": [50, 100],
    "max_depth": [5, 10, 15, 20],
    "min_samples_leaf": [50, 100, 500]
}

# Perform Random Forest hyperparameter tuning
rf_grid_search = GridSearchCV(
    estimator=rf_model,
    param_grid=rf_param_grid,
    scoring="neg_root_mean_squared_error",
    cv=5,
    n_jobs=-1,
    verbose=2
)

# Fit using training data only
rf_grid_search.fit(X_train, y_train)

# Display best hyperparameters
print("\nBest Random Forest hyperparameters:")
print(rf_grid_search.best_params_)

# Display best cross-validation RMSE
print("\nBest Random Forest cross-validation RMSE:")
print(-rf_grid_search.best_score_)

# Store best fitted Random Forest model
best_rf_model = rf_grid_search.best_estimator_
rf_cv_rmse = -rf_grid_search.best_score_

# Section 3: Novel Technique Fitting - XGBoost

from xgboost import XGBRegressor

# Initialize XGBoost regression model
xgb_model = XGBRegressor(
    objective="reg:squarederror",
    tree_method="hist",
    random_state=42,
    n_jobs=1
)

xgb_param_grid = {
    "n_estimators": [50, 100, 200],
    "max_depth": [3, 5, 7, 10],
    "learning_rate": [0.01, 0.05, 0.1]
}

# Perform XGBoost hyperparameter tuning
xgb_grid_search = GridSearchCV(
    estimator=xgb_model,
    param_grid=xgb_param_grid,
    scoring="neg_root_mean_squared_error",
    cv=5,
    n_jobs=-1,
    verbose=2
)

# Fit using training data only
xgb_grid_search.fit(X_train, y_train)

# Display best hyperparameters
print("\nBest XGBoost hyperparameters:")
print(xgb_grid_search.best_params_)

# Display best cross-validation RMSE
print("\nBest XGBoost cross-validation RMSE:")
print(-xgb_grid_search.best_score_)

# Store best fitted XGBoost model
best_xgb_model = xgb_grid_search.best_estimator_
xgb_cv_rmse = -xgb_grid_search.best_score_

# Refine XGBoost hyperparameter search
xgb_refined_param_grid = {
    "n_estimators": [150, 200, 300, 400],
    "max_depth": [4, 5, 6],
    "learning_rate": [0.05, 0.1, 0.15]
}

xgb_refined_grid_search = GridSearchCV(
    estimator=xgb_model,
    param_grid=xgb_refined_param_grid,
    scoring="neg_root_mean_squared_error",
    cv=5,
    n_jobs=-1,
    verbose=2
)

# Fit using training data only
xgb_refined_grid_search.fit(X_train, y_train)

# Display refined hyperparameters
print("\nRefined XGBoost hyperparameters:")
print(xgb_refined_grid_search.best_params_)

# Display refined cross-validation RMSE
print("\nRefined XGBoost cross-validation RMSE:")
print(-xgb_refined_grid_search.best_score_)

# Select the best XGBoost model from both searches
if xgb_refined_grid_search.best_score_ > xgb_grid_search.best_score_:
    best_xgb_model = xgb_refined_grid_search.best_estimator_
    xgb_cv_rmse = -xgb_refined_grid_search.best_score_
else:
    best_xgb_model = xgb_grid_search.best_estimator_
    xgb_cv_rmse = -xgb_grid_search.best_score_

# Section 4: Final Hold-Out Test Evaluation
# Note: GridSearchCV already refits each best model on the full training set. 
# The models are refit here to measure training runtime. 
# Since random_state is fixed, the refit models are identical.

# Measure Decision Tree training runtime
start_time = time.perf_counter()
best_dt_model.fit(X_train, y_train)
dt_training_time = time.perf_counter() - start_time

# Measure Random Forest training runtime
start_time = time.perf_counter()
best_rf_model.fit(X_train, y_train)
rf_training_time = time.perf_counter() - start_time

# Measure XGBoost training runtime
start_time = time.perf_counter()
best_xgb_model.fit(X_train, y_train)
xgb_training_time = time.perf_counter() - start_time

# Display training runtimes
print("\nTraining Runtimes (seconds):")
print("Decision Tree:", dt_training_time)
print("Random Forest:", rf_training_time)
print("XGBoost:", xgb_training_time)

# Measure Decision Tree inference runtime
start_time = time.perf_counter()
dt_predictions = best_dt_model.predict(X_test)
dt_inference_time = time.perf_counter() - start_time

# Measure Random Forest inference runtime
start_time = time.perf_counter()
rf_predictions = best_rf_model.predict(X_test)
rf_inference_time = time.perf_counter() - start_time

# Measure XGBoost inference runtime
start_time = time.perf_counter()
xgb_predictions = best_xgb_model.predict(X_test)
xgb_inference_time = time.perf_counter() - start_time

# Display inference runtimes
print("\nInference Runtimes (seconds):")
print("Decision Tree:", dt_inference_time)
print("Random Forest:", rf_inference_time)
print("XGBoost:", xgb_inference_time)

# Evaluate Decision Tree
dt_rmse = root_mean_squared_error(y_test, dt_predictions)
dt_mae = mean_absolute_error(y_test, dt_predictions)
dt_r2 = r2_score(y_test, dt_predictions)

# Evaluate Random Forest
rf_rmse = root_mean_squared_error(y_test, rf_predictions)
rf_mae = mean_absolute_error(y_test, rf_predictions)
rf_r2 = r2_score(y_test, rf_predictions)

# Evaluate XGBoost
xgb_rmse = root_mean_squared_error(y_test, xgb_predictions)
xgb_mae = mean_absolute_error(y_test, xgb_predictions)
xgb_r2 = r2_score(y_test, xgb_predictions)

# Compare model performance and runtime
results = pd.DataFrame({
    "Model": ["Decision Tree", "Random Forest", "XGBoost"],
    "CV RMSE": [dt_cv_rmse, rf_cv_rmse, xgb_cv_rmse],
    "Test RMSE": [dt_rmse, rf_rmse, xgb_rmse],
    "Test MAE": [dt_mae, rf_mae, xgb_mae],
    "Test R2": [dt_r2, rf_r2, xgb_r2],
    "Training Time (s)": [
        dt_training_time, rf_training_time, xgb_training_time
    ],
    "Inference Time (s)": [
        dt_inference_time, rf_inference_time, xgb_inference_time
    ]
})

print("\nFinal Model Performance Comparison:")
print(results.to_string(index=False))

# Section 5: Error and Failure-Mode Inspection

# Create a DataFrame for error analysis
error_analysis = X_test.copy()

# Store actual trip durations
error_analysis["actual_duration"] = y_test

# Store predicted trip durations
error_analysis["dt_prediction"] = dt_predictions
error_analysis["rf_prediction"] = rf_predictions
error_analysis["xgb_prediction"] = xgb_predictions

# Calculate residuals (actual - predicted)
error_analysis["dt_residual"] = y_test - dt_predictions
error_analysis["rf_residual"] = y_test - rf_predictions
error_analysis["xgb_residual"] = y_test - xgb_predictions

# Calculate absolute errors
error_analysis["dt_absolute_error"] = error_analysis["dt_residual"].abs()
error_analysis["rf_absolute_error"] = error_analysis["rf_residual"].abs()
error_analysis["xgb_absolute_error"] = error_analysis["xgb_residual"].abs()

print("\nError Analysis:")
print(error_analysis.head())

# Categorize trips by actual duration
error_analysis["duration_group"] = pd.cut(
    error_analysis["actual_duration"],
    bins=[0, 5, 15, 30, 60, 120, float("inf")],
    labels=[
        "0-5 minutes",
        "5-15 minutes",
        "15-30 minutes",
        "30-60 minutes",
        "60-120 minutes",
        "120+ minutes"
    ]
)

# Compare mean absolute errors by trip duration
duration_errors = error_analysis.groupby(
    "duration_group", observed=True
).agg(
    trip_count=("actual_duration", "count"),
    mean_duration=("actual_duration", "mean"),
    dt_mae=("dt_absolute_error", "mean"),
    rf_mae=("rf_absolute_error", "mean"),
    xgb_mae=("xgb_absolute_error", "mean")
)

print("\nMean Absolute Error by Trip Duration:")
print(duration_errors.to_string())

# Compare mean absolute errors by membership type
membership_errors = error_analysis.groupby(
    "member_casual"
).agg(
    trip_count=("actual_duration", "count"),
    mean_duration=("actual_duration", "mean"),
    dt_mae=("dt_absolute_error", "mean"),
    rf_mae=("rf_absolute_error", "mean"),
    xgb_mae=("xgb_absolute_error", "mean")
)

# Restore original membership labels for interpretation
membership_errors = membership_errors.rename(
    index={0: "Casual", 1: "Member"}
)

print("\nMean Absolute Error by Membership Type:")
print(membership_errors.to_string())

# Compare mean absolute errors by bicycle type
bicycle_errors = error_analysis.groupby(
    "rideable_type"
).agg(
    trip_count=("actual_duration", "count"),
    mean_duration=("actual_duration", "mean"),
    dt_mae=("dt_absolute_error", "mean"),
    rf_mae=("rf_absolute_error", "mean"),
    xgb_mae=("xgb_absolute_error", "mean")
)

# Restore original bicycle type labels
bicycle_errors = bicycle_errors.rename(
    index={0: "Classic Bike", 1: "Electric Bike"}
)

print("\nMean Absolute Error by Bicycle Type:")
print(bicycle_errors.to_string())


# Identify the 10 largest XGBoost prediction errors
worst_xgb_predictions = error_analysis.nlargest(
    10, "xgb_absolute_error"
)

print("\n10 Largest XGBoost Prediction Errors:")
print(worst_xgb_predictions[[
    "actual_duration",
    "dt_prediction",
    "rf_prediction",
    "xgb_prediction",
    "xgb_residual",
    "xgb_absolute_error",
    "rideable_type",
    "member_casual",
    "hour",
    "is_weekend",
    "has_start_station"
]].to_string(index=False))


# Examine residual statistics for all three models
print("\nResidual Statistics (minutes):")
print(error_analysis[[
    "dt_residual",
    "rf_residual",
    "xgb_residual"
]].describe())