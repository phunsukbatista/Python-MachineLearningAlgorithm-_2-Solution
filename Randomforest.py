import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
import numpy as np

# 1. Load and prepare the dataset
def load_and_prepare_data():
    data = fetch_california_housing(as_frame=True)
    df = pd.concat([data.data, data.target.rename("MedHouseVal")], axis=1)
    return df

# 2. Save the dataset to a CSV file
def save_data_to_csv(df, filename="california_housing.csv"):
    df.to_csv(filename, index=False)
    print(f" Dataset saved to '{filename}'")

# 3. Show basic dataset information
def basic_overview(df):
    print("\n Top 5 rows of the dataset:")
    print(df.head())
    print("\n Dataset shape (rows, columns):", df.shape)
    print("\n Column names:")
    print(df.columns.tolist())

# 4. State a hypothesis before EDA
def state_hypothesis():
    print("\n Hypothesis Test")
    print("H₀: Distance from the coast does NOT affect house value.")
    print("H₁: Houses closer to the coast (lower longitude) are MORE expensive.\n")


# 6. Sampling Function: Random sampling from the dataset
def sample_data(df, sample_size=0.3):
    sampled_df = df.sample(frac=sample_size, random_state=42)
    print(f"\n Sampled {len(sampled_df)} rows out of {len(df)}")
    return sampled_df

# 7. Train a Random Forest and return predictions
def train_random_forest(df):
    X = df.drop(columns=["MedHouseVal"])
    y = df["MedHouseVal"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("\n🌲 Random Forest trained successfully.")
    return y_test, predictions

# 8. Calculate MAE and MSE
def evaluate_model(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    print(f"\n Model Evaluation Metrics:")
    print(f"🔹 Mean Absolute Error (MAE): {mae:.4f}")
    print(f"🔹 Mean Squared Error (MSE): {mse:.4f}")

# 9. Aggregation function – average predictions from multiple models
def aggregate_predictions(predictions_list):
    avg_predictions = np.mean(predictions_list, axis=0)
    print("\n Aggregated (average) predictions from multiple models.")
    return avg_predictions

#  Run full model pipeline
def run_model_pipeline():
    df = load_and_prepare_data()
    sampled_df = sample_data(df)
    y_true, preds1 = train_random_forest(sampled_df)
    _, preds2 = train_random_forest(sampled_df)

    # Aggregating two sets of predictions (simulated ensemble logic)
    aggregated_preds = aggregate_predictions([preds1, preds2])

    evaluate_model(y_true, aggregated_preds)

#  Run  Model Pipeline
def run_all():
    df = load_and_prepare_data()
    save_data_to_csv(df)
    basic_overview(df)
    state_hypothesis()
    run_model_pipeline()


run_all()
