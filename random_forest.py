"""
Random Forest Model for Weather Prediction
Simple and easy to modify
"""

import pandas as pd
import pickle
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import config


def train_model():
    """Train Random Forest model and save it"""
    print("Training Random Forest Model...")
    
    # Load dataset
    df = pd.read_csv(config.DATASET_PATH)
    
    # Remove rows with missing values in relevant columns
    relevant_cols = config.FEATURE_COLUMNS + [config.TARGET_COLUMN]
    df = df[relevant_cols].dropna()
    
    # Prepare features and target
    X = df[config.FEATURE_COLUMNS]
    y = df[config.TARGET_COLUMN]
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )
    
    # Train model
    model = RandomForestRegressor(n_estimators=100, random_state=config.RANDOM_STATE, max_depth=10)
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Random Forest - MSE: {mse:.4f}, R²: {r2:.4f}")
    
    # Save model
    os.makedirs("models", exist_ok=True)
    with open(config.RANDOM_FOREST_MODEL, "wb") as f:
        pickle.dump(model, f)
    
    print(f"Model saved to {config.RANDOM_FOREST_MODEL}")
    return model


def load_model():
    """Load trained Random Forest model"""
    if not os.path.exists(config.RANDOM_FOREST_MODEL):
        print("Model not found. Training new model...")
        return train_model()
    
    with open(config.RANDOM_FOREST_MODEL, "rb") as f:
        model = pickle.load(f)
    return model


def predict(input_data):
    """
    Make prediction using Random Forest
    input_data: dict with keys matching FEATURE_COLUMNS
    Returns: predicted value
    """
    model = load_model()
    
    # Convert input to DataFrame
    input_df = pd.DataFrame([input_data], columns=config.FEATURE_COLUMNS)
    
    # Make prediction
    prediction = model.predict(input_df)[0]
    
    return prediction


if __name__ == "__main__":
    # Train model when running this file directly
    train_model()
