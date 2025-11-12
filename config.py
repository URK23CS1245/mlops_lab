"""
Configuration file for Weather Prediction ML Models
Modify these settings when changing datasets
"""

# Dataset Configuration
DATASET_PATH = "9.weather_prediction_dataset-weather forecasting.csv"

# Target variable to predict (column name from your dataset)
TARGET_COLUMN = "BASEL_temp_mean"

# Features to use for prediction (column names from your dataset)
# These are the input features - modify based on your dataset
FEATURE_COLUMNS = [
    "BASEL_humidity",
    "BASEL_pressure",
    "BASEL_cloud_cover",
    "BASEL_precipitation"
]

# Model file paths (these will be auto-generated)
LINEAR_REGRESSION_MODEL = "models/linear_regression_model.pkl"
DECISION_TREE_MODEL = "models/decision_tree_model.pkl"
RANDOM_FOREST_MODEL = "models/random_forest_model.pkl"

# Training configuration
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Web app configuration
FLASK_HOST = "0.0.0.0"
FLASK_PORT = 5000
DEBUG_MODE = False
