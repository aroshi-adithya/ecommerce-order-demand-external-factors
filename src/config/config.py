"""Central place for paths and column names. Change a path here, nowhere else."""
# Central place for all file paths and model settings used by the pipeline
DATA_RAW_PATH = "data/raw/ecommerce_orders.csv"
DATA_CLEAN_PATH = "data/processed/clean_data.csv"
DATA_FEATURE_PATH = "data/processed/features.csv"

MODEL_PATH = "models/ridge_regression.pkl"

INFERENCE_INPUT_PATH = "data/inference/future_data.csv"
INFERENCE_OUTPUT_PATH = "outputs/predictions.csv"

TARGET_COL = "orders"
PRED_COL = "orders_pred"

FEATURE_COLS = ["channel", "day_of_week", "is_weekend", "month", "marketing_spend", "rainfall_mm", "is_holiday"]
CATEGORICAL_COLS = ["channel"]
