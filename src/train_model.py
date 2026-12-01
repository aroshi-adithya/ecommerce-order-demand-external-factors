import os
import joblib
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from src.config.config import MODEL_PATH


def train_model(X_train, y_train, model_path=None):
    """Step 3: fit the model and save it."""
    model_path = model_path or MODEL_PATH
    # Ridge is distance-based, so spend (tens of thousands) and rainfall (single digits)
    # must be put on the same scale first.
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=1.0, random_state=42)),
    ])
    model.fit(X_train, y_train)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")
    return model
