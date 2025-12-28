import pandas as pd
import numpy as np
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

def split_data(df, train_ratio=0.8):
    """
    Split data into training and testing sets based on time.
    """
    train_size = int(len(df) * train_ratio)
    train_data = df.iloc[:train_size]
    test_data = df.iloc[train_size:]
    return train_data, test_data

from sklearn.linear_model import LinearRegression

class HybridModel:
    def __init__(self):
        self.linear = LinearRegression()
        self.rf = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        
    def fit(self, X, y):
        # 1. Train Linear Regression on the trend
        self.linear.fit(X, y)
        linear_pred = self.linear.predict(X)
        
        # 2. Calculate Residuals
        residuals = y - linear_pred
        
        # 3. Train Random Forest on Residuals
        self.rf.fit(X, residuals)
        
    def predict(self, X):
        linear_pred = self.linear.predict(X)
        rf_pred = self.rf.predict(X)
        return linear_pred + rf_pred
        
    @property
    def feature_importances_(self):
        # Return RF importances as proxy for non-linear importance
        return self.rf.feature_importances_

def train_model(X_train, y_train):
    """
    Train a Hybrid Linear + Random Forest model.
    """
    model = HybridModel()
    model.fit(X_train, y_train)
    return model

import joblib

def save_model(model, filepath):
    """
    Save the trained model to a file.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(model, filepath)
    print(f"Model saved to {filepath}")

def load_model(filepath):
    """
    Load a trained model from a file.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model file not found at {filepath}")
    return joblib.load(filepath)

def make_predictions(model, X_test):
    """
    Make predictions using the trained model.
    """
    return model.predict(X_test)

def get_feature_importance(model, feature_names):
    """
    Extract feature importance from the model.
    """
    importances = model.feature_importances_
    feature_importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False)
    return feature_importance_df

if __name__ == "__main__":
    pass
