import os
import sys
import pandas as pd
import warnings

# Suppress harmless warnings for clean console
warnings.filterwarnings('ignore')

# Add the src directory to the system path to allow imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from preprocess import load_data, clean_data, save_data
from features import create_features
from train import train_model, make_predictions, get_feature_importance, save_model
from evaluate import evaluate_model
from visualize import (
    plot_actual_vs_predicted, 
    plot_price_history, 
    plot_technical_indicators, 
    plot_correlation_heatmap, 
    plot_residuals,
    plot_feature_importance
)

def run():
    print("Starting Advanced Stock Price Prediction Pipeline...")
    
    # Define paths
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    RAW_DATA_PATH = os.path.join(BASE_DIR, 'data', 'raw', 'stock_data.csv')
    CLEANED_DATA_PATH = os.path.join(BASE_DIR, 'data', 'cleaned', 'cleaned_stock_data.csv')
    PREDICTIONS_PATH = os.path.join(BASE_DIR, 'outputs', 'predictions.csv')
    PLOTS_DIR = os.path.join(BASE_DIR, 'outputs', 'plots')
    
    
    # 1. Data Processing
    print("\nLoading stock data...")
    if not os.path.exists(RAW_DATA_PATH):
        print(f"Error: Raw data not found at {RAW_DATA_PATH}")
        return
        
    df = load_data(RAW_DATA_PATH)
    df_cleaned = clean_data(df)
    save_data(df_cleaned, CLEANED_DATA_PATH)
    print("Data loaded, cleaned, and sorted.")

    # 2. Advanced Feature Engineering
    print("\nPerforming Advanced Feature Engineering...")
    df_features = create_features(df_cleaned)
    print(f"Features created: {df_features.shape[1]} columns")
    print("Added: RSI, MACD, Bollinger Bands, Volatility, MAs...")
    
    # Define features and target
    exclude_cols = ['Date', 'Close', 'Open', 'High', 'Low', 'Adj Close']
    feature_cols = [c for c in df_features.columns if c not in exclude_cols]
    target_col = 'Close'
    
    X = df_features[feature_cols]
    y = df_features[target_col]
    
    # 3. Time Series Split
    print("\nSplitting data into training and testing sets...")
    train_size = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
    y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]
    test_dates = df_features['Date'].iloc[train_size:]
    
    print(f"Training Samples: {len(X_train)}")
    print(f"Testing Samples:  {len(X_test)}")

    # 4. Model Training (Random Forest)
    print("\nTraining Hybrid Model (Linear + Random Forest)...")
    model = train_model(X_train, y_train)
    print("Model trained successfully.")
    
    # Feature Importance
    print("\nCalculating Feature Importance...")
    importance_df = get_feature_importance(model, feature_cols)
    print("\nTop 5 Important Features:")
    print(importance_df.head(5).to_string(index=False))
    
    # Save Model
    MODEL_PATH = os.path.join(BASE_DIR, 'models', 'hybrid_model.joblib')
    save_model(model, MODEL_PATH)

    # 5. Prediction
    print("\nEvaluating model performance...")
    y_pred = make_predictions(model, X_test)
    
    evaluate_model(y_test, y_pred) # Prints RMSE, MAE, R2

    # 6. Visualization & Reporting
    print("\nSaving predictions and plots...")
    
    # Basic Plots
    plot_price_history(df_cleaned, os.path.join(PLOTS_DIR, 'closing_price_trend.png'))
    plot_actual_vs_predicted(y_test, y_pred, test_dates, os.path.join(PLOTS_DIR, 'actual_vs_predicted.png'))
    
    # Advanced Plots
    plot_technical_indicators(df_features, os.path.join(PLOTS_DIR, 'technical_indicators.png'))
    plot_correlation_heatmap(df_features, os.path.join(PLOTS_DIR, 'correlation_heatmap.png'))
    plot_residuals(y_test, y_pred, os.path.join(PLOTS_DIR, 'residuals_distribution.png'))
    plot_feature_importance(importance_df, os.path.join(PLOTS_DIR, 'feature_importance.png'))

    # Save Predictions
    results_df = pd.DataFrame({
        'Date': test_dates.values,
        'Actual_Close': y_test.values,
        'Predicted_Close': y_pred
    })
    os.makedirs(os.path.dirname(PREDICTIONS_PATH), exist_ok=True)
    results_df.to_csv(PREDICTIONS_PATH, index=False)
    print(f"Predictions saved to {PREDICTIONS_PATH}")

    # Attempt to pop up graphs
    print("\nOpening graphs...")
    try:
        os.startfile(os.path.join(PLOTS_DIR, 'actual_vs_predicted.png'))
        os.startfile(os.path.join(PLOTS_DIR, 'feature_importance.png'))
    except Exception:
        print("Could not auto-open graphs (System might strictly restrict popups). check outputs/plots/ folder.")

    print("\nPipeline execution completed successfully! 🚀")
    
    # Directly trigger interactive mode
    print("\n" + "="*50)
    print("Starting Interactive Prediction Mode...")
    print("="*50)
    
    # Import here to avoid circular imports at top level if any
    sys.path.append(BASE_DIR)
    try:
        from predict_user_input import run_interactive_mode
        run_interactive_mode()
    except ImportError:
        import predict_user_input
        predict_user_input.run_interactive_mode()

if __name__ == "__main__":
    run()
