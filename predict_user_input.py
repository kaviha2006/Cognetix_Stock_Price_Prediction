import os
import sys
import pandas as pd
import warnings
import datetime

# Suppress warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from train import load_model, HybridModel # Import HybridModel class for pickling
from features import create_features

def get_user_input():
    print("\n" + "="*50)
    print("📈  Stock Price Predictor - Manual Input")
    print("="*50)
    
    try:
        date_str = input("Enter Date (YYYY-MM-DD) [Press Enter for Today]: ").strip()
        if not date_str:
            date_str = datetime.datetime.now().strftime('%Y-%m-%d')
            
        open_price = float(input("Enter Open Price: "))
        high_price = float(input("Enter High Price: "))
        low_price  = float(input("Enter Low Price: "))
        # Volume is needed for Feature Engineering if used, sticking to price cols for now if simpler features used
        # But our features.py doesn't strictly use volume, let's keep it safe.
        
        return {
            'Date': date_str,
            'Open': open_price,
            'High': high_price,
            'Low': low_price,
            'Close': open_price # Temporary placeholder for lag calculation
        }
    except ValueError:
        print("Invalid input! Please enter numeric values for prices.")
        return None

def main():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODEL_PATH = os.path.join(BASE_DIR, 'models', 'hybrid_model.joblib')
    DATA_PATH = os.path.join(BASE_DIR, 'data', 'cleaned', 'cleaned_stock_data.csv')
    
    # 1. Load Model
    if not os.path.exists(MODEL_PATH):
        print("Error: Model not found. Please run 'run_pipeline.py' first.")
        return
    
    try:
        model = load_model(MODEL_PATH)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # 2. Load History for Feature Engineering
    df_history = pd.read_csv(DATA_PATH)
    
    # 3. Get User Input
    user_data = get_user_input()
    if not user_data:
        return

    # 4. Prepare Data used for prediction
    # We append the new row to history to calculate rolling features (RSI, MA, etc.)
    new_row = pd.DataFrame([user_data])
    new_row['Date'] = pd.to_datetime(new_row['Date'])
    df_history['Date'] = pd.to_datetime(df_history['Date'])
    
    # Combine and sort
    df_full = pd.concat([df_history, new_row], ignore_index=True)
    df_full = df_full.sort_values('Date').reset_index(drop=True)
    
    # 5. Calculate Features
    df_features = create_features(df_full)
    
    # Extract the Feature Row (The last row is our input)
    input_features = df_features.iloc[[-1]].copy()
    
    # Select same columns as training
    exclude_cols = ['Date', 'Close', 'Open', 'High', 'Low', 'Adj Close']
    feature_cols = [c for c in input_features.columns if c not in exclude_cols]
    
    X_input = input_features[feature_cols]
    
    # 6. Predict
    prediction = model.predict(X_input)[0]
    
    print("\n" + "-"*30)
    print(f"🔮 Predicted Closing Price: ₹{prediction:.2f}")
    print("-"*30 + "\n")

    return prediction

def run_interactive_mode():
    main()

if __name__ == "__main__":
    run_interactive_mode()
