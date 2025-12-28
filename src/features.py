import pandas as pd
import numpy as np
import os

def create_features(df):
    """
    Create feature engineering columns for stock price prediction.
    Features:
    - Lag features (Close_t-1 to Close_t-3)
    - Moving averages (5, 10, 20, 50 day)
    - RSI (Relative Strength Index)
    - MACD (Moving Average Convergence Divergence)
    - Bollinger Bands
    - Volatility (Standard Deviation)
    - Daily Returns
    """
    df = df.copy()
    
    # 1. Basic Lag Features
    for lag in [1, 2, 3]:
        df[f'Close_Lag{lag}'] = df['Close'].shift(lag)
    
    # 2. Moving Averages
    for window in [5, 10, 20, 50]:
        df[f'MA_{window}'] = df['Close'].rolling(window=window).mean()
        
    # 3. Daily Returns & Volatility
    df['Daily_Return'] = df['Close'].pct_change()
    df['Volatility_20'] = df['Daily_Return'].rolling(window=20).std()
    
    # 4. RSI (Relative Strength Index)
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    
    # 5. MACD (Moving Average Convergence Divergence)
    exp12 = df['Close'].ewm(span=12, adjust=False).mean()
    exp26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = exp12 - exp26
    df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    
    # 6. Bollinger Bands
    df['BB_Middle'] = df['Close'].rolling(window=20).mean()
    df['BB_Upper'] = df['BB_Middle'] + (df['Close'].rolling(window=20).std() * 2)
    df['BB_Lower'] = df['BB_Middle'] - (df['Close'].rolling(window=20).std() * 2)
    
    # 7. Price Movement
    df['Daily_Range'] = df['High'] - df['Low']
    df['Price_Change'] = df['Close'] - df['Open']
    
    # Drop rows with NaN values created by lag/rolling features
    df = df.dropna().reset_index(drop=True)
    
    return df

if __name__ == "__main__":
    # Define paths
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    CLEANED_DATA_PATH = os.path.join(BASE_DIR, 'data', 'cleaned', 'cleaned_stock_data.csv')
    
    if os.path.exists(CLEANED_DATA_PATH):
        df = pd.read_csv(CLEANED_DATA_PATH)
        df_features = create_features(df)
        print("Advanced Features created successfully.")
        print(f"New Shape: {df_features.shape}")
        print(df_features.columns.tolist())
    else:
        print(f"Cleaned data not found at {CLEANED_DATA_PATH}")
