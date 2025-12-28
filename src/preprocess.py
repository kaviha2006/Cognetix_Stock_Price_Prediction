import pandas as pd
import os

def load_data(filepath):
    """
    Load data from a CSV file.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    
    df = pd.read_csv(filepath)
    return df

def clean_data(df):
    """
    Clean the stock data:
    - Convert Date to datetime
    - Sort by Date
    - Handle missing values
    """
    # Convert Date column to datetime
    df['Date'] = pd.to_datetime(df['Date'])
    
    # Sort by Date in ascending order
    df = df.sort_values(by='Date').reset_index(drop=True)
    
    # Check for missing values
    if df.isnull().sum().any():
        df = df.dropna()
        
    return df

def save_data(df, filepath):
    """
    Save the DataFrame to a CSV file.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False)

if __name__ == "__main__":
    # Define paths
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    RAW_DATA_PATH = os.path.join(BASE_DIR, 'data', 'raw', 'stock_data.csv')
    CLEANED_DATA_PATH = os.path.join(BASE_DIR, 'data', 'cleaned', 'cleaned_stock_data.csv')
    
    try:
        print("Loading data...")
        df = load_data(RAW_DATA_PATH)
        
        print("Cleaning data...")
        df_cleaned = clean_data(df)
        
        print(f"cleaned data shape: {df_cleaned.shape}")
        
        print("Saving cleaned data...")
        save_data(df_cleaned, CLEANED_DATA_PATH)
        
    except Exception as e:
        print(f"Error during preprocessing: {e}")
