import matplotlib.pyplot as plt
import seaborn as sns
import os
import pandas as pd
import numpy as np

# Set style for professional look
plt.style.use('seaborn-v0_8-darkgrid')

def plot_actual_vs_predicted(y_test, y_pred, dates, save_path):
    """
    Plot Actual vs Predicted values with high detail.
    """
    plt.figure(figsize=(14, 7))
    plt.plot(dates, y_test.values, label='Actual Closing Price', color='#1f77b4', linewidth=2, alpha=0.8)
    plt.plot(dates, y_pred, label='Predicted Closing Price', color='#d62728', linewidth=2, alpha=0.8, linestyle='--')
    
    plt.title('Actual vs Predicted Closing Prices (Random Forest)', fontsize=16, fontweight='bold')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Closing Price (₹)', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print("Actual vs Predicted plot saved.")
    plt.close()

def plot_price_history(df, save_path):
    """
    Plot Closing Price Trend.
    """
    plt.figure(figsize=(14, 7))
    plt.plot(df['Date'], df['Close'], color='#1f77b4', linewidth=1.5)
    plt.title('Stock Closing Price Trend', fontsize=16, fontweight='bold')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Closing Price (₹)', fontsize=12)
    plt.grid(True, alpha=0.3)
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print("Closing price trend plot saved.")
    plt.close()

def plot_technical_indicators(df, save_path):
    """
    Plot RSI, MACD, and Bollinger Bands.
    """
    # Use last 365 days for clearer view
    subset = df.tail(365).copy()
    dates = subset['Date']
    
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 15), sharex=True)
    
    # 1. Bollinger Bands
    ax1.plot(dates, subset['Close'], label='Close Price', color='black', alpha=0.6)
    ax1.plot(dates, subset['BB_Upper'], label='Upper Band', color='green', alpha=0.4)
    ax1.plot(dates, subset['BB_Lower'], label='Lower Band', color='red', alpha=0.4)
    ax1.fill_between(dates, subset['BB_Upper'], subset['BB_Lower'], color='gray', alpha=0.1)
    ax1.set_title('Bollinger Bands (20-day)', fontweight='bold')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # 2. MACD
    ax2.plot(dates, subset['MACD'], label='MACD', color='#1f77b4')
    ax2.plot(dates, subset['MACD_Signal'], label='Signal', color='#d62728')
    ax2.bar(dates, subset['MACD'] - subset['MACD_Signal'], label='Histogram', color='gray', alpha=0.3)
    ax2.set_title('MACD (12, 26, 9)', fontweight='bold')
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.3)
    
    # 3. RSI
    ax3.plot(dates, subset['RSI'], label='RSI', color='#9467bd')
    ax3.axhline(70, color='red', linestyle='--', alpha=0.5)
    ax3.axhline(30, color='green', linestyle='--', alpha=0.5)
    ax3.set_title('RSI (14-day)', fontweight='bold')
    ax3.set_ylim(0, 100)
    ax3.legend(loc='upper left')
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print("Technical indicators plot saved.")
    plt.close()

def plot_correlation_heatmap(df, save_path):
    """
    Plot correlation heatmap of features.
    """
    # Select numerical features only
    numeric_df = df.select_dtypes(include=[np.number])
    # Remove large outliers from heatmap logic if needed, but usually correlation handles it.
    # We drop 'Year', 'Month', etc if they exist and aren't relevant, or specific date cols.
    
    plt.figure(figsize=(12, 10))
    corr = numeric_df.corr()
    sns.heatmap(corr, annot=False, cmap='coolwarm', center=0, linewidths=0.5)
    plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold')
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print("Correlation heatmap saved.")
    plt.close()

def plot_residuals(y_test, y_pred, save_path):
    """
    Plot distribution of residuals (errors).
    """
    residuals = y_test - y_pred
    
    plt.figure(figsize=(10, 6))
    sns.histplot(residuals, kde=True, color='#2ca02c')
    plt.axvline(x=0, color='red', linestyle='--')
    plt.title('Residuals Distribution (Actual - Predicted)', fontsize=16, fontweight='bold')
    plt.xlabel('Residual Error', fontsize=12)
    plt.grid(True, alpha=0.3)
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print("Residuals plot saved.")
    plt.close()

def plot_feature_importance(importance_df, save_path):
    """
    Plot Random Forest Feature Importance.
    """
    plt.figure(figsize=(10, 8))
    sns.barplot(x='Importance', y='Feature', data=importance_df.head(15), palette='viridis')
    plt.title('Top 15 Feature Importances', fontsize=16, fontweight='bold')
    plt.xlabel('Importance Score', fontsize=12)
    plt.grid(True, alpha=0.3)
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print("Feature importance plot saved.")
    plt.close()
