# Stock Price Prediction using Time Series Analysis

## Project Overview
This project is a comprehensive Machine Learning application designed to predict future stock prices using historical time-series data. It works by applying custom feature engineering techniques and training a Linear Regression model (baseline) to forecast closing prices.

The project is structured to be modular, efficient, and internship-ready, following industry best practices for directory structure and code organization.

## Dataset
- **Source**: Kaggle (Price volume data for all US stocks ETFs)
- **Dataset Link**: [Kaggle Dataset](https://www.kaggle.com/datasets/borismarjanovic/price-volume-data-for-all-us-stocks-etfs)
- **File Used**: `aapl.us.txt` (Apple Inc.)
- **Columns**: Date, Open, High, Low, Close, Volume, OpenInt

## Project Structure
```
stock_price_prediction_ml/
│
├── data/
│   ├── raw/                  # Original dataset (immutable)
│   └── cleaned/              # Preprocessed data
│
├── notebooks/                # Jupyter notebooks for analysis (placeholders)
│   ├── data_analysis.ipynb
│   ├── feature_engineering.ipynb
│   └── model_training.ipynb
│
├── src/                      # Source code
│   ├── preprocess.py         # Data loading and cleaning
│   ├── features.py           # Feature engineering logic
│   ├── train.py              # Model training and prediction
│   ├── evaluate.py           # Performance metrics
│   └── visualize.py          # Plotting functions
│
├── outputs/
│   ├── plots/                # Generated visualizations
│   └── predictions.csv       # Model predictions
│
├── requirements.txt          # Python dependencies
├── README.md                 # Project documentation
└── run_pipeline.py           # Master script to run the pipeline
```

## Features
The following features are engineered from the raw data:
- **Lag Features**: `Close_Lag1`, `Close_Lag2`, `Close_Lag3` (Previous 3 days' closing prices)
- **Moving Averages**: `MA_5`, `MA_10` (5-day and 10-day simple moving averages)
- **Daily Price Range**: `Daily_Range` (High - Low)
- **Price Change**: `Price_Change` (Close - Open)

## Model & Evaluation
- **Model**: Linear Regression
- **Training**: 80% of data (Time-based split)
- **Testing**: 20% of data
- **Metrics**:
  - **RMSE** (Root Mean Squared Error)
  - **MAE** (Mean Absolute Error)

## How to Run
1. **Prerequisites**: Ensure you have Python installed and the required libraries.
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Pipeline**:
   Execute the main script to process data, train the model, and generate results.
   ```bash
   python run_pipeline.py
   ```

3. **Check Results**:
   - Predictions: `outputs/predictions.csv`
   - Plots: `outputs/plots/`

## Results
After running the pipeline, you will find visualizations showing the actual vs. predicted stock prices, as well as historical price and volume trends. The console output will display the RMSE and MAE scores.

---
## Author
- Name: Kaviha R M
- MailId: kaviharavichandran2006@gmail.com

