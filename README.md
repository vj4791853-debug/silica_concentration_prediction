# Predictive Modeling of Silica Concentration in Iron Ore Froth Flotation

An end-to-end machine learning regression project that predicts **% Silica Concentrate** in iron ore processing using chemical and flotation plant measurements. The project includes data preprocessing, feature engineering, model evaluation, and an interactive Streamlit application with threshold-based quality alerts.

## Live Demo  
[view live application](https://vj4791853-debug-silica-concentration-prediction-app-83jsgq.streamlit.app/)

## Project Objective

- Predict silica concentration using operational and chemical measurements.
- Identify important features influencing model predictions.
- Provide an interactive interface for user-input predictions.
- Flag predicted silica concentration above the project-defined **3.0% threshold** as *High Impurity*.

## Dataset

- **Source:** [Quality Prediction in a Mining Process-Kaggle](https://www.kaggle.com/datasets/edumagalhaes/quality-prediction-in-a-mining-process)
- **File:** `MiningProcess_Flotation_Plant_Database.csv`
- **Size:** Approximately 737,453 records and 24 original columns.

The original dataset is not included in this repository because of its large size.

## Methodology

- Converted comma-formatted  values to numerical float format.
- Removed `date` and `% Iron Concentrate` from the model inputs.
- Created four aggregated features: `Air_Flow_Front_Mean`, `Air_Flow_Back_Mean`, `Level_Front_Mean`, and `Level_Back_Mean`.
- Applied Z-score-based outlier filtering.
- Split the data into training and testing sets using an 80:20 ratio (`random_state=42`).
- Trained and evaluated a **Decision Tree Regressor**.

## Project Structure
```text
ml-silica-impurity-prediction/
├── notebook
│   └── ML_Regression(silica_impurity_prediction).ipynb                # EDA, skewness/outlier analysis, residual diagnostics & modeling
├── src/
│   ├── _init_.py                                                      # Marks src/ as a Python package
│   ├── preprocessing.py                                               # Data cleaning, leakage removal, and feature aggregation
│   ├── train.py                                                       # Trains DecisionTreeRegressor and saves model.joblib
│   └── predict.py                                                     # Runs single/batch inference and triggers >3.0% impurity alerts
├── artifacts/
│   └── silica_model.joblib                                            # Saved DecisionTreeRegressor model (< 100 MB)
├── app.py                                                             # Interactive Streamlit dashboard for live & batch predictions
├── requirements.txt                                                   # Python dependencies
└── README.md                                                          # Project documentation


