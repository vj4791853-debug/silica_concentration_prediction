
import pandas as pd
import numpy as np
from scipy.stats import zscore


def preprocess_data(df):

    # Drop the first and second-last columns
    df.drop(df.columns[[0, -2]], axis=1, inplace=True)

    # Convert comma-formatted values to float
    for col in df.columns:
        df[col] = df[col].astype(str).str.replace(",", ".").astype(float)

    # Group flotation sensor columns
    air_flow_front = [f"Flotation Column 0{i} Air Flow" for i in range(1, 4)]
    air_flow_back = [f"Flotation Column 0{i} Air Flow" for i in range(4, 8)]

    level_front = [f"Flotation Column 0{i} Level" for i in range(1, 4)]
    level_back = [f"Flotation Column 0{i} Level" for i in range(4, 8)]

    # Create mean features
    df["Air_Flow_Front_Mean"] = df[air_flow_front].mean(axis=1)
    df["Air_Flow_back_Mean"] = df[air_flow_back].mean(axis=1)

    df["Level_Front_Mean"] = df[level_front].mean(axis=1)
    df["Level_back_Mean"] = df[level_back].mean(axis=1)

    # Drop original sensor columns
    df.drop(
        columns=air_flow_front + air_flow_back + level_front + level_back,
        inplace=True
    )

    # Move target column to the end
    column = df.pop("% Silica Concentrate")
    df["% Silica Concentrate"] = column

    # Remove outliers using Z-score
    z = np.abs(zscore(df))
    threshold = 3
    df = df[(z < threshold).all(axis=1)]

    return df


def load_and_preprocess_data(file_path):
    data = pd.read_csv(file_path)
    df = pd.DataFrame(data)
    return preprocess_data(df)
