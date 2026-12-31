
import joblib
import pandas as pd

# Load the saved model
model = joblib.load("artifacts/silica_model.joblib")

# Define the quality threshold
THRESHOLD = 3.0


def predict_silica(input_data):

    # Convert input into a DataFrame
    input_data = pd.DataFrame(input_data)

    # Predict silica concentrate
    prediction = model.predict(input_data)

    # Get the predicted value
    pred = float(prediction[0])

    return pred


if __name__ == "__main__":

    # Sample input with the 11 features used during training
    sample_data = {
        "% Iron Feed": [65.0],
        "% Silica Feed": [10.0],
        "Starch Flow": [3.0],
        "Amina Flow": [500.0],
        "Ore Pulp Flow": [400.0],
        "Ore Pulp pH": [10.0],
        "Ore Pulp Density": [1.5],
        "Air_Flow_Front_Mean": [129.0],
        "Air_Flow_back_Mean": [500.0],
        "Level_Front_Mean": [400.0],
        "Level_back_Mean": [400.0]
    }

    result = predict_silica(sample_data)

    print("Sample data:")
    for feature, value in sample_data.items():
        print(f"{feature}: {value}")

    # Display prediction
    print(f"Predicted Silica Concentration is: {result}%")

    # Check threshold after prediction
    if result > THRESHOLD:
        print("Quality Alert: High Silica Impurity present")
    else:
        print("Normal Status: Predicted silica concentrate is within the threshold.")
