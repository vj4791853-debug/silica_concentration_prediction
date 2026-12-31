
import streamlit as st
import pandas as pd
import joblib

# Page settings
st.set_page_config(
    page_title="Silica Concentration Prediction",page_icon="🏭",layout="centered")

# Load model
model = joblib.load("Artifacts/silica_model.joblib")

THRESHOLD = 3.0

# Feature names and ranges
FEATURES = {
    "% Iron Feed": (42.74, 65.78),
    "% Silica Feed": (1.31, 33.40),
    "Starch Flow": (0.002026, 6300.23),
    "Amina Flow": (241.669, 739.538),
    "Ore Pulp Flow": (376.249, 418.641),
    "Ore Pulp pH": (8.75334, 10.8081),
    "Ore Pulp Density": (1.51982, 1.85325),
    "Air_Flow_Front_Mean": (177.217197, 341.019821),
    "Air_Flow_back_Mean": (243.305326, 336.117487),
    "Level_Front_Mean": (175.941521, 856.585717),
    "Level_back_Mean": (188.041141, 676.676867)
}

# Sidebar
st.sidebar.title("Project Information")
st.sidebar.write("Predict silica concentrate in iron ore processing.")
st.sidebar.subheader("CSV Instructions")
st.sidebar.write("1. Download the sample CSV.")
st.sidebar.write("2. Upload it directly to test the model.")
st.sidebar.write("3. Or replace its values with your own data.")
st.sidebar.write("4. Keep all 11 required input columns.")
st.sidebar.write("5. Use numeric values within the displayed ranges.")

st.sidebar.subheader("Input Ranges")

for feature, limits in FEATURES.items():
    st.sidebar.write(f"{feature}: {limits[0]} to {limits[1]}")

# Main page
st.title("Predictive Modeling of Silica Concentration in Iron Ore Froth Flotation")
st.write(
    "This builded model estimate % silica concentration present in Iron ore concentrate during the froth flotation process.using individual process inputs "
    "or upload a CSV file for batch predictions."
)

mode = st.radio(
    "Choose Prediction Mode",
    ["Single Prediction", "CSV Batch Prediction"])

# Single prediction
if mode == "Single Prediction":

    st.subheader("Enter Process Values")

    user_inputs = {}

    for feature, limits in FEATURES.items():
        user_inputs[feature] = st.number_input(
            f"{feature} ({limits[0]} to {limits[1]})",
            min_value=float(limits[0]),
            max_value=float(limits[1]),
            value=None,
            key=feature
        )

    if st.button("Predict Silica Concentration"):

        if any(value is None for value in user_inputs.values()):
            st.warning("Please enter all 11 input values.")

        else:
            input_df = pd.DataFrame([user_inputs])
            prediction = float(model.predict(input_df)[0])

            st.subheader("Prediction Result")
            st.metric(
                "Predicted Silica Concentrate",
                f"{prediction:.4f}%"
            )

            if prediction > THRESHOLD:
                st.error("High Alert: High silica impurity present in froth flotation process.")
            else:
                st.success(
                    "Normal silica Impurity present in froth flotation process."
                )

# CSV batch prediction
else:

    st.subheader("CSV Batch Prediction")

    st.write(
        "Download the sample CSV to test the model immediately, "
        "or upload your own CSV containing all 11 input columns."
    )

    # Sample CSV with 3 example records
    sample_data = {
        "% Iron Feed": [55.0, 60.0, 50.0],
        "% Silica Feed": [10.0, 15.0, 8.0],
        "Starch Flow": [2500.0, 3000.0, 2000.0],
        "Amina Flow": [500.0, 550.0, 450.0],
        "Ore Pulp Flow": [400.0, 410.0, 390.0],
        "Ore Pulp pH": [9.5, 10.0, 9.0],
        "Ore Pulp Density": [1.7, 1.75, 1.65],
        "Air_Flow_Front_Mean": [250.0, 280.0, 220.0],
        "Air_Flow_back_Mean": [280.0, 300.0, 260.0],
        "Level_Front_Mean": [400.0, 450.0, 350.0],
        "Level_back_Mean": [400.0, 450.0, 350.0]
    }

    sample_df = pd.DataFrame(sample_data)

    st.download_button(
        label="Download Sample CSV (3 Records)",
        data=sample_df.to_csv(index=False),
        file_name="silica_sample_data.csv",
        mime="text/csv"
    )

    # Upload CSV
    uploaded_file = st.file_uploader(
        "Upload CSV File",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            uploaded_df = pd.read_csv(uploaded_file)
            required_columns = list(FEATURES.keys())

            st.write("Uploaded Data Preview")
            st.dataframe(uploaded_df.head())

            if uploaded_df.empty:
                st.error("The CSV file is empty.")

            elif any(
                column not in uploaded_df.columns
                for column in required_columns
            ):
                st.error("The CSV must contain all 11 required columns.")

            else:
                input_df = uploaded_df[required_columns].copy()

                # Convert values to numeric
                for column in required_columns:
                    input_df[column] = pd.to_numeric(
                        input_df[column],
                        errors="coerce"
                    )

                if input_df.isnull().any().any():
                    st.error(
                        "Please correct missing or non-numeric values."
                    )

                else:
                    invalid = False

                    # Check input ranges
                    for column, limits in FEATURES.items():
                        if (
                            (input_df[column] < limits[0]).any()
                            or (input_df[column] > limits[1]).any()
                        ):
                            st.error(
                                f"{column} values must be between "
                                f"{limits[0]} and {limits[1]}."
                            )
                            invalid = True

                    if not invalid:

                        if st.button("Predict CSV Records"):

                            predictions = model.predict(input_df)

                            results = uploaded_df.copy()

                            results["Predicted Silica Concentrate"] = ( predictions)

                            results["Quality Status"] = [
                                "High Impurity "
                                if value > THRESHOLD
                                else "Normal Impurity"
                                for value in predictions
                            ]

                            st.success(
                                f"Predictions completed for "
                                f"{len(results)} records."
                            )

                            st.dataframe(results)

                            st.download_button(
                                label="Download Prediction Results",
                                data=results.to_csv(index=False),
                                file_name="silica_predictions.csv",
                                mime="text/csv"
                            )

        except Exception as error:
            st.error(f"Unable to process CSV: {error}")
