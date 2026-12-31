import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor 
from sklearn.metrics import r2_score,mean_absolute_error,root_mean_squared_error

from src.preprocessing import load_and_preprocess_data
file_path = r"data/MiningProcess_Flotation_Plant_Database.csv.zip"

df = load_and_preprocess_data(file_path)

print("Dataset after preprocessing",df.shape)

X = df.drop("% Silica Concentrate", axis=1)
y = df[["% Silica Concentrate"]]

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size = 0.20,random_state = 42)

model = DecisionTreeRegressor()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nModel Evaluation")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("RMSE:", root_mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

residuals = y_test.values.squeeze() - y_pred

plt.figure(figsize=(8, 5))
plt.scatter(y_pred, residuals)
plt.axhline(y=0, color="black")
plt.xlabel("Predicted % Silica Concentrate")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.show()

feature_importance = (pd.Series(model.feature_importances_,index = X_test.columns)* 100).sort_values()
plt.figure(figsize = (8,5))
feature_importance.plot(kind = "barh")
plt.title("feature importrance for % silica concentration")
plt.show()

joblib.dump(model, "artifacts/silica_model.joblib")