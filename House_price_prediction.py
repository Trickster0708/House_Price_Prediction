import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# load datasets
housing= fetch_california_housing(as_frame=True)   #house prices
x= housing.data
y=housing.target
print("shape of dataset", x.shape)

print(x.head())

# split data into train & test

x_train, x_test, y_train, y_test= train_test_split(x,y, test_size=0.2, random_state=42)

# Train model
model= LinearRegression()
model.fit(x_train, y_train)

# predictions
y_pred= model.predict(x_test)

#Evaluate
print("intercept (c):", model.intercept_)
print("coefficients (m):", model.coef_)

mse= mean_squared_error(y_test, y_pred)
rsme= np.sqrt(mse)
r2=r2_score(y_test, y_pred)

print("Mean Squared Error:", mse)
print("Root MSE: ", rsme)
print("R**2 score: ",r2)  #close to 1 = better

## Visualization
plt.scatter(y_test, y_pred, color="blue")
plt.xlabel=("Actual Prices")
plt.ylabel=("Predicted Prices")
plt.title("Actual vs Predicted House Prices")
plt.show()