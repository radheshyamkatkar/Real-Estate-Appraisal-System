"""
PROJECT 4: REAL ESTATE APPRAISAL SYSTEM
Goal: Predict a property's sale price based on features like size, number
of rooms, age, and location desirability, using Linear Regression.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


#Creating a synthetic real estate dataset
np.random.seed(99)
n_samples = 350

square_feet = np.random.uniform(600, 4000, n_samples)
bedrooms = np.random.randint(1, 6, n_samples)
bathrooms = np.random.randint(1, 4, n_samples)
age_years = np.random.uniform(0, 60, n_samples)
distance_to_city_km = np.random.uniform(0.5, 40, n_samples)

# Location type is categorical: affects price a lot 
location_type = np.random.choice(["urban", "suburban", "rural"], size=n_samples, p=[0.4, 0.4, 0.2])
location_premium = pd.Series(location_type).map({"urban": 60000, "suburban": 25000, "rural": 0}).values

price = (120 * square_feet+ 8000 * bedrooms+ 6000 * bathrooms- 800 * age_years- 1500 * distance_to_city_km+ location_premium+ np.random.normal(0, 20000, n_samples))
price = np.clip(price, 30000, None)

df = pd.DataFrame({
    "square_feet": square_feet,
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "age_years": age_years,
    "distance_to_city_km": distance_to_city_km,
    "location_type": location_type,
    "price": price
})

print("First 5 rows of dataset:")
print(df.head(), "\n")

#EDA
print("Average price by location type:")
print(df.groupby("location_type")["price"].mean(), "\n")

print("Summary statistics:")
print(df.describe(), "\n")

#One-hot encode the categorical feature
df_encoded = pd.get_dummies(df, columns=["location_type"], drop_first=True)

print("Encoded dataset columns:")
print(df_encoded.columns.tolist(), "\n")

#Defining features (X) and target (y)
X = df_encoded.drop(columns=["price"])
y = df_encoded["price"]

#Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=99)

#Training the Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

print("Model coefficients (impact on price per unit):")
for feature, coef in zip(X.columns, model.coef_):
    print(f"  {feature}: {coef:,.2f}")
print(f"  Intercept: {model.intercept_:,.2f}\n")

#Make predictions
y_pred = model.predict(X_test)

#Evaluating model performance
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("Model Evaluation on Test Set:")
print(f"  MAE: ${mae:,.2f}")
print(f"  RMSE: ${rmse:,.2f}")
print(f"  R-squared: {r2:.3f}\n")

#Visualizing actual vs predicted price
plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred, color="crimson", edgecolor="k", alpha=0.7)
plt.plot([y.min(), y.max()], [y.min(), y.max()], "b--", label="Perfect Prediction")
plt.xlabel("Actual Price ($)")
plt.ylabel("Predicted Price ($)")
plt.title("Real Estate Appraisal: Actual vs Predicted Price")
plt.legend()
plt.tight_layout()
plt.show()
