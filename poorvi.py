print("Program started...\n")

# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load dataset
try:
    data = pd.read_csv("housing.csv")
    print("Dataset loaded successfully!\n")
except FileNotFoundError:
    print("ERROR: housing.csv file not found. Make sure it's in the same folder.")
    exit()

# Show dataset
print("Dataset Preview:")
print(data.head(), "\n")

# Separate input (X) and output (y)
X = data[['sqft', 'bedrooms', 'bathrooms']]
y = data['price']

# Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)
print("Model trained successfully!\n")

# Predict on test data
predictions = model.predict(X_test)

# Show predictions
print("Predictions vs Actual:\n")
for i in range(len(predictions)):
    print(f"Predicted: {predictions[i]:.2f} | Actual: {y_test.iloc[i]}")

# Model coefficients
print("\nModel Details:")
print(f"Square Footage Weight: {model.coef_[0]:.2f}")
print(f"Bedrooms Weight: {model.coef_[1]:.2f}")
print(f"Bathrooms Weight: {model.coef_[2]:.2f}")
print(f"Intercept: {model.intercept_:.2f}")

# Predict new house price (FIXED VERSION)
print("\n--- Predict New House Price ---")

try:
    sqft = float(input("Enter square footage: "))
    bed = int(input("Enter number of bedrooms: "))
    bath = int(input("Enter number of bathrooms: "))

    # FIX: Use DataFrame with column names (removes warning)
    new_data = pd.DataFrame([[sqft, bed, bath]],
                            columns=['sqft', 'bedrooms', 'bathrooms'])

    new_price = model.predict(new_data)

    print(f"\nEstimated Price: {new_price[0]:.2f}")

except ValueError:
    print("Invalid input! Please enter numeric values.")
